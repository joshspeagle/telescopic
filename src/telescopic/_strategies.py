"""The strategies of the automatic mode: a tuned kernel and a start for each shape."""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any, cast

import numpy as np

from telescopic._random import (
    TUNING,
    replicate_generator,
    tuning_draws,
)
from telescopic._types import BoolArray, Distribution, FloatArray
from telescopic._warmup import CHAINS as WARM_CHAINS
from telescopic._warmup import warm_up
from telescopic.initial import Empirical, Normal, draw
from telescopic.kernels import (
    HMC,
    MALA,
    Independence,
    Kernel,
    Mixture,
    MixtureStudentT,
    MultivariateT,
)
from telescopic.target import Target, outside_support
from telescopic.tuning import (
    N_CHAINS,
    TuningReport,
    _chain_starts,
    _StepSizeError,
    adaptive_metropolis,
    laplace_covariance,
)
from telescopic.warnings import ConvergenceWarning, warn
from telescopic.warps import (
    _NO_FIT,
    Pullback,
    Warp,
    _detect_laplace_block,
    _Fit,
    _laplace_block_from_draws,
    _measure,
    _PullbackTarget,
    _weigh,
)

# The constants of the multimodal, unimodal and warped strategies are those of the planner of
# pull request #220 by biprateep, except where pull request #247 records a change.
# Multimodal: MALA and an independence proposal over the modes, its components
# Student-t_5 at 1.25 times each Laplace covariance with a uniform weight floor of 0.1;
# the start is a Gaussian mixture over the modes at 1.25 times their covariances.
MULTIMODAL_WEIGHTS = (0.55, 0.45)
MODE_SCALE = 1.25
WEIGHT_FLOOR = 0.1
# Unimodal: MALA with the Laplace covariance, mixed with a Student-t_4 independence
# proposal at 1.4 times it up to 8 dimensions; the start is a Gaussian at 1.3 times it.
UNIMODAL_INDEPENDENCE = ((4, 0.10), (8, 0.05))
UNIMODAL_PROPOSAL_SCALE = 1.4
UNIMODAL_START_SCALE = 1.3
# Warped: MALA and an independence proposal through the warp, the start being the last
# 20 states of 32 uncoupled chains of the tuned kernel run for 25 steps.
WARPED_WEIGHTS = (0.85, 0.15)
WARMUP_CHAINS = 32
WARMUP_STEPS = 25
WARMUP_BURN = 5
# MALA and the independence proposal through a Laplace block warp, whose fit is measured; the
# draws that measure one, the effective share at which a mode's Gaussian needs no warp, and
# that below which a warp is not used; the nats of mass it may lack beside a mode's Gaussian
# that fits as well as that.
LAPLACE_WEIGHTS = (0.5, 0.5)
FIT_DRAWS = 256
GOOD_FIT = 0.5
POOR_FIT = 0.2
LOST_MASS = 1.0
# A warp whose fit is not good is not used where most pairs of the pilot's kernel meet in this
# many steps.
SOON = 200
# The share of steps without the warp where its fit is not good, the leapfrog steps of each,
# and the share of the diagonal in their covariance.
BESIDE_WEIGHT = 0.1
BESIDE_LEAPFROGS = 32
BESIDE_SHRINKAGE = 0.1
# A chain of the warm-up is lost this many nats per dimension below the median of the chains: a
# mode there would hold as much mass only if it were e^10 times wider in every coordinate.
FAR_BELOW = 10.0
# One is held where it moves by at most this share of what the median chain does.
HELD = 1e-6
# The states, for each warmup chain, at which a refitted proposal is compared with the first.
REFIT_DRAWS = 32
# The spike check of the Gaussian block warp draws from the replicate of the tuning
# namespace after those of the warmup's start (1) and its chains (2 to 33), the
# Laplace block warp's detector from the next one, the warm-up of Hamiltonian chains and
# the search after it from the one after that, and the pairs of meets_soon from the rest.
BLOCK_STREAM = 2 + WARMUP_CHAINS


@dataclass
class _Choice:
    # One choice: the target; the seed of the chosen kernel's tuning, and that of the
    # choice's own streams, replicates of the tuning namespace below the seed of that
    # namespace, which that tuning never reads; and what the report and the warning say.
    target: Target
    root: Any
    plan_root: Any
    notes: list[str] = field(default_factory=list)
    fallbacks: list[str] = field(default_factory=list)
    modeless: list[str] = field(default_factory=list)  # the fallbacks of a density with no mode
    marginal: tuple[int, FloatArray, FloatArray] | None = None
    ends: FloatArray | None = None  # where the mode search's optimizations ended

    def laplace(
        self, modes: FloatArray, covs: FloatArray
    ) -> tuple[Kernel, TuningReport | None, Distribution, str]:
        # The tuned kernel, its report, the start and the strategy of the multimodal or the
        # unimodal strategy, from the modes in decreasing order of mass and their Laplace
        # covariances. The Laplace fit gives MALA's covariance, so no adaptive Metropolis
        # pilot runs: dual averaging starts from the draws of the start that the pilot chains
        # would have started from (#235, #257: the same variance and meeting times at a
        # lower cost).
        target, d = self.target, modes.shape[1]
        others: list[Kernel] = []
        weights: Any = None
        if len(modes) > 1:
            proposal = MixtureStudentT.from_modes(
                target, modes, covs=covs, scale=MODE_SCALE, weight_floor=WEIGHT_FLOOR
            )
            start: Distribution = MixtureStudentT(
                modes, MODE_SCALE * covs, weights=proposal.weights, df=None
            )
            others, weights, strategy = [Independence(proposal)], MULTIMODAL_WEIGHTS, "multimodal"
        else:
            start, strategy = Normal(modes[0], UNIMODAL_START_SCALE * covs[0]), "unimodal"
            weight = next((w for most, w in UNIMODAL_INDEPENDENCE if d <= most), None)
            if weight is not None:
                t4 = MultivariateT(modes[0], UNIMODAL_PROPOSAL_SCALE * covs[0], df=4)
                others, weights = [Independence(t4)], [1 - weight, weight]
        starts = _chain_starts(start, self.root, 1)[:, 0]
        # A draw of density 0, as where a bounded support cuts the Laplace start, may never
        # move and would drive the step size to 0: it starts at the mode instead, and so does
        # one where a finite penalty stands for it.
        starts[outside_support(target, starts, modes[0])] = modes[0]
        generator = replicate_generator(self.plan_root, TUNING, 1)
        x = np.array([draw(start, generator, d) for _ in range(WARMUP_CHAINS)])
        x[outside_support(target, x, modes[0])] = modes[0]
        one = len(modes) == 1
        try:
            mala = MALA(cov=covs[0])._with_tuned_step_size(target, starts, self.root, strict=one)
            kernel: Kernel = Mixture([mala, *others], weights) if others else mala
            states, stuck = self.warmup(kernel, x)
            misfit = bool(stuck.any())
        except _StepSizeError:
            if not one:
                raise
            misfit = True
        if misfit and one:
            # The Laplace fit reaches places that its own steps never leave, so it is not the
            # target's shape: a pilot fits the kernel, as through a warp. Its start is that
            # fit, so its width says nothing of the user's.
            self.notes.append(
                "the Laplace fit is not the target's shape: a pilot fitted the kernel"
            )
            kernel, report = _mixture().tune(target, Empirical(x), self.root)
            report = replace(cast(TuningReport, report), initial_width=None)
            return kernel, report, self.start(*self.warmup(kernel, x)), strategy
        if misfit:
            start = self.start(states, stuck)
        return kernel, TuningReport(modes[0], covs[0]), start, strategy

    def laplace_block(
        self, found: tuple[FloatArray, FloatArray] | None, points: FloatArray
    ) -> tuple[Kernel, TuningReport | None, Distribution, str] | None:
        # The strategy of a block close to Gaussian given a few drivers, where no mode was
        # found or one whose Gaussian fits the target poorly; None when that Gaussian fits, or
        # the block's warp fits no better.
        if found is not None and len(found[0]) > 1:
            return None
        generator = replicate_generator(self.plan_root, TUNING, BLOCK_STREAM + 1)
        plain = _NO_FIT
        if found is not None:
            normal = MultivariateT(found[0][0], found[1][0], df=None)
            plain = _measure(self.target, normal, _draws(normal, FIT_DRAWS, generator))
            if plain.effective >= GOOD_FIT:
                return None
        try:
            warp, reason, fit = _detect_laplace_block(self.target, points, generator, self.ends)
            # A fit can be close where it lies and lie in the wrong place: one that holds less
            # of the target's mass than the mode's Gaussian does. The mean weight of a poor
            # fit is noisy, but it exceeds e^m times the mass with a probability of at most
            # e^-m.
            lost = LOST_MASS if plain.effective > POOR_FIT else 3 * LOST_MASS
            if warp is not None and fit.effective <= max(plain.effective, POOR_FIT):
                warp, reason = None, f"its fit is poor: {reason}"
            elif warp is not None and fit.log_mass < plain.log_mass - lost:
                warp, reason = None, f"it misses mass that the Gaussian at the mode has: {reason}"
            plan = None if warp is None else self._through(warp, fit, points, generator)
        except (ValueError, ArithmeticError) as error:
            # The user's function can raise, or return NaN, at the draws of a warp, some of
            # which lie far out. The strategies after this one start closer.
            plan, warp, reason = None, None, f"the search raised {type(error).__name__}: {error}"
        return self._noted(plan, warp, reason)

    def _noted(
        self,
        plan: tuple[Kernel, TuningReport | None, Distribution, str] | None,
        warp: Warp | None,
        reason: str,
    ) -> tuple[Kernel, TuningReport | None, Distribution, str] | None:
        # The plan through a Laplace block warp, or None, after a note of which.
        if plan is None:
            unusable = "" if warp is None else "it cannot be used: "
            self.notes.append(f"no Laplace block warp: {unusable}{reason}")
            return None
        self.notes.append(f"found {warp!r}: {reason}")
        # The warp needs no mode, so its search's not finding one is no cause for a warning.
        for found_none in self.modeless:
            self.fallbacks.remove(found_none)
            self.notes.append(found_none)
        return plan

    def after_warm_up(
        self, starts: FloatArray, detect_warps: bool
    ) -> tuple[Kernel, TuningReport | None, Distribution, str] | None:
        # The strategy where the starts showed neither a warp nor a mode: a warm-up of
        # Hamiltonian chains goes toward the target's bulk, and a Laplace block warp is looked
        # for there. Without one, a pilot from the chains' last states fits MALA. A warp that
        # fits well is used even if MALA's pairs meet soon: they also do where it hardly visits
        # the tail of a scale. None, with the fallback recorded, where the density or its
        # gradient cannot be used on the way, or no step size of MALA can.
        generator = replicate_generator(self.plan_root, TUNING, BLOCK_STREAM + 2)
        try:
            states, log_probs = warm_up(self.target, starts[:WARM_CHAINS], generator)
            late = states[-len(states) // 4 :]
            # A chain that is held takes steps of rounding errors.
            moved = np.ptp(late, axis=0)
            stuck = (moved <= HELD * np.median(moved, axis=0)).all(axis=1)
            below = log_probs[-1] < np.median(log_probs[-1]) - FAR_BELOW * late.shape[2]
            lost = stuck | below
            if lost.any() and not lost.all():
                # As where the density is so steep that hardly a step of a chain is accepted, or
                # where its gradient overflows and leads nowhere. A kernel tuned from there
                # would hardly move elsewhere.
                self.leave_out(
                    f"{int(lost.sum())} of the {len(lost)} chains of the automatic mode's "
                    f"warm-up did not move in its last {len(late) - 1} steps, or ended more than "
                    f"{FAR_BELOW:g} per dimension below the median of their log-densities, and "
                    "are left out",
                    suspect=bool((below & ~stuck).any())
                    or log_probs[-1, lost].max() >= log_probs[-1, ~lost].min(),
                )
                states, log_probs = states[:, ~lost], log_probs[:, ~lost]
            last = states[-1]
            tuned = functools.cache(
                lambda: _mixture().tune(self.target, Empirical(last), self.root)
            )
            if detect_warps and last.shape[1] > 1:
                plan = self._block_in_the_bulk(states, log_probs, generator, tuned)
                if plan is not None:
                    return plan
            kernel, report = tuned()
            report = replace(cast(TuningReport, report), initial_width=None)
            x = last[np.arange(WARMUP_CHAINS) % len(last)]
            return kernel, report, self.start(*self.warmup(kernel, x)), "pilot"
        except (ValueError, ArithmeticError) as error:
            self.fallbacks.append(
                f"could not fit MALA after a warm-up ({type(error).__name__}: {error})"
            )
            return None

    def _block_in_the_bulk(
        self,
        states: FloatArray,
        log_probs: FloatArray,
        generator: np.random.Generator,
        tuned: Callable[[], tuple[Kernel, TuningReport | None]],
    ) -> tuple[Kernel, TuningReport | None, Distribution, str] | None:
        # The strategy of a Laplace block found from the states of a warm-up and their
        # log-densities, or None. tuned gives the kernel that is used without one.
        late = -len(states) // 4
        typical = np.median(log_probs[late:], axis=0)
        # Some chains may still be on their way: the fit uses the higher half.
        points = np.concatenate(states[[late, -1]][:, typical >= np.median(typical)])
        try:
            warp, reason, fit = _laplace_block_from_draws(
                self.target, points, states[-1], generator
            )
            if warp is not None and fit.acceptance < POOR_FIT:
                warp, reason = None, f"its fit is poor: {reason}"
            elif (
                warp is not None
                and fit.effective < GOOD_FIT
                and self.meets_soon(tuned, states[-1])
            ):
                why = "its fit is not close, and pairs meet soon without it"
                warp, reason = None, f"{why}: {reason}"
            plan = None if warp is None else self._through(warp, fit, points, generator)
        except (ValueError, ArithmeticError) as error:
            plan, warp, reason = None, None, f"the search raised {type(error).__name__}: {error}"
        return self._noted(plan, warp, f"after a warm-up, {reason}")

    def meets_soon(
        self, tuned: Callable[[], tuple[Kernel, TuningReport | None]], x: FloatArray
    ) -> bool:
        # Whether most pairs of chains of the kernel that tuned gives, from each two neighboring
        # rows of x, meet soon: not where there is one row, or where the kernel cannot be tuned.
        n = len(x)
        if n < 2:
            return False
        try:
            kernel, _ = tuned()
        except (ValueError, ArithmeticError):
            return False
        draws = tuning_draws(self.plan_root, n, BLOCK_STREAM + 3)
        first = kernel.init_state(self.target, x)
        second = kernel.init_state(self.target, np.roll(x, 1, axis=0))
        met = np.zeros(n, dtype=bool)
        for _ in range(SOON):
            first, second = kernel.coupled_step(self.target, first, second, draws)
            met |= (first.x == second.x).all(axis=1)
            if met.sum() > n / 2:
                return True
        return False

    def _through(
        self,
        warp: Warp,
        fit: _Fit,
        points: FloatArray,
        generator: np.random.Generator,
    ) -> tuple[Kernel, TuningReport | None, Distribution, str] | None:
        # The strategy through a Laplace block warp. Of N(0, I), which a good fit pulls the
        # target back to, and a wider Student-t, the independence proposal is the one that the
        # target accepts more often: in many dimensions the t is far off. Where the block is not
        # that close to Gaussian, a pilot in u fits the center and width of each coordinate, for
        # MALA and for the proposal, which are used where the chains then wait less at the
        # pilot's states for a proposal that is accepted. A full covariance needs far more draws:
        # with the noise of a pilot's, it was accepted less often. The pilot can be caught in a
        # narrow place of little mass, as a funnel's neck past the end of the warp's grid: its
        # fit then sees far less mass than the proposal and hardly reaches the states settled
        # under that one, and nothing of the pilot is used. A share of the steps leaves the
        # warp aside.
        d = points.shape[1]
        pulled = _PullbackTarget(self.target, warp, cache=False)
        tried = []
        for df in (None, 5):
            proposal = MultivariateT(np.zeros(d), np.eye(d), df=df)
            u = _draws(proposal, FIT_DRAWS, generator)
            log_w = pulled.log_prob(u) - proposal.log_density(u)
            tried.append((_weigh(log_w).acceptance, proposal, u, log_w))
        _, proposal, u, log_w = max(tried, key=lambda each: each[0])
        starts, center, cov = self._settle(u, log_w, generator), np.zeros(d), np.eye(d)
        beside = None
        refit = fit.effective < GOOD_FIT
        if refit:
            pilot = adaptive_metropolis(pulled, Empirical(starts), self.root)
            states = pilot.samples.reshape(-1, d)
            some = generator.integers(len(states), size=WARMUP_CHAINS * REFIT_DRAWS)
            typical, at = states[some], (states[some], pilot.log_prob.ravel()[some])
            widths = np.diag(states.var(axis=0))
            fitted = MultivariateT(pilot.mean, widths, df=None)
            log_f = _log_weights(pulled, fitted, generator)
            # One draw can hold most of the proposal's weight, so its mean says too little alone.
            caught = _weigh(log_f).log_mass < _weigh(log_w).log_mass - 3 * LOST_MASS
            if caught:
                settled, log_p = np.concatenate([starts, u]), pulled.log_prob(starts)
                inside = np.isfinite(log_p)
                caught = _wait(log_f, fitted, starts[inside], log_p[inside]) > SOON / 2
            if caught:
                refit = False
                typical = settled[np.concatenate([inside, np.isfinite(log_w)])]
                self.notes.append(
                    "a pilot through the warp was caught in a place of little mass, and is left out"
                )
            else:
                starts = typical[:WARMUP_CHAINS]
                log_p = _log_weights(pulled, proposal, generator)
                if _wait(log_f, fitted, *at) < _wait(log_p, proposal, *at):
                    center, cov, proposal = pilot.mean, widths, fitted
            beside = self._beside(warp.u_to_x(typical))
        warped = self.warped(warp, center, points, cov, proposal, LAPLACE_WEIGHTS, starts, beside)
        if warped is None:
            return None
        kernel, report, start = warped
        if refit:
            report = replace(
                cast(TuningReport, report),
                acceptance=pilot.acceptance,
                rhat=pilot.rhat,
                n_steps=pilot.n_steps,
            )
        return kernel, report, start, "warped_laplace"

    def _beside(self, x: FloatArray) -> Kernel | None:
        # Hamiltonian Monte Carlo without a warp, its step size tuned from the first of the
        # states x. A chain where a warp fits badly, as past the end of its grid, hardly moves
        # through it, and a run that misses such a place has error bars that are too small. The
        # number of leapfrog steps is given: where the step size collapses, as at an edge of
        # the support, the default would grow. None, with a note, where it cannot be tuned.
        try:
            cov = np.cov(x, rowvar=False)
            cov += BESIDE_SHRINKAGE * (np.diag(np.diag(cov)) - cov)
            leapfrog = HMC(n_steps=BESIDE_LEAPFROGS, cov=cov)._leapfrog
            step_size = leapfrog._with_tuned_step_size(
                self.target, x[:N_CHAINS], self.root
            ).step_size
        except (ValueError, ArithmeticError) as error:
            self.notes.append(
                "the warp's fit is not close, and steps without it could not be tuned "
                f"({type(error).__name__}: {error})"
            )
            return None
        self.notes.append(
            f"the warp's fit is not close: {BESIDE_WEIGHT:.0%} of the steps are Hamiltonian ones "
            "without it, which move where the warp does not"
        )
        return HMC(step_size, BESIDE_LEAPFROGS, cov=cov)

    def warped(
        self,
        warp: Warp,
        center: FloatArray,
        points: FloatArray,
        cov: FloatArray | None = None,
        proposal: MultivariateT | None = None,
        weights: tuple[float, float] = WARPED_WEIGHTS,
        starts: FloatArray | None = None,
        beside: Kernel | None = None,
    ) -> tuple[Kernel, TuningReport | None, Distribution] | None:
        # The warped strategy: the kernel through the warp, tuned from a Gaussian in u about
        # center mapped to x, its report, and the start of warmup draws; None, with the
        # fallback recorded, when the warp cannot be used. With cov, the pullback's
        # covariance, only the step size is tuned; without it, the Gaussian has the Laplace
        # covariance and a pilot fits the kernel's. The chains start at starts in u, where given,
        # in place of draws of that Gaussian. A share of the steps are those of beside, where given.
        target = self.target
        u_points = warp.x_to_u(points)
        if not np.isfinite(u_points).all():
            self.fallbacks.append(
                f"found {warp!r}, which maps a draw of the initial distribution or a "
                "state of the warm-up to a point that is not finite"
            )
            return None
        pulled = _PullbackTarget(target, warp, cache=False)
        if not pulled.log_prob(center[None, :])[0] > -np.inf:
            center = np.median(u_points, axis=0)
        width = cov
        if width is None:
            try:
                width = laplace_covariance(pulled, center)
            except ValueError as error:
                self.fallbacks.append(f"found {warp!r}, but in its unwarped coordinates {error}")
                return None
        generator = replicate_generator(self.plan_root, TUNING, 1)
        if starts is None:
            z = generator.standard_normal((WARMUP_CHAINS, len(center)))
            starts = center + z @ np.linalg.cholesky(width).T
        with np.errstate(over="ignore", invalid="ignore"):
            x = warp.u_to_x(starts)
        # A start of density 0, or not finite, is replaced by a draw of the initial
        # distribution.
        outside = ~np.isfinite(x).all(axis=1)
        inside = points[np.argmax(target.log_prob(points))]
        outside[~outside] = outside_support(target, x[~outside], inside)
        if outside.any():
            points = points[~outside_support(target, points, inside)]
            x[outside] = points[generator.integers(len(points), size=int(outside.sum()))]
        report: TuningReport | None
        if cov is None:
            tuned, report = Pullback(_mixture(), warp).tune(target, Empirical(x), self.root)
        else:  # no adaptive Metropolis pilot, as in laplace
            mala = MALA(cov=cov)._with_tuned_step_size(
                pulled, warp.x_to_u(x[:N_CHAINS]), self.root
            )
            if proposal is None:
                proposal = MultivariateT(center, cov, df=5)
            tuned = Pullback(Mixture([mala, Independence(proposal)], weights), warp)
            report = TuningReport(center, cov)
        if beside is not None:
            tuned = Mixture([tuned, beside], (1 - BESIDE_WEIGHT, BESIDE_WEIGHT))
        return tuned, report, self.start(*self.warmup(tuned, x))

    @staticmethod
    def _settle(u: FloatArray, log_w: FloatArray, generator: np.random.Generator) -> FloatArray:
        # The last states of WARMUP_CHAINS chains of the independence kernel over draws u of its
        # proposal with log importance weights log_w: a draw can land where the density falls
        # so steeply that no other step is accepted.
        u = u.reshape(WARMUP_CHAINS, -1, u.shape[1])
        log_w = _finite(log_w).reshape(WARMUP_CHAINS, -1)
        rows, at = np.arange(WARMUP_CHAINS), np.zeros(WARMUP_CHAINS, dtype=np.intp)
        for step in range(1, log_w.shape[1]):
            log_u = np.log(generator.random(WARMUP_CHAINS))
            at = np.where(log_u < log_w[:, step] - log_w[rows, at], step, at)
        states: FloatArray = u[rows, at]
        return states

    def warmup(self, tuned: Kernel, x: FloatArray) -> tuple[FloatArray, BoolArray]:
        # The last states of uncoupled chains of the tuned kernel from the rows of x, of shape
        # (steps, chains, d), and which chains did not move in them.
        draws = tuning_draws(self.plan_root, len(x), 2)
        state = tuned.init_state(self.target, x)
        kept = []
        for step in range(WARMUP_STEPS):
            state, _ = tuned.step(self.target, state, draws)
            if step >= WARMUP_BURN:
                kept.append(state.x.copy())
        states = np.asarray(kept)
        return states, (states == states[0]).all(axis=(0, 2))

    def start(self, states: FloatArray, stuck: BoolArray) -> Distribution:
        # The start at the states of the warmup chains that moved. The tuned step can be far too
        # large at a draw out in a tail, and pairs that start there never meet. A chain stuck
        # where the density is as high as where the others move may sit in a region that the
        # kernel misses, so it warns.
        if stuck.any():
            message = (
                f"{int(stuck.sum())} of the {len(stuck)} warmup chains of the automatic mode's "
                f"tuned kernel did not move in their last {len(states) - 1} steps"
            )
            if stuck.all():
                message += (
                    ": the kernel does not fit the target, and its pairs may never meet; try "
                    'kernel="rwmh", or an initial distribution closer to the target'
                )
                warn(message, ConvergenceWarning)
                self.notes.append(message)
            else:
                log_probs = self.target.log_prob(states[-1])
                self.leave_out(
                    message + ", and its start leaves them out",
                    suspect=bool(log_probs[stuck].max() >= log_probs[~stuck].min()),
                )
                states = states[:, ~stuck]
        return Empirical(states.reshape(-1, states.shape[2]))

    def leave_out(self, message: str, suspect: bool) -> None:
        # The note that some chains are left out, and a warning where they may sit in a region
        # with mass.
        if suspect:
            message += (
                ": if the region where they sit holds mass, the kernel rarely visits it "
                'and the error bars are too small; compare with kernel="rwmh"'
            )
            warn(message, ConvergenceWarning)
        self.notes.append(message)


def _log_weights(
    target: _PullbackTarget, proposal: MultivariateT, generator: np.random.Generator
) -> FloatArray:
    # The log importance weights of WARMUP_CHAINS * REFIT_DRAWS draws of a proposal.
    draws = _draws(proposal, WARMUP_CHAINS * REFIT_DRAWS, generator)
    return target.log_prob(draws) - proposal.log_density(draws)


def _wait(
    log_w: FloatArray, proposal: MultivariateT, states: FloatArray, log_probs: FloatArray
) -> float:
    # The mean over states of the target, with their log-densities, of the steps until the
    # independence kernel leaves them, each at most SOON: other moves have by then. The log
    # weights are those of draws of its proposal.
    change = _finite(log_w)[:, None] - (log_probs - proposal.log_density(states))
    accepted = np.exp(np.minimum(change, 0.0)).mean(axis=0)
    return float(np.minimum(1 / np.maximum(accepted, 1 / SOON), SOON).mean())


def _finite(log_w: FloatArray) -> FloatArray:
    # Log weights with a NaN, as of a density that is NaN, counted as zero density.
    out: FloatArray = np.nan_to_num(log_w, nan=-np.inf)
    return out


def _draws(dist: MultivariateT, n: int, generator: np.random.Generator) -> FloatArray:
    return np.array([dist.rvs(random_state=generator) for _ in range(n)])


def _mixture() -> Kernel:
    return Mixture([MALA(), Independence()], WARPED_WEIGHTS)
