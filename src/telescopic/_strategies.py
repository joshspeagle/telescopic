"""The strategies of the automatic mode: a tuned kernel and a start for each shape."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any, cast

import numpy as np

from telescopic._random import (
    TUNING,
    Draws,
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
    PilotRun,
    TuningReport,
    _chain_starts,
    _StepSizeError,
    adaptive_metropolis,
    laplace_covariance,
)
from telescopic.warnings import ConvergenceWarning, warn
from telescopic.warps import (
    _NO_FIT,
    ExponentialScaleWarp,
    Pullback,
    Warp,
    _detect_laplace_block,
    _find_exponential_warp,
    _Fit,
    _laplace_block_from_draws,
    _measure,
    _PullbackTarget,
    _weigh,
)

# The constants of the multimodal, unimodal and warped strategies are those of the planner of
# pull request #220 by biprateep, except where #247 or #294 records a change.
# Multimodal: MALA and an independence proposal over the modes, its components
# Student-t_5 at 1.25 times each Laplace covariance with a uniform weight floor of 0.1;
# the start is a Gaussian mixture over the modes at 1.25 times their covariances.
MULTIMODAL_WEIGHTS = (0.55, 0.45)
MODE_SCALE = 1.25
WEIGHT_FLOOR = 0.1
# The shares of the steps of that kernel and of one through a funnel's warp beside it.
BESIDE_MODES = (0.5, 0.5)
# Unimodal: MALA with the Laplace covariance and a Student-t_4 independence proposal at 1.4
# times it; the start is a Gaussian at 1.3 times it. In a tail lighter than a Gaussian's, MALA
# alone can hold a chain forever, which the proposal frees in any dimension.
UNIMODAL_WEIGHTS = (0.9, 0.1)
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
# that below which a warp found before the warm-up is not used; the nats of mass it may lack
# beside a mode's Gaussian that fits as well as that.
LAPLACE_WEIGHTS = (0.5, 0.5)
FIT_DRAWS = 256
GOOD_FIT = 0.5
POOR_FIT = 0.2
LOST_MASS = 1.0
# The fit of a warp found after the warm-up is poor where a settled chain accepts its proposals
# less often than this: it then waits for 100 of them or more on average.
RARELY = 0.01
# Where this share of the pairs of the kernel without a warp meet in so many gradient evaluations
# of each chain, a warp that leaves out a place where chains were or whose fit is poor is not
# used, and the search for one ends early. On an item response model and an occupancy model 95%
# do; on a model of correlated effects half do, and the rest take far longer (#294).
SOON = 1000
SOON_SHARE = 0.875
# With more leapfrog steps to a whole trajectory, they would pay for fewer than 100 steps, so
# the kernel is tuned for that test only while it takes no more.
SOON_LEAPFROGS = 20
# A wait for an accepted proposal counts as at most so many steps: other moves have freed a
# chain by then.
LONGEST_WAIT = 200
# The share of steps without the warp where its fit is not good, and the leapfrog steps of each.
BESIDE_WEIGHT = 0.1
BESIDE_LEAPFROGS = 32
# The share of the diagonal in a covariance that few states give.
SHRINKAGE = 0.1
# The kernel without a warp rests on experiments (#294). The shares of its steps: Hamiltonian
# trajectories of half a standard deviation, which bring pairs together where the target's
# scales differ from place to place, and of a whole one, which explore; MALA; independence.
CAREFUL_WEIGHTS = (0.34, 0.34, 0.17, 0.15)
# The acceptance rates of both trajectories and of MALA, high so that a chain moves where the
# target is steep.
CAREFUL_ACCEPTANCE = (0.95, 0.9)
# The most leapfrog steps of a trajectory.
CAREFUL_LEAPFROGS = 128
# The steps of the chains that give its covariance, in each of at most so many rounds.
CAREFUL_STEPS = 200
CAREFUL_ROUNDS = 4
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
# the search after it from the one after that, the pairs of meets_soon from the next 16, and the
# chains of the kernel without a warp from the 32 after those. The masses of the modes are
# measured from the one after these.
BLOCK_STREAM = 2 + WARMUP_CHAINS
MASS_STREAM = BLOCK_STREAM + 3 + WARM_CHAINS + WARMUP_CHAINS


# A tuned kernel, its report and its start; and the same with the name of the strategy.
_Tuned = tuple[Kernel, TuningReport | None, Distribution]
_Plan = tuple[Kernel, TuningReport | None, Distribution, str]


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
    marginal: tuple[int, FloatArray, FloatArray] | None = None
    ends: FloatArray | None = None  # where the mode search's optimizations ended
    missed: str = ""  # says so where most of them ended at no mode
    neck: str = ""  # says so where a mode found was a funnel's neck
    # A funnel's warp that leaves out another scale, where the one mode's Gaussian hardly
    # overlaps the target.
    partial: ExponentialScaleWarp | None = None

    def laplace(
        self,
        modes: FloatArray,
        covs: FloatArray,
        points: FloatArray,
        funnel: _Tuned | None = None,
    ) -> _Plan | None:
        # The tuned kernel, its report, the start and the strategy of the multimodal or the
        # unimodal strategy, from the modes in decreasing order of mass and their Laplace
        # covariances; None where the one mode's Gaussian is not the target's shape. Beside a
        # funnel, given by the kernel, the report and the start through its warp, half of the
        # steps and of the start are the funnel's, and one mode is as one of several. The Laplace
        # fit gives MALA's covariance, so no adaptive Metropolis pilot runs: dual averaging starts
        # from the draws of the start that the pilot chains would have started from (#235, #257:
        # the same variance and meeting times at a lower cost).
        target, d = self.target, modes.shape[1]
        alone = len(modes) == 1 and funnel is None
        t4 = MultivariateT(modes[0], UNIMODAL_PROPOSAL_SCALE * covs[0], df=4)
        start: Distribution
        if alone:
            start, strategy = Normal(modes[0], UNIMODAL_START_SCALE * covs[0]), "unimodal"
            independence, weights = Independence(t4), UNIMODAL_WEIGHTS
        else:
            proposal = MixtureStudentT.from_modes(
                target, modes, covs=covs, scale=MODE_SCALE, weight_floor=WEIGHT_FLOOR
            )
            start = MixtureStudentT(modes, MODE_SCALE * covs, weights=proposal.weights, df=None)
            independence, weights = Independence(proposal), MULTIMODAL_WEIGHTS
            strategy = "multimodal"
        starts = _chain_starts(start, self.root, 1)[:, 0]
        # A draw of density 0, as where a bounded support cuts the Laplace start, may never
        # move and would drive the step size to 0: it starts at the mode instead, and so does
        # one where a finite penalty stands for it.
        starts[outside_support(target, starts, modes[0])] = modes[0]
        generator = replicate_generator(self.plan_root, TUNING, 1)
        x = np.array([draw(start, generator, d) for _ in range(WARMUP_CHAINS)])
        x[outside_support(target, x, modes[0])] = modes[0]
        kernel: Kernel | None = None
        try:
            mala = MALA(cov=covs[0])._with_tuned_step_size(target, starts, self.root, strict=alone)
            # At one mode, chains of MALA alone check the fit below. The independence component
            # can move a chain in time for the check even where it is accepted too seldom to serve.
            kernel = mala if alone else Mixture([mala, independence], weights)
        except _StepSizeError:
            if len(modes) > 1 and funnel is None:
                raise
            if funnel is not None:  # the proposal over the modes still reaches them
                self.notes.append("no step size fits at the modes, which a proposal alone visits")
                kernel = independence
        misfit = kernel is None
        if kernel is not None:
            if funnel is not None:
                kernel = Mixture([kernel, funnel[0]], BESIDE_MODES)
                x[1::2] = [draw(funnel[2], generator, d) for _ in x[1::2]]
            states, stuck = self.warmup(kernel, x)
            misfit = bool(stuck.any())
            if misfit and alone:
                # The independence component frees these chains, soon where its proposal fits well.
                fit = _measure(target, t4, _draws(t4, FIT_DRAWS, generator))
                misfit = fit.effective < GOOD_FIT
        if kernel is None or (misfit and alone):
            # The Laplace fit reaches places that its own steps hardly leave.
            self.notes.append("the Gaussian at the mode is not the target's shape")
            return None
        if alone and self.partial is not None:
            # Where the fit stands, the chains can still hardly visit the funnel's neck.
            funnel = self._companion(self.partial, points)
            if funnel is not None:
                return self.laplace(modes, covs, points, funnel)
        if alone:
            kernel = Mixture([kernel, independence], weights)
        elif misfit or funnel is not None:
            start = self.start(states, stuck)
        return kernel, TuningReport(modes[0], covs[0]), start, strategy

    def scales(
        self, found: tuple[FloatArray, FloatArray] | None, points: FloatArray
    ) -> tuple[_Plan | None, _Tuned | None]:
        # The strategy of a warp for the scales of other coordinates, where no mode was found
        # or one whose Gaussian fits the target poorly: a Laplace block, then one funnel's
        # exponential scaling; None where the Gaussian fits, or neither serves. Then, with
        # several modes, or one beside a funnel's neck, the kernel, the report and the start
        # through a funnel's warp to use beside the modes, or None.
        if found is not None and (len(found[0]) > 1 or self.neck):
            warp, whole = _find_exponential_warp(self.target, points)
            funnel = None if warp is None else self._companion(warp, points)
            if funnel is not None and whole:
                self.neck = ""  # the warp reaches it
            return None, funnel
        generator = replicate_generator(self.plan_root, TUNING, BLOCK_STREAM + 1)
        plain = _NO_FIT
        if found is not None:
            normal = MultivariateT(found[0][0], found[1][0], df=None)
            plain = _measure(self.target, normal, _draws(normal, FIT_DRAWS, generator))
            if plain.effective >= GOOD_FIT:
                return None, None
        plan = self._laplace_block(plain, points, generator)
        if plan is not None:
            return plan, None
        warp, whole = _find_exponential_warp(self.target, points)
        if warp is not None and whole:
            funnel = self._funnel(warp, points)
            return None if funnel is None else (*funnel, "warped_exponential"), None
        if plain.effective < POOR_FIT:
            self.partial = warp
        return None, None

    def _laplace_block(
        self, plain: _Fit, points: FloatArray, generator: np.random.Generator
    ) -> _Plan | None:
        # The strategy of a block close to Gaussian given a few drivers; None where its warp
        # fits no better than the Gaussian at the mode, whose fit is plain.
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

    def _funnel(self, warp: ExponentialScaleWarp, points: FloatArray) -> _Tuned | None:
        # The kernel, the report and the start through the warp of a funnel, or None.
        warped = self.warped(warp, warp.shifts, points)
        if warped is not None:
            self.notes.append(f"found {warp!r} from gradient probes at {len(points)} draws")
        return warped

    def _companion(self, warp: ExponentialScaleWarp, points: FloatArray) -> _Tuned | None:
        # The same for use beside the modes, which serve without it: the user's function can
        # raise, or return NaN, where the warp's chains go.
        try:
            return self._funnel(warp, points)
        except (ValueError, ArithmeticError) as error:
            self.fallbacks.append(f"found {warp!r}, through which {type(error).__name__}: {error}")
            return None

    def _noted(
        self,
        plan: _Plan | None,
        warp: Warp | None,
        reason: str,
    ) -> _Plan | None:
        # The plan through a Laplace block warp, or None, after a note of which.
        if plan is None:
            unusable = "" if warp is None else "it cannot be used: "
            self.notes.append(f"no Laplace block warp: {unusable}{reason}")
            return None
        self.notes.append(f"found {warp!r}: {reason}")
        return plan

    def after_warm_up(self, starts: FloatArray, detect_warps: bool) -> _Plan | None:
        # The strategy where no warp was found and no mode whose Gaussian fits: a warm-up of
        # Hamiltonian chains goes toward the target's bulk, and a Laplace block warp is looked
        # for there. Without one, more such chains fit a kernel from its last states. Unless it
        # leaves out a place where chains were, a warp is used even if that kernel's pairs meet
        # soon: they can where it hardly visits the tail of a scale. None, with the fallback
        # recorded, where the density or its gradient cannot be used on the way, or no step size
        # can.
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
            careful = functools.cache(lambda: self._careful(states, SOON_LEAPFROGS))
            if detect_warps and last.shape[1] > 1:
                plan = self._block_in_the_bulk(states, log_probs, generator, careful)
                if plan is not None:
                    return plan
            kernel, note, report = self._without_warp(states, careful)
            x = last[np.arange(WARMUP_CHAINS) % len(last)]
            start = self.start(*self.warmup(kernel, x))
            self.notes.append(note)
            return kernel, report, start, "pilot"
        except (ValueError, ArithmeticError) as error:
            self.fallbacks.append(
                f"could not fit a kernel after a warm-up ({type(error).__name__}: {error})"
            )
            return None

    def _block_in_the_bulk(
        self,
        states: FloatArray,
        log_probs: FloatArray,
        generator: np.random.Generator,
        careful: Callable[[], tuple[Kernel, str, TuningReport]],
    ) -> _Plan | None:
        # The strategy of a Laplace block found from the states of a warm-up and their
        # log-densities, or None. careful gives a kernel without one.
        late = -len(states) // 4
        typical = np.median(log_probs[late:], axis=0)
        # Some chains may still be on their way: the checks, and a later fit of the mean and the
        # variances, use the higher half.
        ends = states[[late, -1]]
        points = np.concatenate(ends[:, typical >= np.median(typical)])
        soon = functools.cache(lambda: self.meets_soon(careful, states[-1]))
        try:
            seen = np.concatenate([points, states[-1]])
            warp, reason, fit = _laplace_block_from_draws(
                self.target, np.concatenate(ends), seen, generator, soon
            )
            against = ""
            if warp is not None and fit.acceptance < RARELY:
                against = "its fit is poor"
            elif warp is not None and self._misses(warp, fit, states[late:], log_probs[late:]):
                against = "it leaves out a place where the warm-up's chains were"
            if against:
                fit, reason = fit._replace(effective=0.0), f"{against}: {reason}"
                if soon():
                    warp, reason = None, f"pairs meet soon without it, and {reason}"
            plan = None if warp is None else self._through(warp, fit, points, generator)
        except (ValueError, ArithmeticError) as error:
            plan, warp, reason = None, None, f"the search raised {type(error).__name__}: {error}"
        return self._noted(plan, warp, f"after a warm-up, {reason}")

    def _misses(self, warp: Warp, fit: _Fit, states: FloatArray, log_probs: FloatArray) -> bool:
        # Whether a warp that fits its own draws leaves out a place where the chains of a
        # warm-up are, as the rest of a density around a narrow peak: its draws cannot show
        # that. A chain there would wait for more than SOON proposals on average, were their
        # mean weight the one that the draws show. With an effective share s, a draw of the
        # target has more than t times the mean weight with a probability of at most 1 / (s t),
        # by Markov's inequality, so here of 0.002, and so more than 1 in 16 of the states are
        # there with one of at most 0.03. Fewer may lie far out in a tail. The draws of a fit
        # that is not good have such weights all over the target.
        if fit.effective < GOOD_FIT:
            return False
        # A warp takes the memory of a matrix per state.
        each = math.ceil(len(states) / 80)
        states, log_probs = states[::each], log_probs[::each]
        u = warp.x_to_u(states.reshape(-1, states.shape[-1]))
        normal = MultivariateT(np.zeros(u.shape[1]), np.eye(u.shape[1]), df=None)
        log_w = log_probs.ravel() + warp.log_det_jacobian(u) - normal.log_density(u)
        outside = log_w - fit.log_mass > math.log(SOON)
        return bool(outside.mean() > 1 / WARM_CHAINS)

    def meets_soon(
        self, careful: Callable[[], tuple[Kernel, str, TuningReport]], x: FloatArray
    ) -> bool:
        # Whether nearly all pairs of chains of the kernel that careful gives, or where its steps
        # would be too small of MALA and an independence proposal, meet soon from each two
        # neighboring rows of x: not where there is one row, or where neither can be tuned.
        n = len(x)
        if n < 2:
            return False
        try:
            try:
                kernel, *_ = careful()
            except _StepSizeError:
                kernel, _ = self._piloted(x)
        except (ValueError, ArithmeticError):
            return False
        draws = tuning_draws(self.plan_root, n, BLOCK_STREAM + 3)
        first = kernel.init_state(self.target, x)
        second = kernel.init_state(self.target, np.roll(x, 1, axis=0))
        met = np.zeros(n, dtype=bool)
        last = self.target.n_grad + 2 * n * SOON
        for _ in range(SOON):
            if self.target.n_grad >= last:
                break
            first, second = kernel.coupled_step(self.target, first, second, draws)
            met |= (first.x == second.x).all(axis=1)
            if met.mean() >= SOON_SHARE:
                return True
        return False

    def _through(
        self,
        warp: Warp,
        fit: _Fit,
        points: FloatArray,
        generator: np.random.Generator,
    ) -> _Plan | None:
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
            tried.append((_weigh(log_w).log_overlap, proposal, u, log_w))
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
                caught = _wait(log_f, fitted, starts[inside], log_p[inside]) > LONGEST_WAIT / 2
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
            if beside is None and not fit.effective:
                # A warp that a check refused does not serve alone.
                return None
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

    def _without_warp(
        self, states: FloatArray, careful: Callable[[], tuple[Kernel, str, TuningReport]]
    ) -> tuple[Kernel, str, TuningReport]:
        # The kernel where no warp is used, a note that says what it is and its report, from
        # the states of the chains of a warm-up: the one that careful gives, or one of longer
        # trajectories where it cannot, or MALA and an independence proposal, tuned on
        # adaptive Metropolis chains, where no trajectories can be tuned, as at an edge of the
        # support, which rejects whole ones.
        try:
            try:
                return careful()
            except _StepSizeError:
                return self._careful(states, CAREFUL_LEAPFROGS)
        except (ValueError, ArithmeticError) as error:
            note = (
                "no warp is used, and Hamiltonian trajectories could not be tuned "
                f"({type(error).__name__}: {error}): the kernel is MALA and an independence "
                "proposal"
            )
            kernel, report = self._piloted(states[-1])
            return kernel, note, report

    def _piloted(self, x: FloatArray) -> tuple[Kernel, TuningReport]:
        # MALA and an independence proposal, tuned on adaptive Metropolis chains from the rows
        # of x. These come from a fit or a warm-up, so their width says nothing of the user's.
        kernel, report = _mixture().tune(self.target, Empirical(x), self.root)
        return kernel, replace(cast(TuningReport, report), initial_width=None)

    def _careful(self, states: FloatArray, most: int) -> tuple[Kernel, str, TuningReport]:
        # Hamiltonian trajectories of two lengths, MALA and an independence proposal, with small
        # steps. It raises where a whole trajectory would take more than the most leapfrog steps;
        # MALA with such steps would hardly move its chains either.
        pilot = self._hamiltonian_pilot(states, most)
        starts = pilot.samples[:N_CHAINS, -1]
        step_size = self._steady(HMC(cov=pilot.cov), starts, CAREFUL_ACCEPTANCE[0], most).step_size
        whole = HMC(step_size, cov=pilot.cov)
        half = HMC(step_size, math.ceil(cast(int, whole.n_steps) / 2), cov=pilot.cov)
        mala = self._steady(MALA(cov=pilot.cov), starts, CAREFUL_ACCEPTANCE[1], most)
        kernel, report = Mixture([half, whole, mala, Independence()], CAREFUL_WEIGHTS).tune(
            self.target, None, self.root, pilot=pilot
        )
        note = (
            f"no warp is used: {CAREFUL_WEIGHTS[0] + CAREFUL_WEIGHTS[1]:.0%} of the steps are "
            f"Hamiltonian trajectories of {half.n_steps} or {whole.n_steps} leapfrog steps"
        )
        if len(pilot.samples) < WARMUP_CHAINS:
            note += (
                f"; {WARMUP_CHAINS - len(pilot.samples)} of the {WARMUP_CHAINS} chains that its "
                "covariance comes from never moved and are left out"
            )
        return kernel, note, cast(TuningReport, report)

    def _hamiltonian_pilot(self, states: FloatArray, most: int) -> PilotRun:
        # Hamiltonian chains from the last of the states, whitened by the covariance of the
        # last quarter of them, and again by their own from where they ended while they
        # disagree, but less each time, as where a rotated target's scales are far apart. Several
        # modes keep them apart however often. In many dimensions this costs far less than an
        # adaptive Metropolis pilot, and fits as well.
        x = states[-1][np.arange(WARMUP_CHAINS) % states.shape[1]]
        cov = _shrunk_cov(states[-len(states) // 4 :].reshape(-1, states.shape[2]))
        draws = tuning_draws(self.plan_root, len(x), BLOCK_STREAM + 3 + WARM_CHAINS)
        best, smallest = None, np.inf
        for _ in range(CAREFUL_ROUNDS):
            try:
                kernel = self._steady(HMC(cov=cov), x[:N_CHAINS], 0.8, most)
                kept, log_probs, acceptance = self._chains(
                    kernel, x, draws, CAREFUL_STEPS, CAREFUL_STEPS // 4
                )
                # A chain that never moved says nothing of the target's shape.
                moved = (kept != kept[0]).any(axis=(0, 2))
                if not moved.any():
                    raise ValueError("no Hamiltonian chain moved")
            except (ValueError, ArithmeticError):
                if best is None:
                    raise
                break
            kept, log_probs, acceptance = kept[:, moved], log_probs[:, moved], acceptance[moved]
            # No width of a start is known here, for which variances of 0 stand.
            pilot = PilotRun(
                kept.swapaxes(0, 1), log_probs.T, acceptance, CAREFUL_STEPS, np.zeros(x.shape[1])
            )
            largest = np.nan_to_num(pilot.rhat.max(), nan=np.inf)
            if best is not None and largest >= smallest:
                break
            best, smallest = pilot, largest
            if largest <= np.sqrt(2):
                break
            x, cov = kept[-1][np.arange(WARMUP_CHAINS) % kept.shape[1]], pilot.cov
        return cast(PilotRun, best)

    def _steady(self, kernel: HMC | MALA, starts: FloatArray, acceptance: float, most: int) -> Any:
        # The kernel, for HMC that of one leapfrog step, with a step size tuned from starts.
        leapfrog = kernel._leapfrog if isinstance(kernel, HMC) else kernel
        return leapfrog._with_tuned_step_size(
            self.target,
            starts,
            self.root,
            strict=True,
            acceptance=acceptance,
            least=1 / most,
        )

    def _chains(
        self, kernel: Kernel, x: FloatArray, draws: Draws, n_steps: int, burn: int
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        # Uncoupled chains of a kernel from the rows of x: their states after the first burn
        # steps, of shape (steps, chains, d), the log-densities, and each chain's acceptance.
        state = kernel.init_state(self.target, x)
        kept, log_probs, accepted = [], [], np.zeros(len(x))
        for step in range(n_steps):
            state, acceptance = kernel.step(self.target, state, draws)
            if step >= burn:
                kept.append(state.x.copy())
                log_probs.append(state.log_prob.copy())
                accepted += acceptance
        return np.asarray(kept), np.asarray(log_probs), accepted / len(kept)

    def _beside(self, x: FloatArray) -> Kernel | None:
        # Hamiltonian Monte Carlo without a warp, its step size tuned from the first of the
        # states x. A chain where a warp fits badly, as past the end of its grid, hardly moves
        # through it, and a run that misses such a place has error bars that are too small. The
        # number of leapfrog steps is given: where the step size collapses, as at an edge of
        # the support, the default would grow. None, with a note, where it cannot be tuned.
        try:
            cov = _shrunk_cov(x)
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
    ) -> _Tuned | None:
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
        states, *_ = self._chains(tuned, x, draws, WARMUP_STEPS, WARMUP_BURN)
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


def _shrunk_cov(x: FloatArray) -> FloatArray:
    # The covariance of the rows of x, some of its diagonal in place of the noise off it.
    cov: FloatArray = np.atleast_2d(np.cov(x, rowvar=False))
    return cov + SHRINKAGE * (np.diag(np.diag(cov)) - cov)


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
    # independence kernel leaves them, each at most LONGEST_WAIT. The log weights are those of
    # draws of its proposal.
    change = _finite(log_w)[:, None] - (log_probs - proposal.log_density(states))
    accepted = np.exp(np.minimum(change, 0.0)).mean(axis=0)
    return float((1 / np.maximum(accepted, 1 / LONGEST_WAIT)).mean())


def _finite(log_w: FloatArray) -> FloatArray:
    # Log weights with a NaN, as of a density that is NaN, counted as zero density.
    out: FloatArray = np.nan_to_num(log_w, nan=-np.inf)
    return out


def _draws(dist: MultivariateT, n: int, generator: np.random.Generator) -> FloatArray:
    return np.array([dist.rvs(random_state=generator) for _ in range(n)])


def _mixture() -> Kernel:
    return Mixture([MALA(), Independence()], WARPED_WEIGHTS)
