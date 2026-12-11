"""The automatic mode: a kernel and an initial distribution chosen from the target's shape."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from telescopic._random import (
    TUNING,
    Draws,
    namespace_seed,
    replicate_generator,
    root_seed,
    tuning_draws,
)
from telescopic._types import Distribution, FloatArray, Seed, flag, integer
from telescopic.initial import Empirical, Normal, as_initial
from telescopic.kernels import (
    MALA,
    Independence,
    Kernel,
    Mixture,
    MixtureStudentT,
    MultivariateT,
    RandomWalk,
    State,
)
from telescopic.kernels.independence import _locations
from telescopic.target import Target
from telescopic.tuning import (
    SEPARATION,
    PilotRun,
    TuningReport,
    _chain_starts,
    _distance,
    _mode_starts,
    find_modes,
    laplace_covariance,
)
from telescopic.warnings import InputWarning, warn
from telescopic.warps import (
    Pullback,
    Warp,
    _detect_gaussian_block,
    _PullbackTarget,
    detect_exponential_warp,
    detect_polynomial_shear,
)

__all__ = ["Auto"]

# The constants below are those of the planner of pull request #220 by biprateep,
# except where pull request #247 records a change.
# A mode the search found is dropped when its Laplace mass is below e^-10 times the
# largest; a supplied mode is always kept.
MASS_DROP = 10.0
# A mode found where the largest curvature times the median variance of the draws
# exceeds 1e7, where the probes find a funnel, is its neck (#220's singular-neck test).
# One where the smallest is below 1e-7 is too flat for a Laplace fit (#256).
NECK_CURVATURE = 1e7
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
# The spike check of the Gaussian block warp draws from the replicate of the tuning
# namespace after those of the warmup's start (1) and its chains (2 to 33).
BLOCK_STREAM = 2 + WARMUP_CHAINS


class Auto(Kernel):
    r"""Chooses a kernel and an initial distribution from the shape of the target.

    ``kernel="auto"``, the default, or ``kernel=Auto(...)``, makes this choice the
    sampler's first tuning step. From draws of the initial distribution given,
    :math:`\pi_0`, it chooses one of six strategies:

    1. ``"random_walk"``, for a target without a gradient: random-walk Metropolis,
       tuned as for ``kernel="rwmh"``, from :math:`\pi_0`.
    2. ``"warped_block"``: in 2 or more dimensions, when
       :func:`~telescopic.warps.detect_gaussian_block_warp` finds every coordinate but
       one jointly Gaussian given that one at the draws, as the effects of a
       hierarchical model given its scale, a mixture of MALA (weight 0.85) and an
       independence proposal (0.15) run through the
       :class:`~telescopic.warps.GaussianBlockWarp`, as a
       :class:`~telescopic.warps.Pullback`.
    3. ``"warped_exponential"``: otherwise in 2 or more dimensions, when
       :func:`~telescopic.warps.detect_exponential_warp` finds a funnel's exponential
       scaling at the draws, the same mixture through that warp.
    4. ``"warped_shear"``: in 2 or more dimensions, when the target has one mode and
       :func:`~telescopic.warps.detect_polynomial_shear` finds a curved ridge there, the
       same mixture through the shear.
    5. ``"multimodal"``: with several modes, a mixture of MALA with the Laplace
       covariance of the mode of largest mass (weight 0.55) and an independence
       proposal over all the modes
       (:meth:`~telescopic.kernels.MixtureStudentT.from_modes`, weight 0.45).
    6. ``"unimodal"``: with one mode, MALA with its Laplace covariance, mixed up to 8
       dimensions with a Student-:math:`t_4` independence proposal at the mode.

    The modes are those of :func:`~telescopic.tuning.find_modes` from the draws of
    :math:`\pi_0`, together with the modes given. A mode whose basin holds none of these
    draws is missed, often without a warning: the pairs then meet within the modes found, and
    the estimates can be confidently wrong. Supply the modes you know.

    The fitted initial distribution replaces :math:`\pi_0` for the pilot pairs and the
    replicates: a Gaussian at 1.3 times the Laplace covariance of the one mode, a
    Gaussian mixture over the modes at 1.25 times theirs with the proposal's weights,
    or, through a warp, the last 20 states of 32 uncoupled chains of the tuned kernel
    run for 25 steps. :math:`\pi_0` serves only to inspect the target, to tune the
    kernel of a random walk and to replace a draw of a warp's start where the density
    is zero. For ``"unimodal"`` and ``"multimodal"``, the Laplace covariance is MALA's,
    and its step size is tuned by dual averaging from 4 draws of the fitted start, a
    draw of density zero replaced by the mode, without adaptive Metropolis pilot chains
    (:class:`~telescopic.tuning.TuningReport` gives the fields this leaves unset). The
    other strategies tune every unset
    parameter as the kernel's own ``tune`` does: the random walk's covariance, and
    through a warp MALA's covariance and the independence proposal, from adaptive
    Metropolis pilot chains, then MALA's step size by dual averaging.

    When a strategy fails, it falls back and emits an
    :class:`~telescopic.warnings.InputWarning` naming the strategy it uses instead: a
    warp that maps a draw of :math:`\pi_0` to a point that is not finite gives way to the
    mode search; a found mode whose largest curvature times the median variance of the
    draws exceeds :math:`10^7`, where the gradient probes also find a funnel, is dropped
    as a funnel's neck, and one whose smallest is below :math:`10^{-7}` as too flat for
    its Laplace start; and a mode search left with no mode, with none given, gives way
    to ``"random_walk"``. A Gaussian block whose warp the detector refuses because more
    than :math:`10^{-6}` of the driver's mass lies beyond its grid's refined cells warns
    too, with a :class:`~telescopic.warnings.ConvergenceWarning` from
    :func:`~telescopic.warps.detect_gaussian_block_warp`: the strategies after it gave
    invalid intervals for the driver on such targets. Whenever the detector fitted a
    warp, accepted or not, the report's ``marginal`` holds its marginal of the driver at
    up to three quantiles, and the run warns when its estimates miss it
    (:func:`~telescopic.diagnostics.issues`). An error in tuning the chosen
    kernel raises, as it does for that kernel given directly.

    It draws only from the tuning namespace of the seed, so the estimates stay
    unbiased, and it is deterministic under the seed: :meth:`CoupledSampler.resume
    <telescopic.CoupledSampler.resume>` chooses again and compares the kernel with the
    result's. Its evaluations of the target, like tuning's, are not counted in the
    result's ``n_log_prob`` and ``n_grad``; its notes give their number.

    Parameters
    ----------
    modes : array_like, shape (k, d), optional
        Modes of the target, local maxima of :math:`\pi` in the interior of its
        support, kept in addition to those the search finds. They need the gradient.
        With ``lower`` or ``upper`` they are given in the target's coordinates.
    max_modes : int
        The most modes the search keeps, at least 1; the modes given are kept besides.
    detect_warps : bool
        Whether to look for a Gaussian block, an exponential or a shear warp. The first
        two are looked for only when no modes are given; with ``lower`` or ``upper``,
        none is.

    Notes
    -----
    The choice costs the draws of :math:`\pi_0`, ``min(16, max(8, 2d))`` of them, and
    for a target with a gradient: :math:`n(2d + 1)` gradient evaluations at the
    :math:`n` draws and :math:`2(d + 1)` for the block detector, and when the
    curvature of the quadratic coordinates changes, up to :math:`(d + 1)^2` per test
    of the block, and when it finds one, :math:`d` per node of the driver's grid, which
    had 50 to 2,000 nodes on the targets measured, and 960 log-density evaluations for
    its spike check;
    :math:`3d` gradient evaluations per candidate driver of the exponential warp,
    the L-BFGS-B searches of :func:`~telescopic.tuning.find_modes`
    from these draws, :math:`2d` per mode given, the shear probe's at one mode, and
    through a warp the 32 chains of 25 steps. The kernel's tuning follows: for
    ``"unimodal"`` and ``"multimodal"``, the 1000 steps of dual averaging on 4 chains;
    otherwise the kernel's own ``tune``, whose adaptive Metropolis pilot runs
    :math:`\max(2000, 200d, 10d^2)` steps on 4 chains first.

    The strategies, their constants and the fitted starts are those of the planner of
    Biprateep Dey (pull request #220 of telescopic), without its own pilot, its control
    variates, its step-size scan and its strategy for singular necks.

    Examples
    --------
    The bimodal example target has modes at -4 and 4. An initial distribution near 4
    alone finds only that mode, so the other is given:

    >>> from telescopic import examples, sample
    >>> from telescopic.initial import Normal
    >>> from telescopic.auto import Auto
    >>> example = examples.mixture()
    >>> result = sample(
    ...     example.log_prob, Normal([10.0], [[1.0]]), grad=example.grad,
    ...     kernel=Auto(modes=[[-4.0]]), n_replicates=50, vectorize=True, rng=0,
    ... )
    >>> result.tuning.strategy
    'multimodal'
    """

    def __init__(
        self,
        modes: npt.ArrayLike | None = None,
        max_modes: int = 6,
        detect_warps: bool = True,
    ) -> None:
        self.modes = None if modes is None else _locations("modes", modes)
        self.max_modes = integer("max_modes", max_modes, minimum=1)
        self.detect_warps = flag("detect_warps", detect_warps)

    @property
    def is_tuned(self) -> bool:
        return False

    @property
    def ndim(self) -> int | None:
        return None if self.modes is None else self.modes.shape[1]

    def check_target(self, target: Target) -> None:
        super().check_target(target)
        if self.modes is not None and not target.has_grad:
            raise ValueError(
                "Auto(modes=...) fits a covariance at each mode from the gradient of "
                "log_prob: pass grad= or log_prob_and_grad="
            )

    def tune(
        self,
        target: Target,
        initial: Any,
        rng: Seed = None,
        *,
        pilot: PilotRun | None = None,
    ) -> tuple[Kernel, TuningReport]:
        """Choose a kernel and an initial distribution, then tune the kernel.

        Parameters
        ----------
        target : Target
            Checked with :meth:`check_target` before the choice.
        initial
            :math:`\\pi_0`: an object with ``rvs(random_state=generator)``, a callable
            ``initial(rng)`` or an array of points of shape ``(n, d)``, as for
            :func:`telescopic.initial.as_initial`.
        rng : None, int, numpy.random.SeedSequence or numpy.random.Generator
            Seed of the tuning: the choice draws below its tuning namespace, apart from
            the streams of the chosen kernel's own tuning.
        pilot : None
            Not accepted: Auto chooses its own kernel, so it cannot share a
            mixture's pilot.

        Returns
        -------
        kernel : Kernel
            The chosen kernel, tuned.
        report : TuningReport
            The chosen kernel's report, with the strategy, the notes and the fitted
            initial distribution, whose ``initial`` is ``None`` for ``"random_walk"``.

        Raises
        ------
        ValueError
            If ``pilot`` is given, if ``modes`` has another dimension than the draws
            of ``initial``, if every draw of ``initial`` has log-density ``-inf``,
            if the negative Hessian at a mode given is not positive definite to
            working precision (:func:`~telescopic.tuning.laplace_covariance`), or if
            a chain of dual averaging accepts no proposal.
        """
        if pilot is not None:
            raise ValueError(
                "Auto chooses its own kernel and cannot be tuned on a shared pilot: "
                "use it as the sampler's kernel, not as a component of a Mixture"
            )
        self.check_target(target)
        root = root_seed(rng)
        # The choice's own streams: replicates of the tuning namespace below the seed of
        # that namespace, which the chosen kernel's tuning never reads.
        plan_root = namespace_seed(root, TUNING)
        dist = as_initial(initial)
        counts = target.n_log_prob, target.n_grad
        notes: list[str] = []
        fallbacks: list[str] = []
        marginal: list[tuple[int, FloatArray, FloatArray]] = []
        planned: tuple[Kernel, TuningReport | None, Distribution | None, str] | None
        if target.has_grad:
            planned = self._gradient_plan(
                target, dist, root, plan_root, notes, fallbacks, marginal
            )
        else:
            planned = None
            notes.append("the target has no gradient")
        if planned is None:
            planned = (*RandomWalk().tune(target, dist, root), None, "random_walk")
        tuned, report, start, strategy = planned
        if fallbacks:
            message = (
                "the automatic mode " + "; ".join(fallbacks) + f"; it uses the {strategy} strategy"
            )
            warn(message, InputWarning)
            notes.append(message)
        notes.append(
            f"choosing and tuning cost {target.n_log_prob - counts[0]:,} log-density and "
            f"{target.n_grad - counts[1]:,} gradient evaluations"
        )
        # Every strategy's kernel has a parameter to tune, so it has a report.
        report = cast(TuningReport, report)
        return tuned, replace(
            report,
            strategy=strategy,
            notes=tuple(notes),
            initial=start,
            marginal=marginal[0] if marginal else None,
        )

    def _gradient_plan(
        self,
        target: Target,
        dist: Distribution,
        root: Any,
        plan_root: Any,
        notes: list[str],
        fallbacks: list[str],
        marginal: list[tuple[int, FloatArray, FloatArray]],
    ) -> tuple[Kernel, TuningReport | None, Distribution, str] | None:
        # The tuned kernel, its report, the start and the strategy for a target with a
        # gradient; None to fall back to the random walk.
        points = _starts(target, dist, plan_root)
        d = points.shape[1]
        self.check_ndim(d)
        if self.detect_warps and self.modes is None and d >= 2:
            generator = replicate_generator(plan_root, TUNING, BLOCK_STREAM)
            block, reason, fitted = _detect_gaussian_block(target, points, generator)
            if fitted is not None:
                # The run checks its estimates against the driver's fitted marginal,
                # refused or not (#274, experiment 1).
                marginal.append(fitted)
            if block is None:
                notes.append(f"no Gaussian block warp: {reason}")
            else:
                notes.append(
                    f"found {block!r} from gradient probes at {len(points)} draws: {reason}"
                )
                # The pullback is N(0, I) to within the detector's checked fit, while the
                # driver's spline is only C1, so the pointwise Hessian at u = 0 can be
                # indefinite (#274).
                warped = _warped(
                    target, block, np.zeros(d), root, plan_root, points, fallbacks, cov=np.eye(d)
                )
                if warped is not None:
                    return (*warped, "warped_block")
            warp = detect_exponential_warp(target, points)
            if warp is not None:
                warped = _warped(target, warp, warp.shifts, root, plan_root, points, fallbacks)
                if warped is not None:
                    notes.append(f"found {warp!r} from gradient probes at {len(points)} draws")
                    return (*warped, "warped_exponential")
        found = self._modes(target, dist, plan_root, points, notes, fallbacks)
        if found is None:
            return None
        modes, covs = found
        if self.detect_warps and len(modes) == 1 and d >= 2:
            shear = detect_polynomial_shear(target, modes[0], np.linalg.inv(covs[0]), covs[0])
            if shear is not None:
                center = shear.x_to_u(modes[:1])[0]
                warped = _warped(target, shear, center, root, plan_root, points, fallbacks)
                if warped is not None:
                    notes.append(f"found {shear!r} from gradient probes at the mode")
                    return (*warped, "warped_shear")
        return _laplace(target, modes, covs, root)

    def _modes(
        self,
        target: Target,
        dist: Distribution,
        plan_root: Any,
        points: FloatArray,
        notes: list[str],
        fallbacks: list[str],
    ) -> tuple[FloatArray, FloatArray] | None:
        # The modes given and those found, in decreasing order of Laplace mass, with
        # their covariances; None when there are none.
        modes, covs = [], []
        for i, mode in enumerate([] if self.modes is None else self.modes):
            try:
                covs.append(laplace_covariance(target, mode))
            except ValueError as error:
                raise ValueError(f"modes[{i}]: {error}") from None
            modes.append(mode)
        given = len(modes)
        found: FloatArray = np.zeros((0, 0))
        found_covs: FloatArray = np.zeros((0, 0, 0))
        try:
            found, found_covs = find_modes(target, dist, plan_root, max_modes=self.max_modes)
        except ValueError as error:
            if not given:
                fallbacks.append(f"found no mode ({error})")
                return None
            notes.append(f"the search found no mode ({error})")
        # A funnel's neck is a true local maximum of extreme curvature; centering there
        # leaves the chains in the neck. The curvature alone would also drop a narrow
        # Gaussian mode, so the gradient probes must find the funnel too. A mode of
        # near-zero curvature, as at the mode of exp(-|x|^4), has a Laplace covariance
        # so wide that a start fitted there never meets.
        scale = float(np.median(np.var(points, axis=0))) if len(points) > 1 else 1.0
        low, high = np.linalg.eigvalsh(found_covs)[:, [0, -1]].T if len(found) else ([], [])
        neck = scale / np.asarray(low) > NECK_CURVATURE
        if neck.any() and detect_exponential_warp(target, points) is None:
            neck[:] = False
        flat = np.asarray(high) / scale > NECK_CURVATURE
        for dropped, kind in (
            (neck, "extreme curvature, a funnel's neck"),
            (flat, "near-zero curvature"),
        ):
            if dropped.any():
                fallbacks.append(
                    f"dropped {int(dropped.sum())} found mode{'' if dropped.sum() == 1 else 's'} "
                    f"of {kind}"
                )
        found, found_covs = found[~(neck | flat)], found_covs[~(neck | flat)]
        if not given and not len(found):
            return None
        precisions = [np.linalg.inv(cov) for cov in covs]
        for x, cov in zip(found, found_covs, strict=True):
            precision = np.linalg.inv(cov)
            # A mode found within SEPARATION local standard deviations of one given is
            # that mode, as find_modes merges its own optima.
            if not any(
                max(_distance(x - mode, other), _distance(x - mode, precision)) <= SEPARATION
                for mode, other in zip(modes[:given], precisions, strict=True)
            ):
                modes.append(x)
                covs.append(cov)
        mode_array, cov_array = np.asarray(modes), np.asarray(covs)
        log_mass = target.log_prob(mode_array) + 0.5 * np.linalg.slogdet(cov_array)[1]
        keep = (np.arange(len(modes)) < given) | (log_mass >= log_mass.max() - MASS_DROP)
        order = np.argsort(-np.where(keep, log_mass, -np.inf), kind="stable")[: keep.sum()]
        n_found = int(keep[given:].sum())
        given_text = f"{given} given and " if given else ""
        notes.append(
            f"{given + n_found} mode{'' if given + n_found == 1 else 's'}: {given_text}"
            f"{n_found} found by L-BFGS-B from {len(points)} draws of the initial distribution; "
            "a mode whose basin holds none of them is missed, often without a warning"
        )
        return mode_array[order], cov_array[order]

    def step(self, target: Target, state: State, draws: Draws) -> tuple[State, FloatArray]:
        raise ValueError(self._untuned)

    def coupled_step(
        self, target: Target, state_x: State, state_y: State, draws: Draws
    ) -> tuple[State, State]:
        raise ValueError(self._untuned)

    _untuned = "Auto chooses a kernel when tuned: tune it, or give it to CoupledSampler"

    def __repr__(self) -> str:
        modes = None if self.modes is None else self.modes.tolist()
        return f"Auto(modes={modes}, max_modes={self.max_modes}, detect_warps={self.detect_warps})"


def _starts(target: Target, dist: Distribution, plan_root: Any) -> FloatArray:
    # The draws of the initial distribution of finite density at which the warps are
    # probed: the starts of find_modes, from the same stream.
    points = _mode_starts(dist, plan_root)
    finite = target.log_prob(points) > -np.inf
    if not finite.any():
        raise ValueError(
            f"every one of the {len(points)} draws of the initial distribution that the "
            "automatic mode probes has log-density -inf: draw it inside the support of the target"
        )
    return points[finite]


def _laplace(
    target: Target, modes: FloatArray, covs: FloatArray, root: Any
) -> tuple[Kernel, TuningReport, Distribution, str]:
    # The tuned kernel, its report, the start and the strategy of the multimodal or the
    # unimodal strategy, from the modes in decreasing order of mass and their Laplace
    # covariances. The Laplace fit gives MALA's covariance, so no adaptive Metropolis
    # pilot runs: dual averaging starts from the draws of the start that the pilot chains
    # would have started from (#235, #257: the same variance and meeting times at a
    # lower cost).
    d = modes.shape[1]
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
    starts = _chain_starts(start, root, 1)[:, 0]
    # A draw of density 0, as where a bounded support cuts the Laplace start, may never
    # move and would drive the step size to 0: it starts at the mode instead.
    starts[target.log_prob(starts) == -np.inf] = modes[0]
    mala = MALA(cov=covs[0])._with_tuned_step_size(target, starts, root)
    kernel = Mixture([mala, *others], weights) if others else mala
    return kernel, TuningReport(modes[0], covs[0]), start, strategy


def _warped(
    target: Target,
    warp: Warp,
    center: FloatArray,
    root: Any,
    plan_root: Any,
    points: FloatArray,
    fallbacks: list[str],
    cov: FloatArray | None = None,
) -> tuple[Kernel, TuningReport | None, Distribution] | None:
    # The warped strategy: the kernel through the warp, tuned from a Gaussian in u about
    # center, of covariance cov or else the Laplace fit there, mapped to x, its report,
    # and the start of warmup draws; None, with the fallback recorded, when the warp
    # cannot be used.
    u_points = warp.x_to_u(points)
    if not np.isfinite(u_points).all():
        fallbacks.append(
            f"found {warp!r}, which maps a draw of the initial distribution to a point "
            "that is not finite"
        )
        return None
    pulled = _PullbackTarget(target, warp, cache=False)
    if not pulled.log_prob(center[None, :])[0] > -np.inf:
        center = np.median(u_points, axis=0)
    if cov is None:
        try:
            cov = laplace_covariance(pulled, center)
        except ValueError as error:
            fallbacks.append(f"found {warp!r}, but in its unwarped coordinates {error}")
            return None
    generator = replicate_generator(plan_root, TUNING, 1)
    u = (
        center
        + generator.standard_normal((WARMUP_CHAINS, len(center))) @ np.linalg.cholesky(cov).T
    )
    with np.errstate(over="ignore", invalid="ignore"):
        x = warp.u_to_x(u)
    # A start of density 0, or not finite, is replaced by a draw of the initial
    # distribution.
    outside = ~np.isfinite(x).all(axis=1)
    outside[~outside] = target.log_prob(x[~outside]) == -np.inf
    x[outside] = points[generator.integers(len(points), size=int(outside.sum()))]
    kernel = Pullback(Mixture([MALA(), Independence()], WARPED_WEIGHTS), warp)
    tuned, report = kernel.tune(target, Empirical(x), root)
    draws = tuning_draws(plan_root, WARMUP_CHAINS, 2)
    state = tuned.init_state(target, x)
    kept = []
    for step in range(WARMUP_STEPS):
        state, _ = tuned.step(target, state, draws)
        if step >= WARMUP_BURN:
            kept.append(state.x.copy())
    return tuned, report, Empirical(np.concatenate(kept))
