"""The planner: a kernel and an initial distribution chosen from the shape of the target."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from telescopic._random import (
    TUNING,
    Draws,
    Streams,
    namespace_seed,
    replicate_generator,
    root_seed,
)
from telescopic._types import Distribution, FloatArray, Seed, flag, integer, real_array
from telescopic.initial import Empirical, Normal, as_initial, draw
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
from telescopic.target import Target
from telescopic.tuning import SEPARATION, PilotRun, TuningReport, find_modes, laplace_covariance
from telescopic.warnings import InputWarning, warn
from telescopic.warps import Pullback, Warp, detect_exponential_warp, detect_polynomial_shear

__all__ = ["Planner"]

# The constants below are those of the planner of pull request #220 by biprateep,
# except where pull request #247 records a change.
# A mode the search found is dropped when its Laplace mass is below e^-10 times the
# largest; a supplied mode is always kept.
MASS_DROP = 10.0
# A mode found where the largest curvature times the median variance of the draws
# exceeds 1e7 is a funnel's neck, not a mode to center on (#220's singular-neck test).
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


class Planner(Kernel):
    r"""Chooses a kernel and an initial distribution from the shape of the target.

    ``CoupledSampler(..., kernel=Planner())``, or ``kernel="plan"``, makes the planner the
    sampler's first tuning step. It inspects the target from draws of the initial
    distribution given, :math:`\pi_0`, and chooses one of five strategies:

    1. ``"random_walk"``, for a target without a gradient: random-walk Metropolis,
       tuned as for ``kernel="rwmh"``, from :math:`\pi_0`.
    2. ``"warped_exponential"``: when
       :func:`~telescopic.warps.detect_exponential_warp` finds a funnel's exponential
       scaling at the draws, a mixture of MALA (weight 0.85) and an independence
       proposal (0.15) run through the warp, as a :class:`~telescopic.warps.Pullback`.
    3. ``"warped_shear"``: when the target has one mode and
       :func:`~telescopic.warps.detect_polynomial_shear` finds a curved ridge there, the
       same mixture through the shear.
    4. ``"multimodal"``: with several modes, a mixture of MALA with the Laplace
       covariance of the mode of largest mass (weight 0.55) and an independence
       proposal over all the modes
       (:meth:`~telescopic.kernels.MixtureStudentT.from_modes`, weight 0.45).
    5. ``"unimodal"``: with one mode, MALA with its Laplace covariance, mixed up to 8
       dimensions with a Student-:math:`t_4` independence proposal at the mode.

    The modes are those of :func:`~telescopic.tuning.find_modes` from the draws of
    :math:`\pi_0`, together with the modes given. A mode whose basin holds none of these
    draws is missed, often without a warning: the pairs then meet within the modes found, and
    the estimates can be confidently wrong. Supply the modes you know.

    The fitted initial distribution replaces :math:`\pi_0` for the pilot pairs and the
    replicates: a Gaussian at 1.3 times the Laplace covariance of the one mode, a
    Gaussian mixture over the modes at 1.25 times theirs with the proposal's weights,
    or, through a warp, the last 20 states of 32 uncoupled chains of the tuned kernel
    run for 25 steps. :math:`\pi_0` serves only to inspect the target and to tune the
    kernel of a random walk or a warp. Every unset parameter is then tuned as the
    kernel's own ``tune`` does: MALA's step size by dual averaging, its covariance
    through a warp and the warped independence proposal from adaptive Metropolis pilot
    chains.

    When a strategy fails, the planner falls back and emits an
    :class:`~telescopic.warnings.InputWarning` naming the strategy it uses instead: a warp that
    maps a draw of :math:`\pi_0` to a point that is not finite gives way to the mode
    search, a found mode whose largest curvature times the median variance of the draws
    exceeds :math:`10^7`, a funnel's neck, is dropped, and a mode search left with no
    mode, with none given, gives way to ``"random_walk"``. An error in tuning the chosen
    kernel raises, as it does for that kernel given directly.

    The planner draws only from the tuning namespace of the seed, so the estimates stay
    unbiased, and it is deterministic under the seed: :meth:`CoupledSampler.resume
    <telescopic.CoupledSampler.resume>` plans again and compares the kernel with the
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
        Whether to look for an exponential or a shear warp. The exponential warp is
        looked for only when no modes are given; with ``lower`` or ``upper``, neither is.

    Notes
    -----
    The planning costs the draws of :math:`\pi_0`, ``min(16, max(8, 2d))`` of them, and
    for a target with a gradient: :math:`3d` gradient evaluations per candidate driver of
    the exponential warp, the L-BFGS-B searches of :func:`~telescopic.tuning.find_modes`
    from these draws, :math:`2d` per mode given, the shear probe's at one mode, and
    through a warp the 32 chains of 25 steps. The kernel's own tuning follows.

    The strategies, their constants and the fitted starts are those of the planner of
    Biprateep Dey (pull request #220 of telescopic), without its own pilot, its control
    variates, its step-size scan and its strategy for singular necks.

    Examples
    --------
    The bimodal example target has modes at -4 and 4. An initial distribution near 4
    alone finds only that mode, so the other is given:

    >>> from telescopic import examples, sample
    >>> from telescopic.initial import Normal
    >>> from telescopic.planning import Planner
    >>> example = examples.mixture()
    >>> result = sample(
    ...     example.log_prob, Normal([10.0], [[1.0]]), grad=example.grad,
    ...     kernel=Planner(modes=[[-4.0]]), n_replicates=50, vectorize=True, rng=0,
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
        self.modes: FloatArray | None = None
        if modes is not None:
            array = real_array("modes", modes, "real numbers of shape (k, d)")
            if array.ndim != 2 or array.size == 0 or not np.isfinite(array).all():
                raise ValueError(
                    f"modes must be finite with shape (k, d), k >= 1 and d >= 1, not "
                    f"shape {array.shape}"
                    + ("" if array.ndim != 2 or array.size == 0 else " with a value not finite")
                )
            self.modes = array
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
                "Planner(modes=...) fits a covariance at each mode from the gradient of "
                "log_prob: pass grad= or log_prob_and_grad="
            )

    def tune(
        self,
        target: Target,
        initial: Any,
        rng: Seed = None,
        *,
        pilot: PilotRun | None = None,
    ) -> tuple[Kernel, TuningReport | None]:
        """Choose a kernel and an initial distribution, then tune the kernel.

        Parameters
        ----------
        target : Target
            Checked with :meth:`check_target` before planning.
        initial
            :math:`\\pi_0`: an object with ``rvs(random_state=generator)``, a callable
            ``initial(rng)`` or an array of points of shape ``(n, d)``, as for
            :func:`telescopic.initial.as_initial`.
        rng : None, int, numpy.random.SeedSequence or numpy.random.Generator
            Seed of the tuning: the planner draws below its tuning namespace, apart from
            the streams of the chosen kernel's own tuning.
        pilot : None
            Not accepted: the planner chooses its own kernel, so it cannot share a
            mixture's pilot.

        Returns
        -------
        kernel : Kernel
            The chosen kernel, tuned.
        report : TuningReport
            The chosen kernel's report, with the strategy, the notes and the fitted
            initial distribution, ``None`` for ``"random_walk"``.

        Raises
        ------
        ValueError
            If ``pilot`` is given, if every draw of ``initial`` has log-density ``-inf``,
            or if the negative Hessian at a mode given is not positive definite.
        """
        if pilot is not None:
            raise ValueError(
                "a Planner chooses its own kernel and cannot be tuned on a shared pilot: "
                "use it as the sampler's kernel, not as a component of a Mixture"
            )
        self.check_target(target)
        root = root_seed(rng)
        # The planner's own streams: replicates of the tuning namespace below the seed of
        # that namespace, which the chosen kernel's tuning never reads.
        plan_root = namespace_seed(root, TUNING)
        dist = as_initial(initial)
        counts = target.n_log_prob, target.n_grad
        notes: list[str] = []
        fallbacks: list[str] = []
        planned: tuple[Kernel, TuningReport | None, Distribution | None, str] | None = None
        if target.has_grad:
            planned = self._gradient_plan(target, dist, root, plan_root, notes, fallbacks)
        else:
            notes.append("the target has no gradient")
        if planned is None:
            planned = (*RandomWalk().tune(target, dist, root), None, "random_walk")
        tuned, report, start, strategy = planned
        if fallbacks:
            message = "the planner " + "; ".join(fallbacks) + f"; it uses the {strategy} strategy"
            warn(message, InputWarning)
            notes.append(message)
        notes.append(
            f"planning and tuning cost {target.n_log_prob - counts[0]:,} log-density and "
            f"{target.n_grad - counts[1]:,} gradient evaluations"
        )
        # Every strategy's kernel has a parameter to tune, so it has a report.
        report = cast(TuningReport, report)
        return tuned, replace(report, strategy=strategy, notes=tuple(notes), initial=start)

    def _gradient_plan(
        self,
        target: Target,
        dist: Distribution,
        root: Any,
        plan_root: Any,
        notes: list[str],
        fallbacks: list[str],
    ) -> tuple[Kernel, TuningReport | None, Distribution, str] | None:
        # The tuned kernel, its report, the start and the strategy for a target with a
        # gradient; None to fall back to the random walk.
        points = _starts(target, dist, plan_root)
        d = points.shape[1]
        if self.detect_warps and self.modes is None and d >= 2:
            warp = detect_exponential_warp(target, points)
            if warp is not None:
                warped = _warped(
                    target, dist, warp, warp.shifts, root, plan_root, points, fallbacks
                )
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
                warped = _warped(target, dist, shear, center, root, plan_root, points, fallbacks)
                if warped is not None:
                    notes.append(f"found {shear!r} from gradient probes at the mode")
                    return (*warped, "warped_shear")
        kernel, start, strategy = _laplace(target, modes, covs)
        return (*kernel.tune(target, start, root), start, strategy)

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
        # leaves the chains in the neck.
        scale = float(np.median(np.var(points, axis=0))) if len(points) > 1 else 1.0
        neck = np.array(
            [1 / np.linalg.eigvalsh(cov)[0] * scale > NECK_CURVATURE for cov in found_covs]
        )
        if neck.any():
            fallbacks.append(
                f"dropped {int(neck.sum())} found mode{'' if neck.sum() == 1 else 's'} of "
                "extreme curvature, a funnel's neck"
            )
            found, found_covs = found[~neck], found_covs[~neck]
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

    _untuned = "a Planner chooses a kernel when tuned: tune it, or give it to CoupledSampler"

    def __repr__(self) -> str:
        modes = None if self.modes is None else self.modes.tolist()
        return (
            f"Planner(modes={modes}, max_modes={self.max_modes}, detect_warps={self.detect_warps})"
        )


def _starts(target: Target, dist: Distribution, plan_root: Any) -> FloatArray:
    # The draws of the initial distribution of finite density at which the warps are
    # probed: the starts of find_modes, from the same stream.
    generator = replicate_generator(plan_root, TUNING, 0)
    first = draw(dist, generator)
    d = len(first)
    n_starts = min(16, max(8, 2 * d))
    points = np.asarray([first, *(draw(dist, generator, d) for _ in range(n_starts - 1))])
    finite = target.log_prob(points) > -np.inf
    if not finite.any():
        raise ValueError(
            f"every one of the {n_starts} draws of the initial distribution that the planner "
            "probes has log-density -inf: draw it inside the support of the target"
        )
    return points[finite]


def _distance(offset: FloatArray, precision: FloatArray) -> float:
    return float(np.sqrt(offset @ precision @ offset))


def _laplace(
    target: Target, modes: FloatArray, covs: FloatArray
) -> tuple[Kernel, Distribution, str]:
    # The kernel and the start of the multimodal or the unimodal strategy, from the modes
    # in decreasing order of mass and their Laplace covariances.
    mala = MALA(cov=covs[0])
    if len(modes) > 1:
        proposal = MixtureStudentT.from_modes(
            target, modes, covs=covs, scale=MODE_SCALE, weight_floor=WEIGHT_FLOOR
        )
        start = MixtureStudentT(modes, MODE_SCALE * covs, weights=proposal.weights, df=None)
        return Mixture([mala, Independence(proposal)], MULTIMODAL_WEIGHTS), start, "multimodal"
    start_normal = Normal(modes[0], UNIMODAL_START_SCALE * covs[0])
    d = modes.shape[1]
    for most, weight in UNIMODAL_INDEPENDENCE:
        if d <= most:
            t4 = MultivariateT(modes[0], UNIMODAL_PROPOSAL_SCALE * covs[0], df=4)
            return (
                Mixture([mala, Independence(t4)], [1 - weight, weight]),
                start_normal,
                "unimodal",
            )
    return mala, start_normal, "unimodal"


def _warped(
    target: Target,
    dist: Distribution,
    warp: Warp,
    center: FloatArray,
    root: Any,
    plan_root: Any,
    points: FloatArray,
    fallbacks: list[str],
) -> tuple[Kernel, TuningReport | None, Distribution] | None:
    # The warped strategy: the kernel through the warp, tuned from a Gaussian at the
    # Laplace fit in u about center mapped to x, its report, and the start of warmup
    # draws; None, with the fallback recorded, when the warp cannot be used.
    u_points = warp.x_to_u(points)
    if not np.isfinite(u_points).all():
        fallbacks.append(
            f"found {warp!r}, which maps a draw of the initial distribution to a point "
            "that is not finite"
        )
        return None
    pulled = _pulled_back(target, warp)
    if not pulled.log_prob(center[None, :])[0] > -np.inf:
        center = np.median(u_points, axis=0)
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
    streams = Streams(WARMUP_CHAINS)
    for chain in range(WARMUP_CHAINS):
        streams.assign(chain, replicate_generator(plan_root, TUNING, 2 + chain))
    draws = streams.view(np.arange(WARMUP_CHAINS))
    state = tuned.init_state(target, x)
    kept = []
    for step in range(WARMUP_STEPS):
        state, _ = tuned.step(target, state, draws)
        if step >= WARMUP_BURN:
            kept.append(state.x.copy())
    return tuned, report, Empirical(np.concatenate(kept))


def _pulled_back(target: Target, warp: Warp) -> Target:
    # The target in unwarped coordinates, log pi(T(u)) + log|det J_T(u)|, from the warp's
    # public methods; target counts its evaluations.
    def log_prob(u: FloatArray) -> FloatArray:
        values: FloatArray = target.log_prob(warp.u_to_x(u)) + warp.log_det_jacobian(u)
        return values

    def log_prob_and_grad(u: FloatArray) -> tuple[FloatArray, FloatArray]:
        x = warp.u_to_x(u)
        values, grad = target.log_prob_and_grad(x)
        return values + warp.log_det_jacobian(u), warp.grad_x_to_grad_u(x, grad)

    return Target(log_prob, log_prob_and_grad=log_prob_and_grad, vectorize=True)
