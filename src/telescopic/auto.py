"""The automatic mode: a kernel and an initial distribution chosen from the target's shape."""

from __future__ import annotations

import math
from dataclasses import replace
from functools import partial
from typing import Any, cast

import numpy as np
import numpy.typing as npt
from scipy.special import logsumexp

from telescopic._random import (
    TUNING,
    Draws,
    namespace_seed,
    replicate_generator,
    root_seed,
)
from telescopic._strategies import BLOCK_STREAM, MASS_STREAM, _Choice
from telescopic._types import Distribution, FloatArray, Seed, flag, integer
from telescopic._warmup import CHAINS as WARM_CHAINS
from telescopic.initial import as_initial
from telescopic.kernels import (
    Kernel,
    RandomWalk,
    State,
)
from telescopic.kernels.independence import MultivariateT, _locations
from telescopic.target import Target
from telescopic.tuning import (
    SEPARATION,
    PilotRun,
    TuningReport,
    _climb_from,
    _distance,
    _mode_starts,
    laplace_covariance,
)
from telescopic.warnings import ConvergenceWarning, InputWarning, warn
from telescopic.warps import (
    _detect_gaussian_block,
    _find_exponential_warp,
    detect_polynomial_shear,
)
from telescopic.warps.pullback import _PullbackTarget

__all__ = ["Auto"]

# The constants below are those of the planner of pull request #220 by biprateep,
# except where pull request #247 records a change.
# A mode the search found is left out, with a note, where its Laplace mass is below e^-(10 + d)
# times the largest. That mass falls short of the mass of a mode with Student-t tails of at
# least 1 degree of freedom, or with coordinates of a log-gamma density of shape 0.1, by about
# half a nat per dimension. It is far too large for a mode of little curvature, so the largest
# is that of the smaller of it and the mean importance weight of MASS_DRAWS draws.
# Where every mode kept but one has a Laplace mass below e^-10 times the largest, a note says
# that the others keep the warps from being looked for.
SMALL_MASS = 10.0
MASS_DRAWS = 500
# A mode found where the variance of the draws exceeds 1e7 times the Laplace variance
# along a direction, each coordinate scaled by the draws' standard deviation, is a
# funnel's neck where the probes find a funnel (#220's singular-neck test).
NECK_CURVATURE = 1e7


class Auto(Kernel):
    r"""Chooses a kernel and an initial distribution from the shape of the target.

    ``kernel="auto"``, the default, or ``kernel=Auto(...)``, makes this choice the
    sampler's first tuning step. From draws of the initial distribution given,
    :math:`\pi_0`, it chooses one of eight strategies:

    1. ``"random_walk"``, for a target without a gradient: random-walk Metropolis,
       tuned as for ``kernel="rwmh"``, from :math:`\pi_0`.
    2. ``"warped_block"``: in 2 or more dimensions, when
       :func:`~telescopic.warps.detect_gaussian_block_warp` finds every coordinate but
       one jointly Gaussian given that one at the draws, as the effects of a
       hierarchical model given its scale, a mixture of MALA (weight 0.85) and an
       independence proposal (0.15) run through the
       :class:`~telescopic.warps.GaussianBlockWarp`, as a
       :class:`~telescopic.warps.Pullback`.
    3. ``"warped_laplace"``: otherwise in 2 or more dimensions, when the mode search finds
       no mode, or one whose Gaussian fits the target poorly, and
       :func:`~telescopic.warps.detect_laplace_block_warp` finds one to three coordinates
       given which the others are close to Gaussian, as the scales of a hierarchical model
       with a likelihood that is not Gaussian. MALA and an independence proposal, with
       weight 0.5 each, run through the :class:`~telescopic.warps.LaplaceBlockWarp`. Where
       fewer than half of the draws of its fit are effective, a tenth of the steps are those
       of :class:`~telescopic.kernels.HMC` without the warp.
    4. ``"warped_exponential"``: otherwise in 2 or more dimensions, when the mode search finds
       no mode, or one whose Gaussian fits the target poorly, and
       :func:`~telescopic.warps.detect_exponential_warp` finds one funnel's exponential
       scaling at the draws, and no scale beside it, the mixture of ``"warped_block"``
       through that warp.
    5. ``"warped_shear"``: otherwise in 2 or more dimensions, when the target has one mode
       and :func:`~telescopic.warps.detect_polynomial_shear` finds a curved ridge there,
       the mixture of ``"warped_block"``, with weights 0.85 and 0.15, through the shear. A
       ridge whose Gaussian fits poorly can already have taken strategy 3.
    6. ``"multimodal"``: with several modes, a mixture of MALA with the Laplace
       covariance of the mode of largest mass (weight 0.55) and an independence
       proposal over all the modes
       (:meth:`~telescopic.kernels.MixtureStudentT.from_modes`, weight 0.45). Where a
       funnel's exponential scaling is found beside them, half of the steps are those
       of the kernel through its warp, which reaches the funnel's neck, and the start is that
       of warmup chains of both. So it is
       with one mode beside a neck, and with one whose Gaussian has an effective share below
       0.2 where that warp leaves out a second scale.
    7. ``"unimodal"``: with one mode, MALA with its Laplace covariance (weight 0.9) and a
       Student-:math:`t_4` independence proposal at the mode (0.1), which frees a chain that
       MALA would leave stuck where a tail is lighter than a Gaussian's.
    8. ``"pilot"``: with no warp, and no mode whose Gaussian is the target's shape,
       trajectories of
       :class:`~telescopic.kernels.HMC` of length about 0.5 and 1 in whitened coordinates
       (weight 0.34 each), MALA (0.17) and an independence proposal (0.15), tuned on
       Hamiltonian chains that start where a warm-up of such chains ended. The step sizes are
       small, for acceptance rates of 0.95 and 0.9, so that a chain still moves where the
       target is steep. Where a trajectory would take more than 128 leapfrog steps, as at an
       undeclared edge of the support, the mixture is MALA (0.85) and the independence
       proposal (0.15), tuned on adaptive Metropolis chains, and a note says so. Before
       this kernel is tuned, the Laplace block is looked for again from the states of the
       warm-up, with as many coordinates that set the scale of the others as it takes, and the
       strategy is ``"warped_laplace"`` when one is found.

    The modes are those of :func:`~telescopic.tuning.find_modes` from the draws of
    :math:`\pi_0`, together with the modes given. A mode whose basin holds none of these
    draws is missed, often without a warning: the pairs then meet within the modes found, and
    the estimates can be confidently wrong. Supply the modes you know.

    The fitted initial distribution replaces :math:`\pi_0` for the pilot pairs and the
    replicates: a Gaussian at 1.3 times the Laplace covariance of the one mode, a Gaussian
    mixture over the modes at 1.25 times theirs with the proposal's weights, or, through a
    warp and for ``"pilot"``, the last 20 states of 32 uncoupled chains of the tuned kernel
    run for 25 steps. :math:`\pi_0` serves only to inspect the target, to start the
    warm-up, to tune the kernel of a random walk and to replace a draw of a warp's start
    where the density is zero. For ``"unimodal"`` and ``"multimodal"``, the Laplace
    covariance is MALA's, and its step size is tuned by dual averaging from 4 draws of the
    fitted start, a draw of density zero replaced by the mode, without adaptive Metropolis
    pilot chains (:class:`~telescopic.tuning.TuningReport` gives the fields this leaves
    unset). For ``"warped_block"`` likewise, the pullback being close to
    :math:`\mathcal N(0, I)`, MALA's covariance and the scale of its :math:`t_5`
    independence proposal are :math:`I`. ``"warped_laplace"`` takes :math:`I` too, and as
    its proposal :math:`\mathcal N(0, I)` or the :math:`t_5`, whichever the target accepts
    more often in 256 independent draws of each; each of its 32 chains starts where 8 draws
    of that proposal alone lead. Where fewer than half of the draws of the fit are effective,
    it takes the mean and the variances of pilot chains in the warp's coordinates instead if
    proposals are then accepted sooner. The other strategies tune every unset parameter as the
    kernel's own ``tune`` does: the random walk's covariance, and through another warp
    MALA's covariance and the independence proposal, from adaptive Metropolis pilot chains,
    then MALA's step size by dual averaging. ``"pilot"`` takes its covariance and its
    proposal from 32 Hamiltonian chains, then its two step sizes by dual averaging.

    The fits that decide for ``"warped_laplace"`` are measured by independent draws: their
    importance weights :math:`w` give the effective share
    :math:`(\sum w)^2 / (n \sum w^2)`, which is 1 for an exact fit. A mode's Gaussian with
    0.5 or more in 256 draws is kept and no Laplace block looked for. A block's warp is
    used when its share, in 1,024 draws, exceeds 0.2 and that of the mode's Gaussian; not,
    though, when the mean of :math:`w`, the mass that the draws show, is more than :math:`e`
    times larger for that Gaussian, or :math:`e^3` times where its share is at most 0.2. The
    points where the mode search ended also serve to look for a second mode of the block.

    The warm-up runs where no warp is found, and no mode or one whose Gaussian is not the
    target's shape. From the modes given, if any, and the first draws of :math:`\pi_0`, 16
    uncoupled chains of Hamiltonian Monte Carlo run for 320 iterations of 1 to 32 leapfrog
    steps each, and adapt their step sizes and a shared diagonal metric. The number of
    iterations is doubled, up to 2,560, while the median log-density of most chains
    is higher over the last quarter of them than over the quarter before it. A block close to
    Gaussian is then looked for from their later states. Its warp is used, unless pairs of
    ``"pilot"`` meet soon and the warp is a poor one: a settled chain accepts less than 0.01 of
    1,024 independent draws of its fit, or at least half of them are effective and it leaves
    out a place where the warm-up's chains were. Otherwise, or without a warp, ``"pilot"`` is
    used, tuned from the chains' last states. A chain of the warm-up that stops moving, or ends
    more than :math:`10d` below the median log-density of the chains, is left out with a note,
    and with a warning where it still moved or its density is as high as another's. In one
    dimension, and with ``detect_warps=False``, ``"pilot"`` is used without this search.

    The Laplace fit of ``"unimodal"`` and ``"multimodal"`` is checked with 32 uncoupled
    chains, run for 25 steps from the fitted start. They are chains of the kernel, or of its
    MALA component alone for ``"unimodal"``. Where some of them do not move in their last 19
    steps and the :math:`t_4` proposal has an effective share below 0.5, or the step size
    cannot be tuned, the fit of ``"unimodal"`` is not the target's shape, and the warm-up
    follows.

    Where the fit of ``"unimodal"`` stands, its Gaussian start does too, since the
    :math:`t_4` proposal frees the chains that start there. In every other case the chains
    that do not move are left out of the start, since pairs that start where the tuned step
    is almost never accepted do not meet; for
    ``"multimodal"`` the start is then the states of the chains that moved. A note gives
    their number, and so does a :class:`~telescopic.warnings.ConvergenceWarning` where the
    density at one of them is as high as at some chain that moved: they may sit in a region
    with mass that the kernel rarely visits.

    When a strategy that it chose fails, as through a warp that maps a draw of :math:`\pi_0`
    to a point that is not finite, it goes on to the next and emits an
    :class:`~telescopic.warnings.InputWarning` naming the strategy it uses instead. A mode
    found is dropped as a funnel's neck, with a note, or with a
    :class:`~telescopic.warnings.ConvergenceWarning` where no warp is then used. Such
    a mode is one where the gradient probes find a funnel and the variance of the draws along
    some direction exceeds :math:`10^7` times the Laplace variance, each coordinate scaled by the draws' standard deviation. A search left with no mode
    is a note, since a warp or the warm-up serves. Where more than half of the
    optimizations ended at no mode and the strategy uses the modes found, a
    :class:`~telescopic.warnings.ConvergenceWarning` says so.
    A Gaussian block whose warp the detector refuses because more than :math:`10^{-6}` of
    the driver's mass lies beyond its grid's refined cells warns too, with a
    :class:`~telescopic.warnings.ConvergenceWarning` from
    :func:`~telescopic.warps.detect_gaussian_block_warp`: the strategies after it gave
    invalid intervals for the driver on such targets. Whenever the detector grew a grid
    that ends at no edge of the support, accepted or not, the report's ``marginal`` holds
    the detector's marginal of the driver at up to three quantiles, and the run warns when
    its estimates miss it (:func:`~telescopic.diagnostics.issues`). An error in tuning the
    chosen kernel raises, as it does for that kernel given directly.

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
        The most modes the search keeps, at least 1; the modes given are kept besides. Those
        beyond it, of the smallest Laplace mass, are left out with a warning and a note of
        where they are. So are, without the warning, those with a Laplace mass below
        :math:`e^{-(10 + d)}` of the largest, at a cost of 500 log-density evaluations per mode.
    detect_warps : bool
        Whether to look for a Gaussian block, an exponential, a Laplace block or a shear
        warp. The first three are looked for only when no modes are given, except
        for a Laplace block from the states of a warm-up. With ``lower``
        or ``upper`` they are looked for on the unbounded scale.

    Notes
    -----
    The choice costs the draws of :math:`\pi_0`, ``max(16, min(32, 256 // d))`` of them,
    and for a target with a gradient: :math:`n(2d + 1)` gradient evaluations at the first
    :math:`n` = ``min(16, max(8, 2d))`` draws of finite density and :math:`2(d + 1)` for
    the block detector, and when the curvature of the quadratic coordinates changes, up to
    :math:`(d + 1)^2` per test of the block, and when it finds one, :math:`d` per node of
    the driver's grid, which had 50 to 2,000 nodes on the targets measured, and 960
    log-density evaluations for its spike check; about :math:`16d` gradient evaluations for
    the exponential warp, and :math:`3d` more per coordinate that they show to scale
    others, the L-BFGS-B searches of :func:`~telescopic.tuning.find_modes` from all the
    draws, :math:`2d + 1` log-density evaluations per mode found and :math:`2d` gradients
    per mode given, the shear probe's at one mode, and the 32 chains of 25 steps. Looking
    for a Laplace block adds the gradient evaluations of
    :func:`~telescopic.warps.detect_laplace_block_warp` and, beside its log-density
    evaluations, up to 768: 256 for the Gaussian at the mode and 512 to choose the
    independence proposal. The check of ``"unimodal"`` takes up to 256 more. The warm-up
    costs about 84,000 gradient evaluations, 16.5 for
    each of the 320 iterations of its 16 chains, and up to 8 times that where most
    chains still climb, or seem to by chance, and the look for a Laplace block after it
    adds its own. The kernel's tuning follows: for ``"warped_block"``,
    ``"warped_laplace"``, ``"unimodal"`` whose fit passes its check and ``"multimodal"``,
    the 1000 steps of dual averaging on 4 chains, after an adaptive Metropolis pilot where
    ``"warped_laplace"`` refits a block whose fit is not close, and one through the warp of a
    funnel beside ``"multimodal"``; for ``"pilot"``, one to four
    rounds of 200 steps of 32 Hamiltonian chains, most often one or two, with dual averaging
    before each and for the two step sizes of its kernel; otherwise the kernel's own
    ``tune``, whose adaptive Metropolis pilot runs rounds of
    :math:`\max(2000, 200d, 10d^2)` steps on 4 chains first, one unless its start is far
    narrower than the target.

    The strategies but ``"warped_laplace"`` and ``"pilot"``, their constants and the fitted
    starts are those of the planner of Biprateep Dey (pull request #220 of telescopic), but for
    the weights of ``"unimodal"`` above 4 dimensions, without its own pilot, its control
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
        dist = as_initial(initial)
        counts = target.n_log_prob, target.n_grad
        choice = _Choice(target, root, namespace_seed(root, TUNING))
        notes = choice.notes
        planned: tuple[Kernel, TuningReport | None, Distribution | None, str] | None
        if target.has_grad:
            planned = self._gradient_plan(choice, dist)
        else:
            planned = None
            notes.append("the target has no gradient")
        if planned is None:
            planned = (*RandomWalk().tune(target, dist, root), None, "random_walk")
        tuned, report, start, strategy = planned
        if choice.fallbacks:
            reasons = "; ".join(choice.fallbacks)
            message = f"the automatic mode {reasons}; it uses the {strategy} strategy"
            warn(message, InputWarning)
            notes.append(message)
        if choice.missed and strategy in ("unimodal", "multimodal", "warped_shear"):
            warn(
                f"the automatic mode uses the {strategy} strategy: {choice.missed}",
                ConvergenceWarning,
            )
        if choice.neck and not strategy.startswith("warped"):
            warn(
                f"the automatic mode uses the {strategy} strategy without a warp: {choice.neck}, "
                "and estimates without one can miss the neck's mass",
                ConvergenceWarning,
            )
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
            marginal=choice.marginal,
        )

    def _gradient_plan(
        self, choice: _Choice, dist: Distribution
    ) -> tuple[Kernel, TuningReport | None, Distribution, str] | None:
        # The tuned kernel, its report, the start and the strategy for a target with a
        # gradient; None to fall back to the random walk.
        target, notes = choice.target, choice.notes
        draws = _starts(target, dist, choice.plan_root)
        d = draws.shape[1]
        self.check_ndim(d)
        points = draws[: min(16, max(8, 2 * d))]
        seeks = self.detect_warps and d >= 2
        if seeks and self.modes is None:
            generator = replicate_generator(choice.plan_root, TUNING, BLOCK_STREAM)
            block, reason, choice.marginal = _detect_gaussian_block(target, points, generator)
            if block is None:
                notes.append(f"no Gaussian block warp: {reason}")
            else:
                notes.append(
                    f"found {block!r} from gradient probes at {len(points)} draws: {reason}"
                )
                # The pullback is N(0, I) to within the detector's checked fit, while the
                # driver's spline is only C1, so the pointwise Hessian at u = 0 can be
                # indefinite (#274).
                warped = choice.warped(block, np.zeros(d), points, cov=np.eye(d))
                if warped is not None:
                    return (*warped, "warped_block")
        found = self._modes(choice, dist, points, len(draws))
        funnel = None
        if seeks and self.modes is None:
            plan, funnel = choice.scales(found, points)
            if plan is not None:
                return plan
        if found is not None:
            modes, covs = found
            if seeks and len(modes) == 1 and funnel is None:
                shear = detect_polynomial_shear(target, modes[0], np.linalg.inv(covs[0]), covs[0])
                if shear is not None:
                    center = shear.x_to_u(modes[:1])[0]
                    warped = choice.warped(shear, center, points)
                    if warped is not None:
                        notes.append(f"found {shear!r} from gradient probes at the mode")
                        return (*warped, "warped_shear")
            plan = choice.laplace(modes, covs, points, funnel)
            if plan is not None:
                return plan
        if self.modes is not None:  # the draws may lie far from the mode given
            near = self.modes[np.arange(WARM_CHAINS // 2) % len(self.modes)]
            draws = np.concatenate([near, draws])
        return choice.after_warm_up(draws, seeks)

    def _modes(
        self, choice: _Choice, dist: Distribution, points: FloatArray, n_starts: int
    ) -> tuple[FloatArray, FloatArray] | None:
        # The modes given and those found, in decreasing order of Laplace mass, with
        # their covariances; None when there are none.
        target, notes, d = choice.target, choice.notes, points.shape[1]
        modes, covs = [], []
        for i, mode in enumerate([] if self.modes is None else self.modes):
            try:
                covs.append(laplace_covariance(target, mode))
            except ValueError as error:
                raise ValueError(f"modes[{i}]: {error}") from None
            modes.append(mode)
        given = len(modes)
        found: FloatArray = np.zeros((0, d))
        found_covs: FloatArray = np.zeros((0, d, d))
        try:
            optima = _climb_from(target, _mode_starts(dist, choice.plan_root))
            choice.ends = np.array([*optima.modes, *optima.rejected])
            missed = optima.missed()
            if missed:
                if not optima.modes:
                    missed = f"the search found no mode: {missed}"
                notes.append(missed)
                if optima.n_far() > optima.n_starts / 2:
                    choice.missed = missed
            if optima.modes:
                found, found_covs = optima.kept(self.max_modes)
            beyond = [x for x in optima.modes if not (found == x).all(axis=1).any()]
            if beyond:  # kept has warned of them
                notes.append(
                    f"left out {_describe_modes(target, np.array(beyond))}, beyond max_modes = "
                    f"{self.max_modes}"
                )
        except ValueError as error:
            choice.fallbacks.append(f"found no mode, since the search raised: {error}")
        if not given and not len(found):
            return None
        # A funnel's neck is a true local maximum of extreme curvature, whose chains can move
        # there and never leave it. The curvature alone would also drop a narrow Gaussian mode,
        # so the gradient probes must find a funnel too.
        scales = np.std(points, axis=0)
        scaled = np.linalg.inv(found_covs) * np.outer(scales, scales)
        neck = np.linalg.eigvalsh(scaled)[:, -1] > NECK_CURVATURE
        if neck.any() and _find_exponential_warp(target, points)[0] is not None:
            found, found_covs = found[~neck], found_covs[~neck]
            choice.neck = (
                f"dropped {int(neck.sum())} found mode{'' if neck.sum() == 1 else 's'} of extreme "
                "curvature, a funnel's neck"
            )
            notes.append(choice.neck)
            if not given and not len(found):
                notes.append(
                    "no mode is left; one whose basin holds no draw of the initial distribution "
                    "is missed, often without a warning"
                )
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
        keep = log_mass >= log_mass.max() - SMALL_MASS - d
        keep[:given] = True
        if not keep.all():
            generator = replicate_generator(choice.plan_root, TUNING, MASS_STREAM)
            measured = np.array(
                [
                    _measured_mass(target, x, cov, generator)
                    for x, cov in zip(mode_array, cov_array, strict=True)
                ]
            )
            keep |= log_mass >= np.minimum(log_mass, measured).max() - SMALL_MASS - d
            too_wide = measured < log_mass - SMALL_MASS - d
            if too_wide.any():
                warn(
                    "the Gaussian fitted to the curvature is far wider than the density around "
                    f"{_describe_modes(target, mode_array[too_wide])}, so the chains may never "
                    "go there and the estimates may miss its mass; give a kernel and an initial "
                    "distribution that cover it",
                    ConvergenceWarning,
                )
        if not keep.all():
            notes.append(
                f"left out {_describe_modes(target, mode_array[~keep])}, with a Laplace mass below "
                f"e^-{SMALL_MASS + d:g} of the largest; Auto(modes=...) keeps the modes given"
            )
        mode_array, cov_array, log_mass = mode_array[keep], cov_array[keep], log_mass[keep]
        order = np.argsort(-log_mass, kind="stable")
        n_found = len(mode_array) - given
        given_text = f"{given} given and " if given else ""
        notes.append(
            f"{given + n_found} mode{'' if given + n_found == 1 else 's'}: {given_text}"
            f"{n_found} found by L-BFGS-B from {n_starts} draws of the initial distribution; "
            "a mode whose basin holds none of them is missed, often without a warning"
        )
        # The warps that take one mode at most, or none.
        skips_warps = self.detect_warps and self.modes is None and d >= 2 and len(order) > 1
        if skips_warps and log_mass[order[1]] < log_mass[order[0]] - SMALL_MASS:
            notes.append(
                "with several modes no shear and no Laplace block warp is looked for, which can cost "
                "efficiency; all kept but the first have a Laplace mass below "
                f"e^-{SMALL_MASS:g} of its mass, and where they hold no more than that, "
                "Auto(max_modes=1) keeps the first alone and looks for these warps"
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


def _measured_mass(
    target: Target, mode: FloatArray, cov: FloatArray, generator: np.random.Generator
) -> float:
    # The log of the mass around a mode, on the scale of the Laplace masses, from the mean
    # importance weight of draws of a Student-t there.
    proposal = MultivariateT(mode, cov)
    x = np.array([proposal.rvs(random_state=generator) for _ in range(MASS_DRAWS)])
    log_weights = target.log_prob(x) - proposal.log_density(x)
    offset = math.log(MASS_DRAWS) + 0.5 * len(mode) * math.log(2 * math.pi)
    return float(logsumexp(log_weights)) - offset


def _describe_modes(target: Target, modes: FloatArray) -> str:
    # In the coordinates of the user's target, where bounds have the kernel run on another scale.
    if isinstance(target, _PullbackTarget):
        modes = target._warp.u_to_x(modes)
    shown = partial(
        np.array2string, max_line_width=np.inf, precision=4, suppress_small=True, threshold=6
    )
    where = ", ".join(map(shown, modes))
    return f"{len(modes)} found mode{'' if len(modes) == 1 else 's'} at {where}"


def _starts(target: Target, dist: Distribution, plan_root: Any) -> FloatArray:
    # The draws of the initial distribution of finite density from which find_modes starts,
    # from the same stream; the warps are probed at the first.
    points = _mode_starts(dist, plan_root)
    finite = target.log_prob(points) > -np.inf
    if not finite.any():
        raise ValueError(
            f"every one of the {len(points)} draws of the initial distribution that the "
            "automatic mode probes has log-density -inf: draw it inside the support of the target"
        )
    return points[finite]
