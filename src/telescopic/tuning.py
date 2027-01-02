"""Tuning: pilot runs, step sizes, modes, and the choice of k."""

from __future__ import annotations

import importlib
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import logsumexp

from telescopic._linalg import covariance, inverse_lower, matvec
from telescopic._progress import tuning_steps
from telescopic._random import (
    NORMAL,
    TUNING,
    UNIFORM,
    replicate_generator,
    replicate_sources,
    root_seed,
    tuning_draws,
)
from telescopic._types import (
    FloatArray,
    Seed,
    instance,
    integer,
    integral,
    real,
    real_array,
    vector,
)
from telescopic.initial import as_initial, draw
from telescopic.target import Target
from telescopic.warnings import ConvergenceWarning, warn

if TYPE_CHECKING:
    from telescopic.kernels.base import Kernel

__all__ = [
    "PilotRun",
    "TuningReport",
    "adaptive_metropolis",
    "choose_k",
    "dual_averaging",
    "find_modes",
    "laplace_covariance",
    "scan_step_size",
]

TARGET_ACCEPTANCE = 0.234
# The random-walk scale 2.38 / sqrt(d) of Roberts, Gelman & Gilks (1997), used by
# RandomWalk by default and by the pilot chains at their start.
OPTIMAL_SCALE = 2.38
N_CHAINS = 4
# Draws from the initial distribution per pilot chain, whose first is its start.
STARTS_PER_CHAIN = 25
DUAL_AVERAGING_STEPS = 1000
# The pilot chains run again from their last states while the covariance they started from
# is narrower than this times what they then sampled, at most MAX_ROUNDS times in all.
NARROW_WIDTH = 0.1
MAX_ROUNDS = 4
# A step size tuned to less than this times the first one warns: at an edge of the support
# that the target does not declare, HMC's fell to 4e-4 of it on an exponential density and
# to 0.03 on a half-normal; without an edge the smallest measured was 0.18, on a Student-t_2.
COLLAPSED = 0.05
# With a least step size, tuning gives up after so many steps in a row with it, where the last
# of them were accepted too seldom. A chain that starts in a narrow place can leave it late.
HOPELESS_STEPS = 500
CHECKED_STEPS = 100
# Steps of the pilot chains whose random numbers are drawn at once.
DRAW_BLOCK = 256
# find_modes: two optima of one mode lie within SEPARATION local standard deviations of
# each other, and an optimum within MAX_DECREMENT of its maximum is a mode (DECISIONS #295).
# Both distances are those of a quadratic. So a search that stops between CONVERGED and
# MAX_DECREMENT from its maximum goes on, up to MAX_SEARCHES in all.
SEPARATION = 2.0
MAX_DECREMENT = 0.5
CONVERGED = 0.01
MAX_SEARCHES = 6
# A search that comes this close to a mode already kept, in its local standard deviations,
# stops there.
REACHED = 0.1
# laplace_covariance: the longest step of its differences, in standard deviations along the
# coordinate, that needs no shorter one. Its relative error is of order the square.
MAX_DIFFERENCE_STEP = 0.01


# Spec R-TUNE-1 and section 5.3.
@dataclass(frozen=True, eq=False)
class TuningReport:
    r"""What a tuning pilot found.

    The automatic mode's ``"warped_block"``, ``"warped_laplace"``, ``"unimodal"`` and
    ``"multimodal"`` strategies tune without the adaptive Metropolis pilot chains, but for a
    ``"unimodal"`` whose Laplace fit fails its check and a ``"warped_laplace"`` whose fit is
    not close (:class:`~telescopic.auto.Auto`). Their report leaves the fields that only those
    chains give unset: ``acceptance``, ``rhat``, ``n_steps`` and ``initial_width`` are
    ``None``, and the warnings that read them, of chains that disagree and of a start far
    wider than the target, do not run.

    The strategy ``"pilot"`` tunes on 32 Hamiltonian chains in place of the four, unless one
    of its notes says that it could not. The fields then describe the last three quarters of
    their steps, not the second halves, ``acceptance`` has shape (32,), or
    fewer where a note says that some never moved, and ``initial_width``
    is ``None``.

    Attributes
    ----------
    mean, cov : ndarray, shapes (d,) and (d, d)
        Mean and covariance of the pilot chains' second halves, pooled; for the last two
        of those strategies, the mode of largest mass and its Laplace covariance, and for
        the first two, 0 and :math:`I`, or, where ``"warped_laplace"`` keeps the refit of a
        block whose fit is not close, the mean and the variances of the pilot chains in the
        warp's coordinates.
    acceptance : ndarray, shape (4,), optional
        Acceptance rates of the chains' second halves.
    rhat : ndarray, shape (d,), optional
        Gelman-Rubin :math:`\hat R` of the second halves; well above 1 when the chains
        disagree, because they sit in different modes or have not converged. A value
        near 1 does not show that the chains found every mode: on a target with
        well-separated modes, the chains can settle in the same one.
    n_steps : int, optional
        Steps per chain.
    max_weight_ratio : float, optional
        For an independence kernel, the largest weight :math:`\pi/q` of the pilot's draws
        relative to their median: large values warn of long meeting times.
    initial_width : float, optional
        How many times wider than the target the initial distribution is, as
        ``initial_width`` of :class:`PilotRun` defines it; ``None`` where the pilot started
        from the automatic mode's own fit.
    strategy : str, optional
        For a kernel that :class:`~telescopic.auto.Auto` chose, the strategy it
        chose: ``"warped_block"``, ``"warped_exponential"``, ``"warped_laplace"``,
        ``"warped_shear"``, ``"multimodal"``, ``"unimodal"``, ``"pilot"`` or
        ``"random_walk"``.
    notes : tuple of str
        The automatic mode's notes on what it found and chose, its fallbacks among them;
        empty for a kernel it did not choose.
    initial : object, optional
        The initial distribution that the automatic mode fitted, which replaces the given one
        for the pilot pairs and the replicates; ``None`` when the given one is kept. Not
        saved with a result, whose ``initial`` holds it.
    marginal : tuple of (int, ndarray, ndarray), optional
        A reference marginal of one coordinate, ``(D, q, p)``: the index ``D`` of the
        coordinate, quantiles ``q`` of shape ``(n,)`` and their probabilities
        :math:`p_k = P(x_D < q_k)` of shape ``(n,)`` under the reference. After a run, the
        ``marginal`` warning compares the run's estimates of :math:`P(x_D < q_k)` with
        them (:func:`~telescopic.diagnostics.issues`). ``None`` when there is none.

    Raises
    ------
    ValueError
        If ``marginal`` is given with ``D`` outside ``[0, d)`` for the dimension ``d`` of
        ``mean``, ``q`` and ``p`` not 1-D of one nonzero length, a non-finite ``q``, or a
        ``p`` outside :math:`(0, 1)`.
    """

    mean: FloatArray
    cov: FloatArray
    acceptance: FloatArray | None = None
    rhat: FloatArray | None = None
    n_steps: int | None = None
    max_weight_ratio: float | None = None
    initial_width: float | None = None
    strategy: str | None = None
    notes: tuple[str, ...] = ()
    initial: Any = None
    marginal: tuple[int, FloatArray, FloatArray] | None = None

    def __post_init__(self) -> None:
        if self.marginal is None:
            return
        column, q, p = self.marginal
        q, p = np.asarray(q, dtype=float), np.asarray(p, dtype=float)
        d = np.shape(self.mean)[-1]
        if isinstance(column, bool) or not (
            isinstance(column, (int, np.integer)) and 0 <= column < d
        ):
            raise ValueError(f"marginal: D must be a coordinate index in [0, {d}), got {column!r}")
        if not (q.ndim == p.ndim == 1 and len(q) == len(p) > 0):
            raise ValueError(
                f"marginal: q and p must be 1-D of one length at least 1, got shapes "
                f"{q.shape} and {p.shape}"
            )
        if not (np.all(np.isfinite(q)) and np.all((p > 0) & (p < 1))):
            raise ValueError("marginal: q must be finite and p strictly between 0 and 1")
        object.__setattr__(self, "marginal", (int(column), q, p))


@dataclass(frozen=True, eq=False)
class PilotRun:
    r"""The second halves of the pilot chains of :func:`~telescopic.tuning.adaptive_metropolis`.

    The automatic mode also makes one of its Hamiltonian chains, more than 4 of them.

    Attributes
    ----------
    samples : ndarray, shape (4, n, d)
        The states of the second halves, ending with the last; beyond 20 dimensions only
        states :math:`\lceil d/20\rceil` steps apart, or fewer for a short pilot.
    log_prob : ndarray, shape (4, n)
    acceptance : ndarray, shape (4,)
        Over all the steps of the second halves.
    n_steps : int
    initial_var : ndarray, shape (d,)
        The variances of the 100 draws from the initial distribution that set the chains'
        first covariance.
    """

    samples: FloatArray
    log_prob: FloatArray
    acceptance: FloatArray
    n_steps: int
    initial_var: FloatArray

    @cached_property
    def mean(self) -> FloatArray:
        """The pooled mean.

        Returns
        -------
        ndarray, shape (d,)
        """
        mean: FloatArray = self.samples.reshape(-1, self.samples.shape[2]).mean(axis=0)
        return mean

    @cached_property
    def _pooled_cov(self) -> FloatArray:
        pooled = self.samples.reshape(-1, self.samples.shape[2])
        cov: FloatArray = np.atleast_2d(np.cov(pooled, rowvar=False))
        return cov

    @cached_property
    def initial_width(self) -> float | None:
        r"""How many times wider than the target the initial distribution is.

        The geometric mean, over the coordinates in which both spread, of the ratio of
        the standard deviation :math:`s_{0,i}` of the 100 draws from the initial
        distribution that set the chains' first covariance to the standard deviation
        :math:`s_i` of the second halves,

        .. math:: w = \exp\Big(\frac{1}{d'}\sum_i \log\frac{s_{0,i}}{s_i}\Big).

        Returns
        -------
        float or None
            ``None`` when no coordinate spreads in both.
        """
        return _relative_width(self.initial_var, np.diag(self._pooled_cov))

    @cached_property
    def cov(self) -> FloatArray:
        """The pooled covariance plus 1e-10 times each variance on its diagonal.

        A coordinate of variance 0 gets 1e-10.

        Returns
        -------
        ndarray, shape (d, d)
        """
        cov = self._pooled_cov
        # Each coordinate's own variance scales its ridge, so that tuning does not depend
        # on the coordinates' scales.
        variances = np.diag(cov)
        ridged: FloatArray = cov + 1e-10 * np.diag(np.where(variances > 0, variances, 1.0))
        return ridged

    @cached_property
    def rhat(self) -> FloatArray:
        """Gelman-Rubin :math:`\\hat R` of each coordinate.

        Returns
        -------
        ndarray, shape (d,)
        """
        n = self.samples.shape[1]
        within = self.samples.var(axis=1, ddof=1).mean(axis=0)
        between = n * self.samples.mean(axis=1).var(axis=0, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            rhat: FloatArray = np.sqrt(((n - 1) / n * within + between / n) / within)
        return rhat

    def report(self, max_weight_ratio: float | None = None) -> TuningReport:
        """The report of this run.

        Parameters
        ----------
        max_weight_ratio : float, optional
            For an independence kernel, the largest weight :math:`\\pi/q` of the pilot's
            draws relative to their median, which the report carries.

        Returns
        -------
        TuningReport
        """
        return TuningReport(
            self.mean,
            self.cov,
            self.acceptance,
            self.rhat,
            self.n_steps,
            max_weight_ratio,
            self.initial_width,
        )


def _relative_width(variances: FloatArray, others: FloatArray) -> float | None:
    # The geometric mean of the ratio of the standard deviations over the coordinates in
    # which both are positive, or None if there is none.
    both = (variances > 0) & (others > 0)
    if not both.any():
        return None
    return float(np.exp(0.5 * np.mean(np.log(variances[both] / others[both]))))


def _chain_starts(initial: Any, root: Any, n_per_chain: int) -> FloatArray:
    # The draws of the initial distribution for the tuning chains, shape
    # (N_CHAINS, n_per_chain, d): chain i's from replicate i of the tuning namespace, its
    # first being its start, all of the first draw's dimension.
    generators = [replicate_generator(root, TUNING, i) for i in range(N_CHAINS)]
    sources = [generator for generator in generators for _ in range(n_per_chain)]
    first = draw(initial, sources[0])
    rest = [draw(initial, generator, len(first)) for generator in sources[1:]]
    return np.reshape([first, *rest], (N_CHAINS, n_per_chain, len(first)))


# Spec sections 5.3 and 6.1.
def adaptive_metropolis(
    target: Target,
    initial: Any,
    rng: Seed = None,
    *,
    n_steps: int | None = None,
) -> PilotRun:
    r"""Four adaptive Metropolis chains that pool their adaptation.

    Chain :math:`c` proposes :math:`x' \sim \mathcal N(x_c, \lambda_c\Sigma)`. After step
    :math:`t = 1, 2, \dots` its scale moves toward an acceptance rate of 0.234, and the
    mean and covariance become running averages of every chain's states:

    .. math::
        \log\lambda_c \mathrel{+}= \frac{\alpha_{c,t} - 0.234}{(t + 1)^{0.6}}, \quad
        \mu \mathrel{+}= \frac{\bar\delta}{t + 1}, \quad
        \Sigma \mathrel{+}= \frac{1}{t + 1}\Big(\frac14\sum_c \delta_c\delta_c^\top
        - \Sigma\Big),

    with :math:`\delta_c = x_c - \mu`, from :math:`\lambda_c = 2.38^2/d`, the mean of the
    starting points and the diagonal of the variances of 100 draws from ``initial``
    (Haario, Saksman & Tamminen 2001, with the global scales of Andrieu & Thoms 2008,
    section 5, pooled across chains as in Craiu, Rosenthal & Yang 2009). Chain ``i``
    starts from the first of its 25 draws, and draws from replicate ``i`` of the tuning
    namespace.

    Parameters
    ----------
    target : Target
        The target to sample.
    initial
        An object with ``rvs(random_state=generator)``, a callable ``initial(rng)`` or an
        array of points of shape ``(n, d)``, as for :func:`telescopic.initial.as_initial`.
    rng : None, int, numpy.random.SeedSequence or numpy.random.Generator
        The root of the chains' random streams.
    n_steps : int, optional
        Steps per chain and round, at least 3; :math:`\max(2000, 200d, 10d^2)` by default.

    Returns
    -------
    PilotRun
        The second halves of the chains, and the variances of the draws from the
        initial distribution.

    Warns
    -----
    ConvergenceWarning
        When the chains still widen by more than 10 times in the last of 4 rounds, as from
        a start far narrower than the target.

    Notes
    -----
    A start far narrower than the target leaves the covariance close to singular beyond
    about 20 dimensions. So while the starting covariance's standard deviations are less
    than 0.1 of those of the second halves, in the geometric mean over the coordinates, the
    chains run ``n_steps`` more from their last states, with the covariance starting at the
    diagonal of those halves' variances, for at most 4 rounds. The result is the last round's.

    Cost, for each round: ``4 (n_steps + 1)`` log-density evaluations and about ``n_steps / ceil(d/20)``
    Cholesky factorizations: beyond 20 dimensions the chains refactor the covariance and
    keep their states every :math:`\lceil d/20\rceil` steps, or fewer for a short pilot.
    """
    instance("target", target, Target)
    if n_steps is not None:
        # The second half of each chain needs two states for R-hat.
        n_steps = integer("n_steps", n_steps, "an integer or None", minimum=3)
    root = root_seed(rng)
    initial = as_initial(initial)
    points = _chain_starts(initial, root, STARTS_PER_CHAIN)
    d = points.shape[2]
    # Learning a covariance takes of order d^2 steps. Beyond 20 dimensions, refactoring the
    # covariance and keeping states only every ceil(d/20) steps, or fewer so that each
    # chain keeps two, bounds the factorizations by 10 d^2 / ceil(d/20) and the stored
    # states by about 400 d (DECISIONS #34).
    n_steps = max(2000, 200 * d, 10 * d * d) if n_steps is None else n_steps
    # Each chain reads its normals and its uniforms in order from the sources that would
    # serve them in a run (spec section 6.1), in blocks of steps: a request per step cost
    # about a fifth of a step at small d.
    children = [replicate_sources(replicate_generator(root, TUNING, i)) for i in range(N_CHAINS)]
    # The draws' variances give the initial width, for the warning about a start far wider
    # than the target (DECISIONS #259), and start the covariance; the identity would
    # dominate small variances for thousands of steps.
    initial_var = points.reshape(-1, d).var(axis=0, ddof=1)
    variances = initial_var
    x = points[:, 0].copy()
    log_p = target.log_prob(x)
    for _ in range(MAX_ROUNDS):
        variances = np.where(variances > 0, variances, 1.0)
        pilot = _adapt(target, children, x, log_p, variances, initial_var, n_steps)
        spread = np.diag(pilot._pooled_cov)
        # From a start far narrower than the target, the first steps' small moves leave the
        # covariance close to singular beyond about 20 dimensions.
        width = _relative_width(variances, spread)
        if width is None or width >= NARROW_WIDTH:
            return pilot
        x, log_p, variances = pilot.samples[:, -1], pilot.log_prob[:, -1], spread
    warn(
        f"the tuning chains still widened by more than {1 / NARROW_WIDTH:g} times in the last of "
        f"{MAX_ROUNDS} rounds of {n_steps} steps: the initial distribution is far narrower than "
        "the target, or the target is improper, and the tuned covariance is too small; start "
        "from draws as wide as the target",
        ConvergenceWarning,
    )
    return pilot


def _adapt(
    target: Target,
    children: list[list[np.random.Generator]],
    x: FloatArray,
    log_p: FloatArray,
    variances: FloatArray,
    initial_var: FloatArray,
    n_steps: int,
) -> PilotRun:
    # One round of the chains of adaptive_metropolis from the rows of x, of log-densities
    # log_p, with the covariance starting at the diagonal of variances.
    d = x.shape[1]
    log_scale = np.full(N_CHAINS, np.log(OPTIMAL_SCALE**2 / d))
    mean, total = x.mean(axis=0), np.diag(variances)
    ridge = 1 + 1e-12 * np.eye(d)
    first_kept = n_steps // 2
    stride = min(-(-d // 20), n_steps - first_kept - 1)
    n_kept = (n_steps - 1 - first_kept) // stride + 1
    samples = np.empty((N_CHAINS, n_kept, d))
    kept_log_p = np.empty((N_CHAINS, n_kept))
    accepted = np.zeros(N_CHAINS)
    # The covariance after t steps is (Sigma_0 + sum_{s < t} delta_s^T delta_s / 4) / (t + 1):
    # total holds the sum, and the steps between factorizations join it in one product.
    deltas = np.empty((stride, N_CHAINS, d))
    for step in tuning_steps(range(n_steps), "tuning"):
        row = step % DRAW_BLOCK
        if row == 0:
            normals = np.stack(
                [child[NORMAL].standard_normal((DRAW_BLOCK, d)) for child in children], 1
            )
            with np.errstate(divide="ignore"):
                log_u = np.log(
                    np.stack([child[UNIFORM].random(DRAW_BLOCK) for child in children], 1)
                )
        if step % stride == 0:
            if step:
                block = deltas.reshape(-1, d)
                with np.errstate(over="ignore", invalid="ignore"):
                    total += block.T @ block / N_CHAINS
                # Where the target is flat, the scales grow until the covariance overflows,
                # and RandomWalk would blame its cov (DECISIONS #112).
                if not np.isfinite(total).all():
                    raise ValueError(
                        "the tuning chains diverged (their covariance is not finite): the "
                        "target may be improper, or its scales near the float64 limit; check "
                        "that log_prob decreases in every direction, or give the kernel's "
                        "parameters"
                    )
            # A ridge of 1e-12 times each coordinate's variance, which keeps the
            # factorization independent of the coordinates' scales.
            chol = np.linalg.cholesky(total / (step + 1) * ridge)
        steps = np.exp(0.5 * log_scale)[:, None] * matvec(
            chol, normals[row], blas=target.vectorize
        )
        proposal_log_p = target.log_prob(x + steps)
        # A NaN log ratio (-inf - -inf) is a rejection, with acceptance probability 0.
        with np.errstate(invalid="ignore"):
            log_alpha = np.minimum(0.0, proposal_log_p - log_p)
        accept = log_u[row] < log_alpha
        x = np.where(accept[:, None], x + steps, x)
        log_p = np.where(accept, proposal_log_p, log_p)
        # fmax makes a NaN ratio -inf, whose probability is 0.
        log_scale += (step + 2) ** -0.6 * (np.exp(np.fmax(log_alpha, -np.inf)) - TARGET_ACCEPTANCE)
        deltas[step % stride] = x - mean
        mean += deltas[step % stride].mean(axis=0) / (step + 2)
        behind = n_steps - 1 - step
        if step >= first_kept:
            accepted += accept
            if behind % stride == 0:
                column = n_kept - 1 - behind // stride
                samples[:, column], kept_log_p[:, column] = x, log_p
    if not accepted.all():
        raise ValueError(
            f"tuning chain {int(np.argmin(accepted))} accepted no proposal in its second "
            "half: start inside the support of the target, or give the kernel's parameters"
        )
    return PilotRun(samples, kept_log_p, accepted / (n_steps - first_kept), n_steps, initial_var)


# Spec sections 5.4 and 5.5.
def dual_averaging(
    kernel_at: Callable[[float], Kernel],
    target: Target,
    pilot: PilotRun,
    rng: Seed,
    target_acceptance: float,
    step_size: float,
) -> float:
    r"""A step size whose mean acceptance probability is ``target_acceptance``.

    One chain per pilot chain runs ``kernel_at(step_size)`` from that chain's last state,
    where a gradient that is not finite where the log-density is counts as 0, and a
    proposal whose log-density is NaN is rejected.
    After step :math:`t` the step size becomes
    :math:`\epsilon_t = \exp(\mu - \sqrt t\,\bar H_t/\gamma)`, where :math:`\bar H_t`
    averages the target acceptance minus the chains' mean acceptance probability with
    offset :math:`t_0`; the result is :math:`\bar\epsilon`, the average of
    :math:`\log\epsilon_t` with weights :math:`t^{-\kappa}` (Hoffman & Gelman 2014,
    section 3.2.1, with :math:`\gamma = 0.05`, :math:`t_0 = 10`, :math:`\kappa = 0.75`,
    :math:`\mu = \log(10\epsilon_0)` and 1000 steps). Chain ``i`` draws from replicate
    ``4 + i`` of the tuning namespace, after the streams of :func:`adaptive_metropolis`.

    Parameters
    ----------
    kernel_at : callable
        Maps a step size to a kernel, cheaply: it is called at every step.
    target : Target
        The target to sample.
    pilot : PilotRun
        The pilot chains, whose last states start the chains.
    rng : None, int, numpy.random.SeedSequence or numpy.random.Generator
        The root of the chains' random streams.
    target_acceptance : float
        In (0, 1).
    step_size : float
        The first step size :math:`\epsilon_0`, positive and finite.

    Returns
    -------
    float

    Raises
    ------
    ValueError
        If a chain accepts no proposal in its 1000 steps, with acceptance probability 0
        at every step, as from a start outside the support that its proposals never
        leave, which drives the step size toward 0.

    Warns
    -----
    ConvergenceWarning
        When the result is less than 0.05 of ``step_size``, as for HMC on a density that
        stops at an edge which ``lower`` and ``upper`` do not declare.
    """
    target_acceptance = real("target_acceptance", target_acceptance, 0, 1)
    step_size = real("step_size", step_size, 0, np.inf)
    return _dual_averaging(
        kernel_at, target, pilot.samples[:, -1], rng, target_acceptance, step_size
    )


class _StepSizeError(ValueError):
    # Dual averaging found no usable step size.
    pass


def _dual_averaging(
    kernel_at: Callable[[float], Kernel],
    target: Target,
    starts: FloatArray,
    rng: Seed,
    target_acceptance: float,
    step_size: float,
    *,
    strict: bool = False,
    least: float = 0.0,
) -> float:
    # dual_averaging from the rows of starts: a pilot's last states, or the automatic
    # mode's draws of its fitted start. A chain that can accept no proposal, as from a
    # start of density 0 that the proposals do not leave, drives the step size toward 0,
    # so it raises; with strict, so does a step size that collapsed, in place of a warning.
    # A step size below least has collapsed too, and no step is taken with one: steps of a
    # trajectory of fixed length grow in number as they shrink.
    root = root_seed(rng)
    draws = tuning_draws(root, len(starts), N_CHAINS)
    # Not init_state, which raises at a gradient that is not finite where the density is:
    # these starts are tuning points, not the user's, and only the step size depends on
    # them, so such a gradient is taken as 0 there too (DECISIONS #113).
    from telescopic.kernels.base import evaluate

    first = step_size
    kernel = kernel_at(step_size)
    kernel.check_ndim(starts.shape[1])
    kernel.check_target(target)
    state = evaluate(target, starts, kernel.needs_grad)
    state.extra = kernel.init_extra(state)
    mu, h_bar, log_average = np.log(10 * step_size), 0.0, 0.0
    accepted = np.zeros(len(starts))
    recent: list[Any] = []
    for t in tuning_steps(range(1, DUAL_AVERAGING_STEPS + 1), "tuning the step size"):
        # The early step sizes can be so large that a proposal's log-density overflows to
        # NaN, which says nothing of the target.
        with target._nan_outside():
            state, acceptance = kernel_at(max(step_size, least)).step(target, state, draws)
        accepted += acceptance
        h_bar += (target_acceptance - float(np.mean(acceptance)) - h_bar) / (t + 10)
        log_step = mu - np.sqrt(t) * h_bar / 0.05
        log_average += t**-0.75 * (log_step - log_average)
        recent = [*recent[1 - HOPELESS_STEPS :], np.mean(acceptance)] if step_size < least else []
        step_size = float(np.exp(log_step))
        if len(recent) == HOPELESS_STEPS and np.mean(recent[-CHECKED_STEPS:]) < target_acceptance:
            break
    if not accepted.all():
        raise _StepSizeError(
            f"tuning chain {int(np.argmin(accepted))} accepted no proposal while its step size "
            "was tuned: start inside the support of the target, or give the kernel's "
            "step_size"
        )
    step_size = float(np.exp(log_average))
    if step_size < (least or COLLAPSED * first):
        reached = f"below {least:.3g}" if least else f"to {step_size:.3g}"
        message = (
            f"the step size fell from {first:.3g} {reached} while it was tuned, so the "
            "chains barely move, or HMC takes very many leapfrog steps: a trajectory that "
            "crosses the edge of the support is rejected whole; if the density stops at an "
            "edge, declare it with lower and upper; if it does not, check the gradient and "
            "the kernel's cov, or give its step_size"
        )
        if strict:
            raise _StepSizeError(message)
        warn(message, ConvergenceWarning)
    return step_size


# Spec R-TUNE-2.
def choose_k(meeting_times: npt.ArrayLike, quantile: float = 0.99) -> int:
    r"""Choose ``k`` from lag-1 pilot meeting times.

    :math:`k = \max(1, \hat q_\beta(\tau - 1))`, with :math:`\hat q_\beta` the
    inverted-CDF sample quantile (Atchadé & Jacob 2024). The recipe then sets
    :math:`L = k` and :math:`m = 10k`.

    Parameters
    ----------
    meeting_times : array_like, shape (R0,)
        Pilot meeting times with lag 1, positive integers; ``inf`` for a censored pair,
        which sorts above every finite one.
    quantile : float
        The level :math:`\beta`, at most :math:`1 - 1/R_0` so that the quantile is not
        the sample maximum.

    Returns
    -------
    int
    """
    tau = real_array("meeting_times", meeting_times, "positive integers or inf, shape (R0,)")
    if tau.ndim != 1 or len(tau) == 0:
        raise ValueError("meeting_times must be a non-empty one-dimensional array")
    finite = tau[tau < np.inf]
    if np.isnan(tau).any() or not integral(finite, 1):
        raise ValueError("meeting_times must be positive integers or inf")
    largest = 1 - 1 / len(tau)
    quantile = real("quantile", quantile)
    if not 0 < quantile <= largest:
        raise ValueError(
            f"quantile must be in (0, 1 - 1/R0] = (0, {largest:g}] for {len(tau)} pilot "
            f"pairs, not {quantile}; run more pilot pairs for a higher quantile"
        )
    q = np.quantile(tau - 1, quantile, method="inverted_cdf")
    if not np.isfinite(q):
        raise ValueError(
            f"more than {1 - quantile:.1%} of the pilot pairs never met within their cap, "
            "so k cannot be chosen: try a wider initial distribution or a better-tuned "
            "kernel, or give k, lag and m explicitly"
        )
    return max(1, int(q))


def _mode_starts(dist: Any, root: Any, n_starts: int | None = None) -> FloatArray:
    # The starts of find_modes, of which the automatic mode probes the first. By default 32
    # draws up to 8 dimensions, so that a mode whose basin holds a share 0.1 of the initial
    # distribution is missed with probability 0.03, and 16 from 16 dimensions on, where
    # each search takes more gradients.
    generator = replicate_generator(root, TUNING, 0)
    first = draw(dist, generator)
    d = len(first)
    n = max(16, min(32, 256 // d)) if n_starts is None else n_starts
    return np.asarray([first, *(draw(dist, generator, d) for _ in range(n - 1))])


def _distance(offset: FloatArray, precision: FloatArray) -> float:
    return float(np.sqrt(offset @ precision @ offset))


def find_modes(
    target: Target,
    initial: Any,
    rng: Seed = None,
    *,
    n_starts: int | None = None,
    max_modes: int = 6,
    max_iter: int | None = None,
) -> tuple[FloatArray, FloatArray]:
    r"""Find the modes of a target by L-BFGS-B from several starts, ranked by mass.

    Draws ``n_starts`` points from ``initial`` and, from each start of finite density,
    maximizes :math:`\log\pi` with L-BFGS-B (Byrd et al. 1995) until ``max_iter``
    iterations or until it can make no progress. At each optimum
    :math:`m` it computes the Laplace covariance :math:`\Sigma`
    (:func:`laplace_covariance`) and keeps :math:`m` as a mode when its Newton decrement
    :math:`\sqrt{g^\top\Sigma g}`, with :math:`g = \nabla\log\pi(m)`, is at most 0.5:
    a local quadratic puts the maximum within half a standard deviation. On a curved
    ridge the maximum can lie further off, so a search that stops with a decrement between
    0.01 and 0.5 goes on for ``max_iter`` iterations more, up to 5 times. Two modes are
    the same when each lies within 2 standard deviations of the other under both
    covariances, since two Gaussian bumps closer than that have one maximum; the one of
    higher density is kept. The modes are ranked by their Laplace masses
    :math:`\log\pi(m) + \frac{1}{2}\log\det\Sigma`, as
    :meth:`~telescopic.kernels.MixtureStudentT.from_modes` weights them. The Laplace
    mass is exact for a Gaussian mode and underrates a mode with heavier tails, by a
    factor of 0.06 for a Student-:math:`t_5` mode in 10 dimensions, so ``max_modes``
    should be large enough to keep every mode that matters.

    Only modes that some start reaches are found. A mode far from every draw of
    ``initial``, or whose basin holds no start, is missed without a warning; a proposal
    built from the result then misses it too, and estimates can be confidently wrong
    (:class:`~telescopic.kernels.Independence`). The result must be fixed before the run:
    the starts come from the tuning stream of chain 0 (spec section 6.1), whose first
    draw is the start of the first pilot chain of
    :func:`adaptive_metropolis`, and so are independent of the replicates.

    Parameters
    ----------
    target : Target
        The target distribution, with a gradient.
    initial
        An object with ``rvs(random_state=generator)``, a callable ``initial(rng)`` or an
        array of points of shape ``(n, d)``, as for
        :func:`telescopic.initial.as_initial`.
    rng : None, int, numpy.random.SeedSequence or numpy.random.Generator
        The root of the random stream used to draw starting points.
    n_starts : int, optional
        Number of starting points, at least 1. Defaults to
        ``max(16, min(32, 256 // d))``. The probability that no start falls in a basin
        that holds a share :math:`p` of ``initial`` is :math:`(1 - p)^n`: 0.03 for
        :math:`p = 0.1` and 32 starts.
    max_modes : int
        Maximum number of modes to return, at least 1.
    max_iter : int, optional
        Maximum L-BFGS-B iterations of one search, at least 1. A start can take up to 6
        searches, as above. Defaults to
        ``max(100, 2 * d)``: L-BFGS-B, like conjugate gradients, can need about
        :math:`d` iterations to converge on a quadratic.

    Returns
    -------
    modes : ndarray, shape (k, d)
        The modes, in decreasing order of Laplace mass, with ``1 <= k <= max_modes``.
    covs : ndarray, shape (k, d, d)
        The Laplace covariance at each mode.

    Raises
    ------
    ValueError
        If the target has no gradient, if every start has log-density ``-inf``, or if
        no optimum passes the checks above.

    Warns
    -----
    ConvergenceWarning
        When an optimum more than 2 standard deviations from every mode kept is not a
        mode, because its negative Hessian is not positive definite to working
        precision (:func:`laplace_covariance`) or its Newton decrement exceeds 0.5, as
        on the edge of the support; or when more than
        ``max_modes`` modes are found, with the share of Laplace mass of those dropped.

    Notes
    -----
    Each search costs at most ``max_iter`` L-BFGS-B iterations, of one gradient evaluation
    or a few each, and its end point :math:`2d` gradient evaluations more. A search that comes
    within 0.1 standard deviations of a mode already kept, without a higher density, stops
    there. Optima closer than 2 standard deviations are one mode, so a mixture whose
    components are closer than that gives one mode where it may have two maxima. One mode on a
    curved ridge far narrower than it is long can still be taken for several.

    Examples
    --------
    >>> import numpy as np
    >>> from telescopic import Target, examples
    >>> from telescopic.tuning import find_modes
    >>> example = examples.mixture()
    >>> target = Target(example.log_prob, grad=example.grad, vectorize=True)
    >>> modes, covs = find_modes(target, example.initial, rng=0)
    >>> np.sort(modes[:, 0]).round(2).tolist(), covs.shape
    ([-4.0, 4.0], (2, 1, 1))
    """
    instance("target", target, Target)
    if not target.has_grad:
        raise ValueError("find_modes needs a target with a gradient")
    if n_starts is not None:
        n_starts = integer("n_starts", n_starts, "an integer or None", minimum=1)
    max_modes = integer("max_modes", max_modes, minimum=1)
    if max_iter is not None:
        max_iter = integer("max_iter", max_iter, "an integer or None", minimum=1)
    starts = _mode_starts(as_initial(initial), root_seed(rng), n_starts)
    optima = _climb_from(target, starts, max_iter)
    missed = optima.missed()
    if missed:
        warn(f"find_modes: {missed}", ConvergenceWarning)
    return optima.kept(max_modes)


class _Optima(NamedTuple):
    # Where the optimizations from n_starts points ended: the modes, their log-densities and
    # their negative Hessians, and the points that are not modes.
    n_starts: int
    modes: list[FloatArray]
    log_probs: list[float]
    precisions: list[FloatArray]
    rejected: list[FloatArray]

    def n_far(self) -> int:
        # How many ended at a point that is no mode, away from every mode. An optimum that
        # stopped short beside a mode is that mode's, not a missed one.
        return sum(
            all(
                _distance(x - mode, precision) > SEPARATION
                for mode, precision in zip(self.modes, self.precisions, strict=True)
            )
            for x in self.rejected
        )

    def missed(self) -> str | None:
        # What says that a mode may be missing, where some optimizations ended at none.
        n_far = self.n_far()
        if not n_far:
            return None
        return (
            f"{n_far} of {self.n_starts} optimizations ended at a point that is not "
            "a mode, because its negative Hessian is not positive definite to working "
            "precision or the optimizer stopped short of the maximum, away from every mode "
            "kept; a mode may be missing"
        )

    def kept(self, max_modes: int) -> tuple[FloatArray, FloatArray]:
        # The modes that find_modes returns and their covariances, with its error.
        modes, log_probs, precisions = self.modes, self.log_probs, self.precisions
        if not modes:
            raise ValueError(
                f"none of the {self.n_starts} optimizations ended at a mode, a point with a "
                "negative Hessian positive definite to working precision and a Newton "
                "decrement of at most "
                f"{MAX_DECREMENT}; give the modes and covariances directly"
            )
        log_masses = np.asarray(log_probs) - 0.5 * np.linalg.slogdet(np.asarray(precisions))[1]
        order = np.argsort(-log_masses, kind="stable")
        if len(order) > max_modes:
            shares = np.exp(log_masses - logsumexp(log_masses))
            warn(
                f"find_modes found {len(order)} modes and drops {len(order) - max_modes}, with "
                f"{shares[order[max_modes:]].sum():.3g} of the Laplace mass, which can be far too "
                "low for a skewed or heavy-tailed mode; raise max_modes to keep them",
                ConvergenceWarning,
            )
        keep = order[:max_modes]
        return np.asarray(modes)[keep], np.linalg.inv(np.asarray(precisions)[keep])


def _climb_from(target: Target, starts: FloatArray, max_iter: int | None = None) -> _Optima:
    # The optimizations of find_modes, from the start of highest density to the lowest.
    d = starts.shape[1]
    max_iter = max(100, 2 * d) if max_iter is None else max_iter
    start_log_probs = target.log_prob(starts)
    if not np.isfinite(start_log_probs).any():
        raise ValueError("every start drawn from initial has log-density -inf")

    from scipy.optimize import minimize

    # Imported by name: threadpoolctl ships no type information.
    threadpool_limits = importlib.import_module("threadpoolctl").threadpool_limits

    best: list[Any] = []

    def negative(x: FloatArray) -> tuple[float, FloatArray]:
        # With both tolerances 0, L-BFGS-B steps on from an exact maximum, where the
        # gradient is 0, to NaN, and some SciPy versions then return the NaN point; so
        # the best point evaluated is kept here. A point outside the support gives inf
        # with a gradient the target zeroed.
        if not np.isfinite(x).all():
            return np.inf, np.zeros(d)
        log_prob, grad = target.log_prob_and_grad(x[None, :])
        if log_prob[0] > best[1]:
            best[:] = [x.copy(), float(log_prob[0]), grad[0]]
        return -float(log_prob[0]), -grad[0]

    modes: list[FloatArray] = []
    log_probs: list[float] = []
    precisions: list[FloatArray] = []
    rejected: list[FloatArray] = []

    def reached(x: FloatArray) -> bool:
        # Whether the search has come to a kept mode, whose maximum it does not improve.
        return any(
            best[1] <= log_prob and _distance(x - mode, precision) <= REACHED
            for mode, log_prob, precision in zip(modes, log_probs, precisions, strict=True)
        )

    def stop(xk: FloatArray) -> None:
        # Most of a search's evaluations polish its maximum, which a kept mode does not need.
        if reached(xk):
            raise StopIteration

    def search() -> None:
        # From the best point. With both tolerances 0, L-BFGS-B stops at max_iter or where it
        # can make no progress, whatever the units of x or the size of log pi; the decrement
        # decides.
        # One BLAS thread: L-BFGS-B's products of d-vectors cost far more in threads
        # than in arithmetic, 40 times the time of the search in 10 dimensions on 4.
        with warnings.catch_warnings(), threadpool_limits(1):
            # SciPy builds the result's inverse-Hessian product from 1 / (s'y) of its
            # last steps, which overflows where they are tiny near a maximum; the
            # product is not used here.
            warnings.filterwarnings(
                "ignore",
                "(overflow|divide by zero) encountered in divide",
                RuntimeWarning,
                r"scipy\.optimize",
            )
            minimize(
                negative,
                best[0],
                jac=True,
                method="L-BFGS-B",
                callback=stop,
                options={"maxiter": max_iter, "gtol": 0.0, "ftol": 0.0},
            )

    def fit() -> tuple[FloatArray, float]:
        # The negative Hessian at the best point, and the Newton decrement there: a local
        # quadratic's distance to its maximum.
        x, _, gradient = best
        precision = _negative_hessian(target, x)
        return precision, _distance(np.linalg.solve(precision, gradient), precision)

    for i in np.argsort(-start_log_probs, kind="stable"):
        if not np.isfinite(start_log_probs[i]):
            continue
        best[:] = [starts[i], -np.inf, None]
        decrement = np.inf
        # Along a curved ridge a search can stop short, and the maximum then lies further off than
        # the quadratic says. It goes on, so that one mode is not taken for two (#294).
        for _ in range(MAX_SEARCHES):
            search()
            if best[2] is None or reached(best[0]):
                break
            try:
                precision, decrement = fit()
            except ValueError:
                decrement = np.inf
            if not CONVERGED < decrement <= MAX_DECREMENT:
                break
        if best[2] is not None and reached(best[0]):
            continue
        x, log_prob, _ = best
        if decrement > MAX_DECREMENT:
            rejected.append(x)
            continue
        same = next(
            (
                j
                for j, (mode, other) in enumerate(zip(modes, precisions, strict=True))
                if max(_distance(x - mode, other), _distance(x - mode, precision)) <= SEPARATION
            ),
            None,
        )
        if same is None:
            modes.append(x)
            log_probs.append(log_prob)
            precisions.append(precision)
        elif log_prob > log_probs[same]:
            modes[same], log_probs[same], precisions[same] = x, log_prob, precision

    return _Optima(len(starts), modes, log_probs, precisions, rejected)


def laplace_covariance(target: Target, mode: npt.ArrayLike) -> FloatArray:
    r"""The Laplace covariance at a mode: the inverse negative Hessian of the log-density.

    Computes :math:`\Sigma = [-\nabla^2 \log\pi(m)]^{-1}` from central differences of
    ``target``'s gradient with the step :math:`h_i = \varepsilon_\mathrm{mach}^{1/3}
    \max(1, \lvert m_i\rvert)` along coordinate :math:`i`
    (:math:`\varepsilon_\mathrm{mach}` the float64 machine epsilon). Differences of the
    gradient are exact for a Gaussian at any step. For another shape the step must be
    small against the mode's width. So where :math:`h_i` exceeds 0.01 of
    :math:`s_i`, the standard deviation of coordinate :math:`i` given the others that the
    differences just gave, they are repeated with :math:`h_i = (\varepsilon_\mathrm{mach}
    \max(s_i, \lvert m_i\rvert)\,s_i^2)^{1/3}`, until no step shortens by half. Costs
    :math:`2d` gradient evaluations in one call, and as many for each repeat, which only a
    mode far narrower than :math:`\max(1, \lvert m_i\rvert)` needs.

    Parameters
    ----------
    target : Target
        The target distribution, with a gradient.
    mode : array_like, shape (d,)
        A local maximum :math:`m` of :math:`\pi` in the interior of its support.

    Returns
    -------
    ndarray, shape (d, d)
        The covariance :math:`\Sigma`.

    Raises
    ------
    ValueError
        If the target has no gradient; or if the negative Hessian at ``mode`` is not
        finite and positive definite, as at a saddle point or on the edge of the
        support, if a probe has log-density ``-inf``, or if the target zeroed a
        gradient there; or if the negative Hessian is singular to working precision:
        scaled to a unit diagonal, its smallest eigenvalue is at most :math:`d` times
        the machine epsilon times its largest.

    Examples
    --------
    >>> import numpy as np
    >>> from telescopic import Target, examples
    >>> from telescopic.tuning import laplace_covariance
    >>> example = examples.gaussian(2)
    >>> target = Target(example.log_prob, grad=example.grad, vectorize=True)
    >>> bool(np.allclose(laplace_covariance(target, example.mean), example.cov))
    True
    """
    instance("target", target, Target)
    if not target.has_grad:
        raise ValueError("laplace_covariance needs a target with a gradient")
    cov: FloatArray = np.linalg.inv(_negative_hessian(target, vector("mode", mode)))
    return cov


def scan_step_size(
    kernel_at: Callable[[float], Kernel],
    target: Target,
    initial: Any,
    cov: npt.ArrayLike,
    rng: Seed = None,
    *,
    candidates: npt.ArrayLike | None = None,
    n_pairs: int = 8,
    n_steps: int = 8,
    target_acceptance: float = 0.574,
) -> float:
    r"""Choose a step size by short coupled runs over a grid of candidates.

    Draws ``n_pairs`` pairs of starts from ``initial``, then runs each candidate kernel
    ``kernel_at(eps)`` for ``n_steps`` coupled steps from them, with the same random
    numbers for every candidate. A candidate whose chains leave the finite numbers, or
    whose acceptance rate :math:`\bar\alpha` is below 0.08, is out. The others score

    .. math::

        \sum_{i\ \mathrm{met}} 50\Bigl(1 - \frac{\tau_i - 1}{2 n_\mathrm{steps}}\Bigr)
          + \sum_{i\ \mathrm{unmet}} 18\,\mathrm{clip}\Bigl(\log\frac{\max(\delta_{i,0},
          10^{-4})}{\delta_{i,n_\mathrm{steps}}}, -4, 4\Bigr)
          + 25\, e^{-12 (\bar\alpha - \alpha^*)^2} - 80 \max(0, 0.2 - \bar\alpha),

    with :math:`\tau_i` the number of steps after which pair :math:`i` met,
    :math:`\delta_{i,t}` the distance between its chains after :math:`t` steps in the
    metric of ``cov``, and :math:`\alpha^*` = ``target_acceptance``. The weights are a
    heuristic, not a published method. The candidate of highest score is returned;
    when every candidate is out, the finite one of highest acceptance rate, or the
    smallest candidate when none stays finite, with a warning. Ties go to the smaller
    step size.

    Parameters
    ----------
    kernel_at : callable
        Maps a step size, a positive float, to a :class:`~telescopic.kernels.Kernel`,
        such as ``MALA(cov=cov).with_step_size``.
    target : Target
        The target, checked against each candidate's kernel.
    initial
        The distribution of the starts: anything :func:`telescopic.initial.as_initial`
        accepts. Pairs that start at one point meet at once, and then only the
        acceptance rate ranks the candidates.
    cov : array_like, shape (d, d)
        Positive-definite covariance whose metric measures the distance between chains.
    rng : None, int, numpy.random.SeedSequence or numpy.random.Generator
        Seed of the starts and the coupled steps, in the tuning namespace: the starts of
        X and Y from tuning chains 0 and 1, pair :math:`i`'s steps from chain
        :math:`2 + i`.
    candidates : array_like, shape (n,), optional
        Positive finite step sizes. Defaults to nine points from 0.2 to 2.05 times
        :math:`1.4\,d^{-1/6}`: 0.2, 0.35, 0.5, 0.7, 0.9, 1.15, 1.4, 1.7 and 2.05 times it.
    n_pairs : int
        Number of coupled pairs, at least 1.
    n_steps : int
        Number of coupled steps per pair and candidate, at least 1.
    target_acceptance : float
        The acceptance rate :math:`\alpha^*` scored best, in ``(0, 1)``. The default suits
        MALA (Roberts & Rosenthal 1998), and 0.234 random-walk Metropolis (Roberts, Gelman
        & Gilks 1997): each is optimal for the mixing of a stationary chain on a product
        target as :math:`d` grows, and no result says that pairs meet soonest there.

    Returns
    -------
    float
        The chosen step size, one of the candidates.

    Raises
    ------
    ValueError
        If every start has log-density ``-inf``, or a start has a gradient that is not
        finite where its log-density is.

    Warns
    -----
    ConvergenceWarning
        When every candidate is out and the fallback is returned.

    Notes
    -----
    Costs ``n_pairs * n_steps`` coupled steps and ``2 * n_pairs`` evaluations at the
    starts per candidate. Unlike dual averaging, it sees only ``n_steps`` steps of each
    chain, so its choice can be far from dual averaging's on targets whose meeting times
    have heavy tails; check the run's diagnostics.

    Examples
    --------
    >>> from telescopic import Target, examples, kernels
    >>> from telescopic.tuning import scan_step_size
    >>> example = examples.gaussian(2)
    >>> target = Target(example.log_prob, grad=example.grad, vectorize=True)
    >>> mala = kernels.MALA(cov=example.cov)
    >>> step = scan_step_size(
    ...     mala.with_step_size, target, example.initial, example.cov, rng=0
    ... )
    >>> 0.0 < step < 5.0
    True
    """
    if not callable(kernel_at):
        raise TypeError(f"kernel_at must be callable, not {type(kernel_at).__name__}")
    instance("target", target, Target)
    cov, chol = covariance("cov", cov)
    d = len(cov)
    whiten = inverse_lower(chol)
    n_pairs = integer("n_pairs", n_pairs, minimum=1)
    n_steps = integer("n_steps", n_steps, minimum=1)
    target_acceptance = real("target_acceptance", target_acceptance, 0.0, 1.0)
    if candidates is None:
        grid = 1.4 * d ** (-1 / 6) * np.array([0.2, 0.35, 0.5, 0.7, 0.9, 1.15, 1.4, 1.7, 2.05])
    else:
        grid = vector("candidates", candidates)
        if not np.all(grid > 0):
            raise ValueError(f"candidates must be positive, not {grid.tolist()}")

    from telescopic.kernels.base import Kernel, meets

    root = root_seed(rng)
    dist = as_initial(initial)
    gen_x = replicate_generator(root, TUNING, 0)
    gen_y = replicate_generator(root, TUNING, 1)
    starts_x = np.asarray([draw(dist, gen_x, d) for _ in range(n_pairs)])
    starts_y = np.asarray([draw(dist, gen_y, d) for _ in range(n_pairs)])
    starts = np.concatenate([starts_x, starts_y])
    initial_distance = np.linalg.norm(matvec(whiten, starts_x - starts_y, blas=True), axis=1)
    initial_distance = np.maximum(initial_distance, 1e-4)

    best: tuple[float, float, float | None] = (-np.inf, -np.inf, None)
    fallback = ((-1.0, -np.inf), float(np.min(grid)))
    for eps in map(float, grid):
        kernel = kernel_at(eps)
        instance("kernel_at(step_size)", kernel, Kernel)
        states = kernel.init_state(target, starts)
        if not np.isfinite(states.log_prob).any():
            raise ValueError("every start drawn from initial has log-density -inf")
        state_x, state_y = states.take(slice(n_pairs)), states.take(slice(n_pairs, None))
        draws = tuning_draws(root, n_pairs, 2)

        accepted = 0
        met_at = np.full(n_pairs, n_steps)
        for step in range(n_steps):
            before_x, before_y = state_x.x, state_y.x
            state_x, state_y = kernel.coupled_step(target, state_x, state_y, draws)
            if not (np.isfinite(state_x.x).all() and np.isfinite(state_y.x).all()):
                break
            accepted += int(np.any(state_x.x != before_x, axis=1).sum())
            accepted += int(np.any(state_y.x != before_y, axis=1).sum())
            met = meets(kernel.markov_fields, state_x, state_y, slice(None))
            met_at[met & (met_at == n_steps)] = step
        distance = np.linalg.norm(matvec(whiten, state_x.x - state_y.x, blas=True), axis=1)
        if not np.isfinite(distance).all():
            continue
        acceptance = accepted / (2 * n_pairs * n_steps)
        fallback = max(fallback, ((acceptance, -eps), eps))
        if acceptance < 0.08:
            continue
        unmet = met_at == n_steps
        contraction = -np.log(np.maximum(distance[unmet] / initial_distance[unmet], 1e-3))
        score = (
            50.0 * np.sum(1.0 - met_at[~unmet] / (2.0 * n_steps))
            + 18.0 * np.sum(np.clip(contraction, -4.0, 4.0))
            + 25.0 * np.exp(-12.0 * (acceptance - target_acceptance) ** 2)
            - 80.0 * max(0.0, 0.2 - acceptance)
        )
        best = max(best, (float(score), -eps, eps))
    if best[2] is not None:
        return best[2]
    warn(
        f"scan_step_size: every candidate diverged or accepted less than 8% of its "
        f"proposals; returning {fallback[1]:g}, the finite candidate that accepted most, "
        "or the smallest; try smaller candidates",
        ConvergenceWarning,
    )
    return fallback[1]


def _negative_hessian(target: Target, mode: FloatArray) -> FloatArray:
    # The differences are repeated with a shorter step along the coordinates where the step
    # is not short against the standard deviation just found given the others. That one can
    # itself come from too long a step, so it is a loop; a step at least halves each time.
    eps = np.finfo(np.float64).eps
    step = np.cbrt(eps) * np.maximum(np.abs(mode), 1.0)
    negative = _gradient_differences(target, mode, step)
    while True:
        sd = 1.0 / np.sqrt(np.diag(negative))
        # Balances the truncation error, of order (h / sd)^2, with that of rounding
        # x + h, of order eps |x| / h, and stays above the spacing of floats at x.
        shorter = np.cbrt(eps * np.maximum(np.abs(mode), sd) * sd**2)
        shorter = np.maximum(shorter, 4 * np.spacing(np.abs(mode)))
        long = (step > MAX_DIFFERENCE_STEP * sd) & (shorter < 0.5 * step)
        # A gradient in float32 has no digits left at a shorter step.
        if target._is_narrow or not long.any():
            return negative
        step = np.where(long, shorter, step)
        try:
            negative = _gradient_differences(target, mode, step, refined=True)
        except ValueError:  # rounding took over: the last differences are the best
            return negative


def _gradient_differences(
    target: Target, mode: FloatArray, step: FloatArray, *, refined: bool = False
) -> FloatArray:
    # Central differences of the gradient, exact for a Gaussian at any step (DECISIONS
    # #290); over the distance between the rounded points, which a short step at a large
    # coordinate changes. A refined step is too short for a gradient computed in float32 and
    # returned as float64, whose values all are float32 numbers.
    d = len(mode)
    above, below = mode + step * np.eye(d), mode - step * np.eye(d)
    zeroed = target.n_grad_zeroed
    log_probs, grads = target.log_prob_and_grad(np.concatenate([above, below]))
    negative = -(grads[:d] - grads[d:]) / np.diag(above - below)[:, None]
    negative = 0.5 * (negative + negative.T)
    diagonal = np.diag(negative)
    reliable = (
        target.n_grad_zeroed == zeroed
        and np.isfinite(log_probs).all()
        and np.isfinite(negative).all()
        and (diagonal > 0).all()
        and not (refined and np.all(grads == grads.astype(np.float32)))
    )
    if reliable:
        # The condition number of the matrix scaled to a unit diagonal, which does not
        # depend on the units of x, above 1 / (d eps), the rank tolerance of
        # numpy.linalg.matrix_rank, leaves its inverse without a correct digit, and its
        # variances can come out negative (#254).
        root = np.sqrt(diagonal)
        eigenvalues = np.linalg.eigvalsh(negative / np.outer(root, root))
        reliable = eigenvalues[0] > d * np.finfo(np.float64).eps * eigenvalues[-1]
    if not reliable:
        raise ValueError(
            f"the negative Hessian of the log-density at {mode.tolist()} is not finite "
            "and positive definite to working precision"
        )
    result: FloatArray = negative
    return result
