"""Tuning on pilot runs: adaptive Metropolis chains, and the choice of k."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from telescopic._linalg import covariance, inverse_lower, matvec
from telescopic._progress import tuning_steps
from telescopic._random import (
    NORMAL,
    TUNING,
    UNIFORM,
    Streams,
    replicate_generator,
    replicate_sources,
    root_seed,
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
# Steps of the pilot chains whose random numbers are drawn at once.
DRAW_BLOCK = 256


# Spec R-TUNE-1 and section 5.3.
@dataclass(frozen=True, eq=False)
class TuningReport:
    r"""What a tuning pilot found.

    Attributes
    ----------
    mean, cov : ndarray, shapes (d,) and (d, d)
        Mean and covariance of the pilot chains' second halves, pooled.
    acceptance : ndarray, shape (4,)
        Acceptance rates of the chains' second halves.
    rhat : ndarray, shape (d,)
        Gelman-Rubin :math:`\hat R` of the second halves; well above 1 when the chains
        disagree, because they sit in different modes or have not converged. A value
        near 1 does not show that the chains found every mode: on a target with
        well-separated modes, the chains can settle in the same one.
    n_steps : int
        Steps per chain.
    max_weight_ratio : float, optional
        For an independence kernel, the largest weight :math:`\pi/q` of the pilot's draws
        relative to their median: large values announce heavy-tailed meeting times.
    initial_width : float, optional
        How many times wider than the target the initial distribution is, as
        ``initial_width`` of :class:`PilotRun` defines it.
    """

    mean: FloatArray
    cov: FloatArray
    acceptance: FloatArray
    rhat: FloatArray
    n_steps: int
    max_weight_ratio: float | None = None
    initial_width: float | None = None


@dataclass(frozen=True, eq=False)
class PilotRun:
    r"""The second halves of the pilot chains of :func:`~telescopic.tuning.adaptive_metropolis`.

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
        spread = np.diag(self._pooled_cov)
        both = (self.initial_var > 0) & (spread > 0)
        if not both.any():
            return None
        return float(np.exp(0.5 * np.mean(np.log(self.initial_var[both] / spread[both]))))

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
        Steps per chain, at least 3; :math:`\max(2000, 200d, 10d^2)` by default.

    Returns
    -------
    PilotRun
        The second halves of the chains, and the variances of the draws from the
        initial distribution.

    Notes
    -----
    Cost: ``4 (n_steps + 1)`` log-density evaluations and about ``n_steps / ceil(d/20)``
    Cholesky factorizations: beyond 20 dimensions the chains refactor the covariance and
    keep their states every :math:`\lceil d/20\rceil` steps, or fewer for a short pilot.
    """
    instance("target", target, Target)
    if n_steps is not None:
        # The second half of each chain needs two states for R-hat.
        n_steps = integer("n_steps", n_steps, "an integer or None", minimum=3)
    root = root_seed(rng)
    initial = as_initial(initial)
    generators = [replicate_generator(root, TUNING, i) for i in range(N_CHAINS)]
    # The draws of each chain from its own generator, all of the first draw's dimension.
    sources = [generator for generator in generators for _ in range(STARTS_PER_CHAIN)]
    first = draw(initial, sources[0])
    rest = [draw(initial, generator, len(first)) for generator in sources[1:]]
    points = np.reshape([first, *rest], (N_CHAINS, STARTS_PER_CHAIN, len(first)))
    x, d = points[:, 0].copy(), len(first)
    # Learning a covariance takes of order d^2 steps. Beyond 20 dimensions, refactoring the
    # covariance and keeping states only every ceil(d/20) steps, or fewer so that each
    # chain keeps two, bounds the factorizations by 10 d^2 / ceil(d/20) and the stored
    # states by about 400 d (DECISIONS #34).
    n_steps = max(2000, 200 * d, 10 * d * d) if n_steps is None else n_steps
    # Each chain reads its normals and its uniforms in order from the sources that would
    # serve them in a run (spec section 6.1), in blocks of steps: a request per step cost
    # about a fifth of a step at small d.
    children = [replicate_sources(generator) for generator in generators]
    log_p = target.log_prob(x)
    log_scale = np.full(N_CHAINS, np.log(OPTIMAL_SCALE**2 / d))
    # The initial distribution's scales start the covariance; the identity would dominate
    # small variances for thousands of steps.
    variance = points.reshape(-1, d).var(axis=0, ddof=1)
    mean, total = x.mean(axis=0), np.diag(np.where(variance > 0, variance, 1.0))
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
    # The draws' variances give the initial width, for the warning about a start far
    # wider than the target (DECISIONS #259).
    return PilotRun(samples, kept_log_p, accepted / (n_steps - first_kept), n_steps, variance)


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
    where a gradient that is not finite where the log-density is counts as 0.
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
    """
    target_acceptance = real("target_acceptance", target_acceptance, 0, 1)
    step_size = real("step_size", step_size, 0, np.inf)
    root = root_seed(rng)
    streams = Streams(N_CHAINS)
    for chain in range(N_CHAINS):
        streams.assign(chain, replicate_generator(root, TUNING, N_CHAINS + chain))
    draws = streams.view(np.arange(N_CHAINS))
    # Not init_state, which raises at a gradient that is not finite where the density is:
    # these starts are the pilot's, not the user's, and only the step size depends on
    # them, so such a gradient is taken as 0 there too (DECISIONS #113).
    from telescopic.kernels.base import evaluate

    kernel, starts = kernel_at(step_size), pilot.samples[:, -1]
    kernel.check_ndim(starts.shape[1])
    kernel.check_target(target)
    state = evaluate(target, starts, kernel.needs_grad)
    state.extra = kernel.init_extra(state)
    mu, h_bar, log_average = np.log(10 * step_size), 0.0, 0.0
    for t in tuning_steps(range(1, DUAL_AVERAGING_STEPS + 1), "tuning the step size"):
        state, acceptance = kernel_at(step_size).step(target, state, draws)
        h_bar += (target_acceptance - float(np.mean(acceptance)) - h_bar) / (t + 10)
        log_step = mu - np.sqrt(t) * h_bar / 0.05
        log_average += t**-0.75 * (log_step - log_average)
        step_size = float(np.exp(log_step))
    return float(np.exp(log_average))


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


def find_modes(
    target: Target,
    initial: Any,
    rng: Seed = None,
    *,
    n_starts: int | None = None,
    max_modes: int = 6,
    max_iter: int | None = None,
    min_separation: float = 1.5,
    valley_drop: float = 0.5,
    max_log_prob_drop: float = 4.0,
) -> tuple[FloatArray, FloatArray]:
    r"""Find local modes of a target by multi-start L-BFGS-B optimization.

    Draws starting points from ``initial``, optimizes from the highest-density
    finite start first, and then explores remaining starts in farthest-point
    order using ``scipy.optimize.minimize(..., method="L-BFGS-B")``. When
    ``target.has_grad`` is true, exact gradients are obtained through
    :meth:`telescopic.Target.log_prob_and_grad`; otherwise L-BFGS-B uses
    finite differences of :meth:`telescopic.Target.log_prob`. Converged points
    within ``min_separation`` of an existing mode are merged, and more distant
    points are accepted as distinct modes only when the midpoint between the
    candidate and its nearest mode drops in log-density by more than
    ``valley_drop``.

    Parameters
    ----------
    target : Target
        The target distribution whose modes are sought; must define a
        log-density.
    initial
        An object with ``rvs(random_state=generator)``, a callable
        ``initial(rng)`` or an array of points of shape ``(n, d)``, as for
        :func:`telescopic.initial.as_initial`.
    rng : None, int, numpy.random.SeedSequence or numpy.random.Generator
        The root of the random stream used to draw starting points.
    n_starts : int, optional
        Number of starting points drawn from ``initial``, at least 1. By
        default, ``min(16, max(8, 2 * d))`` points are drawn and at most
        ``max_modes`` secondary optimizations are run after the primary start
        (none when ``max_modes == 1``).
    max_modes : int
        Maximum number of modes to return, at least 1.
    max_iter : int, optional
        Maximum L-BFGS-B iterations per start, at least 1. Defaults to
        ``min(100, max(40, 20 + d))`` for the primary start and at most 40 for
        secondary starts.
    min_separation : float
        Minimum Euclidean distance between distinct modes, non-negative and
        finite.
    valley_drop : float
        Minimum log-density drop at the midpoint relative to the lower of two
        modes required to confirm them as distinct, non-negative and finite.
    max_log_prob_drop : float
        Maximum log-density drop below the highest mode for a mode to be kept,
        non-negative (``inf`` keeps all confirmed modes up to ``max_modes``).

    Returns
    -------
    modes : ndarray, shape (K, d)
        Confirmed modes sorted in descending order of log-density, with
        ``1 <= K <= max_modes``.
    mode_log_probs : ndarray, shape (K,)
        Target log-density at each returned mode.

    Examples
    --------
    >>> import numpy as np
    >>> from telescopic import Target, examples
    >>> from telescopic.tuning import find_modes
    >>> example = examples.gaussian(2)
    >>> target = Target(example.log_prob, grad=example.grad, vectorize=True)
    >>> modes, log_probs = find_modes(target, example.initial, rng=0)
    >>> modes.shape, log_probs.shape, bool(np.allclose(modes[0], example.mean, atol=1e-2))
    ((1, 2), (1,), True)
    """
    instance("target", target, Target)
    if not target.has_log_prob:
        raise ValueError("find_modes needs a target with a log-density")
    if n_starts is not None:
        n_starts = integer("n_starts", n_starts, "an integer or None", minimum=1)
    max_modes = integer("max_modes", max_modes, minimum=1)
    if max_iter is not None:
        max_iter = integer("max_iter", max_iter, "an integer or None", minimum=1)
    min_separation = real("min_separation", min_separation, 0.0, np.inf, closed_low=True)
    valley_drop = real("valley_drop", valley_drop, 0.0, np.inf, closed_low=True)
    max_log_prob_drop = real(
        "max_log_prob_drop", max_log_prob_drop, 0.0, np.inf, closed_low=True, closed_high=True
    )
    root = root_seed(rng)
    dist = as_initial(initial)
    gen = replicate_generator(root, TUNING, 0)
    first = draw(dist, gen)
    d = len(first)
    n_pool = min(16, max(8, 2 * d)) if n_starts is None else n_starts
    rest = [draw(dist, gen, d) for _ in range(n_pool - 1)]
    start_pts = np.asarray([first, *rest], dtype=np.float64)
    init_lp = target.log_prob(start_pts)
    finite_mask = np.isfinite(init_lp)
    if not np.any(finite_mask):
        raise ValueError(
            "all initial draws had -inf log-density: start inside the support of the target"
        )

    from scipy.optimize import minimize

    primary_iters = min(100, max(40, 20 + d)) if max_iter is None else max_iter
    secondary_iters = min(primary_iters, 40) if max_iter is None else max_iter
    use_grad = target.has_grad

    def _optimize(x0: FloatArray, lp0: float, iters: int, gtol: float) -> tuple[FloatArray, float]:
        if use_grad:

            def nll_and_grad(p: FloatArray) -> tuple[float, FloatArray]:
                p_arr = np.asarray(p, dtype=np.float64)
                if not np.all(np.isfinite(p_arr)):
                    return 1e30, np.zeros(d, dtype=np.float64)
                lp_val, g_val = target.log_prob_and_grad(p_arr[None, :])
                if not np.isfinite(lp_val[0]):
                    return 1e30, np.zeros(d, dtype=np.float64)
                return -float(lp_val[0]), -g_val[0]

            res = minimize(
                nll_and_grad,
                x0,
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": iters, "gtol": gtol},
            )
        else:

            def nll(p: FloatArray) -> float:
                p_arr = np.asarray(p, dtype=np.float64)
                if not np.all(np.isfinite(p_arr)):
                    return 1e30
                lp_val = target.log_prob(p_arr[None, :])
                if not np.isfinite(lp_val[0]):
                    return 1e30
                return -float(lp_val[0])

            res = minimize(
                nll,
                x0,
                jac=False,
                method="L-BFGS-B",
                options={"maxiter": iters, "gtol": gtol},
            )
        cand = np.asarray(res.x, dtype=np.float64)
        fun = float(res.fun)
        if np.all(np.isfinite(cand)) and np.isfinite(fun) and fun < 1e29 and -fun >= lp0:
            return cand, -fun
        return x0.copy(), lp0

    first_idx = int(np.argmax(np.where(finite_mask, init_lp, -np.inf)))
    mode0, lp0 = _optimize(start_pts[first_idx], float(init_lp[first_idx]), primary_iters, 1e-4)
    modes: list[FloatArray] = [mode0]
    mode_lps: list[float] = [lp0]

    # When n_starts is omitted and max_modes == 1, the primary optimization suffices.
    run_secondary = n_starts is not None or max_modes > 1
    if run_secondary:
        chosen: list[FloatArray] = [start_pts[first_idx]]
        remaining = [i for i in range(n_pool) if i != first_idx and bool(finite_mask[i])]
        ordered: list[int] = []
        while remaining:
            best_pos = max(
                range(len(remaining)),
                key=lambda pos: min(
                    float(np.linalg.norm(start_pts[remaining[pos]] - pt)) for pt in chosen
                ),
            )
            idx = remaining.pop(best_pos)
            chosen.append(start_pts[idx])
            ordered.append(idx)

        n_secondary = 0
        secondary_cap = max_modes if n_starts is None else len(ordered)
        for idx in ordered:
            if n_secondary >= secondary_cap:
                break
            alt_pt = start_pts[idx]
            if min(float(np.linalg.norm(alt_pt - m_i)) for m_i in modes) <= min_separation:
                continue
            n_secondary += 1
            cand, lp_cand = _optimize(alt_pt, float(init_lp[idx]), secondary_iters, 1e-3)
            dists = [float(np.linalg.norm(cand - m_i)) for m_i in modes]
            nearest = int(np.argmin(dists))
            if dists[nearest] <= min_separation:
                if lp_cand > mode_lps[nearest]:
                    modes[nearest] = cand
                    mode_lps[nearest] = lp_cand
            else:
                mid = 0.5 * (modes[nearest] + cand)
                lp_mid = float(target.log_prob(mid[None, :])[0])
                if lp_mid < min(mode_lps[nearest], lp_cand) - valley_drop:
                    modes.append(cand)
                    mode_lps.append(lp_cand)
                elif lp_cand > mode_lps[nearest]:
                    modes[nearest] = cand
                    mode_lps[nearest] = lp_cand

    order = np.argsort(-np.asarray(mode_lps, dtype=np.float64))
    sorted_modes = np.asarray([modes[i] for i in order], dtype=np.float64)
    sorted_lps = np.asarray([mode_lps[i] for i in order], dtype=np.float64)
    keep = sorted_lps >= sorted_lps[0] - max_log_prob_drop
    return sorted_modes[keep][:max_modes], sorted_lps[keep][:max_modes]


def laplace_covariance(
    target: Target,
    mode: npt.ArrayLike,
    *,
    step: float = 1e-4,
    min_var: float = 1e-4,
    max_var: float | None = None,
    fallback_var: float | None = None,
) -> tuple[FloatArray, FloatArray]:
    r"""Estimate a local Laplace covariance from finite differences of the negative log-density.

    Evaluates the symmetric Hessian :math:`H = -\nabla^2\log\pi(x^*)` at ``mode``
    using batched central finite differences: ``2 * d`` gradient evaluations via
    :meth:`telescopic.Target.log_prob_and_grad` when ``target.has_grad`` is true,
    or ``2 * d**2 + 1`` density evaluations via :meth:`telescopic.Target.log_prob`
    when no gradient is supplied. The inverse Hessian is constructed from the
    eigendecomposition of ``H``, clipping positive-curvature variances into
    ``[min_var, max_var]`` and replacing non-positive or near-zero curvature
    directions with ``fallback_var``.

    Parameters
    ----------
    target : Target
        The target distribution; must define a log-density.
    mode : array_like, shape (d,)
        Finite point :math:`x^*` at which to evaluate the local Hessian.
    step : float
        Finite-difference step size, positive and finite.
    min_var : float
        Lower bound on eigenvalues of the returned covariance, positive and
        finite.
    max_var : float, optional
        Upper bound on eigenvalues of the returned covariance, at least
        ``min_var``. Defaults to ``max(1e4, min_var)``.
    fallback_var : float, optional
        Variance assigned to directions with non-positive or near-zero
        curvature, clipped to ``[min_var, max_var]``. Defaults to ``1.0``.

    Returns
    -------
    cov : ndarray, shape (d, d)
        Symmetric positive-definite local covariance estimate.
    hessian : ndarray, shape (d, d)
        Symmetrized finite-difference Hessian of :math:`-\log\pi` at ``mode``.

    Examples
    --------
    >>> import numpy as np
    >>> from telescopic import Target, examples
    >>> from telescopic.tuning import laplace_covariance
    >>> example = examples.gaussian(2)
    >>> target = Target(example.log_prob, grad=example.grad, vectorize=True)
    >>> cov, hessian = laplace_covariance(target, example.mean)
    >>> cov.shape, hessian.shape, bool(np.allclose(cov, example.cov, rtol=1e-5))
    ((2, 2), (2, 2), True)
    """
    instance("target", target, Target)
    if not target.has_log_prob:
        raise ValueError("laplace_covariance needs a target with a log-density")
    mode_arr = vector("mode", mode)
    d = len(mode_arr)
    step = real("step", step, 0.0, np.inf)
    min_var = real("min_var", min_var, 0.0, np.inf)
    if max_var is None:
        max_var_val = max(1e4, min_var)
    else:
        max_var_val = real("max_var", max_var, 0.0, np.inf)
        if max_var_val < min_var:
            raise ValueError(
                f"max_var must be at least min_var = {min_var:g}, not {max_var_val:g}"
            )
    if fallback_var is None:
        fb = float(np.clip(1.0, min_var, max_var_val))
    else:
        fb = float(np.clip(real("fallback_var", fallback_var, 0.0, np.inf), min_var, max_var_val))

    eye_d = np.eye(d, dtype=np.float64)
    hessian = np.zeros((d, d), dtype=np.float64)
    if target.has_grad:
        probes = np.vstack([mode_arr[None, :] + step * eye_d, mode_arr[None, :] - step * eye_d])
        lp_batch, g_batch = target.log_prob_and_grad(probes)
        valid = np.isfinite(lp_batch[:d]) & np.isfinite(lp_batch[d:])
        if np.any(valid):
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                hessian[valid] = -(g_batch[:d][valid] - g_batch[d:][valid]) / (2.0 * step)
        hessian[:, ~valid] = 0.0
        hessian = 0.5 * (hessian + hessian.T)
    else:
        n_pairs = d * (d - 1) // 2
        probes = np.empty((1 + 2 * d + 4 * n_pairs, d), dtype=np.float64)
        probes[0] = mode_arr
        probes[1 : 1 + d] = mode_arr[None, :] + step * eye_d
        probes[1 + d : 1 + 2 * d] = mode_arr[None, :] - step * eye_d
        offset = 1 + 2 * d
        for i in range(d):
            for j in range(i + 1, d):
                ei = step * eye_d[i]
                ej = step * eye_d[j]
                probes[offset] = mode_arr + ei + ej
                probes[offset + 1] = mode_arr + ei - ej
                probes[offset + 2] = mode_arr - ei + ej
                probes[offset + 3] = mode_arr - ei - ej
                offset += 4
        lp_vals = target.log_prob(probes)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            step_sq = np.float64(step) * np.float64(step)
            if np.isfinite(lp_vals[0]) and step_sq > 0.0:
                for i in range(d):
                    lp_p = lp_vals[1 + i]
                    lp_m = lp_vals[1 + d + i]
                    if np.isfinite(lp_p) and np.isfinite(lp_m):
                        hessian[i, i] = -(lp_p - 2.0 * lp_vals[0] + lp_m) / step_sq
                offset = 1 + 2 * d
                for i in range(d):
                    for j in range(i + 1, d):
                        stencil = lp_vals[offset : offset + 4]
                        if np.all(np.isfinite(stencil)):
                            entry = -(stencil[0] - stencil[1] - stencil[2] + stencil[3]) / (
                                4.0 * step_sq
                            )
                            hessian[i, j] = hessian[j, i] = entry
                        offset += 4

    if not np.all(np.isfinite(hessian)):
        hessian = np.zeros((d, d), dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(hessian)
    pos_tol = min(1e-7, 0.1 / max_var_val)
    positive = eigvals > pos_tol
    with np.errstate(divide="ignore", over="ignore"):
        inv_eigs = np.where(positive, 1.0 / np.where(positive, eigvals, 1.0), fb)
    cov_diag = np.where(positive, np.clip(inv_eigs, min_var, max_var_val), fb)
    cov: FloatArray = (eigvecs * cov_diag) @ eigvecs.T
    cov = 0.5 * (cov + cov.T)
    try:
        np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        diag_scale = np.where(np.diag(cov) > 0, np.diag(cov), min_var)
        cov = cov + 1e-10 * np.diag(diag_scale)
    return cov, hessian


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
    r"""Select a step size by scoring short coupled-chain pilots over a candidate grid.

    Draws ``n_pairs`` coupled starting pairs from ``initial`` and advances each
    candidate kernel ``kernel_at(eps)`` for ``n_steps`` iterations of
    :meth:`~telescopic.kernels.Kernel.coupled_step` using shared random streams
    derived from ``rng``. Each candidate is scored by early meetings,
    Mahalanobis distance contraction under ``cov``, and proximity of its
    empirical acceptance rate to ``target_acceptance``; candidates whose states
    become non-finite or whose acceptance collapses below ``0.08`` are rejected.

    Parameters
    ----------
    kernel_at : callable
        Maps a positive float step size to a :class:`~telescopic.kernels.Kernel`
        instance.
    target : Target
        The target distribution to sample.
    initial
        An object with ``rvs(random_state=generator)``, a callable
        ``initial(rng)`` or an array of points of shape ``(n, d)``, as for
        :func:`telescopic.initial.as_initial`.
    cov : array_like, shape (d, d)
        Positive-definite covariance matrix used to measure Mahalanobis
        contraction between the two chains.
    rng : None, int, numpy.random.SeedSequence or numpy.random.Generator
        The root of the random streams for starting pairs and coupled steps.
    candidates : array_like, shape (m,), optional
        Positive finite candidate step sizes to evaluate. Defaults to a
        nine-point geometric grid around :math:`1.4\,d^{-1/6}`.
    n_pairs : int
        Number of coupled pairs simulated per candidate, at least 1.
    n_steps : int
        Number of coupled steps per pair and candidate, at least 1.
    target_acceptance : float
        Target acceptance probability in ``(0, 1)``.

    Returns
    -------
    float
        The highest-scoring step size from the candidate grid.

    Examples
    --------
    >>> from telescopic import Target, examples, kernels
    >>> from telescopic.tuning import scan_step_size
    >>> example = examples.gaussian(2)
    >>> target = Target(example.log_prob, grad=example.grad, vectorize=True)
    >>> step = scan_step_size(
    ...     lambda eps: kernels.MALA(eps, cov=example.cov),
    ...     target, example.initial, example.cov, rng=0,
    ... )
    >>> 0.0 < step < 5.0
    True
    """
    if not callable(kernel_at):
        raise TypeError(f"kernel_at must be callable, not {type(kernel_at).__name__}")
    instance("target", target, Target)
    cov_mat, chol = covariance("cov", cov)
    d = len(cov_mat)
    inv_chol = inverse_lower(chol)
    n_pairs = integer("n_pairs", n_pairs, minimum=1)
    n_steps = integer("n_steps", n_steps, minimum=1)
    target_acceptance = real("target_acceptance", target_acceptance, 0.0, 1.0)
    if candidates is None:
        base = float(1.4 * d ** (-1.0 / 6.0))
        grid = base * np.array([0.20, 0.35, 0.50, 0.70, 0.90, 1.15, 1.40, 1.70, 2.05])
    else:
        grid = real_array(
            "candidates", candidates, "positive finite numbers of shape (m,)", ndmin=1
        )
        if grid.ndim != 1 or len(grid) == 0 or not np.all(np.isfinite(grid) & (grid > 0.0)):
            raise ValueError(
                "candidates must be a non-empty one-dimensional sequence of positive finite "
                "numbers"
            )
    root = root_seed(rng)
    dist = as_initial(initial)

    from telescopic.kernels.base import Kernel, evaluate, meets

    first_kernel = kernel_at(float(grid[0]))
    instance("kernel_at(step_size)", first_kernel, Kernel)
    first_kernel.check_target(target)
    first_kernel.check_ndim(d)

    gen_x = replicate_generator(root, TUNING, 0)
    gen_y = replicate_generator(root, TUNING, 1)
    pts_x = np.asarray([draw(dist, gen_x, d) for _ in range(n_pairs)], dtype=np.float64)
    pts_y = np.asarray([draw(dist, gen_y, d) for _ in range(n_pairs)], dtype=np.float64)
    base_sx = evaluate(target, pts_x, first_kernel.needs_grad)
    base_sy = evaluate(target, pts_y, first_kernel.needs_grad)
    d0 = np.linalg.norm((pts_x - pts_y) @ inv_chol.T, axis=1)

    best_score = -np.inf
    best_eps: float | None = None
    fallback_key: tuple[float, float] = (-1.0, -np.inf)
    fallback_eps = float(np.min(grid))

    for cand_idx, raw_eps in enumerate(grid):
        cand_eps = float(raw_eps)
        cand_kernel = first_kernel if cand_idx == 0 else kernel_at(cand_eps)
        if cand_idx > 0:
            instance("kernel_at(step_size)", cand_kernel, Kernel)
            cand_kernel.check_target(target)
            cand_kernel.check_ndim(d)
        if cand_kernel.needs_grad and base_sx.grad is None:
            sx = evaluate(target, pts_x.copy(), True)
            sy = evaluate(target, pts_y.copy(), True)
        else:
            sx = base_sx.take(slice(None))
            sy = base_sy.take(slice(None))
        sx.extra = cand_kernel.init_extra(sx)
        sy.extra = cand_kernel.init_extra(sy)

        streams = Streams(n_pairs)
        for pair in range(n_pairs):
            streams.assign(pair, replicate_generator(root, TUNING, 2 + pair))
        draws = streams.view(np.arange(n_pairs))

        accepted_count = 0
        met_step = np.full(n_pairs, n_steps, dtype=np.int64)
        finite = True
        for step_idx in range(n_steps):
            sx_prev = sx.x.copy()
            sy_prev = sy.x.copy()
            sx, sy = cand_kernel.coupled_step(target, sx, sy, draws)
            if not (np.all(np.isfinite(sx.x)) and np.all(np.isfinite(sy.x))):
                finite = False
                break
            accepted_count += int(np.sum(np.any(sx.x != sx_prev, axis=1)))
            accepted_count += int(np.sum(np.any(sy.x != sy_prev, axis=1)))
            met_now = meets(cand_kernel.markov_fields, sx, sy, slice(None))
            met_step = np.where(met_now & (met_step == n_steps), step_idx, met_step)

        acc_rate = accepted_count / (2 * n_pairs * n_steps)
        if finite:
            with np.errstate(over="ignore", invalid="ignore"):
                d_final = np.linalg.norm((sx.x - sy.x) @ inv_chol.T, axis=1)
            if not np.all(np.isfinite(d_final)):
                finite = False

        if finite:
            key = (acc_rate, -cand_eps)
            if key > fallback_key:
                fallback_key = key
                fallback_eps = cand_eps

        if finite and acc_rate >= 0.08:
            cand_score = 0.0
            for i in range(n_pairs):
                if met_step[i] < n_steps:
                    cand_score += 50.0 * (1.0 - met_step[i] / (2.0 * n_steps))
                else:
                    ratio = float(d_final[i]) / max(float(d0[i]), 1e-4)
                    cand_score += 18.0 * max(-4.0, min(4.0, -float(np.log(max(ratio, 1e-3)))))
            cand_score += 25.0 * float(np.exp(-12.0 * (acc_rate - target_acceptance) ** 2))
            if acc_rate < 0.20:
                cand_score -= 80.0 * (0.20 - acc_rate)
            if cand_score > best_score:
                best_score = cand_score
                best_eps = cand_eps

    return fallback_eps if best_eps is None else best_eps
