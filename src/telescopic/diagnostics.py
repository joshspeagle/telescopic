"""Diagnostics: bounds on the distance to stationarity, tail indices, warnings, gradient checks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple, cast

import numpy as np
import numpy.typing as npt

from telescopic._types import FloatArray, IntArray, integer, integral, real_array

if TYPE_CHECKING:
    from telescopic.results import Result
    from telescopic.tuning import TuningReport

__all__ = [
    "GradientCheck",
    "Issue",
    "LineCheck",
    "hill",
    "issues",
    "slow_pair_threshold",
    "tuning_disagreement",
    "tv_bound",
    "variance_share",
    "w1_bound",
    "wide_start",
]

# The initial width above which a start counts as far wider than the target: silent on
# the examples' default starts, which reached 14.1, and on the starts 10 times wider than the
# target, which reached 21.5; above it on most starts 100 times wider (DECISIONS #259).
WIDE_START = 30.0

# The marginal warning flags a deviation whose two-sided chance under the reference is
# below 2 Phi(-4): of an estimate from the reference's p, by the t distribution with R - 1
# degrees of freedom that the estimates' intervals use; or of R equal replicates, all 0 or
# all 1, by their binomial bound. Replicates within _ROUNDING of 0 or 1 count as equal to
# it: each replicate's weights sum to 1 only up to rounding.
_MARGINAL_CHANCE = math.erfc(4 / math.sqrt(2))
_ROUNDING = 1e-9


# Spec section 3.6.
def tv_bound(
    meeting_times: npt.ArrayLike, lag: int, t: npt.ArrayLike
) -> tuple[FloatArray, FloatArray]:
    r"""Estimated upper bound on the total variation distance to the target.

    When :math:`\pi_t` converges to :math:`\pi`,

    .. math:: d_{TV}(\pi_t, \pi) \le \mathbb E\big[\max(0, \lceil (\tau - L - t)/L \rceil)\big]

    (Biswas, Jacob & Vanetti 2019, Theorem 2.5), estimated by the average over replicates
    of :math:`N_r(t) = \max(0, \lceil (\tau_r - L - t)/L \rceil)` and reported as
    :math:`\min(1, \cdot)`, with the standard error of that average.

    Parameters
    ----------
    meeting_times : array_like of int, shape (R,)
        The meeting times :math:`\tau`. A censored pair, given as its cap plus 1, the
        least meeting time it can have, makes the estimate at most the one without a cap.
    lag : int
        The lag :math:`L` of the runs that produced the meeting times.
    t : array_like of int
        Times at which to bound the distance.

    Returns
    -------
    bound, standard_error : ndarray, shape of ``t``
        The standard error is the sample standard deviation of the :math:`N_r(t)` divided
        by :math:`\sqrt R`, of the average before it is capped at 1; ``nan`` for
        :math:`R = 1`.

    Notes
    -----
    Computed as :math:`\sum_{j \ge 1} \hat S(t + jL)` with the empirical survival
    function :math:`\hat S(u) = R^{-1}\#\{\tau > u\}`, and the second moment as
    :math:`\sum_{j \ge 1} (2j - 1)\hat S(t + jL)`, in :math:`O(R + \max\tau)`.
    """
    average, error = _tv_average(meeting_times, lag, t)
    bound: FloatArray = np.minimum(1.0, average)
    return bound, error


def _tv_average(
    meeting_times: npt.ArrayLike, lag: int, t: npt.ArrayLike
) -> tuple[FloatArray, FloatArray]:
    # tv_bound's average and standard error, before the cap at 1.
    tau = real_array("meeting_times", meeting_times, "integers of shape (R,)")
    if tau.ndim != 1 or len(tau) == 0 or not integral(tau, 0):
        raise ValueError(
            "meeting_times must be a non-empty one-dimensional array of non-negative "
            "integers: give a censored pair as its cap plus 1"
        )
    counts = np.bincount(tau.astype(np.int64))
    # Not (len(tau) - cumulative counts) / len(tau), which rounds differently.
    survival = 1.0 - np.cumsum(counts) / len(tau)
    average = _lagged_tail(survival, lag, t)
    # sum_r N_r = sum_j #{tau > t + jL} = A(t), and sum_r N_r^2 = sum_j (2j - 1) #{...},
    # which is A(t) + 2 sum_{i >= 1} A(t + iL); the counts are exact integers.
    above = len(tau) - np.cumsum(counts, dtype=np.float64)
    tails = _lagged_tail(above, lag, np.arange(len(above)))
    sums = _lagged_tail(above, lag, t)
    return average, _standard_error(sums, sums + 2 * _lagged_tail(tails, lag, t), len(tau))


# Spec section 3.6.
def w1_bound(
    distance_owner: npt.ArrayLike,
    distance_time: npt.ArrayLike,
    distance: npt.ArrayLike,
    n_replicates: int,
    lag: int,
    t: npt.ArrayLike,
) -> tuple[FloatArray, FloatArray]:
    r"""Estimated upper bound on the 1-Wasserstein distance to the target.

    When the mean of every 1-Lipschitz function under :math:`\pi_t` converges to its mean
    under :math:`\pi`,

    .. math:: d_{W_1}(\pi_t, \pi) \le \mathbb E\Big[\sum_{j=1}^{\lceil(\tau - L - t)/L\rceil}
              \lVert X_{t+jL} - Y_{t+(j-1)L}\rVert\Big]

    (Biswas, Jacob & Vanetti 2019), estimated by the average over replicates of each
    replicate's sum, with the standard error of that average. It depends on the
    parameterization of the target.

    Parameters
    ----------
    distance_owner, distance_time, distance : array_like, shape (M,)
        The replicate, time :math:`s` and distance :math:`\lVert X_s - Y_{s-L}\rVert` of
        each record, for :math:`L \le s < \tau`, pooled over replicates, as
        :class:`telescopic.engine.Replicates` holds them.
    n_replicates : int
        The number of replicates :math:`R`, including those with no recorded distance.
    lag : int
        The lag :math:`L` of the runs that recorded the distances.
    t : array_like of int
        Times at which to bound the distance.

    Returns
    -------
    bound, standard_error : ndarray, shape of ``t``
        The standard error is the sample standard deviation of the replicates' sums
        divided by :math:`\sqrt R`, those without a record counting as 0; ``nan`` for
        :math:`R = 1`.

    Notes
    -----
    Costs :math:`O(M \log M + \max s)`.
    """
    n_replicates = integer("n_replicates", n_replicates, minimum=1)
    lag = integer("lag", lag, minimum=1)
    owners = real_array("distance_owner", distance_owner, "integers of shape (M,)", dtype=None)
    times = real_array("distance_time", distance_time, "integers of shape (M,)", dtype=None)
    distances = real_array("distance", distance, "real numbers of shape (M,)")
    if times.ndim != 1 or not owners.shape == times.shape == distances.shape:
        raise ValueError(
            "distance_owner, distance_time and distance must have one shape (M,), not "
            f"{owners.shape}, {times.shape} and {distances.shape}"
        )
    if not integral(owners, 0):
        raise ValueError("distance_owner must be non-negative integers")
    n_owners = len(np.unique(owners))
    if n_owners > n_replicates:
        raise ValueError(
            f"distance_owner holds {n_owners} replicates, more than n_replicates = {n_replicates}"
        )
    if not integral(times, 0):
        raise ValueError("distance_time must be non-negative integers")
    if not np.all(np.isfinite(distances) & (distances >= 0)):
        raise ValueError("distance must be finite and non-negative")
    times = times.astype(np.int64)
    total = np.bincount(times, weights=distances)
    sums = _lagged_tail(total, lag, t)
    bound: FloatArray = sums / n_replicates
    squares = _lagged_tail(_squares(owners, times, distances, lag), lag, t)
    return bound, _standard_error(sums, squares, n_replicates)


def _squares(owners: IntArray, times: IntArray, distances: FloatArray, lag: int) -> FloatArray:
    # The sum over replicates of W_r(u)^2, W_r(u) = sum_{j >= 0} d_r(u + jL), at each time u,
    # spread as values that _lagged_tail sums: a replicate's record at s with W_r(s) = S
    # adds S^2 - (S - d)^2 = d (2S - d) at s, which telescopes along s, s + L, ...
    remainder = times % lag
    order = np.lexsort((times, remainder, owners))
    owners, times, distances, remainder = (
        owners[order],
        times[order],
        distances[order],
        remainder[order],
    )
    first = np.ones(len(times), dtype=bool)
    first[1:] = (owners[1:] != owners[:-1]) | (remainder[1:] != remainder[:-1])
    starts = np.flatnonzero(first)
    ends = np.append(starts[1:], len(times))[np.cumsum(first) - 1]
    # Each record's suffix sum within its replicate and residue, S.
    suffix = np.append(np.cumsum(distances[::-1])[::-1], 0.0)
    within = suffix[:-1] - suffix[ends]
    squares: FloatArray = np.bincount(times, weights=distances * (2 * within - distances))
    return squares


def _standard_error(sums: FloatArray, squares: FloatArray, n: int) -> FloatArray:
    # The standard error of the mean of n terms from their sum and sum of squares. The
    # variance loses relative precision of about eps (1 + mean^2 / variance) to the
    # difference; centering would need each replicate's term at each time.
    if n < 2:
        return np.full(np.shape(sums), np.nan)
    variance = np.maximum(0.0, squares - sums * sums / n) / (n - 1)
    error: FloatArray = np.sqrt(variance / n)
    return error


def _lagged_tail(values: FloatArray, lag: int, t: npt.ArrayLike) -> FloatArray:
    # sum_{j >= 1} values[t + jL], with values zero past the end. tail[i, r] sums values
    # over the times i'L + r with i' >= i; the padding adds a last row of zeros.
    lag = integer("lag", lag, minimum=1)
    times = real_array("t", t, "integers", dtype=None)
    if not integral(times, 0):
        raise ValueError(f"t must be non-negative integers, not {times}")
    # Past the end every sum is 0, so a larger t needs no larger integer.
    clamped = np.minimum(times, len(values)).astype(np.int64)
    rows = -(-len(values) // lag) + 1
    padded = np.zeros(rows * lag)
    padded[: len(values)] = values
    tail = np.cumsum(padded.reshape(rows, lag)[::-1], axis=0)[::-1]
    sums: FloatArray = tail[np.minimum(clamped // lag + 1, rows - 1), clamped % lag]
    return sums


def hill(values: npt.ArrayLike, n_tail: int) -> float:
    r"""Hill's estimate of the tail index :math:`\alpha` of positive values.

    .. math:: \hat\alpha = \Big[\frac{1}{k}\sum_{i=1}^{k}
              \log\frac{x_{(n-i+1)}}{x_{(n-k)}}\Big]^{-1}

    from the :math:`k` = ``n_tail`` largest of :math:`n` values. A tail
    :math:`P(X > x) \propto x^{-\alpha}` has finite moments below :math:`\alpha` only. The
    estimate converges to :math:`\alpha` for such a tail when :math:`k` grows and
    :math:`k/n` falls to 0. At :math:`k = n/10` an exponential tail, which has no index,
    reads about 3.1, and a mixture of two scales can read below 2.
    Where ties make the smallest value the threshold :math:`x_{(n-k)}`, as when most
    meeting times take their smallest possible value, the estimate is undefined: above such
    ties it reads a light tail as a heavy one. With ``n_tail`` :math:`= \lfloor n/10
    \rfloor`, as in the ``tail`` warning of :meth:`telescopic.Result.check`, this happens
    when nine values in ten or more share the smallest.

    Parameters
    ----------
    values : array_like, shape (n,)
        Positive, finite values.
    n_tail : int
        The number :math:`k` of upper order statistics, :math:`1 \le k < n`.

    Returns
    -------
    float
        ``nan`` where ties make the smallest value the threshold, and otherwise ``inf``
        when the :math:`k + 1` largest values are equal.
    """
    x = real_array("values", values, "real numbers of shape (n,)")
    if x.ndim != 1:
        raise ValueError(f"values must have shape (n,), not {x.shape}")
    x = np.sort(x)
    n_tail = integer("n_tail", n_tail)
    if not 1 <= n_tail < len(x):
        raise ValueError(
            f"n_tail must be at least 1 and below the number of values, {len(x)}, not {n_tail}"
        )
    if not (x[0] > 0 and x[-1] < np.inf):
        raise ValueError(f"values must be positive and finite, not in [{x[0]}, {x[-1]}]")
    if x[1] == x[-n_tail - 1] == x[0]:
        return np.nan
    mean_log = float(np.mean(np.log(x[-n_tail:] / x[-n_tail - 1])))
    return np.inf if mean_log == 0 else 1.0 / mean_log


def variance_share(values: npt.ArrayLike) -> FloatArray:
    """The largest share of one replicate in the sample variance of each column.

    It falls to 0 as :math:`R` grows for values of finite variance. A small share does not
    show light tails: a rare large value that was not drawn leaves none.

    Parameters
    ----------
    values : array_like, shape (R,) or (R, p)
        Replicate values.

    Returns
    -------
    ndarray, shape () or (p,)
        0 for a column without variance, or whose values differ only by rounding.
    """
    values = real_array("values", values, "real numbers of shape (R,) or (R, p)")
    if values.ndim not in (1, 2) or len(values) == 0:
        raise ValueError(f"values must have shape (R,) or (R, p) with R >= 1, not {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("values must be finite")
    squares = (values - values.mean(axis=0)) ** 2
    total = squares.sum(axis=0)
    # Spreads of a few units in the last place of the values are rounding, not variance.
    rounding = len(values) * (8 * np.finfo(np.float64).eps * np.abs(values).max(axis=0)) ** 2
    share: FloatArray = np.divide(
        squares.max(axis=0), total, out=np.zeros_like(total), where=total > rounding
    )
    return share


# Spec section 4.4.
@dataclass(frozen=True, eq=False)
class GradientCheck:
    r"""What the gradient check of a sampler built with a gradient compared.

    At each of 8 draws :math:`x` of :math:`\pi_0` the check compares, along the
    direction :math:`u` between two further draws, the change of :math:`\log\pi` that
    the gradient predicts with central differences of the log-density at steps
    :math:`h u`, :math:`h = \epsilon^{1/3}` for the epsilon :math:`\epsilon` of the
    dtype of the log-density's values:

    .. math:: \Delta = \big|\nabla\log\pi(x)\cdot u - D_u\big|,
       \qquad D_u = \frac{\log\pi(x + hu) - \log\pi(x - hu)}{2h},

    and a line disagrees when :math:`\Delta` exceeds its tolerance, 10 times the
    estimated error of the comparison: the truncation of the differences, from a second
    difference at :math:`2hu`, and the rounding of the log-density and of the gradient.
    All the figures are in nats along :math:`u`, across the spread of :math:`\pi_0`. The
    gradient and the log-density are ``grad`` and ``log_prob``, or the two parts of
    ``log_prob_and_grad``.

    Attributes
    ----------
    draw : ndarray of int, shape (n,)
        Which of the 8 draws, numbered from 1, each compared line starts from.
    gap : ndarray, shape (n,)
        :math:`\Delta` of each line.
    tolerance : ndarray, shape (n,)
        The tolerance of each line.
    predicted : ndarray, shape (n,)
        The change :math:`\nabla\log\pi(x)\cdot u` that the gradient predicts on each line.
    n_skipped : int
        Draws skipped because the density is zero or the gradient is not finite there.
    n_unusable : int
        Lines not compared because they reach zero density, or because their steps round
        away in the dtype of ``log_prob``, as with a float32 ``log_prob`` and a start whose
        spread is tiny beside its distance from 0.
    """

    draw: IntArray
    gap: FloatArray
    tolerance: FloatArray
    predicted: FloatArray
    n_skipped: int
    n_unusable: int

    @property
    def n_failed(self) -> int:
        """The lines whose two rates differ by more than the tolerance.

        Returns
        -------
        int
        """
        return int((self.gap > self.tolerance).sum())

    @property
    def ratio(self) -> FloatArray:
        """The gap of each line over its tolerance, which sizes each line's disagreement.

        ``inf`` for a gap above a tolerance of 0, and 0 for a gap of 0. The check decides
        on ``gap > tolerance`` itself, and uses the ratio only to choose the line that its
        warning describes.

        Returns
        -------
        ndarray, shape (n,)
        """
        ratio: FloatArray = np.divide(
            self.gap,
            self.tolerance,
            out=np.where(self.gap > 0, np.inf, 0.0),
            where=self.tolerance > 0,
        )
        return ratio


UNSETTLED = 0.01  # nats


# Spec section 4.4a.
@dataclass(frozen=True, eq=False)
class LineCheck:
    r"""What the check of a gradient along lines found before a run.

    The check draws 16 lines, each between two draws of the initial distribution that the
    replicates start from, in the automatic mode the fitted one. Along each it compares the
    change of the log-density with the integral of the gradient,

    .. math:: \log\tilde\pi(y) - \log\tilde\pi(x) = \int_0^1
              \nabla\log\tilde\pi\bigl(x + s(y - x)\bigr) \cdot (y - x)\,ds,

    which holds for almost every pair of points exactly where the density has no jump and
    the gradient is right. A kink satisfies it. The estimates of a result take control
    variates by default only when the check found nothing against them
    (:doc:`/concepts/control-variates`), and a run warns where the two sides differ by more
    than 0.01 nats. A run of fewer than :math:`\max(10d, 40)` replicates, whose estimates
    are plain, does not do it, unless it has ``start`` or ``checkpoint``.

    Attributes
    ----------
    ends : ndarray, shape (n, 2, d)
        The ends of the lines, in the coordinates of the target: 16 lines, or fewer where
        draws coincide or the density at them is 0.
    gap : ndarray, shape (n_lines,)
        The difference of the two sides, in nats, on each line.
        None is given where the check met a density of 0 or a gradient that is not finite.
    tolerance : ndarray, shape (n_lines,)
        The tolerance of each line: that of the integral, plus 10 times the rounding.
    n_evaluations : int
        The points on the lines at which the check evaluated the log-density.
    reason : str
        Why the estimates take no control variates, or ``""`` where the check passed.
    """

    ends: FloatArray
    gap: FloatArray
    tolerance: FloatArray
    n_evaluations: int
    reason: str

    @property
    def n_lines(self) -> int:
        """The lines compared.

        Returns
        -------
        int
        """
        return len(self.gap)

    @property
    def n_failed(self) -> int:
        """The lines whose two sides differ by more than the tolerance.

        Returns
        -------
        int
        """
        return int((self.gap > self.tolerance).sum())

    def _is_off(self) -> bool:
        # Whether a line fails by more than UNSETTLED, which warns: solvers of differential
        # equations leave smaller gaps.
        return bool((self.gap > np.maximum(self.tolerance, UNSETTLED)).any())

    @property
    def n_unsettled(self) -> int:
        """The lines that do not settle, as with many kinks or rounding.

        Their tolerance stayed above 0.01 nats, so that a jump of that size could hide. The
        estimates take no control variates where more than half of the lines are such.

        Returns
        -------
        int
        """
        return int((self.tolerance > UNSETTLED).sum())


# Spec section 7.4.
class Issue(NamedTuple):
    """A condition that applies to a result and makes it warn, or for ``"variance"`` a note.

    Attributes
    ----------
    kind : str
        ``"censored"``, ``"late"``, ``"variance"``, ``"tail"``, ``"tuning"``, ``"wide"``,
        ``"slow"`` or ``"marginal"``.
    message : str
    """

    kind: str
    message: str

    @property
    def is_note(self) -> bool:
        """Whether the summary notes the condition and no run warns of it.

        That holds for ``"variance"``, which many right runs show: on 207 runs of the Stan
        benchmark with it, 4.8% of the estimates were more than 2 standard errors off,
        against 4.2% on the other runs of the same models.

        Returns
        -------
        bool
        """
        return self.kind == "variance"


# Spec section 7.4.
def issues(result: Result) -> list[Issue]:
    """The warnings and notes that apply to ``result`` (Warnings, in :doc:`/reference/warnings`).

    Parameters
    ----------
    result : Result
        The result to check.

    Returns
    -------
    list of Issue
        Empty for a run with no warning and no note.
    """
    found = []
    values = result.diagnostics()
    if result.n_censored:
        # A pair that starts where the density is zero may never meet, so no cap would
        # leave the run waiting forever.
        censored = result.index[np.isinf(result.meeting_times)]
        outside = int(np.isin(censored, result._replicates.zero_density).sum())
        remedy = (
            f"{outside} of them started where the target density is zero, from which a "
            f"pair may never meet; {_support_remedy(result.tuning, result.kernel)}"
            ", and run a new sampler with a larger max_iter"
            if outside
            else "run a new sampler with a larger max_iter, or none"
        )
        # A file of version 0.5.0 or earlier holds no estimate of its censored pairs.
        cap = cast(int, result.max_iter)
        effect = (
            " and are excluded, which biases the estimates"
            if result._replicates.excludes_censored
            else "; their estimates stop there, which gives the result the bias of one chain "
            f"after about {cap - result.lag} steps (max_iter - lag)"
        )
        found.append(
            Issue(
                "censored",
                f"{result.n_censored} of {len(result.meeting_times)} pairs reached max_iter = "
                f"{cap} without meeting{effect}; {remedy}",
            )
        )
    if values["late_fraction"] > 0.25:
        found.append(
            Issue(
                "late",
                f"{values['late_fraction']:.0%} of the pairs were still unmet at k + lag, "
                "so k may be too small: the bias correction is large and the variance high; run "
                "a new sampler with a larger k and another rng",
            )
        )
    # A squared deviation above both the sum of the others' and 160 times their mean; the
    # second binds below R = 161, where light tails alone often give one replicate more
    # than half (#260). No share can exceed it below 14 replicates.
    if values["variance_share"] > max(0.5, 160 / (result.n_replicates + 159)):
        found.append(
            Issue(
                "variance",
                f"replicate {values['variance_share_replicate']} holds "
                f"{values['variance_share']:.0%} of the variance of "
                f"{values['variance_share_of']}: heavy tails or rare excursions can make the "
                "error bars unreliable; check the initial distribution, and look for a mode "
                "that the other replicates missed",
            )
        )
    # The tail index is nan, which compares false, below 500 replicates.
    if values["tail_index"] < 2:
        found.append(
            Issue(
                "tail",
                f"the meeting times look heavy-tailed (tail index {values['tail_index']:.2f} "
                "< 2), so the variance of the estimates may be infinite; look at the "
                "survival function of plot_meeting_times, and at the kernel",
            )
        )
    disagreement = tuning_disagreement(result.tuning)
    if disagreement:
        found.append(Issue("tuning", disagreement))
    # Listed unless k exceeds the pilot rule's, since a larger k is the warning's remedy.
    if result._k_rule is not None and result.k <= result._k_rule:
        wide = wide_start(result.tuning)
        if wide:
            found.append(Issue("wide", wide))
    threshold = slow_pair_threshold(result.lag, result.m)
    if np.max(result._earliest_meeting) > threshold:
        found.append(
            Issue(
                "slow",
                f"a pair was still unmet after {threshold} iterations; the meeting times may "
                "be heavy-tailed; look at the kernel and the initial distribution",
            )
        )
    miss = _marginal_miss(result)
    if miss:
        found.append(Issue("marginal", miss))
    return found


def _marginal_miss(result: Result) -> str | None:
    # The plain estimates of P(x_D < q_k) against the tuning report's reference marginal;
    # without control variates, they cost no evaluation of the target.
    from scipy import stats

    tuning = result.tuning
    if tuning is None or tuning.marginal is None or result.n_kept < 2:
        return None
    column, q, p = tuning.marginal
    estimate = result.estimate(lambda x: x[:, column, None] < q, control_variates=False)
    n, name = result.n_kept, result.names[column]
    cutoff = stats.t.isf(_MARGINAL_CHANCE / 2, n - 1)
    misses = []
    for q_k, p_k, value, error, values in zip(
        q, p, estimate.value, estimate.standard_error, estimate.replicates.T, strict=True
    ):
        equal = next((e for e in (0, 1) if np.all(np.abs(values - e) <= _ROUNDING)), None)
        if equal is not None:
            # R equal replicates: the standard error is 0, so their binomial chance decides.
            if (p_k if equal else 1 - p_k) ** n < _MARGINAL_CHANCE:
                misses.append(
                    f"P({name} < {q_k:.4g}) is {equal} in all {n} replicates, against {p_k:.3g}"
                )
        elif error > 0 and abs(value - p_k) > cutoff * error:
            misses.append(
                f"P({name} < {q_k:.4g}) is {value:.3g} ± {error:.2g} against {p_k:.3g}, "
                f"{abs(value - p_k) / error:.1f} standard errors away"
            )
    if not misses:
        return None
    return (
        f"the run's estimates miss the tuning step's reference marginal of coordinate "
        f"{column} ({name}): {'; '.join(misses)}; the run likely missed part of the "
        f"distribution of {name}; look for a region that the replicates did not reach, and "
        "at the kernel and the initial distribution"
    )


def _support_remedy(tuning: TuningReport | None, kernel: object) -> str:
    # The advice for pairs that start where the target density is zero (spec section
    # 4.2). Every strategy of the automatic mode but the random walk starts the pairs from
    # its fitted initial distribution, which can reach outside a bounded support; with
    # lower and upper, which put the kernel through a Pullback, it fits on the unbounded
    # scale, unless the support is not the box. str(kernel) also reads a loaded result's.
    if tuning is None or tuning.strategy in (None, "random_walk"):
        return "draw the initial distribution inside the support of the target"
    fitted = "the automatic mode's fitted initial distribution reaches outside the support"
    if str(kernel).startswith("Pullback("):
        return f"{fitted} of the target, which the bounds given do not describe: name a kernel"
    return (
        f"{fitted} of the target: give lower and upper, with which it works on the "
        "unbounded scale, or name a kernel"
    )


# Spec section 6.3.
def slow_pair_threshold(lag: int, m: int) -> int:
    r"""The time :math:`\max(10^4, 10\max(L, m))` past which a pair is slow.

    Parameters
    ----------
    lag : int
        At least 1.
    m : int
        At least 0.

    Returns
    -------
    int
    """
    return max(10_000, 10 * max(integer("lag", lag, minimum=1), integer("m", m, minimum=0)))


# Spec section 5.3.
def tuning_disagreement(tuning: TuningReport | None) -> str | None:
    r"""The warning about tuning chains that disagree, or ``None``.

    The chains disagree when, in some coordinate, their means spread more widely than the
    chains themselves: :math:`\hat R > \sqrt 2`, a sign of several modes or of chains
    that have not converged. Chains that agree do not show that the target has one mode.
    The warning also names the coordinates whose :math:`\hat R` is NaN, where every
    chain sat at one value, so the pilot never moved in them.

    Parameters
    ----------
    tuning : TuningReport or None
        The report of the tuning pilot; ``None`` when nothing was tuned.

    Returns
    -------
    str or None
        The warning's text; ``None`` when the chains agree, when nothing was tuned, or
        for a report without pilot chains, whose ``rhat`` is ``None``.
    """
    if tuning is None or tuning.rhat is None or np.all(tuning.rhat <= np.sqrt(2)):
        return None
    nan = np.isnan(tuning.rhat)
    largest = np.max(tuning.rhat, where=~nan, initial=0.0)
    parts = []
    if largest > np.sqrt(2):
        parts.append(
            f"the tuning chains disagree (R-hat up to {largest:.2f}): the target may have "
            "several modes, or the chains may not have converged; several modes can "
            "make some pairs take very long to meet, and pairs that never leave one mode miss the "
            "others; unless the initial distribution already covers every mode, use one "
            "that does"
        )
    if nan.any():
        parts.append(
            f"the tuning chains never moved in coordinates {np.flatnonzero(nan).tolist()} "
            "(R-hat NaN), so the tuned kernel barely moves in them either: check that "
            "float64 resolves the target's scale at their values, or give the kernel's "
            "parameters"
        )
    return "; and ".join(parts)


def wide_start(tuning: TuningReport | None) -> str | None:
    r"""The warning about an initial distribution far wider than the target, or ``None``.

    The tuning pilot shows a start far wider than the target when the report's
    ``initial_width``, defined in :attr:`telescopic.tuning.PilotRun.initial_width`,
    exceeds 30. From such a start, ``k`` from the 99% quantile of the pilot's meeting
    times can leave a few replicates still on their way to the target, and those can
    dominate the variance of the estimates. When the warning is emitted and listed is
    stated in :doc:`/reference/warnings`.

    Parameters
    ----------
    tuning : TuningReport or None
        The report of the tuning pilot; ``None`` when nothing was tuned.

    Returns
    -------
    str or None
        The warning's text; ``None`` when the start is at most 30 times wider, when
        nothing was tuned, or for a report without pilot chains, whose
        ``initial_width`` is ``None``.
    """
    if tuning is None or tuning.initial_width is None or tuning.initial_width <= WIDE_START:
        return None
    return (
        f"the initial distribution is about {tuning.initial_width:.0f} times wider than the "
        "target, by the standard deviations of its draws against those of the tuning "
        "chains: k from the 99% quantile of the pilot meeting times can leave a few "
        "replicates on their way to the target, which can dominate the variance; use a "
        "narrower initial distribution, or else give a larger k by hand; a confirmation "
        "round of pilot pairs at lag k is an option (A start far wider than the target, "
        "in the guide 'Set k, m, the lag, thin and max_iter')"
    )
