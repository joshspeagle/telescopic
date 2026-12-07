"""Cross-fitted Stein control variates for the estimates of a coupled run."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_array

from telescopic._types import FloatArray, instance, real
from telescopic.results import Estimate, Result, _estimate
from telescopic.target import Target
from telescopic.warnings import InputWarning, warn
from telescopic.warps import Pullback, Warp

__all__ = ["control_variate_estimate"]

# Spec R-OUT-CV.
_FOLDS = 4
# A training fold whose Stein terms have a mean too far from 0, in any column, is not
# fitted: the identity E[z] = 0 that the correction needs fails there. "Too far" is a t
# test at this false-alarm rate for a valid run, split over the folds and columns.
_FALSE_ALARM = 1e-3
# The relative excess of the jackknife error over the plain one below which the two are
# taken as equal, far above the rounding of computing one number two ways.
_ROUNDING = 1e-9


def control_variate_estimate(
    result: Result,
    h: Callable[[FloatArray], npt.ArrayLike],
    target: Target,
    level: float = 0.95,
) -> Estimate:
    r"""Estimate :math:`\pi(h)` with Stein control variates, keeping it unbiased.

    Each replicate's control variates are the Stein terms of the constant and linear
    fields of each coordinate :math:`j` on the scale :math:`u` that the kernel ran on,

    .. math:: z_r = \hat\pi_r\bigl(\partial_j \log\tilde\pi(u),\;
              u_j\,\partial_j \log\tilde\pi(u) + 1\bigr)_{j=1}^d,

    whose expectation is 0 when :math:`\tilde\pi` is continuously differentiable on its
    support and vanishes at its edge (Assaraf & Caffarel 1999; Mira, Solgi & Imparato
    2013). :math:`u = x` for a plain kernel; for a :class:`~telescopic.warps.Pullback`,
    :math:`u = T^{-1}(x)` and :math:`\tilde\pi` is the pulled-back density, which
    vanishes at the edge of a box that the warp maps onto. The replicates fall into 4
    folds by their position modulo 4, and the replicates :math:`a_r = \hat\pi_r(h)` of
    fold :math:`f` are adjusted by weights fitted on the other three,

    .. math:: a_r^{\mathrm{cv}} = a_r - z_r \hat\beta^{(-f)}, \qquad r \in I_f,

    so that :math:`\mathbb E[a_r^{\mathrm{cv}}] = \mathbb E[a_r]` exactly when no pair
    was censored. The weights are the least-squares coefficients of :math:`a` on
    :math:`(1, z)`, for each column of :math:`h`, kept only where their exact
    leave-one-out error is below that of the mean alone. They are 0 for a fold whose
    design has a leverage of 1, or whose mean of :math:`z` is far from 0 in some
    column: beyond the Student-t quantile at which, were the Stein terms normal, a run
    would raise this in any fold or column with probability at most :math:`10^{-3}`.
    The weights are fitted on the replicates they adjust, so the adjusted replicates
    are not independent, and the interval is Student's t with the jackknife standard
    error, which counts the error of the weights,

    .. math:: \mathrm{se}^2 = \frac{R - 1}{R} \sum_{i=1}^R
              \bigl(\hat\theta_{(i)} - \bar\theta_{(\cdot)}\bigr)^2,

    where :math:`\hat\theta_{(i)}` is the estimate without replicate :math:`i`, its
    weights refitted with the same folds and the same columns kept, in closed form from
    the leverages. The jackknife overstates the variance (Efron & Stein 1981), most
    where :math:`R` is small against :math:`2d`: at a level of 0.95, with :math:`R`
    from 12 to 320 and :math:`2d` from 2 to 40, the interval covered 0.93 to 0.999 on
    Gaussian, Gamma and Beta targets; Student's t on the adjusted replicates alone
    covered down to 0.90. Where :math:`R` is small against :math:`2d` the interval can
    be wider than the plain one, which warns. Like the plain interval, it needs values
    that are not heavy-tailed, and the adjustment can make them more so: on Student's
    t with 5 degrees of freedom, :math:`h = x^2`, whose Stein terms are bounded and
    remove only the light center of its variance, it covered 0.82 to 0.87 for
    :math:`R` from 12 to 256, the plain interval 0.89 to 0.92. Where :math:`h` lies
    in the span of the Stein terms, the estimate is exact up to rounding and the
    interval, of rounding width, may not contain the exact value.

    Parameters
    ----------
    result : Result
        A run. A loaded result whose kernel was a ``Pullback`` has lost its warp.
    h : callable
        Maps points of shape ``(n, d)``, a read-only array, to values of shape ``(n,)``
        or ``(n, p)``.
    target : Target
        The run's target, with its gradient. Its counters grow by the evaluations at
        the atoms.
    level : float
        Confidence level of the interval, in (0, 1).

    Returns
    -------
    Estimate
        Of shape ``()`` or ``(p,)``; ``replicates``, of shape ``(R,)`` or ``(R, p)``,
        holds the adjusted :math:`a_r^{\mathrm{cv}}`; ``standard_error`` is the
        jackknife's, and the interval Student's t with :math:`R - 1` degrees of freedom
        on it.

    Raises
    ------
    ValueError
        If ``target`` has no gradient; if ``result`` was loaded and its kernel was a
        ``Pullback``; if the log-density is ``-inf`` at an atom, or the gradient on the
        kernel's scale is not finite at one.

    Warns
    -----
    InputWarning
        Returning the plain estimate of :meth:`~telescopic.Result.estimate`: where the
        run evaluated a log-density of ``-inf`` (``result.n_outside_support``), so that
        its support may end where the density does not vanish; where the kernel holds a
        ``Pullback`` below its top; where no fold has more than :math:`2d + 2` training
        replicates. Keeping the estimate: where the Stein terms of some training folds
        do not average to 0, which leaves those folds unadjusted; where the jackknife
        standard error of some value exceeds the plain estimate's, as when the
        control variates do not reduce the error or the replicates are too few.

    Notes
    -----
    Cost: one gradient at each run of repeated atoms, and 4 pseudo-inverses of
    :math:`2d + 1` columns and about :math:`3R/4` rows, which also give the jackknife.

    References
    ----------
    Efron, B. & Stein, C. (1981). The jackknife estimate of variance. Annals of
    Statistics 9, 586-596.

    Assaraf, R. & Caffarel, M. (1999). Zero-variance principle for Monte Carlo
    algorithms. Physical Review Letters 83, 4682.

    Mira, A., Solgi, R. & Imparato, D. (2013). Zero variance Markov chain Monte Carlo
    for Bayesian estimators. Statistics and Computing 23, 653-662.

    Examples
    --------
    >>> from telescopic import Target, examples, sample
    >>> from telescopic.control_variates import control_variate_estimate
    >>> example = examples.gaussian(2, rho=0.7)
    >>> result = sample(
    ...     example.log_prob, example.initial,
    ...     grad=example.grad, n_replicates=40, vectorize=True, rng=0,
    ... )
    >>> target = Target(example.log_prob, example.grad, vectorize=True)
    >>> estimate = control_variate_estimate(result, lambda x: x**2, target)
    >>> estimate.value.shape, estimate.replicates.shape
    ((2,), (40, 2))
    """
    instance("result", result, Result)
    instance("target", target, Target)
    level = real("level", level, 0, 1)
    if target._grad is None and target._log_prob_and_grad is None:
        raise ValueError("target must have a gradient: pass grad= or log_prob_and_grad=")
    kernel = result.kernel
    if isinstance(kernel, str) and "Pullback(" in kernel:
        raise ValueError(
            "result was loaded from a file and has lost its kernel's warp: control "
            "variates need the result of the run itself"
        )
    plain = result.estimate(h, level)
    reason = _plain_reason(result, kernel)
    if reason:
        warn(f"{reason}; returning the plain estimate", InputWarning)
        return plain
    z = _stein_terms(result, target, kernel.warp if isinstance(kernel, Pullback) else None)
    values = plain.replicates
    adjusted, error, unfitted = _cross_fit(z, values.reshape(len(values), -1))
    adjusted, error = adjusted.reshape(values.shape), error.reshape(values.shape[1:])
    # With no weights kept the jackknife is the plain standard error up to rounding.
    wider = int(np.sum(error > plain.standard_error * (1 + _ROUNDING)))
    if wider:
        warn(
            f"the control-variate interval is wider than the plain one for {wider} of "
            f"{error.size} values: there the {z.shape[1]} control variates do not reduce "
            f"the error, or the {len(values)} replicates are too few to fit them, which "
            "makes the jackknife error conservative",
            InputWarning,
        )
    if unfitted:
        warn(
            f"the Stein terms of {unfitted} of the {_FOLDS} training folds do not average "
            "to 0, as they must where the density is smooth on its support and vanishes "
            "at its edge; those folds are not adjusted",
            InputWarning,
        )
    return _estimate(adjusted, level, error)


def _plain_reason(result: Result, kernel: object) -> str:
    # Why the control variates cannot be used for this run, or "" where they can.
    if result.n_outside_support:
        return (
            f"the run evaluated a log-density of -inf {result.n_outside_support} times, so "
            "its support may end where the density does not vanish, which biases Stein "
            "control variates. Run through a Pullback whose warp maps onto the support"
        )
    inner = kernel.kernel if isinstance(kernel, Pullback) else kernel
    if "Pullback(" in repr(inner):
        return (
            "the kernel holds a Pullback below its top, whose scale the control "
            "variates cannot take"
        )
    n = result.measure.n_replicates
    if n - -(-n // _FOLDS) <= 2 * result.ndim + 2:
        return (
            f"no fold of the {n} replicates has more than 2d + 2 = {2 * result.ndim + 2} "
            "training replicates to fit the control variates"
        )
    return ""


def _stein_terms(result: Result, target: Target, warp: Warp | None) -> FloatArray:
    # z_r of each replicate, from one gradient per run of equal consecutive atoms within
    # a replicate: a chain repeats its state on each rejection.
    measure = result.measure
    atoms, replicate = measure.atoms, measure.replicate
    new = np.ones(len(atoms), dtype=bool)
    new[1:] = np.any(atoms[1:] != atoms[:-1], axis=1) | (replicate[1:] != replicate[:-1])
    starts = np.flatnonzero(new)
    distinct = atoms[starts]
    zeroed = target.n_grad_zeroed
    log_prob, grad = target.log_prob_and_grad(distinct)
    if not np.all(log_prob > -np.inf):
        row = int(np.argmin(log_prob))
        raise ValueError(
            f"target's log-density is -inf at the atom {distinct[row].tolist()}, where the "
            "run's density was positive: is it the run's target?"
        )
    u = distinct
    if warp is not None:
        u = warp.x_to_u(distinct)
        grad = warp.grad_x_to_grad_u(distinct, grad)
    features = np.hstack([grad, u * grad + 1.0])
    if target.n_grad_zeroed > zeroed or not np.all(np.isfinite(features)):
        raise ValueError(
            "the gradient, on the kernel's scale, is not finite at an atom: the control "
            "variates need it finite at every atom"
        )
    sums = csr_array(
        (np.add.reduceat(measure.weights, starts), (replicate[starts], np.arange(len(starts)))),
        shape=(measure.n_replicates, len(starts)),
    )
    z: FloatArray = sums @ features
    return z


def _cross_fit(z: FloatArray, values: FloatArray) -> tuple[FloatArray, FloatArray, int]:
    # The values adjusted by z_r beta^(-f) for each replicate r of fold f; the jackknife
    # standard error of their mean; and the number of folds left unfitted because their
    # Stein terms do not average to 0.
    # Imported at first use, which keeps import telescopic free of scipy.stats.
    from scipy import stats

    n_replicates = len(z)
    folds = np.arange(n_replicates) % _FOLDS
    adjusted = values.copy()
    # For each replicate i, the change in the sum of the corrections of the folds that i
    # trains when i leaves their training sets, with the decisions of the fit kept.
    removed = np.zeros_like(values)
    unfitted = 0
    for fold in range(_FOLDS):
        train = folds != fold
        n = int(train.sum())
        error = z[train].std(axis=0, ddof=1) / np.sqrt(n)
        limit = stats.t.ppf(1 - _FALSE_ALARM / (2 * _FOLDS * z.shape[1]), n - 1)
        if np.any(np.abs(z[train].mean(axis=0)) > limit * error):
            unfitted += 1
            continue
        weights, change = _guarded_least_squares(z[train], values[train], z[~train].sum(axis=0))
        adjusted[~train] -= z[~train] @ weights
        removed[train] += change
    # The leave-one-out estimates, without refitting: replicate i leaves the mean, and
    # the corrections of the folds it trains move by removed[i].
    left_out = (adjusted.sum(axis=0) - adjusted - removed) / (n_replicates - 1)
    spread = np.sum((left_out - left_out.mean(axis=0)) ** 2, axis=0)
    return adjusted, np.sqrt((n_replicates - 1) / n_replicates * spread), unfitted


def _guarded_least_squares(
    z: FloatArray, y: FloatArray, test_sum: FloatArray
) -> tuple[FloatArray, FloatArray]:
    # Least squares of each column of y on (1, z), kept only where its exact leave-one-out
    # error, from the leverages, beats that of the mean alone, whose leave-one-out
    # residuals are the centered ones times n / (n - 1). One pseudo-inverse gives the
    # coefficients and the leverages of every column. Also, for each row k, the change
    # in test_sum @ weights when row k is left out with the kept columns unchanged: the
    # coefficients move by -pinv[:, k] e_k / (1 - h_k), with e_k the residual.
    n, q = z.shape
    design = np.column_stack([np.ones(n), z])
    inverse = np.linalg.pinv(design)
    leverage = np.einsum("ij,ji->i", design, inverse)
    if np.max(leverage) > 1 - 1e-8:
        return np.zeros((q, y.shape[1])), np.zeros_like(y)
    coefficients = inverse @ y
    scaled = (y - design @ coefficients) / (1 - leverage)[:, None]
    kept = np.mean(scaled**2, axis=0) < np.var(y, axis=0) * (n / (n - 1)) ** 2
    weights: FloatArray = np.where(kept, coefficients[1:], 0.0)
    change: FloatArray = -(test_sum @ inverse[1:])[:, None] * np.where(kept, scaled, 0.0)
    return weights, change
