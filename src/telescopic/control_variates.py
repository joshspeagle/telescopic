"""Cross-fitted Stein control variates for the estimates of a coupled run."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_array

from telescopic._types import FloatArray, instance, real
from telescopic.diagnostics import variance_share
from telescopic.results import Estimate, Result, _estimate
from telescopic.target import PENALTY, Target
from telescopic.warnings import InputWarning, warn
from telescopic.warps import _stein_features

if TYPE_CHECKING:
    from telescopic.sampler import CoupledSampler

__all__ = ["control_variate_estimate"]

# Spec R-OUT-CV.
_FOLDS = 4
# A training fold whose Stein terms have a mean too far from 0, in any column, is not
# fitted: the identity E[z] = 0 that the correction needs fails there. "Too far" is a t
# test at this false-alarm rate for a valid run, split over the folds and columns.
_FALSE_ALARM = 1e-3
# Why the estimates are plain after a run with a gradient is continued without one.
_PART_WITHOUT = "one part of the run had no gradient"


def control_variate_estimate(
    result: Result,
    h: Callable[[FloatArray], npt.ArrayLike],
    target: Target | None = None,
    level: float = 0.95,
) -> Estimate:
    r"""Estimate :math:`\pi(h)` with Stein control variates, keeping it unbiased.

    Each replicate's control variates are the Stein terms of the constant and linear
    fields of each coordinate :math:`j` on the scale :math:`u` that the kernel ran on,

    .. math:: z_r = \hat\pi_r\bigl(\partial_j \log\tilde\pi(u),\;
              u_j\,\partial_j \log\tilde\pi(u) + 1\bigr)_{j=1}^d,

    which have mean 0 under :math:`\tilde\pi` (Assaraf & Caffarel 1999; Mira, Solgi &
    Imparato 2013) when they and :math:`\tilde\pi` are integrable, :math:`\tilde\pi` is
    positive and has no jump, and the gradient is right. A kink is allowed. A density that is
    0 beyond an edge must go to 0 there. :math:`z_r` then has expectation 0 under the
    conditions for an unbiased estimate, applied to the Stein terms: the chain converges, the
    terms have more than one moment, bounded along the chain, and the tail of the
    meeting times is as light as an :math:`h` with these moments needs (Guarantees and their
    limits, in :doc:`/theory`). :math:`u = x` for a plain kernel; for a
    :class:`~telescopic.warps.Pullback`,
    :math:`u = T^{-1}(x)` and :math:`\tilde\pi` is the pulled-back density, which vanishes
    at the edge of a box that the warp maps onto; the scale of a
    :class:`~telescopic.kernels.Mixture` is that of its first component. The replicates fall
    into 4 folds by their position modulo 4, and the replicates :math:`a_r = \hat\pi_r(h)`
    of fold :math:`I` are adjusted by weights fitted on the other three,

    .. math:: a_r^{\mathrm{cv}} = a_r - z_r \hat b^{(-I)}, \qquad r \in I,

    so that :math:`\mathbb E[a_r^{\mathrm{cv}}] = \mathbb E[a_r]` where :math:`z_r` has
    expectation 0 and no pair can reach ``max_iter``. With such a cap, the adjusted
    replicates have the bias of one chain after more than ``max_iter - lag`` steps, as the
    plain ones do: it is that of :math:`h` less the fitted combination of the Stein terms.
    The weights are the least-squares coefficients of :math:`a` on :math:`(1, z)`, from
    ``numpy.linalg.pinv`` with its default cutoff on small singular values, for each column
    of :math:`h`, kept only where their exact leave-one-out error is below that of the mean
    alone. They are 0 for a fold whose design has a leverage of 1, or whose mean of
    :math:`z` is far from 0 in some column: beyond the Student-t quantile at which, were the
    Stein terms normal, a run would raise this in any fold or column with probability at
    most :math:`10^{-3}`; and 0 for a fold where one of the training replicates holds more
    than half the sample variance of a column of :math:`z`, a mark of heavy tails. These
    decisions about a fold depend on its training replicates alone, which keeps the estimate
    unbiased. The plain estimate taken after a log-density of ``-inf`` or a gradient that is
    not finite depends on the whole run. A run meets neither where the density is positive
    everywhere on the scale :math:`u`. Where the density falls to 0 at an edge of that scale,
    the choice reads the run and can bias the estimate.
    Each replicate trains the weights that adjust the other folds, so the adjusted
    replicates are not independent, and the interval is Student's t with the
    jackknife standard error, which counts the error of the weights,

    .. math:: \mathrm{se}^2 = \frac{R - 1}{R} \sum_{i=1}^R
              \bigl(\hat\psi_{(i)} - \bar\psi_{(\cdot)}\bigr)^2,

    where :math:`\hat\psi_{(i)}` is the estimate without replicate :math:`i`, its
    weights refitted with the same folds and the same columns kept, in closed form from
    the leverages. The jackknife tends to overstate the variance, as Efron & Stein
    (1981) show on average for symmetric statistics, most where :math:`R` is small
    against :math:`2d`: the interval then tends to be conservative and can be wider than
    the plain one. Like the plain interval, it is valid
    as :math:`R` grows when the adjusted values have a finite variance, for which the Stein
    terms need one of their own, beside that of :math:`h`. Where they are
    heavy-tailed it can cover less than its level at a practical :math:`R`, and less
    than the plain interval where the Stein terms remove the light center of the
    variance of :math:`h` but not its tail. Where :math:`h` lies in the span of the
    Stein terms, the estimate is exact up to rounding, and so is the interval's width.

    :meth:`Result.estimate <telescopic.Result.estimate>` takes these control variates by
    default where a check before the run found no jump and no error of the gradient
    (:class:`~telescopic.diagnostics.LineCheck`) and there are at least
    :math:`\max(10d, 40)` replicates; this function takes them from :math:`2d + 3` training
    replicates per fold, and warns where the check failed. A run too short for the default
    estimates to take them does not run the check.

    Parameters
    ----------
    result : Result
        A run. A loaded result whose kernel was a ``Pullback`` has lost its warp, which
        only its Stein terms, where the file holds them, make up for.
    h : callable
        Maps points of shape ``(n, d)``, a read-only array, to values of shape ``(n,)``
        or ``(n, p)``.
    target : Target, optional
        The run's target, with its gradient. Used only where ``result`` holds no Stein
        terms (``result.n_grad_zeroed`` positive, or a kernel without gradients, whose
        engine kept none): then its counters grow by the evaluations at the atoms.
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
        If ``target`` has no gradient; where ``target`` is needed: if it is ``None``,
        if ``result`` was loaded and its kernel was a ``Pullback``, or if its
        log-density is ``-inf`` at an atom; if the gradient on the kernel's scale is not
        finite at an atom.

    Warns
    -----
    InputWarning
        Returning the plain estimate of :meth:`~telescopic.Result.estimate`: where the
        run evaluated a log-density of ``-inf``, or one more than :math:`10^5` below those
        of its starts (``result.n_outside_support``), so that its support may end where
        the density does not vanish; where some fold has at most :math:`2d + 2` training
        replicates. Keeping the estimate: where ``result.line_check`` found a jump or an
        error of the gradient, met a density of 0 or a gradient that is not finite, or could
        not tell; where the Stein terms of some training folds do not average to 0, which
        leaves those folds unadjusted.

    Notes
    -----
    Cost: none for the Stein terms where ``result`` holds them, otherwise one
    log-density and one gradient at each run of repeated atoms, on every call; and 4
    pseudo-inverses of :math:`2d + 1` columns and about :math:`3R/4` rows, which also give the
    jackknife.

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
    if target is not None:
        instance("target", target, Target)
        if not target.has_grad:
            raise ValueError("target must have a gradient: pass grad= or log_prob_and_grad=")
    level = real("level", level, 0, 1)
    plain = result.estimate(h, level, control_variates=False)
    n, reason = result.measure.n_replicates, ""
    if result.n_outside_support:
        reason = _outside(result)
    elif n - -(-n // _FOLDS) <= 2 * result.ndim + 2:
        reason = (
            f"a fold of the {n} replicates has at most 2d + 2 = {2 * result.ndim + 2} "
            "training replicates to fit the control variates"
        )
    if reason:
        warn(f"{reason}; returning the plain estimate", InputWarning)
        return plain
    z = _terms(result, target)
    if z is None and target is None:
        raise ValueError(
            "result holds no Stein terms that it can use, as its kernel kept none or the "
            "run took a gradient as 0: pass the run's target, with its gradient"
        )
    if z is None:
        raise ValueError(
            "result was loaded from a file and has lost its kernel's warp: control "
            "variates need the result of the run itself"
        )
    if not np.all(np.isfinite(z)):
        raise ValueError(
            "the gradient, on the kernel's scale, is not finite at an atom: the control "
            "variates need it finite at every atom"
        )
    lines = result.line_check
    if lines is not None and lines.reason:
        warn(f"control variates can bias this estimate: {lines.reason}", InputWarning)
    return _adjusted(z, plain, level, result.n_censored)


def _default_terms(result: Result) -> tuple[FloatArray | None, str]:
    # The Stein terms of Result's default estimates, or None and the reason, in one
    # sentence, where these are plain. Evaluates gradients only where the kernel kept none,
    # and warns, once for the result, where one is not finite at an atom.
    target = result._target
    reason = _why_plain(result, result.measure.n_replicates)
    if reason:
        return None, reason
    z = _terms(result, target if target is not None and target.has_grad else None)
    if z is None and target is not None and not target.has_grad:
        return None, _PART_WITHOUT
    if z is None:
        return None, "the result holds no gradient, as after loading a run whose kernel used none"
    if not np.all(np.isfinite(z)):
        reason = "the gradient, on the kernel's scale, is not finite at an atom"
        warn(f"{reason}, so the estimates take no control variates", InputWarning)
        return None, reason
    return z, ""


def _why_plain(run: Result | CoupledSampler, n: int | None) -> str:
    # The first reason why the default estimates of a result, or of a sampler before its
    # run, are plain, or "", without the Stein terms; n is the number of the replicates that
    # estimate uses, where it is known. A reason read off the run itself could bias the
    # estimates, but not one that a run never meets under the conditions of the control
    # variates: a log-density of -inf and a gradient that is not finite.
    lines, choices, enough = run.line_check, run._choices, _enough(run.ndim)
    if lines is None and not (choices and choices.checks_lines):
        if choices is None:  # a file written before the check was, or a result made by hand
            return "the run had no gradient, or did not check it"
        return (
            "the run did not check its gradient" if choices.gradient else "the run has no gradient"
        )
    if lines is not None and lines.reason:
        return lines.reason
    if n is not None and n < enough:
        return f"{n} replicates are fewer than max(10 d, 40) = {enough}"
    if lines is None:  # merged from short runs, or a short one continued with check_grad=False
        return "no part of the run checked its gradient along lines"
    if not isinstance(run, Result):
        return "" if run.target.has_grad else _PART_WITHOUT
    if run.n_outside_support:
        return _outside(run)
    if run.n_grad_zeroed:
        return "the run took a gradient that is not finite as 0"
    return ""


def _enough(ndim: int) -> int:
    # The replicates from which the default estimates take control variates: with fewer, the
    # fit costs more accuracy than it gains.
    return max(10 * ndim, 40)


def _terms(result: Result, target: Target | None) -> FloatArray | None:
    # The Stein terms of the result: the sums its kernel kept, unless a gradient was taken
    # as 0, which could be at an atom; else from the target's gradients, unless there is
    # no target or a loaded result has lost its warp, which gives None.
    stored = _stored_terms(result)
    if stored is not None and not result.n_grad_zeroed:
        return stored
    if target is None or _lost_warp(result.kernel):
        return None
    return _stein_terms(result, target)


def _adjusted(z: FloatArray, plain: Estimate, level: float, n_censored: int) -> Estimate:
    # The estimate of the plain one's replicates adjusted by the cross-fitted control
    # variates z, with the jackknife's standard error; n_censored counts the pairs that a
    # cap stopped, whose Stein terms average to 0 only once the chains have converged.
    values = plain.replicates
    adjusted, error, unfitted = _with_errors(z, values)
    if unfitted:
        warn(
            f"the Stein terms of {unfitted} of the {_FOLDS} training folds do not average "
            "to 0, as they must where the density has no jump, goes to 0 at the edge of its "
            "support and has the right gradient"
            + (
                f", and where the chains have converged by the cap: max_iter stopped "
                f"{n_censored} pairs"
                if n_censored
                else ""
            )
            + "; those folds are not adjusted",
            InputWarning,
        )
    return _estimate(adjusted, level, error)


def _with_errors(z: FloatArray, values: FloatArray) -> tuple[FloatArray, FloatArray, int]:
    # The replicates' values, (R,) or (R, p), adjusted, the jackknife standard error of
    # their mean, and the number of folds left unfitted (_cross_fit).
    # Imported at first use, which keeps import telescopic free of scipy.stats.
    from scipy import stats

    adjusted, pseudo, unfitted = _cross_fit(z, values.reshape(len(values), -1))
    # The jackknife standard error is the sample standard error of the pseudo-values,
    # which are the replicates themselves where no weights are kept.
    error = np.asarray(stats.sem(pseudo.reshape(values.shape), axis=0))
    return adjusted.reshape(values.shape), error, unfitted


def _lost_warp(kernel: object) -> bool:
    # Whether the kernel is the description of a Pullback, whose warp a file does not keep.
    return isinstance(kernel, str) and "Pullback(" in kernel


def _outside(result: Result) -> str:
    return (
        f"the run evaluated {result.n_outside_support} log-densities of -inf, or more "
        f"than {PENALTY:g} below those of its starts, as a finite penalty is, so its "
        "support may end where the density does not vanish, unless lower and upper, or "
        "a Pullback whose warp maps onto the support, are given"
    )


def _stored_terms(result: Result) -> FloatArray | None:
    # The Stein terms that the engine summed from the kernel's gradients, of the kept
    # replicates; None where the kernel carried no gradients, or the file that
    # held the result did not hold them.
    stored = result._replicates.stein
    if not stored.shape[1]:
        return None
    return stored[np.searchsorted(result.index, result._kept_index)]


def _stein_terms(result: Result, target: Target) -> FloatArray:
    # z_r of each replicate, from one gradient per run of equal consecutive atoms within
    # a replicate: a chain repeats its state on each rejection. Every term is nan where a
    # gradient at an atom was taken as 0.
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
    with np.errstate(all="ignore"):
        features = _stein_features(result.kernel, distinct, grad)
    if target.n_grad_zeroed > zeroed:
        features[:] = np.nan
    sums = csr_array(
        (np.add.reduceat(measure.weights, starts), (replicate[starts], np.arange(len(starts)))),
        shape=(measure.n_replicates, len(starts)),
    )
    z: FloatArray = sums @ features
    return z


def _cross_fit(z: FloatArray, values: FloatArray) -> tuple[FloatArray, FloatArray, int]:
    # The values adjusted by z_r b^(-I) for each replicate r of fold I; the jackknife
    # pseudo-values R psi - (R - 1) psi_(i) of their mean; and the number of folds
    # left unfitted because their Stein terms do not average to 0. A fold is also left
    # unadjusted, silently, where its training replicates are heavy-tailed.
    # Imported at first use, which keeps import telescopic free of scipy.stats.
    from scipy import stats

    folds = np.arange(len(z)) % _FOLDS
    adjusted = values.copy()
    # Leaving out replicate i moves the weights of the folds it trains, with the
    # decisions of the fit kept, and so the sum of their corrections, by -removed[i]:
    # psi_(i) = (sum(adjusted) - adjusted[i] - removed[i]) / (R - 1), whose
    # pseudo-value is adjusted[i] + removed[i].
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
        # One training replicate holding most of a Stein term's variance marks heavy
        # tails, where the adjusted interval covers less than the plain one. Decided on
        # the training folds alone, as the test above, so that the estimate stays
        # unbiased.
        if np.max(variance_share(z[train])) > 0.5:
            continue
        weights, inverse, scaled = _guarded_least_squares(z[train], values[train])
        adjusted[~train] -= z[~train] @ weights
        # Without training row k the coefficients move by -pinv[:, k] e_k / (1 - h_k).
        removed[train] -= (z[~train].sum(axis=0) @ inverse)[:, None] * scaled
    return adjusted, adjusted + removed, unfitted


def _guarded_least_squares(
    z: FloatArray, y: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray]:
    # Least squares of each column of y on (1, z), kept only where its exact leave-one-out
    # error, from the leverages, beats that of the mean alone, whose leave-one-out
    # residuals are the centered ones times n / (n - 1). One pseudo-inverse gives the
    # coefficients and the leverages of every column. Also the rows of the pseudo-inverse
    # for z and the leave-one-out residuals e_k / (1 - h_k), 0 in the columns not kept.
    n, q = z.shape
    design = np.column_stack([np.ones(n), z])
    inverse = np.linalg.pinv(design)
    leverage = np.einsum("ij,ji->i", design, inverse)
    if np.max(leverage) > 1 - 1e-8:
        return np.zeros((q, y.shape[1])), inverse[1:], np.zeros_like(y)
    coefficients = inverse @ y
    scaled = (y - design @ coefficients) / (1 - leverage)[:, None]
    kept = np.mean(scaled**2, axis=0) < np.var(y, axis=0) * (n / (n - 1)) ** 2
    weights: FloatArray = np.where(kept, coefficients[1:], 0.0)
    return weights, inverse[1:], np.where(kept, scaled, 0.0)
