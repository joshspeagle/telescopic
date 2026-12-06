"""Cross-fitted Stein control variates for the estimates of a coupled run."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from telescopic._types import FloatArray, instance, real
from telescopic.results import Estimate, Result, _estimate
from telescopic.target import Target
from telescopic.warnings import InputWarning, warn
from telescopic.warps import Pullback, Warp

__all__ = ["control_variate_estimate"]

# Spec R-OUT-CV.
_FOLDS = 4


def control_variate_estimate(
    result: Result,
    h: Callable[[FloatArray], npt.ArrayLike],
    target: Target,
    level: float = 0.95,
) -> Estimate:
    r"""Estimate :math:`\pi(h)` with Stein control variates, keeping it unbiased.

    Each replicate's control variates are the Stein terms of the constant and linear
    fields of each coordinate :math:`j` on the scale :math:`u` that the kernel ran on,

    .. math:: Z_r = \hat\pi_r\bigl(\partial_j \log\tilde\pi(u),\;
              u_j\,\partial_j \log\tilde\pi(u) + 1\bigr)_{j=1}^d,

    whose expectation is 0 when :math:`\tilde\pi` vanishes at the edge of its support.
    :math:`u = x` for a plain kernel; for a :class:`~telescopic.warps.Pullback`,
    :math:`u = T^{-1}(x)` and :math:`\tilde\pi` is the pulled-back density, which
    vanishes at the edge of a box that the warp maps onto. The replicates are split
    into 4 folds by their position modulo 4, and each fold is adjusted by weights fitted
    on the other three,

    .. math:: H_r^{\mathrm{cv}} = H_r - Z_r \hat\beta^{(-k)}, \qquad r \in I_k,

    so that :math:`\mathbb E[H_r^{\mathrm{cv}}] = \mathbb E[H_r]` exactly. The weights
    are the least-squares coefficients of :math:`H` on :math:`(1, Z)`, kept only where
    their exact leave-one-out error is below that of the mean alone, and 0 otherwise,
    each column of :math:`h` on its own.

    Where the run evaluated a log-density of ``-inf`` (``result.n_outside_support``),
    the support may end where the density does not vanish, and the control variates
    could be biased: it warns with an :class:`~telescopic.warnings.InputWarning` and
    returns the plain estimate, as :meth:`~telescopic.Result.estimate`.

    Parameters
    ----------
    result : Result
        A run, kept in memory: a loaded result does not have its kernel's warp.
    h : callable
        Maps points of shape ``(n, d)``, a read-only array, to values of shape ``(n,)``
        or ``(n, p)``.
    target : Target
        The run's target, with its gradient. Its counters grow by the evaluations at
        the distinct atoms.
    level : float
        Confidence level of the interval, in (0, 1).

    Returns
    -------
    Estimate
        ``replicates`` holds the adjusted :math:`H_r^{\mathrm{cv}}`; the interval is
        Student's t on them, as for :meth:`~telescopic.Result.estimate`.

    Notes
    -----
    Cost: one gradient at each distinct atom, and :math:`4p` least-squares fits with
    :math:`2d + 1` columns and about :math:`3R/4` rows.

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
    kernel = result.kernel
    if isinstance(kernel, str) and kernel.startswith("Pullback("):
        raise ValueError(
            "result was loaded from a file and has lost its kernel's warp: control "
            "variates need the result of the run itself"
        )
    plain = result.estimate(h, level)
    if result.n_outside_support:
        warn(
            f"the run evaluated a log-density of -inf {result.n_outside_support} times, so "
            "its support may end where the density does not vanish, which biases Stein "
            "control variates; returning the plain estimate. Run through a Pullback whose "
            "warp maps onto the support to use them",
            InputWarning,
        )
        return plain
    z = _stein_terms(result, target, kernel.warp if isinstance(kernel, Pullback) else None)
    values = plain.replicates
    adjusted = values - _cross_fit(z, values.reshape(len(values), -1)).reshape(values.shape)
    return _estimate(adjusted, level)


def _stein_terms(result: Result, target: Target, warp: Warp | None) -> FloatArray:
    # Z_r of each replicate, from one gradient per distinct atom.
    atoms, inverse = np.unique(result.measure.atoms, axis=0, return_inverse=True)
    zeroed = target.n_grad_zeroed
    log_prob, grad = target.log_prob_and_grad(atoms)
    if not np.all(log_prob > -np.inf):
        row = int(np.argmin(log_prob))
        raise ValueError(
            f"target's log-density is -inf at the atom {atoms[row].tolist()}, where the "
            "run's density was positive: is it the run's target?"
        )
    u = atoms
    if warp is not None:
        u = warp.x_to_u(atoms)
        grad = warp.grad_x_to_grad_u(atoms, grad)
    features = np.hstack([grad, u * grad + 1.0])
    if target.n_grad_zeroed > zeroed or not np.all(np.isfinite(features)):
        raise ValueError(
            "the gradient, on the kernel's scale, is not finite at an atom: the control "
            "variates need it finite at every atom"
        )
    return result.measure.per_replicate(lambda _: features[inverse.ravel()])


def _cross_fit(z: FloatArray, values: FloatArray) -> FloatArray:
    # Z_r beta^(-k) for each replicate r of fold k, each column of values fitted alone.
    folds = np.arange(len(z)) % _FOLDS
    correction = np.zeros_like(values)
    for fold in range(_FOLDS):
        train = folds != fold
        for column in range(values.shape[1]):
            beta = _guarded_least_squares(z[train], values[train, column])
            correction[~train, column] = z[~train] @ beta
    return correction


def _guarded_least_squares(z: FloatArray, y: FloatArray) -> FloatArray:
    # Least squares of y on (1, z), kept only where its exact leave-one-out error, from
    # the leverages, beats that of the mean alone, whose leave-one-out residuals are the
    # centered ones times n / (n - 1).
    n, q = z.shape
    if n <= q + 2:
        return np.zeros(q)
    design = np.column_stack([np.ones(n), z])
    coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
    leverage = np.einsum("ij,ji->i", design, np.linalg.pinv(design))
    if np.max(leverage) > 1 - 1e-8:
        return np.zeros(q)
    loo = np.mean(((y - design @ coefficients) / (1 - leverage)) ** 2)
    mean_loo = np.mean((y - y.mean()) ** 2) * (n / (n - 1)) ** 2
    weights: FloatArray = coefficients[1:] if loo < mean_loo else np.zeros(q)
    return weights
