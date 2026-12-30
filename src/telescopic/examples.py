"""Targets with exact answers, for tests, tutorials and benchmarks."""

from __future__ import annotations

import functools
import math
from typing import Any

import numpy as np
from scipy import special

from telescopic._types import FloatArray, integer, real
from telescopic.initial import Normal, Uniform
from telescopic.testsuite._problem import Problem, Reference, gaussian_starts, moments

__all__ = ["banana", "funnel", "gaussian", "mixture", "pumps"]


# Spec section 9. The name that releases up to 0.5.0 gave the class.
Example = Problem


def gaussian(d: int = 10, rho: float = 0.9) -> Problem:
    r"""A correlated Gaussian :math:`\mathcal N(0, \Sigma)` with :math:`\Sigma_{ij} = \rho^{|i-j|}`.

    Its default initial distribution is :math:`\mathcal N(0, 4I)`.

    Parameters
    ----------
    d : int
        Dimension, at least 1.
    rho : float
        Correlation of neighboring coordinates, in (-1, 1).

    Returns
    -------
    Problem
    """
    d = integer("d", d, minimum=1)
    rho = real("rho", rho, -1, 1)
    steps = np.arange(d)
    cov = rho ** np.abs(steps[:, None] - steps[None, :])
    precision = np.linalg.inv(cov)
    return Problem(
        "gaussian",
        functools.partial(_gaussian_log_prob, precision=precision),
        functools.partial(_gaussian_grad, precision=precision),
        Normal(np.zeros(d), 4 * np.eye(d)),
        np.zeros(d),
        cov,
        draws=functools.partial(_gaussian_draws, cov=cov),
    )


def banana(d: int = 2) -> Problem:
    r"""The banana of Heng & Jacob (2019): :math:`\log\pi(x) = -(1 - x_0)^2 - 10(x_1 - x_0^2)^2`.

    Exactly, :math:`x_0 \sim \mathcal N(1, 1/2)` and
    :math:`x_1 \mid x_0 \sim \mathcal N(x_0^2, 1/20)`, so the mean is (1, 1.5) and the
    covariance [[0.5, 1], [1, 2.55]]. With more dimensions, each further coordinate has the
    law of :math:`x_1`, independent of the others given :math:`x_0`. Its default initial
    distribution is :math:`U[-5, 5]^d`.

    Parameters
    ----------
    d : int
        Dimension, at least 2.

    Returns
    -------
    Problem
    """
    d = integer("d", d, minimum=2)
    mean = np.full(d, 1.5)
    mean[0] = 1.0
    cov = np.full((d, d), 2.5)
    cov[0, :] = cov[:, 0] = 1.0
    cov[0, 0] = 0.5
    cov[1:, 1:] += 0.05 * np.eye(d - 1)
    initial = Uniform(np.full(d, -5.0), np.full(d, 5.0))
    return Problem(
        "banana",
        _banana_log_prob,
        _banana_grad,
        initial,
        mean,
        cov,
        starts=gaussian_starts(initial, mean, cov),
        draws=functools.partial(_banana_draws, d=d),
    )


def mixture() -> Problem:
    r"""The bimodal mixture :math:`\tfrac12\mathcal N(-4, 1) + \tfrac12\mathcal N(4, 1)`.

    Jacob, O'Leary & Atchadé (2020), section 5.1. Its mean is 0 and its variance 17;
    its default initial distribution is :math:`\mathcal N(10, 10^2)`, theirs.

    Returns
    -------
    Problem
    """
    initial = Normal([10.0], [[100.0]])
    return Problem(
        "mixture",
        _mixture_log_prob,
        _mixture_grad,
        initial,
        np.zeros(1),
        np.array([[17.0]]),
        draws=_mixture_draws,
    )


def funnel(d: int = 10) -> Problem:
    r"""Neal's funnel: :math:`v \sim \mathcal N(0, 9)` and :math:`x_i \mid v \sim \mathcal N(0, e^v)`.

    The funnel of Neal (2003). The point is :math:`(v, x_1, \dots, x_{d-1})`. The mean is
    0, and the coordinates are uncorrelated with variances 9 and :math:`E[e^v] = e^{9/2}`.
    Its default initial distribution is :math:`\mathcal N(0, \Sigma)`, with that
    covariance.

    Parameters
    ----------
    d : int
        Dimension, at least 2.

    Returns
    -------
    Problem
    """
    d = integer("d", d, minimum=2)
    cov = np.diag([9.0] + [np.exp(4.5)] * (d - 1))
    initial = Normal(np.zeros(d), cov)
    mean = np.zeros(d)
    # E[x_i^4] = 3 e^18, so that no run estimates the second moments of the x_i.
    reference = {
        "means": moments(mean, np.diag(cov))["means"],
        "second moments": Reference(
            ["x[0]"], _funnel_square, np.array([9.0]), variance=np.array([162.0])
        ),
    }
    return Problem(
        "funnel",
        _funnel_log_prob,
        _funnel_grad,
        initial,
        mean,
        cov,
        starts=gaussian_starts(initial, mean, cov),
        reference=reference,
        draws=functools.partial(_funnel_draws, d=d),
    )


# The pump-failure data of George, Makov & Smith (1993): failures and thousands of hours.
PUMP_FAILURES = np.array([5, 1, 5, 14, 3, 19, 1, 1, 4, 22])
PUMP_TIMES = np.array([94.32, 15.72, 62.88, 125.76, 5.24, 31.44, 1.05, 1.05, 2.10, 10.48])
# The prior: lambda_i ~ Gamma(ALPHA, rate beta), beta ~ Gamma(GAMMA, rate DELTA).
ALPHA, GAMMA, DELTA = 1.802, 0.01, 1.0


def pumps() -> Problem:
    r"""The pump-failure model, as in Jacob, O'Leary & Atchadé (2020), section 5.2.

    For 10 pumps, :math:`s_i \sim \mathrm{Poisson}(\lambda_i t_i)`,
    :math:`\lambda_i \sim \mathrm{Gamma}(1.802, \text{rate } \beta)` and
    :math:`\beta \sim \mathrm{Gamma}(0.01, \text{rate } 1)`; the point is
    :math:`(\lambda_1, \dots, \lambda_{10}, \beta)`. The Gibbs sampler draws each
    :math:`\lambda_i` from :math:`\mathrm{Gamma}(1.802 + s_i, \text{rate } \beta + t_i)` and
    :math:`\beta` from :math:`\mathrm{Gamma}(0.01 + 18.02, \text{rate } 1 + \sum\lambda_i)`,
    one coordinate per block. The exact moments come from quadrature over :math:`\beta`,
    whose posterior is one-dimensional once the :math:`\lambda_i` are integrated out. Its
    default initial distribution is :math:`U(0.001, 5)^{11}`.

    Returns
    -------
    Problem
    """
    mean, cov = _pump_moments()
    return Problem(
        "pumps",
        _pump_log_prob,
        _pump_grad,
        Uniform(np.full(11, 1e-3), np.full(11, 5.0)),
        mean,
        cov,
        _pump_conditional,
        [np.array([i]) for i in range(11)],
    )


# Two-operand einsums, unlike matrix products, give a row the same bits in any batch.
def _gaussian_log_prob(x: FloatArray, precision: FloatArray) -> Any:
    return -0.5 * np.einsum("...j,...j->...", np.einsum("...i,ij->...j", x, precision), x)


def _gaussian_grad(x: FloatArray, precision: FloatArray) -> FloatArray:
    grad: FloatArray = -np.einsum("...i,ij->...j", x, precision)
    return grad


def _gaussian_draws(n: int, rng: np.random.Generator, cov: FloatArray) -> FloatArray:
    return rng.standard_normal((n, len(cov))) @ np.linalg.cholesky(cov).T


def _banana_log_prob(x: FloatArray) -> Any:
    bend = x[..., 1:] - x[..., :1] ** 2
    return -((1 - x[..., 0]) ** 2) - 10 * np.sum(bend**2, axis=-1)


def _banana_grad(x: FloatArray) -> FloatArray:
    bend = x[..., 1:] - x[..., :1] ** 2
    first = 2 * (1 - x[..., 0]) + 40 * x[..., 0] * np.sum(bend, axis=-1)
    return np.concatenate([first[..., None], -20 * bend], axis=-1)


def _banana_draws(n: int, rng: np.random.Generator, d: int) -> FloatArray:
    first = rng.normal(1.0, np.sqrt(0.5), (n, 1))
    rest = first**2 + rng.normal(0.0, np.sqrt(0.05), (n, d - 1))
    return np.concatenate([first, rest], axis=-1)


def _mixture_log_prob(x: FloatArray) -> Any:
    # log(e^{-(x+4)^2/2} + e^{-(x-4)^2/2}) = -x^2/2 + log(e^{4x} + e^{-4x}) + constant.
    y = x[..., 0]
    return -0.5 * y**2 + np.logaddexp(4 * y, -4 * y)


def _mixture_grad(x: FloatArray) -> FloatArray:
    grad: FloatArray = -x + 4 * np.tanh(4 * x)
    return grad


def _mixture_draws(n: int, rng: np.random.Generator) -> FloatArray:
    return rng.choice([-4.0, 4.0], (n, 1)) + rng.standard_normal((n, 1))


def _funnel_log_prob(x: FloatArray) -> Any:
    # rest * exp(-v / 2) stays finite far in the tail, where exp(-v) * |rest|^2 is 0 * inf.
    v, rest = x[..., 0], x[..., 1:]
    scaled = rest * np.exp(-v / 2)[..., None]
    return -(v**2) / 18 - 0.5 * rest.shape[-1] * v - 0.5 * np.sum(scaled**2, axis=-1)


def _funnel_grad(x: FloatArray) -> FloatArray:
    v, rest = x[..., 0], x[..., 1:]
    half = np.exp(-v / 2)[..., None]
    scaled = rest * half
    dv = -v / 9 - 0.5 * rest.shape[-1] + 0.5 * np.sum(scaled**2, axis=-1)
    return np.concatenate([dv[..., None], -scaled * half], axis=-1)


def _funnel_square(x: FloatArray) -> FloatArray:
    square: FloatArray = x[..., :1] ** 2
    return square


def _funnel_draws(n: int, rng: np.random.Generator, d: int) -> FloatArray:
    v = rng.normal(0.0, 3.0, (n, 1))
    return np.concatenate([v, np.exp(v / 2) * rng.standard_normal((n, d - 1))], axis=-1)


def _pump_log_prob(x: FloatArray) -> Any:
    lam, beta = x[..., :10], x[..., 10]
    inside = np.all(x > 0, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        value = (
            np.sum((ALPHA + PUMP_FAILURES - 1) * np.log(lam) - lam * PUMP_TIMES, axis=-1)
            + (10 * ALPHA + GAMMA - 1) * np.log(beta)
            - beta * (DELTA + np.sum(lam, axis=-1))
        )
    return np.where(inside, value, -np.inf)


def _pump_grad(x: FloatArray) -> FloatArray:
    lam, beta = x[..., :10], x[..., 10]
    dlam = (ALPHA + PUMP_FAILURES - 1) / lam - PUMP_TIMES - beta[..., None]
    dbeta = (10 * ALPHA + GAMMA - 1) / beta - DELTA - np.sum(lam, axis=-1)
    return np.concatenate([dlam, dbeta[..., None]], axis=-1)


# Python numbers: Gibbs kernels call the conditionals one row and block at a time, where
# NumPy's scalar arithmetic is several times slower.
_FAILURES, _TIMES = PUMP_FAILURES.tolist(), PUMP_TIMES.tolist()


def _pump_conditional(x: FloatArray, block: int) -> _Gamma:
    if block < 10:
        return _Gamma(ALPHA + _FAILURES[block], float(x[10]) + _TIMES[block])
    return _Gamma(GAMMA + 10 * ALPHA, DELTA + math.fsum(x[:10]))


class _Gamma:
    # A gamma distribution with the methods of a frozen SciPy one that Gibbs kernels call,
    # 100 times faster to build: Gibbs builds one per row, block and step.
    def __init__(self, shape: float, rate: float) -> None:
        self.shape, self.rate = shape, rate

    def rvs(self, *, random_state: np.random.Generator) -> float:
        return float(random_state.gamma(self.shape, 1 / self.rate))

    def logpdf(self, value: float) -> float:
        a, b = self.shape, self.rate
        if value <= 0:
            return -math.inf
        return a * math.log(b) - math.lgamma(a) + (a - 1) * math.log(value) - b * value

    def ppf(self, u: float) -> float:
        return float(special.gammaincinv(self.shape, u) / self.rate)


def _pump_moments() -> tuple[FloatArray, FloatArray]:
    # Given beta, the lambda_i are independent Gamma(a_i, rate beta + t_i), with
    # a_i = ALPHA + s_i, and integrating them out leaves
    # p(beta | s) ∝ beta^(GAMMA - 1 + 10 ALPHA) e^(-DELTA beta) prod (beta + t_i)^(-a_i).
    shape = ALPHA + PUMP_FAILURES

    def log_density(beta: float) -> float:
        return float(
            (GAMMA - 1 + 10 * ALPHA) * np.log(beta)
            - DELTA * beta
            - np.sum(shape * np.log(beta + PUMP_TIMES))
        )

    # Shifted by the log-density near the posterior mode (about 2.5), so that the
    # integrand stays near 1 where it matters.
    shift = log_density(2.5)

    def moments(beta: float) -> FloatArray:
        weight = np.exp(log_density(beta) - shift)
        rate = beta + PUMP_TIMES
        first = np.append(shape / rate, beta)  # E[x | beta]
        second = np.outer(first, first)
        second[np.arange(10), np.arange(10)] += shape / rate**2  # Var(lambda_i | beta)
        result: FloatArray = weight * np.concatenate([[1.0], first, second.ravel()])
        return result

    # Imported at first use, which keeps import telescopic free of scipy.integrate.
    from scipy import integrate

    total, _ = integrate.quad_vec(moments, 0, np.inf, epsabs=0, epsrel=1e-12)
    total = total / total[0]
    mean = total[1:12]
    cov = total[12:].reshape(11, 11) - np.outer(mean, mean)
    return mean, cov
