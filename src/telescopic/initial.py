"""Initial distributions: where each pair of chains starts."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from telescopic._linalg import covariance
from telescopic._types import Distribution, FloatArray, real_array, vector

__all__ = ["Empirical", "Normal", "Uniform", "as_initial", "draw"]

# Draws of the initial distribution for one start inside the bounds, at most: one that puts
# a share 0.01 of its mass inside fails once in 23,000 starts.
MAX_DRAWS = 1000


class Normal:
    r"""Multivariate normal initial distribution :math:`\mathcal N(\mu, \Sigma)`.

    Parameters
    ----------
    mean : array_like, shape (d,)
        The mean :math:`\mu`.
    cov : array_like, shape (d, d) or (d,)
        Covariance matrix, or the variances of a diagonal one.
    """

    def __init__(self, mean: npt.ArrayLike, cov: npt.ArrayLike) -> None:
        self.mean = vector("mean", mean)
        matrix = real_array("cov", cov, "real numbers of shape (d, d) or (d,)")
        self.cov, self._chol = covariance(
            "cov", np.diag(matrix) if matrix.ndim == 1 else matrix, len(self.mean)
        )

    def rvs(self, *, random_state: np.random.Generator) -> FloatArray:
        """One draw.

        Parameters
        ----------
        random_state : numpy.random.Generator
            The source of randomness.

        Returns
        -------
        ndarray, shape (d,)
        """
        return self.mean + self._chol @ random_state.standard_normal(len(self.mean))

    def __repr__(self) -> str:
        return f"Normal(mean={self.mean.tolist()}, cov={self.cov.tolist()})"


class Uniform:
    """Uniform initial distribution on the box ``[low, high)``.

    Parameters
    ----------
    low, high : array_like, shape (d,)
        The lower and the upper corners of the box.
    """

    def __init__(self, low: npt.ArrayLike, high: npt.ArrayLike) -> None:
        self.low, self.high = vector("low", low), vector("high", high)
        if self.low.shape != self.high.shape or not np.all(self.low < self.high):
            raise ValueError("low and high must have the same shape, with low < high")

    def rvs(self, *, random_state: np.random.Generator) -> FloatArray:
        """One draw.

        Parameters
        ----------
        random_state : numpy.random.Generator
            The source of randomness.

        Returns
        -------
        ndarray, shape (d,)
        """
        return random_state.uniform(self.low, self.high)

    def __repr__(self) -> str:
        return f"Uniform(low={self.low.tolist()}, high={self.high.tolist()})"


class Empirical:
    """The uniform distribution over a set of points, such as the last state of an ensemble.

    Every initial distribution from which the chain converges keeps the estimators
    unbiased (Guarantees and their limits, in :doc:`/theory`), so the final ensemble of
    an emcee run can serve as one.

    Parameters
    ----------
    points : array_like, shape (n, d)
        Finite, with n >= 1 and d >= 1.
    """

    def __init__(self, points: npt.ArrayLike) -> None:
        self.points = real_array("points", points, "real numbers of shape (n, d)")
        if self.points.ndim != 2 or self.points.size == 0:
            raise ValueError(
                f"points must have shape (n, d) with n >= 1 and d >= 1, not {self.points.shape}"
            )
        finite = np.isfinite(self.points).all(axis=1)
        if not finite.all():
            row = int(np.argmin(finite))
            raise ValueError(
                f"points must be finite, but row {row} is {self.points[row].tolist()}"
            )

    def rvs(self, *, random_state: np.random.Generator) -> FloatArray:
        """A copy of one of the points, chosen uniformly.

        Parameters
        ----------
        random_state : numpy.random.Generator
            The source of randomness.

        Returns
        -------
        ndarray, shape (d,)
        """
        point: FloatArray = self.points[random_state.integers(len(self.points))].copy()
        return point

    def __repr__(self) -> str:
        return f"Empirical({len(self.points)} points)"


class _Inside:
    # initial restricted to the box lower < x < upper: a draw outside is drawn again from the
    # same generator, so a replicate's start depends on its own stream alone.
    def __init__(self, initial: Distribution, lower: FloatArray, upper: FloatArray) -> None:
        self.initial, self.lower, self.upper = initial, lower, upper

    def rvs(self, *, random_state: np.random.Generator) -> FloatArray:
        for _ in range(MAX_DRAWS):
            point = draw(self.initial, random_state, len(self.lower))
            if np.all((point > self.lower) & (point < self.upper)):
                return point
        raise ValueError(
            f"init drew {MAX_DRAWS} points in a row outside the bounds lower < x < upper, the "
            f"last {point.tolist()}: give an initial distribution that draws inside them"
        )

    def __repr__(self) -> str:
        return repr(self.initial)


class _Callable:
    def __init__(self, function: Callable[[np.random.Generator], Any]) -> None:
        self.function = function

    def rvs(self, *, random_state: np.random.Generator) -> Any:
        return self.function(random_state)

    def __repr__(self) -> str:
        return f"{getattr(self.function, '__name__', 'callable')}(rng)"


# Spec R-INPUT-2.
def as_initial(init: Any) -> Distribution:
    """Interpret ``init`` as an initial distribution.

    Parameters
    ----------
    init
        An object with ``rvs(random_state=generator)``, such as a frozen SciPy
        distribution, :class:`Normal`, :class:`Uniform` or :class:`Empirical`; a callable
        ``init(rng)``; or an array of points of shape ``(n, d)``, used as
        :class:`Empirical`.

    Returns
    -------
    object with ``rvs(random_state=generator)``
    """
    if hasattr(init, "rvs"):
        distribution: Distribution = init
        return distribution
    if callable(init):
        return _Callable(init)
    message = (
        "init must have rvs(random_state=...), like a frozen SciPy distribution, or be a "
        "callable init(rng) or an array of points of shape (n, d), such as an emcee "
        "state's coords; a single point of shape (d,) is a point mass: pass "
        "Empirical([point]) to use one"
    )
    try:
        points = np.asarray(init)
    except ValueError as error:  # a ragged sequence
        raise TypeError(message) from error
    if points.ndim == 2 and np.issubdtype(points.dtype, np.number):
        return Empirical(points)
    raise TypeError(message)


def draw(
    initial: Distribution, generator: np.random.Generator, ndim: int | None = None
) -> FloatArray:
    """One validated draw from ``initial``: finite, of shape ``(d,)`` with d >= 1, or ``(ndim,)``.

    A draw of shape ``(1, d)``, as from a frozen ``scipy.stats.dirichlet``, becomes ``(d,)``.

    Parameters
    ----------
    initial : distribution
        An object with ``rvs(random_state=generator)``, as :func:`as_initial` returns.
    generator : numpy.random.Generator
        The generator passed to ``rvs``.
    ndim : int, optional
        The dimension the draw must have; any ``d >= 1`` if ``None``.

    Returns
    -------
    ndarray, shape (d,)
        A new array of float64.

    Raises
    ------
    TypeError
        If the draw is not real numbers.
    ValueError
        If the draw has another shape or is not finite.
    """
    point = real_array(
        "a draw of the initial distribution",
        initial.rvs(random_state=generator),
        "real numbers of shape (d,)",
        ndmin=1,
    )
    if point.ndim == 2 and len(point) == 1:
        point = point[0]
    if point.ndim != 1 or len(point) == 0 or (ndim is not None and len(point) != ndim):
        expected = "(d,) with d >= 1" if ndim is None else f"({ndim},)"
        raise ValueError(f"the initial distribution drew shape {point.shape}, not {expected}")
    if not np.all(np.isfinite(point)):
        raise ValueError(f"the initial distribution drew a non-finite point: {point.tolist()}")
    return point
