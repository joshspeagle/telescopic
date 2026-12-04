"""Initial distributions: where each pair of chains starts."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from telescopic._linalg import covariance
from telescopic._types import Distribution, FloatArray, real, real_array, vector

__all__ = ["Empirical", "Normal", "StudentT", "Uniform", "as_initial", "draw"]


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


class StudentT:
    r"""Heavy-tailed multivariate Student-:math:`t` initial distribution or mixture.

    A single component draws :math:`x = \mu + \sqrt{\nu / w}\, C z` with
    :math:`z \sim \mathcal N(0, I_d)`, :math:`w \sim \chi^2_\nu` and
    :math:`CC^\top = \Sigma`. For :math:`\nu > 1` the mean is :math:`\mu`, and
    for :math:`\nu > 2` the covariance is :math:`\frac{\nu}{\nu - 2}\Sigma`.
    Passing a two-dimensional ``mean`` of shape ``(K, d)`` defines a
    :math:`K`-component mixture that chooses component :math:`k` with
    probability proportional to ``weights[k]`` before drawing from it.

    Parameters
    ----------
    mean : array_like, shape (d,) or (K, d)
        Location vector :math:`\mu` for one component, or stacked location
        vectors for a ``K``-component mixture.
    cov : array_like, shape (d, d), (d,), (K, d, d) or (K, d)
        Positive-definite scale matrix :math:`\Sigma` (or diagonal scale
        variances) for one component, or one per mixture component.
    df : float
        Degrees of freedom :math:`\nu`, positive and finite.
    weights : array_like, shape (K,), optional
        Non-negative mixture weights with a positive finite sum, normalized
        internally. Equal weights by default.

    Examples
    --------
    Draws from a single component or a mixture have shape ``(d,)``:

    >>> import numpy as np
    >>> from telescopic.initial import StudentT, draw
    >>> init = StudentT([0.0, 1.0], [1.0, 2.0], df=4)
    >>> point = draw(init, np.random.default_rng(0))
    >>> point.shape, bool(np.all(np.isfinite(point)))
    ((2,), True)
    """

    def __init__(
        self,
        mean: npt.ArrayLike,
        cov: npt.ArrayLike,
        df: float = 4,
        *,
        weights: npt.ArrayLike | None = None,
    ) -> None:
        self.df = real("df", df, 0.0, np.inf)
        raw_mean = real_array("mean", mean, "real numbers of shape (d,) or (K, d)")
        if raw_mean.ndim == 1:
            self.mean = vector("mean", raw_mean)
            d = len(self.mean)
            raw_cov = real_array("cov", cov, "real numbers of shape (d, d) or (d,)")
            self.cov, chol = covariance(
                "cov", np.diag(raw_cov) if raw_cov.ndim == 1 else raw_cov, d
            )
            self._means = self.mean[None, :]
            self._chols = chol[None, :, :]
            k = 1
        elif raw_mean.ndim == 2:
            if raw_mean.shape[0] == 0 or raw_mean.shape[1] == 0:
                raise ValueError(
                    f"mean must have shape (K, d) with K >= 1 and d >= 1, not {raw_mean.shape}"
                )
            finite = np.isfinite(raw_mean).all(axis=1)
            if not finite.all():
                row = int(np.argmin(finite))
                raise ValueError(f"mean must be finite, but row {row} is {raw_mean[row].tolist()}")
            k, d = raw_mean.shape
            self.mean = raw_mean
            raw_cov = real_array("cov", cov, "real numbers of shape (K, d, d) or (K, d)")
            if raw_cov.ndim == 2:
                if raw_cov.shape != (k, d):
                    raise ValueError(
                        f"cov must have shape {(k, d, d)} or {(k, d)}, not {raw_cov.shape}"
                    )
                pairs = [covariance(f"cov[{i}]", np.diag(raw_cov[i]), d) for i in range(k)]
            elif raw_cov.ndim == 3:
                if raw_cov.shape != (k, d, d):
                    raise ValueError(
                        f"cov must have shape {(k, d, d)} or {(k, d)}, not {raw_cov.shape}"
                    )
                pairs = [covariance(f"cov[{i}]", raw_cov[i], d) for i in range(k)]
            else:
                raise ValueError(
                    f"cov must have shape {(k, d, d)} or {(k, d)}, not {raw_cov.shape}"
                )
            self.cov = np.stack([item[0] for item in pairs])
            self._means = self.mean
            self._chols = np.stack([item[1] for item in pairs])
        else:
            raise ValueError(
                f"mean must have shape (d,) or (K, d) with K >= 1 and d >= 1, not {raw_mean.shape}"
            )
        if weights is None:
            self.weights = np.full(k, 1.0 / k, dtype=np.float64)
        else:
            raw_weights = real_array("weights", weights, "real numbers, one per component")
            with np.errstate(over="ignore", invalid="ignore"):
                total = raw_weights.sum()
            valid = bool(np.all(raw_weights >= 0) and 0 < total < np.inf)
            if raw_weights.shape != (k,) or not valid:
                raise ValueError(
                    "weights must be one finite, non-negative number per component, "
                    "not all zero, with a finite sum"
                )
            self.weights = raw_weights / total
        self._last = int(np.nonzero(self.weights)[0][-1])
        self._cumulative = np.cumsum(self.weights)

    def rvs(self, *, random_state: np.random.Generator) -> FloatArray:
        """One draw.

        Parameters
        ----------
        random_state : numpy.random.Generator
            The source of randomness.

        Returns
        -------
        ndarray, shape (d,)
            One finite float64 draw.
        """
        if len(self._means) == 1:
            index = 0
        else:
            u = float(random_state.random())
            index = min(int(np.searchsorted(self._cumulative, u, side="right")), self._last)
        loc = self._means[index]
        chol = self._chols[index]
        z = random_state.standard_normal(len(loc))
        chi2 = float(random_state.chisquare(self.df))
        scale = float(np.sqrt(self.df / max(chi2, np.finfo(np.float64).tiny)))
        point: FloatArray = loc + scale * (chol @ z)
        return point

    def __repr__(self) -> str:
        if self.mean.ndim == 1:
            return f"StudentT(mean={self.mean.tolist()}, cov={self.cov.tolist()}, df={self.df:g})"
        return (
            f"StudentT({len(self._means)} components, ndim={self._means.shape[1]}, df={self.df:g})"
        )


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
