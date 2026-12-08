"""Composable diffeomorphic warps, geometry detectors, and pullback coupled kernels."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.special import expit, log_expit

from telescopic._random import Draws
from telescopic._types import FloatArray, Seed, instance, integer, real, real_array, vector
from telescopic.initial import as_initial, draw
from telescopic.kernels.base import Kernel, State, evaluate
from telescopic.kernels.mixture import Mixture
from telescopic.target import Target
from telescopic.tuning import PilotRun, TuningReport

__all__ = [
    "BoxWarp",
    "ExponentialScaleWarp",
    "PolynomialShearWarp",
    "Pullback",
    "Warp",
    "detect_exponential_warp",
    "detect_polynomial_shear",
]

# Grid multipliers in coordinate standard deviations used to probe quadratic curvature.
_SHEAR_GRID = np.array([-1.8, -1.0, -0.4, 0.4, 1.0, 1.8], dtype=np.float64)


class Warp(ABC):
    r"""An invertible smooth coordinate map :math:`x = T(u)` with tractable Jacobian.

    A warp maps unwarped coordinates :math:`u \in \mathbb{R}^d` to target coordinates
    :math:`x = T(u) \in \mathbb{R}^d`. Under :math:`T`, a target density :math:`\pi(x)`
    pulls back to

    .. math::

        \log \tilde{\pi}(u) = \log \pi(T(u)) + \log \lvert \det J_T(u) \rvert,

    with score

    .. math::

        \nabla_u \log \tilde{\pi}(u)
        = J_T(u)^\top \nabla_x \log \pi(x) + \nabla_u \log \lvert \det J_T(u) \rvert,

    where :math:`x = T(u)` and :math:`J_T(u)_{jk} = \partial x_j / \partial u_k`.
    Subclasses never mutate their input arrays.
    """

    @property
    @abstractmethod
    def ndim(self) -> int:
        """The dimension ``d`` of the warped and unwarped spaces.

        Returns
        -------
        int
        """

    @abstractmethod
    def u_to_x(self, u: npt.ArrayLike) -> FloatArray:
        """Map unwarped points ``u`` to target coordinates ``x = T(u)``.

        Parameters
        ----------
        u : array_like, shape (n, d)
            Points in unwarped coordinates, one per row.

        Returns
        -------
        ndarray, shape (n, d)
            Points in target coordinates.
        """

    @abstractmethod
    def x_to_u(self, x: npt.ArrayLike) -> FloatArray:
        """Map target points ``x`` to unwarped coordinates ``u = T^{-1}(x)``.

        Parameters
        ----------
        x : array_like, shape (n, d)
            Points in target coordinates, one per row.

        Returns
        -------
        ndarray, shape (n, d)
            Points in unwarped coordinates.
        """

    @abstractmethod
    def log_det_jacobian(self, u: npt.ArrayLike) -> FloatArray:
        r"""Log absolute Jacobian determinant :math:`\log \lvert \det J_T(u) \rvert`.

        Parameters
        ----------
        u : array_like, shape (n, d)
            Points in unwarped coordinates, one per row.

        Returns
        -------
        ndarray, shape (n,)
            Log absolute Jacobian determinant at each row.
        """

    @abstractmethod
    def grad_x_to_grad_u(self, x: npt.ArrayLike, grad_x: npt.ArrayLike) -> FloatArray:
        r"""Transform target scores :math:`\nabla_x \log \pi(x)` to :math:`\nabla_u \log \tilde{\pi}(u)`.

        Parameters
        ----------
        x : array_like, shape (n, d)
            Points in target coordinates, one per row.
        grad_x : array_like, shape (n, d)
            Target gradients :math:`\nabla_x \log \pi(x)` at the rows of ``x``.

        Returns
        -------
        ndarray, shape (n, d)
            Pulled-back gradients :math:`J_T(u)^\top \nabla_x \log \pi(x) + \nabla_u \log \lvert \det J_T(u) \rvert`.
        """


class BoxWarp(Warp):
    r"""The warp from :math:`\mathbb R^d` onto a box :math:`\ell < x < \upsilon`, coordinate by coordinate.

    A coordinate without bounds is left as it is, one with a lower bound :math:`\ell_j`
    or an upper bound :math:`\upsilon_j` alone is mapped by a softplus, and one with both
    by a scaled logistic function:

    .. math::

        x_j = \ell_j + \log(1 + e^{u_j}), \qquad
        x_j = \upsilon_j - \log(1 + e^{u_j}), \qquad
        x_j = \ell_j + \frac{\upsilon_j - \ell_j}{1 + e^{-u_j}}.

    The log-Jacobian is the sum over bounded coordinates of
    :math:`-\log(1 + e^{-u_j})` for one bound and
    :math:`\log(\upsilon_j - \ell_j) - \log(1 + e^{-u_j}) - \log(1 + e^{u_j})` for two.
    Far from a bound, the softplus is close to the identity, so the tail of :math:`x`
    there is the tail of :math:`u`. With two bounds, :math:`x` is computed from the
    nearer one. A point whose :math:`x` rounds onto a bound has a log-Jacobian of
    ``-inf``, so a kernel rejects it: the target's mass within rounding of a bound, which
    float64 cannot tell from the bound, is not sampled.

    Parameters
    ----------
    lower : array_like, shape (d,), optional
        Lower bounds, ``-inf`` for none. ``None`` means none in every coordinate.
    upper : array_like, shape (d,), optional
        Upper bounds, ``inf`` for none. ``None`` means none in every coordinate.

    Raises
    ------
    TypeError
        If a bound is not real numbers.
    ValueError
        If neither bound is given; if they are empty, differ in shape or hold NaN; if
        some ``lower[j] >= upper[j]``, or ``upper[j] - lower[j]`` overflows.
        :meth:`x_to_u` raises for a point outside the box.

    Notes
    -----
    Cost: proportional to the number of bounded coordinates; the others are copied.

    Examples
    --------
    >>> import numpy as np
    >>> from telescopic.warps import BoxWarp
    >>> warp = BoxWarp(lower=[0.0, -np.inf, 0.0], upper=[np.inf, 1.0, 2.0])
    >>> u = np.array([[-3.0, 0.5, 4.0]])
    >>> bool(np.allclose(warp.x_to_u(warp.u_to_x(u)), u))
    True
    """

    def __init__(
        self, lower: npt.ArrayLike | None = None, upper: npt.ArrayLike | None = None
    ) -> None:
        lo, hi = _bounds("lower", lower), _bounds("upper", upper)
        if lo is None:
            if hi is None:
                raise ValueError("BoxWarp needs lower, upper or both")
            lo = np.full(hi.shape, -np.inf)
        if hi is None:
            hi = np.full(lo.shape, np.inf)
        if lo.shape != hi.shape:
            raise ValueError(f"lower and upper must have one shape, not {lo.shape} and {hi.shape}")
        if not np.all(lo < hi):
            j = int(np.argmin(lo < hi))
            raise ValueError(f"lower must be below upper, not {lo[j]} and {hi[j]} at {j}")
        has_lower, has_upper = lo > -np.inf, hi < np.inf
        both = has_lower & has_upper
        with np.errstate(over="ignore", invalid="ignore"):
            width = hi - lo
        if not np.all(np.isfinite(width[both])):
            j = int(np.flatnonzero(both & ~np.isfinite(width))[0])
            raise ValueError(f"upper - lower overflows at {j}: {hi[j]} - {lo[j]}")
        self.lower, self.upper = lo, hi
        # One-bound coordinates: x = edge + sign softplus(u). Two-bound: lo + w sigma(u).
        self._one = np.flatnonzero(has_lower ^ has_upper)
        self._edge = np.where(has_lower, lo, hi)[self._one]
        self._sign = np.where(has_lower, 1.0, -1.0)[self._one]
        self._both = np.flatnonzero(both)
        self._width = width[self._both]
        self._log_width = float(np.log(self._width).sum())
        self._bounded = np.concatenate([self._one, self._both])

    @property
    def ndim(self) -> int:
        return len(self.lower)

    def u_to_x(self, u: npt.ArrayLike) -> FloatArray:
        u_arr = _points("u", u, self.ndim)
        x = u_arr.copy()
        x[:, self._bounded] = self._bounded_x(u_arr)
        return x

    def _bounded_x(self, u: FloatArray) -> FloatArray:
        # x of the bounded coordinates, in the order of self._bounded. With two bounds, x
        # comes from the nearer bound, so that it keeps that bound's precision.
        one = self._edge + self._sign * np.logaddexp(0.0, u[:, self._one])
        v = u[:, self._both]
        lo, hi = self.lower[self._both], self.upper[self._both]
        both = np.where(v <= 0, lo + self._width * expit(v), hi - self._width * expit(-v))
        return np.hstack([one, both])

    def x_to_u(self, x: npt.ArrayLike) -> FloatArray:
        x_arr = _points("x", x, self.ndim)
        inside = np.all((x_arr > self.lower) & (x_arr < self.upper), axis=1)
        if not inside.all():
            row = int(np.argmin(inside))
            raise ValueError(
                f"x = {x_arr[row].tolist()} lies outside the bounds lower < x < upper"
            )
        u = x_arr.copy()
        # The inverse of softplus, log(e^y - 1) = y + log(1 - e^-y), stable for every y > 0.
        y = self._sign * (x_arr[:, self._one] - self._edge)
        u[:, self._one] = y + np.log(-np.expm1(-y))
        x_both = x_arr[:, self._both]
        u[:, self._both] = np.log(x_both - self.lower[self._both]) - np.log(
            self.upper[self._both] - x_both
        )
        return u

    def log_det_jacobian(self, u: npt.ArrayLike) -> FloatArray:
        u_arr = _points("u", u, self.ndim)
        v = u_arr[:, self._both]
        total: FloatArray = (
            self._log_width
            + log_expit(u_arr[:, self._one]).sum(axis=1)
            + (log_expit(v) + log_expit(-v)).sum(axis=1)
        )
        # A point whose x rounds onto a bound is outside the open box: rejected.
        x = self._bounded_x(u_arr)
        lo, hi = self.lower[self._bounded], self.upper[self._bounded]
        total[np.any((x <= lo) | (x >= hi), axis=1)] = -np.inf
        return total

    def grad_x_to_grad_u(self, x: npt.ArrayLike, grad_x: npt.ArrayLike) -> FloatArray:
        x_arr, g_arr = _points_and_gradients(x, grad_x, self.ndim)
        g_u = g_arr.copy()
        # One bound: dx/du = sign sigma(u) = sign (1 - e^-y) and d log|J| / du = e^-y, with
        # y = softplus(u) the distance to the bound.
        y = self._sign * (x_arr[:, self._one] - self._edge)
        g_u[:, self._one] = self._sign * g_arr[:, self._one] * -np.expm1(-y) + np.exp(-y)
        # Two bounds: dx/du = (x - lower)(upper - x) / w and d log|J| / du = 1 - 2 sigma(u).
        below = x_arr[:, self._both] - self.lower[self._both]
        above = self.upper[self._both] - x_arr[:, self._both]
        g_u[:, self._both] = (g_arr[:, self._both] * below * above + above - below) / self._width
        return g_u

    def __repr__(self) -> str:
        return f"BoxWarp(lower={self.lower.tolist()}, upper={self.upper.tolist()})"


class ExponentialScaleWarp(Warp):
    r"""Exponential scale diffeomorphism for funnel and hierarchical geometries.

    One driver coordinate :math:`c` scales the remaining coordinates exponentially around
    ``shifts`` :math:`s`:

    .. math::

        x_c = u_c, \qquad
        x_j = s_j + (u_j - s_j) \exp\big(\gamma_j (u_c - s_c)\big) \quad (j \neq c),

    with :math:`\gamma_c = 0`. The Jacobian is triangular after permuting coordinate
    :math:`c` first, giving the exact log determinant

    .. math::

        \log \lvert \det J_T(u) \rvert = \Big(\sum_{j \neq c} \gamma_j\Big)(u_c - s_c).

    Parameters
    ----------
    driver : int
        Index :math:`c \in \{0, \dots, d - 1\}` of the driving scale coordinate.
    gamma : array_like, shape (d,)
        Finite scale exponents :math:`\gamma_j`; ``gamma[driver]`` must be 0.
    shifts : array_like, shape (d,), optional
        Center :math:`s` around which coordinates are scaled; defaults to zeros.

    Examples
    --------
    Neal's funnel scales coordinates 1 and 2 by :math:`\exp(v / 2)`, so setting
    ``driver=0`` and ``gamma=[0.0, 0.5, 0.5]`` unwarps it with exact invertibility:

    >>> import numpy as np
    >>> from telescopic.warps import ExponentialScaleWarp
    >>> warp = ExponentialScaleWarp(driver=0, gamma=[0.0, 0.5, 0.5])
    >>> u = np.array([[2.0, 1.0, -0.5], [-1.0, 0.5, 0.25]])
    >>> bool(np.allclose(warp.x_to_u(warp.u_to_x(u)), u))
    True
    """

    def __init__(
        self,
        driver: int,
        gamma: npt.ArrayLike,
        shifts: npt.ArrayLike | None = None,
    ) -> None:
        gamma_arr = vector("gamma", gamma).copy()
        d = len(gamma_arr)
        driver_idx = integer("driver", driver, minimum=0)
        if driver_idx >= d:
            raise ValueError(f"driver must be in [0, {d}), not {driver_idx}")
        if gamma_arr[driver_idx] != 0.0:
            raise ValueError(
                f"gamma[{driver_idx}] must be 0 for driver coordinate {driver_idx}, "
                f"not {gamma_arr[driver_idx]}"
            )
        if shifts is None:
            shifts_arr = np.zeros(d, dtype=np.float64)
        else:
            shifts_arr = vector("shifts", shifts, d).copy()
        self.driver = driver_idx
        self.gamma = gamma_arr
        self.shifts = shifts_arr
        self._ndim = d
        self._sum_gamma = float(np.sum(self.gamma))

    @property
    def ndim(self) -> int:
        return self._ndim

    def u_to_x(self, u: npt.ArrayLike) -> FloatArray:
        u_arr = _points("u", u, self._ndim)
        u_drv = u_arr[:, self.driver] - self.shifts[self.driver]
        with np.errstate(over="ignore", invalid="ignore"):
            scale = np.exp(u_drv[:, None] * self.gamma[None, :])
            x: FloatArray = self.shifts[None, :] + (u_arr - self.shifts[None, :]) * scale
        x[:, self.driver] = u_arr[:, self.driver]
        return x

    def x_to_u(self, x: npt.ArrayLike) -> FloatArray:
        x_arr = _points("x", x, self._ndim)
        x_drv = x_arr[:, self.driver] - self.shifts[self.driver]
        with np.errstate(over="ignore", invalid="ignore"):
            inv_scale = np.exp(-x_drv[:, None] * self.gamma[None, :])
            u: FloatArray = self.shifts[None, :] + (x_arr - self.shifts[None, :]) * inv_scale
        u[:, self.driver] = x_arr[:, self.driver]
        return u

    def log_det_jacobian(self, u: npt.ArrayLike) -> FloatArray:
        u_arr = _points("u", u, self._ndim)
        log_det: FloatArray = self._sum_gamma * (u_arr[:, self.driver] - self.shifts[self.driver])
        return log_det

    def grad_x_to_grad_u(self, x: npt.ArrayLike, grad_x: npt.ArrayLike) -> FloatArray:
        x_arr, g_arr = _points_and_gradients(x, grad_x, self._ndim)
        # x_c == u_c, so the exponential scale factor is available directly from x.
        x_drv = x_arr[:, self.driver] - self.shifts[self.driver]
        with np.errstate(over="ignore", invalid="ignore"):
            scale = np.exp(x_drv[:, None] * self.gamma[None, :])
            g_u: FloatArray = g_arr * scale
            drv_contrib = np.sum(
                g_arr * self.gamma[None, :] * (x_arr - self.shifts[None, :]),
                axis=1,
            )
            g_u[:, self.driver] = g_arr[:, self.driver] + drv_contrib + self._sum_gamma
        return g_u

    def __repr__(self) -> str:
        return f"ExponentialScaleWarp(driver={self.driver}, ndim={self._ndim})"


class PolynomialShearWarp(Warp):
    r"""Volume-preserving quadratic DAG shear diffeomorphism for curved ridges.

    Given an acyclic dependency graph with parent sets :math:`\mathrm{pa}(j)`, the map
    shears each coordinate :math:`j` by quadratic polynomials of its parents in unwarped
    coordinates:

    .. math::

        x_j = u_j + s_j + \sum_{i \in \mathrm{pa}(j)} \big(a_{ji} u_i^2 + b_{ji} u_i\big).

    Because the parent graph is a directed acyclic graph, the Jacobian is unit triangular
    in topological order, so :math:`\log \lvert \det J_T(u) \rvert = 0` identically and
    the inverse is recovered in a single topological pass.

    Parameters
    ----------
    coeffs : mapping of int to mapping of int to tuple of (float, float)
        Dependency map ``{child: {parent: (a, b)}}`` defining the quadratic and linear
        shear coefficients :math:`(a_{ji}, b_{ji})`. The directed edges
        ``parent -> child`` must form a directed acyclic graph.
    shifts : array_like, shape (d,), optional
        Translation vector :math:`s`; defaults to zeros of length ``ndim``.
    ndim : int, optional
        Dimension ``d``. Required when both ``coeffs`` and ``shifts`` are empty; if
        omitted with non-empty ``coeffs`` and no ``shifts``, inferred as one plus the
        largest coordinate index in ``coeffs``.

    Examples
    --------
    A single quadratic shear straightens a two-dimensional banana ridge while preserving
    volume exactly:

    >>> import numpy as np
    >>> from telescopic.warps import PolynomialShearWarp
    >>> warp = PolynomialShearWarp({1: {0: (1.0, 2.0)}}, shifts=[1.0, 1.0])
    >>> u = np.array([[0.5, -0.2], [-1.0, 0.3]])
    >>> bool(np.allclose(warp.x_to_u(warp.u_to_x(u)), u))
    True
    >>> bool(np.all(warp.log_det_jacobian(u) == 0.0))
    True
    """

    def __init__(
        self,
        coeffs: Mapping[int, Mapping[int, tuple[float, float]]],
        shifts: npt.ArrayLike | None = None,
        ndim: int | None = None,
    ) -> None:
        if not isinstance(coeffs, Mapping):
            raise TypeError(f"coeffs must be a mapping, not {type(coeffs).__name__}")
        d = _resolve_shear_ndim(coeffs, shifts, ndim)
        if shifts is None:
            shifts_arr = np.zeros(d, dtype=np.float64)
        else:
            shifts_arr = vector("shifts", shifts, d).copy()

        normalized: dict[int, dict[int, tuple[float, float]]] = {}
        in_degree = [0] * d
        children: list[list[int]] = [[] for _ in range(d)]

        for raw_child, raw_parents in coeffs.items():
            child = integer("coeffs key", raw_child, minimum=0)
            if child >= d:
                raise ValueError(f"child index {child} must be in [0, {d})")
            if not isinstance(raw_parents, Mapping):
                raise TypeError(
                    f"coeffs[{child}] must be a mapping, not {type(raw_parents).__name__}"
                )
            if not raw_parents:
                continue
            parent_map: dict[int, tuple[float, float]] = {}
            for raw_parent, pair in raw_parents.items():
                parent = integer("parent index", raw_parent, minimum=0)
                if parent >= d:
                    raise ValueError(f"parent index {parent} must be in [0, {d})")
                if parent == child:
                    raise ValueError(
                        f"coeffs must be acyclic, but coordinate {child} depends on itself"
                    )
                if not isinstance(pair, tuple | list) or len(pair) != 2:
                    raise ValueError(
                        f"coeffs[{child}][{parent}] must be a (a, b) pair, not {pair!r}"
                    )
                a = real(f"coeffs[{child}][{parent}][0]", pair[0], -np.inf, np.inf)
                b = real(f"coeffs[{child}][{parent}][1]", pair[1], -np.inf, np.inf)
                parent_map[parent] = (a, b)
                children[parent].append(child)
                in_degree[child] += 1
            normalized[child] = parent_map

        # Kahn's algorithm gives a deterministic topological order and rejects any cycle.
        queue = deque(i for i in range(d) if in_degree[i] == 0)
        topo: list[int] = []
        while queue:
            node = queue.popleft()
            topo.append(node)
            for nxt in children[node]:
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    queue.append(nxt)
        if len(topo) != d:
            raise ValueError("coeffs must form a directed acyclic graph, but a cycle was found")

        self.coeffs = normalized
        self.shifts = shifts_arr
        self._ndim = d
        self.topo_order: tuple[int, ...] = tuple(topo)

    @property
    def ndim(self) -> int:
        return self._ndim

    def u_to_x(self, u: npt.ArrayLike) -> FloatArray:
        u_arr = _points("u", u, self._ndim)
        x: FloatArray = u_arr + self.shifts[None, :]
        with np.errstate(over="ignore", invalid="ignore"):
            for j in self.topo_order:
                parents = self.coeffs.get(j)
                if parents is not None:
                    for i, (a, b) in parents.items():
                        u_i = u_arr[:, i]
                        x[:, j] += a * (u_i**2) + b * u_i
        return x

    def x_to_u(self, x: npt.ArrayLike) -> FloatArray:
        x_arr = _points("x", x, self._ndim)
        u: FloatArray = x_arr - self.shifts[None, :]
        with np.errstate(over="ignore", invalid="ignore"):
            for j in self.topo_order:
                parents = self.coeffs.get(j)
                if parents is not None:
                    for i, (a, b) in parents.items():
                        u_i = u[:, i]
                        u[:, j] -= a * (u_i**2) + b * u_i
        return u

    def log_det_jacobian(self, u: npt.ArrayLike) -> FloatArray:
        u_arr = _points("u", u, self._ndim)
        return np.zeros(len(u_arr), dtype=np.float64)

    def grad_x_to_grad_u(self, x: npt.ArrayLike, grad_x: npt.ArrayLike) -> FloatArray:
        x_arr, g_arr = _points_and_gradients(x, grad_x, self._ndim)
        u_arr = self.x_to_u(x_arr)
        g_u: FloatArray = g_arr.copy()
        with np.errstate(over="ignore", invalid="ignore"):
            for j, parents in self.coeffs.items():
                for i, (a, b) in parents.items():
                    g_u[:, i] += g_arr[:, j] * (2.0 * a * u_arr[:, i] + b)
        return g_u

    def __repr__(self) -> str:
        n_edges = sum(len(parents) for parents in self.coeffs.values())
        return f"PolynomialShearWarp(ndim={self._ndim}, n_edges={n_edges})"


def detect_exponential_warp(
    target: Target,
    points: npt.ArrayLike,
    *,
    delta: float = 1e-4,
    min_gamma: float = 0.15,
    max_gamma: float = 1.5,
    min_fraction: float = 0.4,
) -> ExponentialScaleWarp | None:
    r"""Detect an exponential-scale funnel geometry from batched gradient probes.

    For each candidate driver coordinate :math:`c`, the function estimates the
    conditional precision :math:`H_{jj}(x_c) = -\partial^2 \log \pi / \partial x_j^2`
    of every other coordinate :math:`j`, by a forward difference of the gradient along
    :math:`x_j` alone, at three slices :math:`\bar{x}_c - \Delta_c`, :math:`\bar{x}_c`,
    and :math:`\bar{x}_c + \Delta_c`. An exponential scale coupling satisfies
    :math:`\log H_{jj}(x_c) = \text{const} - 2 \gamma_j x_c`, so the two half-step
    estimates of :math:`\gamma_j` agree. All coordinates are probed when
    :math:`d \le 16`; for :math:`d > 16`, the 6 smallest and 6 largest standard-deviation
    coordinates are probed. This costs :math:`3d` gradient evaluations per candidate,
    in one call of the target each.

    The detected warp only changes how fast a :class:`Pullback` kernel mixes, never what
    it samples, but it must be fixed before the run: ``points`` come from initial or
    pilot draws whose random numbers are independent of the run's.

    Parameters
    ----------
    target : Target
        Target with a gradient (``target.has_grad`` must be true).
    points : array_like, shape (n, d)
        Representative points (for example, initial or pilot draws) used to set the
        probe center and step sizes.
    delta : float
        Finite-difference step used to probe conditional precision, in ``(0, inf)``.
    min_gamma : float
        Minimum absolute exponent :math:`\lvert \gamma_j \rvert` counted as an active
        exponential scale coupling, in ``(0, max_gamma)``.
    max_gamma : float
        Maximum absolute exponent :math:`\lvert \gamma_j \rvert` accepted, in
        ``(min_gamma, inf)``.
    min_fraction : float
        Minimum fraction of the :math:`d - 1` non-driver coordinates that must show
        consistent exponential scaling, in ``(0, 1]``; at least one must.

    Returns
    -------
    ExponentialScaleWarp or None
        The detected warp, or ``None`` if no consistent exponential scaling is found.

    Examples
    --------
    Detecting Neal's funnel recovers driver coordinate 0 and exponent 0.5 on the remaining
    coordinates:

    >>> import numpy as np
    >>> from telescopic import Target, examples
    >>> from telescopic.warps import detect_exponential_warp
    >>> example = examples.funnel(6)
    >>> target = Target(example.log_prob, grad=example.grad, vectorize=True)
    >>> rng = np.random.default_rng(0)
    >>> pts = np.array([example.initial.rvs(random_state=rng) for _ in range(32)])
    >>> warp = detect_exponential_warp(target, pts)
    >>> warp is not None and warp.driver == 0
    True
    >>> bool(np.allclose(warp.gamma[1:], 0.5, atol=1e-2))
    True
    """
    instance("target", target, Target)
    if not target.has_grad:
        raise ValueError("detect_exponential_warp requires a target with a gradient")
    pts = real_array("points", points, "real numbers of shape (n, d)")
    if pts.ndim != 2 or len(pts) == 0 or pts.shape[1] == 0:
        raise ValueError(f"points must have shape (n, d) with n, d >= 1, not {pts.shape}")
    if not np.all(np.isfinite(pts)):
        raise ValueError("points must be finite")
    delta = real("delta", delta, 0, np.inf)
    min_gamma = real("min_gamma", min_gamma, 0, np.inf)
    max_gamma = real("max_gamma", max_gamma, min_gamma, np.inf)
    min_fraction = real("min_fraction", min_fraction, 0, 1, closed_high=True)

    d = pts.shape[1]
    if d < 2:
        return None

    mean_pts = np.mean(pts, axis=0)
    std_pts = np.std(pts, axis=0)
    candidates = _candidate_drivers(std_pts)

    best_driver = -1
    best_score = 0.0
    best_gamma = np.zeros(d, dtype=np.float64)
    best_shifts = np.zeros(d, dtype=np.float64)

    for c in candidates:
        step_c = min(0.8 * float(std_pts[c]), 2.0)
        if step_c < 0.1:
            step_c = 0.5
        others = np.delete(np.arange(d), c)
        # The slices (+, 0, -) along x_c, then each slice moved by delta along each other
        # x_j, in one call per candidate.
        slices = np.tile(mean_pts, (3, 1))
        slices[:, c] += np.array([step_c, 0.0, -step_c])
        moved = slices[:, None, :] + delta * np.eye(d)[others]
        lp, g = target.log_prob_and_grad(np.concatenate([slices, moved.reshape(-1, d)]))
        if not np.all(lp > -np.inf):
            continue
        g_slices = g[:3]
        g_moved = g[3:].reshape(3, d - 1, d)
        # precisions[s, i] = -(g_j(p_s + delta e_j) - g_j(p_s)) / delta for j = others[i],
        # a diagonal entry of the negative Hessian at slice s.
        rows = np.arange(d - 1)
        precisions = -(g_moved[:, rows, others] - g_slices[:, others]) / delta

        gamma_c = np.zeros(d, dtype=np.float64)
        shifts_c = np.zeros(d, dtype=np.float64)
        shifts_c[c] = float(mean_pts[c])
        consistent = 0

        for i, j in enumerate(others):
            h_pos, h_mid, h_neg = (float(h) for h in precisions[:, i])
            if not (h_pos > 1e-8 and h_mid > 1e-8 and h_neg > 1e-8):
                continue
            g_upper = 0.5 * math.log(h_mid / h_pos) / step_c
            g_lower = 0.5 * math.log(h_neg / h_mid) / step_c
            est_gamma = 0.5 * (g_upper + g_lower)
            if not (min_gamma <= abs(est_gamma) <= max_gamma):
                continue
            # Genuine exponential scaling has constant log-precision slope across both halves.
            if abs(g_upper - g_lower) > 0.35 * abs(est_gamma):
                continue
            gamma_c[j] = est_gamma
            consistent += 1
            # For a Gaussian conditional, x_j + g_j / H_jj is the conditional mean.
            g_pos, g_mid, g_neg = g_slices[:, j]
            s_pos = float(mean_pts[j] + g_pos / h_pos)
            s_mid = float(mean_pts[j] + g_mid / h_mid)
            s_neg = float(mean_pts[j] + g_neg / h_neg)
            spread = max(abs(s_pos - s_mid), abs(s_neg - s_mid))
            if spread <= 0.25 * max(1.0, abs(s_mid)):
                shifts_c[j] = s_mid

        score = consistent / float(d - 1)
        if score > best_score:
            best_score = score
            best_driver = c
            best_gamma = gamma_c
            best_shifts = shifts_c

    if best_driver >= 0 and best_score >= min_fraction:
        return ExponentialScaleWarp(driver=best_driver, gamma=best_gamma, shifts=best_shifts)
    return None


def detect_polynomial_shear(
    target: Target,
    mode: npt.ArrayLike,
    hessian: npt.ArrayLike,
    cov: npt.ArrayLike,
) -> PolynomialShearWarp | None:
    r"""Detect curved quadratic ridges and build a volume-preserving shear DAG.

    Along each candidate driver coordinate :math:`c`, the function probes the target
    gradient on a 6-point grid around ``mode`` and fits the scaled score response
    :math:`(g_j(x) - g_j(x^*)) / H_{jj}^* \approx a_{jc} u_c^2 + b_{jc} u_c + c_{jc}`.
    Well-fit quadratic edges whose normalized curvature strength
    :math:`s_{jc} = |a_{jc}|\,\sigma_c^2 / \sigma_j` lies in :math:`(0.15, 10^4]` are
    assembled greedily in descending order of strength into an acyclic graph; a strength
    above :math:`10^4` comes from the exponential growth of the gradient near a funnel's
    neck, not from a quadratic ridge. All coordinates are probed when
    :math:`d \le 16`; for :math:`d > 16`, the 6 smallest and 6 largest standard-deviation
    coordinates are probed.

    Parameters
    ----------
    target : Target
        Target with a gradient (``target.has_grad`` must be true).
    mode : array_like, shape (d,)
        Expansion point (typically the target mode) around which ridges are probed.
    hessian : array_like, shape (d, d)
        Negative Hessian :math:`-\nabla^2 \log \pi` at ``mode``; only its diagonal, which
        must be positive, is used to normalize score responses.
    cov : array_like, shape (d, d)
        Local covariance matrix; its diagonal, which must be positive, sets the coordinate
        standard deviations for the probe grid and normalized curvature strengths.

    Returns
    -------
    PolynomialShearWarp or None
        The detected volume-preserving shear warp, or ``None`` if no significant quadratic
        ridge is found, ``mode`` is outside the support, or the target zeroed a gradient
        that was not finite at one of the probes.

    Examples
    --------
    Probing the two-dimensional banana around its mode recovers the exact quadratic shear
    from coordinate 0 to coordinate 1:

    >>> import numpy as np
    >>> from telescopic import Target, examples
    >>> from telescopic.warps import detect_polynomial_shear
    >>> example = examples.banana()
    >>> target = Target(example.log_prob, grad=example.grad, vectorize=True)
    >>> mode = np.array([1.0, 1.0])
    >>> hessian = np.array([[82.0, -40.0], [-40.0, 20.0]])
    >>> warp = detect_polynomial_shear(target, mode, hessian, np.linalg.inv(hessian))
    >>> warp is not None and 1 in warp.coeffs and 0 in warp.coeffs[1]
    True
    >>> bool(np.allclose(warp.coeffs[1][0], (1.0, 2.0), atol=1e-6))
    True
    """
    instance("target", target, Target)
    if not target.has_grad:
        raise ValueError("detect_polynomial_shear requires a target with a gradient")
    mode_arr = vector("mode", mode).copy()
    d = len(mode_arr)
    hess_arr = _square_matrix("hessian", hessian, d)
    cov_arr = _square_matrix("cov", cov, d)
    for name, matrix in (("hessian", hess_arr), ("cov", cov_arr)):
        diagonal = np.diag(matrix)
        if not np.all(diagonal > 0):
            row = int(np.argmin(diagonal > 0))
            raise ValueError(
                f"{name} must have a positive diagonal, as the negative Hessian of log pi "
                f"and a covariance do, but {name}[{row}, {row}] = {diagonal[row]}"
            )
    if d < 2:
        return None

    diag_h = np.diag(hess_arr)
    sigma_diag = np.sqrt(np.diag(cov_arr))
    candidates = _candidate_drivers(sigma_diag)
    n_grid = len(_SHEAR_GRID)

    probe_pts: list[FloatArray] = [mode_arr]
    probe_meta: list[tuple[int, FloatArray, float]] = []
    for c in candidates:
        s_c = float(sigma_diag[c])
        u_vals = _SHEAR_GRID * s_c
        for u_val in u_vals:
            pt = mode_arr.copy()
            pt[c] += u_val
            probe_pts.append(pt)
        probe_meta.append((c, u_vals, s_c))

    zeroed = target.n_grad_zeroed
    lp_probes, g_probes = target.log_prob_and_grad(np.asarray(probe_pts, dtype=np.float64))
    # A gradient the target zeroed reads as a flat probe; the fit cannot tell which.
    if not lp_probes[0] > -np.inf or target.n_grad_zeroed > zeroed:
        return None
    g_mode = g_probes[0]

    cand_edges: list[tuple[float, int, int, float, float]] = []
    max_single_s = 0.0

    for idx_c, (c, u_vals, s_c) in enumerate(probe_meta):
        base = 1 + idx_c * n_grid
        valid = lp_probes[base : base + n_grid] > -np.inf
        if int(np.sum(valid)) < 4:
            continue
        u_valid = u_vals[valid]
        g_valid = g_probes[base : base + n_grid][valid]
        with np.errstate(over="ignore", invalid="ignore"):
            mat_x = np.column_stack([u_valid**2, u_valid, np.ones(len(u_valid), dtype=np.float64)])
            xtx = mat_x.T @ mat_x + 1e-12 * np.eye(3, dtype=np.float64)
        if not np.all(np.isfinite(xtx)):
            continue

        for j in range(d):
            if j == c:
                continue
            # Near a funnel's neck the probe gradients are large enough for their
            # variance to overflow; a variance that is not finite rejects the edge.
            with np.errstate(over="ignore", invalid="ignore"):
                y_j = (g_valid[:, j] - g_mode[j]) / diag_h[j]
                y_var = float(np.var(y_j))
                if not np.isfinite(y_var) or y_var < 1e-10:
                    continue
                sol = np.linalg.solve(xtx, mat_x.T @ y_j)
                res_var = float(np.mean((y_j - mat_x @ sol) ** 2))
            a_j = float(sol[0])
            b_j = float(sol[1])
            r2 = max(0.0, 1.0 - res_var / max(y_var, 1e-10))
            s_j = abs(a_j) * (s_c**2) / float(sigma_diag[j])
            if 0.15 < s_j <= 1e4 and r2 > 0.45 and abs(a_j) > 1e-5:
                cand_edges.append((s_j, c, j, a_j, b_j))
                max_single_s = max(max_single_s, s_j)

    cand_edges.sort(key=lambda edge: -edge[0])
    struct_coeffs: dict[int, dict[int, tuple[float, float]]] = {}
    # ancestors[v] holds all nodes that can reach v (including v); adding c -> j creates a
    # cycle if and only if j already reaches c.
    ancestors: dict[int, set[int]] = {i: {i} for i in range(d)}
    total_strength = 0.0

    for s_j, c, j, a_j, b_j in cand_edges:
        if j in ancestors[c]:
            continue
        parents = struct_coeffs.get(j)
        if parents is not None and len(parents) >= 2:
            continue
        if parents is None:
            struct_coeffs[j] = {c: (a_j, b_j)}
        else:
            parents[c] = (a_j, b_j)
        total_strength += s_j
        for dst in range(d):
            if j in ancestors[dst]:
                ancestors[dst].update(ancestors[c])

    if struct_coeffs and (max_single_s > 0.20 or total_strength > 0.25):
        return PolynomialShearWarp(coeffs=struct_coeffs, shifts=mode_arr, ndim=d)
    return None


class Pullback(Kernel):
    r"""A coupled Markov kernel lifted through a diffeomorphic :class:`~telescopic.warps.Warp`.

    Given a coupled kernel :math:`\tilde{P}` on unwarped coordinates :math:`u` and a
    diffeomorphism :math:`x = T(u)`, ``Pullback(kernel, warp)`` runs :math:`\tilde{P}`
    against the pulled-back target

    .. math::

        \log \tilde{\pi}(u) = \log \pi(T(u)) + \log \lvert \det J_T(u) \rvert,

    and maps states back to :math:`x`-space. Rejected chains keep their exact original
    target coordinates, and a chain that moves onto the :math:`u` of a chain that stayed
    takes that chain's target coordinates, so chains that meet in :math:`u` meet in
    :math:`x` bit for bit.

    Parameters
    ----------
    kernel : Kernel
        Any coupled kernel that evaluates the log-density (such as
        :class:`~telescopic.kernels.MALA`, :class:`~telescopic.kernels.RandomWalk`,
        :class:`~telescopic.kernels.Independence`, or
        :class:`~telescopic.kernels.Mixture`). If untuned,
        :meth:`~telescopic.warps.Pullback.tune` tunes it in unwarped :math:`u`-space.
    warp : Warp
        Diffeomorphism :math:`x = T(u)` matching ``kernel.ndim`` when fixed.

    Examples
    --------
    Wrapping MALA with a shear warp straightens the two-dimensional banana so coupled
    chains meet quickly without censoring:

    >>> import numpy as np
    >>> from telescopic import examples, kernels, sample
    >>> from telescopic.warps import PolynomialShearWarp, Pullback
    >>> example = examples.banana()
    >>> warp = PolynomialShearWarp({1: {0: (1.0, 2.0)}}, shifts=[1.0, 1.0])
    >>> kernel = Pullback(kernels.MALA(0.8, cov=np.diag([0.5, 0.05])), warp)
    >>> result = sample(
    ...     example.log_prob, example.initial, grad=example.grad,
    ...     kernel=kernel, n_replicates=30, vectorize=True, rng=0,
    ... )
    >>> result.n_censored == 0
    True
    """

    def __init__(self, kernel: Kernel, warp: Warp) -> None:
        instance("kernel", kernel, Kernel)
        instance("warp", warp, Warp)
        if not _pulls_back(kernel):
            raise ValueError(
                "Pullback requires a kernel all of whose components evaluate log_prob; Gibbs "
                "kernels cannot be pulled back through a coordinate warp"
            )
        if kernel.ndim is not None and kernel.ndim != warp.ndim:
            raise ValueError(
                f"kernel works in {kernel.ndim} dimensions, but warp works in {warp.ndim}"
            )
        self.kernel = kernel
        self.warp = warp

    @property
    def needs_grad(self) -> bool:
        return self.kernel.needs_grad

    @property
    def needs_log_prob(self) -> bool:
        return self.kernel.needs_log_prob

    @property
    def markov_fields(self) -> tuple[str, ...]:
        """Markov fields of the wrapped kernel in a :class:`~telescopic.kernels.State`'s ``extra``.

        Returns
        -------
        tuple of str
        """
        return self.kernel.markov_fields

    @property
    def is_tuned(self) -> bool:
        return self.kernel.is_tuned

    @property
    def ndim(self) -> int:
        return self.warp.ndim

    def check_ndim(self, ndim: int) -> None:
        super().check_ndim(ndim)
        self.kernel.check_ndim(ndim)

    def init_extra(self, state: State) -> dict[str, npt.NDArray[Any]]:
        return self.kernel.init_extra(self._to_u_state(state))

    def tune(
        self,
        target: Target,
        initial: Any,
        rng: Seed = None,
        *,
        pilot: PilotRun | None = None,
    ) -> tuple[Kernel, TuningReport | None]:
        """Return a copy whose wrapped kernel is tuned in unwarped coordinates.

        Parameters
        ----------
        target : Target
            Checked with :meth:`~telescopic.kernels.Kernel.check_target` before tuning.
        initial
            An object with ``rvs(random_state=generator)``, a callable ``initial(rng)`` or
            an array of points of shape ``(n, d)``, as for
            :func:`telescopic.initial.as_initial`.
        rng : None, int, numpy.random.SeedSequence or numpy.random.Generator
            Seed of the tuning, in the tuning namespace.
        pilot : PilotRun, optional
            Adaptive Metropolis pilot chains from
            :func:`telescopic.tuning.adaptive_metropolis`, mapped into unwarped
            coordinates before tuning the wrapped kernel.

        Returns
        -------
        kernel : Kernel
            A :class:`~telescopic.warps.Pullback` wrapping the tuned inner kernel, or
            ``self`` when already tuned.
        report : TuningReport or None
            The wrapped kernel's report, in unwarped coordinates, except its ``initial``:
            an initial distribution fitted in :math:`u`, as by a
            :class:`~telescopic.planning.Planner`, becomes the distribution of
            :math:`T(u)`. ``None`` when there is nothing to tune.
        """
        if self.is_tuned:
            return self, None
        self.check_target(target)
        u_target = _PullbackTarget(target, self.warp, cache=False)
        dist_x = as_initial(initial)
        d = self.warp.ndim

        def initial_u(generator: np.random.Generator) -> FloatArray:
            point = draw(dist_x, generator, d)
            warped: FloatArray = self.warp.x_to_u(point[None, :])[0]
            return warped

        u_pilot = None if pilot is None else self._warp_pilot(pilot)
        tuned_inner, report = self.kernel.tune(u_target, initial_u, rng, pilot=u_pilot)
        if report is not None and report.initial is not None:
            # A start fitted in u, as a Planner's, is drawn there and mapped to x.
            report = replace(report, initial=_Pushforward(report.initial, self.warp))
        return Pullback(tuned_inner, self.warp), report

    def step(self, target: Target, state: State, draws: Draws) -> tuple[State, FloatArray]:
        u_target = _PullbackTarget(target, self.warp, cache=True)
        state_u = self._to_u_state(state)
        new_u, accept = self.kernel.step(u_target, state_u, draws)
        return self._from_u_state(new_u, state_u, state, target, u_target), accept

    def coupled_step(
        self, target: Target, state_x: State, state_y: State, draws: Draws
    ) -> tuple[State, State]:
        u_target = _PullbackTarget(target, self.warp, cache=True)
        state_ux = self._to_u_state(state_x)
        state_uy = self._to_u_state(state_y)
        new_ux, new_uy = self.kernel.coupled_step(u_target, state_ux, state_uy, draws)
        new_x = self._from_u_state(new_ux, state_ux, state_x, target, u_target)
        new_y = self._from_u_state(new_uy, state_uy, state_y, target, u_target)
        # A chain that moves onto the u of a chain that stayed gets T(u), which can differ
        # from the stayed chain's x by rounding; it takes that x, so the pair meets in x.
        # Chains that both stayed keep their own x, even where x_to_u maps them to one u.
        met_u = np.all(new_ux.x == new_uy.x, axis=1) & np.any(new_x.x != new_y.x, axis=1)
        if np.any(met_u):
            stayed_x = np.all(new_ux.x == state_ux.x, axis=1)
            stayed_y = np.all(new_uy.x == state_uy.x, axis=1)
            _copy_rows(new_x, new_y, met_u & stayed_y & ~stayed_x)
            _copy_rows(new_y, new_x, met_u & stayed_x & ~stayed_y)
        return new_x, new_y

    def _to_u_state(self, state_x: State) -> State:
        u = self.warp.x_to_u(state_x.x)
        log_det = self.warp.log_det_jacobian(u)
        inside = state_x.log_prob > -np.inf
        with np.errstate(over="ignore", invalid="ignore"):
            log_prob_u: FloatArray = np.where(inside, state_x.log_prob + log_det, -np.inf)
        grad_u: FloatArray | None = None
        if state_x.grad is not None:
            grad_u = np.zeros_like(u)
            if inside.all():
                grad_u = self.warp.grad_x_to_grad_u(state_x.x, state_x.grad)
            elif inside.any():
                grad_u[inside] = self.warp.grad_x_to_grad_u(
                    state_x.x[inside], state_x.grad[inside]
                )
            finite_g = np.isfinite(grad_u)
            if not finite_g.all():
                grad_u[~finite_g.all(axis=1)] = 0.0
        return State(u, log_prob_u, grad_u, state_x.extra)

    def _from_u_state(
        self,
        new_u: State,
        old_u: State,
        old_x: State,
        target: Target,
        u_target: _PullbackTarget,
    ) -> State:
        n = len(new_u)
        need_grad = old_x.grad is not None
        stayed = np.all(new_u.x == old_u.x, axis=1)

        out_x = old_x.x.copy()
        out_lp = old_x.log_prob.copy()
        out_grad = None if old_x.grad is None else old_x.grad.copy()

        cache = u_target._cache
        moved_rows = (~stayed).nonzero()[0]
        uncached: list[int] = []

        for row in moved_rows:
            entry = None if cache is None else cache.get(new_u.x[row].tobytes())
            if entry is not None and (not need_grad or entry[2] is not None):
                out_x[row] = entry[0]
                out_lp[row] = entry[1]
                if out_grad is not None and entry[2] is not None:
                    out_grad[row] = entry[2]
            else:
                uncached.append(int(row))

        if uncached:
            idx = np.asarray(uncached, dtype=np.intp)
            x_miss = self.warp.u_to_x(new_u.x[idx])
            evaluated = evaluate(target, x_miss, need_grad)
            out_x[idx] = evaluated.x
            out_lp[idx] = evaluated.log_prob
            if out_grad is not None and evaluated.grad is not None:
                out_grad[idx] = evaluated.grad

        return State(out_x, out_lp, out_grad, new_u.extra) if n else old_x.take(slice(0, 0))

    def _warp_pilot(self, pilot: PilotRun) -> PilotRun:
        shape = pilot.samples.shape
        flat_x = pilot.samples.reshape(-1, shape[2])
        flat_u = self.warp.x_to_u(flat_x)
        log_det = self.warp.log_det_jacobian(flat_u).reshape(pilot.log_prob.shape)
        u_samples = flat_u.reshape(shape)
        u_log_prob = np.where(pilot.log_prob > -np.inf, pilot.log_prob + log_det, -np.inf)
        u_var = np.maximum(np.var(flat_u, axis=0), 1e-12)
        return PilotRun(u_samples, u_log_prob, pilot.acceptance, pilot.n_steps, u_var)

    def __repr__(self) -> str:
        return f"Pullback({self.kernel!r}, {self.warp!r})"


class _Pushforward:
    # The distribution of x = T(u) for u drawn from initial, in unwarped coordinates.
    def __init__(self, initial: Any, warp: Warp) -> None:
        self.initial, self.warp = initial, warp

    def rvs(self, *, random_state: np.random.Generator) -> FloatArray:
        u = draw(self.initial, random_state, self.warp.ndim)
        point: FloatArray = self.warp.u_to_x(u[None, :])[0]
        return point

    def __repr__(self) -> str:
        return f"Pushforward({self.initial!r}, {self.warp!r})"


class _PullbackTarget(Target):
    # Lightweight Target in unwarped u-space that delegates directly to the base x-space
    # Target (keeping evaluation counts exact) and caches per-step (x, log_prob, grad).
    def __init__(self, target: Target, warp: Warp, *, cache: bool) -> None:
        self._base = target
        self._warp = warp
        self._cache: dict[bytes, tuple[FloatArray, float, FloatArray | None]] | None = (
            {} if cache else None
        )
        self.args = ()
        self.kwargs = {}
        self.vectorize = target.vectorize
        self._log_prob = target._log_prob
        self._grad = target._grad
        self._log_prob_and_grad = target._log_prob_and_grad
        self._gradient = target._gradient
        self.n_log_prob = target.n_log_prob
        self.n_grad = target.n_grad
        self.n_grad_zeroed = target.n_grad_zeroed
        self._warned_precision = False

    def log_prob(self, x: FloatArray) -> FloatArray:
        u = x
        if not len(u):
            return np.zeros(0, dtype=np.float64)
        x_pts = self._warp.u_to_x(u)
        log_det = self._warp.log_det_jacobian(u)
        finite = np.isfinite(x_pts).all(axis=1) & np.isfinite(log_det)
        lp_x = np.full(len(u), -np.inf, dtype=np.float64)
        if finite.all():
            lp_x = self._base.log_prob(x_pts)
        elif finite.any():
            lp_x[finite] = self._base.log_prob(x_pts[finite])
        self.n_log_prob = self._base.n_log_prob
        with np.errstate(over="ignore", invalid="ignore"):
            lp_u: FloatArray = np.where(lp_x > -np.inf, lp_x + log_det, -np.inf)
        if self._cache is not None:
            for row in range(len(u)):
                key = u[row].tobytes()
                if key not in self._cache:
                    self._cache[key] = (x_pts[row].copy(), float(lp_x[row]), None)
        return lp_u

    def log_prob_and_grad(
        self, x: FloatArray, *, start: bool = False
    ) -> tuple[FloatArray, FloatArray]:
        u = x
        if not len(u):
            return np.zeros(0, dtype=np.float64), np.zeros((0, self._warp.ndim), dtype=np.float64)
        x_pts = self._warp.u_to_x(u)
        log_det = self._warp.log_det_jacobian(u)
        finite = np.isfinite(x_pts).all(axis=1) & np.isfinite(log_det)
        lp_x = np.full(len(u), -np.inf, dtype=np.float64)
        grad_x = np.zeros_like(x_pts)
        if finite.all():
            lp_x, grad_x = self._base.log_prob_and_grad(x_pts, start=start)
        elif finite.any():
            lp_x[finite], grad_x[finite] = self._base.log_prob_and_grad(x_pts[finite], start=start)
        self.n_log_prob = self._base.n_log_prob
        self.n_grad = self._base.n_grad
        self.n_grad_zeroed = self._base.n_grad_zeroed
        inside = lp_x > -np.inf
        with np.errstate(over="ignore", invalid="ignore"):
            lp_u: FloatArray = np.where(inside, lp_x + log_det, -np.inf)
        grad_u = np.zeros_like(u)
        if inside.all():
            grad_u = self._warp.grad_x_to_grad_u(x_pts, grad_x)
        elif inside.any():
            grad_u[inside] = self._warp.grad_x_to_grad_u(x_pts[inside], grad_x[inside])
        finite_g = np.isfinite(grad_u)
        if not finite_g.all():
            bad = ~finite_g.all(axis=1)
            if start:
                row = int(np.argmax(bad))
                raise ValueError(
                    f"pulled-back gradient is {grad_u[row].tolist()} at u = {u[row].tolist()}, "
                    "where the log-density is finite: chains cannot start there"
                )
            grad_u[bad] = 0.0
            self._base.n_grad_zeroed += int(bad.sum())
            self.n_grad_zeroed = self._base.n_grad_zeroed
        if self._cache is not None:
            for row in range(len(u)):
                self._cache[u[row].tobytes()] = (
                    x_pts[row].copy(),
                    float(lp_x[row]),
                    grad_x[row].copy(),
                )
        return lp_u, grad_u


def _copy_rows(dst: State, src: State, mask: npt.NDArray[np.bool_]) -> None:
    dst.x[mask] = src.x[mask]
    dst.log_prob[mask] = src.log_prob[mask]
    if dst.grad is not None and src.grad is not None:
        dst.grad[mask] = src.grad[mask]


def _stein_features(kernel: Any, x: FloatArray, grad: FloatArray) -> FloatArray:
    # The Stein terms of the constant and linear fields at points x with gradients grad
    # of log pi, on the scale of the kernel: (G, u G + 1) with G the gradient of the
    # log-density in u, u = T^{-1}(x) under a top-level Pullback and x otherwise (spec
    # R-OUT-CV). Not finite where the gradient on that scale is not.
    u = x
    if isinstance(kernel, Pullback):
        u = kernel.warp.x_to_u(x)
        grad = kernel.warp.grad_x_to_grad_u(x, grad)
    return np.hstack([grad, u * grad + 1.0])


def _bounds(name: str, values: npt.ArrayLike | None) -> FloatArray | None:
    # A vector of bounds of shape (d,), d >= 1, where infinities mean none; None as given.
    if values is None:
        return None
    array = real_array(name, values, "real numbers of shape (d,)", ndmin=1)
    if array.ndim != 1 or len(array) == 0:
        raise ValueError(f"{name} must have shape (d,) with d >= 1, not {array.shape}")
    if np.any(np.isnan(array)):
        raise ValueError(f"{name} must not hold NaN, not {array.tolist()}")
    return array


def _pulls_back(kernel: Kernel) -> bool:
    # Whether every component of kernel evaluates the log-density: a Gibbs component, even
    # in a mixture, would draw u from the conditionals of x.
    if isinstance(kernel, Mixture):
        return all(map(_pulls_back, kernel.kernels))
    if isinstance(kernel, Pullback):
        return _pulls_back(kernel.kernel)
    return kernel.needs_log_prob


def _points_and_gradients(
    x: npt.ArrayLike, grad_x: npt.ArrayLike, ndim: int
) -> tuple[FloatArray, FloatArray]:
    # Points and their gradients, of shape (n, ndim) each with one n.
    x_arr, g_arr = _points("x", x, ndim), _points("grad_x", grad_x, ndim)
    if len(x_arr) != len(g_arr):
        raise ValueError(
            f"x and grad_x must have the same number of rows, not {len(x_arr)} and {len(g_arr)}"
        )
    return x_arr, g_arr


def _points(name: str, values: npt.ArrayLike, ndim: int) -> FloatArray:
    # Fast path for float64 (n, d) arrays from kernels; full validation otherwise.
    if (
        isinstance(values, np.ndarray)
        and values.dtype == np.float64
        and values.ndim == 2
        and values.shape[1] == ndim
    ):
        return values
    array = real_array(name, values, f"real numbers of shape (n, {ndim})")
    if array.ndim != 2 or array.shape[1] != ndim:
        raise ValueError(f"{name} must have shape (n, {ndim}), not {array.shape}")
    return array


def _square_matrix(name: str, values: npt.ArrayLike, ndim: int) -> FloatArray:
    array = real_array(name, values, f"real numbers of shape ({ndim}, {ndim})")
    if array.shape != (ndim, ndim):
        raise ValueError(f"{name} must have shape ({ndim}, {ndim}), not {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


def _candidate_drivers(scales: FloatArray) -> list[int]:
    # Probe every coordinate up to d = 16; above that, probe the 6 smallest and 6 largest
    # scale axes so narrow drivers (like banana's x_0) and wide drivers are both covered.
    d = len(scales)
    if d <= 16:
        return list(range(d))
    order = np.argsort(scales)
    return [int(i) for i in dict.fromkeys([*order[:6], *order[-6:]])]


def _resolve_shear_ndim(
    coeffs: Mapping[int, Mapping[int, tuple[float, float]]],
    shifts: npt.ArrayLike | None,
    ndim: int | None,
) -> int:
    dim = None if ndim is None else integer("ndim", ndim, minimum=1)
    if shifts is not None:
        length = len(vector("shifts", shifts))
        if dim is not None and dim != length:
            raise ValueError(f"shifts must have shape ({dim},), not ({length},)")
        return length
    if dim is not None:
        return dim
    indices: list[int] = []
    for raw_child, raw_parents in coeffs.items():
        indices.append(integer("coeffs key", raw_child, minimum=0))
        if not isinstance(raw_parents, Mapping):
            raise TypeError(
                f"coeffs[{raw_child}] must be a mapping, not {type(raw_parents).__name__}"
            )
        for raw_parent in raw_parents:
            indices.append(integer("parent index", raw_parent, minimum=0))
    if not indices:
        raise ValueError("ndim or shifts must be given when coeffs is empty")
    return max(indices) + 1
