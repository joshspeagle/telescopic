"""The warps of bounds, exponential scales and polynomial shears."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping

import numpy as np
import numpy.typing as npt
from scipy.special import expit, log_expit

from telescopic._types import FloatArray, integer, real, real_array, vector
from telescopic.warps._base import Warp, _points, _points_and_gradients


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
