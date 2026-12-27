"""Composable diffeomorphic warps, geometry detectors, and pullback coupled kernels."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from typing import Any, cast

import numpy as np
import numpy.typing as npt
from scipy.special import erfcx, expit, log_expit, log_ndtr, logsumexp, ndtri, ndtri_exp

from telescopic._random import Draws, root_seed
from telescopic._types import (
    BoolArray,
    FloatArray,
    IndexArray,
    Seed,
    instance,
    integer,
    real,
    real_array,
    vector,
)
from telescopic.initial import as_initial, draw
from telescopic.kernels.base import Kernel, State, evaluate
from telescopic.kernels.mixture import Mixture
from telescopic.target import Target
from telescopic.tuning import PilotRun, TuningReport
from telescopic.warnings import ConvergenceWarning, warn

__all__ = [
    "BoxWarp",
    "ExponentialScaleWarp",
    "GaussianBlockWarp",
    "PolynomialShearWarp",
    "Pullback",
    "Warp",
    "detect_exponential_warp",
    "detect_gaussian_block_warp",
    "detect_polynomial_shear",
]

# Grid multipliers in coordinate standard deviations used to probe quadratic curvature, the
# step along a child that differences its own curvature there, and the largest ratio of that
# curvature between two probes of one driver.
_SHEAR_GRID = np.array([-1.8, -1.0, -0.4, 0.4, 1.0, 1.8], dtype=np.float64)
_SHEAR_STEP = 1e-4
_SHEAR_VARIATION = 1.25
# The parents of each child, the strongest, whose curvature is tested; two can enter.
_SHEAR_PARENTS = 8

# The Gaussian block warp (#261, #268). A driver tail is Gaussian when |b| / sqrt(c) is at
# most _TAIL_Z, exponential otherwise; the mass of a cell is integrated by Gauss-Legendre.
_TAIL_Z = 100.0
_LEGENDRE_NODES, _LEGENDRE_WEIGHTS = np.polynomial.legendre.leggauss(8)
_LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)
# Its detector: the tests of quadratic dependence, of a joint block and of the accuracy
# of a node, ||A - A^T|| / lambda_min(sym A); a side of the driver's grid ends 30 nats below
# the maximum of the log marginal, extended in steps of about 2 nats, at most 60 nodes a time;
# the refinement checks the cells within 20 nats of the maximum to a whitened tolerance of
# 1e-2, down to widths of s_D / 2^8; at most 1 coordinate is removed from a block; the
# spike check draws 64 points at 7 values of u_D per side, and a spike is 1 nat; the first
# nodes past a side's end fall steadily when no cell falls less than 0.99 times as fast as
# the one inside it, and are left out; a node whose log marginal cancels to an error of
# more than 1e-3 nats is computed again.
_QUADRATIC_TOL = 1e-6
_HESSIAN_TOL = 1e-6
# The most numbers in one batch of the Hessian test, 32 MB; the most of the driver's mass,
# by the fitted marginal, beyond the refined cells of the grid on either side.
_BATCH_NUMBERS = 2**22
_UNVERIFIED_MASS = 1e-6
_ACCURACY_TOL = 1e-6
# The driver's probabilities at which the detector reports its grid's marginal.
_MARGINAL_P = np.array([0.05, 0.25, 0.5])
_DROP_NATS = 30.0
_STEADY = 0.99
_CANCEL_TOL = 1e-3
_STEP_NATS = 2.0
_EXTENSION_NODES = int(4 * _DROP_NATS / _STEP_NATS)
_ZONE_NATS = 20.0
_REFINE_TOL = 1e-2
_REFINE_HALVINGS = 8
_SPIKE_VALUES = 7
_SPIKE_DRAWS = 64
_SPIKE_NATS = 1.0
_SPIKE_PAST = 3.0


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

    def _forward(self, u: FloatArray) -> tuple[FloatArray, FloatArray, _Pull]:
        # x = T(u), log|det J_T(u)| and pull(grad_x, rows), the pulled-back gradient at
        # the given rows of x: what Pullback needs at proposals, which a warp may compute
        # together.
        x = self.u_to_x(u)

        def pull(grad_x: FloatArray, rows: Any = slice(None)) -> FloatArray:
            return self.grad_x_to_grad_u(x[rows], grad_x)

        return x, self.log_det_jacobian(u), pull

    def _inverse(
        self, x: FloatArray, grad_x: FloatArray | None = None
    ) -> tuple[FloatArray, FloatArray, FloatArray | None]:
        # u = T^-1(x), log|det J_T(u)| and, given grad_x, the pulled-back gradient: what
        # Pullback needs at states.
        u = self.x_to_u(x)
        grad_u = None if grad_x is None else self.grad_x_to_grad_u(x, grad_x)
        return u, self.log_det_jacobian(u), grad_u


_Pull = Callable[..., FloatArray]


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


class GaussianBlockWarp(Warp):
    r"""Conditionally Gaussian block warp: a block of coordinates standardized by its conditional mode and precision given one driver.

    The block :math:`R` is every coordinate other than the driver :math:`D`, in a given
    order. Given :math:`x_D = v`, the block is Gaussian with mode :math:`m(v)` and
    precision :math:`L(v) L(v)^\top = -\nabla^2_{RR} \log \pi(x_R, v)`, :math:`L(v)` lower
    triangular in that order, and :math:`x_D` has the marginal density
    :math:`p_D(v) \propto e^{\ell(v)}`. The warp standardizes both:

    .. math::

        x_D = G(u_D), \qquad x_R = m(x_D) + L(x_D)^{-\top} u_R,

    where :math:`G = F^{-1} \circ \Phi` is the quantile transform of the driver, with
    :math:`F` the distribution function of :math:`p_D` and :math:`\Phi` the standard
    normal one, so that the pulled-back density is :math:`\mathcal N(0, I)` when the fit
    is exact. The Jacobian is block triangular:

    .. math::

        \log \lvert \det J_T(u) \rvert = \log G'(u_D) - \sum_{i \in R} \log L_{ii}(x_D),

    and, with :math:`a = L^{-1} \nabla_R \log \pi` and :math:`w = x_R - m(v)`, the
    pulled-back score is

    .. math::

        \nabla_{u_R} \log \tilde\pi = a, \qquad
        \partial_{u_D} \log \tilde\pi = G'(u_D) \Big(\partial_D \log \pi
        + \nabla_R \log \pi^\top m'(v) - a^\top L'(v)^\top w
        - \sum_{i \in R} (\log L_{ii})'(v)\Big) + (\log G')'(u_D).

    The fields are interpolated between the nodes :math:`v_k` by cubic splines of
    :math:`m`, :math:`\log L_{ii}`, :math:`L_{ij} / L_{ii}` (:math:`i > j`) and
    :math:`\ell`, and all but :math:`\ell` are continued linearly past the end nodes. The
    ratios to the diagonal have no units, and since row :math:`i` of :math:`L` then scales
    with :math:`L_{ii}`, the spread of :math:`x_i` past an end node is :math:`1 / L_{ii}`
    times a polynomial in the distance. An entry
    :math:`L_{ij}` that is zero at every node is zero everywhere, and is neither stored
    nor used, so a sparse factor costs in proportion to its entries. :math:`F` comes
    from the spline of :math:`\ell`, integrated by 8-point Gauss-Legendre quadrature per
    cell. Between the knots :math:`(u_k, v_k)`, :math:`u_k = \Phi^{-1}(F(v_k))`, :math:`G` is
    the monotone rational-quadratic spline of Gregory & Delbourgo (1982) with the slopes
    :math:`G'(u_k) = \varphi(u_k) / p_D(v_k)`, which has a closed-form inverse. Past an end
    node, :math:`\ell` continues as :math:`\ell_0 + b t - \tfrac{c}{2} t^2` in the distance
    :math:`t` past it, with :math:`b` the spline's end slope and :math:`c` minus twice the
    second divided difference of :math:`\ell` at the three end nodes: a Gaussian tail when
    :math:`c > 0` and :math:`b / \sqrt c \le 100`, an exponential one (:math:`c = 0`)
    otherwise, each inverted in closed form.

    In exact arithmetic, any node values give a bijection of :math:`\mathbb R^d` with
    this exact log determinant and score, so the pullback is exact whatever the fit and a
    poor fit changes only how fast the chains meet. In floating point, fields
    extrapolated far past the end nodes can make the pulled-back density round to a wall
    the chains do not cross, which cuts off the mass beyond it. With the exact conditional modes,
    factors and marginal of a conditionally Gaussian target, the pullback is
    :math:`\mathcal N(0, I)` to within the interpolation error.

    Parameters
    ----------
    driver : int
        Index :math:`D \in \{0, \dots, d - 1\}` of the driver, :math:`d = r + 1`.
    nodes : array_like, shape (N,)
        Strictly increasing finite values :math:`v_k` of :math:`x_D`, :math:`N \ge 3`.
    modes : array_like, shape (N, r)
        The conditional modes :math:`m(v_k)` of :math:`x_R`, in the order of ``block``.
    factors : array_like, shape (N, r, r)
        Lower Cholesky factors :math:`L(v_k)` of the conditional precisions, in the order
        of ``block``, with positive diagonals and zeros above them.
    log_marginal : array_like, shape (N,)
        :math:`\ell(v_k) = \log p_D(v_k)` up to a constant; increasing at the first node
        and decreasing at the last, as the spline's end slopes, since the tails need it.
    block : array_like of int, shape (r,), optional
        The coordinates of :math:`R`, in the order of the rows of ``modes`` and
        ``factors``: every coordinate other than ``driver``, once; by default, in
        increasing order. An order that eliminates the coordinates of a sparse precision
        with little fill keeps its factors sparse.

    Attributes
    ----------
    driver : int
    block : ndarray, shape (r,)
        The coordinates of :math:`R`, in the order of the factors.
    nodes : ndarray, shape (N,)

    Raises
    ------
    TypeError
        If an argument is not real numbers, or ``driver`` or ``block`` is not integers.
    ValueError
        If ``driver`` is outside :math:`[0, d)`; if ``block`` is not every other
        coordinate once; if ``nodes`` are not finite, not strictly increasing or fewer
        than 3; if the shapes are not :math:`(N, r)`,
        :math:`(N, r, r)` and :math:`(N,)`; if ``modes`` are not finite; if ``factors``
        are not finite, not lower triangular or have a diagonal entry
        :math:`\le 0`; if ``log_marginal`` is not finite or its end slopes do not point
        inward; or if it gives a cell between two nodes too little mass for
        :math:`u_k` to increase in floating point.

    Notes
    -----
    Cost: with :math:`s` the number of entries of :math:`L` below the diagonal that are not
    zero at every node, the warp stores :math:`c = 1 + 2r + s` interpolated columns, or
    :math:`c = 1 + r + r^2` when :math:`3 s > r (r - 1)`, for which it stores :math:`L`
    whole and runs dense substitutions, the faster there. Per point, each of
    :meth:`u_to_x` with its gradient and :meth:`x_to_u` with its gradient reads
    :math:`4 c` coefficients and takes about :math:`25 c` flops; the coefficients take
    :math:`32 N c` bytes.

    Examples
    --------
    A funnel, :math:`x_0 \sim \mathcal N(0, 9)` and :math:`x_j \mid x_0 \sim \mathcal N(0,
    e^{x_0})`, has the mode 0, the factor :math:`e^{-x_0/2} I` and the log marginal
    :math:`-x_0^2/18` given :math:`x_0`; from these at the nodes, the warp maps
    :math:`u_0` to :math:`3 u_0`:

    >>> import numpy as np
    >>> from telescopic.warps import GaussianBlockWarp
    >>> v = np.linspace(-15.0, 15.0, 61)
    >>> factors = np.exp(-v / 2)[:, None, None] * np.eye(2)
    >>> warp = GaussianBlockWarp(0, v, np.zeros((61, 2)), factors, -v**2 / 18)
    >>> u = np.array([[1.0, 0.5, -0.5], [-2.0, 0.3, 0.1]])
    >>> bool(np.allclose(warp.x_to_u(warp.u_to_x(u)), u))
    True
    >>> bool(np.allclose(warp.u_to_x(u)[:, 0], 3 * u[:, 0], atol=1e-4))
    True
    """

    def __init__(
        self,
        driver: int,
        nodes: npt.ArrayLike,
        modes: npt.ArrayLike,
        factors: npt.ArrayLike,
        log_marginal: npt.ArrayLike,
        block: npt.ArrayLike | None = None,
    ) -> None:
        v = vector("nodes", nodes)
        if len(v) < 3 or not np.all(np.diff(v) > 0):
            raise ValueError(
                f"nodes must be at least 3 strictly increasing values, not {v.tolist()}"
            )
        n = len(v)
        mode_arr = real_array("modes", modes, "real numbers of shape (N, r)")
        if mode_arr.ndim != 2 or mode_arr.shape[0] != n or mode_arr.shape[1] == 0:
            raise ValueError(f"modes must have shape ({n}, r) with r >= 1, not {mode_arr.shape}")
        if not np.all(np.isfinite(mode_arr)):
            raise ValueError("modes must be finite")
        r = mode_arr.shape[1]
        factor_arr = real_array("factors", factors, f"real numbers of shape ({n}, {r}, {r})")
        if factor_arr.shape != (n, r, r):
            raise ValueError(f"factors must have shape ({n}, {r}, {r}), not {factor_arr.shape}")
        if not np.all(np.isfinite(factor_arr)):
            raise ValueError("factors must be finite")
        if np.any(np.triu(factor_arr, 1)):
            raise ValueError("factors must be lower triangular, with zeros above the diagonal")
        diagonal = np.diagonal(factor_arr, axis1=1, axis2=2)
        if not np.all(diagonal > 0):
            node, i = np.argwhere(~(diagonal > 0))[0]
            raise ValueError(
                f"factors must have a positive diagonal, not factors[{node}, {i}, {i}] = "
                f"{diagonal[node, i]}"
            )
        ell = vector("log_marginal", log_marginal, n)
        d = r + 1
        drv = integer("driver", driver, minimum=0)
        if drv >= d:
            raise ValueError(f"driver must be in [0, {d}), not {drv}")
        others = np.delete(np.arange(d), drv)
        order = others if block is None else real_array("block", block, "integers", dtype=None)
        if order.shape == (r,) and order.dtype.kind == "f":
            raise TypeError(f"block must be integers, not {order.dtype}")
        if order.shape != (r,) or not np.array_equal(np.sort(order), others):
            raise ValueError(
                f"block must be every coordinate other than driver {drv} once, "
                f"{others.tolist()} in any order, not {order.tolist()}"
            )
        self.driver = drv
        self.block = order.astype(np.intp)
        self.nodes = v
        self._modes, self._factors, self._log_marginal = mode_arr, factor_arr, ell
        self._build()

    def _build(self) -> None:
        from scipy.interpolate import CubicSpline  # it imports scipy.optimize, which is slow

        v, ell = self.nodes, self._log_marginal
        n, r = len(v), len(self.block)
        marginal = CubicSpline(v, ell)
        b_left, b_right = marginal(v[[0, -1]], 1) * [1.0, -1.0]
        if not (b_left > 0 and b_right > 0):
            raise ValueError(
                "log_marginal must increase at the first node and decrease at the last, as "
                f"the tails need, but its spline's end slopes are {b_left} and {-b_right}"
            )
        # The log mass of each cell, then the log distribution and survival functions at
        # the nodes, so that u_k keeps its precision in both tails.
        half = 0.5 * np.diff(v)
        points = (v[:-1] + half)[:, None] + half[:, None] * _LEGENDRE_NODES
        log_cells = logsumexp(marginal(points), axis=1, b=_LEGENDRE_WEIGHTS) + np.log(half)
        left = _Tail(v[0], 1.0, ell[0], b_left, -2 * _second_difference(v[:3], ell[:3]))
        right = _Tail(v[-1], -1.0, ell[-1], b_right, -2 * _second_difference(v[-3:], ell[-3:]))
        log_cdf = np.logaddexp.accumulate(np.concatenate([[left.log_mass], log_cells]))
        log_sf = np.logaddexp.accumulate(np.concatenate([[right.log_mass], log_cells[::-1]]))
        log_total = np.logaddexp(log_cdf[-1], right.log_mass)
        log_cdf, log_sf = log_cdf - log_total, log_sf[::-1] - log_total
        u = np.where(log_cdf < -math.log(2), ndtri_exp(log_cdf), -ndtri_exp(log_sf))
        if not np.all(np.diff(u) > 0):
            k = int(np.argmin(np.diff(u) > 0))
            raise ValueError(
                f"log_marginal gives the cell between nodes {k} and {k + 1} too little mass "
                "for the driver's quantiles to increase in floating point: remove a node"
            )
        left.normalize(log_total)
        right.normalize(log_total)
        self._tails = (left, right)
        self._u = u
        self._slope = np.exp(-0.5 * u**2 - _LOG_SQRT_2PI - ell + log_total)
        self._width, self._height = np.diff(u), np.diff(v)
        self._secant = self._height / self._width
        # The fields: per cell, cubic coefficients in v - origin, highest power first;
        # cell 0 and cell N are the linear continuations past the end nodes.
        self._pattern = _Pattern(r, *_entries(self._factors))
        columns = _field_columns(self._modes, self._factors, self._pattern)
        spline = CubicSpline(v, columns, axis=0)
        ends = spline(v[[0, -1]], 1)
        coef = np.zeros((n + 1, 4, columns.shape[1]))
        coef[1:n] = spline.c.transpose(1, 0, 2)
        coef[0, 2], coef[0, 3] = ends[0], columns[0]
        coef[n, 2], coef[n, 3] = ends[1], columns[-1]
        self._coef = coef
        self._origin = np.concatenate([v[:1], v])

    @property
    def ndim(self) -> int:
        return len(self.block) + 1

    def u_to_x(self, u: npt.ArrayLike) -> FloatArray:
        return self._forward(_points("u", u, self.ndim))[0]

    def x_to_u(self, x: npt.ArrayLike) -> FloatArray:
        return self._inverse(_points("x", x, self.ndim))[0]

    def log_det_jacobian(self, u: npt.ArrayLike) -> FloatArray:
        return self._forward(_points("u", u, self.ndim))[1]

    def grad_x_to_grad_u(self, x: npt.ArrayLike, grad_x: npt.ArrayLike) -> FloatArray:
        grad_u = self._inverse(*_points_and_gradients(x, grad_x, self.ndim))[2]
        return cast(FloatArray, grad_u)

    def _forward(self, u: FloatArray) -> tuple[FloatArray, FloatArray, _Pull]:
        # Far in a tail, x or log|J| is not finite, which the pullback reads as density 0.
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            v, log_g, dlog_g = self._driver_forward(u[:, self.driver])
            fields = self._fields(v)
            x = np.empty_like(u)
            x[:, self.driver] = v
            x[:, self.block] = fields[2] + self._pattern.solve_upper(fields[4], u[:, self.block])

        def pull(grad_x: FloatArray, rows: Any = slice(None)) -> FloatArray:
            return self._pull(
                x[rows], grad_x, log_g[rows], dlog_g[rows], *(f[rows] for f in fields[1:])
            )

        return x, log_g - fields[0], pull

    def _inverse(
        self, x: FloatArray, grad_x: FloatArray | None = None
    ) -> tuple[FloatArray, FloatArray, FloatArray | None]:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            v = x[:, self.driver]
            u_d, log_g, dlog_g = self._driver_inverse(v)
            fields = self._fields(v)
            u = np.empty_like(x)
            u[:, self.driver] = u_d
            u[:, self.block] = self._pattern.times_upper(fields[4], x[:, self.block] - fields[2])
            grad_u = None if grad_x is None else self._pull(x, grad_x, log_g, dlog_g, *fields[1:])
        return u, log_g - fields[0], grad_u

    def _fields(self, v: FloatArray) -> tuple[FloatArray, ...]:
        # sum_i log L_ii, its derivative, m, m', and L and L' at v, in the layout of
        # self._pattern: one gather of the cells' coefficients and one batched product
        # with the power basis of values and derivatives.
        cell = np.searchsorted(self.nodes, v, side="right")
        t = v - self._origin[cell]
        basis = np.zeros((len(v), 2, 4))
        basis[:, 0, 2] = t
        basis[:, 0, 1] = t * t
        basis[:, 0, 0] = basis[:, 0, 1] * t
        basis[:, 0, 3] = 1.0
        basis[:, 1, 0] = 3 * basis[:, 0, 1]
        basis[:, 1, 1] = 2 * t
        basis[:, 1, 2] = 1.0
        values = np.matmul(basis, self._coef[cell])
        r = len(self.block)
        factor, dfactor = values[:, 0, 1 + r :], values[:, 1, 1 + r :]
        # From log L_ii and U_ij = L_ij / L_ii: L_ij = L_ii U_ij, U_ii = 1, and
        # L'_ij = L_ii (U'_ij + (log L_ii)' U_ij).
        i, row = self._pattern.diagonal, self._pattern.rows
        scale, dlog = np.exp(factor[:, i])[:, row], dfactor[:, i][:, row]
        factor[:, i], dfactor[:, i] = 1.0, 0.0
        dfactor += dlog * factor
        dfactor *= scale
        factor *= scale
        if self._pattern.dense:
            factor, dfactor = factor.reshape(-1, r, r), dfactor.reshape(-1, r, r)
        return (
            values[:, 0, 0],
            values[:, 1, 0],
            values[:, 0, 1 : 1 + r],
            values[:, 1, 1 : 1 + r],
            factor,
            dfactor,
        )

    def _pull(
        self,
        x: FloatArray,
        grad_x: FloatArray,
        log_g: FloatArray,
        dlog_g: FloatArray,
        dlog_det_l: FloatArray,
        mode: FloatArray,
        dmode: FloatArray,
        factor: FloatArray,
        dfactor: FloatArray,
    ) -> FloatArray:
        # The score in u from the fields at x_D (the class docstring's equation).
        g_block = grad_x[:, self.block]
        a = self._pattern.solve_lower(factor, g_block)
        w = x[:, self.block] - mode
        bend = _dot(a, self._pattern.times_upper(dfactor, w))  # w^T L' a
        grad_u = np.empty_like(grad_x)
        grad_u[:, self.block] = a
        grad_u[:, self.driver] = (
            np.exp(log_g)
            * (grad_x[:, self.driver] + (g_block * dmode).sum(axis=1) - bend - dlog_det_l)
            + dlog_g
        )
        return grad_u

    def _driver_forward(self, u: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        # v = G(u), log G'(u) and (log G')'(u): the rational-quadratic spline in its bin,
        # the tails past the end knots.
        k = np.searchsorted(self._u, u, side="right")
        b = np.clip(k - 1, 0, len(self._width) - 1)
        xi = (u - self._u[b]) / self._width[b]
        log_g, dlog_g, denominator = self._rational(b, xi)
        s, d0 = self._secant[b], self._slope[b]
        v = self.nodes[b] + self._height[b] * (s * xi * xi + d0 * xi * (1 - xi)) / denominator
        for tail, past in zip(self._tails, (k == 0, k == len(self._u)), strict=True):
            if past.any():
                v[past], log_g[past], dlog_g[past] = tail.forward(u[past])
        return v, log_g, dlog_g

    def _driver_inverse(self, v: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        # u = G^-1(v), log G'(u) and (log G')'(u); in a bin, xi is the root in [0, 1] of
        # the quadratic of Durkan et al. (2019, eq. 29), in whichever of its two forms
        # adds rather than cancels for the sign of qb; a discriminant that rounding
        # makes negative is zero.
        k = np.searchsorted(self.nodes, v, side="right")
        b = np.clip(k - 1, 0, len(self._width) - 1)
        s, d0, d1, h = self._secant[b], self._slope[b], self._slope[b + 1], self._height[b]
        y = v - self.nodes[b]
        qb = h * d0 - y * (d1 + d0 - 2 * s)
        qa = h * s - qb
        qc = -s * y
        root = np.sqrt(np.maximum(qb * qb - 4 * qa * qc, 0.0))
        xi = np.where(qb >= 0, 2 * qc / (-qb - root), (-qb + root) / (2 * qa))
        log_g, dlog_g, _ = self._rational(b, xi)
        u = self._u[b] + xi * self._width[b]
        for tail, past in zip(self._tails, (k == 0, k == len(self._u)), strict=True):
            if past.any():
                u[past], log_g[past], dlog_g[past] = tail.inverse(v[past])
        return u, log_g, dlog_g

    def _rational(
        self, b: IndexArray, xi: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        # log G', (log G')' and the denominator of G in bin b at xi (Durkan et al. 2019,
        # eqs. 4 to 6).
        s, d0, d1 = self._secant[b], self._slope[b], self._slope[b + 1]
        e = d1 + d0 - 2 * s
        both = xi * (1 - xi)
        denominator = s + e * both
        numerator = d1 * xi * xi + 2 * s * both + d0 * (1 - xi) ** 2
        log_g = 2 * np.log(s) + np.log(numerator) - 2 * np.log(denominator)
        slope = 2 * d1 * xi + 2 * s * (1 - 2 * xi) - 2 * d0 * (1 - xi)
        dlog_g = (slope / numerator - 2 * e * (1 - 2 * xi) / denominator) / self._width[b]
        return log_g, dlog_g, denominator

    def __reduce__(self) -> tuple[type, tuple[Any, ...]]:
        # A pickle holds the node values; the coefficients are rebuilt on load.
        return (
            GaussianBlockWarp,
            (self.driver, self.nodes, self._modes, self._factors, self._log_marginal, self.block),
        )

    def __repr__(self) -> str:
        return (
            f"GaussianBlockWarp(driver={self.driver}, ndim={self.ndim}, nodes={len(self.nodes)})"
        )


class _Tail:
    # The driver past an end node: at the distance t <= 0 outward of it (t = v - v_0 on
    # the left, v_N - v on the right, sign +1 and -1), log p_D = l0 + b t - c t^2 / 2 with
    # b > 0; Gaussian when c > 0 and b / sqrt(c) <= _TAIL_Z, exponential (c = 0)
    # otherwise. The mirrored u, sign * u, has Phi(sign * u) = F(t), the mass beyond t.
    def __init__(self, end: float, sign: float, l0: float, b: float, c: float) -> None:
        self.end, self.sign, self.l0, self.b = end, sign, l0, b
        self.c = c if c > 0 and b / math.sqrt(c) <= _TAIL_Z else 0.0
        self.log_mass = l0 + float(self._log_excess(np.zeros(1))[0])

    def normalize(self, log_total: float) -> None:
        self.l0 -= log_total
        self.log_mass -= log_total

    def _log_excess(self, t: FloatArray) -> FloatArray:
        # log of the integral of exp(b s - c s^2 / 2) over s < t, minus b t - c t^2 / 2;
        # erfcx keeps it free of cancellation for any c.
        if self.c == 0.0:
            return np.full_like(t, -math.log(self.b))
        root = math.sqrt(2 * self.c)
        return 0.5 * math.log(math.pi / (2 * self.c)) + np.log(erfcx((self.b - self.c * t) / root))

    def forward(self, u: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        mirrored = self.sign * u
        log_phi = log_ndtr(mirrored)
        if self.c == 0.0:
            t = (log_phi - self.l0 + math.log(self.b)) / self.b
        else:
            z = self.b / math.sqrt(self.c)
            level = log_phi - self.l0 + 0.5 * math.log(self.c / (2 * math.pi)) - 0.5 * z * z
            t = (ndtri_exp(level) + z) / math.sqrt(self.c)
        return (self.end + self.sign * t, *self._slopes(mirrored, t))

    def inverse(self, v: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        t = self.sign * (v - self.end)
        mirrored = ndtri_exp(self.l0 + self.b * t - 0.5 * self.c * t * t + self._log_excess(t))
        return (self.sign * mirrored, *self._slopes(mirrored, t))

    def _slopes(self, mirrored: FloatArray, t: FloatArray) -> tuple[FloatArray, FloatArray]:
        # log G' = log phi(u) - log p_D(v) and its derivative in u, -u - G' dl/dv.
        log_g = -0.5 * mirrored**2 - _LOG_SQRT_2PI - (self.l0 + self.b * t - 0.5 * self.c * t * t)
        return log_g, self.sign * (-mirrored - np.exp(log_g) * (self.b - self.c * t))


def _second_difference(v: FloatArray, values: FloatArray) -> float:
    # The second divided difference of values at three points v.
    first = np.diff(values) / np.diff(v)
    return float((first[1] - first[0]) / (v[2] - v[0]))


def _entries(factors: FloatArray) -> tuple[IndexArray, IndexArray]:
    # The rows and columns of the entries below the diagonal that are not zero at every
    # node, sorted by column.
    cols, rows = np.nonzero(np.triu(np.any(factors != 0, axis=0).T, 1))
    return rows, cols


def _field_columns(modes: FloatArray, factors: FloatArray, pattern: _Pattern) -> FloatArray:
    # The interpolated columns at the nodes: sum_i log L_ii, m, and in the layout of pattern
    # L_ij / L_ii below the diagonal of L and log L_ii on it.
    diagonal = np.diagonal(factors, axis1=1, axis2=2)
    log_diagonal = np.log(diagonal)
    entries = (factors / diagonal[:, :, None])[:, pattern.rows, pattern.cols]
    entries[:, pattern.diagonal] = log_diagonal
    return np.hstack([log_diagonal.sum(axis=1, keepdims=True), modes, entries])


class _Pattern:
    # The entries (rows, cols) of a lower triangular L below its diagonal, sorted by
    # column, and the products and substitutions with L at a batch of points. A sparse L
    # comes as its diagonal then those entries, (n, r + s); a dense one whole, (n, r, r).
    # A sparse substitution solves its unknowns in levels, each the unknowns whose inputs
    # are known, at once: two levels for an arrow whose hub is last. A dense one, whose r
    # levels would each gather, goes row by row on slices; past two thirds of the entries
    # (s > r (r - 1) / 3) it is the faster, about where the two cross at r = 9 to 63. The
    # products of each unknown are summed along an axis of their own, or in a fixed order,
    # so that a row's bits do not depend on the batch, as einsum's do for a batch of one.
    def __init__(self, r: int, rows: IndexArray, cols: IndexArray) -> None:
        self.r = r
        self.dense = 3 * len(rows) > r * (r - 1)
        # The columns of L's diagonal in its layout, and the row and column in L of each.
        self.diagonal = np.arange(r) * (r + 1) if self.dense else slice(0, r)
        i = np.arange(r)
        self.rows = np.repeat(i, r) if self.dense else np.concatenate([i, rows])
        self.cols = np.tile(i, r) if self.dense else np.concatenate([i, cols])
        self._lower = _levels(r, rows, cols, range(r))
        self._upper = _levels(r, cols, rows, range(r - 1, -1, -1))
        # L^T w by the k-th entries of the columns that have them, k = 0, 1, ...: the
        # columns, the entries' columns in the layout, and their rows.
        counts = np.bincount(cols, minlength=r)
        first = np.cumsum(counts) - counts
        self._ranks = [
            (np.flatnonzero(counts > k), r + first[counts > k] + k, rows[first[counts > k] + k])
            for k in range(counts.max(initial=0))
        ]

    def solve_lower(self, factor: FloatArray, b: FloatArray) -> FloatArray:
        # L^-1 b, by forward substitution.
        if not self.dense:
            return self._solve(self._lower, factor, b)
        out = np.empty_like(b)
        for i in range(self.r):
            out[:, i] = (b[:, i] - (factor[:, i, :i] * out[:, :i]).sum(axis=1)) / factor[:, i, i]
        return out

    def solve_upper(self, factor: FloatArray, b: FloatArray) -> FloatArray:
        # L^-T b, by back substitution, on a contiguous copy of L^T.
        if not self.dense:
            return self._solve(self._upper, factor, b)
        upper = np.ascontiguousarray(factor.transpose(0, 2, 1))
        out = np.empty_like(b)
        for i in range(self.r - 1, -1, -1):
            out[:, i] = (b[:, i] - (upper[:, i, i + 1 :] * out[:, i + 1 :]).sum(axis=1)) / upper[
                :, i, i
            ]
        return out

    def times_upper(self, factor: FloatArray, w: FloatArray) -> FloatArray:
        # L^T w.
        if self.dense:
            product: FloatArray = np.matmul(w[:, None, :], factor)
            return product[:, 0]
        out = factor[:, : self.r] * w
        for held, entry, row in self._ranks:
            out[:, held] += factor[:, entry] * w[:, row]
        return out

    def _solve(
        self,
        levels: list[tuple[IndexArray, IndexArray, IndexArray]],
        factor: FloatArray,
        b: FloatArray,
    ) -> FloatArray:
        # The entries with a zero column appended, which the padding of the gathers reads.
        padded = np.concatenate([factor[:, self.r :], np.zeros((len(factor), 1))], axis=1)
        out = np.zeros((len(b), self.r + 1))
        for unknown, entry, source in levels:
            # A level whose unknowns need one entry each has no sum to take.
            known = (
                padded[:, entry] * out[:, source]
                if entry.ndim == 1
                else _dot(padded[:, entry], out[:, source])
            )
            out[:, unknown] = (b[:, unknown] - known) / factor[:, unknown]
        return out[:, : self.r]


def _dot(a: FloatArray, b: FloatArray) -> FloatArray:
    # The sums of a * b along the last axis, of a product in C order: the sums of a
    # gather's product in its own order depend on the batch.
    return np.multiply(a, b, order="C").sum(axis=-1)


def _levels(
    r: int, unknowns: IndexArray, inputs: IndexArray, order: range
) -> list[tuple[IndexArray, IndexArray, IndexArray]]:
    # The levels of a substitution in which entry k makes unknown unknowns[k] need
    # inputs[k], with order listing the unknowns each after its inputs: per level, its
    # unknowns, and for each the entries it needs and their inputs, padded to a common
    # width with the indices of the zero columns of _Pattern._solve, past the last entry
    # and r; a level of width one comes as vectors.
    level = np.zeros(r, dtype=np.intp)
    for i in order:
        needed = inputs[unknowns == i]
        level[i] = level[needed].max() + 1 if len(needed) else 0
    out = []
    for k in range(level.max() + 1):
        unknown = np.flatnonzero(level == k)
        entries = [np.flatnonzero(unknowns == i) for i in unknown]
        width = max(len(e) for e in entries)
        entry = np.full((len(unknown), width), len(unknowns), dtype=np.intp)
        source = np.full((len(unknown), width), r, dtype=np.intp)
        for row, e in enumerate(entries):
            entry[row, : len(e)] = e
            source[row, : len(e)] = inputs[e]
        out.append(
            (unknown, entry[:, 0], source[:, 0]) if width == 1 else (unknown, entry, source)
        )
    return out


def detect_exponential_warp(
    target: Target,
    points: npt.ArrayLike,
    *,
    delta: float = 1e-4,
    min_gamma: float = 0.15,
    max_gamma: float = 10.0,
    min_fraction: float = 0.4,
) -> ExponentialScaleWarp | None:
    r"""Detect an exponential-scale funnel geometry from batched gradient probes.

    An exponential scale coupling to a driver :math:`x_c` makes the conditional precision
    :math:`H_{jj} = -\partial^2 \log \pi / \partial x_j^2` at the conditional mode of
    :math:`x_j` satisfy :math:`\log H_{jj}(x_c) = \text{const} - 2 \gamma_j x_c`. The function
    looks for one in every coordinate :math:`c`, in coordinates standardized by the mean
    and the standard deviations of ``points``, so that its result does not depend on the
    units of the target's coordinates:

    1. From the mean of ``points``, 12 rounds of Newton steps, one coordinate at a time
       from the diagonal of the Hessian, lead to a point where the gradient vanishes, as
       at the conditional modes of the coordinates that a funnel scales. A step is at most
       one standard deviation long, half of that after each change of sign of its
       gradient, and stays within 8 standard deviations of the mean. For each candidate
       :math:`c`, the center is that point with :math:`x_c` back at its mean.
    2. A candidate is probed further when, at the point found,
       :math:`\lvert \gamma_j \rvert = \lvert \partial_c \log H_{jj} \rvert / 2`, from the
       second differences of the gradient along each :math:`x_j`, which give it for
       every :math:`c` at once, is at least half of ``min_gamma`` for a fraction
       ``min_fraction`` of the coordinates.
    3. :math:`H_{jj}` is computed at three slices :math:`x_c - \Delta_c`, :math:`x_c`
       and :math:`x_c + \Delta_c` through the center, with :math:`\Delta_c` 1.5 times the
       conditional standard deviation :math:`\sigma_c = H_{cc}^{-1/2}`, at most 8
       standard deviations of the points, and halved up to 4 times while a slice lies
       outside the support. The coupling to :math:`x_j` counts when the
       estimates of :math:`\gamma_j` from the two halves agree to 35% and their mean
       has :math:`\lvert \gamma_j \rvert \sigma_c` between ``min_gamma`` and ``max_gamma``.

    The candidate with the most couplings, and on a tie the strongest, is the driver. The
    detected warp only changes how fast a :class:`Pullback` kernel mixes, never what it
    samples, but it must be fixed before the run: ``points`` come from initial or pilot
    draws whose random numbers are independent of the run's.

    Parameters
    ----------
    target : Target
        Target with a gradient (``target.has_grad`` must be true).
    points : array_like, shape (n, d)
        Representative points (for example, initial or pilot draws) used to set the
        probe center and the scale of each coordinate; a coordinate in which they do not
        vary has scale 1.
    delta : float
        Finite-difference step used to probe conditional precision, in standard deviations
        of ``points``, in ``(0, inf)``; the second differences of step 2 use 10 times it.
    min_gamma : float
        Minimum of :math:`\lvert \gamma_j \rvert \sigma_c`, the change of the log scale of
        :math:`x_j` over one conditional standard deviation of the driver, counted as an
        active exponential scale coupling, in ``(0, max_gamma)``.
    max_gamma : float
        Maximum of :math:`\lvert \gamma_j \rvert \sigma_c` accepted, in
        ``(min_gamma, inf)``.
    min_fraction : float
        Minimum fraction of the :math:`d - 1` non-driver coordinates that must show
        consistent exponential scaling, in ``(0, 1]``; at least one must.

    Returns
    -------
    ExponentialScaleWarp or None
        The detected warp, or ``None`` if no consistent exponential scaling is found.

    Notes
    -----
    Cost: :math:`12 (d + 1) + 2d + 2d + 1` gradient evaluations for steps 1 and 2, in 14
    calls of the target, and :math:`3d` in one call for each candidate that step 2 keeps,
    again for each halving of :math:`\Delta_c`: none on a Gaussian and one on a funnel.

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

    mean, scale = pts.mean(axis=0), pts.std(axis=0)
    scale[scale == 0] = 1.0
    unit, diagonal = np.eye(d), np.arange(d)
    least = min_fraction * (d - 1)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        mode = _conditional_mode(target, mean, scale, delta)
        if mode is None:
            return None
        # Row c is the center of the candidate c, in standard deviations from the mean.
        centers = np.where(unit, 0.0, mode)
        lp, g = _scaled_gradients(target, mean, scale, np.stack([centers, centers + delta * unit]))
        curvature = (g[0] - g[1])[diagonal, diagonal] / delta
        spread = np.where(curvature > 0, 1 / np.sqrt(np.abs(curvature)), 1.0)
        spread = np.minimum(spread, _REACH / _SLICE)
        # d H_jj / d x_c is minus the second derivative of g_c along x_j.
        h = 10 * delta
        around = mode + h * np.concatenate([np.zeros((1, d)), unit, -unit])
        lp_j, g_j = _scaled_gradients(target, mean, scale, around)
        up, down = g_j[1:].reshape(2, d, d)
        curvature = (np.diag(down) - np.diag(up)) / (2 * h)
        gamma = (up - 2 * g_j[0] + down) / (2 * h**2 * curvature[:, None])
        gamma[(lp_j[1:].reshape(2, d) == -np.inf).any(axis=0)] = 0.0
        gamma[diagonal, diagonal] = 0.0
        strong = np.abs(gamma) * spread >= 0.5 * min_gamma
        candidates = np.flatnonzero((lp > -np.inf).all(axis=0) & (strong.sum(axis=0) >= least))

        best: ExponentialScaleWarp | None = None
        best_score = (0, 0.0)
        for c in candidates:
            others = np.delete(diagonal, c)
            # The slices (+, 0, -) along x_c, then each slice moved by delta along each
            # other x_j; closer together where one lies outside the support.
            moves = delta * np.concatenate([np.zeros((1, d)), unit[others]])
            step = _SLICE * spread[c]
            for _ in range(_SLICE_TRIES):
                slices = np.tile(centers[c], (3, 1))
                slices[:, c] = step * np.array([1.0, 0.0, -1.0])
                lp, g = _scaled_gradients(target, mean, scale, slices[:, None] + moves)
                if np.all(lp > -np.inf):
                    break
                step *= 0.5
            else:
                continue
            precisions = (g[:, 0, others] - g[:, 1 + np.arange(d - 1), others]) / delta
            halves = 0.5 * np.diff(np.log(precisions), axis=0) * spread[c] / step
            estimate = halves.mean(axis=0)
            size = np.abs(estimate)
            # Genuine exponential scaling has a constant log-precision slope across both
            # halves; a precision that is not positive gives NaN, which fails.
            found = (min_gamma <= size) & (size <= max_gamma)
            found &= np.abs(halves[0] - halves[1]) <= 0.35 * size
            score = (int(found.sum()), float(size[found].sum()))
            if score[0] < least or score <= best_score:
                continue
            active = others[found]
            gammas, shifts = np.zeros(d), np.zeros(d)
            gammas[active] = estimate[found] / (spread[c] * scale[c])
            # For a Gaussian conditional, x_j + g_j / H_jj is the conditional mean.
            center = centers[c, active] + g[1, 0, active] / precisions[1, found]
            shifts[active] = mean[active] + scale[active] * center
            shifts[c] = mean[c]
            best, best_score = ExponentialScaleWarp(int(c), gammas, shifts), score
    return best


# detect_exponential_warp: the rounds of its search for the conditional modes, how far its
# probes go from the mean of the points, in their standard deviations, the slices' distance
# in conditional standard deviations of the driver, and how often it is tried, halved each
# time. At 1.5, a precision linear in x_c, as along a banana, fails the agreement of the
# halves at any exponent of 0.15 or more.
_CENTER_ROUNDS = 12
_REACH = 8.0
_SLICE = 1.5
_SLICE_TRIES = 5


def _scaled_gradients(
    target: Target, center: FloatArray, scale: FloatArray, z: FloatArray
) -> tuple[FloatArray, FloatArray]:
    # The log density and its gradient in z at x = center + scale z, for z of shape (..., d).
    log_prob, grad = target.log_prob_and_grad(center + scale * z.reshape(-1, len(center)))
    return log_prob.reshape(z.shape[:-1]), (grad * scale).reshape(z.shape)


def _conditional_mode(
    target: Target, mean: FloatArray, scale: FloatArray, delta: float
) -> FloatArray | None:
    # Step 1 of detect_exponential_warp, in standard deviations from mean; None when mean is
    # outside the support. In a funnel the gradient of each scaled coordinate vanishes at one
    # value whatever the driver, so that the driver may move in the search. A step that
    # leaves the support is halved.
    d = len(mean)
    moves = delta * np.concatenate([np.zeros((1, d)), np.eye(d)])
    z, step = np.zeros(d), np.zeros(d)
    radius, last = np.ones(d), np.zeros(d)
    for _ in range(_CENTER_ROUNDS):
        lp, g = _scaled_gradients(target, mean, scale, z + step + moves)
        if not np.all(lp > -np.inf):
            if not step.any():
                return None
            step *= 0.5
            continue
        z = z + step
        curvature = (g[0] - np.diag(g[1:])) / delta
        radius[g[0] * last < 0] *= 0.5
        last = g[0]
        newton = np.where(curvature > 0, g[0] / curvature, np.sign(g[0]) * radius)
        step = np.clip(z + np.clip(newton, -radius, radius), -_REACH, _REACH) - z
    return z


def detect_gaussian_block_warp(
    target: Target, points: npt.ArrayLike, rng: Seed = None
) -> GaussianBlockWarp | None:
    r"""Detect a block of coordinates that is jointly Gaussian given one driver, and build its warp from gradient evaluations.

    The steps, each from gradient evaluations batched into one call of the target per
    step or round:

    1. The scales :math:`s_j` are the standard deviations of ``points``.
    2. A coordinate :math:`j` enters quadratically when, over the points,
       :math:`\max\lvert g_j(x + s_j e_j) - 2 g_j(x) + g_j(x - s_j e_j)\rvert
       \le 10^{-6} \max\lvert g_j(x + s_j e_j) - g_j(x - s_j e_j)\rvert`, with
       :math:`g = \nabla \log \pi`.
    3. At the mean of the points, :math:`-\nabla^2_{RR} \log \pi` of these coordinates
       times one Gaussian vector :math:`w` is differenced along each coordinate, and
       without a coordinate that changes it by more than :math:`10^{-6}` of its largest
       entry there is no driver. Otherwise :math:`-\nabla^2_{RR} \log \pi` itself is
       differenced along each coordinate; while moving one of them by its scale
       changes it by more than :math:`10^{-6}` of its largest entry and every coordinate
       is in the block, the one that changes it most leaves it, once. A coordinate outside the block that
       changes it is a driver. There must be one, :math:`D`, and no other coordinate
       outside :math:`R`.
    4. The nodes of the driver's grid. At a value :math:`v` of :math:`x_D`, from a
       neighboring node :math:`(m_p, L_p)`, the whitened difference at
       :math:`x = (m_p, v)` is

       .. math::

           A = -L_p^{-1} \big[\, g_R(x + L_p^{-\top} e_k) - g_R(x) \,\big]_k, \qquad
           L = L_p \operatorname{chol}(\operatorname{sym} A),

       with :math:`m = m_p + L^{-\top} L^{-1} g_R(x)` and
       :math:`\ell = \log \pi(x) + \tfrac12 \lVert L^{-1} g_R(x)\rVert^2 - \sum_i \log L_{ii}`,
       exact for a Gaussian block: :math:`r + 1` gradient evaluations per node. A node
       is accurate when :math:`\lVert A - A^\top\rVert_2 / \lambda_{\min}(\operatorname{sym}
       A) \le 10^{-6}`. The nodes over the range of the points, :math:`s_D / 2` apart, use
       the mean of the points' block and :math:`L_p = \operatorname{diag}(1 / s_R)`, and
       at least 2 must be accurate. A node's rounding :math:`\rho` is the largest ratio of the
       float64 spacing of a coordinate at the mode to its standard deviation given the
       others, :math:`1 / \lVert L_{i\cdot}\rVert`. The terms of :math:`\ell` cancel at a
       node whose mode is :math:`\lvert w\rvert` standard deviations from the start of its
       probes: while :math:`\lvert w\rvert^2 \max(\epsilon \lvert w\rvert, \rho) > 10^{-3}`,
       with :math:`\epsilon` the float64 spacing at 1, the node is computed again from its
       own mode, at most 4 times. A node that float64 does not resolve, because this stays
       so or :math:`\rho > 10^{-2}`, does not enter the grid. Over the range of the
       points neither does one that is not accurate, as where the block is far narrower than
       :math:`s_R`, nor do those beyond either from the highest :math:`\ell`: the
       sides grow there from the accurate nodes. The detector gives up if one of those
       beyond is accurate and still lies past the grown grid, where it can be the flank of
       another mode of the driver. The outer
       nodes there past the first one on each side 30 nats below the highest :math:`\ell`
       are left out too where :math:`\ell` keeps falling through them, in each cell at
       least 0.99 times as fast as in the one inside it.

       An entry of the precision :math:`Q = L L^\top` with
       :math:`\lvert Q_{ij}\rvert \le 10^{-6} \sqrt{Q_{ii} Q_{jj}}` at all of them is
       taken as zero. If the factors of the other entries' graph would not be dense, the
       block takes its minimum-degree order, which eliminates first a coordinate with the
       fewest neighbors, the lowest on ties, these nodes are computed again in that order,
       and every node then keeps only the entries of the factors' pattern in it: the
       entries outside are set to zero, and the node is not accurate when one exceeds
       :math:`10^{-2}` in :math:`L^{-1}` times them. If a node that was accurate is not
       in the new order, the block keeps its increasing order and dense factors; if a
       later node, accurate otherwise, is not accurate for its entries outside the
       pattern, steps 4 and 5 are run again with dense factors.

       Each side then grows one node at a time from its end, at the
       step :math:`\min(\max(2 / \lvert \ell' \rvert, s_D / 2), 2 h, h_{\max})`, with
       :math:`\ell'` the slope of the last two nodes, :math:`h` the last step and
       :math:`h_{\max}` the last halved step, infinite until then: a node that is not
       accurate, or that float64 does not resolve, is tried again at half the step, and
       ends the side at :math:`s_D / 2`. A side ends 30 nats below the maximum of
       :math:`\ell`, and the detector gives up after 60 nodes in one extension of a side.
       A side whose end slope of :math:`\ell` points outward grows once more, by 30 nats.
    5. Refinement: in rounds, the midpoint of each cell within 20 nats of the maximum of
       :math:`\ell`, and of an end cell across which :math:`\ell` falls by more than 30
       nats from within 30 of it, is computed from its node nearer that maximum, and
       becomes a node if accurate. Its cell is split, and both halves checked in the next
       round, when the splines of the nodes before the round miss it by more than :math:`10^{-2}` in
       :math:`\max\lvert L^\top(m_{\text{spline}} - m)\rvert`,
       :math:`\max\lvert (L^{-1} L_{\text{spline}} - I)_{ij}\rvert` or :math:`\ell` in
       nats, unless a half is narrower than :math:`s_D / 2^8`.
    6. The spike check: the residual
       :math:`\log\pi(T(u)) + \log\lvert\det J_T(u)\rvert + \lvert u\rvert^2 / 2`, constant
       for an exact fit, is taken at 64 draws of :math:`u_R \sim \mathcal N(0, I)` at each
       of 7 values of :math:`u_D` per side, from 3 past the end knot, or past the nodes
       over the points' range where the grid ends inside them, to the edge of the refined cells (at least 2
       inside the end knot). The log of the mean of its exponential over the draws, the
       log ratio of the target's marginal of :math:`u_D` to the standard normal there,
       must not exceed the residual's median over 64 draws of
       :math:`u \sim \mathcal N(0, I)` by more than 1 nat, after subtracting what the
       nodes already show: where :math:`\ell` at all the nodes, those left out in step 4
       included, joined by a cubic spline and continued past their ends as :math:`G`
       continues the grid's, exceeds the log density of :math:`G`, the difference, on a
       side where :math:`\ell` falls at least 0.99 times as fast in each cell past the
       refined ones as in the one inside it. :math:`G` follows :math:`\ell` only to a few nats
       in cells that are not refined, and past the grid's end the nodes left out can show a
       heavier tail than the one continued from the last three. A second mode that raises it at
       none of the values stays unseen. Before this check, the fitted marginal must leave
       at most :math:`10^{-6}` of the driver's mass on each side beyond the refined cells, :math:`\Phi(u_i)` or :math:`\Phi(-u_j)` at their
       end knots :math:`i` and :math:`j`: past them the fields are not checked. A refusal
       for this mass warns: on every target refused so that was measured whose block's
       coordinates are correlated given the driver, samplers that fell back from it gave
       95% intervals for the driver that covered in at most 10% of runs.

    The warp must be fixed before the run: ``points`` and ``rng`` must be independent
    of the run's random numbers. It then changes how fast a :class:`Pullback` kernel
    mixes and not what it samples, except where its extrapolation walls off mass in
    floating point, which step 6 guards against.

    Parameters
    ----------
    target : Target
        Target with a gradient (``target.has_grad`` must be true).
    points : array_like, shape (n, d)
        Finite representative points, :math:`n \ge 2`, such as draws of the initial
        distribution.
    rng : None, int, numpy.random.SeedSequence or numpy.random.Generator
        Seed of the screen's vector in step 3 and of the spike check's draws.

    Returns
    -------
    GaussianBlockWarp or None
        The warp, or ``None`` if no block is Gaussian given one driver to working
        precision, or if its grid, the mass beyond it or the spike check fails.

    Warns
    -----
    ConvergenceWarning
        When it refuses the warp for the mass beyond the refined cells (step 6), with
        that mass and why the grid ended on that side: at the edge of the support, with a
        suggestion to take a logarithm or to declare the bound; or because float64 rounds
        the block's values by too much of their spread for the detector to check the block
        past there, with a suggestion to write the model non-centered. Also when either
        ends the grid where its log marginal still rises.

    Notes
    -----
    Cost: :math:`n(2d + 1)` gradient evaluations for step 2, :math:`2(d + 1)` for the
    screen of step 3 and, when it finds a change, :math:`(d + 1)(q + 1)` for each test,
    with :math:`q` the number of quadratic coordinates, at most :math:`(d + 1)^2`;
    :math:`r + 1` per node, each time it is computed, and 960 log-density evaluations for the spike check; a grid
    had 50 to 2,000 nodes on the funnels and hierarchical models measured.

    Examples
    --------
    In Neal's funnel the coordinates other than the first are Gaussian given it:

    >>> import numpy as np
    >>> from telescopic import Target, examples
    >>> from telescopic.warps import detect_gaussian_block_warp
    >>> example = examples.funnel(4)
    >>> target = Target(example.log_prob, grad=example.grad, vectorize=True)
    >>> rng = np.random.default_rng(0)
    >>> pts = np.array([example.initial.rvs(random_state=rng) for _ in range(16)])
    >>> warp = detect_gaussian_block_warp(target, pts, rng=1)
    >>> warp is not None and warp.driver == 0
    True
    """
    instance("target", target, Target)
    if not target.has_grad:
        raise ValueError("detect_gaussian_block_warp requires a target with a gradient")
    pts = real_array("points", points, "real numbers of shape (n, d)")
    if pts.ndim != 2 or len(pts) < 2 or pts.shape[1] == 0:
        raise ValueError(f"points must have shape (n, d) with n >= 2, d >= 1, not {pts.shape}")
    if not np.all(np.isfinite(pts)):
        raise ValueError("points must be finite")
    generator = (
        rng if isinstance(rng, np.random.Generator) else np.random.default_rng(root_seed(rng))
    )
    return _detect_gaussian_block(target, pts, generator)[0]


def _detect_gaussian_block(
    target: Target, points: FloatArray, rng: np.random.Generator
) -> tuple[GaussianBlockWarp | None, str, tuple[int, FloatArray, FloatArray] | None]:
    # The warp of detect_gaussian_block_warp, or None, with the reason: the found warp's
    # description or why there is none; and, once a grid was grown, accepted or not, the
    # driver's marginal at the probabilities of _MARGINAL_P whose quantiles lie inside its
    # refined cells, as (driver, quantiles, probabilities), or None.
    d = points.shape[1]
    if d < 2:
        return None, "one dimension: it needs a driver and a block", None
    grads = target.n_grad
    scales = points.std(axis=0)
    if not np.all(scales > 0):
        return None, f"coordinate {int(np.argmin(scales > 0))} of the points has no spread", None
    block = _quadratic_coordinates(target, points, scales)
    if not len(block):
        return None, "no coordinate enters quadratically", None
    center = points.mean(axis=0)
    # A screen of 2(d + 1) gradients: a block with a driver changes -H_RR w along it, for
    # a random w almost surely.
    screen = (rng.standard_normal(len(block)) * scales[block])[None]
    if np.all(_hessian_changes(target, center, block, scales, screen) <= _HESSIAN_TOL):
        return None, "no coordinate changes the curvature of the quadratic coordinates", None
    change = _hessian_changes(target, center, block, scales, np.diag(scales[block]))
    if change[block].max() > _HESSIAN_TOL and len(block) == d:
        # The driver can enter quadratically itself; a removed coordinate stays outside
        # the block, so only a block of every coordinate can lose one.
        block = np.delete(block, np.argmax(change[block]))
        change = _hessian_changes(target, center, block, scales, np.diag(scales[block]))
    if change[block].max() > _HESSIAN_TOL:
        return None, "no block whose curvature changes only with one coordinate outside it", None
    outside = np.setdiff1d(np.arange(d), block)
    if len(outside) == 0:
        return None, "every coordinate is in the block, which has no driver", None
    drivers = outside[change[outside] > _HESSIAN_TOL]
    if len(drivers) != 1:
        return None, f"{len(drivers)} drivers", None
    if len(outside) > 1:
        return (
            None,
            f"{len(outside) - 1} coordinates outside the block that are not drivers",
            None,
        )
    driver = int(drivers[0])
    if scales[driver] / 2 ** (_REFINE_HALVINGS + 1) <= np.spacing(points[:, driver]).max():
        return (
            None,
            f"the spread of coordinate {driver} is too small for its values in float64",
            None,
        )
    for sparse in (True, False):
        grid = _BlockGrid(target, block, driver, scales[driver])
        grown = _grow(grid, points, scales[block], sparse)
        if not grid.departed:
            break
        # A node past the start nodes held an entry outside their pattern: the factors
        # are not sparse over the whole grid, which is grown again dense.
    if isinstance(grown, str):
        return None, grown, None
    ends, zone = grown
    # Past an end at the edge of the support there is no tail for the marginal to continue
    # with, and the mass up to the edge is not known.
    bounded = any(edge is not None for edge in grid.edge.values())
    fitted = None if bounded else _grid_marginal(grid, zone)
    try:
        warp = GaussianBlockWarp(driver, grid.v, grid.m, grid.chol, grid.ell, grid.block)
    except ValueError as error:
        return None, str(error), fitted
    zone_u = warp._u[zone]
    for side, end_u in ((-1, zone_u[0]), (1, -zone_u[1])):
        beyond = np.exp(log_ndtr(end_u))
        if beyond > _UNVERIFIED_MASS:
            # Past the refined cells the fields are interpolated or extrapolated unchecked;
            # in floating point they can wall off this mass, which the chains then miss.
            reason = (
                f"{beyond:.2g} of the driver's mass lies beyond the grid's refined cells on "
                f"the {_SIDE[side]}, where the warp is unchecked"
            )
            if ends[side] == "accuracy":
                reason += _unchecked(grid, side)
            _warn_refusal(driver, reason)
            return None, reason, fitted
    # With at most _UNVERIFIED_MASS past each end of the refined cells, they span u_D in
    # [ndtri(1e-6), -ndtri(1e-6)] = [-4.75, 4.75], which holds every quantile of _MARGINAL_P,
    # and the warp's own quantile map is the marginal: closer than the grid's there (#283).
    marginal = (driver, warp._driver_forward(ndtri(_MARGINAL_P))[0], _MARGINAL_P)
    spike = _spike(target, warp, grid.first, zone_u, rng)
    if spike:
        return None, spike, marginal
    how = {"accuracy": "by the accuracy rule", "drop": f"{_DROP_NATS:g} nats below the maximum"}
    return (
        warp,
        (
            f"{len(block)} coordinates jointly Gaussian given coordinate {driver}; driver "
            f"grid [{grid.v[0]:.4g}, {grid.v[-1]:.4g}] (u_D [{warp._u[0]:.2f}, "
            f"{warp._u[-1]:.2f}]); left end {how[ends[-1]]}, right end {how[ends[1]]}; "
            f"{target.n_grad - grads:,} gradient evaluations"
        ),
        marginal,
    )


_SIDE = {-1: "left", 1: "right"}


def _grid_marginal(
    grid: _BlockGrid, zone: IndexArray
) -> tuple[int, FloatArray, FloatArray] | None:
    # The driver's marginal exp(ell), log-linear between the nodes and continued past the
    # ends by exponentials with the end cells' slopes, at the probabilities of _MARGINAL_P
    # whose quantiles lie inside the refined cells; None for none, or for an end cell
    # whose slope does not point inward. For a grid refused for the mass past its refined
    # cells, where the warp's Gaussian tails put too little mass past a heavy tail's end
    # node, off by up to 0.064 in probability on #274's target; this was within 0.002
    # (#274, experiment 1; #283).
    ell = grid.ell - grid.ell.max()
    width = np.diff(grid.v)
    slope = np.diff(ell) / width
    if not (slope[0] > 0 and slope[-1] < 0):
        return None
    rise = slope * width
    with np.errstate(divide="ignore", invalid="ignore"):
        cells = np.exp(ell[:-1]) * width * np.where(rise == 0, 1.0, np.expm1(rise) / rise)
    cumulative = np.exp(ell[0]) / slope[0] + np.concatenate([[0.0], np.cumsum(cells)])
    mass = _MARGINAL_P * (cumulative[-1] + np.exp(ell[-1]) / -slope[-1])
    cell = np.clip(np.searchsorted(cumulative, mass) - 1, 0, len(width) - 1)
    rest = (mass - cumulative[cell]) / np.exp(ell[cell])
    with np.errstate(divide="ignore", invalid="ignore"):
        offset = np.where(rise[cell] == 0, rest, np.log1p(slope[cell] * rest) / slope[cell])
    q = grid.v[cell] + offset
    lo, hi = grid.v[zone]
    inside = (lo <= q) & (q <= hi)
    if not inside.any():
        return None
    return grid.driver, q[inside], _MARGINAL_P[inside]


def _warn_refusal(driver: int, reason: str) -> None:
    # Every fallback measured from a refusal for mass past the grid gave invalid intervals
    # where the block's coordinates were correlated (#274), and most covered where they were
    # independent given the driver (#284).
    warn(
        f"no Gaussian block warp of coordinate {driver}: {reason}. A sampler used in its place "
        "can miss part of its distribution: on every target measured whose other coordinates "
        "were correlated given it, its 95% intervals for it covered in at most 10% of runs",
        ConvergenceWarning,
    )


def _unchecked(grid: _BlockGrid, side: int) -> str:
    # Where a side ended at the edge of the support; or because float64 rounds a coordinate's
    # values by too much of its conditional standard deviation: past _REFINE_TOL of it, or,
    # where the asymmetry of A sees the rounding, near _ACCURACY_TOL of it, to within e^1.3
    # (#274, experiment 4). A side ended by another cause gets no such clause.
    end = 0 if side < 0 else -1
    edge = grid.edge[side]
    if edge is not None:
        return (
            f"; the support ends there, between x_D = {grid.v[end]:.4g} and {edge:.4g}, where "
            "log_prob is -inf: write the coordinate on an unbounded scale, as the log of its "
            "distance from the bound, where this warp can apply, or declare the bound with "
            "lower= or upper="
        )
    rounding = _rounding(grid.m[[end]], grid.chol[[end]])[0]
    i = int(np.argmax(rounding))
    size = np.abs(grid.m[end, i])
    if not grid.rounded[side] and rounding[i] < _ACCURACY_TOL / np.exp(1.3):
        return ""
    spacings = 1 / rounding[i]
    spread = spacings * np.spacing(size)
    return (
        f"; the grid ends at x_D = {grid.v[end]:.4g}, where the standard deviation of "
        f"coordinate {grid.block[i]} given the others, {spread:.2g}, is {spacings:.2g} float64 "
        f"spacings of its values (about {size:.2g}): a step past there the detector cannot "
        "check the block's fields, so it builds no warp that reaches that mass; "
        "written non-centered, with the block as a location plus a scale times standard "
        "coordinates, the block's spread no longer shrinks with the driver"
    )


def _grow(
    grid: _BlockGrid, points: FloatArray, block_scales: FloatArray, sparse: bool
) -> str | tuple[dict[int, str], IndexArray]:
    # Steps 4 and 5 of detect_gaussian_block_warp on grid: how each side ended and the
    # refined zone, or why there is no warp.
    reason = grid.start(points, block_scales, sparse)
    if reason:
        return reason
    ends = {}
    for side in (-1, 1):
        ends[side] = grid.extend(side)
        if ends[side] != "guard" and grid.outward(side):
            # A side whose end slope points outward grows by 30 nats more, once.
            ends[side] = grid.extend(side, grid.end(side) - _DROP_NATS)
        if ends[side] == "guard":
            return f"the log marginal does not fall {_DROP_NATS:g} nats on the {_SIDE[side]}"
        if grid.outward(side):
            reason = f"the log marginal's end slope on the {_SIDE[side]} points outward"
            clause = _unchecked(grid, side) if ends[side] == "accuracy" else ""
            if clause and not grid.departed:
                _warn_refusal(grid.driver, reason + clause)
            return reason + clause
    # Past a gap they can be the flank of a mode, however low.
    if np.any((grid.apart < grid.v[0]) | (grid.apart > grid.v[-1])):
        return "the block's nodes are not accurate at some values between those of the points"
    return ends, grid.refine()


def _quadratic_coordinates(target: Target, points: FloatArray, scales: FloatArray) -> IndexArray:
    # The coordinates j whose gradient g_j is linear in x_j at every point to 1e-6.
    n, d = points.shape
    moves = np.eye(d) * scales
    batch = np.concatenate(
        [
            points,
            (points[:, None] + moves).reshape(-1, d),
            (points[:, None] - moves).reshape(-1, d),
        ]
    )
    lp, g = target.log_prob_and_grad(batch)
    diagonal = np.arange(d)
    g0 = g[:n, diagonal]
    plus = g[n : n + n * d].reshape(n, d, d)[:, diagonal, diagonal]
    minus = g[n + n * d :].reshape(n, d, d)[:, diagonal, diagonal]
    inside = (lp[n:].reshape(2, n, d) > -np.inf).all(axis=(0, 1)) & (lp[:n] > -np.inf).all()
    second = np.abs(plus - 2 * g0 + minus).max(axis=0)
    first = np.abs(plus - minus).max(axis=0)
    return np.flatnonzero(inside & (first > 0) & (second <= _QUADRATIC_TOL * first))


def _hessian_changes(
    target: Target, center: FloatArray, block: IndexArray, scales: FloatArray, moves: FloatArray
) -> FloatArray:
    # For each coordinate k, the largest change of -H_RR moves^T / |moves| when center moves
    # by s_k along k, relative to its largest entry at center: (d + 1)(m + 1) gradients for
    # m moves, in calls of at most _BATCH_NUMBERS numbers. H_RR moves^T is differenced
    # exactly, since the gradient is linear along R.
    d = len(center)
    bases = np.repeat(center[None], d + 1, axis=0)
    bases[1:] += np.eye(d) * scales
    moved = np.repeat(bases[:, None], len(moves) + 1, axis=1)
    moved[:, 1:, block] += moves
    flat = moved.reshape(-1, d)
    chunks = np.array_split(flat, -(-flat.size // _BATCH_NUMBERS))
    g = np.concatenate([target.log_prob_and_grad(chunk)[1] for chunk in chunks])
    g = g.reshape(d + 1, len(moves) + 1, d)[:, :, block] * scales[block]
    neg_hessian = g[:, :1] - g[:, 1:]
    with np.errstate(invalid="ignore", divide="ignore"):
        change = (
            np.abs(neg_hessian[1:] - neg_hessian[0]).max(axis=(1, 2))
            / np.abs(neg_hessian[0]).max()
        )
    return np.where(np.isnan(change), np.inf, change)


class _BlockGrid:
    # The nodes of the driver's grid, kept sorted: values v, modes m, factors chol and the
    # log marginal ell, in the order of block; pattern, None or the entries that the
    # factors may hold, which all nodes after the first ones keep; departed, whether a
    # later node was refused only for an entry outside it; stopped and rounded, whether a
    # side ended at a node that failed, and that failed for its rounding alone; edge, the
    # value of the driver at such a node if the density is 0 there, or None; first,
    # the values and ell of the first nodes that float64 resolves, with those that _tail
    # left out; apart, the values of the others, past nodes that failed.
    def __init__(self, target: Target, block: IndexArray, driver: int, scale: float) -> None:
        self.target, self.block, self.driver, self.scale = target, block, driver, scale
        r = len(block)
        self.v, self.ell = np.zeros(0), np.zeros(0)
        self.m, self.chol = np.zeros((0, r)), np.zeros((0, r, r))
        self.pattern: BoolArray | None = None
        self.departed = False
        self.first = np.zeros(0), np.zeros(0)
        self.apart = np.zeros(0)
        self.stopped = {-1: False, 1: False}
        self.rounded = {-1: False, 1: False}
        self.edge: dict[int, float | None] = {-1: None, 1: None}

    def start(self, points: FloatArray, block_scales: FloatArray, sparse: bool) -> str:
        # The nodes s_D / 2 apart over the points' range of x_D, at the mean of their block,
        # whitened by the scales; why there are none, or "". When sparse and the precisions
        # there are sparse, the block takes a fill-reducing order and the factors its
        # pattern, if the nodes stay accurate in it. The nodes that float64 does not
        # resolve are left out, with those past them from the highest node, and those that
        # _tail finds superfluous on each side.
        lo, hi = points[:, self.driver].min(), points[:, self.driver].max()
        v = lo + 0.5 * self.scale * np.arange(int(np.ceil(2 * (hi - lo) / self.scale)) + 1)
        m, chol, ell, ok, resolved = self._start_nodes(v, points, block_scales)
        if ok.sum() < 2:
            return "the block is not Gaussian to working precision over the points' range"
        found = _sparse_order(chol[ok]) if sparse else None
        if found is not None:
            block = self.block
            order, self.pattern = found
            self.block = block[order]
            *trial, again, fine = self._start_nodes(v, points, block_scales[order])
            if again[ok].all():
                (m, chol, ell), ok, resolved = trial, again, fine
            else:
                self.block, self.pattern = block, None
            self.departed = False
        usable = ok & resolved
        top = int(np.argmax(np.where(usable, ell, -np.inf)))
        gaps = np.cumsum(~usable)
        run = np.flatnonzero(usable & (gaps == gaps[top]))
        if len(run) < 2:
            return "float64 does not resolve the block over the points' range"
        left, right = _tail(ell[run[0] : top + 1][::-1]), _tail(ell[top : run[-1] + 1])
        keep = slice(top + 1 - left, top + right)
        self.first = v[run], ell[run]
        self.apart = v[usable & (gaps != gaps[top])]
        self._insert(v[keep], m[keep], chol[keep], ell[keep])
        return ""

    def _start_nodes(
        self, v: FloatArray, points: FloatArray, block_scales: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray, BoolArray, BoolArray]:
        base = np.broadcast_to(points[:, self.block].mean(axis=0), (len(v), len(self.block)))
        parent = np.broadcast_to(np.diag(1 / block_scales), (len(v), *self.chol.shape[1:]))
        return self._nodes(v, base, parent)

    def end(self, side: int) -> float:
        return float(self.ell[0] if side < 0 else self.ell[-1])

    def outward(self, side: int) -> bool:
        # Whether the spline's end slope of ell on this side fails to point inward.
        from scipy.interpolate import CubicSpline

        slope = CubicSpline(self.v, self.ell)(self.v[0 if side < 0 else -1], 1)
        return not side * slope < 0

    def extend(self, side: int, floor: float | None = None) -> str:
        # Grow one node per call from the end of a side until ell there is 30 nats below its
        # maximum, or floor: "drop"; until a node at s_D / 2 is not accurate: "accuracy"; or
        # give up after _EXTENSION_NODES nodes: "guard".
        if self.stopped[side]:
            return "accuracy"
        least = 0.5 * self.scale
        last, cap = 0.5 * least, np.inf
        e, f = (0, 1) if side < 0 else (-1, -2)
        for _ in range(_EXTENSION_NODES):
            if self.end(side) <= (self.ell.max() - _DROP_NATS if floor is None else floor):
                return "drop"
            slope = abs(self.ell[e] - self.ell[f]) / abs(self.v[e] - self.v[f])
            step = min(max(_STEP_NATS / slope if slope else np.inf, least), 2 * last, cap)
            while True:
                v = np.array([self.v[e] + side * step])
                m, chol, ell, ok, resolved = self._nodes(v, self.m[[e]], self.chol[[e]])
                if ok[0] and resolved[0]:
                    break
                if step <= least:
                    self.stopped[side], self.rounded[side] = True, bool(ok[0])
                    past = np.empty((1, len(self.block) + 1))
                    past[:, self.driver], past[:, self.block] = v, self.m[e]
                    if self.target.log_prob(past)[0] == -np.inf:
                        self.edge[side] = float(v[0])
                    return "accuracy"
                step = cap = max(0.5 * step, least)
            self._insert(v, m, chol, ell)
            last = step
        if self.end(side) <= (self.ell.max() - _DROP_NATS if floor is None else floor):
            return "drop"
        return "guard"

    def refine(self) -> IndexArray:
        # Split the cells within _ZONE_NATS of the maximum of ell until the splines of the
        # nodes predict their midpoints to _REFINE_TOL; the indices of the nodes at the ends
        # of the refined cells.
        from scipy.interpolate import CubicSpline

        r = len(self.block)
        pattern = _Pattern(r, *_entries(self.chol))
        depth = self.ell.max() - np.maximum(self.ell[:-1], self.ell[1:])
        zone = depth <= _ZONE_NATS
        # An end cell that a wide start leaves falling by more than a side's whole depth.
        steep = (depth <= _DROP_NATS) & (np.abs(np.diff(self.ell)) > _DROP_NATS)
        zone[[0, -1]] |= steep[[0, -1]]
        low, high = self.v[:-1][zone], self.v[1:][zone]
        edges = self.v[[np.argmax(zone), len(zone) - np.argmax(zone[::-1])]]
        least = self.scale / 2**_REFINE_HALVINGS
        while len(low):
            spline = CubicSpline(
                self.v,
                np.hstack([_field_columns(self.m, self.chol, pattern), self.ell[:, None]]),
                axis=0,
            )
            mid = 0.5 * (low + high)
            top = self.v[np.argmax(self.ell)]
            parent = np.searchsorted(
                self.v, np.where(abs(low - top) <= abs(high - top), low, high)
            )
            m, chol, ell, ok, resolved = self._nodes(mid, self.m[parent], self.chol[parent])
            ok &= resolved
            predicted = spline(mid)
            entries = predicted[:, 1 + r : -1]
            scale = np.exp(entries[:, pattern.diagonal])
            entries[:, pattern.diagonal] = 1.0
            chol_s = np.zeros_like(chol)
            chol_s[:, pattern.rows, pattern.cols] = entries
            chol_s *= scale[:, :, None]
            with np.errstate(invalid="ignore"):
                miss = np.maximum.reduce(
                    [
                        np.abs(np.einsum("nji,nj->ni", chol, predicted[:, 1 : 1 + r] - m)).max(
                            axis=1
                        ),
                        np.abs(np.linalg.solve(chol, chol_s) - np.eye(r)).max(axis=(1, 2)),
                        np.abs(predicted[:, -1] - ell),
                    ]
                )
            self._insert(mid[ok], m[ok], chol[ok], ell[ok])
            split = (
                ok
                & ~(miss <= _REFINE_TOL)
                & (high - low >= 2 * least)
                & (low < mid)
                & (mid < high)
            )
            low, high = (
                np.concatenate([low[split], mid[split]]),
                np.concatenate([mid[split], high[split]]),
            )
        ends: IndexArray = np.searchsorted(self.v, edges)
        return ends

    def _nodes(
        self, v: FloatArray, base: FloatArray, parent: FloatArray, again: int = 4
    ) -> tuple[FloatArray, FloatArray, FloatArray, BoolArray, BoolArray]:
        # Nodes at v by whitened differencing at (base, v) along the rows of parent^-1,
        # whether each is accurate and whether float64 resolves it: r + 1 gradients per
        # node, in one call, and as many for each time one is computed again, at most again.
        k, r = len(v), len(self.block)
        d = r + 1
        with np.errstate(over="ignore", invalid="ignore"):
            inverse = np.linalg.inv(parent)
        # A parent too degenerate to invert gives no node, and no probe at a NaN point.
        usable = np.isfinite(inverse).all(axis=(1, 2)) & np.isfinite(base).all(axis=1)
        inverse[~usable] = np.eye(r)
        base = np.where(usable[:, None], base, 0.0)
        moved = np.empty((k, r + 1, d))
        moved[:, :, self.driver] = v[:, None]
        moved[:, :, self.block] = base[:, None]
        moved[:, 1:, self.block] += inverse
        lp, g = self.target.log_prob_and_grad(moved.reshape(-1, d))
        g = g.reshape(k, r + 1, d)[:, :, self.block]
        a = -inverse @ (g[:, 1:] - g[:, :1]).transpose(0, 2, 1)
        finite = (
            usable & np.isfinite(a).all(axis=(1, 2)) & (lp.reshape(k, r + 1) > -np.inf).all(axis=1)
        )
        a[~finite] = np.eye(r)
        sym = 0.5 * (a + a.transpose(0, 2, 1))
        smallest = np.linalg.eigvalsh(sym)[:, 0]
        asymmetry = np.linalg.norm(a - a.transpose(0, 2, 1), ord=2, axis=(1, 2))
        with np.errstate(divide="ignore", invalid="ignore"):
            ok = finite & (smallest > 0) & (asymmetry / smallest <= _ACCURACY_TOL)
        sym[~ok] = np.eye(r)
        try:
            root = np.linalg.cholesky(sym)
        except np.linalg.LinAlgError:
            root = np.tile(np.eye(r), (k, 1, 1))
            for i in np.flatnonzero(ok):
                try:
                    root[i] = np.linalg.cholesky(sym[i])
                except np.linalg.LinAlgError:
                    ok[i] = False
        chol = parent @ root
        if self.pattern is not None:
            # The entries outside the pattern are the differencing's noise, up to 4e-5 of
            # the whitened factor deep in normal_means' neck (#273); they are dropped when
            # below the tolerance of the refinement, which only the meeting times depend
            # on. Through parent, which holds the scale, the factor keeps its precision
            # where the precision is ill conditioned, as one refactored from L L^T would not.
            outside = np.where(self.pattern, 0.0, chol)
            with np.errstate(over="ignore", invalid="ignore"):
                drop = np.abs(np.linalg.solve(chol, outside)).max(axis=(1, 2))
            self.departed |= bool((ok & ~(drop <= _REFINE_TOL)).any())
            ok &= drop <= _REFINE_TOL
            chol = np.where(self.pattern, chol, 0.0)
        whitened = np.linalg.solve(chol, g[:, 0, :, None])
        m = base + np.linalg.solve(chol.transpose(0, 2, 1), whitened)[:, :, 0]
        ell = (
            lp[:: r + 1]
            + 0.5 * np.sum(whitened[:, :, 0] ** 2, axis=1)
            - np.log(np.diagonal(chol, axis1=1, axis2=2)).sum(axis=1)
        )
        ok &= np.isfinite(ell) & np.isfinite(m).all(axis=1)
        rounding = _rounding(m, chol).max(axis=1)
        resolved = rounding <= _REFINE_TOL
        # The mode is |whitened| standard deviations from base, and the terms of ell, of size
        # |whitened|^2, cancel up to the factor's relative error: eps |whitened| from the
        # gradients, and the rounding of the probes' steps. Deep in a funnel ell was off by
        # 1e18 nats (#284). Such a node is computed again from its own mode, which each time
        # leaves a shorter distance.
        distance = np.linalg.norm(whitened[:, :, 0], axis=1)
        with np.errstate(over="ignore"):
            error = distance**2 * np.maximum(np.finfo(np.float64).eps * distance, rounding)
        far = ok & resolved & (error > _CANCEL_TOL)
        if not again:
            resolved &= ~far
        elif far.any():
            m[far], chol[far], ell[far], accurate, fine = self._nodes(
                v[far], m[far], chol[far], again - 1
            )
            resolved[far] = accurate & fine
        return m, chol, ell, ok, resolved

    def _insert(self, v: FloatArray, m: FloatArray, chol: FloatArray, ell: FloatArray) -> None:
        values = np.concatenate([self.v, v])
        order = np.argsort(values, kind="stable")
        self.v = values[order]
        self.m = np.concatenate([self.m, m])[order]
        self.chol = np.concatenate([self.chol, chol])[order]
        self.ell = np.concatenate([self.ell, ell])[order]


def _known_excess(
    warp: GaussianBlockWarp, v: FloatArray, ell: FloatArray, zone_u: FloatArray, u: FloatArray
) -> FloatArray:
    # What step 6 of detect_gaussian_block_warp subtracts, at the values u of u_D, half of
    # them on either side, from the values v and log marginals ell of the first nodes. It is
    # 0 where the fall of ell slows, as on the flank of a mode that the grid missed. Past the
    # last node, a continuation slower than _Tail's, as by the slope alone, hides such a flank.
    from scipy.interpolate import CubicSpline

    left, right = v < warp.nodes[0], v > warp.nodes[-1]
    known = np.concatenate([v[left], warp.nodes, v[right]])
    log_total = warp._log_marginal[0] - warp._tails[0].l0
    log_marginal = np.concatenate([ell[left], warp._log_marginal, ell[right]]) - log_total
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        x, log_g, _ = warp._driver_forward(u)
        zone = warp._driver_forward(zone_u)[0]
        log_density = -0.5 * u**2 - _LOG_SQRT_2PI - log_g
        excess = np.zeros((2, len(u) // 2))
        for k, side in enumerate((-1, 1)):
            # The nodes from the inside outward, at the distance t.
            t, values = side * known[::side], log_marginal[::side]
            fall = -np.diff(values) / np.diff(t)
            fall = fall[np.searchsorted(t, side * zone[k]) - 1 :]
            if not np.all(fall[1:] >= _STEADY * fall[:-1]):
                continue
            probe = side * x.reshape(2, -1)[k]
            beyond = np.maximum(probe - t[-1], 0.0)
            inside = CubicSpline(t, values)
            bend = min(_second_difference(t[-3:], values[-3:]), 0.0)
            shown = inside(probe - beyond) + inside(t[-1], 1) * beyond + bend * beyond**2
            # Where the map overflows there is nothing to compare.
            excess[k] = np.fmax(shown - log_density.reshape(2, -1)[k], 0.0)
    return excess.ravel()


def _tail(ell: FloatArray) -> int:
    # How many of these evenly spaced nodes to keep, from the highest outward: up to the
    # first past the last one within 30 nats of it, where those beyond fall steadily, since
    # a wide start puts nodes thousands of nats down; or all, where the fall slows, as on
    # the flank of a mode further out.
    last = int(np.flatnonzero(ell >= ell[0] - _DROP_NATS)[-1])
    fall = -np.diff(ell[last:])
    steady = np.all(fall[1:] >= _STEADY * fall[:-1])
    return min(last + 2, len(ell)) if steady else len(ell)


def _rounding(m: FloatArray, chol: FloatArray) -> FloatArray:
    # The float64 spacing of each block coordinate at the mode in units of its conditional
    # standard deviation given the others, 1 / |row i of L|: how far rounding moves the
    # whitened block. The asymmetry of a node's A cannot see it on a separable block (#274).
    with np.errstate(over="ignore"):
        rounding: FloatArray = np.linalg.norm(chol, axis=2) * np.spacing(np.abs(m))
    return rounding


def _sparse_order(chol: FloatArray) -> tuple[IndexArray, BoolArray] | None:
    # From the factors of the first nodes, over the points' range, where the precision is
    # well conditioned: a fill-reducing order of the block for the pattern of entries of
    # the precision that pass the accuracy tolerance as correlations at some node, and the
    # pattern of the factors in that order; None when the factors would be dense.
    precision = chol @ chol.transpose(0, 2, 1)
    scale = np.sqrt(np.diagonal(precision, axis1=1, axis2=2))
    bound = _ACCURACY_TOL * scale[:, :, None] * scale[:, None, :]
    order, filled = _minimum_degree((np.abs(precision) > bound).any(axis=0))
    pattern = np.tril(filled)
    if pattern.all(where=np.tri(len(pattern), dtype=bool)):
        return None
    return order, pattern


def _minimum_degree(graph: BoolArray) -> tuple[IndexArray, BoolArray]:
    # A fill-reducing order of the vertices of a symmetric graph: eliminate a vertex of
    # least degree, the lowest on ties, and join its neighbors. The order, and the filled
    # graph in that order, whose lower triangle is the pattern of the Cholesky factor of a
    # matrix with that graph.
    filled = graph | np.eye(len(graph), dtype=bool)
    left = np.ones(len(graph), dtype=bool)
    order = np.empty(len(graph), dtype=np.intp)
    for k in range(len(graph)):
        degree = np.where(left, (filled & left).sum(axis=1), len(graph) + 1)
        order[k] = np.argmin(degree)
        left[order[k]] = False
        neighbors = np.flatnonzero(filled[order[k]] & left)
        filled[np.ix_(neighbors, neighbors)] = True
    return order, filled[np.ix_(order, order)]


def _spike(
    target: Target,
    warp: GaussianBlockWarp,
    first: tuple[FloatArray, FloatArray],
    zone_u: FloatArray,
    rng: np.random.Generator,
) -> str:
    # The spike check of step 6, with first the values and ell of the first nodes and zone_u
    # the knots at the ends of the refined cells: a description of the largest spike, or ""
    # for none.
    d, end_u = warp.ndim, warp._u[[0, -1]]
    inner = [max(zone_u[0], end_u[0] + 2), min(zone_u[1], end_u[1] - 2)]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        far = warp._driver_inverse(first[0][[0, -1]])[0]
    values = np.concatenate(
        [
            np.linspace(min(end_u[0], far[0]) - _SPIKE_PAST, inner[0], _SPIKE_VALUES),
            np.linspace(max(end_u[1], far[1]) + _SPIKE_PAST, inner[1], _SPIKE_VALUES),
        ]
    )
    u = rng.standard_normal((len(values) + 1, _SPIKE_DRAWS, d))
    u[1:, :, warp.driver] = values[:, None]
    flat = u.reshape(-1, d)
    with np.errstate(invalid="ignore", over="ignore"):
        residual = _PullbackTarget(target, warp, cache=False).log_prob(flat) + 0.5 * np.sum(
            flat**2, axis=1
        )
    residual = np.where(np.isnan(residual), -np.inf, residual).reshape(len(values) + 1, -1)
    # The log ratio of the target's marginal of u_D to the fit's at each probe, by the mean of
    # the ratio over the draws: a misfit of the block alone, which can raise the ratio at a
    # few draws and lowers it at the others, moves no mass between values of u_D.
    excess = logsumexp(residual[1:], axis=1) - math.log(_SPIKE_DRAWS) - np.median(residual[0])
    excess -= _known_excess(warp, *first, zone_u, values)
    worst = int(np.argmax(excess))
    if excess[worst] <= _SPIKE_NATS:
        return ""
    side = "left" if worst < _SPIKE_VALUES else "right"
    return f"a spike of +{excess[worst]:.3g} nats at u_D = {values[worst]:.3g}, at the {side} end"


def detect_polynomial_shear(
    target: Target,
    mode: npt.ArrayLike,
    hessian: npt.ArrayLike,
    cov: npt.ArrayLike,
) -> PolynomialShearWarp | None:
    r"""Detect curved quadratic ridges and build a volume-preserving shear DAG.

    Along each coordinate :math:`c`, the function probes the target gradient on a 6-point
    grid around ``mode``, up to 1.8 standard deviations :math:`\sigma_c` from it, and fits
    the scaled score response :math:`(g_j(x) - g_j(x^*)) / H_{jj}^* \approx a_{jc} u_c^2 +
    b_{jc} u_c + c_{jc}` in units of the standard deviations, so that the result does not
    depend on the units of the target's coordinates. An edge :math:`c \to j` is kept when

    - the fit explains more than 45% of the variance of the response;
    - its normalized curvature strength :math:`s_{jc} = |a_{jc}|\,\sigma_c^2 / \sigma_j`
      lies in :math:`(0.15, 10^4]`: a strength above :math:`10^4` comes from the
      exponential growth of the gradient near a funnel's neck, not from a quadratic ridge;
    - it is one of the 8 strongest into :math:`j` that pass both, and the curvature
      :math:`-\partial^2 \log \pi / \partial x_j^2`, differenced at the same points, varies by a factor of at most 1.25 over them. Along a ridge
      :math:`x_j \approx a x_c^2` it is constant; near a funnel's neck, whose scale
      coordinate also responds quadratically to the coordinates it scales, it is not.

    The edges are assembled greedily in descending order of strength into an acyclic
    graph, with at most two parents for each :math:`j`.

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
        that was not finite at one of the probes of the fit.

    Notes
    -----
    Cost: :math:`6d + 1` gradient evaluations, and at most :math:`48d` more, 6 for each edge
    whose curvature is differenced.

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

    # In standard deviations from the mode, where the grid is the same for every driver.
    sigma = np.sqrt(np.diag(cov_arr))
    probes = _SHEAR_GRID[:, None] * np.eye(d)[:, None]
    zeroed = target.n_grad_zeroed
    lp_mode, g_mode = _scaled_gradients(target, mode_arr, sigma, np.zeros((1, d)))
    lp, g = _scaled_gradients(target, mode_arr, sigma, probes)
    # A gradient the target zeroed reads as a flat probe; the fit cannot tell which.
    if not lp_mode[0] > -np.inf or target.n_grad_zeroed > zeroed:
        return None
    response = (g - g_mode[0]) / (np.diag(hess_arr) * sigma**2)

    design = np.vander(_SHEAR_GRID, 3)
    fits, strength = np.zeros((d, 3, d)), np.zeros((d, d))
    for c in range(d):
        valid = lp[c] > -np.inf
        if int(np.sum(valid)) < 4:
            continue
        rows = design[valid]
        # Near a funnel's neck the probe gradients are large enough for their variance to
        # overflow; a variance that is not finite rejects the edge, and so does its fit.
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            y = response[c][valid]
            fits[c] = np.linalg.solve(rows.T @ rows, rows.T @ y)
            left_over = np.mean((y - rows @ fits[c]) ** 2, axis=0) / np.var(y, axis=0)
            size = np.abs(fits[c, 0])
            kept = (size > 0.15) & (size <= 1e4) & (left_over < 0.55)
        strength[c, kept] = size[kept]
    np.fill_diagonal(strength, 0.0)
    # Each test of the curvature costs 6 gradients, so only a few parents are tested.
    np.put_along_axis(strength, np.argsort(-strength, axis=0)[_SHEAR_PARENTS:], 0.0, axis=0)
    cand_edges: list[tuple[float, int, int, float, float]] = []
    for c in range(d):
        children = np.flatnonzero(strength[c])
        if not len(children):
            continue
        valid = lp[c] > -np.inf
        moved = probes[c][valid][:, None] + _SHEAR_STEP * np.eye(d)[children]
        lp_moved, g_moved = _scaled_gradients(target, mode_arr, sigma, moved)
        curvature = g[c][valid][:, children] - g_moved[:, np.arange(len(children)), children]
        ridge = (lp_moved > -np.inf).all(axis=0)
        ridge &= curvature.max(axis=0) <= _SHEAR_VARIATION * curvature.min(axis=0)
        for j in children[ridge]:
            a_j = float(fits[c, 0, j] * sigma[j] / sigma[c] ** 2)
            b_j = float(fits[c, 1, j] * sigma[j] / sigma[c])
            cand_edges.append((float(strength[c, j]), c, int(j), a_j, b_j))

    cand_edges.sort(key=lambda edge: -edge[0])
    struct_coeffs: dict[int, dict[int, tuple[float, float]]] = {}
    # ancestors[v] holds all nodes that can reach v (including v); adding c -> j creates a
    # cycle if and only if j already reaches c.
    ancestors: dict[int, set[int]] = {i: {i} for i in range(d)}
    total_strength = 0.0

    for s_j, c, j, a_j, b_j in cand_edges:
        if j in ancestors[c] or len(struct_coeffs.get(j, {})) >= 2:
            continue
        struct_coeffs.setdefault(j, {})[c] = (a_j, b_j)
        total_strength += s_j
        for dst in range(d):
            if j in ancestors[dst]:
                ancestors[dst].update(ancestors[c])

    # The strongest edge comes first, and always enters the graph.
    if cand_edges and (cand_edges[0][0] > 0.20 or total_strength > 0.25):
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
            :class:`~telescopic.auto.Auto`, becomes the distribution of
            :math:`T(u)`; and its ``marginal``, of a coordinate of :math:`u`, is mapped to
            that of :math:`x` by a :class:`~telescopic.warps.BoxWarp` and becomes ``None``
            through another warp. ``None`` when there is nothing to tune.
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
        if report is not None:
            # A start fitted in u, as Auto's, is drawn there and mapped to x, and so are the
            # quantiles of a reference marginal where the warp takes each coordinate by
            # itself; through another warp they have none in x.
            initial = None if report.initial is None else _Pushforward(report.initial, self.warp)
            marginal = None
            if report.marginal is not None and isinstance(self.warp, BoxWarp):
                driver, quantiles, probabilities = report.marginal
                points = np.tile(quantiles[:, None], d)
                # Below an upper bound alone, x falls as u grows.
                if self.warp.lower[driver] == -np.inf < self.warp.upper[driver] < np.inf:
                    probabilities = 1 - probabilities
                marginal = (driver, self.warp.u_to_x(points)[:, driver], probabilities)
            report = replace(report, initial=initial, marginal=marginal)
        if isinstance(tuned_inner, Pullback):
            # A warp that Auto found within this one: one Pullback through their composition,
            # whose scale the control variates take.
            return Pullback(tuned_inner.kernel, _ComposedWarp(self.warp, tuned_inner.warp)), report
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
        u, log_det, grad_u = self.warp._inverse(state_x.x, state_x.grad)
        inside = state_x.log_prob > -np.inf
        with np.errstate(over="ignore", invalid="ignore"):
            log_prob_u: FloatArray = np.where(inside, state_x.log_prob + log_det, -np.inf)
        if grad_u is not None:
            grad_u[~(inside & np.isfinite(grad_u).all(axis=1))] = 0.0
        return State(u, log_prob_u, grad_u, state_x.extra)

    def _from_u_state(
        self,
        new_u: State,
        old_u: State,
        old_x: State,
        target: Target,
        u_target: _PullbackTarget,
    ) -> State:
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

        return State(out_x, out_lp, out_grad, new_u.extra)

    def _warp_pilot(self, pilot: PilotRun) -> PilotRun:
        shape = pilot.samples.shape
        flat_x = pilot.samples.reshape(-1, shape[2])
        flat_u, flat_log_det, _ = self.warp._inverse(flat_x)
        log_det = flat_log_det.reshape(pilot.log_prob.shape)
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


class _ComposedWarp(Warp):
    # x = outer(inner(u)).
    def __init__(self, outer: Warp, inner: Warp) -> None:
        self.outer, self.inner = outer, inner

    @property
    def ndim(self) -> int:
        return self.outer.ndim

    def u_to_x(self, u: npt.ArrayLike) -> FloatArray:
        return self._forward(np.asarray(u))[0]

    def x_to_u(self, x: npt.ArrayLike) -> FloatArray:
        return self._inverse(np.asarray(x))[0]

    def log_det_jacobian(self, u: npt.ArrayLike) -> FloatArray:
        return self._forward(np.asarray(u))[1]

    def grad_x_to_grad_u(self, x: npt.ArrayLike, grad_x: npt.ArrayLike) -> FloatArray:
        return cast(FloatArray, self._inverse(np.asarray(x), np.asarray(grad_x))[2])

    # What Pullback calls: each warp's values computed together, as the Gaussian block's are.
    def _forward(self, u: FloatArray) -> tuple[FloatArray, FloatArray, _Pull]:
        v, inner_det, inner_pull = self.inner._forward(u)
        x, outer_det, outer_pull = self.outer._forward(v)

        def pull(grad_x: FloatArray, rows: Any = slice(None)) -> FloatArray:
            return inner_pull(outer_pull(grad_x, rows), rows)

        return x, inner_det + outer_det, pull

    def _inverse(
        self, x: FloatArray, grad_x: FloatArray | None = None
    ) -> tuple[FloatArray, FloatArray, FloatArray | None]:
        v, outer_det, grad_v = self.outer._inverse(x, grad_x)
        u, inner_det, grad_u = self.inner._inverse(v, grad_v)
        return u, inner_det + outer_det, grad_u

    def __repr__(self) -> str:
        return f"ComposedWarp({self.outer!r}, {self.inner!r})"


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

    @property
    def _is_narrow(self) -> bool:
        return self._base._is_narrow

    @contextmanager
    def _nan_outside(self) -> Iterator[None]:
        with self._base._nan_outside():
            yield

    def log_prob(self, x: FloatArray) -> FloatArray:
        u = x
        if not len(u):
            return np.zeros(0, dtype=np.float64)
        x_pts, log_det, _ = self._warp._forward(u)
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
            # One copy of the batch, whose rows the cache keeps: a warp may return its input.
            x_pts = x_pts.copy()
            for row in range(len(u)):
                self._cache.setdefault(u[row].tobytes(), (x_pts[row], float(lp_x[row]), None))
        return lp_u

    def log_prob_and_grad(
        self, x: FloatArray, *, start: bool = False
    ) -> tuple[FloatArray, FloatArray]:
        u = x
        if not len(u):
            return np.zeros(0, dtype=np.float64), np.zeros((0, self._warp.ndim), dtype=np.float64)
        x_pts, log_det, pull = self._warp._forward(u)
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
            grad_u = pull(grad_x)
        elif inside.any():
            grad_u[inside] = pull(grad_x[inside], inside)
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
            x_pts, grad_x = x_pts.copy(), grad_x.copy()
            for row in range(len(u)):
                self._cache[u[row].tobytes()] = (x_pts[row], float(lp_x[row]), grad_x[row])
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
        u, _, pulled = kernel.warp._inverse(x, grad)
        grad = cast(FloatArray, pulled)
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
