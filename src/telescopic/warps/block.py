"""The warp of a block of coordinates that are jointly Gaussian given another."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.special import erfcx, log_ndtr, logsumexp, ndtri_exp

from telescopic._types import FloatArray, IndexArray, integer, real_array, vector
from telescopic.warps._base import _FusedWarp, _Pull

# The Gaussian block warp (#261, #268). A driver tail is Gaussian when |b| / sqrt(c) is at
# most _TAIL_Z, exponential otherwise; the mass of a cell is integrated by Gauss-Legendre.
_TAIL_Z = 100.0
_LEGENDRE_NODES, _LEGENDRE_WEIGHTS = np.polynomial.legendre.leggauss(8)
_LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)


class GaussianBlockWarp(_FusedWarp):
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
    this exact log determinant and score, so the pullback leaves the target invariant
    whatever the fit, and a poor fit changes how fast the chains move and meet. A fit that
    misses part of the mass, such as a second mode, can make pairs meet fast while the
    chains reach that part too rarely for a run to show it. In floating point, fields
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


def _field_columns(
    modes: FloatArray, factors: FloatArray, pattern: _Pattern, by_column: bool = False
) -> FloatArray:
    # The interpolated columns at the nodes: sum_i log L_ii, m, and in the layout of pattern
    # L_ij / L_ii below the diagonal of L, or L_ij / L_jj by column, and log L_ii on it.
    diagonal = np.diagonal(factors, axis1=1, axis2=2)
    log_diagonal = np.log(diagonal)
    unit = diagonal[:, None] if by_column else diagonal[:, :, None]
    entries = (factors / unit)[:, pattern.rows, pattern.cols]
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
