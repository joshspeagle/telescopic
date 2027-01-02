"""The warp of a block of coordinates that is close to Gaussian given a few drivers."""

from __future__ import annotations

import importlib
import itertools
import math
from collections.abc import Sequence
from typing import Any, NamedTuple, TypeAlias, cast

import numpy as np
import numpy.typing as npt
from scipy.special import ndtr, ndtri, stdtr, stdtrit

from telescopic._types import BoolArray, FloatArray, IndexArray, real_array, vector
from telescopic.warps._base import _FusedWarp, _Pull
from telescopic.warps._precision_sum import _Gaussian, _PrecisionSum
from telescopic.warps.block import _LOG_SQRT_2PI, _dot, _entries, _field_columns, _Pattern

# The degrees of freedom of the Student-t reference distribution, whose tails the fitted
# marginal of the drivers takes past the grid; the share of the reference in that marginal,
# which keeps the map invertible to rounding where the grid gives next to none, and is so small
# because the target loses its own tails in u where the share holds more; the nodes per driver
# of the fine grid that carries the marginal; and the depth, in nats below the maximum, to
# which deeper nodes are raised.
_TAIL_DF = 3.0
_FLOOR = 1e-6
_FINE_NODES = {1: 513, 2: 129, 3: 65, 4: 33}
_DEEPEST = 40.0
_TINY = float(np.finfo(np.float64).tiny)
_CHUNK_NUMBERS = 2**22
# The root mean square error, over all fields and nodes, left in a warp of the most drivers by
# keeping the main parts of its fields.
_LOST = 2e-3
# BLAS computes a matrix-vector product of so many entries in one thread.
_ONE_THREAD = 2**13
MAX_DRIVERS = len(_FINE_NODES)


class _Fields(NamedTuple):
    # At each point: sum_i log L_ii, m, L in the layout of the pattern, scale, the L_jj of
    # every entry of that layout, and whether m and L come from a sum of precisions.
    log_det: FloatArray
    mode: FloatArray
    factor: FloatArray
    scale: FloatArray
    summed: BoolArray

    def at(self, rows: Any) -> _Fields:
        return _Fields(
            self.log_det[rows],
            self.mode[rows],
            self.factor[rows],
            self.scale[rows],
            self.summed[rows],
        )


class _Edges(NamedTuple):
    # The edges of the cells of a grid of [0, 1], as distances from 0 and, in the reverse
    # order, from 1, and the cells' widths.
    below: FloatArray
    above: FloatArray
    width: FloatArray

    def place(
        self, v: FloatArray, upper: BoolArray | None = None
    ) -> tuple[IndexArray, FloatArray]:
        # The cell that holds the point at the distance v from 0, or from 1 where upper is
        # true, counted from that end, and how far through it the point is.
        last = len(self.width) - 1
        cell = np.minimum(np.searchsorted(self.below, v, side="right") - 1, last)
        share = (v - self.below[cell]) / self.width[cell]
        if upper is not None and upper.any():
            other = np.minimum(np.searchsorted(self.above, v, side="right") - 1, last)
            cell = np.where(upper, other, cell)
            share = np.where(upper, (v - self.above[other]) / self.width[::-1][other], share)
        return cell, np.minimum(share, 1.0)


class _Marginal(NamedTuple):
    # At each point t: v = F(t), the density of v given all of v but the last on the fine
    # grid of the last, the density of v, and log q(t).
    v: FloatArray
    last: FloatArray
    density: FloatArray
    log_density: FloatArray


class LaplaceBlockWarp(_FusedWarp):
    r"""Warp of a block that is close to Gaussian given a few drivers.

    In a hierarchical model the scales :math:`\theta` set how wide the other coordinates
    are. No single covariance then fits the whole target, but at each :math:`\theta` the
    others, the block :math:`\beta`, are close to a Gaussian with mean :math:`m(\theta)`
    and precision :math:`L(\theta) L(\theta)^\top`. The warp standardizes them,

    .. math::

        \theta = G(u_D), \qquad \beta = m(\theta) + L(\theta)^{-\top} u_R,

    with :math:`G` the inverse Rosenblatt transform of a fitted marginal
    :math:`q(\theta)`: one driver at a time is mapped through its conditional quantiles
    given those before it. The fields :math:`m` and :math:`L` interpolate their values on
    a grid of nodes. The Jacobian is block triangular,

    .. math::

        \log \lvert \det J_T(u) \rvert = \log \varphi(u_D) - \log q(\theta)
        - \sum_i \log L_{ii}(\theta),

    with :math:`\varphi` the standard normal density. The map is a bijection with this
    Jacobian at almost every point, whatever the quality of the fit, so a poor fit slows a
    :class:`Pullback` kernel and does not change the law that it leaves invariant. A fit
    that misses part of the mass, such as a second mode, can make pairs meet fast while the
    chains reach that part too rarely for a run to show it. The better the fit, the
    closer the pulled-back density is to :math:`\mathcal N(0, I)`.

    One grid over :math:`k` drivers has about :math:`12^k` nodes. With ``groups`` each
    group of the grid's directions has a grid of its own instead, so the nodes of all of
    them grow in proportion to :math:`k`. With :math:`t_g` the coordinates of a group,

    .. math::

        f(t) = f(0) + \sum_g \left[ f_g(t_g) - f(0) \right], \qquad
        q(t) = \prod_g q_g(t_g),

    for :math:`f` each of :math:`m`, :math:`\log L_{ii}` and :math:`L_{ij} / L_{jj}`. This is
    exact where the target is a product over the groups. Where groups of effects, with a scale
    each, share their mean or their data, it puts the effects of a small scale in the wrong
    place, since it adds the moves that the other scales give to them at its center. With
    ``add_precisions``, :math:`f` is :math:`P = L L^\top` and :math:`P m` for the block instead.
    This is exact at the nodes for such effects, and wherever the block's density is a product
    of Gaussian factors whose precision, and precision times mean, each depend on one
    :math:`t_g` at most. For that, no column of ``axes`` may move the drivers of two groups: one that
    moves a driver of a second group, however little, changes the whole precision of that
    driver's effects. The map stays a bijection with the Jacobian above in every case.

    Parameters
    ----------
    drivers : array_like of int, shape (k,)
        The drivers :math:`\theta`, different coordinates: 1 to 4, or with ``groups`` any
        number.
    center : array_like, shape (k,)
        The center :math:`c` of the drivers' grid.
    axes : array_like, shape (k, k)
        The invertible matrix :math:`A` of :math:`\theta = c + A t`, whose columns are
        the grid's directions.
    nodes : sequence of array_like
        The grid's nodes in :math:`t`, one strictly increasing vector of at least 3
        values for each driver.
    modes : array_like, shape (\*n, r), or a sequence of them
        :math:`m` at the nodes, with ``n`` the numbers of nodes; with ``groups``, one array
        for each group, at the nodes of its directions and at 0 in the others.
    factors : array_like, shape (\*n, r, r), or a sequence of them
        :math:`L` at the nodes, lower triangular with a positive diagonal; with ``groups``,
        one array for each group.
    log_marginal : array_like, shape (\*n), or a sequence of them
        The log of the drivers' marginal density at the nodes, up to a constant; with
        ``groups``, one array for each group. A value more than 40 below the largest counts
        as 40 below.
    block : array_like of int, shape (r,), optional
        The block's coordinates in the order of ``modes`` and ``factors``. By default
        every coordinate that is not a driver, in increasing order.
    groups : sequence of array_like of int, optional
        The columns of ``axes`` in each group: every one of them in one group, and 1 to 4 in
        each. Their nodes must include 0, where the groups' modes and factors must agree. By
        default one group of all.
    add_precisions : bool, optional
        With ``groups``, add the changes of :math:`L L^\top` and :math:`L L^\top m` over the
        groups, and not those of :math:`m` and :math:`L`. Where the sum of the precisions is not
        positive definite, those of :math:`m` and :math:`L` are added all the same. An
        evaluation at a point then takes of the order of :math:`r^3` operations. Between the
        nodes the sum loses the least to rounding and to the splines where the coordinates that
        the groups share come last in ``block``. False by default.

    Notes
    -----
    :math:`m`, :math:`\log L_{ii}` and :math:`L_{ij} / L_{jj}` are tensor-product
    splines in :math:`t`, constant past the grid's faces. They are cubic on a grid of one to
    three directions and quadratic on one of four, which takes 81 nodes per point.

    The marginal is tabulated on a second, finer grid, in :math:`v = F(t)`, with
    :math:`F` the distribution function of a Student-:math:`t_3` in each direction,
    centered at the marginal's mean there, with the marginal's standard deviation as its
    scale. (The standard deviation of this :math:`t_3` is :math:`\sqrt 3` times larger.)
    It takes its values from a spline of ``log_marginal`` of the same degree. Past a face
    of the grid the density of :math:`v` stays as on the face, so the marginal continues
    from there with the tails of the :math:`t_3`. Between the points of the fine grid the
    density of :math:`v` is multilinear, so its conditional distribution functions are
    quadratics, which invert in closed form. A uniform share of :math:`10^{-6}` in
    :math:`v` bounds it from below. The fine grid has 513 points for one direction, and 129,
    65 and 33 per direction for two, three and four, even in the sum of their ranks in
    :math:`t` and in :math:`v`, so that about half resolve the tails and half the bulk.

    Examples
    --------
    A funnel, whose coordinates past the first have the variance :math:`e^{x_0}`:

    >>> import numpy as np
    >>> from telescopic.warps import LaplaceBlockWarp
    >>> t = np.linspace(-4, 4, 9)
    >>> factors = np.exp(-1.5 * t)[:, None, None] * np.eye(2)
    >>> warp = LaplaceBlockWarp([0], [0.0], [[3.0]], [t], np.zeros((9, 2)), factors, -t**2 / 2)
    >>> x = warp.u_to_x([[1.0, 0.5, -0.5]])
    >>> bool(np.allclose(warp.x_to_u(x), [[1.0, 0.5, -0.5]]))
    True
    """

    def __init__(
        self,
        drivers: npt.ArrayLike,
        center: npt.ArrayLike,
        axes: npt.ArrayLike,
        nodes: Sequence[npt.ArrayLike],
        modes: npt.ArrayLike | Sequence[npt.ArrayLike],
        factors: npt.ArrayLike | Sequence[npt.ArrayLike],
        log_marginal: npt.ArrayLike | Sequence[npt.ArrayLike],
        block: npt.ArrayLike | None = None,
        groups: Sequence[npt.ArrayLike] | None = None,
        add_precisions: bool = False,
    ) -> None:
        drv = _integers("drivers", drivers)
        k = len(drv)
        if groups is None and not 1 <= k <= MAX_DRIVERS:
            raise ValueError(
                f"drivers must name 1 to {MAX_DRIVERS} coordinates, not {k}; give groups for more"
            )
        self.groups = _partition(groups, k)
        self._nodes = tuple(vector(f"nodes[{i}]", v) for i, v in enumerate(nodes))
        if len(self._nodes) != k or any(
            len(v) < 3 or not np.all(np.diff(v) > 0) for v in self._nodes
        ):
            raise ValueError(
                f"nodes must be {k} strictly increasing vectors of at least 3 values, one for "
                "each driver"
            )
        values: dict[str, Any] = {
            "modes": modes,
            "factors": factors,
            "log_marginal": log_marginal,
        }
        for name, each in values.items():
            if groups is None:
                values[name] = [each]
            elif not isinstance(each, Sequence) or len(each) != len(self.groups):
                raise ValueError(f"{name} must be a sequence of one array for each group")
        self._tables = [
            _table(
                "" if groups is None else f"[{g}]",
                tuple(len(self._nodes[i]) for i in group),
                *(each[g] for each in values.values()),
            )
            for g, group in enumerate(self.groups)
        ]
        r = self._tables[0].modes.shape[-1]
        if any(table.modes.shape[-1] != r for table in self._tables):
            raise ValueError("modes must have the same last dimension in every group")
        self.center = vector("center", center, k)
        self.axes = _finite("axes", axes, (k, k))
        # Each row has the units of its driver.
        size = np.abs(self.axes).max(axis=1, keepdims=True)
        if not (size > 0).all() or not np.linalg.cond(self.axes / size) < 1e15:
            raise ValueError(f"axes must be invertible, not {self.axes.tolist()}")
        self._inverse_axes = np.linalg.inv(self.axes / size) / size.T
        d = r + k
        if len(np.unique(drv)) != k or drv.min() < 0 or drv.max() >= d:
            raise ValueError(
                f"drivers must be different coordinates in [0, {d}), not {drv.tolist()}"
            )
        others = np.setdiff1d(np.arange(d), drv)
        order = others if block is None else _integers("block", block)
        if not np.array_equal(np.sort(order), others):
            raise ValueError(
                f"block must be every coordinate other than the drivers {drv.tolist()} once, "
                f"in any order, not {order.tolist()}"
            )
        self.drivers, self.block = drv, order
        self._log_det_axes = float(np.linalg.slogdet(self.axes)[1])
        flat = [table.factors.reshape(-1, r, r) for table in self._tables]
        entries = _entries(np.concatenate(flat))
        self.add_precisions = add_precisions
        if add_precisions:
            if groups is None:
                raise ValueError("add_precisions needs groups")
            entries = _filled(r, *entries)
        self._pattern = _Pattern(r, *entries)
        # A dense layout holds the zeros above the diagonal too, which need no spline.
        self._held = np.flatnonzero(self._pattern.rows >= self._pattern.cols)
        columns = [
            self._columns(table.modes.reshape(-1, r), each)
            for table, each in zip(self._tables, flat, strict=True)
        ]
        self._fields: _Spline | _Sum
        self._marginal: _DriverMarginal | _Product
        if groups is None:
            self._fields = self._spline(self._nodes, columns[0])
            self._marginal = _DriverMarginal(self._nodes, self._tables[0].log_marginal)
        else:
            self._fields = self._sum(columns)
            if add_precisions:
                held = self._pattern.rows[self._held], self._pattern.cols[self._held]
                self._precisions = _PrecisionSum(self._fields.center, *held, r)
            self._marginal = _Product(
                self.groups,
                [
                    _DriverMarginal([self._nodes[i] for i in group], table.log_marginal)
                    for group, table in zip(self.groups, self._tables, strict=True)
                ],
            )

    def _columns(self, modes: FloatArray, factors: FloatArray) -> FloatArray:
        # The fields that the splines hold: m, log L_ii and L_ij / L_jj. The last, the
        # coefficients of a regression among the block, change little where the block's scale
        # does.
        r = len(self.block)
        columns = _field_columns(modes, factors, self._pattern, by_column=True)
        return columns[:, np.concatenate([np.arange(1 + r), 1 + r + self._held])]

    def _spline(
        self, nodes: Sequence[FloatArray], columns: FloatArray, center: FloatArray | float = 0.0
    ) -> _Spline:
        # The spline through the columns at the nodes of one grid, less their values at a center.
        r = len(self.block)
        if len(nodes) < MAX_DRIVERS:
            return _TensorSpline(nodes, (columns - center).reshape(*(len(v) for v in nodes), -1))
        # Units in which a column's error is one of the pulled-back block.
        row, col = self._pattern.rows[self._held], self._pattern.cols[self._held]
        size = np.exp(columns[:, 1 + r :][:, row == col].mean(axis=0))
        unit = np.concatenate([[r], 1 / size, np.where(row == col, 1.0, size[row] / size[col])])
        return _LowRankSpline(nodes, columns - center, unit)

    def _sum(self, columns: list[FloatArray]) -> _Sum:
        # The sum over the groups of what each changes from the fields at t = 0.
        centers = []
        for group, each in zip(self.groups, columns, strict=True):
            zero = [np.flatnonzero(self._nodes[i] == 0) for i in group]
            if not all(len(i) for i in zero):
                raise ValueError("nodes must include 0 in every direction where groups are given")
            shape = [len(self._nodes[i]) for i in group]
            centers.append(each[np.ravel_multi_index([int(i[0]) for i in zero], shape)])
        size = np.maximum(np.abs(centers[0]), 1.0)
        if any((np.abs(each - centers[0]) > 1e-6 * size).any() for each in centers):
            raise ValueError("modes and factors must agree between the groups at the node 0")
        return _Sum(
            centers[0],
            self.groups,
            [
                self._spline([self._nodes[i] for i in group], each, own)
                for group, each, own in zip(self.groups, columns, centers, strict=True)
            ],
        )

    @property
    def ndim(self) -> int:
        return len(self.block) + len(self.drivers)

    def _forward(self, u: FloatArray) -> tuple[FloatArray, FloatArray, _Pull]:
        u_d = u[:, self.drivers]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            t = self._marginal.forward(u_d)
            fields = self._at(t)
            q = self._marginal.at(t)
            x = np.empty_like(u)
            x[:, self.drivers] = self.center + _dot(t[:, None, :], self.axes[None])
            x[:, self.block] = fields.mode + self._pattern.solve_upper(
                fields.factor, u[:, self.block]
            )
            log_det = self._log_det(u_d, q, fields)

        def pull(grad_x: FloatArray, rows: Any = slice(None)) -> FloatArray:
            return self._pull(
                x[rows],
                u_d[rows],
                t[rows],
                grad_x,
                fields.at(rows),
                _Marginal(*(f[rows] for f in q)),
            )

        return x, log_det, pull

    def _inverse(
        self, x: FloatArray, grad_x: FloatArray | None = None
    ) -> tuple[FloatArray, FloatArray, FloatArray | None]:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            t = _dot((x[:, self.drivers] - self.center)[:, None, :], self._inverse_axes[None])
            u_d = self._marginal.inverse(t)
            fields = self._at(t)
            q = self._marginal.at(t)
            u = np.empty_like(x)
            u[:, self.drivers] = u_d
            u[:, self.block] = self._pattern.times_upper(
                fields.factor, x[:, self.block] - fields.mode
            )
            log_det = self._log_det(u_d, q, fields)
            grad_u = None if grad_x is None else self._pull(x, u_d, t, grad_x, fields, q)
        return u, log_det, grad_u

    def _log_det(self, u_d: FloatArray, q: _Marginal, fields: _Fields) -> FloatArray:
        log_phi = -0.5 * _dot(u_d, u_d) - len(self.drivers) * _LOG_SQRT_2PI
        out: FloatArray = log_phi - q.log_density + self._log_det_axes - fields.log_det
        return out

    def _at(self, t: FloatArray) -> _Fields:
        if not self.add_precisions:
            return self._interpolated(self._fields(t))
        pattern, sums = self._pattern, cast(_Sum, self._fields)
        found = []
        for rows in self._precisions.chunks(len(t)):
            parts = sums.parts(t[rows])
            at, good = self._precisions.sum(parts)
            # In C order, as the columns come: the sums over a row's entries then do not depend
            # on the other rows.
            diagonal = np.diagonal(at.factor, axis1=1, axis2=2)
            entries = np.ascontiguousarray(at.factor[:, pattern.rows, pattern.cols])
            fields = _Fields(
                np.log(np.ascontiguousarray(diagonal)).sum(axis=1),
                at.mean,
                self._shaped(entries),
                np.ascontiguousarray(diagonal[:, pattern.cols]),
                good,
            )
            if not good.all():
                other = self._interpolated(sums.total([part[~good] for part in parts]))
                for field, value in zip(fields, other, strict=True):
                    field[~good] = value
            found.append(fields)
        return _Fields(*(np.concatenate(field) for field in zip(*found, strict=True)))

    def _interpolated(self, values: FloatArray) -> _Fields:
        # The fields from the columns that the splines hold.
        r, diagonal = len(self.block), self._pattern.diagonal
        entries = np.zeros((len(values), len(self._pattern.rows)))
        entries[:, self._held] = values[:, 1 + r :]
        scale = np.exp(entries[:, diagonal])[:, self._pattern.cols]
        entries[:, diagonal] = 1.0
        none = np.zeros(len(values), dtype=bool)
        return _Fields(
            values[:, 0], values[:, 1 : 1 + r], self._shaped(entries * scale), scale, none
        )

    def _shaped(self, factor: FloatArray) -> FloatArray:
        r = len(self.block)
        return factor.reshape(-1, r, r) if self._pattern.dense else factor

    def _pull(
        self,
        x: FloatArray,
        u_d: FloatArray,
        t: FloatArray,
        grad_x: FloatArray,
        fields: _Fields,
        q: _Marginal,
    ) -> FloatArray:
        # The score in u: L^-1 g for the block and, for the drivers, the gradient in t of
        # log pi(x(t, u_R)) - sum_i log L_ii - log q, taken through dt / du.
        # The fields enter it linearly in their slopes, so one contraction gives all of them.
        pattern = self._pattern
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            g_block = grad_x[:, self.block]
            a = pattern.solve_lower(fields.factor, g_block)
            w = x[:, self.block] - fields.mode
            grad_t = _dot(grad_x[:, self.drivers][:, None, :], self.axes.T[None])
            # The slope of -a^T L^T w, with L_ij = entries_ij L_jj.
            of_entries = -a[:, pattern.cols] * w[:, pattern.rows] * fields.scale
            of_entries[:, pattern.diagonal] = -a * pattern.times_upper(fields.factor, w)
            dual = np.concatenate(
                [np.full((len(t), 1), -1.0), g_block, of_entries[:, self._held]], axis=1
            )
            if fields.summed.any():
                plain, at = np.flatnonzero(~fields.summed), np.flatnonzero(fields.summed)
                grad_t[plain] += self._fields.gradient(t[plain], dual[plain])
                grad_t[at] += self._summed_gradient(t[at], a[at], w[at], fields.at(at))
            else:
                grad_t += self._fields.gradient(t, dual)
            grad_u = np.empty_like(grad_x)
            grad_u[:, self.block] = a
            grad_u[:, self.drivers] = self._marginal.pull(u_d, t, grad_t, q) - u_d
        return grad_u

    def _summed_gradient(
        self, t: FloatArray, a: FloatArray, w: FloatArray, fields: _Fields
    ) -> FloatArray:
        # The same gradient where m and L come from a sum of precisions.
        pattern, size, sums = self._pattern, len(self.block), cast(_Sum, self._fields)
        size += size % 2
        out = np.empty_like(t)
        u = pattern.times_upper(fields.factor, w)
        for rows in self._precisions.chunks(len(t)):
            factor = np.tile(np.eye(size), (len(t[rows]), 1, 1))
            factor[:, pattern.rows, pattern.cols] = fields.factor[rows].reshape(len(factor), -1)
            at = _Gaussian(fields.mode[rows], factor)
            duals = self._precisions.duals(sums.parts(t[rows]), at, a[rows], u[rows])
            out[rows] = sums.gradient(t[rows], duals)
        return out

    def __reduce__(self) -> tuple[type, tuple[Any, ...]]:
        # A pickle holds the values at the nodes; the splines are rebuilt on load.
        values: list[Any] = [list(each) for each in zip(*self._tables, strict=True)]
        whole = not isinstance(self._fields, _Sum)
        if whole:
            values = [each[0] for each in values]
        groups = None if whole else self.groups
        return (
            LaplaceBlockWarp,
            (
                self.drivers,
                self.center,
                self.axes,
                self._nodes,
                *values,
                self.block,
                groups,
                self.add_precisions,
            ),
        )

    def __repr__(self) -> str:
        shape = " + ".join(
            " x ".join(str(len(self._nodes[i])) for i in group) for group in self.groups
        )
        added = ", add_precisions=True" if self.add_precisions else ""
        return (
            f"LaplaceBlockWarp(drivers={self.drivers.tolist()}, ndim={self.ndim}, "
            f"nodes={shape}{added})"
        )


class _Table(NamedTuple):
    # The modes, the factors and the log marginal at the nodes of one group's grid.
    modes: FloatArray
    factors: FloatArray
    log_marginal: FloatArray


def _table(
    at: str,
    shape: tuple[int, ...],
    modes: npt.ArrayLike,
    factors: npt.ArrayLike,
    log_marginal: npt.ArrayLike,
) -> _Table:
    # The values of a group, checked; at is its place in the arguments, for the errors.
    m = _finite(f"modes{at}", modes, (*shape, None))
    r = m.shape[-1]
    chol = _finite(f"factors{at}", factors, (*shape, r, r))
    if np.any(np.triu(chol, 1)):
        raise ValueError("factors must be lower triangular, with zeros above the diagonal")
    if not np.all(np.diagonal(chol, axis1=-2, axis2=-1) > 0):
        raise ValueError("factors must have a positive diagonal")
    return _Table(m, chol, _finite(f"log_marginal{at}", log_marginal, shape))


def _partition(groups: Sequence[npt.ArrayLike] | None, k: int) -> tuple[IndexArray, ...]:
    # The columns of the axes in each group: one group of all by default.
    if groups is None:
        return (np.arange(k),)
    out = tuple(_integers(f"groups[{g}]", each) for g, each in enumerate(groups))
    if not out or not np.array_equal(np.sort(np.concatenate(out)), np.arange(k)):
        raise ValueError(f"groups must hold each of 0 to {k - 1} once")
    if not all(1 <= len(each) <= MAX_DRIVERS for each in out):
        raise ValueError(f"groups must hold 1 to {MAX_DRIVERS} directions each")
    return out


def _filled(r: int, rows: IndexArray, cols: IndexArray) -> tuple[IndexArray, IndexArray]:
    # The entries below the diagonal that the factor of a matrix with these entries has: those
    # of the matrix, and wherever two of a column's entries meet.
    held = np.zeros((r, r), dtype=bool)
    held[rows, cols] = True
    for j in range(r):
        below = np.flatnonzero(held[:, j])
        held[np.ix_(below, below)] |= np.tri(len(below), k=-1, dtype=bool)
    at, rest = np.nonzero(held.T)
    return rest, at


class _Sum:
    # Columns that are those at t = 0 and, for each group of the coordinates of t, the change
    # that its spline gives.
    def __init__(
        self, center: FloatArray, groups: Sequence[IndexArray], splines: Sequence[_Spline]
    ) -> None:
        self.center, self._parts = center, list(zip(groups, splines, strict=True))

    def parts(self, t: FloatArray) -> list[FloatArray]:
        """For each group, the columns where the coordinates of every other one are 0."""
        return [self.center + spline(t[:, group]) for group, spline in self._parts]

    def total(self, parts: list[FloatArray]) -> FloatArray:
        """The columns from the parts."""
        out: FloatArray = self.center + sum(part - self.center for part in parts)
        return out

    def __call__(self, t: FloatArray) -> FloatArray:
        out = np.tile(self.center, (len(t), 1))
        for group, spline in self._parts:
            out += spline(t[:, group])
        return out

    def gradient(self, t: FloatArray, dual: FloatArray | list[FloatArray]) -> FloatArray:
        """The gradient in t of the products of the columns with the rows of dual, or of each
        group's part with those of its own."""
        out = np.empty_like(t)
        for g, (group, spline) in enumerate(self._parts):
            own = dual[g] if isinstance(dual, list) else dual
            out[:, group] = spline.gradient(t[:, group], own)
        return out


class _Product:
    # The drivers' marginal that is a product over groups of the coordinates of t.
    def __init__(self, groups: Sequence[IndexArray], marginals: Sequence[_DriverMarginal]) -> None:
        self._parts = list(zip(groups, marginals, strict=True))
        # Where the parts of _Marginal.last of the groups after the first start.
        self._cuts = np.cumsum([_FINE_NODES[len(group)] for group in groups])[:-1]

    def forward(self, u: FloatArray) -> FloatArray:
        t = np.empty_like(u)
        for group, marginal in self._parts:
            t[:, group] = marginal.forward(u[:, group])
        return t

    def inverse(self, t: FloatArray) -> FloatArray:
        u = np.empty_like(t)
        for group, marginal in self._parts:
            u[:, group] = marginal.inverse(t[:, group])
        return u

    def at(self, t: FloatArray) -> _Marginal:
        parts = [marginal.at(t[:, group]) for group, marginal in self._parts]
        v, log_density = np.empty_like(t), np.zeros(len(t))
        for (group, _), part in zip(self._parts, parts, strict=True):
            v[:, group] = part.v
            log_density += part.log_density
        return _Marginal(
            v,
            np.concatenate([part.last for part in parts], axis=1),
            np.column_stack([part.density for part in parts]),
            log_density,
        )

    def pull(self, u: FloatArray, t: FloatArray, grad_t: FloatArray, q: _Marginal) -> FloatArray:
        out = np.empty_like(u)
        lasts = np.split(q.last, self._cuts, axis=1)
        for g, (group, marginal) in enumerate(self._parts):
            part = _Marginal(q.v[:, group], lasts[g], q.density[:, g], q.log_density)
            out[:, group] = marginal.pull(u[:, group], t[:, group], grad_t[:, group], part)
        return out


class _TensorSpline:
    # A tensor-product spline of columns at the nodes of a grid, constant past the grid's faces:
    # cubic, and quadratic with 4 axes, whose products then take 81 nodes instead of 256.
    # Each axis's basis is evaluated whole, since a grid has few nodes; the products are taken
    # one point at a time, so that a row's bits do not depend on the batch. Rows have an even
    # length, since the bits of BLAS can depend on whether a row starts at a multiple of 16 bytes.
    def __init__(self, nodes: Sequence[FloatArray], values: FloatArray) -> None:
        from scipy.interpolate import BSpline, make_interp_spline  # it imports scipy.optimize

        self._ends = [(v[0], v[-1]) for v in nodes]
        self._bases = []
        for i, v in enumerate(nodes):
            degree = min(2 if len(nodes) > 3 else 3, len(v) - 1)
            spline = make_interp_spline(v, np.moveaxis(values, i, 0), k=degree)
            values = np.moveaxis(spline.c, 0, i)
            basis = BSpline(spline.t, np.eye(len(v)), spline.k)
            self._bases.append((basis, basis.derivative()))
        self._n = values.shape[-1]
        self._coef = _even(np.ascontiguousarray(values.reshape(-1, self._n)))

    def on_grid(self, points: Sequence[FloatArray]) -> FloatArray:
        # The first column at every point of the grid of the given values of each axis.
        values = self._coef[:, 0].reshape([basis.c.shape[0] for basis, _ in self._bases])
        for i, ((low, high), (basis, _)) in enumerate(zip(self._ends, self._bases, strict=True)):
            at = basis(np.clip(points[i], low, high))
            values = np.moveaxis(np.tensordot(at, values, axes=(1, i)), 0, i)
        return values

    def __call__(self, t: FloatArray) -> FloatArray:
        out = np.empty((len(t), self._n))
        for rows in self._chunks(len(t), t.shape[1]):
            bases, at = self._local(t[rows])
            weights = _even(_products([value for value, _ in bases]))
            out[rows] = np.matmul(weights[:, None, :], self._coef[at])[:, 0, : self._n]
        return out

    def gradient(self, t: FloatArray, dual: FloatArray) -> FloatArray:
        """The gradient in t of the products of the columns with the rows of dual."""
        out = np.empty_like(t)
        for rows in self._chunks(*t.shape):
            bases, at = self._local(t[rows])
            along = np.matmul(self._coef[at], _even(dual[rows])[:, :, None])[:, :, 0]
            for i in range(t.shape[1]):
                weights = _products([each[int(i == j)] for j, each in enumerate(bases)])
                out[rows, i] = _dot(_even(weights), along)
        return out

    def _chunks(self, n: int, k: int) -> list[slice]:
        size = max(1, _CHUNK_NUMBERS // ((self._bases[0][0].k + 1) ** k * self._coef.shape[1]))
        return [slice(start, start + size) for start in range(0, n, size)]

    def _local(self, t: FloatArray) -> tuple[list[tuple[FloatArray, FloatArray]], IndexArray]:
        # For each axis, the basis functions that are not zero in the interval of each point,
        # and their derivatives, 0 past the grid; and the rows of the coefficients that their
        # products take.
        bases, at = [], np.zeros((len(t), 1), dtype=np.intp)
        for i, ((low, high), (basis, slope)) in enumerate(
            zip(self._ends, self._bases, strict=True)
        ):
            inside = np.clip(np.nan_to_num(t[:, i], nan=low), low, high)
            degree, count = basis.k, basis.c.shape[0]
            first = np.searchsorted(basis.t[degree + 1 : count], inside, side="right")
            local = first[:, None] + np.arange(degree + 1)
            values = np.take_along_axis(basis(inside), local, axis=1)
            slopes = np.take_along_axis(slope(inside), local, axis=1)
            slopes[inside != t[:, i]] = 0.0
            bases.append((values, slopes))
            at = (at[:, :, None] * count + local[:, None, :]).reshape(len(t), -1)
        return bases, _even(at)


class _LowRankSpline:
    # A tensor-product spline of many columns through their principal components over the
    # nodes, as many as leave a root mean square error of _LOST, each column in its unit. A
    # product of the columns is the same as that of the originals where it is 0 at every node,
    # so the sum of the factors' log diagonals stays that of its parts.
    def __init__(self, nodes: Sequence[FloatArray], values: FloatArray, unit: FloatArray) -> None:
        self._mean = values.mean(axis=0)
        # One BLAS thread, since the last bits depend on their number: the warp that a worker
        # process loads is the same.
        threadpool_limits = importlib.import_module("threadpoolctl").threadpool_limits
        with threadpool_limits(1):
            left, size, right = np.linalg.svd((values - self._mean) / unit, full_matrices=False)
        lost = np.sqrt(np.cumsum(size[::-1] ** 2)[::-1] / values.size)
        kept = max(1, int((lost > _LOST).sum()))
        # In pieces so small that BLAS does not share a product among threads, whose number
        # would change its last bits.
        self._n = values.shape[1]
        width = max(2, _ONE_THREAD // kept // 2 * 2)
        pieces = np.zeros((kept + kept % 2, -(-self._n // width) * width))
        pieces[:kept, : self._n] = right[:kept] * unit
        self._pieces = np.ascontiguousarray(
            pieces.reshape(len(pieces), -1, width).transpose(1, 0, 2)
        )
        self._spline = _TensorSpline(
            nodes, (left[:, :kept] * size[:kept]).reshape(*(len(v) for v in nodes), kept)
        )

    def __call__(self, t: FloatArray) -> FloatArray:
        parts = np.matmul(_even(self._spline(t))[:, None, None, :], self._pieces)
        out: FloatArray = self._mean + parts.reshape(len(t), -1)[:, : self._n]
        return out

    def gradient(self, t: FloatArray, dual: FloatArray) -> FloatArray:
        """The gradient in t of the products of the columns with the rows of dual."""
        n_pieces, _, width = self._pieces.shape
        padded = np.zeros((len(t), n_pieces * width))
        padded[:, : self._n] = dual
        parts = np.matmul(self._pieces, padded.reshape(len(t), n_pieces, width, 1))
        return self._spline.gradient(t, parts[..., 0].sum(axis=1))


_Spline: TypeAlias = _TensorSpline | _LowRankSpline


def _even(rows: npt.NDArray[Any]) -> npt.NDArray[Any]:
    # The rows, with a last entry of 0 where their length is odd.
    return np.pad(rows, ((0, 0), (0, 1))) if rows.shape[1] % 2 else rows


def _products(factors: list[FloatArray]) -> FloatArray:
    # Every product of one column of each factor, the last factor's column changing fastest.
    out = factors[0]
    for each in factors[1:]:
        out = (out[:, :, None] * each[:, None, :]).reshape(len(out), -1)
    return out


class _DriverMarginal:
    # The drivers' marginal q(t) and the map between it and N(0, I). In v = F(t), one
    # Student-t distribution function per axis, the density is multilinear between the
    # points of a fine grid of [0, 1]^k. self._joint[i] holds the joint density of v_0..v_i
    # there, so the distribution function of v_i given those before it is the integral of
    # a function that is linear in each cell.
    def __init__(self, nodes: Sequence[FloatArray], log_marginal: FloatArray) -> None:
        k = len(nodes)
        n = _FINE_NODES[k]
        # Nodes far below the maximum are raised to a floor that still holds no mass: a spline
        # through a fall of many more nats, as at a wall, overshoots beside it.
        top = float(log_marginal.max())
        spline = _TensorSpline(nodes, np.maximum(log_marginal, top - _DEEPEST)[..., None])
        # The mean and the width along each axis, from points as dense as the nodes, so that a
        # node far out does not leave the bulk between two of them.
        m = min(65, n)
        fine = [np.interp(np.linspace(0, len(v) - 1, m), np.arange(len(v)), v) for v in nodes]
        mass = np.exp(self._on_grid(spline, fine) - top)
        for i, v in enumerate(fine):
            mass *= np.gradient(v).reshape([-1 if j == i else 1 for j in range(k)])
        self._location, self._scale = np.empty(k), np.empty(k)
        for i, v in enumerate(fine):
            p = mass.sum(axis=tuple(j for j in range(k) if j != i))
            p /= p.sum()
            self._location[i] = p @ v
            self._scale[i] = math.sqrt(p @ (v - self._location[i]) ** 2)
        points = [self._fine_points(i, v[0], v[-1], n - 2) for i, v in enumerate(nodes)]
        log_ratio = self._on_grid(spline, points)
        for i, t in enumerate(points):
            shape = [-1 if j == i else 1 for j in range(k)]
            log_ratio = log_ratio - self._log_reference(t, i).reshape(shape)
        # Past a face of the grid the ratio to the reference stays as on the face.
        density = np.pad(np.exp(log_ratio - log_ratio.max()), 1, mode="edge")
        self._edges = [self._edges_of(i, t) for i, t in enumerate(points)]
        joint = [density]
        for edges in self._edges[::-1]:
            values = joint[0]
            joint.insert(0, 0.5 * (values[..., 1:] + values[..., :-1]) @ edges.width)
        total = float(joint[0])
        self._joint = [(1 - _FLOOR) * p / total + _FLOOR for p in joint[1:]]

    @staticmethod
    def _on_grid(spline: _TensorSpline, points: Sequence[FloatArray]) -> FloatArray:
        # With one BLAS thread, since the last bits depend on their number: the warp that a
        # worker process loads is the same.
        with importlib.import_module("threadpoolctl").threadpool_limits(1):
            return spline.on_grid(points)

    def _fine_points(self, i: int, low: float, high: float, n: int) -> FloatArray:
        # From face to face, even in the sum of their ranks in t and in v: about half resolve
        # the tails, and half the bulk where a long tail stretches the grid.
        t = np.linspace(low, high, 4097)
        v = stdtr(_TAIL_DF, (t - self._location[i]) / self._scale[i])
        rank = (t - low) / (high - low) + (v - v[0]) / (v[-1] - v[0])
        points: FloatArray = np.interp(np.linspace(0, rank[-1], n), rank, t)
        return points

    def _edges_of(self, i: int, t: FloatArray) -> _Edges:
        # Each distance from the end of [0, 1] that is nearer, so that both tails keep their
        # precision.
        z = (t - self._location[i]) / self._scale[i]
        below = np.concatenate([[0.0], stdtr(_TAIL_DF, z), [1.0]])
        above = np.concatenate([[1.0], stdtr(_TAIL_DF, -z), [0.0]])
        width = np.where(below[1:] < 0.5, np.diff(below), -np.diff(above))
        return _Edges(below, above[::-1], width)

    def _log_reference(self, t: FloatArray, i: int) -> FloatArray:
        z = (t - self._location[i]) / self._scale[i]
        constant = math.lgamma((_TAIL_DF + 1) / 2) - math.lgamma(_TAIL_DF / 2)
        constant -= 0.5 * math.log(_TAIL_DF * math.pi) + math.log(self._scale[i])
        out: FloatArray = constant - 0.5 * (_TAIL_DF + 1) * np.log1p(z * z / _TAIL_DF)
        return out

    def _v(self, t: FloatArray) -> FloatArray:
        # A point that is not finite keeps its NaN in the reference density.
        v: FloatArray = np.nan_to_num(stdtr(_TAIL_DF, (t - self._location) / self._scale), nan=0.5)
        return np.clip(v, _TINY, 1.0)

    def _slice(self, i: int, v: FloatArray, along: int | None = None) -> FloatArray:
        # The joint density of v_0..v_i on the grid of v_i, at the values v of those before
        # it, or its derivative along one of them: shape (len(v), n).
        joint = self._joint[i]
        if i == 0:
            return np.broadcast_to(joint, (len(v), len(joint)))
        places = [self._edges[j].place(v[:, j]) for j in range(i)]
        out = np.zeros((len(v), joint.shape[-1]))
        for corner in itertools.product((0, 1), repeat=i):
            weight = np.ones(len(v))
            for j, up in enumerate(corner):
                cell, share = places[j]
                if j == along:
                    weight = weight * (1 if up else -1) / self._edges[j].width[cell]
                else:
                    weight = weight * (share if up else 1 - share)
            at = tuple(cell + up for (cell, _), up in zip(places, corner, strict=True))
            out += weight[:, None] * joint[at]
        return out

    def _areas(self, i: int, values: FloatArray, upper: BoolArray) -> tuple[FloatArray, ...]:
        # The values on the grid of v_i and its cells' widths, in rows from above where upper
        # is true, and the integral from that end to the far edge of each cell.
        width = self._edges[i].width
        turned = upper[:, None]
        values = np.where(turned, values[:, ::-1], values)
        widths = np.where(turned, width[::-1], width)
        return values, widths, np.cumsum(0.5 * (values[:, 1:] + values[:, :-1]) * widths, axis=1)

    def _below(
        self, i: int, values: FloatArray, v: FloatArray, upper: BoolArray
    ) -> tuple[FloatArray, FloatArray]:
        # The integrals of the function of v_i that is linear between values, over the length v
        # from the lower end, or from the upper one, and over the whole.
        rows = np.arange(len(v))
        values, widths, areas = self._areas(i, values, upper)
        cell, share = self._edges[i].place(v, upper)
        low, high = values[rows, cell], values[rows, cell + 1]
        area = 0.5 * share * widths[rows, cell] * (2 * low + (high - low) * share)
        return np.where(cell > 0, areas[rows, cell - 1], 0.0) + area, areas[:, -1]

    def _value(self, i: int, values: FloatArray, v: FloatArray) -> FloatArray:
        # The function of v_i that is linear between values, at v.
        rows = np.arange(len(v))
        cell, share = self._edges[i].place(v)
        low, high = values[rows, cell], values[rows, cell + 1]
        out: FloatArray = low + (high - low) * share
        return out

    def forward(self, u: FloatArray) -> FloatArray:
        # t of u: the inverse of each conditional distribution function in turn, from the side
        # of the smaller tail, so that both tails keep their precision.
        n, k = u.shape
        v, t, rows = np.empty_like(u), np.empty_like(u), np.arange(n)
        for i in range(k):
            upper = u[:, i] > 0
            f, widths, areas = self._areas(i, self._slice(i, v), upper)
            want = np.nan_to_num(ndtr(-np.abs(u[:, i])), nan=0.5) * areas[:, -1]
            cell = np.minimum((areas <= want[:, None]).sum(axis=1), areas.shape[1] - 1)
            rest = want - np.where(cell > 0, areas[rows, cell - 1], 0.0)
            low, slope = f[rows, cell], (f[rows, cell + 1] - f[rows, cell]) / widths[rows, cell]
            root = np.sqrt(np.maximum(low * low + 2 * slope * rest, 0.0))
            start = np.where(upper, self._edges[i].above[cell], self._edges[i].below[cell])
            tail = np.clip(start + 2 * rest / (low + root), _TINY, 1.0)
            v[:, i] = np.where(upper, 1 - tail, tail)
            z = _quantile(tail)
            t[:, i] = self._location[i] + self._scale[i] * np.where(upper, -z, z)
        t[np.isnan(u)] = np.nan
        return t

    def inverse(self, t: FloatArray) -> FloatArray:
        z = (t - self._location) / self._scale
        v = self._v(t)
        u = np.empty_like(v)
        for i in range(v.shape[1]):
            upper = z[:, i] > 0
            tail = np.maximum(np.nan_to_num(stdtr(_TAIL_DF, -np.abs(z[:, i])), nan=0.5), _TINY)
            below, total = self._below(i, self._slice(i, v), tail, upper)
            small = ndtri(np.minimum(below / total, 1.0))
            u[:, i] = np.where(upper, -small, small)
        u[np.isnan(t)] = np.nan
        return u

    def at(self, t: FloatArray) -> _Marginal:
        v = self._v(t)
        k = v.shape[1]
        last = self._slice(k - 1, v)
        density = self._value(k - 1, last, v[:, -1])
        log_density: FloatArray = np.log(density)
        for i in range(k):
            log_density = log_density + self._log_reference(t[:, i], i)
        return _Marginal(v, last, density, log_density)

    def pull(self, u: FloatArray, t: FloatArray, grad_t: FloatArray, q: _Marginal) -> FloatArray:
        # (dt / du)^T (grad_t - grad log q): u = Phi^-1(w) and w_i = F_i(v_i | v_0..v_{i-1}),
        # so dw / dv is lower triangular and the transposed system is solved from the last
        # driver to the first.
        v, last, density = q.v, q.last, q.density
        k = v.shape[1]
        z = (t - self._location) / self._scale
        dv_dt = np.stack([np.exp(self._log_reference(t[:, i], i)) for i in range(k)], axis=1)
        grad_log_q = -(_TAIL_DF + 1) * z / (_TAIL_DF + z * z) / self._scale
        rows, cell = np.arange(len(v)), self._edges[-1].place(v[:, -1])[0]
        slope = (last[rows, cell + 1] - last[rows, cell]) / self._edges[-1].width[cell]
        for i in range(k):
            along = slope if i == k - 1 else self._value(k - 1, self._slice(k - 1, v, i), v[:, -1])
            grad_log_q[:, i] += along / density * dv_dt[:, i]
        right = (grad_t - grad_log_q) / dv_dt
        lower = np.zeros((len(v), k, k))
        up = np.zeros(len(v), dtype=bool)
        for i in range(k):
            f = last if i == k - 1 else self._slice(i, v)
            below, total = self._below(i, f, v[:, i], up)
            lower[:, i, i] = self._value(i, f, v[:, i]) / total
            for j in range(i):
                change, whole = self._below(i, self._slice(i, v, j), v[:, i], up)
                lower[:, i, j] = (change - below / total * whole) / total
        for i in range(k - 1, -1, -1):
            for j in range(i + 1, k):
                right[:, i] -= lower[:, j, i] * right[:, j]
            right[:, i] /= lower[:, i, i]
        out: FloatArray = right * np.exp(-0.5 * u * u - _LOG_SQRT_2PI)
        return out


def _quantile(p: FloatArray) -> FloatArray:
    # The quantiles of the t_3 in its left tail, whose distribution function is
    # 2 sqrt(3) / (pi |z|^3) far out, where SciPy's quantiles lose their digits. Those of
    # SciPy 1.12 are off by 1e-8, which a Newton step takes to rounding.
    far = p < 1e-100
    near = np.where(far, 0.25, p)
    z: FloatArray = stdtrit(_TAIL_DF, near)
    miss = stdtr(_TAIL_DF, z) - near
    density = 2 / (math.pi * math.sqrt(3) * (1 + z * z / 3) ** 2)
    z = np.where(np.abs(miss) > 1e-12 * near, z - miss / density, z)
    return np.where(far, -np.cbrt(2 * math.sqrt(3) / (math.pi * p)), z)


def _integers(name: str, values: npt.ArrayLike) -> IndexArray:
    array = real_array(name, values, "a vector of integers", dtype=None)
    if array.ndim != 1 or array.dtype.kind not in "iu":
        raise TypeError(f"{name} must be a vector of integers")
    return array.astype(np.intp)


def _finite(name: str, values: npt.ArrayLike, shape: tuple[int | None, ...]) -> FloatArray:
    text = ", ".join("r" if n is None else str(n) for n in shape)
    array: FloatArray = real_array(name, values, f"real numbers of shape ({text})")
    if array.ndim != len(shape) or any(
        n is not None and n != m for n, m in zip(shape, array.shape, strict=True)
    ):
        raise ValueError(f"{name} must have shape ({text}), not {array.shape}")
    if array.size == 0 or not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite and not empty")
    return array
