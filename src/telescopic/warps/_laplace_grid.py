"""The grid of a set of drivers and the warp interpolated from it."""

from __future__ import annotations

import functools
import math
from itertools import chain, combinations, product
from typing import NamedTuple

import numpy as np

from telescopic._linalg import symmetric_eigen
from telescopic._types import BoolArray, FloatArray, IndexArray
from telescopic.kernels.independence import MultivariateT
from telescopic.warps._block_detect import _sparse_order
from telescopic.warps._laplace_marginal import _Fit, _measure, _Modes, _Surface
from telescopic.warps.laplace import LaplaceBlockWarp
from telescopic.warps.pullback import _PullbackTarget

# The draws that measure a warp.
_WARP_DRAWS = 1024
# The grid: a side ends this many nats below the maximum of the marginal, and a corner about
# that many; the most nodes of a side; the first step, by the number of drivers, in standard
# deviations, and its growth in a long tail; the most mass that may lie past an end. On the
# motorcycle model of telescopic.testsuite, independent draws of a warp of four drivers were
# accepted half as often where the corners ended at 12 nats.
_DROP = 12.0
_CORNER = 18.0
_SIDE_NODES = 14
_FIRST_STEP = {1: 1.0, 2: 1.0, 3: 1.2}
_STEP_GROWTH = 1.4
_BEYOND = 5e-4
# The drivers' directions split into groups, each with a grid of its own: two are in one group
# where, at this many standard deviations along both, the mean square of what the sum of their
# own changes leaves out is more than this, in nats.
_CORNERS = 1.5
_INTERACT = 0.05
# An interaction below this leaves nothing to gain. Where the block is not Gaussian, the error of
# the modes that Newton's method finds is up to about 1e-4 of it.
_NONE = 1e-6
# The most numbers in the factors of a grid, 1 GB of them. The warp takes several times that
# while it is built.
_MOST = 2**27
# The looks past an end, each 1.25 times as far out, and the rise that shows other mass.
_LOOKS = 12
_RISE = 1.0
_RISES = "the drivers' marginal rises again past the end of its grid"


class _Side(NamedTuple):
    # The nodes along one direction from the maximum, the log marginal at them relative to it,
    # and why the marginal's mass past an end is not known to be negligible, or "".
    nodes: FloatArray
    values: FloatArray
    unsure: str


def _axis(surface: _Surface, direction: FloatArray, first: float, allowed: float) -> _Side:
    top = float(surface.best.log_marginal[0])
    nodes, values, unsure = [0.0], [0.0], ""

    def at(t: float, near: _Modes) -> _Modes:
        return surface.conditional.follow((surface.theta + t * direction)[None], near)

    def ends(value: float, slope: float, mass: float = _BEYOND) -> bool:
        # An exponential tail of the last slope holds exp(value) / slope past the end.
        return slope > 0 and value - math.log(slope) < math.log(mass)

    for sign in (-1.0, 1.0):
        t, step, last, slope, near = 0.0, first, 0.0, 0.0, surface.best
        for _ in range(_SIDE_NODES):
            modes = at(t + sign * step, near)
            if not modes.found[0]:
                step /= 2
                if step < 0.2:
                    break
                continue
            t += sign * step
            near, value = modes, float(modes.log_marginal[0]) - top
            slope = (last - value) / step
            nodes.append(t)
            values.append(value)
            if value < -_DROP and ends(value, slope):
                break
            if last - value < 1:
                step *= _STEP_GROWTH
            elif last - value > 4:
                step = max(step / _STEP_GROWTH, 0.5)
            last = value
        value = values[-1]
        if not ends(value, slope, allowed):
            unsure = (
                f"the drivers' marginal has fallen only {-value:.3g} nats where the block's mode "
                "is last found, and the mass past it is not known"
            )
        # The marginal can rise again: a look farther out, for as long as there is a mode.
        for _ in range(_LOOKS):
            t *= 1.25
            near = at(t, near)
            if not near.found[0]:
                break
            if near.log_marginal[0] - top > value + _RISE:
                unsure = _RISES
                break
        if unsure == _RISES:
            break
    order = np.argsort(nodes)
    return _Side(np.array(nodes)[order], np.array(values)[order], unsure)


def _grid(surface: _Surface, sides: list[_Side], axes: FloatArray) -> tuple[_Modes, BoolArray]:
    # The block at the nodes of the tensor grid of some of the axes, each from its neighbor
    # toward the center; where a node is not computed or has no mode, that neighbor's fields.
    k = len(sides)
    nodes = [side.nodes for side in sides]
    shape = tuple(len(v) for v in nodes)
    index = np.indices(shape).reshape(k, -1).T
    center = np.array([int(np.flatnonzero(v == 0)[0]) for v in nodes])
    t = np.column_stack([v[index[:, i]] for i, v in enumerate(nodes)])
    along = np.sum([side.values[index[:, i]] for i, side in enumerate(sides)], axis=0)
    top = float(surface.best.log_marginal[0])
    n, r = len(index), len(surface.conditional.block)
    grid = _Modes(
        np.empty((n, r)), np.empty((n, r, r)), np.full(n, -np.inf), np.zeros(n, dtype=bool)
    )
    away = index - center
    distance = np.abs(away).sum(axis=1)
    wanted = distance == 0
    toward = index.copy()
    farthest = np.argmax(np.abs(away), axis=1)
    rows = np.arange(n)
    toward[rows, farthest] -= np.sign(away[rows, farthest])
    parent: IndexArray = np.asarray(np.ravel_multi_index(tuple(toward.T), shape))
    # The height of the marginal over its maximum: that found, or expected from the height of the
    # neighbor and the fall along the axes from it. Where one driver sets the width of another, a
    # corner lies far higher than the falls along the axes from the center add up to.
    height, fall = np.zeros(n), along - along[parent]
    for ring in range(distance.max() + 1):
        cells = np.flatnonzero(distance == ring)
        if ring == 0:
            for field, value in zip(grid, surface.best, strict=True):
                field[cells] = value
            continue
        for field in grid[:2]:
            field[cells] = field[parent[cells]]
        height[cells] = height[parent[cells]] + fall[cells]
        wanted[cells] = height[cells] > -_CORNER
        cells = cells[wanted[cells]]
        if not len(cells):
            continue
        found = surface.conditional.follow(surface.theta + t[cells] @ axes.T, grid.at(cells))
        good = cells[found.found]
        for field, value in zip(grid, found, strict=True):
            field[good] = value[found.found]
        height[good] = grid.log_marginal[good] - top
    # A node left out lies at most as high as its neighbors' fall suggests.
    floor = min(-2 * _DROP, float(height[grid.found].min()))
    grid.log_marginal[~grid.found] = top + np.minimum(height[~grid.found], floor)
    return grid, wanted


class _Built(NamedTuple):
    # The warp of one set of drivers and its fit, with the grid of each group that it
    # interpolates and how many of its nodes were tried.
    surface: _Surface
    grids: list[_Modes]
    wanted: int
    warp: LaplaceBlockWarp
    fit: _Fit

    def __str__(self) -> str:
        drivers = ", ".join(str(int(i)) for i in self.warp.drivers)
        missing = self.wanted - sum(int(grid.found.sum()) for grid in self.grids)
        return (
            f"{len(self.warp.block)} coordinates close to Gaussian given "
            f"coordinate{'s' if len(self.warp.drivers) > 1 else ''} {drivers}; "
            f"{self.fit.effective:.0%} of {_WARP_DRAWS} independent draws of the fit are "
            f"effective and {self.fit.acceptance:.0%} accepted; {missing} of "
            f"{self.wanted} grid nodes without a mode"
        )


def _axes(surface: _Surface) -> FloatArray:
    # The directions of the grid, in columns of one standard deviation each.
    # Along the first axis every driver follows the first one; along the next, the first
    # stays and the others follow the second, and so on. In the search from a mode the first is
    # the driver found first, whose tail is the longest in a hierarchical model.
    unit = surface.unit
    size, vectors = symmetric_eigen(surface.curvature * np.outer(unit, unit))
    # A direction in which the marginal hardly bends, or beside one in which it bends 1e12 times
    # as much, gets a finite step all the same.
    size = np.maximum(size, max(0.02, 1e-12 * float(size[-1])))
    out: FloatArray = unit[:, None] * np.linalg.cholesky((vectors / size) @ vectors.T)
    return out


class _Grids:
    # The grids of one set of drivers, from the maximum of their marginal, each computed once:
    # warps of the same drivers with other groups of their axes share most of them. What the
    # groups give adds up in the modes and factors, or with add_precisions in the precisions,
    # which is exact where each factor of the target has the drivers of one group at most. An
    # axis of a group then moves no other driver: one that did, however little, would change the
    # whole precision of that driver's effects, of which little is left where it is large.
    def __init__(
        self, surface: _Surface, allowed: float = _BEYOND, add_precisions: bool = False
    ) -> None:
        # At most about the mass allowed may lie past an end of a side that comes early.
        self.surface, self._allowed, self.add_precisions = surface, allowed, add_precisions
        self._axes = _axes(surface)
        self._sides: dict[tuple[bytes, float], _Side] = {}
        self._grids: dict[tuple[int, ...], tuple[_Modes, int]] = {}

    def axes(self, group: list[int]) -> FloatArray:
        """The directions of a group's grid, in columns."""
        if not self.add_precisions:
            return self._axes[:, group]
        out = np.zeros((len(self._axes), len(group)))
        rows = self._axes[group]
        out[group] = np.linalg.cholesky(rows @ rows.T)
        return out

    @functools.cached_property
    def apart(self) -> FloatArray:
        """How much each two axes interact where what the groups give adds up."""
        return _interactions(self)

    def sides(self, group: list[int]) -> list[_Side]:
        """The nodes along each axis of a group."""
        first, out = _FIRST_STEP[len(group)], []
        for axis in self.axes(group).T:
            key = axis.tobytes(), first
            if key not in self._sides:
                self._sides[key] = _axis(self.surface, axis, first, self._allowed)
            out.append(self._sides[key])
        return out

    def grid(self, group: list[int]) -> tuple[_Modes, int]:
        """The block at the nodes of a group's grid, and how many of them were tried."""
        key = tuple(group)
        if key not in self._grids:
            grid, tried = _grid(self.surface, self.sides(group), self.axes(group))
            self._grids[key] = grid, int(tried.sum())
        return self._grids[key]


def _closer(surface: _Surface, allowed: float, most: int) -> _Grids:
    # The grids whose sum is the closer one: that of the precisions, or that of the modes and
    # factors, which costs less to add up. Two axes that interact by 1 or more share a grid if
    # they can, and count as 1, but what stays apart in groups of at most so many axes may not be
    # worse. An interaction far below _INTERACT still tells the two apart: on a model of two
    # crossed effects, the draws of the first were 88% effective and those of the second 41%,
    # which was off by 1e-4 here.
    grids = _Grids(surface, allowed)
    if len(surface.theta) > 1 and grids.apart.max() > _NONE:
        other = _Grids(surface, allowed, add_precisions=True)
        closer = np.minimum(other.apart, 1).sum() < np.minimum(grids.apart, 1).sum()
        if closer and _left(other.apart, most) <= max(_left(grids.apart, most), 3 * _INTERACT):
            return other
    return grids


def _left(apart: FloatArray, most: int) -> float:
    # The interaction that is left between the groups.
    inside = sum(float(apart[np.ix_(group, group)].sum()) for group in _groups(apart, most))
    return (float(apart.sum()) - inside) / 2


def _groups(apart: FloatArray, most: int) -> list[list[int]]:
    # The axes in groups of at most so many: the pairs that interact most first.
    groups = [[i] for i in range(len(apart))]
    while True:
        joined = [
            (float(apart[np.ix_(a, b)].max()), a, b)
            for a, b in combinations(groups, 2)
            if len(a) + len(b) <= most
        ]
        strongest, a, b = max(joined, key=lambda each: each[0], default=(0.0, [], []))
        if strongest <= _INTERACT:
            return sorted(groups)
        groups = [each for each in groups if each not in (a, b)] + [sorted(a + b)]


def _interactions(grids: _Grids) -> FloatArray:
    # For each two axes, how far the block and the log marginal at the corners between them are
    # from the sums of their changes along either axis: the mean over the four corners of the
    # squared error of the log marginal and twice the Kullback-Leibler divergence of the block's
    # Gaussian from that of the sums, about the variance of the log weights that they cost. A
    # corner, or an axis, without a mode says nothing of the error and counts as 1, which puts
    # the two on one grid; one corner counts as at most 25, so that it cannot hide the rest.
    surface, k = grids.surface, len(grids.surface.theta)
    axes = np.hstack([grids.axes([i]) for i in range(k)])
    out = np.zeros((k, k))
    # The two ways along each axis, as far as there is a mode.
    ways = np.concatenate([-axes.T, axes.T])
    steps = np.zeros(2 * k)
    along = surface.best.at(np.zeros(2 * k, dtype=np.intp))
    for step in (_CORNERS, _CORNERS / 1.5, _CORNERS / 2.25):
        left = np.flatnonzero(steps == 0)
        if not len(left):
            break
        modes = surface(surface.theta + step * ways[left])
        steps[left[modes.found]] = step
        for field, value in zip(along, modes, strict=True):
            field[left[modes.found]] = value[modes.found]
    for i, j in combinations(range(k), 2):
        total = 0.0
        for one, two in product((i, i + k), (j, j + k)):
            lost = 1.0
            if steps[one] and steps[two]:
                theta = surface.theta + steps[one] * ways[one] + steps[two] * ways[two]
                first, second = (along.at(slice(at, at + 1)) for at in (one, two))
                corner = surface.conditional.follow(theta[None], first)
                if corner.found[0]:
                    places = surface.best, first, second, corner
                    lost = _sum_error(*places, grids.add_precisions)
            total += min(lost, 25.0)
        out[i, j] = out[j, i] = total / 4
    return out


def _sum_error(
    center: _Modes, one: _Modes, two: _Modes, corner: _Modes, add_precisions: bool
) -> float:
    # The error at a corner of the sum of the changes from the center to two places.
    if add_precisions:
        here, *others = (each.factor[0] @ each.factor[0].T for each in (center, one, two))
        try:
            factor = np.linalg.cholesky(sum(others) - here)
        except np.linalg.LinAlgError:
            return math.inf
        # The modes are taken from that at the center, whose slope is then 0.
        slope = sum(
            precision @ (each.mode[0] - center.mode[0])
            for precision, each in zip(others, (one, two), strict=True)
        )
        mode = center.mode[0] + np.linalg.solve(factor.T, np.linalg.solve(factor, slope))
    else:

        def fields(modes: _Modes) -> tuple[FloatArray, FloatArray, FloatArray]:
            diagonal = np.diagonal(modes.factor[0])
            return modes.mode[0], np.log(diagonal), modes.factor[0] / diagonal

        mode, log_diagonal, entries = (
            a + b - c for a, b, c in zip(fields(one), fields(two), fields(center), strict=True)
        )
        factor = entries * np.exp(log_diagonal)
    turned = np.linalg.solve(corner.factor[0], factor)
    shift = (corner.mode[0] - mode) @ factor
    log_ratio = np.log(np.diagonal(factor) / np.diagonal(corner.factor[0]))
    divergence = 0.5 * (np.sum(turned**2) - len(mode) + shift @ shift) - log_ratio.sum()
    height = one.log_marginal + two.log_marginal - center.log_marginal - corner.log_marginal
    return float(height[0] ** 2 + 2 * divergence)


def _build(
    grids: _Grids, rng: np.random.Generator, groups: list[list[int]] | None = None
) -> _Built | str:
    # The warp of one set of drivers, or why there is none. groups splits the axes into groups
    # with a grid of their own each; by default one grid holds them all.
    surface = grids.surface
    split = [list(range(len(surface.theta)))] if groups is None else groups
    sides = [grids.sides(group) for group in split]
    every = list(chain.from_iterable(sides))
    unsure = [side.unsure for side in every if side.unsure]
    if _RISES in unsure:
        return _RISES
    # The curvature at a flat maximum, as of exp(-x^4), gives steps past all the mass.
    if any(np.sum(side.values > -_DROP) < 3 for side in every):
        return "the drivers' marginal has mass at fewer than 3 nodes along a direction"
    if unsure:
        return unsure[0]
    size = sum(math.prod(len(side.nodes) for side in each) for each in sides)
    if size * len(surface.conditional.block) ** 2 > _MOST:
        return "the drivers' marginal has tails so long that its grid would not fit in memory"
    found = [grids.grid(group) for group in split]
    warp = _warp(grids, split, [grid for grid, _ in found])
    u = rng.standard_normal((_WARP_DRAWS, warp.ndim))
    pulled = _PullbackTarget(surface.conditional.target, warp, cache=False)
    normal = MultivariateT(np.zeros(warp.ndim), np.eye(warp.ndim), df=None)
    fit = _measure(pulled, normal, u)
    return _Built(surface, [grid for grid, _ in found], sum(n for _, n in found), warp, fit)


def _warp(grids: _Grids, groups: list[list[int]], modes: list[_Modes]) -> LaplaceBlockWarp:
    # The warp through the modes at each group's nodes, its block in the order that leaves the
    # factors sparsest.
    surface = grids.surface
    r = len(surface.conditional.block)
    order, factors = np.arange(r), np.concatenate([grid.factor for grid in modes])
    sparse = _sparse_order(factors)
    if sparse is not None:
        order = sparse[0]
        precision = factors @ factors.transpose(0, 2, 1)
        factors = np.linalg.cholesky(precision[:, order][:, :, order])
    ends = np.cumsum([len(grid.found) for grid in modes])
    nodes: dict[int, FloatArray] = {}
    axes = np.empty((len(surface.theta),) * 2)
    values: list[tuple[FloatArray, FloatArray, FloatArray]] = []
    for group, grid, factor in zip(
        groups, modes, np.split(_drop_noise(factors), ends[:-1]), strict=True
    ):
        sides = grids.sides(group)
        nodes.update((i, side.nodes) for i, side in zip(group, sides, strict=True))
        axes[:, group] = grids.axes(group)
        shape = tuple(len(side.nodes) for side in sides)
        values.append(
            (
                grid.mode[:, order].reshape(*shape, r),
                factor.reshape(*shape, r, r),
                grid.log_marginal.reshape(shape),
            )
        )
    args = (
        surface.conditional.drivers,
        surface.theta,
        axes,
        [nodes[i] for i in sorted(nodes)],
    )
    block = surface.conditional.block[order]
    if len(groups) == 1:
        return LaplaceBlockWarp(*args, *values[0], block)
    mode, chol, height = ([each[i] for each in values] for i in range(3))
    return LaplaceBlockWarp(*args, mode, chol, height, block, groups, grids.add_precisions)


def _drop_noise(factors: FloatArray) -> FloatArray:
    # Entries that are rounding of the differences at every node, set to zero.
    # L_ij / L_ii has no units, whatever those of the coordinates.
    size = np.abs(factors / np.diagonal(factors, axis1=1, axis2=2)[:, :, None]).max(axis=0)
    return np.where(size > 1e-6, factors, 0.0)
