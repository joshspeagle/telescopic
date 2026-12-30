"""The grid of a set of drivers and the warp interpolated from it."""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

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
# deviations, and its growth in a long tail; the most mass that may lie past an end. The grid
# of four drivers was refined on the motorcycle model of telescopic.testsuite: from first steps
# of 1.5 that grow by 1.4, its warp's independent draws were accepted half as often, and again
# where its corners ended at 12 nats.
_DROP = 12.0
_CORNER = 18.0
_SIDE_NODES = 14
_FIRST_STEP = {1: 1.0, 2: 1.0, 3: 1.2, 4: 1.2}
_STEP_GROWTH = {1: 1.4, 2: 1.4, 3: 1.4, 4: 1.15}
_BEYOND = 5e-4
# The most numbers in the factors of a grid, 1 GB of them.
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


def _axis(
    surface: _Surface, direction: FloatArray, first: float, growth: float, allowed: float
) -> _Side:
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
                step *= growth
            elif last - value > 4:
                step = max(step / growth, 0.5)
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
    # The block at the nodes of the tensor grid, each from its neighbor toward the center;
    # where a node is not computed or has no mode, that neighbor's fields.
    k = len(surface.theta)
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
    # The warp of one set of drivers and its fit, with the grid it interpolates and which nodes
    # of it were tried.
    surface: _Surface
    grid: _Modes
    wanted: BoolArray
    warp: LaplaceBlockWarp
    fit: _Fit

    def __str__(self) -> str:
        drivers = ", ".join(str(int(i)) for i in self.warp.drivers)
        missing = int((self.wanted & ~self.grid.found).sum())
        return (
            f"{len(self.warp.block)} coordinates close to Gaussian given "
            f"coordinate{'s' if len(self.warp.drivers) > 1 else ''} {drivers}; "
            f"{self.fit.effective:.0%} of {_WARP_DRAWS} independent draws of the fit are "
            f"effective and {self.fit.acceptance:.0%} accepted; {missing} of "
            f"{int(self.wanted.sum())} grid nodes without a mode"
        )


def _build(surface: _Surface, rng: np.random.Generator, allowed: float = _BEYOND) -> _Built | str:
    # The warp of one set of drivers, or why there is none. At most about the mass allowed may lie
    # past an end of the grid that comes early.
    # Along the first axis every driver follows the first one; along the next, the first
    # stays and the others follow the second, and so on. The driver found first, whose tail
    # is the longest in a hierarchical model, keeps an axis of its own.
    unit = surface.unit
    size, vectors = np.linalg.eigh(surface.curvature * np.outer(unit, unit))
    # A direction in which the marginal hardly bends, or beside one in which it bends 1e12 times
    # as much, gets a finite step all the same.
    size = np.maximum(size, max(0.02, 1e-12 * float(size[-1])))
    axes = unit[:, None] * np.linalg.cholesky((vectors / size) @ vectors.T)
    k = len(axes)
    sides = [
        _axis(surface, axes[:, i], _FIRST_STEP[k], _STEP_GROWTH[k], allowed) for i in range(k)
    ]
    unsure = [side.unsure for side in sides if side.unsure]
    if _RISES in unsure:
        return _RISES
    # The curvature at a flat maximum, as of exp(-x^4), gives steps past all the mass.
    if any(np.sum(side.values > -_DROP) < 3 for side in sides):
        return "the drivers' marginal has mass at fewer than 3 nodes along a direction"
    if unsure:
        return unsure[0]
    if math.prod(len(side.nodes) for side in sides) * len(surface.conditional.block) ** 2 > _MOST:
        return "the drivers' marginal has tails so long that its grid would not fit in memory"
    grid, wanted = _grid(surface, sides, axes)
    nodes = [side.nodes for side in sides]
    warp = _warp(surface, axes, nodes, grid)
    u = rng.standard_normal((_WARP_DRAWS, warp.ndim))
    pulled = _PullbackTarget(surface.conditional.target, warp, cache=False)
    normal = MultivariateT(np.zeros(warp.ndim), np.eye(warp.ndim), df=None)
    fit = _measure(pulled, normal, u)
    return _Built(surface, grid, wanted, warp, fit)


def _warp(
    surface: _Surface, axes: FloatArray, nodes: list[FloatArray], grid: _Modes
) -> LaplaceBlockWarp:
    # The warp through the grid, its block in the order that leaves the factors sparsest.
    r = len(surface.conditional.block)
    order, factors = np.arange(r), grid.factor
    sparse = _sparse_order(factors)
    if sparse is not None:
        order = sparse[0]
        precision = factors @ factors.transpose(0, 2, 1)
        factors = np.linalg.cholesky(precision[:, order][:, :, order])
    shape = tuple(len(v) for v in nodes)
    return LaplaceBlockWarp(
        surface.conditional.drivers,
        surface.theta,
        axes,
        nodes,
        grid.mode[:, order].reshape(*shape, r),
        _drop_noise(factors).reshape(*shape, r, r),
        grid.log_marginal.reshape(shape),
        surface.conditional.block[order],
    )


def _drop_noise(factors: FloatArray) -> FloatArray:
    # Entries that are rounding of the differences at every node, set to zero.
    # L_ij / L_ii has no units, whatever those of the coordinates.
    size = np.abs(factors / np.diagonal(factors, axis1=1, axis2=2)[:, :, None]).max(axis=0)
    return np.where(size > 1e-6, factors, 0.0)
