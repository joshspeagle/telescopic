"""Whether a Laplace block warp misses mass of the target."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

import numpy as np

from telescopic._types import BoolArray, FloatArray, IndexArray
from telescopic.warps._laplace_grid import _DROP, _RISE, _Built
from telescopic.warps._laplace_marginal import _Conditional, _Modes, _Surface

# Why a warp may miss mass, beside _RISES of the grid.
_OTHER = "the drivers' marginal has another maximum past the end of its grid"
_SECOND = "the block has more than one mode"
# The walk that follows a curved ridge past the grid, and the most mass it may find there.
_RIDGE_NODES = 40
_ASTRAY = 5e-3
# Other maxima count at most this many nats of Laplace mass below the first; one of the
# block, this many standard deviations from it, in the metric of its precision. How many ends
# of the search for a mode of the target are tried as starts.
_RIVAL = 10.0
_APART = 2.0
_ENDS = 8
# The walks from the maximum on the grid to points off it: how many, the cosine of the angle
# between two that count as one, their steps, and the most climbs from where they rose.
_WAYS = 6
_ALIKE = 0.8
_WALK = 8
_CLIMBS = 3


def _missed(
    built: _Built,
    points: FloatArray,
    ends: FloatArray,
    astray: float = _ASTRAY,
    rival: float = _RIVAL,
) -> str:
    # Why the target may have mass that the warp does not reach, which its own draws cannot
    # show, or ""; astray is the most that may lie on curves off the grid, and other
    # maxima of the drivers' marginal count where the log of their mass is at most rival below
    # that of the first.
    surface, axes, nodes = built.surface, built.warp.axes, built.warp._nodes
    ends = _distinct(surface, ends)
    missed = _other_mode(surface, points, ends, axes[:, 0]) or _other_drivers(
        surface, np.concatenate([points, ends]), axes, nodes, rival
    )
    if missed:
        return missed
    groups = built.warp.groups
    for group, grid in zip(groups, built.grids, strict=True):
        if len(group) == 1:
            continue
        t = np.stack(np.meshgrid(*(nodes[i] for i in group), indexing="ij"), axis=-1)
        t = t.reshape(-1, len(group))
        # One grid is checked along each driver. An axis of a group can move several drivers,
        # so a group is checked along its axes.
        if len(groups) == 1:
            missed = _ridge(surface, grid, surface.theta + t @ axes.T, astray)
        else:
            missed = _ridge(_within(surface, axes[:, group]), grid, t, astray)
        if missed:
            return missed
    return ""


class _Along(_Conditional):
    # The target given steps along some directions from a place of the drivers, and the block.
    def __init__(self, inner: _Conditional, origin: FloatArray, axes: FloatArray) -> None:
        self._inner, self._origin, self._axes = inner, origin, axes

    def follow(self, theta: FloatArray, near: _Modes) -> _Modes:
        return self._inner.follow(self._origin + theta @ self._axes.T, near)


def _within(surface: _Surface, axes: FloatArray) -> _Surface:
    # The marginal in steps along some of the grid's directions, the others at the maximum.
    k = axes.shape[1]
    along = _Along(surface.conditional, surface.theta, axes)
    return _Surface(along, np.zeros(k), surface.best, surface.fit, np.ones(k))


def _ridge(surface: _Surface, grid: _Modes, theta: FloatArray, astray: float) -> str:
    # Why the grid may miss mass that lies off its straight axes, or "". Where one driver sets
    # the width of another, the two form a funnel, and a straight line leaves its narrow end
    # sideways. So each driver is moved on past the grid with the others at their best.
    k = len(surface.theta)
    top = float(surface.best.log_marginal[0])
    held = theta[grid.found & (grid.log_marginal > top - _DROP)]
    for i in range(k):
        others = np.delete(np.arange(k), i)
        low, high = held[:, i].min(), held[:, i].max()
        step = (high - low) / 12
        start = _profile(surface, others)
        total, beyond = step, 0.0
        for end, sign in ((low, -1.0), (high, 1.0)):
            near, value, last = surface, start, start
            for _ in range(_RIDGE_NODES):
                moved = near.held(i, float(near.theta[i]) + sign * step)
                if not moved.best.found[0] or not moved.climb(others):
                    break
                near, last, value = moved, value, _profile(moved, others)
                mass = step * math.exp(min(value - start, 50.0))
                total += mass
                if sign * (near.theta[i] - end) > 0:
                    beyond += mass
                if value - start < -_DROP:
                    break
            fall = last - value
            if fall <= 0 and astray <= _ASTRAY:
                return "the drivers' marginal rises along a curve that leaves the grid"
            # Where more mass may lie off the grid, a walk that ends on a flat or rising place
            # counts it as ten more steps at that height.
            beyond += (
                step * math.exp(value - start) / (fall if astray <= _ASTRAY else max(fall, 0.1))
            )
        if beyond > astray * total:
            return "the drivers' marginal has mass on a curve that leaves the grid"
    return ""


def _profile(surface: _Surface, free: IndexArray) -> float:
    # The log marginal of the drivers that are not free, by Laplace's method over those.
    size = np.linalg.eigvalsh(surface.curvature[np.ix_(free, free)])
    log_det = np.log(np.maximum(size, 1e-300)).sum()
    return float(surface.best.log_marginal[0] - 0.5 * log_det)


def _distinct(surface: _Surface, ends: FloatArray) -> FloatArray:
    # The first few ends that lie more than a standard deviation from the others in some
    # coordinate, each with a point beside it: at a mode as flat as that of exp(-x^4) the
    # Hessian is 0, and Newton's method needs a start a little way off.
    conditional = surface.conditional
    scale = np.empty(ends.shape[1])
    scale[conditional.drivers] = surface.unit
    scale[conditional.block] = surface.best.scale[0]
    kept: list[FloatArray] = []
    for x in ends:
        if all((np.abs(x - y) > scale).any() for y in kept):
            kept.append(x)
        if len(kept) == _ENDS:
            break
    few = np.array(kept).reshape(-1, len(scale))
    return np.concatenate([few, few + 0.5 * scale])


def _other_mode(surface: _Surface, points: FloatArray, ends: FloatArray, axis: FloatArray) -> str:
    # Why the block may have a second mode, or "": Newton's method from the block of every
    # point and end at the drivers' maximum, and from that of half the points one standard
    # deviation to either side of it.
    block = surface.conditional.block
    for t, starts in (
        (0.0, np.concatenate([points, ends])),
        (-1.0, points[::2]),
        (1.0, points[1::2]),
    ):
        theta = surface.theta + t * axis
        main = surface(theta[None])
        if not main.found[0] or not len(starts):
            continue
        many = main.at(np.zeros(len(starts), dtype=np.intp))
        found = surface.conditional.follow(
            np.tile(theta, (len(starts), 1)), many._replace(mode=starts[:, block])
        )
        # In the metric of the first mode's precision: along a direction in which the block
        # hardly bends, Newton's method stops far from it in every coordinate's own units.
        apart = np.linalg.norm((found.mode - main.mode) @ main.factor[0], axis=1) > _APART
        rival = found.log_marginal > main.log_marginal[0] - _RIVAL
        if (found.found & apart & rival).any():
            return _SECOND
    return ""


def _ways(t: FloatArray) -> tuple[IndexArray, IndexArray]:
    # The rows of t that are the longest in each of a few directions, and for every row the
    # position among these, of those at least as long, of the one closest to it in direction.
    size = np.linalg.norm(t, axis=1)
    unit = t / np.maximum(size[:, None], 1e-300)
    kept: list[int] = []
    for i in np.argsort(-size, kind="stable"):
        if len(kept) < _WAYS and all(unit[i] @ unit[j] < _ALIKE for j in kept):
            kept.append(int(i))
    ways = np.array(kept, dtype=np.intp)
    return ways, np.argmax(
        np.where(size[ways] >= size[:, None], unit @ unit[ways].T, -2.0), axis=1
    )


def _other_drivers(
    surface: _Surface,
    starts: FloatArray,
    axes: FloatArray,
    nodes: Sequence[FloatArray],
    rival: float,
) -> str:
    # Whether the drivers' marginal has another maximum off the grid, or "". On a straight
    # walk from the maximum on it to the drivers of the farthest starts, the marginal rises
    # again beside another one. So does it at a start that the steps of those walks jump over,
    # seen from the step before it. A climb from the highest place after a rise finds it.
    conditional = surface.conditional
    low, high = np.array([(v[0], v[-1]) for v in nodes]).T
    inverse = np.linalg.inv(axes)
    top = float(surface.best.log_marginal[0])

    def off(theta: FloatArray) -> BoolArray:
        t = (theta - surface.theta) @ inverse.T
        out: BoolArray = ((t < low) | (t > high)).any(axis=1)
        return out

    theta = starts[:, conditional.drivers]
    theta = theta[off(theta)]
    if not len(theta):
        return ""
    t = (theta - surface.theta) @ inverse.T
    ways, way = _ways(t)
    reach = np.linalg.norm(t, axis=1) / np.linalg.norm(t[ways], axis=1)[way]
    kept = np.isin(np.arange(len(t)), ways)
    risen: list[_Surface] = []

    def visit(at: FloatArray, near: _Modes, lowest: FloatArray) -> _Modes:
        # The modes at some drivers from those before them; keeps the places after a rise.
        modes = conditional.follow(at, near)
        for i in np.flatnonzero(modes.found & (modes.log_marginal > lowest + _RISE)):
            place = modes.at(slice(i, i + 1))
            risen.append(_Surface(conditional, at[i], place, surface.fit, surface.unit))
        return modes

    live = np.arange(len(ways))
    near = surface.best.at(np.zeros(len(ways), dtype=np.intp))
    lowest = np.full(len(ways), top)
    # The last step goes past the start, so that it also sees a start on the near side of one.
    shares = np.linspace(0, 1.25, _WALK + 1)
    for before, share in itertools.pairwise(shares):
        between = np.flatnonzero((reach > before) & (reach <= share) & ~kept)
        position = np.searchsorted(live, way[between])
        known = np.isin(way[between], live)
        between, position = between[known], position[known]
        if len(between):
            visit(theta[between], near.at(position), lowest[position])
        near = visit(surface.theta + share * (theta[ways[live]] - surface.theta), near, lowest)
        lowest = np.minimum(lowest, near.log_marginal)[near.found]
        live, near = live[near.found], near.at(np.flatnonzero(near.found))
        if not len(live):
            break
    # Several rises may lead to one maximum, which counts once.
    ended: list[FloatArray] = []
    elsewhere, mass = 0, 0.0
    for climber in sorted(risen, key=lambda place: -float(place.best.log_marginal[0])):
        if elsewhere == _CLIMBS or len(ended) == 3 * _CLIMBS:
            break
        if _near(climber, ended, 3.0):
            continue
        there = climber.climb(until=lambda theta: not off(theta[None])[0])
        again = _near(climber, ended, 1.0)
        ended.append(climber.theta)
        if again:
            continue
        elsewhere += 1
        if off(climber.theta[None])[0]:
            mass += math.exp(min(_log_mass(climber, surface, there), 50.0))
            if mass > math.exp(-rival):
                return _OTHER
    return ""


def _near(place: _Surface, ends: list[FloatArray], units: float) -> bool:
    # Whether some end is closer than so many units of each driver.
    return any((np.abs(place.theta - end) < units * place.unit).all() for end in ends)


def _log_mass(other: _Surface, surface: _Surface, there: bool) -> float:
    # The log of the Laplace mass at another maximum over that at the first. Where a climb did
    # not get there, the curvature may be of either sign, and the difference in height counts.
    log_mass = float(other.best.log_marginal[0] - surface.best.log_marginal[0])
    sizes = [np.linalg.eigvalsh(each.curvature) for each in (surface, other)]
    if there and min(size[0] for size in sizes) > 0:
        log_mass += 0.5 * float(np.log(sizes[0]).sum() - np.log(sizes[1]).sum())
    return log_mass
