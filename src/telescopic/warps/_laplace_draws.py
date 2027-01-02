"""The drivers of a nearly Gaussian block from draws near the target's bulk."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from telescopic._linalg import symmetric_eigen
from telescopic._types import FloatArray, IndexArray
from telescopic.target import Target
from telescopic.warps._laplace_grid import (
    _INTERACT,
    _MOST,
    _RISES,
    _build,
    _Built,
    _Grids,
    _groups,
    _left,
)
from telescopic.warps._laplace_marginal import (
    _NO_FIT,
    _Conditional,
    _Fit,
    _Surface,
)
from telescopic.warps._laplace_missed import _OTHER, _missed
from telescopic.warps.laplace import LaplaceBlockWarp

# The differences of the gradients that give the curvatures and their slopes, as a share of the
# draws' spread: the second ones of a float32 gradient are rounding with a tenth of it.
_NUDGE = 1e-2
# A coordinate can be a driver if fixing it takes at least this much, on average over the draws,
# off the variances of the log curvatures of the others, in all. An effect of independent groups
# takes off nothing given their scales. The variance of one log curvature counts as at most the
# second of these at a draw, where the curvature may lie near 0.
_LEAST = 0.05
_LARGE = 4.0
# Draws of two warps that are accepted at rates closer than this factor count as equal where the
# number of drivers is chosen.
_NEAR = 1.05
# Of the two ways to add up grids, the one that leaves so many times the interaction of the other
# between its groups is not tried, nor is a second one where the draws of the first are accepted
# at a rate within a factor of 1.1 of 1. Of 194 random models the first rule decided 1 in 4, and
# 2 of those wrongly, where the other way was accepted more than _NEAR times as often.
_CLEARLY = 4.0
_ENOUGH = 1.1
# The most axes that the search puts on one grid. A grid of four took 830,000 gradients on the
# motorcycle model of telescopic.testsuite and did not raise the rate of two grids of two.
_MOST_JOINED = 3
# The climb to the maximum of the drivers' marginal starts at one of so many draws, those of
# highest density, and the warps of so many sets are checked for mass that they miss.
_TRIED = 8
_CHECKED = 3
# The drivers that are tried without a warp before a kernel that serves without one is taken. On
# the item response model of telescopic.testsuite no set of up to 23 of its many weak scales
# gives one, and the search for it took more gradients than all the rest of the run.
_FEW = 4
# The most mass that may lie on curves off the grid. The kernel's own steps follow such a
# curve, so this mass costs time.
_CURVED = 0.1
# The most mass, relative to that of the maximum, that may lie past an end of a side that comes
# early, or at other maxima off the grid. A side ends early where rounding hides the block's
# mode, as at a small scale of a centered model. Without this allowance the right drivers were
# refused there, and a worse warp of one driver more took their place.
_ALLOWED = 1e-2


def _laplace_block_from_draws(
    target: Target,
    draws: FloatArray,
    seen: FloatArray,
    rng: np.random.Generator,
    soon: Callable[[], bool] = lambda: False,
) -> tuple[LaplaceBlockWarp | None, str, _Fit]:
    # The warp of as many drivers as it takes, or None, with the reason and its fit. The draws
    # are near the bulk of the target, as after a warm-up; the checks look for mass that the warp
    # misses from the points seen. soon says whether pairs meet soon without a warp: where 1, 2
    # and 4 of more than 8 drivers give none, the search then ends. Its gradients are not counted
    # in the reason.
    spread = draws.std(axis=0)
    if not np.all(spread > 0):
        return None, "a coordinate of the draws has no spread", _NO_FIT
    with target._nan_outside():
        grads = target.n_grad
        order = _drivers(target, draws, spread)
        if not order:
            return None, "no coordinate is seen to change the curvature of the others", _NO_FIT
        highest = draws[np.argsort(-target.log_prob(draws), kind="stable")[:_TRIED]]
        seed = int(rng.integers(2**63))
        grids: dict[int, list[_Grids]] = {}
        rate: dict[int, float] = {}

        def measure(k: int) -> None:
            # How often, in logs and up to a constant, a settled chain accepts independent draws
            # of the warp of the first k drivers, with grids for one axis or two, which cost
            # little. The draws are the same for every k.
            some = np.sort(np.array(order[:k], dtype=np.intp))
            surface = _highest(target, some, highest, spread)
            rate[k] = -math.inf
            if surface is not None:
                grids[k] = [_Grids(surface, _ALLOWED, each) for each in (False, True)]
                built = _closer(grids[k], seed, 2)
                if not isinstance(built, str):
                    rate[k] = built.fit.log_overlap

        def pairs_meet() -> bool:
            # Runs kernels, for which a NaN is an error as elsewhere.
            nonlocal grads
            before = target.n_grad
            with target._nan_outside(False):
                meet = soon()
            grads += target.n_grad - before
            return meet

        # Twice as many drivers each time, for as long as the rate rises.
        k, top = 1, -math.inf
        measure(k)
        while k < len(order) and (top == -math.inf or rate[k] > top + math.log(_NEAR)):
            # Where the next set holds all drivers, it decides: where each sets the scale of a
            # group of its own, fewer seldom give a warp.
            nothing = top == rate[k] == -math.inf
            if nothing and k >= _FEW and len(order) > 2 * k and pairs_meet():
                why = f"up to {k} drivers give no warp, and pairs meet soon without one"
                return None, why, _NO_FIT
            top, k = rate[k], min(2 * k, len(order))
            measure(k)
        # The fewest whose rate is as good as the best, by bisection.
        enough = max(rate.values()) - math.log(_NEAR)
        high = min(k for k in rate if rate[k] >= enough)
        low = max((k for k in rate if k < high), default=0)
        while high - low > 1:
            middle = (low + high) // 2
            measure(middle)
            if rate[middle] >= max(rate.values()) - math.log(_NEAR):
                high = middle
            else:
                low = middle
        why = "the drivers leave the others no mode"
        # The set chosen first, then the others by that rate.
        for k in sorted(grids, key=lambda k: (k != high, -rate[k]))[:_CHECKED]:
            built = _closer(grids[k], seed, _MOST_JOINED)
            if isinstance(built, str):
                found = built
            else:
                found = _missed(built, seen, seen[:0], _CURVED, -math.log(_ALLOWED))
                if not found:
                    cost = target.n_grad - grads
                    return built.warp, f"{built}; {cost:,} gradient evaluations", built.fit
            if k == high or high not in grids:
                why = found
            if found in (_RISES, _OTHER):
                # The mass is far from here, and a warp of other drivers misses it too.
                break
    return None, why, _NO_FIT


def _closer(grids: list[_Grids], seed: int, largest: int) -> _Built | str:
    # The warp whose modes and factors add up over groups of axes, or the one whose precisions
    # do, by the rate at which a settled chain accepts their draws. The one that leaves less
    # interaction between its groups comes first, or has the smaller grids where neither leaves
    # more than _INTERACT. The other is not tried where it leaves _CLEARLY times as much or
    # more, where the rate of the first is high enough, or where both are one and the same grid.
    if len(grids[0].surface.theta) == 1:
        return _joined(grids[0], seed, largest)
    groups = [_groups(each.apart, largest) for each in grids]
    left = [max(_left(grids[i].apart, groups[i]), _INTERACT) for i in range(2)]
    one, two = sorted(range(2), key=lambda i: (left[i], max(map(len, groups[i]))))
    first = _joined(grids[one], seed, largest)
    if first == _RISES:
        return first
    if not isinstance(first, str) and (
        left[two] >= _CLEARLY * left[one]
        or first.fit.acceptance * _ENOUGH >= 1
        or len(groups[0]) == len(groups[1]) == 1
    ):
        return first
    second = _joined(grids[two], seed, largest)
    if second == _RISES:
        return second
    if isinstance(second, str):
        return first
    if isinstance(first, str) or second.fit.log_overlap > first.fit.log_overlap:
        return second
    return first


def _joined(grids: _Grids, seed: int, largest: int) -> _Built | str:
    # The warp whose grids hold the axes that interact, in groups of at most the largest, or of
    # fewer where there is no such warp. The rate at which draws of a warp are accepted does not
    # say whether its axes may be apart: on the pilots model of telescopic.testsuite, with the
    # modes and factors added up, it was 0.81 with each on its own, and the runs missed 40% of
    # the lowest 5% of a scale. The draws are the same for every grouping.
    for most in range(largest, 0, -1):
        built = _build(grids, np.random.default_rng(seed), _groups(grids.apart, most))
        if not isinstance(built, str):
            break
    return built


def _drivers(target: Target, draws: FloatArray, spread: FloatArray) -> list[int]:
    # The coordinates that set the scales of the others, in the order of how much each adds. The
    # measure is what varies of the log curvatures of the coordinates that are not drivers, given
    # the drivers: the sum of their variances, each to first order under the Gaussian with the
    # Hessian at a draw, over the draws. Each next driver is the one whose value takes the most
    # off it. They are at most half of the coordinates, and as many as the climb to their
    # marginal's maximum can hold in memory.
    d = draws.shape[1]
    hessian, slopes = _curvatures(target, draws[:: 1 + 7 * draws.size * d // _MOST], spread)
    size = np.maximum(np.abs(np.diagonal(hessian, axis1=1, axis2=2)), 1e-3)
    slopes /= size[:, :, None]
    # The covariance of the coordinates at each draw, and of the log curvatures with them. A
    # direction in which the density hardly bends, or bends up as along the ridge on which a
    # scale and its effects grow together, counts as wide as the draws are.
    values, vectors = symmetric_eigen(hessian)
    cov = (vectors / np.maximum(values, 1.0)[:, None, :]) @ vectors.transpose(0, 2, 1)
    cross = slopes @ cov
    variance = (cross * slopes).sum(axis=2)
    drivers: list[int] = []
    every = np.arange(d)
    while len(drivers) < d // 2 and len(size):
        k = len(drivers) + 1
        if (k * (k + 1) + 1) * (d - k) ** 2 > _MOST:
            break
        # Given a coordinate, its own log curvature no longer counts.
        width = np.maximum(np.diagonal(cov, axis1=1, axis2=2), 1e-300)
        given = np.minimum(cross**2 / width[:, None, :], _LARGE)
        own = np.minimum(variance, _LARGE)
        given[:, every, every] = 0.0
        off = given.sum(axis=1).mean(axis=0)
        off[drivers] = 0.0
        gains = np.where(off >= _LEAST, off + own.mean(axis=0), 0.0)
        best = int(np.argmax(gains))
        if gains[best] == 0:
            break
        drivers.append(best)
        along, slope = cov[:, best] / width[:, best, None], cross[:, :, best].copy()
        variance -= slope**2 / width[:, best, None]
        cross -= slope[:, :, None] * along[:, None, :]
        cov -= cov[:, :, best, None] * along[:, None, :]
        variance[:, best] = cross[:, best] = 0.0
    return drivers


def _curvatures(
    target: Target, draws: FloatArray, spread: FloatArray
) -> tuple[FloatArray, FloatArray]:
    # The negative Hessian at each draw, in units of the spread, and the derivatives of each
    # entry of its diagonal, in rows, along every coordinate: the first and second differences
    # of the same gradients. Draws at which they are not finite, and those next to an edge of
    # the support, are left out.
    d = len(spread)
    steps = np.diag(_NUDGE * spread)
    hessian, slopes = np.empty((2, len(draws), d, d))
    with np.errstate(over="ignore", invalid="ignore"):
        for i, x in enumerate(draws):
            points = np.concatenate([x + steps, x - steps, x[None]])
            zeroed = target.n_grad_zeroed
            log_prob, grad = target.log_prob_and_grad(points)
            if np.any(log_prob == -math.inf) or target.n_grad_zeroed > zeroed:
                grad = np.full_like(grad, np.nan)  # the target gives 0 there
            up, down, here = np.split(grad * spread, [d, 2 * d])
            first = (down - up) / (2 * _NUDGE)
            hessian[i] = (first + first.T) / 2
            slopes[i] = (2 * here - up - down) / _NUDGE**2
    usable = (np.isfinite(hessian) & np.isfinite(slopes)).all(axis=(1, 2))
    return hessian[usable], slopes[usable]


def _highest(
    target: Target, drivers: IndexArray, starts: FloatArray, spread: FloatArray
) -> _Surface | None:
    # The maximum of the drivers' marginal, climbed to from the first of the starts at which the
    # block has a mode, or None where it has none at any.
    conditional = _Conditional(target, drivers, len(spread))
    block = conditional.block
    for x in starts:
        modes = conditional.modes(x[None, drivers], x[None, block], spread[None, block])
        if modes.found[0]:
            surface = _Surface(conditional, x[drivers], modes, _NO_FIT, spread[drivers])
            surface.climb()
            return surface
    return None
