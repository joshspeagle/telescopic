"""The drivers of a nearly Gaussian block from draws near the target's bulk."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterator
from itertools import combinations

import numpy as np

from telescopic._types import FloatArray
from telescopic.target import Target
from telescopic.warps._laplace_detect import _FIT_DRAWS, _GOOD, _WELL, _curvature_change
from telescopic.warps._laplace_grid import _build, _Built
from telescopic.warps._laplace_marginal import _NO_FIT, _Conditional, _Fit, _regressions, _Surface
from telescopic.warps._laplace_missed import _missed
from telescopic.warps.laplace import MAX_DRIVERS, LaplaceBlockWarp

# The share of the draws' spread over which the Hessian at a draw is a difference of gradients.
_SHARE = 1e-4
# The first set is one of so many coordinates of the most votes, by the sum of theirs. Its
# maximum is climbed to from the draws of highest density: at most this many are tried, for at
# most this many maxima. At most so many sets are tried after it.
_POOL = 6
_TRIED = 8
_MAXIMA = 3
_PASSES = 4
# The most mass that may lie on curves off the grid. The kernel's own steps follow such a
# curve, so this mass costs time.
_ASTRAY = 0.1
# The mass that may lie past an end of the grid that comes early, as where rounding hides the
# block's mode at a small scale of a centered model. Refusing the right drivers there left a
# warp of one more, and so did refusing them for second maxima off the grid's axes with
# less than this share of the first's mass.
_ALLOWED = 1e-2
# The draws of each set where none is good: of 256, the noise of the acceptance is as large as
# the difference between the right drivers and others.
_COMPARED = 4096


def _laplace_block_from_draws(
    target: Target, draws: FloatArray, others: FloatArray, rng: np.random.Generator
) -> tuple[LaplaceBlockWarp | None, str, _Fit]:
    # The warp of 1 to MAX_DRIVERS drivers, or None, with the reason and its fit. The draws
    # are near the bulk of the target, as after a warm-up; others are where the target may
    # have more mass, which the checks look at too.
    if not np.all(draws.std(axis=0) > 0):
        return None, "a coordinate of the draws has no spread", _NO_FIT
    d = draws.shape[1]
    most = min(MAX_DRIVERS, d - 1)
    spread = draws.std(axis=0)
    seen = np.concatenate([draws, others])
    with target._nan_outside():
        grads = target.n_grad
        picks = [_greedy(target, x, *_local_moves(target, x, spread), most, rng) for x in draws]
        highest = draws[np.argsort(-target.log_prob(draws), kind="stable")[:_TRIED]]
        tried: dict[int, _Built | str] = {}

        def usable(surface: _Surface) -> _Built | None:
            if id(surface) not in tried:
                built = _build(surface, rng, _ALLOWED)
                if isinstance(built, str):
                    why = built
                else:
                    why = _missed(built, seen, seen[:0], _ASTRAY, -math.log(_ALLOWED))
                tried[id(surface)] = why or built
            found = tried[id(surface)]
            return None if isinstance(found, str) else found

        def result(built: _Built) -> tuple[LaplaceBlockWarp, str, _Fit]:
            cost = target.n_grad - grads
            return built.warp, f"{built}; {cost:,} gradient evaluations", built.fit

        # The warp with the most effective draws, once one is good; no more drivers are tried
        # after one that is close. Where none is good, their share is too noisy to compare: the
        # one of all sets that leaves the block closest to Gaussian at the maximum of the
        # drivers' marginal.
        sets: list[_Surface] = []
        best: _Built | None = None
        for k in range(1, most + 1):
            for surface in _sets(target, picks, highest, spread, k, rng):
                sets.append(surface)
                built = usable(surface) if surface.fit.effective >= _GOOD else None
                if built is not None and built.fit.effective >= max(
                    _GOOD, best.fit.effective if best is not None else 0.0
                ):
                    best = built
            if best is not None and best.fit.effective >= _WELL:
                break
        if best is not None:
            return result(best)
        sets = _compared(target, sets, most, d, rng)
        for surface in sets:
            built = usable(surface)
            if built is not None:
                return result(built)
    none = f"no 1 to {most} coordinates leave the others a mode"
    return None, str(tried[id(sets[0])]) if sets else none, _NO_FIT


def _compared(
    target: Target, sets: list[_Surface], most: int, d: int, rng: np.random.Generator
) -> list[_Surface]:
    # The sets by falling acceptance of their fits. The closest set of each size below the most
    # is first tried with the coordinate that then changes the curvature of the rest most: the
    # picks at the draws can miss that one, which stands out beside the right others. Its probes
    # have a stream of their own, so that those of the grid do not depend on how many there are.
    (own,) = rng.spawn(1)
    z = rng.standard_normal((_COMPARED, d - 1))
    known = {tuple(each.conditional.drivers) for each in sets}
    out: list[_Surface] = []
    closest: _Surface | None = None
    for k in range(1, most + 1):
        some = [each for each in sets if len(each.theta) == k]
        if closest is not None:
            center, scales, moves = _ridge_moves(closest)
            drivers = closest.conditional.drivers.tolist()
            change = _curvature_change(target, center, scales, moves, drivers, own)
            wider = np.array(sorted([*drivers, int(np.argmax(change))]), dtype=np.intp)
            if tuple(wider) not in known:
                added = _surface(_Conditional(target, wider, d), center, scales)
                if added is not None:
                    added.climb()
                    some.append(added)
        for each in some:
            each.fit = each.conditional.fit(each.theta, each.best, z[:, : d - k])
        closest = max(some, key=lambda each: each.fit.acceptance, default=None)
        out += some
    return sorted(out, key=lambda each: -each.fit.acceptance)


def _sets(
    target: Target,
    picks: list[list[int]],
    highest: FloatArray,
    spread: FloatArray,
    k: int,
    rng: np.random.Generator,
) -> Iterator[_Surface]:
    # Sets of k drivers at the maximum of their marginal, each with the fit of the block there.
    # The first holds coordinates that are among the first k picks at many draws; each
    # next one those picked at the last maximum, where every coordinate's move takes the
    # drivers along their marginal's ridge and the block along its mode.
    d = len(spread)
    votes = Counter(i for each in picks for i in each[:k])
    pool = [i for i, _ in votes.most_common(_POOL)]
    maxima: list[_Surface] = []
    for some in sorted(combinations(pool, k), key=lambda each: -sum(votes[i] for i in each)):
        conditional = _Conditional(target, np.array(sorted(some), dtype=np.intp), d)
        for x in highest:
            surface = _surface(conditional, x, spread)
            if surface is not None:
                surface.climb()
                maxima.append(surface)
            if len(maxima) == _MAXIMA:
                break
        if maxima:
            break
    if not maxima:
        return
    surface = max(maxima, key=lambda each: float(each.best.log_marginal[0]))
    z = rng.standard_normal((_FIT_DRAWS, d - k))  # the same draws for every set
    seen = [sorted(surface.conditional.drivers.tolist())]
    while True:
        surface.fit = surface.conditional.fit(surface.theta, surface.best, z)
        yield surface
        if len(seen) > _PASSES:
            return
        center, scales, moves = _ridge_moves(surface)
        drivers = sorted(_greedy(target, center, scales, moves, k, rng))
        if drivers in seen:
            return
        seen.append(drivers)
        conditional = _Conditional(target, np.array(drivers, dtype=np.intp), d)
        after = _surface(conditional, center, scales)
        if after is None:
            return
        surface = after
        surface.climb()


def _surface(conditional: _Conditional, x: FloatArray, scales: FloatArray) -> _Surface | None:
    # The marginal of the drivers from x, or None where the block has no mode there.
    drivers, block = conditional.drivers, conditional.block
    modes = conditional.modes(x[None, drivers], x[None, block], scales[None, block])
    if not modes.found[0]:
        return None
    return _Surface(conditional, x[drivers], modes, _NO_FIT, scales[drivers])


def _greedy(
    target: Target,
    center: FloatArray,
    scales: FloatArray,
    moves: FloatArray,
    k: int,
    rng: np.random.Generator,
) -> list[int]:
    # k coordinates, each the one that changes the curvature of the rest most.
    drivers: list[int] = []
    for _ in range(k):
        change = _curvature_change(target, center, scales, moves, drivers, rng)
        drivers.append(int(np.argmax(change)))
    return drivers


def _local_moves(
    target: Target, x: FloatArray, spread: FloatArray
) -> tuple[FloatArray, FloatArray]:
    # The standard deviations and, a row for each coordinate, the move of all by regression on
    # it, in the Gaussian with the curvature at x, of either sign, and at most the spread.
    steps = np.diag(_SHARE * spread)
    _, grad = target.log_prob_and_grad(np.concatenate([x + steps, x - steps]))
    up, down = np.nan_to_num(grad.reshape(2, len(x), len(x)))
    hessian = (down - up) / (2 * _SHARE) * spread  # in units of the spread
    size, vectors = np.linalg.eigh(0.5 * (hessian + hessian.T))
    covariance = (vectors / np.maximum(np.abs(size), 1.0)) @ vectors.T
    scales, moves = _regressions(covariance)
    return scales * spread, moves * spread


def _ridge_moves(surface: _Surface) -> tuple[FloatArray, FloatArray, FloatArray]:
    # The maximum, the standard deviations there and the moves: a driver's takes the other
    # drivers along by regression and the block to its mode; one of the block's, the block.
    drivers, block = surface.conditional.drivers, surface.conditional.block
    join, unit = surface.conditional.join, surface.unit
    size, vectors = np.linalg.eigh(surface.curvature * np.outer(unit, unit))
    marginal = (vectors / np.maximum(size, 0.05)) @ vectors.T * np.outer(unit, unit)
    d = len(drivers) + len(block)
    scales, moves = np.empty(d), np.zeros((d, d))
    scales[block], moves[np.ix_(block, block)] = _regressions(surface.best.covariance)
    scales[drivers], along = _regressions(marginal)
    for i, step in zip(drivers, along, strict=True):
        moves[i] = join(step, np.zeros(len(block)))
        for share in (0.5, 0.25, 0.1):
            sides = surface(surface.theta + share * np.array([step, -step]))
            if sides.found.all():
                moves[i] = join(step, (sides.mode[0] - sides.mode[1]) / (2 * share))
                break
    return join(surface.theta, surface.best.mode[0]), scales, moves
