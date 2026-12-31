"""The line check: a gradient against changes of its log-density along lines between draws."""

from __future__ import annotations

import copy

import numpy as np

from telescopic._gradient_check import EPS64, SAFETY, ULPS, _Recorder
from telescopic._random import LINE_CHECK, replicate_generator
from telescopic._types import Distribution, FloatArray, IntArray
from telescopic.diagnostics import LineCheck
from telescopic.initial import draw
from telescopic.kernels.base import Kernel
from telescopic.target import Target
from telescopic.warps.pullback import _PullbackTarget, _scale

# A jump whose surface splits the target's mass into p and 1 - p lies on a line between two
# draws with probability 2 p (1 - p). So 32 lines meet one with p = 0.05 with probability
# 1 - (1 - 0.095)^32 = 0.96, and one with p = 0.1 with probability 0.998.
LINES = 32
# The tolerance of an integral, from the misfit b of each interval of its line (_integrals),
# is the lesser of MARGIN sum(b) and SPREAD sqrt(sum(b^2)). Where the gradient jumps once in
# an interval, as at a kink of the log-density, the error of the integral there is at most
# 0.71 b, and 0 on average over the place of the jump. So the error stays below the first,
# and below the second, the smaller one with many kinks, except with probability
# 2 exp(-SPREAD^2) = 3e-11 for independent places (Hoeffding's inequality).
MARGIN = 2
SPREAD = 5
# A line is refined while this tolerance exceeds PER_POINT nats for each point evaluated on
# it, or the rounding, and at most to CAP points. Where it stays above LARGEST the line is
# not settled, which counts against the control variates.
PER_POINT = 3e-6
CAP = 2048
LARGEST = 0.01
BATCH = 256  # points evaluated together, as many as a run's lanes

# The Gauss-Lobatto rule of 5 points on [0, 1]. It has the ends of its interval, which
# the Gauss-Legendre rule lacks: a gradient that changes between an end and the first point
# would show in neither the integral nor its error.
_INNER = np.sqrt(3 / 7) / 2
_NODES = np.array([0, 0.5 - _INNER, 0.5, 0.5 + _INNER, 1])
_WEIGHTS = np.array([9, 49, 64, 49, 9]) / 180
# The points of the two halves of an interval, whose ends and center its own points hold, and
# the matrix that takes the values at its own points to those of their polynomial there.
_HALVES = np.concatenate([_NODES, 1 + _NODES]) / 2
_NEW = [1, 2, 3, 6, 7, 8]
_PREDICT = np.linalg.solve(np.vander(_NODES).T, np.vander(_HALVES, len(_NODES)).T)
_HALF_WEIGHTS = np.tile(_WEIGHTS, 2) / 2


class _Slopes:
    # The log-density and its slope along the lines x + s v, on the scale u of the kernel,
    # from a copy of the target, so that its counters are untouched and it does not warn.
    def __init__(self, target: Target, kernel: Kernel, x: FloatArray, y: FloatArray) -> None:
        self.base = copy.copy(target)
        self.base.n_log_prob = self.base.n_grad_zeroed = self.base.n_outside_support = 0
        self.base._warned_precision = True
        # The narrowest dtype of the gradient sets its rounding.
        name = f"_{target._gradient}"
        self.recorder = _Recorder(getattr(target, name), 1 if name == "_grad" else 2)
        setattr(self.base, name, self.recorder)
        warp = _scale(kernel)
        self.target, u, w = self.base, x, y
        if warp is not None:
            self.target = _PullbackTarget(self.base, warp, cache=False)
            u, w = warp.x_to_u(x), warp.x_to_u(y)
        self.u, self.v = u, w - u
        self.rounding = np.zeros(len(x))
        self.positive = True

    def __call__(self, line: IntArray, s: FloatArray) -> tuple[FloatArray, FloatArray]:
        values, slopes = np.empty(s.size), np.empty(s.size)
        line, flat = np.repeat(line, s.shape[1]), s.ravel()
        for first in range(0, len(flat), BATCH):
            rows = slice(first, first + BATCH)
            u, v = self.u[line[rows]], self.v[line[rows]]
            u = u + flat[rows, None] * v
            values[rows], grad = self.target.log_prob_and_grad(u)
            slopes[rows] = np.einsum("ij,ij->i", grad, v)
            eps = np.finfo(f"f{self.recorder.itemsizes[-1]}").eps
            error = np.abs(grad) * (eps * np.abs(v) + EPS64 * np.abs(u))
            np.maximum.at(self.rounding, line[rows], ULPS * error.sum(axis=1))
        self.positive &= bool((values > -np.inf).all()) and not self.base.n_outside_support
        return values.reshape(s.shape), slopes.reshape(s.shape)


def _integrals(
    slopes: _Slopes, line: IntArray, values: FloatArray, rounding: FloatArray
) -> tuple[FloatArray, FloatArray]:
    # The integral of the slope along each line, from the values at its _NODES, and its
    # tolerance. Each interval is compared with its two halves: its misfit is the mean
    # distance of their values from the polynomial through its own. The two integrals can
    # agree by accident where the gradient jumps, but not all these values. The log-density
    # does not enter, so that the integral stays independent of the change that it is
    # compared with.
    n = len(rounding)
    total, misfit, square, used = np.zeros(n), np.zeros(n), np.zeros(n), np.full(n, len(_NODES))
    left, width = np.zeros(len(line)), np.ones(len(line))
    while len(line) and slopes.positive:
        new = slopes(line, left[:, None] + width[:, None] * _HALVES[_NEW])[1]
        used += len(_NEW) * np.bincount(line, minlength=n)
        ends = values[:, [0, 2, 2, 4]]
        halves = np.column_stack([ends[:, 0], new[:, :3], ends[:, 1:3], new[:, 3:], ends[:, 3]])
        part = width * (halves @ _HALF_WEIGHTS)
        off = width * (np.abs(halves - values @ _PREDICT) @ _HALF_WEIGHTS)
        # An interval of a line above its goal is halved again where its misfit is above half
        # its share of the goal, if the cap allows it for all such intervals of the line.
        goal = np.maximum(PER_POINT * used, rounding)
        reached = _tolerance(
            misfit + np.bincount(line, off, n), square + np.bincount(line, off**2, n)
        )
        share = goal / (SPREAD * np.sqrt(np.maximum(np.bincount(line, minlength=n), 1)))
        again = (reached > goal)[line] & (off > share[line] / 2)
        again &= (used + 2 * len(_NEW) * np.bincount(line[again], minlength=n) <= CAP)[line]
        total += np.bincount(line[~again], part[~again], n)
        misfit += np.bincount(line[~again], off[~again], n)
        square += np.bincount(line[~again], off[~again] ** 2, n)
        left, width = left[again], width[again] / 2
        left = np.concatenate([left, left + width])
        width, line = np.tile(width, 2), np.tile(line[again], 2)
        values = np.concatenate([halves[again, :5], halves[again, 5:]])
    return total, _tolerance(misfit, square)


def _tolerance(misfit: FloatArray, square: FloatArray) -> FloatArray:
    # From the sum of the misfits of each line's intervals, and that of their squares.
    tolerance: FloatArray = np.minimum(MARGIN * misfit, SPREAD * np.sqrt(square))
    return tolerance


# Spec section 4.4.
def check_lines(
    target: Target,
    kernel: Kernel,
    initial: Distribution,
    ends: FloatArray,
    seed: np.random.SeedSequence,
    rounding: float,
) -> LineCheck:
    # Whether, on the kernel's scale, the change of the log-density along LINES lines is
    # the integral of the gradient, which gives the Stein terms their mean of 0. The lines
    # join pairs of ends, the states where the pilot's pairs stopped, and draws of the
    # initial distribution where these are too few. rounding is the log-density's as a
    # share of its size, as the target check measured it.
    generator = replicate_generator(seed, LINE_CHECK, 0)
    ndim = ends.shape[1]
    points = generator.permutation(ends)[: 2 * LINES]
    missing = 2 * LINES - len(points)
    points = np.vstack([points, *(draw(initial, generator, ndim)[None] for _ in range(missing))])
    x, y = points[:LINES], points[LINES:]
    slopes = _Slopes(target, kernel, x, y)
    # Lines of no length, as from a start at one point, compare nothing.
    line = np.flatnonzero(np.isfinite(slopes.v).all(axis=1) & (slopes.v != 0).any(axis=1))
    if not len(line):
        return _record("its lines have no length, as from a start at one point", 0)
    try:
        with slopes.target._nan_outside():
            values, slope = slopes(line, np.tile(_NODES, (len(line), 1)))
            if not kernel.needs_grad and target._log_prob_and_grad is not None:
                # The chains then use log_prob, whose values these must be.
                u, v = slopes.u[line], slopes.v[line]
                values[:, 0], values[:, -1] = map(slopes.target.log_prob, (u, u + v))
            size = np.zeros(LINES)
            size[line] = np.maximum(np.abs(values[:, 0]), np.abs(values[:, -1]))
            rounded = max(rounding, ULPS * EPS64) * np.maximum(size, 1)
            total, tolerance = _integrals(slopes, line, slope, rounded + slopes.rounding)
    except Exception as exception:
        exception.add_note(
            "raised in the check of the gradient along lines, which evaluates the log-density "
            "and its gradient between draws before the run; check_grad=False turns it off"
        )
        raise
    n = slopes.base.n_log_prob
    if not slopes.positive:
        return _record("the density is 0, or a finite penalty, on a line between two draws", n)
    if slopes.base.n_grad_zeroed:
        return _record("the gradient is not finite on a line between two draws", n)
    gap = np.abs(values[:, -1] - values[:, 0] - total[line])
    tolerance = (tolerance + SAFETY * (rounded + slopes.rounding))[line]
    failed, unsettled = int((gap > tolerance).sum()), int((tolerance > LARGEST).sum())
    worst = int(np.argmax(gap / tolerance))
    reason = ""
    if failed:
        reason = (
            f"on {failed} of {len(line)} lines between draws the change of the log-density is "
            f"not the integral of its gradient, by {gap[worst]:.2g} nats on one, so the "
            "density has a jump or the gradient is wrong"
        )
    elif unsettled:
        reason = (
            f"the integral of the gradient is not known to {LARGEST:g} nats on {unsettled} of "
            f"{len(line)} lines between draws, as with many kinks or values that round"
        )
    at = np.stack([x[line[worst]], y[line[worst]]])
    largest, limit = float(gap[worst]), float(tolerance[worst])
    return LineCheck(len(line), failed, unsettled, largest, limit, at, n, reason)


def _record(reason: str, n_evaluations: int) -> LineCheck:
    # A check that compared no line.
    return LineCheck(0, 0, 0, np.nan, np.nan, np.zeros((2, 0)), n_evaluations, reason)
