"""The line check: a gradient against changes of its log-density along lines between states."""

from __future__ import annotations

import copy

import numpy as np

from telescopic._gradient_check import EPS64, SAFETY, ULPS, _Recorder
from telescopic._types import FloatArray, IntArray
from telescopic.diagnostics import UNSETTLED, LineCheck, _unsettled
from telescopic.kernels.base import Kernel
from telescopic.target import Target
from telescopic.warps.pullback import _PullbackTarget, _scale

# The sampler joins STATES states of each of CHAINS chains to those of another chain. A
# surface of jumps that splits the target's mass into p and 1 - p is crossed by a line
# between two independent draws with probability 2 p (1 - p). So 128 lines meet one with
# p = 0.02 with probability 1 - (1 - 0.0392)^128 = 0.994, and one with p = 0.01 with 0.92.
# The states of a chain are k / SPACING steps apart. On normal targets in 1 to 10 dimensions
# the lines then crossed half-spaces of p = 0.005 to 0.02 at the rate of independent draws,
# and at a lower one, 0.83 for 0.92, with states k / 6 apart in 1 dimension. The chains take
# about 128 k steps, 13% to 21% of the evaluations of 100 replicates to m = 10 k on the
# synthetic problems of the test suite.
CHAINS, STATES, SPACING = 64, 4, 3
# Lines compared together. A group with a line that fails or does not settle is the last,
# since it decides the check.
GROUP = 32
# The tolerance of an integral is SPREAD sqrt(sum(b^2)), with b the misfit of each interval of
# its line (_integrals). Where the gradient jumps once in an interval, as at a kink of the
# log-density, the error of the integral there is at most 0.71 b, and 0 on average over the
# place of the jump. The tolerance is then a bound for up to 49 such intervals, and with more
# of them fails with probability at most 2 exp(-SPREAD^2) = 3e-11 where their places are
# independent (Hoeffding's inequality). It bounds nothing where the gradient has a structure
# finer than the points, which its values there do not show. So a line that fails is
# integrated again from PIECES equal pieces, and the second integral decides. On 10,240 lines
# of the test suite's banana, whose warp bends finely, one piece failed 14 lines and 8 pieces
# 7, with gaps up to 1.4 times the tolerance, and 16 pieces none, with gaps up to 0.54.
SPREAD = 5
PIECES = 16
# A line is refined while this tolerance exceeds the rounding and PER_POINT nats for each
# point evaluated on it, or UNSETTLED / 2, and at most to CAP points. A line whose tolerance
# stays above UNSETTLED is settled only where it is at most 10 times that and the two sides
# still agree to UNSETTLED; a line that is not settled counts against the control variates. A
# jump of at most 1% can then stay hidden, which moves the mean of a normal target by at most
# 0.004 standard deviations. A larger one needs an error of the quadrature that cancels it,
# and that error is far below its tolerance: at most 0.17 of it on the 58 of 128 lines of a
# Laplace density in 50 dimensions whose tolerance stayed above UNSETTLED.
PER_POINT = 3e-5
CAP = 2048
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

    def __call__(self, line: IntArray, s: FloatArray) -> FloatArray:
        # The slopes at the shares s of the given lines, a row for each.
        slopes = np.empty(s.size)
        line, flat = np.repeat(line, s.shape[1]), s.ravel()
        for first in range(0, len(flat), BATCH):
            rows = slice(first, first + BATCH)
            u, v = self.u[line[rows]], self.v[line[rows]]
            u = u + flat[rows, None] * v
            values, grad = self.target.log_prob_and_grad(u)
            self._note(values)
            slopes[rows] = np.einsum("ij,ij->i", grad, v)
            eps = np.finfo(f"f{self.recorder.itemsizes[-1]}").eps
            error = np.abs(grad) * (eps * np.abs(v) + EPS64 * np.abs(u))
            np.maximum.at(self.rounding, line[rows], ULPS * error.sum(axis=1))
        return slopes.reshape(s.shape)

    def ends(self, line: IntArray, needs_grad: bool) -> tuple[FloatArray, FloatArray]:
        # The log-densities at the two ends of the lines, from the function that the chains
        # use: a kernel without gradients uses log_prob.
        u = np.concatenate([self.u[line], self.u[line] + self.v[line]])
        values = self.target.log_prob_and_grad(u)[0] if needs_grad else self.target.log_prob(u)
        self._note(values)
        return values[: len(line)], values[len(line) :]

    def _note(self, values: FloatArray) -> None:
        self.positive &= bool((values > -np.inf).all()) and not self.base.n_outside_support


def _integrals(
    slopes: _Slopes, asked: IntArray, rounding: FloatArray, pieces: int
) -> tuple[FloatArray, FloatArray]:
    # The integral of the slope along the lines asked for and its tolerance, from intervals
    # that start as equal pieces; rounding is that of the log-density of every line. Each
    # interval is compared with its two halves: its misfit is the mean distance of their
    # values from the polynomial through its own. The two integrals can agree by accident
    # where the gradient jumps, but not all these values. The log-density does not enter, so
    # that the integral stays independent of the change that it is compared with.
    n, line = len(rounding), np.repeat(asked, pieces)
    left = np.tile(np.arange(pieces) / pieces, len(asked))
    width = np.full(len(line), 1 / pieces)
    values = slopes(line, left[:, None] + width[:, None] * _NODES)
    used = len(_NODES) * np.bincount(line, minlength=n)
    total, square = np.zeros(n), np.zeros(n)
    while len(line) and slopes.positive:
        new = slopes(line, left[:, None] + width[:, None] * _HALVES[_NEW])
        used += len(_NEW) * np.bincount(line, minlength=n)
        ends = values[:, [0, 2, 2, 4]]
        halves = np.column_stack([ends[:, 0], new[:, :3], ends[:, 1:3], new[:, 3:], ends[:, 3]])
        part = width * (halves @ _HALF_WEIGHTS)
        off = width * (np.abs(halves - values @ _PREDICT) @ _HALF_WEIGHTS)
        # An interval of a line above its goal is halved again where its misfit is above half
        # its share of the goal, if the cap allows it for all such intervals of the line.
        goal = np.minimum(PER_POINT * used, UNSETTLED / 2)
        goal = np.maximum(goal, rounding + slopes.rounding)
        reached = SPREAD * np.sqrt(square + np.bincount(line, off**2, n))
        share = goal / (SPREAD * np.sqrt(np.maximum(np.bincount(line, minlength=n), 1)))
        again = (reached > goal)[line] & (off > share[line] / 2)
        again &= (used + 2 * len(_NEW) * np.bincount(line[again], minlength=n) <= CAP)[line]
        total += np.bincount(line[~again], part[~again], n)
        square += np.bincount(line[~again], off[~again] ** 2, n)
        left, width = left[again], width[again] / 2
        left = np.concatenate([left, left + width])
        width, line = np.tile(width, 2), np.tile(line[again], 2)
        values = np.concatenate([halves[again, :5], halves[again, 5:]])
    return total[asked], SPREAD * np.sqrt(square[asked])


def _compare(
    slopes: _Slopes, line: IntArray, needs_grad: bool, rounding: float
) -> tuple[FloatArray, FloatArray]:
    # The gap between the two sides on each of the lines, and its tolerance; nothing once a
    # density of 0 is met. rounding is the log-density's, as a share of its size.
    first, last = slopes.ends(line, needs_grad)
    gap, tolerance, rounded = (np.zeros(len(slopes.u)) for _ in range(3))
    size = np.maximum(np.maximum(np.abs(first), np.abs(last)), 1)
    rounded[line] = max(rounding, ULPS * EPS64) * size
    change = np.zeros(len(slopes.u))
    if slopes.positive:
        change[line] = last - first
    asked = line
    for pieces in (1, PIECES):
        total, own = _integrals(slopes, asked, rounded, pieces)
        gap[asked] = np.abs(change[asked] - total)
        tolerance[asked] = own + SAFETY * (rounded + slopes.rounding)[asked]
        asked = asked[gap[asked] > tolerance[asked]]
        if not len(asked):
            break
    return gap[line], tolerance[line]


# Spec section 4.4a.
def check_lines(target: Target, kernel: Kernel, ends: FloatArray, rounding: float) -> LineCheck:
    # Whether, on the kernel's scale, the change of the log-density along the lines between
    # the pairs of ends, (n, 2, d), is the integral of the gradient, which gives the Stein
    # terms their mean of 0. rounding is the log-density's as a share of its size, as the
    # target check measured it.
    slopes = _Slopes(target, kernel, ends[:, 0], ends[:, 1])
    # Lines of no length, as from chains that never moved, compare nothing.
    lines = np.flatnonzero(np.isfinite(slopes.v).all(axis=1) & (slopes.v != 0).any(axis=1))
    gap, tolerance = np.empty(0), np.empty(0)
    reason = "" if len(lines) else "the lines of the check have no length, as where no chain moved"
    try:
        with slopes.target._nan_outside():
            while not reason and len(gap) < len(lines):
                group = lines[len(gap) : len(gap) + GROUP]
                new = _compare(slopes, group, kernel.needs_grad, rounding)
                gap, tolerance = np.append(gap, new[0]), np.append(tolerance, new[1])
                reason = _reason(slopes, gap, tolerance)
    except Exception as exception:
        exception.add_note(
            "raised in the check of the gradient along lines, which evaluates the log-density "
            "and its gradient between states of the chain before the run; check_grad=False "
            "turns it off"
        )
        raise
    if not slopes.positive or slopes.base.n_grad_zeroed:
        gap = tolerance = np.empty(0)  # they mean nothing there
    return LineCheck(ends[lines], gap, tolerance, slopes.base.n_log_prob, reason)


def join_checks(checks: list[LineCheck | None]) -> LineCheck | None:
    # The check of a run joined from parts with these: control variates need every part to
    # have passed its own. None where none has one.
    held = [check for check in checks if check is not None]
    failed = next((check for check in held if check.reason), None)
    if failed is not None or len(held) in (0, len(checks)):
        return failed or next(iter(held), None)
    empty = np.empty(0)
    return LineCheck(held[0].ends[:0], empty, empty, 0, "one part of the run checked no gradient")


def _reason(slopes: _Slopes, gap: FloatArray, tolerance: FloatArray) -> str:
    # Why the lines compared so far speak against the control variates, or "".
    if not slopes.positive:
        return "the density is 0, or a finite penalty, on a line between two states"
    if slopes.base.n_grad_zeroed:
        return "the gradient is not finite on a line between two states"
    n, failed = len(gap), gap > tolerance
    if failed.any():
        return (
            f"on {failed.sum()} of {n} lines the change of the log-density is not the integral "
            f"of its gradient, by {gap[np.argmax(gap / tolerance)]:.2g} nats on one, so the "
            "density has a jump or the gradient is wrong"
        )
    left_open = int(_unsettled(gap, tolerance).sum())
    if left_open:
        return (
            f"the integral of the gradient does not settle on {left_open} of {n} lines, as with "
            "many kinks or values that round"
        )
    return ""
