"""The line check: a gradient against changes of its log-density along lines between draws."""

from __future__ import annotations

import contextlib
import copy
from collections.abc import Iterator

import numpy as np
from numpy.random import SeedSequence

from telescopic._gradient_check import EPS64, SAFETY, ULPS, _Recorder
from telescopic._random import LINE_CHECK, replicate_generator
from telescopic._types import Distribution, FloatArray, IntArray
from telescopic.diagnostics import UNSETTLED, LineCheck
from telescopic.initial import draw
from telescopic.target import Target

# The lines, each between two draws of the initial distribution that the run starts from. It
# trusts the user's density and looks once, at a small share of the run's cost. A surface of
# jumps that splits the mass of that distribution into p and 1 - p is crossed by a line with
# probability 2 p (1 - p), so 16 lines meet one with p = 0.1 with probability 0.96, one with
# p = 0.05 with 0.80 and one with p = 0.02 with 0.47. On a normal target, from the automatic
# mode's start of 1.3 times its variance, they met these with probability 0.99, 0.91 and 0.66,
# and 32 lines the last with 0.92.
LINES = 16
# The tolerance of an integral is SPREAD sqrt(sum(b^2)), with b the misfit of each interval of
# its line (_integrals). Where the gradient jumps once in an interval, as at a kink of the
# log-density, the error of the integral there is at most 0.71 b, and 0 on average over the
# place of the jump. The tolerance is then a bound for up to 49 such intervals, and with more
# of them fails with probability at most 2 exp(-SPREAD^2) = 3e-11 where their places are
# independent (Hoeffding's inequality). It bounds nothing where the gradient has a structure
# finer than the points, which its values there do not show. So a line that fails is
# integrated again from PIECES equal pieces, and the second integral decides. On 10,240 lines
# of the test suite's banana through a warp that holds a table, one piece failed 14 lines and 8 pieces
# 7, with gaps up to 1.4 times the tolerance, and 16 pieces none, with gaps up to 0.54.
SPREAD = 5
PIECES = 16
# A line is refined while this tolerance exceeds the rounding and PER_POINT nats for each
# point evaluated on it, or UNSETTLED / 2, and at most to CAP points. It fails where its two
# sides differ by more than the tolerance, and the run warns where they also differ by more
# than UNSETTLED. A smaller gap, as of about 1e-4 nats from a solver of differential equations,
# still biases the adjusted estimate by more than its error bar shows, so the estimates are
# plain without a warning. A line whose tolerance stays above UNSETTLED can hide a jump, and
# the estimates are plain where more than half of the lines are such. Of 50 problems of the test
# suite, one needed more than 256 points on a line, and none more than 512. 16 lines of a
# Laplace density took 5,000 points in 5 dimensions and 30,000 in 50.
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
    # The log-density and its slope along the lines x + s v, from a copy of the target, so that
    # its counters are untouched and it does not warn.
    def __init__(self, target: Target, x: FloatArray, y: FloatArray) -> None:
        self.target = copy.copy(target)
        self.target.n_log_prob = self.target.n_grad_zeroed = self.target.n_outside_support = 0
        self.target._warned_precision = True
        # The narrowest dtype of the gradient sets its rounding.
        name = f"_{target._gradient}"
        self.recorder = _Recorder(getattr(target, name), 1 if name == "_grad" else 2)
        setattr(self.target, name, self.recorder)
        self.x, self.y, self.v = x, y, y - x
        self.rounding = np.zeros(len(x))
        self.positive = True

    def __call__(self, line: IntArray, s: FloatArray) -> FloatArray:
        # The slopes at the shares s of the given lines, a row for each.
        slopes = np.empty(s.size)
        line, flat = np.repeat(line, s.shape[1]), s.ravel()
        for first in range(0, len(flat), BATCH):
            rows = slice(first, first + BATCH)
            x, v = self._at(line[rows], flat[rows, None]), self.v[line[rows]]
            values, grad = self.target.log_prob_and_grad(x)
            self._note(values)
            slopes[rows] = np.einsum("ij,ij->i", grad, v)
            eps = np.finfo(f"f{self.recorder.itemsizes[-1]}").eps
            error = np.abs(grad) * (eps * np.abs(v) + EPS64 * np.abs(x))
            np.maximum.at(self.rounding, line[rows], ULPS * error.sum(axis=1))
        return slopes.reshape(s.shape)

    def ends(self, needs_grad: bool) -> tuple[FloatArray, FloatArray]:
        # The log-densities at the two ends of the lines, from the function that the chains
        # use: a kernel without gradients uses log_prob.
        x = np.concatenate([self.x, self.y])
        values = self.target.log_prob_and_grad(x)[0] if needs_grad else self.target.log_prob(x)
        self._note(values)
        return values[: len(self.x)], values[len(self.x) :]

    def _at(self, line: IntArray, s: FloatArray) -> FloatArray:
        # The points at the shares s of the lines. Rounding can put x + (y - x) past y, as at
        # the edge of a support beside it.
        x, y = self.x[line], self.y[line]
        points: FloatArray = np.clip(x + s * self.v[line], np.minimum(x, y), np.maximum(x, y))
        return points

    def _note(self, values: FloatArray) -> None:
        self.positive &= bool((values > -np.inf).all()) and not self.target.n_outside_support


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


def _compare(slopes: _Slopes, needs_grad: bool, rounding: float) -> tuple[FloatArray, FloatArray]:
    # The gap between the two sides on each line, and its tolerance; nothing once a
    # density of 0 is met. rounding is the log-density's, as a share of its size.
    first, last = slopes.ends(needs_grad)
    n = len(first)
    rounded = max(rounding, ULPS * EPS64) * np.maximum(np.maximum(np.abs(first), np.abs(last)), 1)
    change = last - first if slopes.positive else np.zeros(n)
    gap, tolerance, asked = np.zeros(n), np.zeros(n), np.arange(n)
    for pieces in (1, PIECES):
        total, own = _integrals(slopes, asked, rounded, pieces)
        gap[asked] = np.abs(change[asked] - total)
        tolerance[asked] = own + SAFETY * (rounded + slopes.rounding)[asked]
        asked = asked[gap[asked] > tolerance[asked]]
        if not len(asked):
            break
    return gap, tolerance


@contextlib.contextmanager
def _named() -> Iterator[None]:
    # An error of the user's function says where it was raised.
    try:
        yield
    except Exception as exception:
        exception.add_note(
            "raised in the check of the gradient along lines, which evaluates the log-density "
            "and its gradient at and between draws of the start before the run; "
            "check_grad=False turns it off"
        )
        raise


def line_ends(target: Target, initial: Distribution, seed: SeedSequence, ndim: int) -> FloatArray:
    # The ends of the lines, (n, 2, ndim): draws of the initial distribution, on a stream of
    # their own, without those where the density is 0 or a finite penalty stands for that.
    generator = replicate_generator(seed, LINE_CHECK, 0)
    x = np.array([draw(initial, generator, ndim) for _ in range(2 * LINES)])
    with _named():
        log_prob = target.log_prob(x)
    best = np.argmax(log_prob)
    if log_prob[best] == -np.inf:
        return np.empty((0, 2, ndim))
    outside = (log_prob == -np.inf) | target._penalized(x, log_prob, x[best], log_prob[best])
    x = x[~outside]
    ends: FloatArray = x[: len(x) // 2 * 2].reshape(-1, 2, ndim)
    return ends


# Spec section 4.4a.
def check_lines(target: Target, ends: FloatArray, needs_grad: bool, rounding: float) -> LineCheck:
    # Whether the change of the log-density along the lines between the pairs of ends,
    # (n, 2, d), is the integral of the gradient. A warp of the kernel is smooth, so that the
    # same then holds on its scale, where it gives the Stein terms their mean of 0. needs_grad
    # says whether the chains take the log-density from log_prob_and_grad, and rounding is the
    # log-density's as a share of its size, as the target check measured it.
    # Lines of no length, as between two equal draws, compare nothing.
    ends = ends[(ends[:, 0] != ends[:, 1]).any(axis=1)]
    if not len(ends):
        nothing = "the check has no two draws of the start to join by a line"
        return LineCheck(ends, np.empty(0), np.empty(0), 0, nothing)
    slopes = _Slopes(target, ends[:, 0], ends[:, 1])
    with _named(), slopes.target._nan_outside():
        gap, tolerance = _compare(slopes, needs_grad, rounding)
    reason = _reason(slopes, gap, tolerance)
    if not slopes.positive or slopes.target.n_grad_zeroed:
        gap = tolerance = np.empty(0)  # they mean nothing there
    return LineCheck(ends, gap, tolerance, slopes.target.n_log_prob, reason)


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
    # Why the lines speak against the control variates, or "".
    if not slopes.positive:
        return "the density is 0, or a finite penalty, on a line between two draws of the start"
    if slopes.target.n_grad_zeroed:
        return "the gradient is not finite on a line between two draws of the start"
    n, failed = len(gap), gap > tolerance
    if failed.any():
        return (
            f"on {failed.sum()} of {n} lines the change of the log-density is not the integral "
            f"of its gradient, by {gap[failed].max():.2g} nats on one, so the "
            "density has a jump or the gradient is wrong or approximate"
        )
    rough = np.count_nonzero(tolerance > UNSETTLED)
    if rough > n / 2:
        return f"{rough} of {n} lines are too rough to compare the two within {UNSETTLED} nats"
    return ""
