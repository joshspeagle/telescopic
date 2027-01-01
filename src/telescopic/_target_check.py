"""The target check: whether a run is continued with the log-density that began it."""

from __future__ import annotations

import hashlib
from typing import NamedTuple

import numpy as np
from numpy.random import SeedSequence

from telescopic._random import TARGET_CHECK, replicate_generator
from telescopic._types import Distribution, FloatArray
from telescopic.initial import draw
from telescopic.kernels.base import Kernel
from telescopic.target import Target
from telescopic.warnings import InputWarning, warn

POINTS = 8
# Two values of one log-density agree within this share of their size, on another CPU too:
# above the rounding of long sums in float64, and in float32, where every value of a
# function that returns it is a float32. An ill-conditioned solve can round by more, so they
# may also differ by SAFETY times the rounding measured in the values, as in the gradient
# check.
AGREE, AGREE_SINGLE, SAFETY = 1e-6, 1e-3, 10.0
# That share of a large log-density can hide a change of the target that matters, so a
# difference of more nats than this warns.
VISIBLE = 0.01
# The points on the line that measures the rounding.
LINE = 12


class TargetCheck(NamedTuple):
    # What a run records of its target and its kernel: points of its initial distribution,
    # (n, d), and the log-densities there, (n,), with n = 0 without a log-density, the
    # digest of the kernel's covariances, which its description leaves out, and the standard
    # deviation of the log-density's rounding as a share of its size, None in the files
    # written before it was recorded.
    points: FloatArray
    log_prob: FloatArray
    covariances: str | None
    rounding: float | None = None


def record(
    target: Target, initial: Distribution, ndim: int, seed: SeedSequence, kernel: Kernel
) -> TargetCheck:
    points = np.empty((0, ndim))
    if target.has_log_prob:
        generator = replicate_generator(seed, TARGET_CHECK, 0)
        points = np.stack([draw(initial, generator, ndim) for _ in range(POINTS)])
    log_prob = values(target, kernel, points)
    share = rounding(target, kernel, points, log_prob) if len(points) else None
    return TargetCheck(points, log_prob, covariances(kernel), share)


def rounding(target: Target, kernel: Kernel, points: FloatArray, log_prob: FloatArray) -> float:
    # The rounding of the log-density from its fourth differences F at LINE short steps from
    # one point of the support towards another, which stay inside a convex support. A smooth
    # function leaves them its rounding errors alone, whose variance in F is
    # 1 + 16 + 36 + 16 + 1 = 70 times that of one value.
    eps = float(np.finfo(np.float32 if _is_single(log_prob) else np.float64).eps)
    inside = points[np.isfinite(log_prob)]
    if not len(inside):
        return eps
    way = inside - inside[0]
    way = way[np.argmax(np.abs(way).sum(axis=1))]  # the farthest: a start can repeat a point
    line = values(target, kernel, inside[0] + np.arange(LINE)[:, None] * eps ** (1 / 3) * way)
    with np.errstate(invalid="ignore"):
        shares = np.diff(line, 4) / max(np.abs(line).max(), 1)
    shares = shares[np.isfinite(shares)]
    return max(eps, float(np.sqrt(np.mean(shares**2) / 70))) if len(shares) else eps


def _is_single(log_prob: FloatArray) -> bool:
    with np.errstate(over="ignore"):
        return bool(np.all(log_prob == log_prob.astype(np.float32)))


def values(target: Target, kernel: Kernel, points: FloatArray) -> FloatArray:
    # From the function that the kernel calls, the one that a run is sure to have.
    if kernel.needs_grad and target._log_prob_and_grad is not None:
        return target.log_prob_and_grad(points)[0]
    return target.log_prob(points)


def check(target: Target, kernel: Kernel, recorded: TargetCheck | None, source: str) -> None:
    changed = difference(target, kernel, recorded, source)
    if changed:
        raise ValueError(changed)


def difference(
    target: Target, kernel: Kernel, recorded: TargetCheck | None, source: str
) -> str | None:
    # The error where the target's log-density differs from the recorded one by more than
    # a constant, which leaves the density the same. Nothing is compared for a file
    # written before the record was, or without a log-density.
    if recorded is None or not len(recorded.points) or not target.has_log_prob:
        return None
    return compare(values(target, kernel, recorded.points), recorded, source)


def compare(new: FloatArray, recorded: TargetCheck, source: str) -> str | None:
    # The error of difference for the values of a log-density at the recorded points, at
    # least one.
    points, old = recorded.points, recorded.log_prob
    with np.errstate(over="ignore", invalid="ignore"):
        agree = AGREE_SINGLE if _is_single(old) or _is_single(new) else AGREE
        # Changes relative to that at the point of the smallest log-density in absolute
        # value, whose rounding is the least, so that each has a tolerance of its own size.
        # A value of -inf makes its own tolerance infinite, so it is compared apart.
        change, size = new - old, np.maximum(np.abs(old), np.abs(new))
        first = int(np.argmin(size))
        size += 1 + size[first]
        tolerance = max(agree, SAFETY * (recorded.rounding or 0.0)) * size
        apart = np.abs(change - change[first])
        changed = (apart > tolerance) | (np.isfinite(old) != np.isfinite(new))
    if np.abs(change[first]) > min(tolerance[first], VISIBLE) and np.all(points == points[0]):
        warn(
            f"the log-density at the one point where the chains start, "
            f"{points[0].tolist()}, is {new[0]}, and was {old[0]} in {source}: if more "
            "than a constant of the log-density changed, the run mixes replicates of "
            "two targets",
            InputWarning,
        )
    if changed.any():
        row = int(np.argmax(changed))
        return (
            f"the log-density differs from that of {source} by more than a constant: at x = "
            f"{points[row].tolist()} it is {new[row]}, and was {old[row]}. Replicates of two "
            "targets cannot be mixed: restore the log-density, or start a new run, with a new "
            "directory for a checkpoint. If only the rounding changed, as on another machine, "
            "the log-density loses more than half of its digits"
        )
    row = int(np.argmax(np.nan_to_num(apart)))
    if apart[row] > VISIBLE:
        warn(
            f"the log-density differs from that of {source} by up to {apart[row]:.2g} nats more "
            f"than a constant: at x = {points[row].tolist()} it is {new[row]}, and was "
            f"{old[row]}. In a log-density of this size, a change of the target that small "
            "cannot be told from rounding, as on another machine: if the target changed, "
            "start a new run",
            InputWarning,
        )
    return None


def covariances(kernel: Kernel) -> str | None:
    # The digest of the covariances, the factors and the component means that a kernel and
    # the kernels within it hold, which their descriptions leave out; None without any.
    arrays: list[FloatArray] = []
    parts: list[object] = [kernel]
    while parts:
        held = getattr(parts.pop(), "__dict__", {})
        own = [held[name] for name in ("cov", "covs", "means", "factor") if name in held]
        own = [array for array in own if isinstance(array, np.ndarray)]
        arrays += own
        if not own:  # else the parts are computed from them, with rounding of their own
            parts += [
                held[name] for name in ("kernel", "_proposal", "distribution") if name in held
            ]
            parts += held["kernels"] if isinstance(held.get("kernels"), list) else []
    if not arrays:
        return None
    return hashlib.sha256(b"".join(array.tobytes() for array in arrays)).hexdigest()[:16]
