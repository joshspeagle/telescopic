"""The gradient check: a gradient against central differences of its log-density along lines."""

from __future__ import annotations

import copy
import functools
from collections.abc import Callable, Mapping
from typing import Any, cast

import numpy as np
from numpy.random import Generator, SeedSequence

from telescopic._random import GRADIENT_CHECK, replicate_generator
from telescopic._types import Distribution, FloatArray
from telescopic.diagnostics import UNSETTLED, GradientCheck
from telescopic.initial import draw
from telescopic.target import Target
from telescopic.warnings import InputWarning, warn

# The noise-limited design (N) of experiment x123 (notes/experiments/x123 at 46da27f):
# its registration fixed these constants, and its result and review are the evidence
# for them (spec section 4.4).
POINTS = 8  # lines, one per draw x
ULPS = 64.0  # units in the last place below which rounding is not resolved
SAFETY = 10.0  # a line disagrees above SAFETY times its estimated error
EPS64 = np.finfo(np.float64).eps
STENCIL = np.array([1.0, -1.0, 2.0, -2.0])
SIGNS = np.array([-1.0, 1.0])


class _Recorder:
    # The user's function, recording the narrowest float dtype of each of its outputs since
    # reset: of its one output, or of the two of a log_prob_and_grad (parts=2).
    def __init__(self, function: Callable[..., Any], parts: int = 1) -> None:
        functools.update_wrapper(self, function, updated=())  # its name, for errors
        self.function, self.itemsizes = function, [8] * parts
        self.library = getattr(function, "library", None)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        out = self.function(*args, **kwargs)
        outputs = (out,) if len(self.itemsizes) == 1 else out
        # A log_prob_and_grad that returns no pair records nothing: the Target raises.
        if isinstance(outputs, tuple | list) and len(outputs) == len(self.itemsizes):
            for part, output in enumerate(outputs):
                dtype = np.asarray(output).dtype
                if dtype.kind in "fc":  # a complex output counts as its real part, as the Target's
                    size = np.finfo(dtype).dtype.itemsize
                    self.itemsizes[part] = min(self.itemsizes[part], size)
        return out

    def reset(self) -> None:
        self.itemsizes = [8] * len(self.itemsizes)


def _itemsizes(recorders: tuple[_Recorder, ...]) -> tuple[int, int]:
    # The narrowest itemsizes of the log-density and of the gradient since the last reset.
    f, g = (size for recorder in recorders for size in recorder.itemsizes)
    return f, g


def _signs(generator: Generator, d: int) -> FloatArray:
    signs: FloatArray = generator.choice(SIGNS, size=d)
    return signs


def _streams(
    initial: Distribution, seed: SeedSequence
) -> tuple[int, FloatArray, Generator, Generator]:
    # A first pass over the check's stream, with no evaluation: the range of the 3 POINTS
    # draws in each coordinate, and two generators placed at the signs of the fallback
    # directions and of the probe of a narrow gradient. One draw at a time keeps the
    # memory a few vectors.
    generator = replicate_generator(seed, GRADIENT_CHECK, 0)
    first = draw(initial, generator)
    d = len(first)
    low, high = first, first.copy()
    for _ in range(1, 3 * POINTS):
        point = draw(initial, generator, d)
        np.minimum(low, point, out=low)
        np.maximum(high, point, out=high)
    high -= low
    probe = copy.deepcopy(generator)
    for _ in range(POINTS):
        _signs(probe, d)
    return d, high, generator, probe


def _direction(
    x: FloatArray, a: FloatArray, b: FloatArray, spread: FloatArray, signs: FloatArray
) -> FloatArray:
    # u = a - b; where it is 0 (a point start, or a repeated empirical point), a random
    # sign times the range of the draws, |x| where that is 0, or 1; and never below
    # sqrt(eps) |x|, so that a step cannot round away.
    u = a - b
    zero = u == 0
    if zero.any():
        fallback = np.where(spread > 0, spread, np.where(x != 0, np.abs(x), 1.0))
        u = np.where(zero, signs * fallback, u)
    smallest = np.sqrt(EPS64) * np.abs(x)
    direction: FloatArray = np.where(np.abs(u) < smallest, np.copysign(smallest, u), u)
    return direction


def _sweep(
    target: Target,
    recorders: tuple[_Recorder, ...],
    values_at: Callable[[FloatArray], FloatArray],
    initial: Distribution,
    seed: SeedSequence,
    itemsizes: tuple[int, int],
) -> tuple[list[tuple[float, ...]], int, int, tuple[int, int], tuple[int, int], float]:
    # One pass over the lines with the dtypes of the log-density and of the gradient
    # assumed at most itemsizes, and values_at giving the log-densities at the stencil;
    # returns for each compared line (draw from 1, G, gap, T, F4, L, w1, R_g), then the
    # unusable lines, the skipped draws, the dtypes used and seen, and h.
    itemsize_f, itemsize_g = itemsizes
    d, spread, fallback_signs, probe_signs = _streams(initial, seed)
    generator = replicate_generator(seed, GRADIENT_CHECK, 0)
    rows: list[tuple[float, ...]] = []
    unusable = skipped = 0
    seen_f = seen_g = 8
    h = eps_g = 0.0
    for p in range(POINTS):
        x = draw(initial, generator, d)
        a = draw(initial, generator, d)
        b = draw(initial, generator, d)
        u = _direction(x, a, b, spread, _signs(fallback_signs, d))
        probe_sign = _signs(probe_signs, d)

        for recorder in recorders:
            recorder.reset()
        zeroed = target.n_grad_zeroed
        f0, g = target.log_prob_and_grad(x[None])
        seen_f = min(seen_f, _itemsizes(recorders)[0])
        if p == 0:
            itemsize_f = min(itemsize_f, seen_f)
        dtype_f = np.dtype(f"f{itemsize_f}")
        if itemsize_f < 8:
            # Evaluate only at points that log_prob's dtype represents, so that the
            # function sees the points the comparison uses.
            x = x.astype(dtype_f).astype(np.float64)
            zeroed = target.n_grad_zeroed
            f0, g = target.log_prob_and_grad(x[None])
        f0, g, zeroed = f0[0], g[0], target.n_grad_zeroed > zeroed
        seen_g = min(seen_g, _itemsizes(recorders)[1])
        if p == 0:
            itemsize_g = min(itemsize_g, seen_g)
            eps_g = float(np.finfo(np.dtype(f"f{itemsize_g}")).eps)
            # The cube root taken in log_prob's dtype, as design (N) registered it.
            h = float(np.finfo(dtype_f).eps ** (1 / 3))

        # A narrow grad's error along the line is set by the Hessian, which |g| does not
        # bound: its movement under a relative perturbation 8 times its cast's measures it.
        probe = 0.0
        if itemsize_g < 8 and np.isfinite(f0) and not zeroed:
            moved = target.log_prob_and_grad((x * (1 + 4 * eps_g * probe_sign))[None])
            probe = np.abs(moved[1][0] - g)
        if f0 == -np.inf or zeroed:
            skipped += 1
            continue

        u *= h  # the step vector v
        stencil = np.empty((4, d))
        for row, t in zip(stencil, STENCIL, strict=True):
            np.multiply(t, u, out=row)
            row += x
        if itemsize_f < 8:
            stencil[...] = stencil.astype(dtype_f)
        values = values_at(stencil)
        # The displacements as rounded, m_t = fl(x + t v) - x; then m_1 - m_-1 in row 0
        # and m_2 - m_-2 in row 2, and their widths along v, about 2 and 4.
        stencil -= x
        stencil[0] -= stencil[1]
        stencil[2] -= stencil[3]
        d1, d2 = stencil[0], stencil[2]
        vv = u @ u
        w1, w2 = d1 @ u / vv, d2 @ u / vv
        if not (np.isfinite(values).all() and w1 > 0 and w2 > w1):
            unusable += 1
            continue
        D, D2 = (values[0] - values[1]) / w1, (values[2] - values[3]) / w2
        G, G2 = g @ d1 / w1, g @ d2 / w2
        weight = np.abs(g, out=stencil[1])
        weight *= ULPS * eps_g
        np.maximum(weight, probe, out=weight)
        rows.append(
            (
                p + 1,
                G,
                abs(G - D),
                abs((D - G) - (D2 - G2)),
                values[2] + values[3] - 4 * (values[0] + values[1]) + 6 * f0,
                max(np.abs(values).max(), abs(f0)),
                w1,
                (weight @ np.abs(d1, out=stencil[2])) / w1,
            )
        )
    return rows, unusable, skipped, (itemsize_f, itemsize_g), (seen_f, seen_g), h


def _values_differ(
    target: Target,
    recorders: tuple[_Recorder, ...],
    initial: Distribution,
    seed: SeedSequence,
) -> str | None:
    # What says that log_prob and the log-density of log_prob_and_grad differ by more than a
    # constant between POINTS draws of the initial distribution, or None.
    generator = replicate_generator(seed, GRADIENT_CHECK, 0)
    x = np.array([draw(initial, generator) for _ in range(POINTS)])
    one, other = target.log_prob(x), target.log_prob_and_grad(x)[0]
    inside = np.isfinite(one) & np.isfinite(other)
    gap = np.where(np.isfinite(one) == np.isfinite(other), 0.0, np.inf)
    if inside.any():
        size = np.maximum(np.abs(one[inside]), np.abs(other[inside])).max()
        shift = one[inside] - other[inside]
        gap[inside] = np.abs(shift - np.median(shift))
        eps = np.finfo(f"f{min(size for each in recorders for size in each.itemsizes)}").eps
        gap[gap <= max(UNSETTLED, SAFETY * ULPS * eps * size)] = 0.0
    if not gap.any():
        return None
    found = (
        f"by {gap.max():.2g} nats beside a constant"
        if np.isfinite(gap).all()
        else "where one is 0 and the other is not"
    )
    return (
        f"log_prob and the log-density of log_prob_and_grad are of different densities: at "
        f"{np.count_nonzero(gap)} of {POINTS} draws of the initial distribution they differ, "
        f"{found}; the run takes its values from log_prob_and_grad where it evaluates "
        "gradients, so look for a term that one of them lacks, as a prior; check_grad=False "
        "turns the check off"
    )


# Spec section 4.4.
def check_gradient(
    log_prob: Callable[..., Any],
    grad: Callable[..., Any] | None,
    initial: Distribution,
    seed: SeedSequence,
    *,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any] | None,
    vectorize: bool,
    log_prob_and_grad: Callable[..., Any] | None = None,
) -> GradientCheck:
    # Design (N) on the user's functions, from namespace GRADIENT_CHECK of seed, with a
    # Target of its own so that the sampler's counters are untouched. That Target counts
    # as having warned of a narrow dtype, which the sampler's own Target warns of in the
    # run, so the check filters no warning. Warns when a line disagrees, and when no line
    # could be compared. A log_prob_and_grad, which the chains then evaluate wherever they
    # evaluate a gradient, is compared with differences of its own values, and its values with
    # those of log_prob at POINTS draws.
    if grad is not None:
        recorders: tuple[_Recorder, ...] = (_Recorder(log_prob), _Recorder(grad))
        target = Target(*recorders, args=args, kwargs=kwargs, vectorize=vectorize)
        values_at = target.log_prob
        evaluated, gradient_name, values_name = "log_prob and grad", "grad", "log_prob"
    else:
        own = _Recorder(log_prob)
        recorders = (_Recorder(cast(Callable[..., Any], log_prob_and_grad), parts=2),)
        target = Target(
            own, log_prob_and_grad=recorders[0], args=args, kwargs=kwargs, vectorize=vectorize
        )

        def values_at(x: FloatArray) -> FloatArray:
            return target.log_prob_and_grad(x)[0]

        evaluated = "log_prob and log_prob_and_grad"
        gradient_name = "the gradient of log_prob_and_grad"
        values_name = "the log-density of log_prob_and_grad"
        if target._library:
            evaluated = "log_prob"
            gradient_name, values_name = f"the gradient from {target._library}", "log_prob"
    target._warned_precision = True
    assumed, differ = (8, 8), None
    try:
        if grad is None and not target._library:
            differ = _values_differ(target, (own, *recorders), initial, seed)
        while True:
            # A function whose dtype narrows after the first draw restarts the sweep with
            # the narrowest dtype; for any other function this runs once.
            rows, unusable, skipped, used, seen, h = _sweep(
                target, recorders, values_at, initial, seed, assumed
            )
            narrowest = (min(seen[0], used[0]), min(seen[1], used[1]))
            if narrowest == used:
                break
            assumed = narrowest
    except Exception as error:
        error.add_note(
            f"raised in the gradient check, which evaluates {evaluated} at draws of the "
            "initial distribution when the sampler is built"
        )
        raise
    number, predicted, gap, truncation, f4, largest, w1, rounding_g = np.reshape(rows, (-1, 8)).T
    tolerance = np.empty(0)
    if rows:
        # The rounding of log_prob from the fourth differences F4, whose rounding part has
        # variance 70 sigma^2: pooled in proportion to |log_prob| and in absolute size, the
        # line's own (a kink), and a floor of ULPS units in the last place.
        eps_f = np.finfo(np.dtype(f"f{used[0]}")).eps
        relative = np.divide(f4, largest, out=np.zeros(len(rows)), where=largest > 0)
        r_hat = np.sqrt(np.mean(relative**2) / 70)
        s_hat = np.sqrt(np.mean(f4**2) / 70)
        rounding_f = (2 / w1) * np.maximum(
            np.maximum(r_hat * largest, s_hat),
            np.maximum(np.abs(f4) / np.sqrt(70), ULPS * eps_f * largest),
        )
        tolerance = SAFETY * (truncation + rounding_f + rounding_g)
    record = GradientCheck(
        draw=number.astype(np.int64),
        gap=gap / h,
        tolerance=tolerance / h,
        predicted=predicted / h,
        n_skipped=skipped,
        n_unusable=unusable,
    )
    if differ:
        warn(differ, InputWarning)
    message = _message(record, gradient_name, values_name)
    if message:
        if target._library:
            message += "; grad=False runs without a gradient"
        warn(message, InputWarning)
    return record


def _message(check: GradientCheck, grad: str, log_prob: str) -> str | None:
    # grad and log_prob name the gradient and the log-density that the check compared.
    if not len(check.gap):
        return (
            f"the gradient check compared no line, so {grad} is unchecked: of its {POINTS} "
            f"draws of the initial distribution, {check.n_skipped} had zero density or a "
            f"gradient that is not finite, and the lines from the other {check.n_unusable} "
            "reached zero density, as from a start on a boundary of the support, or took "
            f"steps that round away in the dtype of {log_prob}, as from float32 values of "
            f"{log_prob} and a start whose spread is tiny beside its distance from 0; draw "
            f"the initial distribution where the density is positive and {grad} is finite, "
            f"and wide enough for the precision of {log_prob}, or return float64 values "
            f"from {log_prob}"
        )
    disagree = check.gap > check.tolerance
    if not disagree.any():
        return None
    ratio = check.ratio
    line = int(np.argmax(np.where(disagree, ratio, 0.0)))
    gap, predicted = check.gap[line], check.predicted[line]
    relative = (
        f"{gap / abs(predicted):.2g} times the predicted change"
        if predicted
        else f"where {grad} predicts no change"
    )
    return (
        f"{grad} disagrees with differences of {log_prob}: on a line through draw "
        f"{check.draw[line]} of {POINTS} of the initial distribution, the change of "
        f"{log_prob} across the spread of the initial distribution differs from the one "
        f"{grad} predicts by {gap:.3g} nats, {relative}, and {ratio[line]:.3g} times the "
        f"comparison's estimated error, so {grad} is not the derivative of {log_prob} as "
        f"computed; look for a wrong sign, a wrong factor or a missing term in {grad}; a "
        "gradient that is approximate by design, as from a solver, numerical differences "
        "or single precision, is expected to warn, and check_grad=False turns the check off"
    )
