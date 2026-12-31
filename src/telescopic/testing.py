"""Helpers for testing kernels and couplings."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from numpy.random import Generator, SeedSequence

from telescopic._random import Draws, Streams, root_seed
from telescopic._types import FloatArray, Seed, instance, integer, read_only, real, real_array
from telescopic.kernels.base import Kernel, State, check_markov_fields, evaluate, meets
from telescopic.target import Target
from telescopic.warps import Warp

__all__ = [
    "CouplingReport",
    "WarpReport",
    "check_coupling",
    "check_warp",
    "fixed_draws",
    "random_draws",
]

# Random one-dimensional projections on which check_coupling compares the moved values.
PROJECTIONS = 5

# Positions apart by at most this many units in the last place are a near miss.
NEAR_MISS_ULPS = 64

# check_warp: the steps of its central differences, as fractions of the width of the
# points; the rounding of a value, relative to it; the error that it lets pass; the
# uncertainty of the differences above which it decides nothing; and the size below which a
# coordinate of u counts as 0.
STEPS = 4.0 ** -np.arange(1, 11)
ROUNDING = 64 * np.finfo(np.float64).eps
SMALLEST_ERROR = 1e-6
LARGEST_UNCERTAINTY = 0.1
SMALLEST_WIDTH = 1e-12


# Spec section 5.1 and R-KER-3.
@dataclass(frozen=True)
class CouplingReport:
    """The checks of :func:`~telescopic.testing.check_coupling`.

    Attributes
    ----------
    stay : tuple of two floats
        For the first and the second chain of the pairs, the Bonferroni-corrected p-value
        of Fisher's exact tests, one from each starting point, that the chain stays put as
        often in a coupled step as in a step of the kernel alone.
    moves : tuple of two floats
        For the first and the second chain, the Bonferroni-corrected p-value of two-sample
        Kolmogorov-Smirnov tests, from each starting point, that compare the moves of a
        coupled step with those of a step alone, along random directions and in their
        length, each coordinate in units of its median move; NaN where a position is NaN.
    met : float
        The fraction of pairs that met, with equal positions and equal
        :attr:`~telescopic.kernels.Kernel.markov_fields`: a coupling that never meets
        gives no estimate.
    stale : int
        Chains whose returned log-density or gradient differs from a fresh evaluation at
        their position, which the engine reuses, and chains whose next step with the
        kernel's caches, the fields of ``extra`` outside its Markov fields, differs from
        the same step without them.
    near_misses : int
        Pairs whose positions differ by at most 64 units in the last place in every
        coordinate: a coupling that recomputes Y where it should copy X's proposal
        leaves them, and the engine never sees such pairs meet.
    """

    stay: tuple[float, float]
    moves: tuple[float, float]
    met: float
    stale: int
    near_misses: int

    def passed(self, alpha: float = 1e-3) -> bool:
        """Whether every p-value is at least ``alpha`` and pairs met, with no stale state or near miss.

        A p-value of NaN fails. Each of the four p-values is compared with ``alpha``
        without a correction for their number, so a correct coupling fails these checks
        with probability at most about ``4 * alpha``.

        Parameters
        ----------
        alpha : float
            The level below which a p-value fails, in (0, 1).

        Returns
        -------
        bool
        """
        alpha = real("alpha", alpha, 0, 1)
        p_values = (*self.stay, *self.moves)
        return (
            bool(np.min(p_values) >= alpha)
            and self.met > 0
            and not (self.stale or self.near_misses)
        )


# Spec section 9.
def check_coupling(
    kernel: Kernel,
    target: Target,
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    n: int = 10_000,
    rng: Seed = None,
) -> CouplingReport:
    r"""Check a kernel's coupling as the engine uses it.

    From ``n`` pairs, ``(x, y)`` or ``(y, x)`` in random rows, one coupled step is compared
    with one step of the kernel alone from the first points and one from the second: how
    often each chain stays put, and where it moves to. Swapped pairs in one batch catch a
    coupling that reads another row's state. It also counts the pairs that meet, the
    states whose cached log-density or gradient is stale, the states whose caches change
    the next step, and the pairs that nearly meet. Custom kernels should pass it before
    use.

    It does not test that :meth:`~telescopic.kernels.Kernel.step` leaves the target
    invariant, on which every estimate rests: a kernel whose two steps follow the same
    wrong law passes. A derivation settles that, and a run on a target with known
    expectations tests it.

    Pairs that meet share one move, so from close points few pairs show an error in the
    moves of a pair that does not meet. Check a second time from points further apart.
    A pass covers the pair of points given alone, and small errors pass: the size that shows
    falls as :math:`1/\sqrt n`. At the default ``n``, a coupling that shifts one coordinate
    of a Gaussian move by 0.05 of its standard deviation passes most checks, and one that
    shifts it by 0.15 fails almost all.

    Parameters
    ----------
    kernel : Kernel
        A tuned kernel.
    target : Target
        The target of the steps.
    x, y : array_like, shape (d,)
        The starting points, close enough for the coupling to meet them in one step
        sometimes: for HMC, within about its ``meeting_scale``.
    n : int
        Pairs; at least 2. More detect smaller differences.
    rng : None, int, numpy.random.SeedSequence or numpy.random.Generator
        The root of the check's random streams.

    Returns
    -------
    CouplingReport

    Raises
    ------
    ValueError
        When a returned state lacks one of the kernel's Markov fields.

    Notes
    -----
    Costs one coupled step and two steps of ``n`` chains, and an evaluation of the target
    at each of their ``4n`` new positions. A kernel whose states carry caches costs eight
    more steps of ``n`` chains, two from each returned state.

    Examples
    --------
    A random walk whose proposal has the target's covariance passes from two points close
    enough for the pair to meet in one step:

    >>> from telescopic import Target, examples, kernels
    >>> from telescopic.testing import check_coupling
    >>> example = examples.gaussian(2)
    >>> kernel = kernels.RandomWalk(example.cov)
    >>> target = Target(example.log_prob, vectorize=True)
    >>> check_coupling(kernel, target, [0.0, 0.0], [0.5, -0.5], rng=0).passed()
    True
    """
    instance("kernel", kernel, Kernel)
    x = real_array("x", x, "real numbers of shape (d,)")
    y = real_array("y", y, "real numbers of shape (d,)")
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError(f"x and y must be points of one shape (d,), not {x.shape} and {y.shape}")
    n = integer("n", n, minimum=2)
    seeds = root_seed(rng).spawn(5)
    generator = np.random.default_rng(seeds[3])
    swapped = (generator.random(n) < 0.5).astype(np.intp)
    starts = kernel.init_state(target, np.stack([x, y]))
    start_x, start_y = starts.take(swapped), starts.take(1 - swapped)
    new_x, new_y = kernel.coupled_step(target, start_x, start_y, random_draws(n, seeds[0]))
    alone = [
        kernel.step(target, start, random_draws(n, seed))[0]
        for start, seed in ((start_x, seeds[1]), (start_y, seeds[2]))
    ]
    # In one dimension every projection gives the same test.
    projections = PROJECTIONS if len(x) > 1 else 1
    directions = generator.standard_normal((projections, len(x)))
    # Each chain's steps are compared among the rows that start it at the same point, and
    # the two points' p-values Bonferroni-corrected.
    rows = (swapped == 0, swapped == 1)
    p_values = []
    for points, coupled, single in (((x, y), new_x.x, alone[0].x), ((y, x), new_y.x, alone[1].x)):
        tests = [
            _compare(point, coupled[group], single[group], directions)
            for point, group in zip(points, rows, strict=True)
        ]
        p_values.append(np.minimum(1.0, 2 * np.min(tests, axis=0)))
    stay, moves = np.transpose(p_values).tolist()
    gap = np.abs(new_x.x - new_y.x)
    ulp = np.spacing(np.maximum(np.abs(new_x.x), np.abs(new_y.x)))
    near = np.any(gap > 0, axis=1) & np.all(gap <= NEAR_MISS_ULPS * ulp, axis=1)
    returned = (new_x, new_y, *alone)
    for state in returned:
        check_markov_fields(kernel, state)
    met = meets(kernel.markov_fields, new_x, new_y, slice(None))
    stale = sum(_stale(target, state) for state in returned)
    stale += sum(_cache_errors(kernel, target, state, seeds[4]) for state in returned)
    return CouplingReport(
        (stay[0], stay[1]), (moves[0], moves[1]), float(np.mean(met)), stale, int(near.sum())
    )


def _compare(
    point: FloatArray, coupled: FloatArray, single: FloatArray, directions: FloatArray
) -> tuple[float, float]:
    # For chains that start at point: Fisher's exact test of how often they stay put, and
    # Kolmogorov-Smirnov tests of their moves along each direction and of their lengths,
    # Bonferroni-corrected, which need two moves on a side. Each coordinate is first
    # divided by the median size of its moves in both samples, or its share of every
    # statistic would shrink with its scale and leave its errors unseen. A NaN position
    # gives NaN.
    # Imported at first use, which keeps import telescopic free of scipy.stats.
    from scipy import stats

    stayed = [np.all(chain == point, axis=1) for chain in (coupled, single)]
    table = [[int(s.sum()), int(len(s) - s.sum())] for s in stayed]
    stay = float(stats.fisher_exact(table).pvalue)
    moved = [(chain - point)[~s] for chain, s in zip((coupled, single), stayed, strict=True)]
    if min(len(m) for m in moved) < 2:
        return stay, 1.0
    sizes = np.abs(np.concatenate(moved)).T
    nonzero = [size[(size > 0) & (size < np.inf)] for size in sizes]
    scale = [np.median(size) if len(size) else 1.0 for size in nonzero]
    moved = [m / scale for m in moved]
    samples = [(moved[0] @ direction, moved[1] @ direction) for direction in directions]
    samples.append((np.linalg.norm(moved[0], axis=1), np.linalg.norm(moved[1], axis=1)))
    smallest = np.min([stats.ks_2samp(a, b).pvalue for a, b in samples])
    return stay, float(np.minimum(1.0, len(samples) * smallest))


def _stale(target: Target, state: State) -> int:
    # Chains whose cache disagrees with a fresh evaluation beyond rounding: a vectorized
    # target can change the last bits between batches (spec section 6.1).
    fresh = evaluate(target, state.x, state.grad is not None)
    close = np.isclose(state.log_prob, fresh.log_prob, rtol=1e-9, atol=0)
    if state.grad is not None and fresh.grad is not None:
        error = np.linalg.norm(state.grad - fresh.grad, axis=1)
        close &= error <= 1e-9 * np.linalg.norm(fresh.grad, axis=1)
    return int(np.sum(~close))


def _cache_errors(kernel: Kernel, target: Target, state: State, seed: SeedSequence) -> int:
    # Chains whose next step with the kernel's caches differs, beyond the rounding that
    # _stale allows, from the same step, with the same draws, without them.
    markov = set(kernel.markov_fields)
    if not set(state.extra) - markov:
        return 0
    bare = State(
        state.x,
        state.log_prob,
        state.grad,
        {name: value for name, value in state.extra.items() if name in markov},
    )
    cached, fresh = (kernel.step(target, s, random_draws(len(s), seed))[0] for s in (state, bare))
    close = np.isclose(cached.log_prob, fresh.log_prob, rtol=1e-9, atol=0)
    close &= np.all(np.isclose(cached.x, fresh.x, rtol=1e-9, atol=0), axis=1)
    return int(np.sum(~close))


@dataclass(frozen=True)
class WarpReport:
    r"""The checks of :func:`~telescopic.testing.check_warp`.

    Errors are measured across the width of the points: in a coordinate of :math:`u`,
    their range, or the absolute value of the coordinate where they have none, or 1;
    in a coordinate of :math:`x`, that width carried through the Jacobian. An error is
    NaN where a method returned NaN.

    Attributes
    ----------
    round_trip : ndarray, shape (n,)
        The largest error over the coordinates of ``u_to_x(x_to_u(x))`` at each point
        :math:`x`, as a fraction of the width of the points.
    log_det : ndarray, shape (n,)
        ``log_det_jacobian`` minus the log absolute determinant of the finite-difference
        Jacobian at each point, in nats.
    gradient : ndarray, shape (n,)
        The largest error over the coordinates of ``grad_x_to_grad_u`` at each point, in
        nats across the width of the points.
    message : str
        For each failed check, a line with what is wrong, by how much and at which point;
        empty when every check passed. The check of the gradient uses ``u_to_x`` and
        ``log_det_jacobian``, so settle the lines from the first.
    """

    round_trip: FloatArray
    log_det: FloatArray
    gradient: FloatArray
    message: str

    def passed(self) -> bool:
        """Whether every check passed at every point.

        Returns
        -------
        bool
        """
        return not self.message


# Spec section 9.
@np.errstate(all="ignore")
def check_warp(warp: Warp, points: npt.ArrayLike, *, target: Target | None = None) -> WarpReport:
    r"""Check a warp's inverse, log-determinant and gradient against finite differences.

    At each point :math:`x`, with :math:`u` = ``x_to_u(x)``, it checks that

    - ``u_to_x(u)`` is :math:`x`;
    - ``log_det_jacobian(u)`` is :math:`\log\lvert\det J_T(u)\rvert`, for a Jacobian of
      central differences of ``u_to_x``;
    - ``grad_x_to_grad_u`` gives the gradient in :math:`u` of
      :math:`\log\pi(T(u)) + \log\lvert\det J_T(u)\rvert`, by central differences, for a
      constant :math:`\pi`, for a :math:`\pi` log-linear in each coordinate of :math:`x`
      in turn, and for the target's :math:`\pi` when ``target`` is given.

    A wrong inverse or log-determinant biases the estimates, and no check of a coupling
    sees it. Custom warps should pass this check before use.

    Parameters
    ----------
    warp : Warp
        The warp.
    points : array_like, shape (n, d)
        Points :math:`x` inside the support, such as draws of the initial distribution.
        Their spread sets the steps of the differences, so give several.
    target : Target, optional
        A target with a gradient, whose log-density is finite around the points.

    Returns
    -------
    WarpReport

    Raises
    ------
    ValueError
        When a method of the warp returns an array of the wrong shape, or ``x_to_u`` a
        number that is not finite, as outside the support.

    Notes
    -----
    The check sees only the points. It cannot see whether :math:`T` reaches the whole
    support of the target, which exactness requires: a map onto a part of it, as by a
    bounded function or one that saturates in float64, gives estimates for the target
    restricted to that part. Nor can it see that two values of :math:`u` map to one
    :math:`x`.

    A log-determinant that is wrong by the same constant everywhere leaves a sampler
    exact, but fails: points cannot show that the error is constant between them. The
    message says so when the error is the same at every point.

    Each derivative is the central difference with the smallest estimated error among 10
    steps, from 1/4 to :math:`4^{-10}` of the width of the points. A check fails where the
    warp differs by more than :math:`10^{-6}` plus that estimate, in the units of
    :class:`~telescopic.testing.WarpReport`. It also fails, with a message that says so,
    where the estimate exceeds 0.1, as at a point so close to a bound that float64 keeps
    only a few digits of its distance. A right warp can fail at a point on a kink of its
    log-determinant, or within the shortest step of one, where the derivative that the
    differences give is not that of either side, and so does one that computes in float32.

    Costs, for each point, :math:`20d + 1` rows of ``u_to_x`` and ``log_det_jacobian`` and
    :math:`d + 1` of ``grad_x_to_grad_u``, and with ``target`` :math:`20d + 1`
    evaluations of its log-density and one of its gradient.

    Examples
    --------
    The warp of a funnel passes, and the same warp with the wrong sign of its
    log-determinant does not:

    >>> import numpy as np
    >>> from telescopic.testing import check_warp
    >>> from telescopic.warps import ExponentialScaleWarp
    >>> class WrongSign(ExponentialScaleWarp):
    ...     def log_det_jacobian(self, u):
    ...         return -super().log_det_jacobian(u)
    >>> points = np.random.default_rng(0).standard_normal((10, 2))
    >>> check_warp(ExponentialScaleWarp(0, [0.0, 0.5]), points).passed()
    True
    >>> check_warp(WrongSign(0, [0.0, 0.5]), points).passed()
    False
    """
    instance("warp", warp, Warp)
    if target is not None:
        instance("target", target, Target)
        if not target.has_grad:
            raise ValueError("target needs a gradient, as grad or log_prob_and_grad")
    d = warp.ndim
    x = real_array("points", points, f"real numbers of shape (n, {d})")
    if x.ndim != 2 or x.shape[1] != d or len(x) == 0:
        raise ValueError(f"points must have shape (n, {d}) with n >= 1, not {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("points must be finite")
    u = _call(warp, "x_to_u", x.shape, x)
    if not np.all(np.isfinite(u)):
        row = int(np.argmin(np.isfinite(u).all(axis=1)))
        raise ValueError(
            f"x_to_u gives {u[row].tolist()} at points[{row}]: give points inside the support"
        )
    # A range or a coordinate of the size of rounding gives no scale.
    spread, size = np.ptp(u, axis=0), np.abs(u)
    scaled = [spread > SMALLEST_WIDTH * np.maximum(1.0, size), size > SMALLEST_WIDTH]
    width = np.select(scaled, [spread, size], 1.0)
    checks = [_check_point(warp, target, *point) for point in zip(x, u, width, strict=True)]
    found, wanted, unit, tolerance = np.swapaxes(checks, 0, 1)
    error = (found - wanted) / unit
    # A NaN error is infinite, except where the differences alone give no value.
    ratio = np.where(tolerance < np.inf, np.abs(error) / tolerance, 0.0)
    ratio[np.isnan(ratio) | np.isnan(found)] = np.inf
    resolved = tolerance[:, d] <= LARGEST_UNCERTAINTY
    constant = resolved.sum() > 1 and (
        np.ptp(error[resolved, d]) <= 2 * tolerance[resolved, d].max()
    )
    parts = [slice(0, d), slice(d, d + 1), slice(d + 1, None)]
    messages = []
    for part in parts:
        row, column = divmod(int(np.argmax(ratio[:, part])), ratio[:, part].shape[1])
        column += part.start
        if ratio[row, column] > 1:
            method, value = _compared(column, d)
            gives, right = found[row, column], wanted[row, column]
            messages.append(
                f"points[{row}]: {method} gives {gives:.6g} for {value}, not {right:.6g}, an "
                f"error of {gives - right:.3g}"
            )
            if part.start == d and constant:
                messages[-1] += (
                    "; the error is the same at every point, and a constant leaves a sampler exact"
                )
        elif tolerance[:, part].max() > LARGEST_UNCERTAINTY and not np.isnan(found).any():
            row = int(np.argmax(tolerance[:, part].max(axis=1)))
            messages.append(
                f"points[{row}]: finite differences cannot resolve the derivatives of u_to_x or "
                "of the log-densities there; leave the point out, or give points spread more widely"
            )
    round_trip, _, gradient = (np.abs(error[:, part]).max(axis=1) for part in parts)
    return WarpReport(round_trip, error[:, d], gradient, "\n".join(messages))


def _compared(column: int, d: int) -> tuple[str, str]:
    # The method that gives a number of _check_point, and what the number is.
    if column < d:
        return "u_to_x(x_to_u(x))", f"x[{column}]"
    if column == d:
        return "log_det_jacobian", "log|det J|"
    row, k = divmod(column - d - 1, d)
    function = "log|det J|" if row == 0 else f"x[{row - 1}]" if row <= d else "the log-density"
    return "grad_x_to_grad_u", f"the derivative of {function} in u[{k}]"


def _check_point(
    warp: Warp, target: Target | None, x: FloatArray, u: FloatArray, width: FloatArray
) -> tuple[FloatArray, ...]:
    # What the warp gives at one point, what it should give, the unit of their difference and
    # its tolerance: for x, for log|det J|, and for the derivatives in u, by grad_x_to_grad_u,
    # of log|det J|, of each x_j and of the target's log-density.
    d = len(u)
    steps = STEPS[:, None, None] * np.diag(width)
    stencil = np.stack([u + steps, u - steps])
    moves = np.diagonal(stencil[0] - stencil[1], axis1=1, axis2=2) / width
    rows = np.vstack([u, stencil.reshape(-1, d)])
    images = _call(warp, "u_to_x", rows.shape, rows)
    values = [_call(warp, "log_det_jacobian", rows.shape[:1], rows), *images.T]
    grad_x = np.eye(d + 1, d, k=-1)
    if target is not None:
        finite = np.isfinite(images).all(axis=1)
        log_prob = np.full(len(rows), -np.inf)
        log_prob[finite] = target.log_prob(images[finite])
        values.append(log_prob)
        grad_x = np.vstack([grad_x, target.log_prob_and_grad(images[:1])[1]])
    change, uncertain = _differences(np.array(values)[:, 1:], moves)

    # The width of the points in each x_j is the sum of its changes across those in u.
    unit = np.ones((len(values), 1))
    reach = np.abs(change[1 : d + 1]).sum(axis=1)
    unit[1 : d + 1, 0] = reach = np.where(reach > 0, reach, 1.0)
    uncertain /= unit
    jacobian = change[1 : d + 1] / reach[:, None]

    rounding = ROUNDING * (np.abs(x) / reach + np.abs(jacobian) @ np.abs(u / width))
    sign, log_det = np.linalg.slogdet(jacobian)
    log_det += np.log(reach / width).sum()
    spread = np.sum(np.abs(np.linalg.inv(jacobian)).T * uncertain[1 : d + 1]) if sign else np.inf

    image = np.broadcast_to(images[0], grad_x.shape)
    pulled = _call(warp, "grad_x_to_grad_u", grad_x.shape, image, grad_x / unit)
    pulled[1:] -= pulled[0]
    tolerance = SMALLEST_ERROR + np.r_[rounding, spread, uncertain.ravel()]
    return (
        np.r_[images[0], values[0][0], (pulled * unit).ravel()],
        np.r_[x, log_det, (change / width).ravel()],
        np.r_[reach, 1.0, (unit / width).ravel()],
        np.where(np.isnan(tolerance), np.inf, tolerance),
    )


def _call(warp: Warp, name: str, shape: tuple[int, ...], *arrays: FloatArray) -> FloatArray:
    # What a method of the warp returns for arrays that it cannot write to. It must have the
    # given shape: another one could broadcast in Pullback without an error.
    values = np.array(getattr(warp, name)(*map(read_only, arrays)), dtype=np.float64)
    if values.shape != shape:
        raise ValueError(
            f"{name} must return shape {shape} for {shape[0]} rows, not {values.shape}"
        )
    return values


def _differences(values: FloatArray, moves: FloatArray) -> tuple[FloatArray, FloatArray]:
    # Central differences of functions, whose values have shape (functions, 2 * steps * d),
    # over the moves of shape (steps, d), and their estimated errors, of shape (functions, d).
    # Between a step and the next, 4 times shorter, the difference changes by 15 times the
    # truncation error of the shorter. A step also errs by what separates it from any shorter
    # one beyond that one's error, as where it crosses a kink. The step with the smallest
    # error is kept.
    values = values.reshape(-1, 2, *moves.shape).transpose(1, 2, 0, 3)
    slopes = (values[0] - values[1]) / moves[:, None]
    rounding = ROUNDING * np.abs(values).max(axis=0) / moves[:, None]
    error = np.abs(np.diff(slopes, axis=0)) + rounding[1:]
    slopes, error = np.nan_to_num(slopes[1:]), np.where(np.isfinite(error), error, np.inf)
    for step in range(len(error) - 1):
        gaps = np.abs(slopes[step] - slopes[step + 1 :]) - error[step + 1 :]
        error[step] = np.maximum(error[step], gaps.max(axis=0))
    best = np.argmin(error, axis=0)[None]
    return np.take_along_axis(slopes, best, axis=0)[0], np.take_along_axis(error, best, axis=0)[0]


def fixed_draws(
    normals: npt.ArrayLike | None = None,
    uniforms: npt.ArrayLike | None = None,
    generators: Sequence[Generator] | None = None,
) -> Draws:
    """Draws that replay prescribed random numbers, for tests that inject randomness.

    Parameters
    ----------
    normals, uniforms : array_like, shape (n, k), optional
        Row ``i`` is consumed left to right by row ``i`` of every request.
    generators : sequence of numpy.random.Generator, length n, optional
        Served by :meth:`telescopic.kernels.Draws.generator`. A Gibbs kernel's common
        random numbers spawn from them with :meth:`telescopic.kernels.Draws.child`,
        which needs generators built from a seed sequence, as
        :func:`numpy.random.default_rng` builds them.

    Returns
    -------
    Draws
        Draws for ``n`` rows; a request beyond the prescribed numbers raises ``IndexError``.
    """
    arrays = [
        None if a is None else real_array(name, a, "real numbers of shape (n, k)", ndmin=2)
        for name, a in (("normals", normals), ("uniforms", uniforms))
    ]
    rows = {len(a) for a in (*arrays, generators) if a is not None}
    if len(rows) != 1:
        raise ValueError("give normals, uniforms or generators, all with the same number of rows")
    n_rows = rows.pop()
    return _Replay(n_rows, arrays, generators).view(np.arange(n_rows))


def random_draws(n_rows: int, rng: Seed = None) -> Draws:
    """Draws whose rows read fresh numbers from one generator, for statistical tests.

    The rows are independent, but a row's numbers depend on the other rows' requests,
    unlike the per-replicate streams of a run.

    Parameters
    ----------
    n_rows : int
        The number of rows, at least 1.
    rng : None, int, numpy.random.SeedSequence or numpy.random.Generator
        The seed of the one generator, or the generator itself. A Gibbs kernel's common
        random numbers spawn from it with :meth:`telescopic.kernels.Draws.child`, which
        needs a generator built from a seed sequence, as
        :func:`numpy.random.default_rng` builds them.

    Returns
    -------
    Draws
    """
    n_rows = integer("n_rows", n_rows, minimum=1)
    generator = rng if isinstance(rng, Generator) else np.random.default_rng(root_seed(rng))
    return _Shared(n_rows, generator).view(np.arange(n_rows))


class _Replay(Streams):
    def __init__(
        self,
        n_rows: int,
        arrays: list[FloatArray | None],
        generators: Sequence[Generator] | None,
    ) -> None:
        # Empty buffers of width 0, so the cursors start at 0 for the given arrays too.
        super().__init__(n_rows, width=0)
        for kind, array in enumerate(arrays):
            if array is not None:
                self._buffers[kind] = array
        if generators is not None:
            self._generators = list(generators)

    def _fill(self, kind: int, lane: int, out: FloatArray) -> None:
        raise IndexError(f"the injected random numbers of row {lane} are exhausted")


class _Shared(Streams):
    def __init__(self, n_rows: int, generator: Generator) -> None:
        super().__init__(n_rows, width=64)
        self._generators = [generator] * n_rows
        self._sources = [[generator, generator]] * n_rows
