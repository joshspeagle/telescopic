"""Finding the drivers of a nearly Gaussian block, and building its warp."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import numpy.typing as npt

from telescopic._types import FloatArray, Seed
from telescopic.target import Target
from telescopic.warps._block_detect import _detector_input
from telescopic.warps._laplace_grid import _RISE, _RISES, _build, _Built
from telescopic.warps._laplace_marginal import (
    _DIFFERENCE,
    _NO_FIT,
    _Conditional,
    _Fit,
    _regressions,
    _Surface,
)
from telescopic.warps._laplace_missed import _OTHER, _missed
from telescopic.warps.laplace import LaplaceBlockWarp

# The search for the drivers: how many coordinates are tried, those that change the curvature
# most, and by this share of the largest change; along how many random directions; the values
# of each; the draws that measure a fit, whose effective share is told from a poor one's above
# 0.1; the share at which no other coordinate is tried; that of a good warp's draws; and that
# at which no further driver is added.
_CANDIDATES = 8
_SEARCHED = 3
_SHARE = 0.1
_VALUES = 5
_DIRECTIONS = 4
_FIT_DRAWS = 256
_TELLS = 0.1
_WELL = 0.9
_GOOD = 0.3
_ENOUGH = 0.5


def _curvature_change(
    target: Target,
    center: FloatArray,
    scales: FloatArray,
    moves: FloatArray,
    drivers: list[int],
    rng: np.random.Generator,
) -> FloatArray:
    # How much the move in each coordinate's row of moves changes the negative Hessian of
    # those that are not drivers, at center and scaled to a unit diagonal: the root mean
    # square along random directions, the larger of the two ways, and -1 for the drivers.
    d = len(center)
    free = np.setdiff1d(np.arange(d), drivers)
    steps = _DIFFERENCE * scales * np.eye(d)[free]
    _, grad = target.log_prob_and_grad(np.concatenate([center + steps, center - steps]))
    grad = grad.reshape(2, len(free), d)[:, np.arange(len(free)), free]
    curvature = np.abs(grad[1] - grad[0]) / (2 * _DIFFERENCE * scales[free])
    usable = np.isfinite(curvature) & (curvature > 0)
    root = np.sqrt(np.where(usable, curvature, 1 / scales[free] ** 2))
    w = np.zeros((_DIRECTIONS, d))
    w[:, free] = rng.choice([-1.0, 1.0], size=(_DIRECTIONS, len(free))) / root
    bases = np.concatenate([center[None], center + moves[free], center - moves[free]])
    x = np.stack([bases[:, None] + _DIFFERENCE * w, bases[:, None] - _DIFFERENCE * w])
    _, grad = target.log_prob_and_grad(x.reshape(-1, d))
    grad = grad.reshape(x.shape)[..., free]
    with np.errstate(over="ignore", invalid="ignore"):
        product = (grad[1] - grad[0]) / (2 * _DIFFERENCE) / root
        change = np.sqrt(((product[1:] - product[0]) ** 2).sum(axis=2).mean(axis=1))
    out = np.full(d, -1.0)
    out[free] = np.nan_to_num(change, nan=0.0, posinf=1e300).reshape(2, -1).max(axis=0)
    return out


def _search(target: Target, points: FloatArray, rng: np.random.Generator) -> Iterator[_Surface]:
    # Sets of 1, 2, ... drivers at the maximum of their marginal. Each round adds the
    # coordinate that leaves the others closest to Gaussian, of those that change the
    # curvature most, tried in that order until one fits well; a set that leaves the others no
    # mode is not yielded. The first round probes around the best of the points, over their
    # spread; the next ones around the last maximum, over the block's standard deviations
    # there, with the rest of the block moved along by its regression on the coordinate.
    d = points.shape[1]
    center, scales = points[np.argmax(target.log_prob(points))], points.std(axis=0)
    moves = np.diag(scales)
    values = np.linspace(points.min(axis=0), points.max(axis=0), _VALUES)
    z = rng.standard_normal((_FIT_DRAWS, d))  # the same draws for every candidate
    drivers: list[int] = []
    while len(drivers) < min(_SEARCHED, d - 1):
        change = _curvature_change(target, center, scales, moves, drivers, rng)
        candidates = np.argsort(-change, kind="stable")[: min(_CANDIDATES, d - len(drivers))]
        candidates = candidates[change[candidates] >= _SHARE * change.max()]
        best: _Surface | None = None
        for c in candidates:
            surface = _with_driver(target, center, scales, [*drivers, int(c)], values[:, c], z)
            if surface is not None and (
                best is None or surface.fit.effective > max(best.fit.effective, _TELLS)
            ):
                best = surface
                if surface.fit.effective >= _WELL:
                    break
        if best is None:
            # No single driver leaves the others a mode: take the one that changes the
            # curvature most and look for the next.
            drivers.append(int(candidates[0]))
            continue
        drivers = [int(i) for i in best.conditional.drivers]
        best.climb()
        block = best.conditional.block
        center = best.conditional.join(best.theta, best.best.mode[0])
        scales = scales.copy()
        scales[block], inside = _regressions(best.best.covariance)
        moves = np.diag(scales)
        moves[np.ix_(block, block)] = inside
        values = center + 2 * scales * np.linspace(-1, 1, _VALUES)[:, None]
        yield best


def _with_driver(
    target: Target,
    center: FloatArray,
    scales: FloatArray,
    drivers: list[int],
    values: FloatArray,
    z: FloatArray,
) -> _Surface | None:
    # The last driver at the best of a few values, the earlier ones at the center: that of
    # highest marginal density at which the block has a mode, and the fit there.
    conditional = _Conditional(target, np.array(drivers, dtype=np.intp), len(center))
    theta = np.tile(center[drivers], (len(values), 1))
    theta[:, -1] = values
    block, n = conditional.block, len(values)
    modes = conditional.modes(
        theta, np.tile(center[block], (n, 1)), np.tile(scales[block], (n, 1))
    )
    if not modes.found.any():
        return None
    top = int(np.argmax(modes.log_marginal))
    chosen = modes.at(slice(top, top + 1))
    fit = conditional.fit(theta[top], chosen, z[:, block])
    return _Surface(conditional, theta[top], chosen, fit, scales[drivers])


def _detect_laplace_block(
    target: Target,
    points: FloatArray,
    rng: np.random.Generator,
    ends: FloatArray | None = None,
) -> tuple[LaplaceBlockWarp | None, str, _Fit]:
    # The warp of detect_laplace_block_warp, or None, with the reason and the warp's fit; ends
    # are points where searches for a mode of the target ended, if any ran. The
    # probes reach farther out than a run does, where a log-density can overflow to NaN.
    with target._nan_outside():
        return _detect(target, points, rng, points[:0] if ends is None else ends)


def _detect(
    target: Target, points: FloatArray, rng: np.random.Generator, ends: FloatArray
) -> tuple[LaplaceBlockWarp | None, str, _Fit]:
    d = points.shape[1]
    if d < 2:
        return None, "one dimension: it needs a driver and a block", _NO_FIT
    if not np.all(points.std(axis=0) > 0):
        return None, "a coordinate of the points has no spread", _NO_FIT
    grads = target.n_grad
    why = f"no 1 to {_SEARCHED} coordinates leave the others a mode"
    best: _Built | None = None

    def result(built: _Built) -> tuple[LaplaceBlockWarp, str, _Fit]:
        return built.warp, f"{built}; {target.n_grad - grads:,} gradient evaluations", built.fit

    for surface in _search(target, points, rng):
        built = _build(surface, rng)
        if isinstance(built, str):
            why = built
        elif built.fit.effective < _ENOUGH:
            if best is None or _better(built.fit, best.fit):
                best = built
            continue
        else:
            why = _missed(built, points, ends)
            if not why:
                return result(built)
            if best is not None and _better(built.fit, best.fit):
                # The warp of fewer drivers fits worse than this one, which misses mass.
                best = None
        if why in (_RISES, _OTHER):
            # The marginal of these drivers has mass far from here, which a warp of fewer
            # misses too and a further driver does not bring closer.
            return None, why, _NO_FIT
        if surface.fit.effective >= _WELL:
            # The block is close to Gaussian given these drivers, and the grid does not reach
            # all of their mass: a further driver only turns it away from that mass.
            break
    if best is not None:
        why = _missed(best, points, ends)
        if not why:
            return result(best)
    return None, why, _NO_FIT


def _better(fit: _Fit, other: _Fit) -> bool:
    # The closer fit, unless one finds much more of the target's mass than the other.
    more = fit.log_mass - other.log_mass
    return more > 0 if abs(more) > _RISE else fit.effective > other.effective


def detect_laplace_block_warp(
    target: Target, points: npt.ArrayLike, rng: Seed = None
) -> LaplaceBlockWarp | None:
    r"""Find the coordinates that set the scale of the others, and build the warp that undoes it.

    In a hierarchical model a few scales, the drivers, set how wide the other coordinates
    are. At each value of the drivers the others are often close to a Gaussian, whose mean
    is their conditional mode and whose precision is their negative Hessian there (the
    Laplace approximation). The detector finds 1 to 3 drivers from gradients alone,
    tabulates that Gaussian and the drivers' marginal density on a small grid, and returns
    a :class:`LaplaceBlockWarp` that interpolates them.

    :func:`detect_gaussian_block_warp` is for a block that is Gaussian to working
    precision, given one driver. This detector is for a block that is close to Gaussian, as
    in a logistic regression with random effects, or that has several drivers.

    1. **Drivers.** It moves each coordinate by its spread and measures how much the
       curvature of the others changes. The coordinates that change it most, at most 8 and
       by at least a tenth of the largest change, are tried as the driver. For each,
       Newton's method finds the mode of the others at 5 values of it, and 256 draws of
       their Gaussian at the best value measure how close to Gaussian they are. The
       coordinate with the closest fit becomes the driver; one whose effective share (step
       3) is 0.9 or more is taken without trying the rest.
    2. **Grid.** From the maximum of the drivers' marginal, it walks both ways along each
       direction until the marginal has fallen by 12 nats and the tail past that point
       holds at most about :math:`5 \times 10^{-4}` of the mass, in steps of about one
       standard deviation, at most 14 a side. The grid is the product of these nodes. The
       mode at each is found from that of its neighbor.
    3. **Fit.** It builds the warp and maps 1,024 independent standard normal draws through
       it. Their importance weights :math:`w` give the effective share
       :math:`(\sum w)^2 / (1024 \sum w^2)`, which is 1 for an exact fit. At 0.5 or more it
       returns the warp. Below that it adds a driver, by steps 1 to 3 again, and keeps the
       warp with the largest share, or one whose draws show more than :math:`e` times the
       mass of the others.

    A fit that is close where it lies can still miss mass elsewhere, which its own draws
    cannot show, and a run through it would then be confidently wrong. So there is no warp
    for a set of drivers when

    - a walk of step 2 stops before the tail past it holds at most about
      :math:`5 \times 10^{-4}` of the mass, because the others have no mode farther out or
      after 14 steps, or the marginal rises again farther out;
    - on a straight walk from the grid's center to the drivers of a point, the marginal rises
      again, and it has other maxima there, with more than :math:`e^{-10}` of the mass of the
      first;
    - with 2 or 3 drivers, more than about :math:`2 \times 10^{-3}` of one driver's mass lies
      off the grid along the curve on which the others are at their best;
    - Newton's method started from the points finds a second mode of the others, at a distance
      of more than 2 from the first in the metric of the first mode's precision.

    A warp refused for one of the last three reasons also rules out those of fewer drivers
    that fit worse than it.

    A mode whose basin holds none of the points is not seen. A NaN log-density counts as
    zero density here.

    Parameters
    ----------
    target : Target
        Target with a gradient (``target.has_grad`` must be true).
    points : array_like, shape (n, d)
        Finite representative points, such as draws of the initial distribution. They set
        the spreads and the first center of the search.
    rng : None, int, numpy.random.SeedSequence or numpy.random.Generator
        Seed of the random directions of step 1 and of the draws of steps 1 and 3.

    Returns
    -------
    LaplaceBlockWarp or None
        The warp that step 3 keeps, however small its effective share is, or ``None`` when no
        set of drivers gives one.

    Notes
    -----
    The warp is an exact bijection whatever its fit, so the fit sets how fast a
    :class:`Pullback` kernel mixes and not what it samples. ``points`` and ``rng`` must be
    independent of the run's random numbers. The draws of step 3 see only the region where
    the fit lies: a separate mode of the target elsewhere does not lower the share.

    Cost, with :math:`r` the size of the block: about :math:`18 d` gradient evaluations
    for the curvature in each round of step 1, :math:`r + 1` for each iteration of Newton's
    method, at each value of a driver tried and at each node of the grid, and up to 8 to
    bring a node's mode close first. The grid is a product, so its nodes, and the cost,
    multiply with each driver: a node is computed where it is expected at most 18 nats below
    the maximum, which heavy tails make true of most of the grid. The draws cost 256 log-density evaluations for each driver
    tried and 1,024 for each warp. The checks for mass elsewhere can cost several times the
    gradients of the grid.

    Examples
    --------
    Eight groups with :math:`y_i` successes of 10, logits
    :math:`b_i \sim \mathcal N(0, e^{2t})` and :math:`t \sim \mathcal N(0, 1)`, at
    :math:`x = (t, b)`. The log scale :math:`t` is the driver:

    >>> import numpy as np
    >>> from telescopic import Target
    >>> from telescopic.warps import detect_laplace_block_warp
    >>> y = np.array([3, 5, 6, 4, 5, 7, 2, 6])
    >>> def log_prob(x):
    ...     t, b = x[:, 0], x[:, 1:]
    ...     prior = -0.5 * np.exp(-2 * t) * np.sum(b**2, axis=1) - 8 * t - 0.5 * t**2
    ...     return np.sum(y * b - 10 * np.logaddexp(0, b), axis=1) + prior
    >>> def grad(x):
    ...     t, b = x[:, :1], x[:, 1:]
    ...     precision = np.exp(-2 * t)
    ...     slope = precision * np.sum(b**2, axis=1, keepdims=True) - 8 - t
    ...     return np.hstack([slope, y - 10 / (1 + np.exp(-b)) - precision * b])
    >>> target = Target(log_prob, grad=grad, vectorize=True)
    >>> points = np.random.default_rng(0).standard_normal((16, 9))
    >>> warp = detect_laplace_block_warp(target, points, rng=1)
    >>> warp.drivers.tolist()
    [0]
    """
    pts, generator = _detector_input("detect_laplace_block_warp", target, points, rng)
    return _detect_laplace_block(target, pts, generator)[0]
