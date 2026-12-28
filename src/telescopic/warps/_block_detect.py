"""The detector of the Gaussian block warp."""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
from scipy.special import log_ndtr, logsumexp, ndtri

from telescopic._random import root_seed
from telescopic._types import BoolArray, FloatArray, IndexArray, Seed, instance, real_array
from telescopic.target import Target
from telescopic.warnings import ConvergenceWarning, warn
from telescopic.warps.block import (
    _LOG_SQRT_2PI,
    GaussianBlockWarp,
    _entries,
    _field_columns,
    _Pattern,
    _second_difference,
)
from telescopic.warps.pullback import _PullbackTarget

# Its detector: the tests of quadratic dependence, of a joint block and of the accuracy
# of a node, ||A - A^T|| / lambda_min(sym A); a side of the driver's grid ends 30 nats below
# the maximum of the log marginal, extended in steps of about 2 nats, at most 60 nodes a time;
# the refinement checks the cells within 20 nats of the maximum to a whitened tolerance of
# 1e-2, down to widths of s_D / 2^8; at most 1 coordinate is removed from a block; the
# spike check draws 64 points at 7 values of u_D per side, and a spike is 1 nat; the first
# nodes past a side's end fall steadily when no cell falls less than 0.99 times as fast as
# the one inside it, and are left out; a node whose log marginal cancels to an error of
# more than 1e-3 nats is computed again.
_QUADRATIC_TOL = 1e-6
_HESSIAN_TOL = 1e-6
# The most numbers in one batch of the Hessian test, 32 MB; the most of the driver's mass,
# by the fitted marginal, beyond the refined cells of the grid on either side.
_BATCH_NUMBERS = 2**22
_UNVERIFIED_MASS = 1e-6
_ACCURACY_TOL = 1e-6
# The driver's probabilities at which the detector reports its grid's marginal.
_MARGINAL_P = np.array([0.05, 0.25, 0.5])
_DROP_NATS = 30.0
_STEADY = 0.99
_CANCEL_TOL = 1e-3
_STEP_NATS = 2.0
_EXTENSION_NODES = int(4 * _DROP_NATS / _STEP_NATS)
_ZONE_NATS = 20.0
_REFINE_TOL = 1e-2
_REFINE_HALVINGS = 8
_SPIKE_VALUES = 7
_SPIKE_DRAWS = 64
_SPIKE_NATS = 1.0
_SPIKE_PAST = 3.0


def detect_gaussian_block_warp(
    target: Target, points: npt.ArrayLike, rng: Seed = None
) -> GaussianBlockWarp | None:
    r"""Detect a block of coordinates that is jointly Gaussian given one driver, and build its warp from gradient evaluations.

    The steps, each from gradient evaluations batched into one call of the target per
    step or round:

    1. The scales :math:`s_j` are the standard deviations of ``points``.
    2. A coordinate :math:`j` enters quadratically when, over the points,
       :math:`\max\lvert g_j(x + s_j e_j) - 2 g_j(x) + g_j(x - s_j e_j)\rvert
       \le 10^{-6} \max\lvert g_j(x + s_j e_j) - g_j(x - s_j e_j)\rvert`, with
       :math:`g = \nabla \log \pi`.
    3. At the mean of the points, :math:`-\nabla^2_{RR} \log \pi` of these coordinates
       times one Gaussian vector :math:`w` is differenced along each coordinate, and
       without a coordinate that changes it by more than :math:`10^{-6}` of its largest
       entry there is no driver. Otherwise :math:`-\nabla^2_{RR} \log \pi` itself is
       differenced along each coordinate; while moving one of them by its scale
       changes it by more than :math:`10^{-6}` of its largest entry and every coordinate
       is in the block, the one that changes it most leaves it, once. A coordinate outside the block that
       changes it is a driver. There must be one, :math:`D`, and no other coordinate
       outside :math:`R`.
    4. The nodes of the driver's grid. At a value :math:`v` of :math:`x_D`, from a
       neighboring node :math:`(m_p, L_p)`, the whitened difference at
       :math:`x = (m_p, v)` is

       .. math::

           A = -L_p^{-1} \big[\, g_R(x + L_p^{-\top} e_k) - g_R(x) \,\big]_k, \qquad
           L = L_p \operatorname{chol}(\operatorname{sym} A),

       with :math:`m = m_p + L^{-\top} L^{-1} g_R(x)` and
       :math:`\ell = \log \pi(x) + \tfrac12 \lVert L^{-1} g_R(x)\rVert^2 - \sum_i \log L_{ii}`,
       exact for a Gaussian block: :math:`r + 1` gradient evaluations per node. A node
       is accurate when :math:`\lVert A - A^\top\rVert_2 / \lambda_{\min}(\operatorname{sym}
       A) \le 10^{-6}`. The nodes over the range of the points, :math:`s_D / 2` apart, use
       the mean of the points' block and :math:`L_p = \operatorname{diag}(1 / s_R)`, and
       at least 2 must be accurate. A node's rounding :math:`\rho` is the largest ratio of the
       float64 spacing of a coordinate at the mode to its standard deviation given the
       others, :math:`1 / \lVert L_{i\cdot}\rVert`. The terms of :math:`\ell` cancel at a
       node whose mode is :math:`\lvert w\rvert` standard deviations from the start of its
       probes: while :math:`\lvert w\rvert^2 \max(\epsilon \lvert w\rvert, \rho) > 10^{-3}`,
       with :math:`\epsilon` the float64 spacing at 1, the node is computed again from its
       own mode, at most 4 times. A node that float64 does not resolve, because this stays
       so or :math:`\rho > 10^{-2}`, does not enter the grid. Over the range of the
       points neither does one that is not accurate, as where the block is far narrower than
       :math:`s_R`, nor do those beyond either from the highest :math:`\ell`: the
       sides grow there from the accurate nodes. The detector gives up if one of those
       beyond is accurate and still lies past the grown grid, where it can be the flank of
       another mode of the driver. The outer
       nodes there past the first one on each side 30 nats below the highest :math:`\ell`
       are left out too where :math:`\ell` keeps falling through them, in each cell at
       least 0.99 times as fast as in the one inside it.

       An entry of the precision :math:`Q = L L^\top` with
       :math:`\lvert Q_{ij}\rvert \le 10^{-6} \sqrt{Q_{ii} Q_{jj}}` at all of them is
       taken as zero. If the factors of the other entries' graph would not be dense, the
       block takes its minimum-degree order, which eliminates first a coordinate with the
       fewest neighbors, the lowest on ties, these nodes are computed again in that order,
       and every node then keeps only the entries of the factors' pattern in it: the
       entries outside are set to zero, and the node is not accurate when one exceeds
       :math:`10^{-2}` in :math:`L^{-1}` times them. If a node that was accurate is not
       in the new order, the block keeps its increasing order and dense factors; if a
       later node, accurate otherwise, is not accurate for its entries outside the
       pattern, steps 4 and 5 are run again with dense factors.

       Each side then grows one node at a time from its end, at the
       step :math:`\min(\max(2 / \lvert \ell' \rvert, s_D / 2), 2 h, h_{\max})`, with
       :math:`\ell'` the slope of the last two nodes, :math:`h` the last step and
       :math:`h_{\max}` the last halved step, infinite until then: a node that is not
       accurate, or that float64 does not resolve, is tried again at half the step, and
       ends the side at :math:`s_D / 2`. A side ends 30 nats below the maximum of
       :math:`\ell`, and the detector gives up after 60 nodes in one extension of a side.
       A side whose end slope of :math:`\ell` points outward grows once more, by 30 nats.
    5. Refinement: in rounds, the midpoint of each cell within 20 nats of the maximum of
       :math:`\ell`, and of an end cell across which :math:`\ell` falls by more than 30
       nats from within 30 of it, is computed from its node nearer that maximum, and
       becomes a node if accurate. Its cell is split, and both halves checked in the next
       round, when the splines of the nodes before the round miss it by more than :math:`10^{-2}` in
       :math:`\max\lvert L^\top(m_{\text{spline}} - m)\rvert`,
       :math:`\max\lvert (L^{-1} L_{\text{spline}} - I)_{ij}\rvert` or :math:`\ell` in
       nats, unless a half is narrower than :math:`s_D / 2^8`.
    6. The spike check: the residual
       :math:`\log\pi(T(u)) + \log\lvert\det J_T(u)\rvert + \lvert u\rvert^2 / 2`, constant
       for an exact fit, is taken at 64 draws of :math:`u_R \sim \mathcal N(0, I)` at each
       of 7 values of :math:`u_D` per side, from 3 past the end knot, or past the nodes
       over the points' range where the grid ends inside them, to the edge of the refined cells (at least 2
       inside the end knot). The log of the mean of its exponential over the draws, the
       log ratio of the target's marginal of :math:`u_D` to the standard normal there,
       must not exceed the residual's median over 64 draws of
       :math:`u \sim \mathcal N(0, I)` by more than 1 nat, after subtracting what the
       nodes already show: where :math:`\ell` at all the nodes, those left out in step 4
       included, joined by a cubic spline and continued past their ends as :math:`G`
       continues the grid's, exceeds the log density of :math:`G`, the difference, on a
       side where :math:`\ell` falls at least 0.99 times as fast in each cell past the
       refined ones as in the one inside it. :math:`G` follows :math:`\ell` only to a few nats
       in cells that are not refined, and past the grid's end the nodes left out can show a
       heavier tail than the one continued from the last three. A second mode that raises it at
       none of the values stays unseen. Before this check, the fitted marginal must leave
       at most :math:`10^{-6}` of the driver's mass on each side beyond the refined cells, :math:`\Phi(u_i)` or :math:`\Phi(-u_j)` at their
       end knots :math:`i` and :math:`j`: past them the fields are not checked. A refusal
       for this mass warns: on every target refused so that was measured whose block's
       coordinates are correlated given the driver, samplers that fell back from it gave
       95% intervals for the driver that covered in at most 10% of runs.

    The warp must be fixed before the run: ``points`` and ``rng`` must be independent
    of the run's random numbers. It then changes how fast a :class:`Pullback` kernel
    mixes and not what it samples, except where its extrapolation walls off mass in
    floating point, which step 6 guards against.

    Parameters
    ----------
    target : Target
        Target with a gradient (``target.has_grad`` must be true).
    points : array_like, shape (n, d)
        Finite representative points, :math:`n \ge 2`, such as draws of the initial
        distribution.
    rng : None, int, numpy.random.SeedSequence or numpy.random.Generator
        Seed of the screen's vector in step 3 and of the spike check's draws.

    Returns
    -------
    GaussianBlockWarp or None
        The warp, or ``None`` if no block is Gaussian given one driver to working
        precision, or if its grid, the mass beyond it or the spike check fails.

    Warns
    -----
    ConvergenceWarning
        When it refuses the warp for the mass beyond the refined cells (step 6), with
        that mass and why the grid ended on that side: at the edge of the support, with a
        suggestion to take a logarithm or to declare the bound; or because float64 rounds
        the block's values by too much of their spread for the detector to check the block
        past there, with a suggestion to write the model non-centered. Also when either
        ends the grid where its log marginal still rises.

    Notes
    -----
    Cost: :math:`n(2d + 1)` gradient evaluations for step 2, :math:`2(d + 1)` for the
    screen of step 3 and, when it finds a change, :math:`(d + 1)(q + 1)` for each test,
    with :math:`q` the number of quadratic coordinates, at most :math:`(d + 1)^2`;
    :math:`r + 1` per node, each time it is computed, and 960 log-density evaluations for the spike check; a grid
    had 50 to 2,000 nodes on the funnels and hierarchical models measured.

    Examples
    --------
    In Neal's funnel the coordinates other than the first are Gaussian given it:

    >>> import numpy as np
    >>> from telescopic import Target, examples
    >>> from telescopic.warps import detect_gaussian_block_warp
    >>> example = examples.funnel(4)
    >>> target = Target(example.log_prob, grad=example.grad, vectorize=True)
    >>> rng = np.random.default_rng(0)
    >>> pts = np.array([example.initial.rvs(random_state=rng) for _ in range(16)])
    >>> warp = detect_gaussian_block_warp(target, pts, rng=1)
    >>> warp is not None and warp.driver == 0
    True
    """
    pts, generator = _detector_input("detect_gaussian_block_warp", target, points, rng)
    return _detect_gaussian_block(target, pts, generator)[0]


def _detector_input(
    name: str, target: Target, points: npt.ArrayLike, rng: Seed
) -> tuple[FloatArray, np.random.Generator]:
    # The checked points and the generator of the block detector of this name.
    instance("target", target, Target)
    if not target.has_grad:
        raise ValueError(f"{name} requires a target with a gradient")
    pts = real_array("points", points, "real numbers of shape (n, d)")
    if pts.ndim != 2 or len(pts) < 2 or pts.shape[1] == 0:
        raise ValueError(f"points must have shape (n, d) with n >= 2, d >= 1, not {pts.shape}")
    if not np.all(np.isfinite(pts)):
        raise ValueError("points must be finite")
    generator = (
        rng if isinstance(rng, np.random.Generator) else np.random.default_rng(root_seed(rng))
    )
    return pts, generator


def _detect_gaussian_block(
    target: Target, points: FloatArray, rng: np.random.Generator
) -> tuple[GaussianBlockWarp | None, str, tuple[int, FloatArray, FloatArray] | None]:
    # The warp of detect_gaussian_block_warp, or None, with the reason: the found warp's
    # description or why there is none; and, once a grid was grown, accepted or not, the
    # driver's marginal at the probabilities of _MARGINAL_P whose quantiles lie inside its
    # refined cells, as (driver, quantiles, probabilities), or None.
    d = points.shape[1]
    if d < 2:
        return None, "one dimension: it needs a driver and a block", None
    grads = target.n_grad
    scales = points.std(axis=0)
    if not np.all(scales > 0):
        return None, f"coordinate {int(np.argmin(scales > 0))} of the points has no spread", None
    block = _quadratic_coordinates(target, points, scales)
    if not len(block):
        return None, "no coordinate enters quadratically", None
    center = points.mean(axis=0)
    # A screen of 2(d + 1) gradients: a block with a driver changes -H_RR w along it, for
    # a random w almost surely.
    screen = (rng.standard_normal(len(block)) * scales[block])[None]
    if np.all(_hessian_changes(target, center, block, scales, screen) <= _HESSIAN_TOL):
        return None, "no coordinate changes the curvature of the quadratic coordinates", None
    change = _hessian_changes(target, center, block, scales, np.diag(scales[block]))
    if change[block].max() > _HESSIAN_TOL and len(block) == d:
        # The driver can enter quadratically itself; a removed coordinate stays outside
        # the block, so only a block of every coordinate can lose one.
        block = np.delete(block, np.argmax(change[block]))
        change = _hessian_changes(target, center, block, scales, np.diag(scales[block]))
    if change[block].max() > _HESSIAN_TOL:
        return None, "no block whose curvature changes only with one coordinate outside it", None
    outside = np.setdiff1d(np.arange(d), block)
    if len(outside) == 0:
        return None, "every coordinate is in the block, which has no driver", None
    drivers = outside[change[outside] > _HESSIAN_TOL]
    if len(drivers) != 1:
        return None, f"{len(drivers)} drivers", None
    if len(outside) > 1:
        return (
            None,
            f"{len(outside) - 1} coordinates outside the block that are not drivers",
            None,
        )
    driver = int(drivers[0])
    if scales[driver] / 2 ** (_REFINE_HALVINGS + 1) <= np.spacing(points[:, driver]).max():
        return (
            None,
            f"the spread of coordinate {driver} is too small for its values in float64",
            None,
        )
    for sparse in (True, False):
        grid = _BlockGrid(target, block, driver, scales[driver])
        grown = _grow(grid, points, scales[block], sparse)
        if not grid.departed:
            break
        # A node past the start nodes held an entry outside their pattern: the factors
        # are not sparse over the whole grid, which is grown again dense.
    if isinstance(grown, str):
        return None, grown, None
    ends, zone = grown
    # Past an end at the edge of the support there is no tail for the marginal to continue
    # with, and the mass up to the edge is not known.
    bounded = any(edge is not None for edge in grid.edge.values())
    fitted = None if bounded else _grid_marginal(grid, zone)
    try:
        warp = GaussianBlockWarp(driver, grid.v, grid.m, grid.chol, grid.ell, grid.block)
    except ValueError as error:
        return None, str(error), fitted
    zone_u = warp._u[zone]
    for side, end_u in ((-1, zone_u[0]), (1, -zone_u[1])):
        beyond = np.exp(log_ndtr(end_u))
        if beyond > _UNVERIFIED_MASS:
            # Past the refined cells the fields are interpolated or extrapolated unchecked;
            # in floating point they can wall off this mass, which the chains then miss.
            reason = (
                f"{beyond:.2g} of the driver's mass lies beyond the grid's refined cells on "
                f"the {_SIDE[side]}, where the warp is unchecked"
            )
            if ends[side] == "accuracy":
                reason += _unchecked(grid, side)
            _warn_refusal(driver, reason)
            return None, reason, fitted
    # With at most _UNVERIFIED_MASS past each end of the refined cells, they span u_D in
    # [ndtri(1e-6), -ndtri(1e-6)] = [-4.75, 4.75], which holds every quantile of _MARGINAL_P,
    # and the warp's own quantile map is the marginal: closer than the grid's there (#283).
    marginal = (driver, warp._driver_forward(ndtri(_MARGINAL_P))[0], _MARGINAL_P)
    spike = _spike(target, warp, grid.first, zone_u, rng)
    if spike:
        return None, spike, marginal
    how = {"accuracy": "by the accuracy rule", "drop": f"{_DROP_NATS:g} nats below the maximum"}
    return (
        warp,
        (
            f"{len(block)} coordinates jointly Gaussian given coordinate {driver}; driver "
            f"grid [{grid.v[0]:.4g}, {grid.v[-1]:.4g}] (u_D [{warp._u[0]:.2f}, "
            f"{warp._u[-1]:.2f}]); left end {how[ends[-1]]}, right end {how[ends[1]]}; "
            f"{target.n_grad - grads:,} gradient evaluations"
        ),
        marginal,
    )


_SIDE = {-1: "left", 1: "right"}


def _grid_marginal(
    grid: _BlockGrid, zone: IndexArray
) -> tuple[int, FloatArray, FloatArray] | None:
    # The driver's marginal exp(ell), log-linear between the nodes and continued past the
    # ends by exponentials with the end cells' slopes, at the probabilities of _MARGINAL_P
    # whose quantiles lie inside the refined cells; None for none, or for an end cell
    # whose slope does not point inward. For a grid refused for the mass past its refined
    # cells, where the warp's Gaussian tails put too little mass past a heavy tail's end
    # node, off by up to 0.064 in probability on #274's target; this was within 0.002
    # (#274, experiment 1; #283).
    ell = grid.ell - grid.ell.max()
    width = np.diff(grid.v)
    slope = np.diff(ell) / width
    if not (slope[0] > 0 and slope[-1] < 0):
        return None
    rise = slope * width
    with np.errstate(divide="ignore", invalid="ignore"):
        cells = np.exp(ell[:-1]) * width * np.where(rise == 0, 1.0, np.expm1(rise) / rise)
    cumulative = np.exp(ell[0]) / slope[0] + np.concatenate([[0.0], np.cumsum(cells)])
    mass = _MARGINAL_P * (cumulative[-1] + np.exp(ell[-1]) / -slope[-1])
    cell = np.clip(np.searchsorted(cumulative, mass) - 1, 0, len(width) - 1)
    rest = (mass - cumulative[cell]) / np.exp(ell[cell])
    with np.errstate(divide="ignore", invalid="ignore"):
        offset = np.where(rise[cell] == 0, rest, np.log1p(slope[cell] * rest) / slope[cell])
    q = grid.v[cell] + offset
    lo, hi = grid.v[zone]
    inside = (lo <= q) & (q <= hi)
    if not inside.any():
        return None
    return grid.driver, q[inside], _MARGINAL_P[inside]


def _warn_refusal(driver: int, reason: str) -> None:
    # Every fallback measured from a refusal for mass past the grid gave invalid intervals
    # where the block's coordinates were correlated (#274), and most covered where they were
    # independent given the driver (#284).
    warn(
        f"no Gaussian block warp of coordinate {driver}: {reason}. A sampler used in its place "
        "can miss part of its distribution: on every target measured whose other coordinates "
        "were correlated given it, its 95% intervals for it covered in at most 10% of runs",
        ConvergenceWarning,
    )


def _unchecked(grid: _BlockGrid, side: int) -> str:
    # Where a side ended at the edge of the support; or because float64 rounds a coordinate's
    # values by too much of its conditional standard deviation: past _REFINE_TOL of it, or,
    # where the asymmetry of A sees the rounding, near _ACCURACY_TOL of it, to within e^1.3
    # (#274, experiment 4). A side ended by another cause gets no such clause.
    end = 0 if side < 0 else -1
    edge = grid.edge[side]
    if edge is not None:
        return (
            f"; the support ends there, between x_D = {grid.v[end]:.4g} and {edge:.4g}, where "
            "log_prob is -inf: write the coordinate on an unbounded scale, as the log of its "
            "distance from the bound, where this warp can apply, or declare the bound with "
            "lower= or upper="
        )
    rounding = _rounding(grid.m[[end]], grid.chol[[end]])[0]
    i = int(np.argmax(rounding))
    size = np.abs(grid.m[end, i])
    if not grid.rounded[side] and rounding[i] < _ACCURACY_TOL / np.exp(1.3):
        return ""
    spacings = 1 / rounding[i]
    spread = spacings * np.spacing(size)
    return (
        f"; the grid ends at x_D = {grid.v[end]:.4g}, where the standard deviation of "
        f"coordinate {grid.block[i]} given the others, {spread:.2g}, is {spacings:.2g} float64 "
        f"spacings of its values (about {size:.2g}): a step past there the detector cannot "
        "check the block's fields, so it builds no warp that reaches that mass; "
        "written non-centered, with the block as a location plus a scale times standard "
        "coordinates, the block's spread no longer shrinks with the driver"
    )


def _grow(
    grid: _BlockGrid, points: FloatArray, block_scales: FloatArray, sparse: bool
) -> str | tuple[dict[int, str], IndexArray]:
    # Steps 4 and 5 of detect_gaussian_block_warp on grid: how each side ended and the
    # refined zone, or why there is no warp.
    reason = grid.start(points, block_scales, sparse)
    if reason:
        return reason
    ends = {}
    for side in (-1, 1):
        ends[side] = grid.extend(side)
        if ends[side] != "guard" and grid.outward(side):
            # A side whose end slope points outward grows by 30 nats more, once.
            ends[side] = grid.extend(side, grid.end(side) - _DROP_NATS)
        if ends[side] == "guard":
            return f"the log marginal does not fall {_DROP_NATS:g} nats on the {_SIDE[side]}"
        if grid.outward(side):
            reason = f"the log marginal's end slope on the {_SIDE[side]} points outward"
            clause = _unchecked(grid, side) if ends[side] == "accuracy" else ""
            if clause and not grid.departed:
                _warn_refusal(grid.driver, reason + clause)
            return reason + clause
    # Past a gap they can be the flank of a mode, however low.
    if np.any((grid.apart < grid.v[0]) | (grid.apart > grid.v[-1])):
        return "the block's nodes are not accurate at some values between those of the points"
    return ends, grid.refine()


def _quadratic_coordinates(target: Target, points: FloatArray, scales: FloatArray) -> IndexArray:
    # The coordinates j whose gradient g_j is linear in x_j at every point to 1e-6.
    n, d = points.shape
    moves = np.eye(d) * scales
    batch = np.concatenate(
        [
            points,
            (points[:, None] + moves).reshape(-1, d),
            (points[:, None] - moves).reshape(-1, d),
        ]
    )
    lp, g = target.log_prob_and_grad(batch)
    diagonal = np.arange(d)
    g0 = g[:n, diagonal]
    plus = g[n : n + n * d].reshape(n, d, d)[:, diagonal, diagonal]
    minus = g[n + n * d :].reshape(n, d, d)[:, diagonal, diagonal]
    inside = (lp[n:].reshape(2, n, d) > -np.inf).all(axis=(0, 1)) & (lp[:n] > -np.inf).all()
    second = np.abs(plus - 2 * g0 + minus).max(axis=0)
    first = np.abs(plus - minus).max(axis=0)
    return np.flatnonzero(inside & (first > 0) & (second <= _QUADRATIC_TOL * first))


def _hessian_changes(
    target: Target, center: FloatArray, block: IndexArray, scales: FloatArray, moves: FloatArray
) -> FloatArray:
    # For each coordinate k, the largest change of -H_RR moves^T / |moves| when center moves
    # by s_k along k, relative to its largest entry at center: (d + 1)(m + 1) gradients for
    # m moves, in calls of at most _BATCH_NUMBERS numbers. H_RR moves^T is differenced
    # exactly, since the gradient is linear along R.
    d = len(center)
    bases = np.repeat(center[None], d + 1, axis=0)
    bases[1:] += np.eye(d) * scales
    moved = np.repeat(bases[:, None], len(moves) + 1, axis=1)
    moved[:, 1:, block] += moves
    flat = moved.reshape(-1, d)
    chunks = np.array_split(flat, -(-flat.size // _BATCH_NUMBERS))
    g = np.concatenate([target.log_prob_and_grad(chunk)[1] for chunk in chunks])
    g = g.reshape(d + 1, len(moves) + 1, d)[:, :, block] * scales[block]
    neg_hessian = g[:, :1] - g[:, 1:]
    with np.errstate(invalid="ignore", divide="ignore"):
        change = (
            np.abs(neg_hessian[1:] - neg_hessian[0]).max(axis=(1, 2))
            / np.abs(neg_hessian[0]).max()
        )
    return np.where(np.isnan(change), np.inf, change)


class _BlockGrid:
    # The nodes of the driver's grid, kept sorted: values v, modes m, factors chol and the
    # log marginal ell, in the order of block; pattern, None or the entries that the
    # factors may hold, which all nodes after the first ones keep; departed, whether a
    # later node was refused only for an entry outside it; stopped and rounded, whether a
    # side ended at a node that failed, and that failed for its rounding alone; edge, the
    # value of the driver at such a node if the density is 0 there, or None; first,
    # the values and ell of the first nodes that float64 resolves, with those that _tail
    # left out; apart, the values of the others, past nodes that failed.
    def __init__(self, target: Target, block: IndexArray, driver: int, scale: float) -> None:
        self.target, self.block, self.driver, self.scale = target, block, driver, scale
        r = len(block)
        self.v, self.ell = np.zeros(0), np.zeros(0)
        self.m, self.chol = np.zeros((0, r)), np.zeros((0, r, r))
        self.pattern: BoolArray | None = None
        self.departed = False
        self.first = np.zeros(0), np.zeros(0)
        self.apart = np.zeros(0)
        self.stopped = {-1: False, 1: False}
        self.rounded = {-1: False, 1: False}
        self.edge: dict[int, float | None] = {-1: None, 1: None}

    def start(self, points: FloatArray, block_scales: FloatArray, sparse: bool) -> str:
        # The nodes s_D / 2 apart over the points' range of x_D, at the mean of their block,
        # whitened by the scales; why there are none, or "". When sparse and the precisions
        # there are sparse, the block takes a fill-reducing order and the factors its
        # pattern, if the nodes stay accurate in it. The nodes that float64 does not
        # resolve are left out, with those past them from the highest node, and those that
        # _tail finds superfluous on each side.
        lo, hi = points[:, self.driver].min(), points[:, self.driver].max()
        v = lo + 0.5 * self.scale * np.arange(int(np.ceil(2 * (hi - lo) / self.scale)) + 1)
        m, chol, ell, ok, resolved = self._start_nodes(v, points, block_scales)
        if ok.sum() < 2:
            return "the block is not Gaussian to working precision over the points' range"
        found = _sparse_order(chol[ok]) if sparse else None
        if found is not None:
            block = self.block
            order, self.pattern = found
            self.block = block[order]
            *trial, again, fine = self._start_nodes(v, points, block_scales[order])
            if again[ok].all():
                (m, chol, ell), ok, resolved = trial, again, fine
            else:
                self.block, self.pattern = block, None
            self.departed = False
        usable = ok & resolved
        top = int(np.argmax(np.where(usable, ell, -np.inf)))
        gaps = np.cumsum(~usable)
        run = np.flatnonzero(usable & (gaps == gaps[top]))
        if len(run) < 2:
            return "float64 does not resolve the block over the points' range"
        left, right = _tail(ell[run[0] : top + 1][::-1]), _tail(ell[top : run[-1] + 1])
        keep = slice(top + 1 - left, top + right)
        self.first = v[run], ell[run]
        self.apart = v[usable & (gaps != gaps[top])]
        self._insert(v[keep], m[keep], chol[keep], ell[keep])
        return ""

    def _start_nodes(
        self, v: FloatArray, points: FloatArray, block_scales: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray, BoolArray, BoolArray]:
        base = np.broadcast_to(points[:, self.block].mean(axis=0), (len(v), len(self.block)))
        parent = np.broadcast_to(np.diag(1 / block_scales), (len(v), *self.chol.shape[1:]))
        return self._nodes(v, base, parent)

    def end(self, side: int) -> float:
        return float(self.ell[0] if side < 0 else self.ell[-1])

    def outward(self, side: int) -> bool:
        # Whether the spline's end slope of ell on this side fails to point inward.
        from scipy.interpolate import CubicSpline

        slope = CubicSpline(self.v, self.ell)(self.v[0 if side < 0 else -1], 1)
        return not side * slope < 0

    def extend(self, side: int, floor: float | None = None) -> str:
        # Grow one node per call from the end of a side until ell there is 30 nats below its
        # maximum, or floor: "drop"; until a node at s_D / 2 is not accurate: "accuracy"; or
        # give up after _EXTENSION_NODES nodes: "guard".
        if self.stopped[side]:
            return "accuracy"
        least = 0.5 * self.scale
        last, cap = 0.5 * least, np.inf
        e, f = (0, 1) if side < 0 else (-1, -2)
        for _ in range(_EXTENSION_NODES):
            if self.end(side) <= (self.ell.max() - _DROP_NATS if floor is None else floor):
                return "drop"
            slope = abs(self.ell[e] - self.ell[f]) / abs(self.v[e] - self.v[f])
            step = min(max(_STEP_NATS / slope if slope else np.inf, least), 2 * last, cap)
            while True:
                v = np.array([self.v[e] + side * step])
                m, chol, ell, ok, resolved = self._nodes(v, self.m[[e]], self.chol[[e]])
                if ok[0] and resolved[0]:
                    break
                if step <= least:
                    self.stopped[side], self.rounded[side] = True, bool(ok[0])
                    past = np.empty((1, len(self.block) + 1))
                    past[:, self.driver], past[:, self.block] = v, self.m[e]
                    if self.target.log_prob(past)[0] == -np.inf:
                        self.edge[side] = float(v[0])
                    return "accuracy"
                step = cap = max(0.5 * step, least)
            self._insert(v, m, chol, ell)
            last = step
        if self.end(side) <= (self.ell.max() - _DROP_NATS if floor is None else floor):
            return "drop"
        return "guard"

    def refine(self) -> IndexArray:
        # Split the cells within _ZONE_NATS of the maximum of ell until the splines of the
        # nodes predict their midpoints to _REFINE_TOL; the indices of the nodes at the ends
        # of the refined cells.
        from scipy.interpolate import CubicSpline

        r = len(self.block)
        pattern = _Pattern(r, *_entries(self.chol))
        depth = self.ell.max() - np.maximum(self.ell[:-1], self.ell[1:])
        zone = depth <= _ZONE_NATS
        # An end cell that a wide start leaves falling by more than a side's whole depth.
        steep = (depth <= _DROP_NATS) & (np.abs(np.diff(self.ell)) > _DROP_NATS)
        zone[[0, -1]] |= steep[[0, -1]]
        low, high = self.v[:-1][zone], self.v[1:][zone]
        edges = self.v[[np.argmax(zone), len(zone) - np.argmax(zone[::-1])]]
        least = self.scale / 2**_REFINE_HALVINGS
        while len(low):
            spline = CubicSpline(
                self.v,
                np.hstack([_field_columns(self.m, self.chol, pattern), self.ell[:, None]]),
                axis=0,
            )
            mid = 0.5 * (low + high)
            top = self.v[np.argmax(self.ell)]
            parent = np.searchsorted(
                self.v, np.where(abs(low - top) <= abs(high - top), low, high)
            )
            m, chol, ell, ok, resolved = self._nodes(mid, self.m[parent], self.chol[parent])
            ok &= resolved
            predicted = spline(mid)
            entries = predicted[:, 1 + r : -1]
            scale = np.exp(entries[:, pattern.diagonal])
            entries[:, pattern.diagonal] = 1.0
            chol_s = np.zeros_like(chol)
            chol_s[:, pattern.rows, pattern.cols] = entries
            chol_s *= scale[:, :, None]
            with np.errstate(invalid="ignore"):
                miss = np.maximum.reduce(
                    [
                        np.abs(np.einsum("nji,nj->ni", chol, predicted[:, 1 : 1 + r] - m)).max(
                            axis=1
                        ),
                        np.abs(np.linalg.solve(chol, chol_s) - np.eye(r)).max(axis=(1, 2)),
                        np.abs(predicted[:, -1] - ell),
                    ]
                )
            self._insert(mid[ok], m[ok], chol[ok], ell[ok])
            split = (
                ok
                & ~(miss <= _REFINE_TOL)
                & (high - low >= 2 * least)
                & (low < mid)
                & (mid < high)
            )
            low, high = (
                np.concatenate([low[split], mid[split]]),
                np.concatenate([mid[split], high[split]]),
            )
        ends: IndexArray = np.searchsorted(self.v, edges)
        return ends

    def _nodes(
        self, v: FloatArray, base: FloatArray, parent: FloatArray, again: int = 4
    ) -> tuple[FloatArray, FloatArray, FloatArray, BoolArray, BoolArray]:
        # Nodes at v by whitened differencing at (base, v) along the rows of parent^-1,
        # whether each is accurate and whether float64 resolves it: r + 1 gradients per
        # node, in one call, and as many for each time one is computed again, at most again.
        k, r = len(v), len(self.block)
        d = r + 1
        with np.errstate(over="ignore", invalid="ignore"):
            inverse = np.linalg.inv(parent)
        # A parent too degenerate to invert gives no node, and no probe at a NaN point.
        usable = np.isfinite(inverse).all(axis=(1, 2)) & np.isfinite(base).all(axis=1)
        inverse[~usable] = np.eye(r)
        base = np.where(usable[:, None], base, 0.0)
        moved = np.empty((k, r + 1, d))
        moved[:, :, self.driver] = v[:, None]
        moved[:, :, self.block] = base[:, None]
        moved[:, 1:, self.block] += inverse
        lp, g = self.target.log_prob_and_grad(moved.reshape(-1, d))
        g = g.reshape(k, r + 1, d)[:, :, self.block]
        a = -inverse @ (g[:, 1:] - g[:, :1]).transpose(0, 2, 1)
        finite = (
            usable & np.isfinite(a).all(axis=(1, 2)) & (lp.reshape(k, r + 1) > -np.inf).all(axis=1)
        )
        a[~finite] = np.eye(r)
        sym = 0.5 * (a + a.transpose(0, 2, 1))
        smallest = np.linalg.eigvalsh(sym)[:, 0]
        asymmetry = np.linalg.norm(a - a.transpose(0, 2, 1), ord=2, axis=(1, 2))
        with np.errstate(divide="ignore", invalid="ignore"):
            ok = finite & (smallest > 0) & (asymmetry / smallest <= _ACCURACY_TOL)
        sym[~ok] = np.eye(r)
        try:
            root = np.linalg.cholesky(sym)
        except np.linalg.LinAlgError:
            root = np.tile(np.eye(r), (k, 1, 1))
            for i in np.flatnonzero(ok):
                try:
                    root[i] = np.linalg.cholesky(sym[i])
                except np.linalg.LinAlgError:
                    ok[i] = False
        chol = parent @ root
        if self.pattern is not None:
            # The entries outside the pattern are the differencing's noise, up to 4e-5 of
            # the whitened factor deep in normal_means' neck (#273); they are dropped when
            # below the tolerance of the refinement, which only the meeting times depend
            # on. Through parent, which holds the scale, the factor keeps its precision
            # where the precision is ill conditioned, as one refactored from L L^T would not.
            outside = np.where(self.pattern, 0.0, chol)
            with np.errstate(over="ignore", invalid="ignore"):
                drop = np.abs(np.linalg.solve(chol, outside)).max(axis=(1, 2))
            self.departed |= bool((ok & ~(drop <= _REFINE_TOL)).any())
            ok &= drop <= _REFINE_TOL
            chol = np.where(self.pattern, chol, 0.0)
        whitened = np.linalg.solve(chol, g[:, 0, :, None])
        m = base + np.linalg.solve(chol.transpose(0, 2, 1), whitened)[:, :, 0]
        ell = (
            lp[:: r + 1]
            + 0.5 * np.sum(whitened[:, :, 0] ** 2, axis=1)
            - np.log(np.diagonal(chol, axis1=1, axis2=2)).sum(axis=1)
        )
        ok &= np.isfinite(ell) & np.isfinite(m).all(axis=1)
        rounding = _rounding(m, chol).max(axis=1)
        resolved = rounding <= _REFINE_TOL
        # The mode is |whitened| standard deviations from base, and the terms of ell, of size
        # |whitened|^2, cancel up to the factor's relative error: eps |whitened| from the
        # gradients, and the rounding of the probes' steps. Deep in a funnel ell was off by
        # 1e18 nats (#284). Such a node is computed again from its own mode, which each time
        # leaves a shorter distance.
        distance = np.linalg.norm(whitened[:, :, 0], axis=1)
        with np.errstate(over="ignore"):
            error = distance**2 * np.maximum(np.finfo(np.float64).eps * distance, rounding)
        far = ok & resolved & (error > _CANCEL_TOL)
        if not again:
            resolved &= ~far
        elif far.any():
            m[far], chol[far], ell[far], accurate, fine = self._nodes(
                v[far], m[far], chol[far], again - 1
            )
            resolved[far] = accurate & fine
        return m, chol, ell, ok, resolved

    def _insert(self, v: FloatArray, m: FloatArray, chol: FloatArray, ell: FloatArray) -> None:
        values = np.concatenate([self.v, v])
        order = np.argsort(values, kind="stable")
        self.v = values[order]
        self.m = np.concatenate([self.m, m])[order]
        self.chol = np.concatenate([self.chol, chol])[order]
        self.ell = np.concatenate([self.ell, ell])[order]


def _known_excess(
    warp: GaussianBlockWarp, v: FloatArray, ell: FloatArray, zone_u: FloatArray, u: FloatArray
) -> FloatArray:
    # What step 6 of detect_gaussian_block_warp subtracts, at the values u of u_D, half of
    # them on either side, from the values v and log marginals ell of the first nodes. It is
    # 0 where the fall of ell slows, as on the flank of a mode that the grid missed. Past the
    # last node, a continuation slower than _Tail's, as by the slope alone, hides such a flank.
    from scipy.interpolate import CubicSpline

    left, right = v < warp.nodes[0], v > warp.nodes[-1]
    known = np.concatenate([v[left], warp.nodes, v[right]])
    log_total = warp._log_marginal[0] - warp._tails[0].l0
    log_marginal = np.concatenate([ell[left], warp._log_marginal, ell[right]]) - log_total
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        x, log_g, _ = warp._driver_forward(u)
        zone = warp._driver_forward(zone_u)[0]
        log_density = -0.5 * u**2 - _LOG_SQRT_2PI - log_g
        excess = np.zeros((2, len(u) // 2))
        for k, side in enumerate((-1, 1)):
            # The nodes from the inside outward, at the distance t.
            t, values = side * known[::side], log_marginal[::side]
            fall = -np.diff(values) / np.diff(t)
            fall = fall[np.searchsorted(t, side * zone[k]) - 1 :]
            if not np.all(fall[1:] >= _STEADY * fall[:-1]):
                continue
            probe = side * x.reshape(2, -1)[k]
            beyond = np.maximum(probe - t[-1], 0.0)
            inside = CubicSpline(t, values)
            bend = min(_second_difference(t[-3:], values[-3:]), 0.0)
            shown = inside(probe - beyond) + inside(t[-1], 1) * beyond + bend * beyond**2
            # Where the map overflows there is nothing to compare.
            excess[k] = np.fmax(shown - log_density.reshape(2, -1)[k], 0.0)
    return excess.ravel()


def _tail(ell: FloatArray) -> int:
    # How many of these evenly spaced nodes to keep, from the highest outward: up to the
    # first past the last one within 30 nats of it, where those beyond fall steadily, since
    # a wide start puts nodes thousands of nats down; or all, where the fall slows, as on
    # the flank of a mode further out.
    last = int(np.flatnonzero(ell >= ell[0] - _DROP_NATS)[-1])
    fall = -np.diff(ell[last:])
    steady = np.all(fall[1:] >= _STEADY * fall[:-1])
    return min(last + 2, len(ell)) if steady else len(ell)


def _rounding(m: FloatArray, chol: FloatArray) -> FloatArray:
    # The float64 spacing of each block coordinate at the mode in units of its conditional
    # standard deviation given the others, 1 / |row i of L|: how far rounding moves the
    # whitened block. The asymmetry of a node's A cannot see it on a separable block (#274).
    with np.errstate(over="ignore"):
        rounding: FloatArray = np.linalg.norm(chol, axis=2) * np.spacing(np.abs(m))
    return rounding


def _sparse_order(chol: FloatArray) -> tuple[IndexArray, BoolArray] | None:
    # From the factors of the first nodes, over the points' range, where the precision is
    # well conditioned: a fill-reducing order of the block for the pattern of entries of
    # the precision that pass the accuracy tolerance as correlations at some node, and the
    # pattern of the factors in that order; None when the factors would be dense.
    precision = chol @ chol.transpose(0, 2, 1)
    scale = np.sqrt(np.diagonal(precision, axis1=1, axis2=2))
    bound = _ACCURACY_TOL * scale[:, :, None] * scale[:, None, :]
    order, filled = _minimum_degree((np.abs(precision) > bound).any(axis=0))
    pattern = np.tril(filled)
    if pattern.all(where=np.tri(len(pattern), dtype=bool)):
        return None
    return order, pattern


def _minimum_degree(graph: BoolArray) -> tuple[IndexArray, BoolArray]:
    # A fill-reducing order of the vertices of a symmetric graph: eliminate a vertex of
    # least degree, the lowest on ties, and join its neighbors. The order, and the filled
    # graph in that order, whose lower triangle is the pattern of the Cholesky factor of a
    # matrix with that graph.
    filled = graph | np.eye(len(graph), dtype=bool)
    left = np.ones(len(graph), dtype=bool)
    order = np.empty(len(graph), dtype=np.intp)
    for k in range(len(graph)):
        degree = np.where(left, (filled & left).sum(axis=1), len(graph) + 1)
        order[k] = np.argmin(degree)
        left[order[k]] = False
        neighbors = np.flatnonzero(filled[order[k]] & left)
        filled[np.ix_(neighbors, neighbors)] = True
    return order, filled[np.ix_(order, order)]


def _spike(
    target: Target,
    warp: GaussianBlockWarp,
    first: tuple[FloatArray, FloatArray],
    zone_u: FloatArray,
    rng: np.random.Generator,
) -> str:
    # The spike check of step 6, with first the values and ell of the first nodes and zone_u
    # the knots at the ends of the refined cells: a description of the largest spike, or ""
    # for none.
    d, end_u = warp.ndim, warp._u[[0, -1]]
    inner = [max(zone_u[0], end_u[0] + 2), min(zone_u[1], end_u[1] - 2)]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        far = warp._driver_inverse(first[0][[0, -1]])[0]
    values = np.concatenate(
        [
            np.linspace(min(end_u[0], far[0]) - _SPIKE_PAST, inner[0], _SPIKE_VALUES),
            np.linspace(max(end_u[1], far[1]) + _SPIKE_PAST, inner[1], _SPIKE_VALUES),
        ]
    )
    u = rng.standard_normal((len(values) + 1, _SPIKE_DRAWS, d))
    u[1:, :, warp.driver] = values[:, None]
    flat = u.reshape(-1, d)
    with np.errstate(invalid="ignore", over="ignore"):
        residual = _PullbackTarget(target, warp, cache=False).log_prob(flat) + 0.5 * np.sum(
            flat**2, axis=1
        )
    residual = np.where(np.isnan(residual), -np.inf, residual).reshape(len(values) + 1, -1)
    # The log ratio of the target's marginal of u_D to the fit's at each probe, by the mean of
    # the ratio over the draws: a misfit of the block alone, which can raise the ratio at a
    # few draws and lowers it at the others, moves no mass between values of u_D.
    excess = logsumexp(residual[1:], axis=1) - math.log(_SPIKE_DRAWS) - np.median(residual[0])
    excess -= _known_excess(warp, *first, zone_u, values)
    worst = int(np.argmax(excess))
    if excess[worst] <= _SPIKE_NATS:
        return ""
    side = "left" if worst < _SPIKE_VALUES else "right"
    return f"a spike of +{excess[worst]:.3g} nats at u_D = {values[worst]:.3g}, at the {side} end"
