import math
import pickle
import re
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import special, stats
from threadpoolctl import threadpool_limits

from references import GERMINATED, SOWN, assert_z_scores, gaussian_log_prob
from telescopic import CoupledSampler, Target, _strategies, auto, examples, sample, testsuite
from telescopic._linalg import symmetric_eigen
from telescopic._random import root_seed, tuning_draws
from telescopic._warmup import _climbs, warm_up
from telescopic.auto import Auto
from telescopic.initial import Empirical, Normal, Uniform
from telescopic.kernels import HMC, MALA, Independence, MultivariateT
from telescopic.testing import check_warp
from telescopic.warnings import ConvergenceWarning, InputWarning
from telescopic.warps import (
    LaplaceBlockWarp,
    Pullback,
    Warp,
    _detect_laplace_block,
    _Fit,
    _laplace_block_from_draws,
    _laplace_detect,
    _laplace_draws,
    _laplace_grid,
    _laplace_marginal,
    _laplace_missed,
    _PullbackTarget,
    _weigh,
    detect_laplace_block_warp,
    laplace,
)
from telescopic.warps._precision_sum import _PrecisionSum

# Targets with exact answers, and warps on given nodes.


def _grid(axes):
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(axes))


class Scales:
    # A normal random-effects model with one scale for each group of effects: y_i ~
    # N(mu + w_i, 0.7^2), w_i ~ N(0, tau_g(i)^2), mu ~ N(0, 1) and tau_g half-Cauchy(1), at
    # x = (mu, log tau, w). Given the scales, (mu, w) is Gaussian.
    noise = 0.7

    def __init__(self, *sizes):
        self.sizes = np.array(sizes)
        self.k, self.r = len(sizes), sum(sizes)
        self.ndim = 1 + self.k + self.r
        self.group = np.repeat(np.arange(self.k), sizes)
        self.drivers = np.arange(1, 1 + self.k)
        rng = np.random.default_rng(0)
        spread = np.resize([1.5, 1.0, 0.7, 2.0], self.k)[self.group]
        self.y = 0.5 + rng.standard_normal(self.r) * spread
        self.y += self.noise * rng.standard_normal(self.r)
        self.target = Target(self.log_prob, log_prob_and_grad=self, vectorize=True)

    def __call__(self, x):
        mu, t, w = x[:, 0], x[:, self.drivers], x[:, 1 + self.k :]
        with np.errstate(over="ignore", invalid="ignore"):
            precision = np.exp(-2 * t)[:, self.group]
            residual = (self.y - mu[:, None] - w) / self.noise**2
            squares = w * w * precision
            value = -0.5 * (self.noise**2 * (residual**2).sum(1) + mu**2 + squares.sum(1))
            value -= t @ (self.sizes - 1) + np.logaddexp(0, 2 * t).sum(1)
            by_group = np.stack([squares[:, self.group == g].sum(1) for g in range(self.k)], 1)
            slope = by_group - (self.sizes - 1) - 2 * special.expit(2 * t)
            grad = np.hstack([residual.sum(1)[:, None] - mu[:, None], slope])
            return value, np.hstack([grad, residual - w * precision])

    def log_prob(self, x):
        return self(x)[0]

    def fields(self, t):
        # The mode and factor of the block (mu, w) and the log marginal of the scales at t.
        r = self.r + 1
        precision = np.zeros((len(t), r, r))
        diagonal = np.arange(1, r)
        precision[:, 0, 0] = 1 + self.r / self.noise**2
        precision[:, 0, 1:] = precision[:, 1:, 0] = 1 / self.noise**2
        precision[:, diagonal, diagonal] = np.exp(-2 * t)[:, self.group] + 1 / self.noise**2
        right = np.r_[self.y.sum(), self.y] / self.noise**2
        factor = np.linalg.cholesky(precision)
        mode = np.linalg.solve(precision, np.tile(right[:, None], (len(t), 1, 1)))[:, :, 0]
        x = np.hstack([mode[:, :1], t, mode[:, 1:]])
        log_det = np.log(np.diagonal(factor, axis1=1, axis2=2)).sum(1)
        return mode, factor, self.log_prob(x) - log_det

    def draws(self, rng, steps, chains):
        # States of independent Gibbs chains after 100 steps, of shape (steps, chains, ndim):
        # tau_g^2 and the half-Cauchy's auxiliary scale are inverse gamma. Equal random numbers
        # pull chains together, so rounding does not change the draws as it does a warm-up's.
        t, out = np.zeros((chains, self.k)), np.empty((steps, chains, self.ndim))
        for step in range(-100, steps):
            mode, factor, _ = self.fields(t)
            z = rng.standard_normal((*mode.shape, 1))
            block = mode + np.linalg.solve(factor.transpose(0, 2, 1), z)[:, :, 0]
            if step >= 0:
                out[step] = np.hstack([block[:, :1], t, block[:, 1:]])
            rate = rng.standard_exponential(t.shape) / (1 + np.exp(-2 * t))
            rate += 0.5 * block[:, 1:] ** 2 @ (self.group[:, None] == np.arange(self.k))
            t = 0.5 * np.log(rate / rng.standard_gamma((self.sizes + 1) / 2, t.shape))
        return out

    def exact(self, points):
        # The posterior means and the log of the integral of the density, by the trapezoid
        # rule over the scales, whose integrand is smooth and vanishes at the ends of the
        # grid; that over the block is Gaussian.
        axis = np.linspace(-16.0, 7.0, points)
        t = _grid([axis] * self.k)
        mode, _, log_marginal = self.fields(t)
        top = log_marginal.max()
        weights = np.exp(log_marginal - top)
        total = weights.sum()
        means = np.r_[weights @ mode[:, 0], weights @ t, weights @ mode[:, 1:]] / total
        block = 0.5 * (self.r + 1) * np.log(2 * np.pi)
        return means, top + np.log(total) + self.k * np.log(axis[1] - axis[0]) + block


def _scales_warp(model, n):
    # The warp of a Scales model from the exact fields at n nodes per scale.
    axis = np.linspace(-13.0, 5.0, n)
    mode, factor, log_marginal = model.fields(_grid([axis] * model.k))
    shape, r = (n,) * model.k, model.r + 1
    return LaplaceBlockWarp(
        model.drivers,
        np.zeros(model.k),
        np.eye(model.k),
        [axis] * model.k,
        mode.reshape(*shape, r),
        factor.reshape(*shape, r, r),
        log_marginal.reshape(shape),
    )


# The seeds data as a logistic model with an intercept mu ~ N(0, 1), effects b_i of the
# plates ~ N(0, tau^2) and tau half-Cauchy(1), at x = (mu, log tau, b).
Y, N = np.array(GERMINATED), np.array(SOWN)


def logistic(x):
    mu, t, b = x[:, 0], x[:, 1], x[:, 2:]
    with np.errstate(over="ignore", invalid="ignore"):
        precision = np.exp(-2 * t)
        logit = mu[:, None] + b
        squares = precision * (b * b).sum(axis=1)
        value = np.sum(Y * logit - N * np.logaddexp(0, logit), axis=1)
        value += -0.5 * mu**2 - 0.5 * squares - 20 * t - np.logaddexp(0, 2 * t)
        residual = Y - N * special.expit(logit)
        slope = squares - 20 - 2 * special.expit(2 * t)
        effects = residual - precision[:, None] * b
        return value, np.column_stack([residual.sum(axis=1) - mu, slope, effects])


LOGISTIC = Target(lambda x: logistic(x)[0], log_prob_and_grad=logistic, vectorize=True)


def logistic_means():
    # The posterior means of mu, log tau and b_0 by quadrature, independent of the warp:
    # given (mu, tau) the plates separate, and each b_i = tau z_i is integrated over z_i.
    z = np.linspace(-8.0, 8.0, 321)
    mu = np.linspace(-1.6, 1.4, 61)
    sums, total, top = np.zeros(3), 0.0, None
    for t in np.linspace(-16.0, 3.0, 96):
        logit = mu[:, None] + np.exp(t) * z
        log_f = Y[:, None, None] * logit - N[:, None, None] * np.logaddexp(0, logit)
        log_f -= 0.5 * z * z
        peak = log_f.max(axis=2)
        f = np.exp(log_f - peak[:, :, None])
        log_marginal = (peak + np.log(f.sum(axis=2))).sum(axis=0)
        log_marginal += -0.5 * mu**2 + t - np.logaddexp(0, 2 * t)
        top = log_marginal.max() if top is None else top
        weights = np.exp(log_marginal - top)
        effect = np.exp(t) * (f[0] @ z) / f[0].sum(axis=1)
        sums += [weights @ mu, weights.sum() * t, weights @ effect]
        total += weights.sum()
    return sums / total


def _random_warp(k, r, *, sparse=False, drivers=None, block=None):
    # A warp on random node values, with rotated axes: no target is behind them. A sparse
    # factor has entries below the diagonal in its last row alone.
    rng = np.random.default_rng(90 + k)
    n = 5
    nodes = [np.linspace(-4, 4, n) + rng.uniform(-0.2, 0.2, n) for _ in range(k)]
    factors = np.tril(0.3 * rng.standard_normal((n**k, r, r)), -1)
    if sparse:
        factors[:, :-1] = 0
    diagonal = np.arange(r)
    factors[:, diagonal, diagonal] = np.exp(0.3 * rng.standard_normal((n**k, r)))
    log_marginal = -0.5 * (_grid(nodes) ** 2).sum(axis=1) + 0.1 * rng.standard_normal(n**k)
    shape = (n,) * k
    return LaplaceBlockWarp(
        range(k) if drivers is None else drivers,
        rng.standard_normal(k),
        np.eye(k) + 0.4 * rng.standard_normal((k, k)),
        nodes,
        rng.standard_normal((*shape, r)),
        factors.reshape(*shape, r, r),
        log_marginal.reshape(shape),
        block,
    )


def _random_groups(groups, r, *, drivers=None, add_precisions=False, vary=1.0):
    # As _random_warp, each group of the directions with a grid of its own. The groups agree
    # at the node 0.
    k = sum(len(each) for each in groups)
    rng = np.random.default_rng(80 + k)
    nodes = [np.linspace(-4, 4, 5) + rng.uniform(-0.2, 0.2, 5) * [1, 1, 0, 1, 1] for _ in range(k)]
    mode, lower = rng.standard_normal(r), np.tril(0.3 * rng.standard_normal((r, r)), -1)
    modes, factors, log_marginals = [], [], []
    for each in groups:
        t = _grid([nodes[i] for i in each])
        shape, size = (5,) * len(each), vary * np.tanh(np.abs(t)).sum(axis=1)
        turn = size[:, None, None] * 0.1 * rng.standard_normal((len(t), r, r))
        scale = np.exp(size[:, None] * 0.15 * rng.standard_normal((len(t), r)))
        modes.append((mode + size[:, None] * rng.standard_normal((len(t), r))).reshape(*shape, r))
        factor = np.tril(lower + turn, -1) + scale[:, :, None] * np.eye(r)
        factors.append(factor.reshape(*shape, r, r))
        log_marginals.append((-0.5 * (t**2).sum(axis=1)).reshape(shape))
    return LaplaceBlockWarp(
        range(k) if drivers is None else drivers,
        rng.standard_normal(k),
        np.eye(k) + 0.2 * rng.standard_normal((k, k)),
        nodes,
        modes,
        factors,
        log_marginals,
        groups=groups,
        add_precisions=add_precisions,
    )


# One to four drivers on one grid, first or not, with dense and sparse factors, and the block in
# a permuted order in two; and more of them, in groups with a grid each, whose modes and factors
# add up or whose precisions do. The precisions' sum is not positive definite at every point.
WARPS = {
    "1 driver, dense": lambda: _random_warp(1, 3, drivers=[2]),
    "1 driver, sparse, permuted": lambda: _random_warp(
        1, 6, sparse=True, drivers=[3], block=[5, 0, 1, 2, 4, 6]
    ),
    "2 drivers, dense, permuted": lambda: _random_warp(2, 4, drivers=[4, 1], block=[5, 0, 3, 2]),
    "2 drivers, sparse": lambda: _random_warp(2, 6, sparse=True, drivers=[0, 7]),
    "3 drivers, dense": lambda: _random_warp(3, 3, drivers=[5, 0, 2]),
    "3 drivers, sparse": lambda: _random_warp(3, 6, sparse=True),
    "4 drivers, dense": lambda: _random_warp(4, 3, drivers=[5, 0, 2, 6]),
    "4 drivers, sparse": lambda: _random_warp(4, 5, sparse=True),
    "3 drivers, a grid each": lambda: _random_groups([[0], [1], [2]], 4, drivers=[3, 0, 6]),
    "7 drivers in groups": lambda: _random_groups([[3, 0], [1], [6, 2, 4], [5]], 3),
    "9 drivers, a grid each": lambda: _random_groups([[i] for i in range(9)], 3),
    "8 drivers, two grids": lambda: _random_groups([[3, 0, 5, 7], [6, 2, 4, 1]], 2),
    "3 drivers, precisions add up": lambda: _random_groups(
        [[0], [1], [2]], 4, drivers=[3, 0, 6], add_precisions=True
    ),
    "5 drivers in groups, precisions add up": lambda: _random_groups(
        [[3, 0], [1], [2, 4]], 19, add_precisions=True, vary=0.5
    ),
}
every_warp = pytest.mark.parametrize("make", WARPS.values(), ids=WARPS)


# The map.


@every_warp
def test_the_map_inverts_and_its_jacobian_and_score_match_finite_differences(make):
    warp = make()
    d = warp.ndim
    u = np.random.default_rng(91).standard_normal((1000, d))
    x = warp.u_to_x(u)
    np.testing.assert_allclose(warp.x_to_u(x), u, rtol=0, atol=1e-11)
    root = np.random.default_rng(92).standard_normal((d, d))
    precision = root @ root.T / d + np.eye(d)
    target = Target(
        lambda x: -0.5 * np.einsum("ni,ij,nj->n", x, precision, x),
        grad=lambda x: -x @ precision,
        vectorize=True,
    )
    report = check_warp(warp, x[:20], target=target)
    assert report.passed(), report.message


@every_warp
def test_the_map_takes_each_row_independently_of_its_batch(make, monkeypatch):
    # A coupled kernel needs a state's bits not to depend on the batch it is mapped in, nor
    # on the pieces in which the splines are evaluated.
    warp = make()
    rng = np.random.default_rng(93)
    u, grad_x = rng.standard_normal((2, 16, warp.ndim))
    x, log_det, pull = warp._forward(u)
    whole = [x, log_det, pull(grad_x), *warp._inverse(x, grad_x)]
    monkeypatch.setattr(laplace, "_CHUNK_NUMBERS", 1)
    rows = []
    for i in range(16):
        x_i, log_det_i, pull_i = warp._forward(u[[i]])
        rows.append([x_i, log_det_i, pull_i(grad_x[[i]]), *warp._inverse(x_i, grad_x[[i]])])
    for field, parts in zip(whole, zip(*rows, strict=True), strict=True):
        np.testing.assert_array_equal(field, np.concatenate(parts))
    np.testing.assert_array_equal(warp._forward(u)[0], x)


@every_warp
def test_the_fused_paths_agree_with_the_public_methods(make):
    warp = make()
    u, grad_x = np.random.default_rng(94).standard_normal((2, 20, warp.ndim))
    x, log_det, pull = warp._forward(u)
    np.testing.assert_array_equal(x, warp.u_to_x(u))
    np.testing.assert_array_equal(log_det, warp.log_det_jacobian(u))
    back, log_det_back, grad_u = warp._inverse(x, grad_x)
    np.testing.assert_array_equal(back, warp.x_to_u(x))
    np.testing.assert_array_equal(grad_u, warp.grad_x_to_grad_u(x, grad_x))
    np.testing.assert_allclose(log_det_back, log_det, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(grad_u, pull(grad_x), rtol=1e-9, atol=1e-9)
    some = np.arange(20) % 3 == 0
    np.testing.assert_array_equal(pull(grad_x[some], some), pull(grad_x)[some])


@every_warp
def test_a_row_that_is_not_finite_leaves_the_others_alone_and_has_no_finite_density(make):
    warp = make()
    d = warp.ndim
    target = Target(gaussian_log_prob, grad=lambda x: -x, vectorize=True)
    good = np.random.default_rng(95).standard_normal((2 * d, d))
    bad = good.copy()
    bad[np.arange(d), np.arange(d)] = np.nan
    bad[np.arange(d, 2 * d), np.arange(d)] = np.inf
    u = np.stack([bad, good], axis=1).reshape(-1, d)
    log_prob, grad = _PullbackTarget(target, warp, cache=False).log_prob_and_grad(u)
    assert np.all(log_prob[::2] == -np.inf)
    assert np.all(grad[::2] == 0)
    expected = _PullbackTarget(target, warp, cache=False).log_prob_and_grad(good)
    np.testing.assert_array_equal(log_prob[1::2], expected[0])
    np.testing.assert_array_equal(grad[1::2], expected[1])


@every_warp
def test_the_map_stays_monotone_and_invertible_past_its_grid(make):
    # The grids end at 4.
    warp = make()
    first = warp.drivers[0]
    u = np.zeros((61, warp.ndim))
    u[:, first] = np.linspace(-8.0, 8.0, 61)
    x = warp.u_to_x(u)
    t = (x[:, warp.drivers] - warp.center) @ np.linalg.inv(warp.axes).T
    assert np.all(np.isfinite(x))
    assert np.all(np.diff(t[:, 0]) > 0)
    assert t[0, 0] < -100
    assert t[-1, 0] > 100
    assert np.all(np.isfinite(warp.log_det_jacobian(u)))
    np.testing.assert_allclose(warp.x_to_u(x)[:, first], u[:, first], rtol=0, atol=1e-10)


def test_a_pickled_warp_is_the_same_map():
    warp = _random_warp(2, 4, drivers=[4, 1], block=[5, 0, 3, 2])
    copy = pickle.loads(pickle.dumps(warp))
    u = np.random.default_rng(96).standard_normal((20, 6))
    np.testing.assert_array_equal(copy.block, [5, 0, 3, 2])
    np.testing.assert_array_equal(copy.u_to_x(u), warp.u_to_x(u))
    assert repr(copy) == repr(warp) == "LaplaceBlockWarp(drivers=[4, 1], ndim=6, nodes=5 x 5)"
    warp = _random_groups([[2, 0], [1]], 3)
    copy = pickle.loads(pickle.dumps(warp))
    np.testing.assert_array_equal(copy.u_to_x(u), warp.u_to_x(u))
    assert repr(copy) == repr(warp)
    assert repr(warp) == "LaplaceBlockWarp(drivers=[0, 1, 2], ndim=6, nodes=5 x 5 + 5)"
    warp = _random_groups([[2, 0], [1]], 3, add_precisions=True)
    copy = pickle.loads(pickle.dumps(warp))
    assert repr(copy) == repr(warp)
    assert repr(warp).endswith("nodes=5 x 5 + 5, add_precisions=True)")
    np.testing.assert_array_equal(copy.u_to_x(u), warp.u_to_x(u))


def _shared_mean(s):
    # The block's Gaussian given the log scales s: a mean mu ~ N(0, 10), effects
    # b_j ~ N(mu, e^(2 s_0)) and c_j ~ N(mu, e^(2 s_1)), and a measurement of each effect. Its
    # mode, its factor and the log of the marginal of s ~ N(0, I).
    r = 8
    y = 3 * np.random.default_rng(5).standard_normal(r - 1)
    precision, slope = np.diag(np.r_[0.1, np.full(r - 1, 2.0)]), np.r_[0.0, 2 * y]
    for j in range(1, r):
        pull = np.zeros(r)
        pull[[0, j]] = -1, 1
        precision += np.exp(-2 * s[int(j > 4)]) * np.outer(pull, pull)
    mode = np.linalg.solve(precision, slope)
    factor = np.linalg.cholesky(precision)
    height = 0.5 * slope @ mode - np.log(np.diag(factor)).sum() - s @ [4, 3] - 0.5 * s @ s
    return mode, factor, height


@pytest.mark.parametrize("add_precisions", [True, False])
def test_precisions_add_up_where_the_effects_of_two_scales_share_a_mean(add_precisions):
    # From a grid for each scale, the block is exact where both are at nodes, off the axes of
    # the grids too. The sum of the changes in the modes and factors is not: where s_0 is -4,
    # the effects are held to within 0.02 of the mean, and it puts them many times that off.
    t = np.linspace(-4, 4, 9)
    along = [
        [_shared_mean(np.array(at)) for at in side]
        for side in ([(v, 0) for v in t], [(0, v) for v in t])
    ]
    values = [[np.array(each) for each in zip(*side, strict=True)] for side in along]
    warp = LaplaceBlockWarp(
        [0, 1],
        np.zeros(2),
        np.eye(2),
        [t, t],
        *([each[i] for each in values] for i in range(3)),
        groups=[[0], [1]],
        add_precisions=add_precisions,
    )
    s = _grid([t, t])
    exact = [_shared_mean(each) for each in s]
    fields = warp._at(s)
    off = np.array(
        [
            np.abs(factor.T @ (mode - m)).max()
            for (mode, factor, _), m in zip(exact, fields.mode, strict=True)
        ]
    )
    log_det = np.array([np.log(np.diag(factor)).sum() for _, factor, _ in exact])
    if add_precisions:
        assert off.max() < 1e-6
        np.testing.assert_allclose(fields.log_det, log_det, atol=1e-9)
    else:
        assert off.max() > 20


def test_precisions_that_do_not_add_up_to_one_leave_the_sum_of_the_factors():
    # Each driver halves the standard deviation of one effect; with both at 0.1 of the center's
    # precision, P_0 + P_1 - P_c = (0.1 + 0.1 - 1) P_c.
    t = np.linspace(-2, 2, 5)
    factors = np.exp(0.5 * np.log(10) * t / 2)[:, None, None]
    given = [0, 1], np.zeros(2), np.eye(2), [t, t], [np.zeros((5, 1))] * 2, [factors] * 2
    both, plain = (
        LaplaceBlockWarp(*given, [-(t**2) / 2] * 2, groups=[[0], [1]], add_precisions=each)
        for each in (True, False)
    )
    s = np.array([[-2.0, -2.0], [2.0, 2.0], [-2.0, 2.0]])
    fields = both._at(s)
    np.testing.assert_array_equal(fields.summed, [False, True, True])
    np.testing.assert_allclose(np.exp(2 * fields.log_det), [0.01, 19, 9.1], rtol=1e-12)
    np.testing.assert_allclose(np.exp(2 * plain._at(s).log_det), [0.01, 100, 1], rtol=1e-12)


def test_groups_give_the_product_of_the_warps_of_independent_parts():
    # Two funnels side by side: one warp with a grid for each driver is both their warps.
    t = np.linspace(-4.0, 4.0, 9)
    wide = np.exp(-0.5 * t)
    one = LaplaceBlockWarp(
        [0], [0.5], [[3.0]], [t], np.zeros((9, 1)), wide[:, None, None], -0.5 * t**2
    )
    modes = np.zeros((9, 2))
    factors = [
        np.array([np.diag(each) for each in rows])
        for rows in (
            np.column_stack([wide, np.ones(9)]),
            np.column_stack([np.ones(9), wide]),
        )
    ]
    both = LaplaceBlockWarp(
        [0, 2],
        [0.5, 0.5],
        3 * np.eye(2),
        [t, t],
        [modes, modes],
        factors,
        [-0.5 * t**2] * 2,
        groups=[[0], [1]],
    )
    u = np.random.default_rng(98).standard_normal((50, 4))
    x = both.u_to_x(u)
    np.testing.assert_allclose(x[:, :2], one.u_to_x(u[:, :2]), rtol=1e-12)
    np.testing.assert_allclose(x[:, 2:], one.u_to_x(u[:, 2:]), rtol=1e-12)
    np.testing.assert_allclose(
        both.log_det_jacobian(u),
        one.log_det_jacobian(u[:, :2]) + one.log_det_jacobian(u[:, 2:]),
        atol=1e-12,
    )


@pytest.mark.parametrize("k", [3, 4])
def test_a_warp_of_many_drivers_does_not_depend_on_the_number_of_blas_threads(k):
    # A worker process builds the pickled warp again, with its own number of threads.
    warp = _random_warp(k, 40)
    x = warp.u_to_x(np.random.default_rng(97).standard_normal((20, k + 40)))
    data = pickle.dumps(warp)
    with threadpool_limits(1):
        alone = pickle.loads(data)
    with threadpool_limits(4):
        shared = pickle.loads(data)
        np.testing.assert_array_equal(shared.x_to_u(x), alone.x_to_u(x))
    for one, other in zip(shared._marginal._joint, alone._marginal._joint, strict=True):
        np.testing.assert_array_equal(one, other)


def test_a_node_far_out_does_not_cost_the_map_its_precision():
    t = np.append(np.linspace(-4.0, 4.0, 9), 1000.0)
    log_marginal = np.append(-(t[:-1] ** 2) / 2, -40.0)
    warp = LaplaceBlockWarp(
        [0], [0.0], [[1.0]], [t], np.zeros((10, 1)), np.ones((10, 1, 1)), log_marginal
    )
    u = np.random.default_rng(97).standard_normal((200, 2))
    np.testing.assert_allclose(warp.x_to_u(warp.u_to_x(u)), u, rtol=0, atol=1e-11)


def _arguments(**changes):
    t = np.linspace(-3.0, 3.0, 5)
    arguments = {
        "drivers": [0, 1],
        "center": np.zeros(2),
        "axes": np.eye(2),
        "nodes": [t, t],
        "modes": np.zeros((5, 5, 2)),
        "factors": np.tile(np.eye(2), (5, 5, 1, 1)),
        "log_marginal": -0.5 * (t[:, None] ** 2 + t**2),
    }
    return {**arguments, **changes}


@pytest.mark.parametrize(
    ("changes", "error", "match"),
    [
        ({"drivers": [0.0, 1.0]}, TypeError, "drivers must be a vector of integers"),
        ({"drivers": []}, (TypeError, ValueError), "drivers must"),
        (
            {"drivers": [0, 1, 2, 3, 4]},
            ValueError,
            "drivers must name 1 to 4 coordinates, not 5; give groups",
        ),
        ({"drivers": [1, 1]}, ValueError, r"drivers must be different coordinates in \[0, 4\)"),
        ({"drivers": [0, 4]}, ValueError, r"drivers must be different coordinates in \[0, 4\)"),
        ({"drivers": [-1, 0]}, ValueError, r"drivers must be different coordinates in \[0, 4\)"),
        ({"center": [0.0]}, ValueError, "center"),
        ({"axes": np.eye(3)}, ValueError, r"axes must have shape \(2, 2\)"),
        ({"nodes": [np.arange(5.0)]}, ValueError, "nodes must be 2 strictly increasing vectors"),
        ({"nodes": [np.zeros(5), np.arange(5.0)]}, ValueError, "strictly increasing vectors"),
        ({"nodes": [np.arange(2.0), np.arange(5.0)]}, ValueError, "at least 3 values"),
        ({"modes": np.zeros((5, 4, 2))}, ValueError, r"modes must have shape \(5, 5, r\)"),
        ({"modes": np.full((5, 5, 2), np.nan)}, ValueError, "modes must be finite"),
        ({"factors": np.ones((5, 5, 2, 3))}, ValueError, "factors must have shape"),
        ({"factors": np.ones((5, 5, 2, 2))}, ValueError, "factors must be lower triangular"),
        ({"factors": np.zeros((5, 5, 2, 2))}, ValueError, "factors must have a positive diagonal"),
        ({"log_marginal": np.zeros(5)}, ValueError, r"log_marginal must have shape \(5, 5\)"),
        ({"log_marginal": np.full((5, 5), -np.inf)}, ValueError, "log_marginal must be finite"),
        ({"block": [2, 2]}, ValueError, "block must be every coordinate other than the drivers"),
        ({"block": [0, 2]}, ValueError, "block must be every coordinate other than the drivers"),
    ],
)
def test_the_warp_rejects_invalid_arguments_by_name(changes, error, match):
    with pytest.raises(error, match=match):
        LaplaceBlockWarp(**_arguments(**changes))


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"groups": []}, "groups must hold each of 0 to 1 once"),
        ({"groups": [[0], [0]]}, "groups must hold each of 0 to 1 once"),
        ({"drivers": range(5), "groups": [range(5)]}, "groups must hold 1 to 4 directions each"),
        ({"modes": [np.zeros((5, 2))]}, "modes must be a sequence of one array for each group"),
        ({"factors": np.ones((2, 5, 2, 2))}, "factors must be a sequence of one array"),
        ({"modes": [np.zeros((5, 2)), np.zeros((4, 2))]}, r"modes\[1\] must have shape \(5, r\)"),
        ({"modes": [np.zeros((5, 2)), np.ones((5, 2))]}, "must agree between the groups"),
        ({"nodes": [np.arange(5.0), np.arange(1.0, 6.0)]}, "nodes must include 0"),
    ],
)
def test_the_warp_rejects_invalid_groups_by_name(changes, match):
    t = np.linspace(-3.0, 3.0, 5)
    arguments = {
        "modes": [np.zeros((5, 2))] * 2,
        "factors": [np.tile(np.eye(2), (5, 1, 1))] * 2,
        "log_marginal": [-0.5 * t**2] * 2,
        "groups": [[0], [1]],
    }
    with pytest.raises(ValueError, match=match):
        LaplaceBlockWarp(**_arguments(**{**arguments, **changes}))


# The marginal of the drivers.


def test_the_marginal_map_of_a_funnel_is_that_of_its_driver():
    # From exact nodes of Neal's funnel, v ~ N(0, 9), so that u_D = v / 3. The factor
    # e^(-v/2) I is interpolated in its logarithm, exactly, so that given v the block is
    # N(0, I) in u.
    v = np.linspace(-16.0, 16.0, 33)
    factors = np.exp(-v / 2)[:, None, None] * np.eye(3)
    warp = LaplaceBlockWarp([0], [0.0], [[1.0]], [v], np.zeros((33, 3)), factors, -(v**2) / 18)
    u = np.zeros((25, 4))
    u[:, 0] = np.linspace(-3.0, 3.0, 25)
    z = warp.u_to_x(u)[:, 0] / 3
    np.testing.assert_allclose(z, u[:, 0], rtol=0, atol=2e-3)
    funnel = examples.funnel(4)
    target = Target(funnel.log_prob, grad=funnel.grad, vectorize=True)
    blocks = np.random.default_rng(97).standard_normal((20, 25, 4))
    blocks[:, :, 0] = u[:, 0]
    pulled = _PullbackTarget(target, warp, cache=False).log_prob(blocks.reshape(-1, 4))
    residual = pulled + 0.5 * (blocks**2).sum(axis=2).ravel()
    assert np.ptp(residual.reshape(20, 25), axis=0).max() <= 1e-9


def test_the_target_keeps_its_tails_through_the_warp_that_the_detector_finds():
    # Given x_0 ~ N(1, 1/2) the banana's other coordinate is Gaussian, so the fit is exact. A
    # share of 0.03 of the t_3 in the marginal put this residual below -9,000 at u_0 = -4 and 4,
    # and the intervals, which the few chains out there decide, covered in half of the runs.
    banana = examples.banana()
    target = Target(banana.log_prob, grad=banana.grad, vectorize=True)
    points = np.random.default_rng(1).standard_normal((16, 2))
    warp = detect_laplace_block_warp(target, points, rng=2)
    assert warp.drivers.tolist() == [0]
    u = np.zeros((17, 2))
    u[:, 0] = np.linspace(-4.0, 4.0, 17)
    residual = _PullbackTarget(target, warp, cache=False).log_prob(u) + 0.5 * u[:, 0] ** 2
    assert np.ptp(residual) <= 0.1


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_the_tails_stay_as_the_fine_grid_grows_coarser_with_more_drivers(k):
    # An exact fit of N(0, I). With four drivers, points placed evenly in v alone put the
    # residual at -16 at u_0 = 4.
    t = np.linspace(-5.0, 5.0, 9)
    nodes = np.stack(np.meshgrid(*[t] * k, indexing="ij"), axis=-1)
    shape = nodes.shape[:-1]
    warp = LaplaceBlockWarp(
        range(k),
        np.zeros(k),
        np.eye(k),
        [t] * k,
        np.zeros((*shape, 1)),
        np.ones((*shape, 1, 1)),
        -0.5 * (nodes**2).sum(axis=-1),
    )
    u = np.zeros((17, k + 1))
    u[:, 0] = np.linspace(-4.0, 4.0, 17)
    x = warp.u_to_x(u)
    residual = -0.5 * (x**2).sum(axis=1) + warp.log_det_jacobian(u) + 0.5 * u[:, 0] ** 2
    assert np.ptp(residual) <= 0.4


def test_past_the_grid_the_marginal_continues_from_the_face_with_the_tails_of_a_t3():
    # Of a grid that ends at 2 standard deviations, with exact nodes of N(0, 1).
    t = np.linspace(-2.0, 2.0, 9)
    warp = LaplaceBlockWarp(
        [0], [0.0], [[1.0]], [t], np.zeros((9, 1)), np.ones((9, 1, 1)), -(t**2) / 2
    )
    x = np.zeros((6, 2))
    x[:, 0] = [2.0, 2.1, 3.0, 5.0, 20.0, 100.0]
    # The density of x_0 under N(0, 1) in u_0: the block's coordinate is its own u.
    u = warp.x_to_u(x)
    log_q = -0.5 * u[:, 0] ** 2 - warp.log_det_jacobian(u)
    scale = warp._marginal._scale[0]
    log_t3 = -2 * np.log1p((x[:, 0] / scale) ** 2 / 3)
    np.testing.assert_allclose(log_q - log_q[0], log_t3 - log_t3[0], rtol=0, atol=2e-2)


@pytest.mark.parametrize(("sizes", "points"), [((8,), 2001), ((6, 5), 201), ((4, 4, 4), 61)])
def test_an_exact_fit_pulls_the_target_back_to_a_standard_gaussian(sizes, points):
    # Independence Metropolis-Hastings with N(0, I) accepts nearly every draw, and the mean
    # importance weight is the target's mass, within 4 standard errors.
    model = Scales(*sizes)
    warp = _scales_warp(model, 25)
    u = np.random.default_rng(98).standard_normal((4000, model.ndim))
    pulled = _PullbackTarget(model.target, warp, cache=False).log_prob(u)
    normal = MultivariateT(np.zeros(model.ndim), np.eye(model.ndim), df=None)
    fit = _weigh(pulled - normal.log_density(u))
    assert fit.acceptance >= 0.95
    error = np.sqrt((1 / fit.effective - 1) / len(u))
    assert abs(fit.log_mass - model.exact(points)[1]) <= 4 * error


@pytest.mark.parametrize("side", [-1.0, 1.0])
def test_both_tails_of_a_driver_keep_their_precision(side):
    # One minus the normal distribution function rounds to 0 past 8.3 on the right, so each
    # side is mapped from its own tail: u to x and back, and the two log-determinants.
    warp = _scales_warp(Scales(8), 25)
    u = np.zeros((4, warp.ndim))
    u[:, warp.drivers[0]] = side * np.array([5.0, 8.0, 12.0, 20.0])
    x, there = warp._forward(u)[:2]
    back, again = warp._inverse(x)[:2]
    np.testing.assert_allclose(back, u, rtol=0, atol=1e-6)
    np.testing.assert_allclose(there, again, rtol=0, atol=1e-6)


def test_a_marginal_deeper_than_40_nats_counts_as_40_below_its_maximum():
    # The end node lies behind a wall, as at the edge of a support. A spline through its fall
    # of 10^4 nats would overshoot between the nodes beside it.
    t = np.linspace(-4.0, 4.0, 9)
    walled = np.append(-(t[:-1] ** 2) / 2, -1e4)
    raised = np.maximum(walled, -40.0)
    u = np.random.default_rng(99).standard_normal((50, 3))
    maps = [
        LaplaceBlockWarp(
            [0], [0.0], [[1.0]], [t], np.zeros((9, 2)), np.tile(np.eye(2), (9, 1, 1)), m
        )
        for m in (walled, raised)
    ]
    np.testing.assert_array_equal(maps[0].u_to_x(u), maps[1].u_to_x(u))


# The measure of a fit.


@pytest.mark.parametrize(
    ("weights", "effective", "acceptance", "mass"),
    [
        ([2.0, 2.0, 2.0, 2.0], 1.0, 1.0, 2.0),
        ([3.0, 1.0], 0.8, 0.5, 2.0),  # (3 + 1)^2 / (2 (9 + 1)); min(3, 1) over the mean
        ([1.0, 3.0, 2.0], 6 / 7, 2 / 3, 2.0),  # the smaller of a pair is 1, 1 and 2
        ([0.0, 1.0, 0.0, np.nan], 0.25, 0.0, 0.25),  # a chain at the 1 never leaves
        ([0.0, 0.0], 0.0, 0.0, 0.0),
        ([np.nan, np.nan], 0.0, 0.0, 0.0),
    ],
)
def test_weigh_gives_the_effective_share_the_acceptance_and_the_mass(
    weights, effective, acceptance, mass
):
    with np.errstate(divide="ignore"):
        log_weights = np.log(weights)
        expected = [effective, acceptance, np.log(mass)]
    for shift in (0.0, 5000.0):  # weights that overflow without their logarithms
        fit = _weigh(log_weights + shift)
        shifted = expected[2] + shift
        np.testing.assert_allclose(fit, [*expected[:2], shifted], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    ("fit", "other", "better"),
    [
        ((0.6, 0.0), (0.5, 0.0), True),
        ((0.5, 0.0), (0.6, 0.0), False),
        ((0.3, 1.1), (0.9, 0.0), True),  # more than e times the mass
        ((0.3, 0.9), (0.9, 0.0), False),
        ((0.9, 0.0), (0.3, 1.1), False),
    ],
)
def test_the_better_fit_has_the_larger_share_unless_the_other_finds_much_more_mass(
    fit, other, better
):
    fits = [_Fit(effective, 0.5, log_mass) for effective, log_mass in (fit, other)]
    assert _laplace_detect._better(*fits) == better


# The detector.


def test_only_entries_that_are_rounding_at_every_node_are_dropped_whatever_the_units():
    factors = np.tile(np.eye(3), (4, 1, 1))
    factors[:, 1, 0] = 1e-9  # rounding at every node
    factors[:, 2, 0] = 1e-9
    factors[2, 2, 0] = 0.1  # not at this one
    factors[:, 2, 1] = -0.5
    expected = factors.copy()
    expected[:, 1, 0] = 0.0
    np.testing.assert_array_equal(_laplace_grid._drop_noise(factors), expected)
    units = np.array([1e-8, 1.0, 1e8])[:, None]
    np.testing.assert_array_equal(_laplace_grid._drop_noise(factors * units), expected * units)


@pytest.mark.parametrize("width", [2.0, 0.05])
def test_the_detector_finds_the_scale_of_a_logistic_model(width):
    rng = np.random.default_rng(1)
    points = rng.uniform(-width, width, (16, 23))
    saved = points.copy()
    warp, reason, fit = _detect_laplace_block(LOGISTIC, points, rng)
    np.testing.assert_array_equal(points, saved)
    np.testing.assert_array_equal(warp.drivers, [1])
    assert reason.startswith("22 coordinates close to Gaussian given coordinate 1; ")
    assert fit.effective >= 0.9
    assert fit.acceptance >= 0.85


def test_the_detector_finds_the_two_scales_of_a_random_effects_model():
    # The mean importance weight of its draws is the integral of the density, so the fit
    # misses no part of the target. The automatic mode compares this mass with that of a
    # mode's Gaussian.
    model = Scales(12, 10)
    rng = np.random.default_rng(0)
    points = 0.3 * rng.standard_normal((16, model.ndim))
    warp, _, fit = _detect_laplace_block(model.target, points, rng)
    assert set(warp.drivers) >= {1, 2}
    assert fit.effective >= 0.9
    np.testing.assert_allclose(fit.log_mass, model.exact(201)[1], atol=0.1)


def test_the_detector_refuses_a_scale_whose_tail_it_cannot_reach():
    # A scale prior of tau^-0.9 leaves the marginal of log tau a left tail that falls by 0.1
    # per unit; the block narrows with it until the finite differences fail.
    case = testsuite.load("normal_means", d=10)

    def grad(x):
        g = case.grad(x)
        g[..., 1] -= 0.9
        return g

    target = Target(lambda x: case.log_prob(x) - 0.9 * x[..., 1], grad=grad, vectorize=True)
    for seed in range(3):
        rng = np.random.default_rng(seed)
        points = 3.0 * rng.standard_normal((16, 10))
        warp, reason, fit = _detect_laplace_block(target, points, rng)
        assert warp is None
        assert "has fallen only" in reason
        assert "the mass past it is not known" in reason
        assert fit == _Fit(0.0, 0.0, -np.inf)


def _effects(prior, sizes):
    # Effects b ~ N(0, e^(2s)) in groups with the log scales s, whose log-density and gradient
    # prior gives, at x = (s, b).
    k, group = len(sizes), np.repeat(np.arange(len(sizes)), sizes)

    def both(x):
        s, b = x[:, :k], x[:, k:]
        with np.errstate(over="ignore", invalid="ignore"):
            precision = np.exp(-2 * s)[:, group]
            squares = b * b * precision
            value, slope = prior(s)
            value = value - 0.5 * squares.sum(axis=1) - s @ np.array(sizes, dtype=float)
            by_group = np.stack([squares[:, group == g].sum(axis=1) for g in range(k)], axis=1)
            return value, np.hstack([slope + by_group - np.array(sizes), -b * precision])

    return Target(lambda x: both(x)[0], log_prob_and_grad=both, vectorize=True)


def _two_places(first, second):
    # An equal mixture of N(first, I) and N(second, I).
    centers = np.array([first, second], dtype=float)

    def prior(s):
        away = s[:, None] - centers
        log_p = -0.5 * (away**2).sum(axis=2)
        total = np.logaddexp(log_p[:, 0], log_p[:, 1])
        share = np.exp(log_p - total[:, None])
        return total, -(share[:, :, None] * away).sum(axis=1)

    return prior


def _funnel_of_scales(s):
    # The second log scale follows the square of the first: a ridge off every straight axis.
    a, b = s[:, 0], s[:, 1] - s[:, 0] ** 2 / 2
    grad = np.stack([-a / 4 + b * a, -b], axis=1)
    return -(a**2) / 8 - b**2 / 2, grad


@pytest.mark.parametrize(
    ("prior", "sizes", "center", "width", "match"),
    [
        (_two_places([0.0], [-12.0]), (6,), [0.0], 1.0, "rises again past the end"),
        (_two_places([0.0, 0.0], [12.0, -12.0]), (6, 6), [6.0, -6.0], 6.0, "marginal"),
        (_funnel_of_scales, (6, 6), [0.0, 0.0], 1.0, "marginal|more than one mode"),
    ],
    ids=["one scale", "two scales", "curved ridge"],
)
def test_the_detector_refuses_drivers_with_mass_off_the_grid(prior, sizes, center, width, match):
    # The draws of a fit near one place cannot show the mass in the other, so a run through
    # it would be confidently wrong.
    target = _effects(prior, sizes)
    k = len(sizes)
    for seed in range(8):
        rng = np.random.default_rng(seed)
        points = rng.standard_normal((16, k + sum(sizes)))
        points[:, :k] = center + width * points[:, :k]
        warp, reason, _ = _detect_laplace_block(target, points, rng)
        assert warp is None
        assert re.search(match, reason)


def test_the_grid_reaches_the_corners_where_one_scale_sets_the_width_of_another():
    # s_1 ~ N(0, 1) and s_2 ~ N(0, e^(0.6 s_1)): at s = (3, 5) the marginal lies 13 nats above
    # what its falls along the two axes from the maximum add up to. A fit without those corners
    # has a share of 0.77 to 0.91, and holds the chains that reach the mass there.
    def prior(s):
        a, b, precision = s[:, 0], s[:, 1], np.exp(-0.6 * s[:, 0])
        grad = np.stack([-a + 0.3 * b * b * precision - 0.3, -b * precision], axis=1)
        return -(a**2) / 2 - b * b * precision / 2 - 0.3 * a, grad

    target = _effects(prior, (4, 4))
    for seed in range(3):
        rng = np.random.default_rng(seed)
        warp, _, fit = _detect_laplace_block(target, rng.standard_normal((16, 10)), rng)
        assert sorted(warp.drivers.tolist()) == [0, 1]
        assert fit.effective >= 0.95


@pytest.mark.parametrize("far", [3.0, 5.0])
def test_a_start_far_out_does_not_hide_a_nearer_one_on_another_maximum(far):
    # The walk to the farther start steps over the second place, 18 units away.
    place = np.array([12.2, -13.8])
    target = _effects(_two_places([0.0, 0.0], place), (7, 3))
    rng = np.random.default_rng(1)
    points = rng.standard_normal((16, 12))
    points[3, :2] = place
    points[3, 2:] *= np.exp(np.repeat(place, (7, 3)))
    points[7, :2] = far * place
    warp, reason, _ = _detect_laplace_block(target, points, rng)
    assert warp is None
    assert "marginal" in reason


@pytest.mark.parametrize("far", [3.0, 300.0])
def test_the_detector_never_evaluates_the_target_at_no_points(monkeypatch, far):
    # A user's log-density may take a maximum over its rows, which fails without any. Most
    # steps of the walks to the starts off the grid have no start between them, and at 300 the
    # walks end where the scales leave the float64 range and the block has no mode.
    target = _effects(lambda s: (-0.5 * (s**2).sum(axis=1), -s), (7, 3))
    rows = []

    def counted(function):
        def call(x):
            rows.append(len(x))
            return function(x)

        return call

    for name in ("log_prob", "log_prob_and_grad"):
        monkeypatch.setattr(target, name, counted(getattr(target, name)))
    rng = np.random.default_rng(1)
    points = rng.standard_normal((16, 12))
    points[3, :2] = far * np.array([4.0, -4.0])
    points[7, :2] = far * np.array([4.0, 4.0])
    _detect_laplace_block(target, points, rng)
    assert min(rows) > 0


def test_the_detector_refuses_a_block_with_two_modes():
    def both(x):
        value, grad = logistic(x[:, :-1])
        up, down = -0.5 * (x[:, -1] - 5) ** 2, -0.5 * (x[:, -1] + 5) ** 2
        total = np.logaddexp(up, down)
        slope = 5 * (np.exp(up - total) - np.exp(down - total)) - x[:, -1]
        return value + total, np.column_stack([grad, slope])

    target = Target(lambda x: both(x)[0], log_prob_and_grad=both, vectorize=True)
    rng = np.random.default_rng(1)
    points = rng.uniform(-2, 2, (16, 24))
    points[:, -1] *= 3
    warp, reason, _ = _detect_laplace_block(target, points, rng)
    assert warp is None
    assert reason == "the block has more than one mode"


@pytest.mark.parametrize("unit", [1e-7, 1e6])
def test_the_fit_does_not_depend_on_the_units_of_a_coordinate(unit):
    scales = np.ones(23)
    scales[0] = unit

    def scaled(x):
        value, grad = logistic(x / scales)
        return value, grad / scales

    target = Target(lambda x: scaled(x)[0], log_prob_and_grad=scaled, vectorize=True)
    points = np.random.default_rng(1).uniform(-2, 2, (16, 23))
    fits = [
        _detect_laplace_block(t, p, np.random.default_rng(2))[2].effective
        for t, p in ((LOGISTIC, points), (target, points * scales))
    ]
    np.testing.assert_allclose(fits[1], fits[0], rtol=0.01)


def test_the_detector_says_why_a_target_has_no_block():
    double_exponential = Target(
        lambda x: -np.abs(x).sum(axis=1), grad=lambda x: -np.sign(x), vectorize=True
    )
    line = Target(gaussian_log_prob, grad=lambda x: -x, vectorize=True)
    for target, d, match in (
        (double_exponential, 4, "no 1 to 3 coordinates leave the others a mode"),
        (line, 1, "one dimension"),
    ):
        rng = np.random.default_rng(2)
        warp, reason, _ = _detect_laplace_block(target, rng.standard_normal((16, d)), rng)
        assert warp is None
        assert re.search(match, reason)
    points = np.ones((16, 2)) * [[1.0, 2.0]]
    reason = _detect_laplace_block(line, points, np.random.default_rng(3))[1]
    assert reason == "a coordinate of the points has no spread"


def test_the_detector_is_deterministic_under_its_seed_and_checks_its_target():
    points = np.random.default_rng(4).uniform(-2, 2, (16, 23))
    first, again = (detect_laplace_block_warp(LOGISTIC, points, rng=5) for _ in range(2))
    u = np.random.default_rng(6).standard_normal((5, 23))
    np.testing.assert_array_equal(first.u_to_x(u), again.u_to_x(u))
    with pytest.raises(TypeError, match="target"):
        detect_laplace_block_warp(LOGISTIC.log_prob, points)
    with pytest.raises(ValueError, match="requires a target with a gradient"):
        detect_laplace_block_warp(Target(gaussian_log_prob, vectorize=True), points)
    for wrong, match in (
        (points[0], "shape"),
        (points[:1], "shape"),
        (np.where(points > 1.9, np.nan, points), "finite"),
    ):
        with pytest.raises(ValueError, match=f"points must .*{match}"):
            detect_laplace_block_warp(LOGISTIC, wrong)


# The automatic mode.


@pytest.fixture(scope="module")
def four_scales():
    # A model of four scales and draws of its posterior. From those of 6 of the seeds 3 to 12 the
    # search misses the fourth and weakest scale; from those of seed 3 it finds it.
    model = Scales(6, 5, 5, 4)
    return model, model.draws(np.random.default_rng(3), 80, 16)


def test_the_warm_up_goes_to_the_bulk_whatever_the_units_and_a_chain_that_cannot_move():
    # Standard deviations of 0.01 to 100 from a start 30 to 3000 of them away, and one chain
    # that sits where the gradient sends every trajectory out of the support.
    sds = np.array([0.01, 1.0, 100.0])

    def both(x):
        value, grad = -0.5 * ((x / sds) ** 2).sum(1), -x / sds**2
        trap = x[:, 1] < -100
        return np.where(trap, -1e4, value), np.where(trap[:, None], 1e200, grad)

    target = Target(lambda x: both(x)[0], log_prob_and_grad=both, vectorize=True)
    rng = np.random.default_rng(0)
    starts = np.array([30.0, 3.0, 0.3]) * sds * rng.standard_normal((16, 3))
    starts[0, 1] = -200.0
    states, log_probs = warm_up(target, starts, np.random.default_rng(1))
    assert states.shape == (320, 16, 3)
    np.testing.assert_array_equal(states[-1, 0], starts[0])
    late = states[-80:, 1:].reshape(-1, 3) / sds
    np.testing.assert_allclose(late.mean(0), 0, atol=0.3)
    np.testing.assert_allclose(late.std(0), 1, rtol=0.25)
    np.testing.assert_array_equal(log_probs[-1], target.log_prob(states[-1]))
    again, _ = warm_up(target, starts, np.random.default_rng(1))
    np.testing.assert_array_equal(states, again)


def test_the_warm_up_goes_on_where_60_percent_of_the_chains_climb():
    level = np.zeros((320, 16))
    for climbing, goes_on in ((0, False), (9, False), (10, True), (16, True)):
        log_probs = level.copy()
        log_probs[:, :climbing] += np.arange(320)[:, None]
        assert _climbs(log_probs) == goes_on


@pytest.mark.parametrize(("ratio", "goes_on"), [(10.0, False), (1000.0, True)])
def test_the_warm_up_goes_on_while_its_chains_climb(ratio, goes_on):
    # A rotated Gaussian, which a diagonal metric does not whiten: 320 iterations end about 40
    # below the median log-density where its scales are 1,000 apart. With scales 10 apart they
    # reach the bulk, where chance doubles the number in one case of four.
    q = np.linalg.qr(np.random.default_rng(5).standard_normal((10, 10)))[0]
    precision = q * np.geomspace(1 / ratio, 1, 10) ** -2.0 @ q.T
    target = Target(
        lambda x: -0.5 * ((x @ precision) * x).sum(1),
        grad=lambda x: -x @ precision,
        vectorize=True,
    )
    starts = np.random.default_rng(0).uniform(-5, 5, (16, 10))
    states, log_probs = warm_up(target, starts, np.random.default_rng(9))
    assert len(states) == len(log_probs)
    assert (len(states) == 2560) == goes_on
    np.testing.assert_array_equal(log_probs[-1], target.log_prob(states[-1]))
    assert abs(np.median(log_probs[-len(states) // 4 :]) + 4.67) < 5
    if goes_on:
        assert np.median(log_probs[240:320]) < -30


def _settled(states):
    # The draws that the automatic mode searches: the states of every chain at the start and the
    # end of the last quarter.
    return np.concatenate(states[[-len(states) // 4, -1]])


def _searched(model):
    # A warm-up of the model, the draws to search and those to check, and the generator.
    rng = np.random.default_rng(1)
    states, _ = warm_up(model.target, rng.uniform(-2, 2, (16, model.ndim)), rng)
    return _settled(states), states[-1], rng


@pytest.mark.parametrize("sizes", [(8,), (12, 10), (6, 5, 5)])
def test_the_search_after_a_warm_up_finds_how_many_drivers_there_are(sizes):
    model = Scales(*sizes)
    warp, _, fit = _laplace_block_from_draws(model.target, *_searched(model))
    np.testing.assert_array_equal(warp.drivers, model.drivers)
    assert fit.acceptance >= 0.95


def test_three_scales_that_share_a_mean_take_no_grid_of_three_axes():
    # That grid alone takes 70,000 gradients, and the precisions add up as well without it.
    model = Scales(6, 5, 5)
    searched = _searched(model)
    before = model.target.n_grad
    warp, _, fit = _laplace_block_from_draws(model.target, *searched)
    assert warp.add_precisions
    assert max(map(len, warp.groups)) < 3
    assert fit.effective > 0.9
    assert model.target.n_grad - before < 50_000


@pytest.mark.parametrize(("sizes", "nodes"), [((5,) * 6, 5000), ((8,) * 8, 2500)])
def test_the_cost_of_a_search_grows_with_the_drivers_and_not_as_a_power(sizes, nodes):
    # One grid over 8 drivers would have 10^9 nodes, and one over the three that interact most
    # has up to 5,000. The sum over several leaves something out. The weakest driver may be left
    # out: 5 of 39 searches over 6 drivers, which differed by rounding, did so.
    model = Scales(*sizes)
    warp, _, fit = _laplace_block_from_draws(model.target, *_searched(model))
    assert set(warp.drivers) <= set(model.drivers)
    assert len(warp.drivers) >= len(sizes) - 1
    assert fit.acceptance > 0.5
    assert sum(np.prod([len(warp._nodes[i]) for i in each]) for each in warp.groups) < nodes


@pytest.mark.parametrize("held", [True, False], ids=["held", "wanders"])
def test_a_chain_of_the_warm_up_that_gets_lost_is_left_out(held):
    # Past -100 in the first coordinate the density is e^-1e4. There a chain is held by a
    # gradient that sends each trajectory to a density of 0, or wanders without a gradient,
    # as where it overflows, and MALA could not start.
    def both(x):
        trap = x[:, 0] < -100
        value = np.where(trap, -1e4, -np.abs(x).sum(1))
        if held:
            value = np.where(trap & (x[:, 0] != -200), -np.inf, value)
        return value, np.where(trap[:, None], np.inf, -np.sign(x))

    starts = np.random.default_rng(0).uniform(-2, 2, (16, 2))
    starts[3, 0] = -200.0
    target = Target(lambda x: both(x)[0], log_prob_and_grad=both, vectorize=True)
    choice = _strategies._Choice(target, root_seed(0), root_seed(1))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, _, start, strategy = choice.after_warm_up(starts, True)
    assert strategy == "pilot"
    assert choice.fallbacks == []
    # By the rounding, the warm-up is doubled or not.
    assert re.match(
        r"1 of the 16 chains of the automatic mode's warm-up did not move in its last \d+ steps, "
        "or ended more than 10 per dimension below the median of their log-densities, and are "
        "left out",
        choice.notes[0],
    )
    # It may sit in a region with mass where it still moves.
    assert [str(w.message) == choice.notes[0] for w in caught] == [True] * (not held)
    assert start.points[:, 0].min() > -100


def test_the_units_of_the_block_do_not_change_a_warp_by_groups():
    # A grid of four axes keeps few principal components, whose error is measured in units of u.
    warp = _random_groups([[0, 1, 2, 3], [4]], 3)
    args = list(warp.__reduce__()[1])
    args[4] = [1e-4 * each for each in args[4]]
    args[5] = [1e4 * each for each in args[5]]
    small = LaplaceBlockWarp(*args)
    u = np.random.default_rng(94).standard_normal((100, warp.ndim))
    x, scaled = warp.u_to_x(u), small.u_to_x(u)
    np.testing.assert_allclose(scaled[:, warp.block] * 1e4, x[:, warp.block], rtol=0, atol=1e-9)
    np.testing.assert_array_equal(scaled[:, warp.drivers], x[:, warp.drivers])


def _funnels(k, each):
    # k independent N(0, 1) drivers, the log standard deviations of so many effects each.
    each = np.full(k, each)
    first = np.cumsum(each) - each

    def log_prob(x):
        t = np.repeat(x[:, :k], each, axis=1)
        return (
            -0.5 * (x[:, :k] ** 2).sum(1)
            - t.sum(1)
            - 0.5 * (x[:, k:] ** 2 * np.exp(-2 * t)).sum(1)
        )

    def grad(x):
        t = np.repeat(x[:, :k], each, axis=1)
        square = x[:, k:] ** 2 * np.exp(-2 * t)
        slope = np.add.reduceat(square - 1, first, axis=1) - x[:, :k]
        return np.column_stack([slope, -x[:, k:] * np.exp(-2 * t)])

    draws = np.random.default_rng(95).standard_normal((256, k + each.sum()))
    draws[:, k:] *= np.exp(np.repeat(draws[:, :k], each, axis=1))
    return Target(log_prob, grad=grad, vectorize=True), draws


def test_the_curvatures_and_their_slopes_are_the_targets_derivatives():
    target, draws = _funnels(2, 3)
    spread = np.linspace(0.5, 2.0, 8)
    hessian, slopes = _laplace_draws._curvatures(target, draws[:5], spread)
    for x, h, s in zip(draws[:5], hessian, slopes, strict=True):
        # At t and its effects b: the curvatures 1 + 2 sum(b^2) e^{-2t} of t and e^{-2t} of b,
        # and -2 b e^{-2t} between them.
        t, b = np.repeat(x[:2], 3), x[2:]
        precision = np.exp(-2 * t)
        want = np.diag(np.append(1 + 2 * (b**2 * precision).reshape(2, 3).sum(1), precision))
        rows, columns = np.arange(2, 8), np.repeat([0, 1], 3)
        want[rows, columns] = want[columns, rows] = -2 * b * precision
        # Differences over 0.01 of the spread leave out terms of (2 * 0.01 * 2)^2 / 6 at most.
        np.testing.assert_allclose(h, want * np.outer(spread, spread), rtol=3e-4, atol=1e-7)
        slope = np.zeros((8, 8))
        slope[columns, columns] = np.repeat(-4 * (b**2 * precision).reshape(2, 3).sum(1), 3)
        slope[columns, rows] = 4 * b * precision
        slope[rows, columns] = -2 * precision
        slope *= spread[:, None] ** 2 * spread
        np.testing.assert_allclose(s, slope, rtol=3e-4, atol=1e-6)


def test_the_drivers_picked_are_those_of_the_curvatures_and_as_many_as_memory_holds(monkeypatch):
    target, draws = _funnels(5, 4)
    picked = _laplace_draws._drivers(target, draws, draws.std(axis=0))
    assert sorted(picked) == list(range(5))
    # Three drivers of 25 coordinates take 13 factors of 22 x 22 for a climb.
    monkeypatch.setattr(_laplace_draws, "_MOST", 13 * 22**2)
    assert len(_laplace_draws._drivers(target, draws, draws.std(axis=0))) == 3


def test_a_scale_of_two_effects_is_found_beside_one_of_sixty():
    target, draws = _funnels(2, [60, 2])
    draws = draws[:32]
    assert _laplace_draws._drivers(target, draws, draws.std(axis=0)) == [0, 1]


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_a_scale_of_many_well_measured_effects_is_found(dtype):
    # t ~ N(0, 1) for each of two groups, 200 and 2 effects b ~ N(0, e^{2t}) and y ~ N(b, 1). The
    # data make each effect's curvature nearly the same at every t: together they still show it.
    each = np.array([200, 2])
    rng = np.random.default_rng(5)
    y = np.sqrt(2) * rng.standard_normal(202)

    def both(x):
        x = x.astype(dtype)
        t, b = np.repeat(x[:, :2], each, axis=1), x[:, 2:]
        square = b**2 * np.exp(-2 * t)
        log_prob = -0.5 * ((b - y.astype(dtype)) ** 2 + square).sum(1) - t.sum(1)
        slope = np.add.reduceat(square - 1, [0, 200], axis=1) - x[:, :2]
        grad = np.column_stack([slope, y.astype(dtype) - b - b * np.exp(-2 * t)])
        return (log_prob - 0.5 * (x[:, :2] ** 2).sum(1)).astype(float), grad.astype(float)

    # Draws given t, which is drawn from its marginal on a grid.
    grid = np.linspace(-3, 3, 601)
    variance = 1 + np.exp(2 * grid)
    t = np.empty((32, 2))
    for i, part in enumerate(np.split(y, [200])):
        log_p = -0.5 * (grid**2 + len(part) * np.log(variance) + (part**2).sum() / variance)
        p = np.exp(log_p - log_p.max())
        t[:, i] = rng.choice(grid, size=32, p=p / p.sum())
    shrink = np.repeat(1 / (1 + np.exp(-2 * t)), each, axis=1)
    b = shrink * y + np.sqrt(shrink) * rng.standard_normal((32, 202))
    draws = np.column_stack([t, b])
    target = Target(lambda x: both(x)[0], log_prob_and_grad=both, vectorize=True)
    assert sorted(_laplace_draws._drivers(target, draws, draws.std(axis=0))) == [0, 1]


def test_the_effects_of_a_logistic_model_are_not_taken_for_scales():
    # Each bends the density by its own probability, which its scale hardly sets.
    groups, each, trials = 4, 5, 10
    rng = np.random.default_rng(0)
    y = rng.binomial(trials, special.expit(rng.standard_normal(groups * each)))

    def both(x):
        t, b = x[:, :groups], x[:, groups:]
        wide = np.repeat(t, each, axis=1)
        pull = b * np.exp(-2 * wide)
        value = (y * b - trials * np.logaddexp(0, b) - 0.5 * b * pull - wide).sum(1)
        slopes = (b * pull - 1).reshape(len(x), groups, each).sum(2) - t
        effects = y - trials * special.expit(b) - pull
        return value - 0.5 * (t**2).sum(1), np.column_stack([slopes, effects])

    target = Target(lambda x: both(x)[0], log_prob_and_grad=both, vectorize=True)
    states, _ = warm_up(target, rng.uniform(-2, 2, (16, groups * (each + 1))), rng)
    draws = _settled(states)
    assert sorted(_laplace_draws._drivers(target, draws, draws.std(axis=0))) == [0, 1, 2, 3]


def test_an_effect_that_follows_a_driver_in_the_draws_is_not_taken_for_it():
    # Few chains leave effects that happen to move with a driver. Here two follow it exactly.
    target, draws = _funnels(3, 4)
    draws = draws[:8]
    draws[:, 5] = draws[:, 9] = draws[:, 0]
    assert sorted(_laplace_draws._drivers(target, draws, draws.std(axis=0))) == [0, 1, 2]


def test_draws_beside_an_edge_or_without_a_finite_gradient_do_not_choose_drivers():
    funnels, draws = _funnels(3, 4)
    edge = draws[1, 4] - 1e-5

    def log_prob(x):
        return np.where(x[:, 4] > edge, funnels.log_prob(x), -np.inf)

    def grad(x):
        # Missing past a point just above the third draw's sixth effect.
        out = funnels.log_prob_and_grad(x)[1]
        return np.where(x[:, 8:9] > missing, np.nan, out)

    target = Target(log_prob, grad=grad, vectorize=True)
    draws = draws[:16]
    missing = draws[:, 8].max() + 1
    draws[2, 8] = missing - 1e-5
    draws[:, 4] = np.maximum(draws[:, 4], edge + 1)
    draws[1, 4] = edge + 1e-5
    spread = draws.std(axis=0)
    draws[0, 5] = 1e200  # the square overflows
    hessian, _ = _laplace_draws._curvatures(target, draws, spread)
    assert len(hessian) == 13
    assert sorted(_laplace_draws._drivers(target, draws, spread)) == [0, 1, 2]
    assert _laplace_draws._drivers(target, draws[:2], spread) == []


def test_each_driver_takes_most_off_what_varies_given_those_before(monkeypatch):
    # Against the conditional covariances computed afresh, with indefinite Hessians.
    rng = np.random.default_rng(3)
    n, d = 4, 6
    hessian = rng.standard_normal((n, d, d))
    hessian += hessian.transpose(0, 2, 1)
    slopes = 0.3 * rng.standard_normal((n, d, d))
    size = np.maximum(np.abs(np.diagonal(hessian, axis1=1, axis2=2)), 1e-3)
    s = slopes / size[:, :, None]
    monkeypatch.setattr(_laplace_draws, "_curvatures", lambda *_: (hessian, slopes.copy()))
    picked = _laplace_draws._drivers(Target(lambda x: 0.0), np.zeros((n, d)), np.ones(d))
    values, vectors = np.linalg.eigh(hessian)
    cov = np.einsum("nij,nj,nkj->nik", vectors, 1 / np.maximum(values, 1), vectors)

    def given(drivers):
        # Of every draw, the covariance given the drivers, 0 in their rows and columns.
        each = cov[:, :, drivers]
        known = np.linalg.inv(cov[:, drivers][:, :, drivers])
        return cov - each @ known @ each.transpose(0, 2, 1)

    assert len(picked) == 3
    for k, driver in enumerate(picked):
        left = given(picked[:k])
        gains = np.full(d, -np.inf)
        for i in set(range(d)) - set(picked[:k]):
            others = list(set(range(d)) - set(picked[:k]) - {i})
            cross = np.einsum("nji,ni->nj", s @ left, np.eye(d)[[i] * n])
            off = cross**2 / left[:, i, i, None]
            own = np.einsum("nj,njk,nk->n", s[:, i], left, s[:, i])
            off = np.minimum(off[:, others], 4).sum(1)
            assert off.mean() > 0.05
            gains[i] = (off + np.minimum(own, 4)).mean()
        assert driver == np.argmax(gains)


def test_the_search_goes_on_until_half_of_a_warps_draws_are_effective(monkeypatch):
    # The first warp of this model is good, but its draws are scored as if it were not.
    model = Scales(12, 10)
    built = []
    build = _laplace_detect._build

    def scored(*args):
        found = build(*args)
        built.append(found)
        share = 0.35 if len(built) == 1 else found.fit.effective
        return found._replace(fit=found.fit._replace(effective=share))

    monkeypatch.setattr(_laplace_detect, "_build", scored)
    points = np.random.default_rng(0).uniform(-2, 2, (16, model.ndim))
    warp = detect_laplace_block_warp(model.target, points, rng=0)
    assert [len(each.warp.drivers) for each in built] == [2, 3]
    assert warp is built[1].warp


def test_drivers_that_do_not_make_the_warp_fit_better_are_left_out(monkeypatch):
    # The search puts forward an effect of the block after the two scales.
    model = Scales(12, 10)
    monkeypatch.setattr(_laplace_draws, "_drivers", lambda *args: [2, 1, 7, 9])
    warp, _, fit = _laplace_block_from_draws(model.target, *_searched(model))
    np.testing.assert_array_equal(warp.drivers, model.drivers)
    assert fit.effective > 0.95


def test_a_refused_set_of_drivers_gives_way_to_the_next_best(monkeypatch):
    model = Scales(12, 10)
    monkeypatch.setattr(_laplace_draws, "_drivers", lambda *args: [2, 1, 7, 9])
    whole, seen = _laplace_draws._missed, []

    def missed(built, *args):
        seen.append(built.warp.drivers.tolist())
        return _laplace_missed._SECOND if len(seen) == 1 else whole(built, *args)

    monkeypatch.setattr(_laplace_draws, "_missed", missed)
    warp, _, _ = _laplace_block_from_draws(model.target, *_searched(model))
    assert seen[0] == [1, 2]
    assert len(seen) == 2
    assert warp.drivers.tolist() == seen[1]
    # With no set left, the reason is that of the best.
    monkeypatch.setattr(_laplace_draws, "_missed", lambda *args: _laplace_missed._SECOND)
    warp, reason, fit = _laplace_block_from_draws(model.target, *_searched(model))
    assert (warp, reason, fit.effective) == (None, _laplace_missed._SECOND, 0.0)


@pytest.mark.parametrize(
    ("drivers", "soon", "tried"),
    [(9, False, [1, 2, 4, 8, 9]), (9, True, [1, 2, 4]), (8, True, [1, 2, 4, 8])],
)
def test_the_search_ends_where_few_of_many_drivers_give_no_warp_and_pairs_meet_soon(
    monkeypatch, drivers, soon, tried
):
    # The set that holds all drivers is tried all the same.
    target, draws = _funnels(drivers, 2)
    sets = []

    def highest(target, drivers, *args):
        sets.append(len(drivers))

    monkeypatch.setattr(_laplace_draws, "_highest", highest)
    rng = np.random.default_rng(0)
    warp, reason, _ = _laplace_block_from_draws(target, draws, draws, rng, lambda: soon)
    assert warp is None
    assert sets == tried
    assert ("pairs meet soon" in reason) == (tried[-1] < drivers)


def test_the_search_allows_a_nan_after_it_ran_the_kernel_without_a_warp(monkeypatch):
    # Where the density is missing counts as no density in the search, and is an error in the
    # kernel's own tuning.
    funnels, draws = _funnels(9, 2)

    def log_prob(x):
        return np.where(x[:, 0] > 50, np.nan, funnels.log_prob(x))

    def grad(x):
        return funnels.log_prob_and_grad(x)[1]

    target = Target(log_prob, grad=grad, vectorize=True)
    missing = np.full((1, 27), 51.0)
    highest = _laplace_draws._highest

    def none_of_few(target, drivers, *args):
        assert target.log_prob(missing) == -np.inf
        return highest(target, drivers, *args) if len(drivers) > 4 else None

    def soon():
        target.log_prob_and_grad(draws)
        with pytest.raises(ValueError, match="nan"):
            target.log_prob(missing)
        return False

    monkeypatch.setattr(_laplace_draws, "_highest", none_of_few)
    found = [
        _laplace_block_from_draws(target, draws, draws, np.random.default_rng(0), *given)
        for given in ((), (soon,))
    ]
    assert found[0][0].drivers.tolist() == list(range(9))
    # Its gradients are not among those that the reason counts.
    assert found[0][1:] == found[1][1:]


@pytest.mark.parametrize("turn", [0.0, 1.0])
def test_two_drivers_that_interact_share_a_grid(turn):
    # Four drivers, each the scale of five Gaussians. That of the first five takes its value
    # from the first driver, and with a turn from the product of the first two as well.
    def scales(x):
        t = np.tanh(0.5 * x[:, :4])
        t[:, 0] += turn * t[:, 0] * t[:, 1]
        return t

    def log_prob(x):
        size = np.repeat(scales(x), 5, axis=1)
        z = x[:, 4:] * np.exp(-size)
        return -0.5 * (x[:, :4] ** 2).sum(1) - size.sum(1) - 0.5 * (z**2).sum(1)

    def grad(x):
        t = np.tanh(0.5 * x[:, :4])
        size = np.repeat(scales(x), 5, axis=1)
        z = x[:, 4:] * np.exp(-size)
        rise = (z**2 - 1).reshape(-1, 4, 5).sum(2)
        slope = 0.5 * (1 - t**2) * rise
        slope[:, 1] += 0.5 * (1 - t[:, 1] ** 2) * turn * t[:, 0] * rise[:, 0]
        slope[:, 0] *= 1 + turn * t[:, 1]
        return np.column_stack([slope - x[:, :4], -z * np.exp(-size)])

    target = Target(log_prob, grad=grad, vectorize=True)
    x = np.random.default_rng(0).standard_normal((256, 24))
    x[:, 4:] *= np.exp(np.repeat(scales(x), 5, axis=1))
    warp, _, fit = _laplace_block_from_draws(target, x, x[:16], np.random.default_rng(1))
    np.testing.assert_array_equal(warp.drivers, [0, 1, 2, 3])
    assert [each.tolist() for each in warp.groups] == (
        [[0, 1], [2], [3]] if turn else [[0], [1], [2], [3]]
    )
    assert fit.effective > 0.9


def test_precisions_add_up_to_a_good_warp_where_the_scales_are_correlated():
    # Where the data hardly tell the effects of two groups from their mean, their scales are
    # correlated in the marginal. An axis that moves both leaves the sum of the precisions far
    # off.
    model = Scales(6, 5)
    x = np.vstack([np.zeros(model.ndim), _searched(model)[1]])
    surface = _laplace_draws._highest(model.target, model.drivers, x, np.ones(model.ndim))
    grids = _laplace_grid._Grids(surface, 1e-2, add_precisions=True)
    built = _laplace_draws._joined(grids, 0, 3)
    np.testing.assert_array_equal(built.warp.axes, np.diag(np.diag(built.warp.axes)))
    assert len(built.warp.groups) == 2
    assert built.fit.effective > 0.9


def test_an_axis_of_the_precisions_sum_moves_the_drivers_of_its_group_alone():
    # The modes and factors add up along the axes of all drivers, and the precisions along those
    # of the covariance of a group's own drivers.
    model = Scales(6, 5, 4)
    x = np.vstack([np.zeros(model.ndim), _searched(model)[1]])
    surface = _laplace_draws._highest(model.target, model.drivers, x, np.ones(model.ndim))
    every = _laplace_grid._Grids(surface).axes([0, 1, 2])
    axes = _laplace_grid._Grids(surface, add_precisions=True).axes([0, 2])
    cov = every @ every.T
    assert abs(cov[0, 2]) > 0.01 * np.sqrt(cov[0, 0] * cov[2, 2])
    np.testing.assert_allclose(axes @ axes.T, cov * np.outer([1, 0, 1], [1, 0, 1]), atol=1e-12)


@pytest.mark.parametrize(
    ("apart", "fits", "tried", "chosen"),
    [
        # Alike in what they leave between the grids: the one accepted more often, or that exists.
        ((0.04, 0.04), ((-1.0, 0.5), (-0.9, 0.55)), [0, 1], 1),
        ((0.04, 0.04), ((-1.0, 0.5), (-1.1, 0.45)), [0, 1], 0),
        ((0.04, 0.04), ((-1.0, 0.5), "none"), [0, 1], 0),
        ((0.04, 0.04), ("none", (-9.0, 0.1)), [0, 1], 1),
        ((0.04, 0.04), ("none", "neither"), [0, 1], 0),
        # A rate that is high enough, neither with an interaction that counts and smaller grids
        # for the precisions, and a clear case either way, unless the clear one gives no warp.
        ((0.04, 0.04), ((-1.0, 0.92), (-0.9, 1.0)), [0], 0),
        ((0.0501, 0.01), ((-1.0, 0.5), (-0.9, 0.95)), [1], 1),
        # One grid holds all axes in both.
        ((0.2, 0.3), ((-1.0, 0.5), (-1.0, 0.5)), [0], 0),
        ((3.0, 0.01), ((-0.9, 0.55), (-1.0, 0.5)), [1], 1),
        ((0.01, 3.0), ((-1.0, 0.5), (-0.9, 0.55)), [0], 0),
        ((3.0, 0.01), ((-0.9, 0.55), "none"), [1, 0], 0),
        # Mass seen past the end of a grid is not forgotten.
        ((0.04, 0.04), (_laplace_grid._RISES, (-0.9, 0.95)), [0], 0),
        ((0.04, 0.04), ((-1.0, 0.5), _laplace_grid._RISES), [0, 1], 1),
    ],
)
def test_the_sum_whose_draws_are_accepted_more_often_is_used(
    monkeypatch, apart, fits, tried, chosen
):
    def built(each):
        # A warp by the log of its rate, and the share that is accepted.
        if isinstance(each, str):
            return each
        return SimpleNamespace(fit=SimpleNamespace(log_overlap=each[0], acceptance=each[1]))

    # Up to three axes share a grid, which leaves some apart where four interact.
    k = 4 if max(apart) > 1 else 3
    warps, calls = [built(each) for each in fits], []
    grids = [
        SimpleNamespace(
            apart=each * (1 - np.eye(k)), surface=SimpleNamespace(theta=np.zeros(k)), index=i
        )
        for i, each in enumerate(apart)
    ]
    monkeypatch.setattr(
        _laplace_draws,
        "_joined",
        lambda grids, *args: calls.append(grids.index) or warps[grids.index],
    )
    assert _laplace_draws._closer(grids, 0, 3) is warps[chosen]
    assert calls == tried


@pytest.mark.parametrize(("size", "good"), [(1e-2, True), (1e-3, False)])
def test_a_sum_of_precisions_that_rounding_can_spoil_is_refused(size, good):
    # L^-1 holds 0.88 / size^2, though no L_jj^2 is below 5e-7 of the terms of P_jj.
    factor = np.array([[1, 0, 0], [1.1, size, 0], [0.5, 0.8, size]])
    rows, cols = np.tril_indices(3)
    entries = (factor / np.diag(factor))[rows, cols]
    entries[rows == cols] = np.log(np.diag(factor))
    columns = np.concatenate([np.zeros(4), entries])
    gaussian, found = _PrecisionSum(columns, rows, cols, 3).sum([columns[None]])
    assert found.tolist() == [good]
    # Rounding takes 2.6e-5 of the last entry where the sum is refused.
    if good:
        np.testing.assert_allclose(gaussian.factor[0, :3, :3], factor, rtol=1e-6, atol=1e-15)


@pytest.mark.parametrize("rows", [0, 1])
def test_a_warp_that_adds_precisions_takes_an_empty_batch(rows):
    warp = WARPS["3 drivers, precisions add up"]()
    u = np.zeros((rows, warp.ndim))
    x = warp.u_to_x(u)
    assert x.shape == u.shape
    assert warp.log_det_jacobian(u).shape == (rows,)
    assert warp.grad_x_to_grad_u(x, x).shape == u.shape


def test_modes_and_factors_add_up_where_two_scales_act_on_the_same_effects():
    # Ten effects b_j ~ N(0, e^(2 s_0 + 2 a_j s_1)), a_j = 1 for half and -1 for the rest: log L
    # is linear in the scales, and the precision is no sum.
    sign = np.repeat([1, -1], 5)

    def both(x):
        size = x[:, :1] + sign * x[:, 1:2]
        z = x[:, 2:] * np.exp(-size)
        pull = np.column_stack([(z**2 - 1).sum(1), (sign * (z**2 - 1)).sum(1)])
        log_p = -0.5 * (x[:, :2] ** 2).sum(1) - size.sum(1) - 0.5 * (z**2).sum(1)
        return log_p, np.hstack([pull - x[:, :2], -z * np.exp(-size)])

    target = Target(lambda x: both(x)[0], log_prob_and_grad=both, vectorize=True)
    x = np.random.default_rng(0).standard_normal((256, 12))
    x[:, 2:] *= np.exp(x[:, :1] + sign * x[:, 1:2])
    warp, _, fit = _laplace_block_from_draws(target, x, x[:16], np.random.default_rng(1))
    np.testing.assert_array_equal(warp.drivers, [0, 1])
    assert not warp.add_precisions
    assert fit.effective > 0.9


@pytest.mark.parametrize("largest", [3, 2, 1, 0])
def test_axes_that_interact_share_a_grid_in_the_largest_groups_that_give_a_warp(
    monkeypatch, largest
):
    def build(grids, rng, groups):
        return "too large" if max(map(len, groups)) > largest else groups

    monkeypatch.setattr(_laplace_draws, "_build", build)
    grids = SimpleNamespace(apart=np.array([[0, 2, 1], [2, 0, 1], [1, 1, 0.0]]))
    expected = ["too large", [[0], [1], [2]], [[0, 1], [2]], [[0, 1, 2]]][largest]
    assert _laplace_draws._joined(grids, 0, 3) == expected


@pytest.mark.parametrize(("share", "found"), [(1e-3, True), (0.05, False)])
def test_after_a_warm_up_a_small_second_maximum_off_the_grid_is_allowed(share, found):
    # Two drivers, each the scale of five Gaussians, are a mixture of N(0, W) and, with this
    # share, the same one moved by 9 in both. A few of the warm-up's chains ended there.
    width, move = np.array([1.0, 1.3]), np.array([9.0, 9.0])

    def parts(t):
        near = np.log1p(-share) - 0.5 * (t**2 / width**2).sum(1)
        return near, np.log(share) - 0.5 * ((t - move) ** 2 / width**2).sum(1)

    def split(x):
        log_scale = np.repeat(np.tanh(0.5 * x[:, :2]), 5, axis=1)
        return x[:, :2], log_scale, x[:, 2:] * np.exp(-log_scale)

    def log_prob(x):
        t, log_scale, z = split(x)
        return np.logaddexp(*parts(t)) - log_scale.sum(1) - 0.5 * (z**2).sum(1)

    def grad(x):
        t, log_scale, z = split(x)
        near, far = parts(t)
        moved = special.expit(far - near)[:, None] * move
        rise = (0.5 * (1 - log_scale**2) * (z**2 - 1)).reshape(-1, 2, 5).sum(2)
        return np.column_stack([(moved - t) / width**2 + rise, -z * np.exp(-log_scale)])

    rng = np.random.default_rng(0)
    x = rng.standard_normal((260, 12))
    x[:, :2] = x[:, :2] * width
    x[256:, :2] += move
    x[:, 2:] *= np.exp(split(x)[1])
    target = Target(log_prob, grad=grad, vectorize=True)
    warp, reason, _ = _laplace_block_from_draws(target, x[:256], x[224:], rng)
    assert (warp is not None) == found
    if found:
        np.testing.assert_array_equal(warp.drivers, [0, 1])
    else:
        assert reason == "the drivers' marginal has another maximum past the end of its grid"


def test_the_mass_of_all_maxima_off_the_grid_counts_and_that_of_one_only_once():
    # A maximum with 0.3% of the mass and most of the warm-up's lost chains hides one of 10%.
    center = np.array([[0.0, 0.0], [9.0, 9.0], [-9.0, 9.0]])
    width = np.array([[1.0, 1.3], [0.15, 0.2], [1.0, 1.3]])
    share = np.array([0.897, 0.003, 0.1])

    def split(x):
        log_scale = np.repeat(np.tanh(0.5 * x[:, :2]), 5, axis=1)
        return x[:, None, :2] - center, log_scale, x[:, 2:] * np.exp(-log_scale)

    def parts(away):
        return np.log(share / width.prod(1)) - 0.5 * ((away / width) ** 2).sum(2)

    def log_prob(x):
        away, log_scale, z = split(x)
        height = special.logsumexp(parts(away), axis=1)
        return height - log_scale.sum(1) - 0.5 * (z**2).sum(1)

    def grad(x):
        away, log_scale, z = split(x)
        weight = special.softmax(parts(away), axis=1)[:, :, None]
        rise = (0.5 * (1 - log_scale**2) * (z**2 - 1)).reshape(-1, 2, 5).sum(2)
        return np.column_stack([rise - (weight * away / width**2).sum(1), -z * np.exp(-log_scale)])

    rng = np.random.default_rng(0)
    x = rng.standard_normal((269, 12))
    part = np.repeat([0, 1, 2], [256, 9, 4])
    x[:, :2] = center[part] + width[part] * x[:, :2]
    x[:, 2:] *= np.exp(split(x)[1])
    target = Target(log_prob, grad=grad, vectorize=True)
    warp, reason, _ = _laplace_block_from_draws(target, x[:256], x[224:], rng)
    assert warp is None
    assert reason == "the drivers' marginal has another maximum past the end of its grid"


def test_a_factor_that_rounding_makes_singular_does_not_end_the_search():
    # Elimination with pivots leaves a pivot of 0 in this factor, whose rows are 1e34 apart in
    # size. An error there ended the search on a model whose scale had come to e^-131.
    factor = np.array([[1, 0, 0], [1, 1, 0], [1e17, 1e34, 1e34]])
    with pytest.raises(np.linalg.LinAlgError):
        np.linalg.solve(factor, np.ones(3))

    def both(x):
        white = x[:, 1:] @ factor
        log_p = -0.5 * (x[:, 0] ** 2 + (white**2).sum(1))
        return log_p, -np.column_stack([x[:, 0], white @ factor.T])

    target = Target(lambda x: both(x)[0], log_prob_and_grad=both, vectorize=True)
    block = _laplace_marginal._Conditional(target, np.array([0]), 4)
    here = block.modes(np.zeros((1, 1)), np.zeros((1, 3)), np.array([[1, 1, 1e-34]]))
    there = block.follow(np.ones((1, 1)), here)
    assert there.found.all()
    np.testing.assert_allclose(there.factor, here.factor, rtol=1e-6)


def test_the_height_of_a_place_that_a_climb_did_not_leave_counts():
    # The curvature there may be of either sign, whose determinant is no mass.
    target = Target(gaussian_log_prob, grad=lambda x: -x, vectorize=True)
    block = _laplace_marginal._Conditional(target, np.array([0]), 4)
    modes = block.modes(np.zeros((1, 1)), np.zeros((1, 3)), np.ones((1, 3)))
    first, other = (
        _laplace_marginal._Surface(block, np.zeros(1), modes, _Fit(1.0, 1.0, 0.0), np.ones(1))
        for _ in range(2)
    )
    other.best = modes._replace(log_marginal=modes.log_marginal - 50)
    other.curvature = np.array([[0.01]])
    assert _laplace_missed._log_mass(other, first, True) == pytest.approx(-50 + math.log(10))
    assert _laplace_missed._log_mass(other, first, False) == pytest.approx(-50)
    other.curvature = np.array([[-0.6]])
    assert _laplace_missed._log_mass(other, first, True) == pytest.approx(-50)


def test_the_drivers_of_four_scales_are_found_from_draws_of_the_posterior(four_scales):
    model, states = four_scales
    rng = np.random.default_rng(0)
    warp, reason, fit = _laplace_block_from_draws(model.target, _settled(states), states[-1], rng)
    # The fourth and weakest scale may be left out.
    assert warp.drivers.tolist() in ([1, 2, 3], [1, 2, 3, 4])
    assert fit.effective >= 0.4
    named = ", ".join(str(i) for i in warp.drivers)
    assert reason.startswith(
        f"{25 - len(warp.drivers)} coordinates close to Gaussian given coordinates {named}; "
    )


def test_pairs_meet_soon_only_where_nearly_all_of_two_or_more_chains_do():
    target = Target(gaussian_log_prob, grad=lambda x: -x, vectorize=True)
    choice = _strategies._Choice(target, root_seed(0), root_seed(1))
    x = np.random.default_rng(0).standard_normal((16, 2))

    def tuned(step_size):
        return lambda: (MALA(cov=np.eye(2), step_size=step_size), None)

    def fails():
        raise ValueError("no step size is accepted")

    assert choice.meets_soon(tuned(1.0), x)
    assert not choice.meets_soon(tuned(1e-6), x)
    assert not choice.meets_soon(tuned(1.0), x[:1])
    assert not choice.meets_soon(fails, x)

    # Where trajectories would be long, MALA and an independence proposal are tried.
    def long():
        raise _strategies._StepSizeError("below the least")

    assert choice.meets_soon(long, x)
    # What counts is the gradients, which a trajectory takes many of.
    before = target.n_grad
    assert not choice.meets_soon(lambda: (HMC(1e-6, 150, cov=np.eye(2)), None), x)
    assert 2 * 16 * 1000 <= target.n_grad - before < 2 * 16 * (1000 + 150)
    # Three of the 16 pairs hold a chain that the target sends nowhere: 13 are too few.
    held = Target(
        lambda x: np.where(x[:, 0] == 50, 0.0, gaussian_log_prob(x)),
        grad=lambda x: np.where(x[:, :1] == 50, 0.0, -x),
        vectorize=True,
    )
    choice = _strategies._Choice(held, root_seed(0), root_seed(1))
    for lost, soon in ((1, True), (2, False)):
        x[:lost, 0] = 50
        assert choice.meets_soon(tuned(0.5), x) == soon
    # Proposals outside the support take no gradient: the steps are counted too.
    edge = Target(
        lambda x: np.where((np.abs(x) < 1).all(1), 0.0, -np.inf),
        grad=np.zeros_like,
        vectorize=True,
    )
    choice = _strategies._Choice(edge, root_seed(0), root_seed(1))
    assert not choice.meets_soon(tuned(1e3), np.zeros((16, 2)) + np.linspace(0, 0.5, 16)[:, None])


def test_a_block_has_no_mode_where_its_hessian_is_too_large_for_eigenvalues(monkeypatch):
    # Of 100 random matrices with one pair of entries of 1e300, eigh raises on most.
    rng = np.random.default_rng(0)
    hessian = rng.standard_normal((100, 10, 10))
    hessian += hessian.transpose(0, 2, 1)
    hessian[:, range(10), range(10)] = 1.0
    hessian[:, 0, 1] = hessian[:, 1, 0] = 1e300
    monkeypatch.setattr(
        _laplace_marginal._Conditional,
        "_differences",
        lambda *args: (np.zeros(100), np.ones((100, 10)), hessian),
    )
    block = _laplace_marginal._Conditional(Target(lambda x: 0.0), np.array([0]), 11)
    modes = block.modes(np.zeros((100, 1)), np.zeros((100, 10)), np.ones((100, 10)))
    assert not modes.found.any()


def test_the_mode_of_a_block_with_two_nearly_collinear_coordinates_is_found():
    # A logistic regression on two columns that differ by 1e-3, with a prior precision of 1e-4:
    # the density bends 1e-5 times as much along their difference as across it. Steps cut to a
    # curvature of 1e-3 got there from 14 of 32 such points.
    rng = np.random.default_rng(1)
    design = rng.standard_normal((30, 8))
    design[:, 7] = design[:, 6] + 1e-3 * design[:, 7]
    y = (rng.random(30) < 0.5) * 1.0

    def log_prob(x):
        eta = x[:, 1:] @ design.T
        prior = 0.5 * x[:, 0] ** 2 + 0.5e-4 * (x[:, 1:] ** 2).sum(1)
        return (y * eta - np.logaddexp(0, eta)).sum(1) - prior

    def grad(x):
        slope = (y - special.expit(x[:, 1:] @ design.T)) @ design - 1e-4 * x[:, 1:]
        return np.column_stack([-x[:, 0], slope])

    target = Target(log_prob, grad=grad, vectorize=True)
    block = _laplace_marginal._Conditional(target, np.array([0]), 9)
    starts = 30 * rng.standard_normal((32, 8))
    modes = block.modes(np.zeros((32, 1)), starts, np.ones((32, 8)))
    assert modes.found.all()
    away = (modes.mode - modes.mode[0]) @ modes.factor[0]
    assert np.linalg.norm(away, axis=1).max() < 0.01


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (("_MOST", 50), "its grid would not fit in memory"),
        (("_FIRST_STEP", {1: 40.0}), "has mass at fewer than 3 nodes along a direction"),
    ],
    ids=["too large", "too coarse"],
)
def test_a_grid_that_is_too_large_or_too_coarse_is_refused(monkeypatch, change, reason):
    target = Target(gaussian_log_prob, grad=lambda x: -x, vectorize=True)
    block = _laplace_marginal._Conditional(target, np.array([0]), 4)
    modes = block.modes(np.zeros((1, 1)), np.zeros((1, 3)), np.ones((1, 3)))
    fit = _Fit(1.0, 1.0, 0.0)
    surface = _laplace_marginal._Surface(block, np.zeros(1), modes, fit, np.ones(1))
    grids = _laplace_grid._Grids
    built = _laplace_grid._build(grids(surface), np.random.default_rng(0))
    assert built.fit.effective > 0.9
    monkeypatch.setattr(_laplace_grid, *change)
    assert _laplace_grid._build(grids(surface), np.random.default_rng(0)).endswith(reason)


def _two_way_target():
    # y_ij ~ N(a_i + b_j, s_y^2) with a_i ~ N(10 m_a, s_a^2) and b_j ~ N(10 m_b, s_b^2), the
    # means N(0, 20^2) and the scales flat: x = (a, b, m_a, m_b, log s_a, log s_b, log s_y). The
    # posterior of s_a reaches down to 0, where its a and m_a move together ever more closely.
    rng = np.random.default_rng(3)
    y = 0.1 * rng.standard_normal((5, 1)) + 0.4 * rng.standard_normal(8)
    y = y + 0.2 * rng.standard_normal((5, 8))

    def log_prob_and_grad(x):
        a, b, m_a, m_b, logs = x[:, :5], x[:, 5:13], x[:, 13:14], x[:, 14:15], x[:, 15:]
        precision = np.exp(-2 * logs)
        r_a, r_b = a - 10 * m_a, b - 10 * m_b
        r_y = y - a[:, :, None] - b[:, None, :]
        of = [(r_a**2).sum(1), (r_b**2).sum(1), (r_y**2).sum((1, 2))]
        squares = np.column_stack(of) * precision
        out = -0.5 * (squares.sum(1) + (m_a[:, 0] ** 2 + m_b[:, 0] ** 2) / 400) - logs @ [4, 7, 39]
        p_a, p_b, p_y = precision.T[:, :, None]
        g_a, g_b = -r_a * p_a + r_y.sum(2) * p_y, -r_b * p_b + r_y.sum(1) * p_y
        g_ma = 10 * p_a * r_a.sum(1, keepdims=True) - m_a / 400
        g_mb = 10 * p_b * r_b.sum(1, keepdims=True) - m_b / 400
        return out, np.concatenate([g_a, g_b, g_ma, g_mb, squares - [4, 7, 39]], axis=1)

    return log_prob_and_grad


def test_three_scales_are_found_where_rounding_ends_the_grid_of_one():
    # The block's mode is lost where s_a is small, with about 1e-3 of the mass past there. The
    # three scales were refused for it, and a warp with a mean as a fourth driver took their
    # place, whose block had to follow that mean to within s_a.
    both = _two_way_target()
    target = Target(lambda x: both(x)[0], log_prob_and_grad=both, vectorize=True)
    rng = np.random.default_rng(0)
    start = rng.uniform(-2, 2, (16, 18))
    check = 1e-6 * np.eye(18)
    slopes = (both(start[0] + check)[0] - both(start[0] - check)[0]) / 2e-6
    np.testing.assert_allclose(both(start[:1])[1][0], slopes, rtol=1e-5, atol=1e-4)
    states, _ = warm_up(target, start, rng)
    draws = states[[-len(states) // 4, -1]].reshape(-1, 18)
    # Newton's method reaches the mode of the block, Gaussian given the scales, from every draw,
    # though its common mean bends 1e-6 times as much as its effects.
    scales = np.arange(15, 18)
    block = _laplace_marginal._Conditional(target, scales, 18)
    modes = block.modes(draws[:, 15:], draws[:, :15], np.ones((32, 15)))
    assert modes.found.all()
    warp, _, fit = _laplace_block_from_draws(target, draws, states[-1], rng)
    np.testing.assert_array_equal(warp.drivers, [15, 16, 17])
    # s_a and s_y interact, so they share a grid. With a grid for each 9 in 10 draws were
    # accepted, and the lowest 5% of s_a under the warp had 1.3 to 1.4 times that mass.
    assert [list(group) for group in warp.groups] == [[0, 2], [1]]
    u = rng.standard_normal((50_000, 18))
    x = warp.u_to_x(u)
    log_w = target.log_prob(x) + warp.log_det_jacobian(u) + 0.5 * (u**2).sum(1)
    w = np.exp(log_w - log_w.max())
    low = x[:, 15] < np.quantile(x[:, 15], 0.05)
    np.testing.assert_allclose(w[low].mean() / w.mean(), 1, atol=0.1)
    assert fit.effective > 0.9


def test_a_block_is_refused_where_a_few_chains_sit_in_another_mode(four_scales):
    # A copy of the model with the same mass, 30 away in mu and 1.6 times wider, holds the
    # last 4 of the 16 chains. Its density is lower, so the draws hold none of them.
    model, states = four_scales
    d, wider, away = model.ndim, 1.6, np.zeros(model.ndim)
    away[0] = 30.0

    def both(x):
        first, grad = model(x)
        second, other = model((x - away) / wider)
        second = second - d * np.log(wider)
        total = np.logaddexp(first, second)
        parts = np.exp(np.stack([first, second]) - total)[..., None]
        return total, parts[0] * grad + parts[1] * other / wider

    target = Target(lambda x: both(x)[0], log_prob_and_grad=both, vectorize=True)
    draws = _settled(states[:, :8])
    here, there = states[-1, :12], away + wider * states[-1, 12:]
    warp, _, fit = _laplace_block_from_draws(target, draws, here, np.random.default_rng(0))
    assert set(warp.drivers) <= set(model.drivers)
    assert fit.effective >= 0.5
    last = np.concatenate([here, there])
    warp, reason, _ = _laplace_block_from_draws(target, draws, last, np.random.default_rng(0))
    assert warp is None
    assert reason == "the block has more than one mode"


def test_auto_falls_back_to_a_random_walk_where_the_warm_up_raises():
    # exp(-|x|_1) has no mode with a Hessian, and this one raises past 40.
    def log_prob(x):
        if np.any(np.abs(x) > 40):
            raise ValueError("too far out")
        return -np.abs(x).sum(axis=-1)

    sampler = CoupledSampler(
        log_prob, Normal(np.zeros(2), np.eye(2)), grad=lambda x: -np.sign(x), vectorize=True, rng=0
    )
    with pytest.warns(InputWarning, match="too far out.*it uses the random_walk strategy"):
        _quietly(sampler.tune)
    assert sampler.tuning.strategy == "random_walk"


@pytest.mark.parametrize("seed", [0, 2])
def test_auto_looks_for_a_block_in_the_bulk_where_the_pilots_pairs_do_not_meet(
    four_scales, monkeypatch, seed
):
    # The search can miss the fourth and weakest scale, without which the warp still fits. The
    # draws of the warm-up depend on rounding, so either may happen.
    model, _ = four_scales
    none = (None, "switched off", _Fit(0.0, 0.0, -np.inf))
    monkeypatch.setattr(_strategies, "_detect_laplace_block", lambda *args: none)
    # 1 of 24 seeds finds a looser warp, and whether its run then uses it depends on a few pairs.
    monkeypatch.setattr(_strategies._Choice, "meets_soon", lambda *args: False)
    sampler = CoupledSampler(
        model.log_prob,
        Uniform(np.full(model.ndim, -2.0), np.full(model.ndim, 2.0)),
        log_prob_and_grad=model,
        vectorize=True,
        rng=seed,
    )
    _quietly(sampler.tune)
    assert sampler.tuning.strategy == "warped_laplace"
    found = [note for note in sampler.tuning.notes if note.startswith("found LaplaceBlockWarp")]
    assert len(found) == 1
    assert re.match(r".*drivers=\[1, 2, 3(, 4)?\], .*after a warm-up, 2[12] coordinates", found[0])
    assert np.isfinite(sampler.meeting_times(20, max_iter=500)).all()


def _quietly(run):
    # A few replicates in the long left tail of a log scale can hold much of a variance. A rare
    # proposal lies so far out in that tail, below -355, that the gradient of Scales overflows.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "replicate .* holds", ConvergenceWarning)
        warnings.filterwarnings("ignore", "gradients that were not finite", InputWarning)
        return run()


def test_auto_runs_a_logistic_model_through_its_block_warp():
    sampler = CoupledSampler(
        LOGISTIC.log_prob,
        Uniform(np.full(23, -2.0), np.full(23, 2.0)),
        log_prob_and_grad=logistic,
        vectorize=True,
        rng=0,
    )
    _quietly(sampler.tune)
    report = sampler.tuning
    assert report.strategy == "warped_laplace"
    assert isinstance(sampler.kernel, Pullback)
    warp = sampler.kernel.warp
    np.testing.assert_array_equal(warp.drivers, [1])
    np.testing.assert_allclose(sampler.kernel.kernel.weights, [0.5, 0.5])
    mala, independence = sampler.kernel.kernel.kernels
    assert isinstance(mala, MALA)
    assert isinstance(independence, Independence)
    np.testing.assert_array_equal(mala.cov, np.eye(23))
    # In 23 dimensions the target accepts N(0, I) more often than a Student-t.
    assert independence.proposal.df is None
    np.testing.assert_array_equal(independence.proposal.cov, np.eye(23))
    assert isinstance(sampler.initial, Empirical)
    assert any(note.startswith(f"found {warp!r}: 22 coordinates") for note in report.notes)
    assert np.isfinite(sampler.meeting_times(40, max_iter=200)).all()


def test_auto_looks_for_no_laplace_block_where_a_mode_fits_the_target(monkeypatch):
    def refuse(*args):
        raise AssertionError("the Laplace block detector ran")

    monkeypatch.setattr(_strategies, "_detect_laplace_block", refuse)
    example = examples.gaussian(3)
    sampler = CoupledSampler(
        example.log_prob, example.initial, grad=example.grad, vectorize=True, rng=0
    )
    sampler.tune()
    assert sampler.tuning.strategy == "unimodal"


def test_auto_does_not_use_a_laplace_block_of_the_flat_quartic_density():
    # In exp(-|x|^4) no coordinate is close to Gaussian given the others.
    sampler = CoupledSampler(
        lambda x: -(x**4).sum(axis=-1),
        Normal(np.zeros(4), np.eye(4)),
        grad=lambda x: -4 * x**3,
        vectorize=True,
        rng=0,
    )
    sampler.tune()
    assert sampler.tuning.strategy == "pilot"
    assert any(note.startswith("no Laplace block warp: ") for note in sampler.tuning.notes)
    # Trajectories of two lengths, smaller steps of MALA and the pilot's proposal.
    half, whole, mala, independence = sampler.kernel.kernels
    assert [type(each) for each in sampler.kernel.kernels] == [HMC, HMC, MALA, Independence]
    np.testing.assert_allclose(sampler.kernel.weights, [0.34, 0.34, 0.17, 0.15])
    assert half.step_size == whole.step_size
    assert (half.n_steps, whole.n_steps) == (
        math.ceil(whole.n_steps / 2),
        math.ceil(1 / whole.step_size),
    )
    assert any(
        note
        == f"no warp is used: 68% of the steps are Hamiltonian trajectories of {half.n_steps} "
        f"or {whole.n_steps} leapfrog steps"
        for note in sampler.tuning.notes
    )
    for cov in (half.cov, whole.cov, mala.cov, independence.proposal.cov):
        np.testing.assert_array_equal(cov, sampler.tuning.cov)
    # The report describes the 32 Hamiltonian chains that gave the covariance.
    assert sampler.tuning.acceptance.shape == (32,)
    assert sampler.tuning.acceptance.mean() == pytest.approx(0.8, abs=0.1)
    assert sampler.tuning.n_steps == 200
    assert sampler.tuning.initial_width is None


def test_the_covariance_without_a_warp_fits_a_rotated_target_whose_scales_are_far_apart():
    # Of exp(-sum y^4) with y = A x, for a rotation and scales of 1 to 10,000: one round
    # of chains, whitened by a covariance shrunk to its diagonal, had an R-hat of 2.0 to 2.4. The
    # standard deviation of each y is sqrt(Gamma(3/4) / Gamma(1/4)). By the rounding, 1 of 39
    # runs still ends with an R-hat past the limit, and warns, so one of two seeds has to fit.
    rotation = stats.ortho_group.rvs(10, random_state=0)
    a = rotation.T / np.logspace(0, 4, 10)[:, None]
    true = np.sqrt(special.gamma(0.75) / special.gamma(0.25))
    fits = []
    for seed in range(2):
        sampler = CoupledSampler(
            lambda x: -((x @ a.T) ** 4).sum(1),
            Normal(np.zeros(10), np.eye(10)),
            grad=lambda x: -4 * (x @ a.T) ** 3 @ a,
            vectorize=True,
            kernel=Auto(detect_warps=False),
            rng=seed,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            sampler.tune()
        converged = sampler.tuning.rhat.max() < np.sqrt(2)
        assert converged or any("tuning chains disagree" in str(w.message) for w in caught)
        sd = np.sqrt(np.diag(a @ sampler.tuning.cov @ a.T))
        hmc = isinstance(sampler.kernel.kernels[0], HMC)
        fits.append(converged and hmc and np.allclose(sd, true, rtol=0.3))
    assert any(fits)


@pytest.mark.parametrize("most", [128, 2])
def test_the_steps_without_a_warp_are_accepted_as_often_as_they_are_tuned_to_be(monkeypatch, most):
    # Where a whole trajectory takes more leapfrog steps than allowed, the kernel is MALA and an
    # independence proposal. The coordinates are correlated, and their scales differ.
    monkeypatch.setattr(_strategies, "CAREFUL_LEAPFROGS", most)
    fewer = min(most, _strategies.SOON_LEAPFROGS)
    d, generator = 30, np.random.default_rng(0)
    scales = np.logspace(-2, 2, d)
    cov = (0.5 + 0.5 * np.eye(d)) * np.outer(scales, scales)
    normal = stats.multivariate_normal(np.arange(d), cov)
    precision = np.linalg.inv(cov)
    target = Target(normal.logpdf, grad=lambda x: (np.arange(d) - x) @ precision, vectorize=True)
    choice = _strategies._Choice(target, root_seed(0), root_seed(1))
    states = normal.rvs((40, 16), random_state=generator)
    kernel, note, report = choice._without_warp(states, lambda: choice._careful(states, fewer))
    if most == 2:
        assert [type(each) for each in kernel.kernels] == [MALA, Independence]
        assert note.startswith("no warp is used, and Hamiltonian trajectories could not")
        return
    _, whole, mala, independence = kernel.kernels
    np.testing.assert_allclose(np.sqrt(np.diag(report.cov)), scales, rtol=0.2)
    np.testing.assert_array_equal(independence.proposal.cov, report.cov)
    x = normal.rvs(500, random_state=generator)
    for each, accepted in ((whole.kernels[0], 0.95), (mala, 0.9)):
        _, acceptance = each.step(
            target, each.init_state(target, x), tuning_draws(root_seed(2), 500, 0)
        )
        assert np.mean(acceptance) == pytest.approx(accepted, abs=0.03)


def test_auto_survives_a_log_density_that_is_nan_far_out():
    # y log p + (N - y) log(1 - p) is 0 * log 0 where p rounds to 0 or 1, which the probes of
    # the block's detector reach.
    def naive(x):
        with np.errstate(all="ignore"):
            p = special.expit(x[:, :1] + x[:, 2:])
            value, grad = logistic(x)
            exact = np.sum(Y * (x[:, :1] + x[:, 2:]) - N * np.logaddexp(0, x[:, :1] + x[:, 2:]), 1)
            return value - exact + np.sum(Y * np.log(p) + (N - Y) * np.log(1 - p), 1), grad

    sampler = CoupledSampler(
        lambda x: naive(x)[0],
        Uniform(np.full(23, -2.0), np.full(23, 2.0)),
        log_prob_and_grad=naive,
        vectorize=True,
        rng=0,
    )
    _quietly(sampler.tune)
    assert sampler.tuning.strategy in ("warped_laplace", "pilot")


@pytest.mark.parametrize(
    ("where", "strategy"), [("_detect_laplace_block", "warped_laplace"), ("_draws", "pilot")]
)
def test_auto_goes_on_where_the_density_raises_at_a_probe_of_the_warp(
    monkeypatch, where, strategy
):
    # A density in plain Python raises where math.exp overflows, which the detector's probes and
    # the draws of a warp in the tails of a log scale can reach and other strategies do not.
    original = getattr(_strategies, where)

    def raises(*args):
        if where == "_draws" and args[0].cov.trace() != 23:
            return original(*args)  # those of the mode's Gaussian
        raise OverflowError("math range error")

    monkeypatch.setattr(_strategies, where, raises)
    sampler = CoupledSampler(
        LOGISTIC.log_prob,
        Uniform(np.full(23, -2.0), np.full(23, 2.0)),
        log_prob_and_grad=logistic,
        vectorize=True,
        rng=0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        sampler.tune()
    # The Gaussian at the mode does not fit, so a warm-up follows, and a search after it.
    assert sampler.tuning.strategy == strategy
    assert (
        "no Laplace block warp: the search raised OverflowError: math range error"
        in sampler.tuning.notes
    )


def _identity_warp(d, center=0.0):
    # A warp that is close to x = center + u: exact but for the marginal's share of a t_3.
    t = np.linspace(-6.0, 6.0, 25)
    modes, factors = np.full((25, d - 1), center), np.tile(np.eye(d - 1), (25, 1, 1))
    return LaplaceBlockWarp([0], [center], [[1.0]], [t], modes, factors, -(t**2) / 2)


def _student_t(df, d):
    # The multivariate t with df degrees of freedom, or N(0, I) with None.
    proposal = MultivariateT(np.zeros(d), np.eye(d), df=df)

    def grad(x):
        return -x if df is None else -(df + d) * x / (df + (x * x).sum(axis=1)[:, None])

    return Target(proposal.log_density, grad=grad, vectorize=True)


def _choice(target):
    seed = np.random.SeedSequence(0)
    return _strategies._Choice(target, seed, seed.spawn(1)[0])


@pytest.mark.parametrize(
    ("plain", "fit", "refused"),
    [
        (None, (0.21, 0.0), None),
        (None, (0.2, 0.0), "its fit is poor"),
        ((0.3, 0.0), (0.31, 0.0), None),
        ((0.3, 0.0), (0.3, 0.0), "its fit is poor"),
        # A warp that shows less mass than the mode's Gaussian by e, or by e^3 where that
        # Gaussian fits too poorly for its mean weight to be trusted.
        ((0.3, 0.0), (0.9, -0.9), None),
        ((0.3, 0.0), (0.9, -1.1), "it misses mass that the Gaussian at the mode has"),
        ((0.2, 0.0), (0.9, -2.9), None),
        ((0.2, 0.0), (0.9, -3.1), "it misses mass that the Gaussian at the mode has"),
    ],
)
def test_auto_uses_a_block_warp_that_fits_better_and_misses_no_mass(
    monkeypatch, plain, fit, refused
):
    warp = _identity_warp(3)
    fits = [each and _Fit(each[0], 0.5, each[1]) for each in (plain, fit)]
    monkeypatch.setattr(
        _strategies, "_detect_laplace_block", lambda *args: (warp, "a block", fits[1])
    )
    monkeypatch.setattr(_strategies, "_measure", lambda *args: fits[0])
    choice = _choice(_student_t(None, 3))
    found = None if plain is None else (np.zeros((1, 3)), np.eye(3)[None])
    points = np.random.default_rng(0).standard_normal((16, 3))
    monkeypatch.setattr(_strategies, "_find_exponential_warp", lambda *args: (None, True))
    plan, _ = choice.scales(found, points)
    if refused is None:
        assert plan[3] == "warped_laplace"
        assert choice.notes[-1] == f"found {warp!r}: a block"
        if fit[0] >= 0.5:
            assert plan[0].warp is warp
            assert len(choice.notes) == 1
        else:  # a tenth of the steps leave the warp aside
            through, beside = plan[0].kernels
            assert through.warp is warp
            assert isinstance(beside, HMC)
            np.testing.assert_allclose(plan[0].weights, [0.9, 0.1])
            assert "10% of the steps are Hamiltonian ones without it" in choice.notes[0]
    else:
        assert plan is None
        assert choice.notes == [f"no Laplace block warp: {refused}: a block"]


@pytest.mark.parametrize("df", [None, 5])
def test_auto_proposes_from_the_distribution_that_the_pullback_accepts_more_often(df):
    # Through the identity the pullback is the target: N(0, I) or a t_5 itself.
    d = 8
    points = np.random.default_rng(0).standard_normal((16, d))
    choice = _choice(_student_t(df, d))
    generator = np.random.default_rng(1)
    kernel, *_ = choice._through(_identity_warp(d), _Fit(1.0, 1.0, 0.0), points, generator)
    assert kernel.kernel.kernels[1].proposal.df == df


def _edge_sampler(**options):
    # The product of two exponential densities has no mode: its maximum is on the edge of the
    # support, and every search stops short of it.
    return CoupledSampler(
        lambda x: np.where((x > 0).all(axis=1), -x.sum(axis=1), -np.inf),
        Uniform([0.1, 0.1], [2.0, 2.0]),
        grad=lambda x: -np.ones_like(x),
        vectorize=True,
        rng=0,
        **options,
    )


def _example_sampler(example, **options):
    return CoupledSampler(
        example.log_prob, example.initial, grad=example.grad, vectorize=True, rng=0, **options
    )


@pytest.mark.parametrize("where", ["a mode", "the edge of the support"])
def test_auto_passes_the_ends_of_its_mode_search_to_the_block_detector(monkeypatch, where):
    ends = []

    def recorded(target, points, rng, found):
        ends.append(found)
        return None, "recorded", _Fit(0.0, 0.0, -np.inf)

    monkeypatch.setattr(_strategies, "_detect_laplace_block", recorded)
    sampler = _example_sampler(examples.banana()) if where == "a mode" else _edge_sampler()
    sampler.tune()
    [found] = ends
    if where == "a mode":
        np.testing.assert_allclose(found[0], [1.0, 1.0], atol=1e-3)
    else:
        assert found.shape == (32, 2)  # one for each search


def two_modes(x):
    # Half N(-3 (1, 1), I) and half N(3 (1, 1), I).
    return -0.5 * (x**2).sum(axis=1) + np.logaddexp(3 * x.sum(axis=1), -3 * x.sum(axis=1))


@pytest.mark.parametrize("why", ["several modes", "modes given"])
def test_auto_looks_for_no_laplace_block_with_several_modes_or_given_ones(monkeypatch, why):
    def refuse(*args):
        raise AssertionError("the Laplace block detector ran")

    monkeypatch.setattr(_strategies, "_detect_laplace_block", refuse)
    # With one mode found, a Gaussian there that fits this poorly calls for a search.
    monkeypatch.setattr(_strategies, "_measure", lambda *args: _Fit(0.1, 0.1, 0.0))
    if why == "several modes":
        sampler = CoupledSampler(
            two_modes,
            Normal([0.0, 0.0], [9.0, 9.0]),
            grad=lambda x: -x + 3 * np.tanh(3 * x.sum(axis=1, keepdims=True)),
            vectorize=True,
            rng=0,
        )
        strategy = "multimodal"
    else:
        sampler = _example_sampler(examples.banana(), kernel=auto.Auto(modes=[[1.0, 1.0]]))
        strategy = "warped_shear"
    sampler.tune()
    assert sampler.tuning.strategy == strategy


def test_a_mode_search_that_found_none_is_a_note(monkeypatch):
    found = _identity_warp(2, 1.0), "a block", _Fit(0.9, 0.9, 0.0)
    monkeypatch.setattr(_strategies, "_detect_laplace_block", lambda *args: found)
    sampler = _edge_sampler()
    sampler.tune()  # a warning fails the test
    assert sampler.tuning.strategy == "warped_laplace"
    assert any(note.startswith("the search found no mode: ") for note in sampler.tuning.notes)


@pytest.mark.parametrize(
    ("outcome", "soon", "strategy", "note"),
    [
        (0.01, False, "warped_laplace", "found LaplaceBlockWarp"),
        (0.01, True, "warped_laplace", "found LaplaceBlockWarp"),
        (0.009, False, "warped_laplace", "found LaplaceBlockWarp"),
        (
            0.009,
            True,
            "pilot",
            "no Laplace block warp: after a warm-up, pairs meet soon without it, and its fit is poor",
        ),
        (None, False, "pilot", "no Laplace block warp: after a warm-up, nothing here"),
        (
            OverflowError("math range error"),
            False,
            "pilot",
            "no Laplace block warp: after a warm-up, the search raised OverflowError: math range",
        ),
    ],
    ids=[
        "accepted",
        "though pairs meet without it",
        "rarely accepted",
        "and pairs meet without it",
        "none",
        "raises",
    ],
)
def test_auto_uses_the_pilots_kernel_where_a_warm_up_leads_to_no_block(
    monkeypatch, outcome, soon, strategy, note
):
    def search(target, draws, others, rng, soon):
        if isinstance(outcome, Exception):
            raise outcome
        if outcome is None:
            return None, "nothing here", _Fit(0.0, 0.0, -np.inf)
        return _identity_warp(2, 1.0), "a block", _Fit(0.4, outcome, 0.0)

    monkeypatch.setattr(_strategies._Choice, "meets_soon", lambda *args: soon)
    monkeypatch.setattr(_strategies, "_laplace_block_from_draws", search)
    sampler = _edge_sampler()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sampler.tune()
    assert sampler.tuning.strategy == strategy
    assert any(each.startswith(note) for each in sampler.tuning.notes)
    kernel = sampler.kernel
    if strategy == "warped_laplace":
        # Beside the steps without the warp, whose number does not grow as their step size
        # collapses at the edge.
        beside = kernel.kernels[1]
        assert beside.step_size < 0.01
        assert beside.n_steps == 32
        kernel = kernel.kernels[0].kernel
    weights = [0.5, 0.5] if strategy == "warped_laplace" else [0.85, 0.15]
    np.testing.assert_allclose(kernel.weights, weights)
    if strategy == "warped_laplace":
        # A pilot ran, and MALA and the proposal take what the report says.
        report, (mala, independence) = sampler.tuning, kernel.kernels
        assert report.rhat.max() < 1.1
        np.testing.assert_array_equal(mala.cov, report.cov)
        np.testing.assert_array_equal(independence.proposal.cov, report.cov)
        np.testing.assert_array_equal(independence.proposal.mean, report.mean)


def test_a_close_block_after_a_warm_up_is_used_as_it_is_even_if_pairs_meet_soon(monkeypatch):
    found = _identity_warp(2, 1.0), "a block", _Fit(0.6, 0.9, 10.0)
    monkeypatch.setattr(_strategies._Choice, "meets_soon", lambda *args: True)
    monkeypatch.setattr(_strategies, "_laplace_block_from_draws", lambda *args: found)
    sampler = _edge_sampler()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sampler.tune()
    assert sampler.tuning.strategy == "warped_laplace"
    assert sampler.tuning.rhat is None
    assert isinstance(sampler.kernel, Pullback)
    np.testing.assert_array_equal(sampler.tuning.cov, np.eye(2))


def _peak(x):
    # Half of the mass in N(0, I) and half in a Gaussian at the same place, 10 times narrower.
    squares = (x**2).sum(1)
    narrow, broad = -50 * squares - x.shape[1] * np.log(0.1), -0.5 * squares
    value = np.logaddexp(narrow, broad)
    share = np.exp(narrow - value)[:, None]
    return value, -x * (100 * share + 1 - share)


def _peak_warp():
    # The warp of the narrow part alone, whose own draws it fits exactly, and that fit.
    nodes = [np.linspace(-0.6, 0.6, 13)]
    modes, factors = np.zeros((13, 2)), np.tile(10 * np.eye(2), (13, 1, 1))
    warp = LaplaceBlockWarp([0], [0.0], [[1.0]], nodes, modes, factors, -50 * nodes[0] ** 2)
    return warp, _Fit(0.9, 0.9, 1.5 * np.log(2 * np.pi))


def test_a_warp_that_leaves_out_a_place_where_the_chains_were_is_not_close():
    rng = np.random.default_rng(0)
    target = Target(lambda x: _peak(x)[0], log_prob_and_grad=_peak, vectorize=True)
    warp, fit = _peak_warp()
    choice = _choice(target)

    def misses(states, fit=fit):
        log_probs = target.log_prob(states.reshape(-1, 3)).reshape(states.shape[:2])
        return choice._misses(warp, fit, states, log_probs)

    states = 0.1 * rng.standard_normal((20, 16, 3))
    assert not misses(states)
    # One chain may be far out in a tail all the time.
    states[:, 4] = 1 + 0.1 * rng.standard_normal((20, 3))
    assert not misses(states)
    states[7, 9] = 1
    assert misses(states)
    # A fit that is not close anyway is not asked.
    assert not misses(states, _Fit(0.4, 0.5, 0.0))


@pytest.mark.parametrize("soon", [True, False])
def test_auto_does_not_rely_on_a_warp_of_a_narrow_peak_alone(monkeypatch, soon):
    # Through such a warp 7 of 15 runs ended 5 to 18 standard errors off. It gives way to the
    # kernel without one, or where the pairs of that one do not meet soon has steps without the
    # warp beside its own. Whether the search finds it depends on rounding, so it is given.
    warp, fit = _peak_warp()
    monkeypatch.setattr(
        _strategies, "_laplace_block_from_draws", lambda *args: (warp, "a block", fit)
    )
    monkeypatch.setattr(_strategies._Choice, "meets_soon", lambda *args: soon)
    target = Target(lambda x: _peak(x)[0], log_prob_and_grad=_peak, vectorize=True)
    choice = _choice(target)
    bulk, misses, seen = choice._block_in_the_bulk, choice._misses, []
    monkeypatch.setattr(
        choice, "_block_in_the_bulk", lambda *args: seen.append(args[0]) or bulk(*args)
    )
    monkeypatch.setattr(choice, "_misses", lambda *args: seen.append(args[2]) or misses(*args))
    starts = 2 * np.random.default_rng(1).standard_normal((32, 3))
    kernel, *_, strategy = choice.after_warm_up(starts, True)
    if soon:
        assert strategy == "pilot"
    else:
        assert strategy == "warped_laplace"
        np.testing.assert_allclose(kernel.weights, [0.9, 0.1])
        assert isinstance(kernel.kernels[1], HMC)
    assert any("leaves out a place where the warm-up's chains were" in n for n in choice.notes)
    # The check looks at the last quarter of the warm-up.
    states, late = seen
    np.testing.assert_array_equal(late, states[-len(states) // 4 :])


def test_a_block_that_is_not_close_is_refitted_only_where_that_shortens_the_waits():
    # Through the identity a target close to N(0, I) keeps it, whose proposals are all
    # accepted, and one that is narrower and off center gets its own center and widths.
    def tune(center, sd):
        target = Target(
            lambda x: -0.5 * (((x - center) / sd) ** 2).sum(1),
            grad=lambda x: -(x - center) / sd**2,
            vectorize=True,
        )
        choice = _strategies._Choice(target, root_seed(0), root_seed(1))
        points = center + sd * np.random.default_rng(0).standard_normal((32, 3))
        warp = _identity_warp(3)
        fit = _Fit(0.4, 0.5, 0.0)
        _, report, _, _ = choice._through(warp, fit, points, np.random.default_rng(1))
        return report

    kept = tune(0.0, 1.0)
    np.testing.assert_array_equal(kept.mean, np.zeros(3))
    np.testing.assert_array_equal(kept.cov, np.eye(3))
    assert kept.rhat.max() < 1.1
    refitted = tune(1.0, 0.3)
    np.testing.assert_allclose(refitted.mean, 1.0, atol=0.1)
    np.testing.assert_allclose(refitted.cov, 0.09 * np.eye(3), atol=0.02)


def test_a_pilot_caught_in_a_place_of_little_mass_is_left_out(monkeypatch):
    # N(0, I) and, with 0.1% of the mass, a spike that the pilot's chains, started there, never
    # leave. A fit to them waits less at their states than the proposal, and is useless elsewhere.
    def log_prob(x):
        spike = -0.5 * (((x - 4) / 0.01) ** 2).sum(1) - 3 * np.log(0.01) + np.log(1e-3)
        return np.logaddexp(-0.5 * (x**2).sum(1), spike)

    def grad(x):
        logs = np.stack([-0.5 * (x**2).sum(1), log_prob(x)])
        bulk = np.exp(logs[0] - logs[1])[:, None]
        return -bulk * x - (1 - bulk) * (x - 4) / 0.01**2

    pilot = _strategies.adaptive_metropolis
    warp = _identity_warp(3)
    spike = 4 + 0.01 * np.random.default_rng(2).standard_normal((32, 3))
    caught = Empirical(warp.x_to_u(spike))
    monkeypatch.setattr(
        _strategies, "adaptive_metropolis", lambda target, _, root: pilot(target, caught, root)
    )
    choice = _choice(Target(log_prob, grad=grad, vectorize=True))
    points = np.random.default_rng(0).standard_normal((32, 3))
    fit = _Fit(0.4, 0.5, 0.0)
    kernel, report, start, _ = choice._through(warp, fit, points, np.random.default_rng(1))
    np.testing.assert_array_equal(report.mean, np.zeros(3))
    np.testing.assert_array_equal(report.cov, np.eye(3))
    assert report.rhat is None
    assert "caught in a place of little mass" in choice.notes[0]
    assert np.median(np.abs(start.points)) < 1.5
    beside = kernel.kernels[1]
    np.testing.assert_allclose(np.diag(beside.cov), 1.0, atol=0.3)


def test_a_pilot_that_sees_the_mass_is_kept_however_long_its_fit_waits(monkeypatch):
    choice = _choice(_student_t(None, 3))
    points = np.random.default_rng(0).standard_normal((32, 3))
    monkeypatch.setattr(_strategies, "_wait", lambda *args: 200.0)
    _, report, *_ = choice._through(
        _identity_warp(3), _Fit(0.4, 0.5, 0.0), points, np.random.default_rng(1)
    )
    assert report.rhat.max() < 1.1
    assert not any("little mass" in note for note in choice.notes)


def test_one_draw_of_great_weight_does_not_leave_a_good_pilot_out(monkeypatch):
    # The first proposal's draws see e^5 times the mass, all in one draw, and the pilot's fit is
    # right: it is kept. Zero density at some draws, as past a bound, raises no warning.
    def log_prob(x):
        return np.where(x[:, 0] > -2.5, -0.5 * ((x / 0.7) ** 2).sum(1), -np.inf)

    choice = _choice(Target(log_prob, grad=lambda x: -x / 0.49, vectorize=True))
    points = 0.7 * np.random.default_rng(0).standard_normal((32, 3))
    weigh, seen = _strategies._weigh, []

    def outlier(log_w):
        fit = weigh(log_w)
        seen.append(len(log_w))
        return fit._replace(log_mass=fit.log_mass + 5) if len(log_w) == 256 else fit

    monkeypatch.setattr(_strategies, "_weigh", outlier)
    _, report, *_ = choice._through(
        _identity_warp(3), _Fit(0.4, 0.5, 0.0), points, np.random.default_rng(1)
    )
    assert 1024 in seen
    assert report.rhat.max() < 1.1
    np.testing.assert_allclose(np.diag(report.cov), 0.49, atol=0.08)
    assert not any("little mass" in note for note in choice.notes)


def test_a_warp_is_used_alone_where_the_steps_beside_it_cannot_be_tuned(monkeypatch):
    def refuse(**options):
        raise ValueError("no step size")

    monkeypatch.setattr(_strategies, "HMC", refuse)
    choice = _choice(_student_t(None, 3))
    points = np.random.default_rng(0).standard_normal((32, 3))
    fit = _Fit(0.4, 0.5, 0.0)
    kernel, report, *_ = choice._through(_identity_warp(3), fit, points, np.random.default_rng(1))
    assert isinstance(kernel, Pullback)
    assert report.rhat.max() < 1.1  # refitted all the same
    [note] = choice.notes
    assert "steps without it could not be tuned (ValueError: no step size)" in note


def test_a_refused_warp_is_not_used_alone(monkeypatch):
    # As above, with a fit whose effective share a check has set to 0.
    def refuse(**options):
        raise ValueError("no step size")

    monkeypatch.setattr(_strategies, "HMC", refuse)
    choice = _choice(_student_t(None, 3))
    points = np.random.default_rng(0).standard_normal((32, 3))
    fit = _Fit(0.0, 0.5, 0.0)
    assert choice._through(_identity_warp(3), fit, points, np.random.default_rng(1)) is None


def test_the_steps_beside_a_warp_free_a_chain_where_it_fits_badly():
    # The target is N(0, I). The warp puts x_0 < -2 in an interval of u that is 1,000 times
    # narrower, so a proposal in u to leave it is accepted about once in 1,000 steps.
    class Squeezed(Warp):
        ndim = 2

        def _far(self, x):
            return (np.asarray(x) < -2.0) & (np.arange(2) == 0)

        def u_to_x(self, u):
            return np.where(self._far(u), -2.0 + 1e3 * (np.asarray(u) + 2.0), u)

        def x_to_u(self, x):
            return np.where(self._far(x), -2.0 + 1e-3 * (np.asarray(x) + 2.0), x)

        def log_det_jacobian(self, u):
            return np.log(1e3) * self._far(u).sum(axis=1)

        def grad_x_to_grad_u(self, x, grad_x):
            return np.where(self._far(x), 1e3, 1.0) * grad_x

    target = _student_t(None, 2)
    points = np.random.default_rng(0).standard_normal((32, 2))
    left = {}
    for effective in (0.4, 0.6):
        choice = _choice(target)
        fit = _Fit(effective, 0.5, 0.0)
        kernel, *_ = choice._through(Squeezed(), fit, points, np.random.default_rng(1))
        draws = tuning_draws(root_seed(2), 200, 0)
        state = kernel.init_state(choice.target, np.tile([-3.0, 0.0], (200, 1)))
        for _ in range(100):
            state, _ = kernel.step(choice.target, state, draws)
        left[effective] = (state.x[:, 0] < -2).mean()
    assert left[0.4] < 0.15  # 0.023 of the target is there
    assert left[0.6] > 0.5


@pytest.mark.slow
def test_automatic_estimates_on_a_logistic_model_agree_with_quadrature():
    exact = logistic_means()

    def z_scores(n, rng):
        z = []
        for seed in rng.integers(2**32, size=4):
            result = _quietly(
                lambda seed=int(seed): sample(
                    LOGISTIC.log_prob,
                    Uniform(np.full(23, -2.0), np.full(23, 2.0)),
                    n,
                    log_prob_and_grad=logistic,
                    vectorize=True,
                    rng=seed,
                )
            )
            assert result.tuning.strategy == "warped_laplace"
            estimate = result.mean(control_variates=False)
            z.extend((estimate.value[:3] - exact) / estimate.standard_error[:3])
        return np.array(z)

    assert_z_scores(z_scores, 200, 31)


@pytest.mark.slow
def test_automatic_estimates_on_a_model_of_two_scales_are_unbiased():
    # The means of mu, both log scales and the first effect, exact by quadrature.
    model = Scales(12, 10)
    exact = model.exact(201)[0][:4]

    def z_scores(n, rng):
        z = []
        for seed in rng.integers(2**32, size=4):
            result = _quietly(
                lambda seed=int(seed): sample(
                    model.log_prob,
                    Normal(np.zeros(model.ndim), 0.25 * np.eye(model.ndim)),
                    n,
                    log_prob_and_grad=model,
                    vectorize=True,
                    rng=seed,
                )
            )
            assert result.tuning.strategy == "warped_laplace"
            estimate = result.mean(control_variates=False)
            z.extend((estimate.value[:4] - exact) / estimate.standard_error[:4])
        return np.array(z)

    assert_z_scores(z_scores, 200, 32)


def test_eigenvalues_are_found_where_the_library_does_not_converge(monkeypatch):
    # NumPy's divide and conquer failed on an 88 x 88 Hessian of the model election88, and the
    # run then went without a warp.
    a = np.random.default_rng(1).standard_normal((3, 2, 6, 6))
    a = a + a.swapaxes(-1, -2)
    expected = np.linalg.eigvalsh(a)

    def fails(matrices):
        raise np.linalg.LinAlgError("Eigenvalues did not converge")

    monkeypatch.setattr(np.linalg, "eigh", fails)
    values, vectors = symmetric_eigen(a)
    np.testing.assert_allclose(values, expected, rtol=1e-10)
    np.testing.assert_allclose((vectors * values[..., None, :]) @ vectors.swapaxes(-1, -2), a)
    assert symmetric_eigen(a[0, 0])[1].shape == (6, 6)
    a[0, 0, 0, 0] = np.nan
    with pytest.raises(np.linalg.LinAlgError):
        symmetric_eigen(a)
