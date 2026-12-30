import pickle
import re
import types
import warnings

import numpy as np
import pytest
from scipy import integrate, interpolate, special

from references import P_MIN, assert_z_scores, dense, gaussian_log_prob
from telescopic import Result, Target, auto, engine, examples, initial, sample, testsuite, warps
from telescopic._random import TUNING, namespace_seed, root_seed
from telescopic.initial import as_initial
from telescopic.kernels import (
    HMC,
    MALA,
    Gibbs,
    Independence,
    Kernel,
    Mixture,
    MultivariateT,
    RandomWalk,
    State,
)
from telescopic.testing import check_coupling, check_warp, fixed_draws, random_draws
from telescopic.testsuite import _normal_means
from telescopic.tuning import adaptive_metropolis, find_modes
from telescopic.warnings import ConvergenceWarning
from telescopic.warps import (
    BoxWarp,
    ExponentialScaleWarp,
    GaussianBlockWarp,
    PolynomialShearWarp,
    Pullback,
    Warp,
    _BlockGrid,
    _ComposedWarp,
    _entries,
    _minimum_degree,
    _PullbackTarget,
    _sparse_order,
    detect_exponential_warp,
    detect_gaussian_block_warp,
    detect_polynomial_shear,
)


def _fd_jacobian(warp: Warp, u: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    d = warp.ndim
    jac = np.zeros((d, d), dtype=np.float64)
    for k in range(d):
        step = np.zeros((1, d), dtype=np.float64)
        step[0, k] = eps
        jac[:, k] = (warp.u_to_x(u + step)[0] - warp.u_to_x(u - step)[0]) / (2.0 * eps)
    return jac


def _paired(log_prob_and_grad):
    # A target from one function of the log density and its gradient.
    return Target(
        lambda x: log_prob_and_grad(x)[0], log_prob_and_grad=log_prob_and_grad, vectorize=True
    )


def _make_banana_nd(d: int, driver: int = 0, sigma_driver: float = 0.6, sigma_other: float = 1.2):
    # High-dimensional banana where the driver has a smaller standard deviation than the
    # nuisance coordinates, and child = (driver + 1) % d curves quadratically with driver.
    child = (driver + 1) % d
    curvature = 1.0
    sigma_c = np.sqrt(0.05)

    def log_prob(x):
        u_drv = x[..., driver]
        bend = x[..., child] - curvature * u_drv**2
        lp = -0.5 * (u_drv / sigma_driver) ** 2 - 0.5 * (bend / sigma_c) ** 2
        for j in range(d):
            if j not in (driver, child):
                lp = lp - 0.5 * (x[..., j] / sigma_other) ** 2
        return lp

    def grad(x):
        g = np.zeros_like(x)
        u_drv = x[..., driver]
        bend = x[..., child] - curvature * u_drv**2
        g[..., driver] = -u_drv / (sigma_driver**2) + (2.0 * curvature * u_drv * bend) / (
            sigma_c**2
        )
        g[..., child] = -bend / (sigma_c**2)
        for j in range(d):
            if j not in (driver, child):
                g[..., j] = -x[..., j] / (sigma_other**2)
        return g

    hess = np.zeros((d, d), dtype=np.float64)
    hess[driver, driver] = 1.0 / (sigma_driver**2)
    hess[child, child] = 1.0 / (sigma_c**2)
    for j in range(d):
        if j not in (driver, child):
            hess[j, j] = 1.0 / (sigma_other**2)
    cov = np.linalg.inv(hess)
    return Target(log_prob, grad=grad, vectorize=True), np.zeros(d), hess, cov, child


# Exact invertibility, Jacobian determinants, and gradient transforms.


@pytest.mark.parametrize(
    ("driver", "gamma", "shifts"),
    [
        (0, [0.0, 0.5, 0.5, 0.5], None),
        (2, [-0.4, 0.3, 0.0, 0.7], [1.0, -2.0, 0.5, 3.0]),
        (0, [0.0], [2.5]),
    ],
)
def test_exponential_scale_warp_is_exactly_invertible(driver, gamma, shifts):
    warp = ExponentialScaleWarp(driver=driver, gamma=gamma, shifts=shifts)
    rng = np.random.default_rng(1)
    u = rng.standard_normal((25, warp.ndim))
    u_copy = u.copy()
    x = warp.u_to_x(u)
    np.testing.assert_array_equal(u, u_copy)
    x_copy = x.copy()
    u_rec = warp.x_to_u(x)
    np.testing.assert_array_equal(x, x_copy)
    np.testing.assert_allclose(u_rec, u, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(warp.u_to_x(u_rec), x, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    ("coeffs", "shifts", "ndim"),
    [
        ({1: {0: (1.0, 2.0)}}, [1.0, 1.0], None),
        ({1: {0: (0.7, -0.3)}, 2: {1: (-0.5, 0.4), 0: (0.2, 0.1)}, 3: {2: (0.6, -0.8)}}, None, 4),
        ({}, [0.5, -0.5, 1.0], 3),
    ],
)
def test_polynomial_shear_warp_is_exactly_invertible(coeffs, shifts, ndim):
    warp = PolynomialShearWarp(coeffs=coeffs, shifts=shifts, ndim=ndim)
    rng = np.random.default_rng(2)
    u = rng.standard_normal((25, warp.ndim))
    u_copy = u.copy()
    x = warp.u_to_x(u)
    np.testing.assert_array_equal(u, u_copy)
    np.testing.assert_allclose(warp.x_to_u(x), u, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(warp.log_det_jacobian(u), np.zeros(len(u)))


def test_exponential_scale_warp_jacobian_and_gradient_match_finite_differences():
    warp = ExponentialScaleWarp(
        driver=1, gamma=[0.4, 0.0, -0.6, 0.3], shifts=[0.5, -1.0, 2.0, 0.0]
    )
    rng = np.random.default_rng(3)
    u_pts = rng.standard_normal((8, 4))
    a_mat = dense(4)
    shift = np.array([0.3, -0.7, 1.1, -0.2])

    def log_pi(x):
        diff = x - shift
        return -0.5 * np.einsum("ij,jk,ik->i", diff, a_mat, diff) - 0.1 * np.sum(x**3, axis=1)

    def grad_log_pi(x):
        return -(x - shift) @ a_mat - 0.3 * (x**2)

    log_det = warp.log_det_jacobian(u_pts)
    x_pts = warp.u_to_x(u_pts)
    grad_u = warp.grad_x_to_grad_u(x_pts, grad_log_pi(x_pts))

    eps = 1e-6
    for row in range(len(u_pts)):
        u_row = u_pts[row : row + 1]
        _, fd_log_det = np.linalg.slogdet(_fd_jacobian(warp, u_row, eps))
        np.testing.assert_allclose(log_det[row], fd_log_det, rtol=1e-7, atol=1e-7)

        fd_grad = np.zeros(4, dtype=np.float64)
        for k in range(4):
            step = np.zeros((1, 4), dtype=np.float64)
            step[0, k] = eps
            lp_p = log_pi(warp.u_to_x(u_row + step))[0] + warp.log_det_jacobian(u_row + step)[0]
            lp_m = log_pi(warp.u_to_x(u_row - step))[0] + warp.log_det_jacobian(u_row - step)[0]
            fd_grad[k] = (lp_p - lp_m) / (2.0 * eps)
        np.testing.assert_allclose(grad_u[row], fd_grad, rtol=1e-6, atol=1e-6)


def test_polynomial_shear_warp_jacobian_and_gradient_match_finite_differences():
    # Depth-3 DAG: 0 -> 1 -> 2 -> 3 plus skip edge 0 -> 2.
    coeffs = {
        1: {0: (0.8, -0.5)},
        2: {1: (-0.4, 0.3), 0: (0.25, 0.15)},
        3: {2: (0.5, -0.2)},
    }
    warp = PolynomialShearWarp(coeffs=coeffs, shifts=[0.4, -0.6, 0.2, 1.0])
    rng = np.random.default_rng(4)
    u_pts = rng.standard_normal((8, 4)) * 0.7
    a_mat = dense(4)

    def log_pi(x):
        return -0.5 * np.einsum("ij,jk,ik->i", x, a_mat, x)

    def grad_log_pi(x):
        return -(x @ a_mat)

    log_det = warp.log_det_jacobian(u_pts)
    x_pts = warp.u_to_x(u_pts)
    grad_u = warp.grad_x_to_grad_u(x_pts, grad_log_pi(x_pts))

    eps = 1e-6
    for row in range(len(u_pts)):
        u_row = u_pts[row : row + 1]
        _, fd_log_det = np.linalg.slogdet(_fd_jacobian(warp, u_row, eps))
        np.testing.assert_allclose(log_det[row], 0.0, atol=1e-15)
        np.testing.assert_allclose(fd_log_det, 0.0, atol=1e-8)

        fd_grad = np.zeros(4, dtype=np.float64)
        for k in range(4):
            step = np.zeros((1, 4), dtype=np.float64)
            step[0, k] = eps
            lp_p = log_pi(warp.u_to_x(u_row + step))[0]
            lp_m = log_pi(warp.u_to_x(u_row - step))[0]
            fd_grad[k] = (lp_p - lp_m) / (2.0 * eps)
        np.testing.assert_allclose(grad_u[row], fd_grad, rtol=1e-6, atol=1e-6)


# Automatic geometry detection.


def test_detect_exponential_warp_recovers_neals_funnel():
    example = examples.funnel(10)
    target = Target(example.log_prob, grad=example.grad, vectorize=True)
    rng = np.random.default_rng(10)
    pts = np.array([example.initial.rvs(random_state=rng) for _ in range(32)])
    warp = detect_exponential_warp(target, pts)
    assert warp is not None
    assert warp.driver == 0
    assert warp.gamma[0] == 0.0
    np.testing.assert_allclose(warp.gamma[1:], 0.5, atol=1e-2)
    np.testing.assert_allclose(warp.shifts[1:], 0.0, atol=1e-4)


def test_detect_exponential_warp_handles_shifted_and_high_dim_funnel():
    # 20D funnel (> 16) with driver at coordinate 17 (smallest SD) and nonzero shifts.
    d, driver = 20, 17
    true_shifts = np.linspace(-2.0, 2.0, d)
    true_gamma = np.full(d, -0.45)
    true_gamma[driver] = 0.0

    def log_prob(x):
        v = x[..., driver] - true_shifts[driver]
        lp = -0.5 * (v / 3.0) ** 2
        for j in range(d):
            if j != driver:
                inv_var = np.exp(-2.0 * true_gamma[j] * v)
                lp = lp - true_gamma[j] * v - 0.5 * inv_var * (x[..., j] - true_shifts[j]) ** 2
        return lp

    def grad(x):
        v = x[..., driver] - true_shifts[driver]
        g = np.zeros_like(x)
        dv = -v / 9.0
        for j in range(d):
            if j != driver:
                inv_var = np.exp(-2.0 * true_gamma[j] * v)
                diff = x[..., j] - true_shifts[j]
                g[..., j] = -inv_var * diff
                dv = dv - true_gamma[j] + true_gamma[j] * inv_var * (diff**2)
        g[..., driver] = dv
        return g

    target = Target(log_prob, grad=grad, vectorize=True)
    rng = np.random.default_rng(11)
    # Sample from true distribution: driver has smallest SD (3.0 vs exp(0.45^2 * 9) ~ 6.2).
    v_draws = true_shifts[driver] + 3.0 * rng.standard_normal(64)
    pts = np.zeros((64, d), dtype=np.float64)
    pts[:, driver] = v_draws
    for j in range(d):
        if j != driver:
            scale = np.exp(true_gamma[j] * (v_draws - true_shifts[driver]))
            pts[:, j] = true_shifts[j] + scale * rng.standard_normal(64)

    warp = detect_exponential_warp(target, pts)
    assert warp is not None
    assert warp.driver == driver
    np.testing.assert_allclose(warp.gamma, true_gamma, atol=1e-2)
    mask = np.arange(d) != driver
    np.testing.assert_allclose(warp.shifts[mask], true_shifts[mask], atol=1e-3)


def test_detect_exponential_warp_returns_none_on_gaussian_and_banana():
    gauss = examples.gaussian(6)
    g_target = Target(gauss.log_prob, grad=gauss.grad, vectorize=True)
    rng = np.random.default_rng(12)
    g_pts = rng.standard_normal((24, 6))
    assert detect_exponential_warp(g_target, g_pts) is None

    ban = examples.banana()
    b_target = Target(ban.log_prob, grad=ban.grad, vectorize=True)
    b_pts = np.column_stack([1.0 + 0.7 * rng.standard_normal(40), 1.5 + rng.standard_normal(40)])
    assert detect_exponential_warp(b_target, b_pts) is None


def _student_funnel(d, driver=0, scale=1.0):
    # v ~ N(0, 9), x_j | v ~ e^(v/2) t_5 and y = scale * x, with v in coordinate driver: no
    # block is Gaussian given v, and the target's mode is in the funnel's neck.
    others = np.delete(np.arange(d), driver)

    def log_prob_and_grad(y):
        x = y / scale
        v = x[:, driver]
        z = x[:, others] * np.exp(-v / 2)[:, None]
        slope = 6 * z / (5 + z**2)
        grad = np.empty_like(x)
        grad[:, others] = -slope * np.exp(-v / 2)[:, None]
        grad[:, driver] = -v / 9 + 0.5 * (slope * z - 1).sum(axis=1)
        log_prob = -(v**2) / 18 - 0.5 * (d - 1) * v - 3 * np.log1p(z**2 / 5).sum(axis=1)
        return log_prob, grad / scale

    return _paired(log_prob_and_grad)


def test_detect_exponential_warp_does_not_depend_on_the_units():
    # Powers of two scale float64 exactly, so the warp in other units is the same bit for
    # bit. With fixed steps and bounds it was found in 40 of 40 seeds at unit scale and in
    # none with the driver times 100 or the block times 1e6.
    points = np.random.default_rng(0).standard_normal((10, 5))
    warp = detect_exponential_warp(_student_funnel(5), points)
    assert warp is not None
    np.testing.assert_allclose(warp.gamma, [0.0, 0.5, 0.5, 0.5, 0.5], rtol=0, atol=1e-6)
    for powers in ([7, 0, 0, 0, 0], [0, 20, 20, 20, 20], [-7, -20, 3, 10, 30], [20] * 5):
        scale = 2.0 ** np.array(powers)
        other = detect_exponential_warp(_student_funnel(5, scale=scale), points * scale)
        assert other is not None
        assert other.driver == 0
        np.testing.assert_array_equal(other.gamma, warp.gamma / scale[0])
        np.testing.assert_array_equal(other.shifts, warp.shifts * scale)


def test_detect_exponential_warp_finds_a_funnel_whatever_the_draws():
    # Probed at the mean of the draws alone, off the conditional modes, the funnel was missed
    # at 8 of 200 seeds in 2 dimensions, and the run then started in its neck.
    target = _student_funnel(2)
    for seed in range(100):
        points = np.random.default_rng(seed).standard_normal((8, 2))
        warp = detect_exponential_warp(target, points)
        assert warp is not None, seed
        assert warp.driver == 0, seed
        np.testing.assert_allclose(warp.gamma[1], 0.5, atol=1e-3)


def test_detect_exponential_warp_probes_every_coordinate():
    # A driver whose draws have a middling spread among 40 coordinates.
    points = np.random.default_rng(1).standard_normal((16, 40))
    points *= np.linspace(0.5, 1.5, 40) / points.std(axis=0)
    warp = detect_exponential_warp(_student_funnel(40, driver=20), points)
    assert warp is not None
    assert warp.driver == 20


def test_detect_exponential_warp_stays_inside_the_support():
    # The search for the conditional modes moves the driver toward the neck, here past the
    # edge of the support at v = -1.
    funnel = _student_funnel(4)
    target = Target(
        lambda x: np.where(x[:, 0] > -1, funnel.log_prob(x), -np.inf),
        lambda x: funnel.log_prob_and_grad(x)[1],
        vectorize=True,
    )
    points = np.random.default_rng(2).standard_normal((8, 4)) * [0.4, 1.0, 1.0, 1.0]
    warp = detect_exponential_warp(target, points)
    assert warp is not None
    assert warp.driver == 0


def test_detect_exponential_warp_finds_none_in_a_banana_or_a_logistic_regression():
    # Along a banana the curvature of x_0 is linear in x_1, and a logistic regression's
    # changes with every coordinate, both by less than a funnel's over the target's spread.
    def banana(x):
        r = x[:, 1] - x[:, 0] ** 2
        grad = np.column_stack([-x[:, 0] / 4 + 2 * x[:, 0] * r / 0.09, -r / 0.09])
        return -(x[:, 0] ** 2) / 8 - r**2 / 0.18, grad

    draws = np.random.default_rng(3)
    design = draws.standard_normal((10, 5))
    y = draws.random(10) < special.expit(design @ draws.standard_normal(5))

    def logistic(b):
        eta = b @ design.T
        log_prob = (y * eta - np.logaddexp(0, eta)).sum(axis=1) - (b**2).sum(axis=1) / 8
        return log_prob, (y - special.expit(eta)) @ design - b / 4

    for function, d in ((banana, 2), (logistic, 5)):
        target = _paired(function)
        for seed in range(100):
            points = np.random.default_rng(seed).standard_normal((2 * d + 4, d))
            assert detect_exponential_warp(target, points) is None, (function.__name__, seed)


def test_detect_polynomial_shear_recovers_2d_banana():
    example = examples.banana()
    target = Target(example.log_prob, grad=example.grad, vectorize=True)
    mode = np.array([1.0, 1.0])
    hess = np.array([[82.0, -40.0], [-40.0, 20.0]])
    warp = detect_polynomial_shear(target, mode, hess, np.linalg.inv(hess))
    assert warp is not None
    assert 1 in warp.coeffs
    assert 0 in warp.coeffs[1]
    np.testing.assert_allclose(warp.coeffs[1][0], (1.0, 2.0), atol=1e-5)
    np.testing.assert_allclose(warp.shifts, mode)


def test_detect_polynomial_shear_does_not_depend_on_the_units():
    # Powers of two scale float64 exactly. A ridge of 1e-12 in the fit and bounds on the
    # coefficients lost the shear with x_0 times 1000 or x_1 times 1e-6.
    example = examples.banana()
    hessian = np.array([[82.0, -40.0], [-40.0, 20.0]])
    cov = np.linalg.inv(hessian)
    target = Target(example.log_prob, grad=example.grad, vectorize=True)
    a, b = detect_polynomial_shear(target, np.ones(2), hessian, cov).coeffs[1][0]
    for powers in ([10, 0], [0, -20], [-13, 0], [20, 20]):
        scale = 2.0 ** np.array(powers)
        outer = np.outer(scale, scale)
        scaled = Target(
            lambda x, scale=scale: example.log_prob(x / scale),
            grad=lambda x, scale=scale: example.grad(x / scale) / scale,
            vectorize=True,
        )
        warp = detect_polynomial_shear(scaled, scale, hessian / outer, cov * outer)
        assert warp is not None
        assert warp.coeffs[1][0] == (a * scale[1] / scale[0] ** 2, b * scale[1] / scale[0])


@pytest.mark.parametrize("d", [2, 4])
def test_detect_polynomial_shear_refuses_a_funnels_neck(d):
    # At the mode of the funnel, v = -9 (d - 1) / 2, the score of v is quadratic in each x_j,
    # as a banana's, but so is the curvature of v; the shear gave a confidently wrong run.
    mode = np.zeros(d)
    mode[0] = -4.5 * (d - 1)
    hessian = np.diag(np.r_[1 / 9, np.full(d - 1, 1.2 * np.exp(-mode[0]))])
    target = _student_funnel(d)
    np.testing.assert_allclose(target.log_prob_and_grad(mode[None])[1], 0.0, atol=1e-12)
    assert detect_polynomial_shear(target, mode, hessian, np.linalg.inv(hessian)) is None


def test_detect_polynomial_shear_finds_narrow_driver_in_12d_and_20d_bananas():
    # d = 12 (<= 16, all axes probed) with driver 0 having the smallest SD (0.6 < 1.2).
    target12, mode12, hess12, cov12, child12 = _make_banana_nd(12, driver=0)
    warp12 = detect_polynomial_shear(target12, mode12, hess12, cov12)
    assert warp12 is not None
    assert child12 in warp12.coeffs
    assert 0 in warp12.coeffs[child12]
    np.testing.assert_allclose(warp12.coeffs[child12][0], (1.0, 0.0), atol=1e-5)

    # d = 20 (> 16, 6 smallest + 6 largest SD axes probed) with narrow driver at index 18.
    target20, mode20, hess20, cov20, child20 = _make_banana_nd(20, driver=18)
    warp20 = detect_polynomial_shear(target20, mode20, hess20, cov20)
    assert warp20 is not None
    assert child20 in warp20.coeffs
    assert 18 in warp20.coeffs[child20]
    np.testing.assert_allclose(warp20.coeffs[child20][18], (1.0, 0.0), atol=1e-5)


def test_detect_polynomial_shear_returns_none_on_gaussian():
    gauss = examples.gaussian(6, rho=0.8)
    target = Target(gauss.log_prob, grad=gauss.grad, vectorize=True)
    hess = np.linalg.inv(gauss.cov)
    assert detect_polynomial_shear(target, gauss.mean, hess, gauss.cov) is None


def test_detect_polynomial_shear_handles_multi_parent_dag_without_cycles():
    # x_2 curves quadratically with both x_0 and x_1, so x_2 receives two parents with no cycle.
    def log_prob(x):
        r = x[..., 2] - x[..., 0] ** 2 - x[..., 1] ** 2
        return -0.5 * (x[..., 0] ** 2 + x[..., 1] ** 2) - 10.0 * (r**2)

    def grad(x):
        r = x[..., 2] - x[..., 0] ** 2 - x[..., 1] ** 2
        g0 = -x[..., 0] + 40.0 * x[..., 0] * r
        g1 = -x[..., 1] + 40.0 * x[..., 1] * r
        g2 = -20.0 * r
        return np.stack([g0, g1, g2], axis=-1)

    target = Target(log_prob, grad=grad, vectorize=True)
    hess = np.diag([1.0, 1.0, 20.0])
    warp = detect_polynomial_shear(target, np.zeros(3), hess, np.linalg.inv(hess))
    assert warp is not None
    assert 2 in warp.coeffs
    assert set(warp.coeffs[2]) == {0, 1}
    assert "PolynomialShearWarp" in repr(warp)


def _scaled_funnel(precision, gammas, mean=0.0, sigma=3.0, slope=0.0):
    # v ~ N(0, sigma^2) and z | v ~ N(mean + slope v, D precision^-1 D) with
    # D = diag(exp(gammas * v)).
    precision = np.asarray(precision, dtype=np.float64)
    gammas = np.asarray(gammas, dtype=np.float64)

    def log_prob_and_grad(x):
        v, z = x[:, 0], x[:, 1:] - mean - slope * x[:, :1]
        scale = np.exp(-gammas * v[:, None])
        w = z * scale
        pw = w @ precision
        log_prob = -(v**2) / (2 * sigma**2) - 0.5 * np.sum(pw * w, axis=1) - gammas.sum() * v
        grad_v = -v / sigma**2 - gammas.sum() + np.sum(pw * (w * gammas + slope * scale), axis=1)
        return log_prob, np.column_stack([grad_v, -pw * scale])

    return _paired(log_prob_and_grad)


def test_detect_exponential_warp_reads_each_precision_of_a_correlated_funnel():
    # Probing all non-driver coordinates at once read row sums of the Hessian, which a
    # negative correlation cancels.
    target = _scaled_funnel([[1.0, -0.9], [-0.9, 1.0]], [0.5, 0.25])
    points = np.random.default_rng(0).standard_normal((64, 3)) * [3.0, 1.0, 1.0]
    warp = detect_exponential_warp(target, points)
    assert warp is not None
    assert warp.driver == 0
    np.testing.assert_allclose(warp.gamma, [0.0, 0.5, 0.25], atol=1e-3)


def test_detect_exponential_warp_honors_a_small_min_fraction():
    # Three of nine non-driver coordinates scale: a fraction of 1/3.
    gammas = np.zeros(9)
    gammas[:3] = 0.5
    target = _scaled_funnel(np.eye(9), gammas)
    points = np.random.default_rng(1).standard_normal((64, 10)) * np.r_[3.0, np.ones(9)]
    assert detect_exponential_warp(target, points, min_fraction=0.4) is None
    warp = detect_exponential_warp(target, points, min_fraction=0.3)
    assert warp is not None
    assert warp.driver == 0
    np.testing.assert_allclose(warp.gamma, np.r_[0.0, gammas], atol=1e-3)


@pytest.mark.parametrize("name", ["hessian", "cov"])
def test_detect_polynomial_shear_rejects_a_non_positive_diagonal(name):
    # The Hessian of log pi in place of its negative gave shear coefficients near 2e7.
    example = examples.banana()
    target = Target(example.log_prob, grad=example.grad, vectorize=True)
    hessian = np.array([[82.0, -40.0], [-40.0, 20.0]])
    matrices = {"hessian": hessian, "cov": np.linalg.inv(hessian)}
    matrices[name] = -matrices[name]
    with pytest.raises(ValueError, match=rf"{name} must have a positive diagonal"):
        detect_polynomial_shear(target, [1.0, 1.0], matrices["hessian"], matrices["cov"])
    # In one dimension too, where no shear is possible.
    one = {key: matrix[:1, :1] for key, matrix in matrices.items()}
    target_1d = Target(lambda x: -0.5 * x[:, 0] ** 2, lambda x: -x, vectorize=True)
    with pytest.raises(ValueError, match=rf"{name} must have a positive diagonal"):
        detect_polynomial_shear(target_1d, [1.0], one["hessian"], one["cov"])


def test_detect_polynomial_shear_keeps_at_most_two_parents_among_competing_edges():
    # x_3 curves with x_0, x_1 and x_2; x_0 and x_1 also curve with each other, so the
    # edges 0 -> 1 and 1 -> 0 compete and the cycle check drops one.
    def log_prob_and_grad(x):
        r = x[:, 3] - x[:, 0] ** 2 - x[:, 1] ** 2 - x[:, 2] ** 2
        a = x[:, 1] - x[:, 0] ** 2
        b = x[:, 0] - x[:, 1] ** 2
        log_prob = -0.5 * np.sum(x[:, :3] ** 2, axis=1) - 10 * r**2 - 5 * a**2 - 5 * b**2
        grad = -x.copy()
        grad[:, 3] = 0.0
        grad[:, 0] += 40 * x[:, 0] * r + 20 * x[:, 0] * a - 10 * b
        grad[:, 1] += 40 * x[:, 1] * r - 10 * a + 20 * x[:, 1] * b
        grad[:, 2] += 40 * x[:, 2] * r
        grad[:, 3] = -20 * r
        return log_prob, grad

    target = _paired(log_prob_and_grad)
    hessian = np.diag([21.0, 21.0, 1.0, 20.0])
    warp = detect_polynomial_shear(target, np.zeros(4), hessian, np.linalg.inv(hessian))
    assert warp is not None
    assert len(warp.coeffs[3]) == 2


@pytest.mark.parametrize("v0", [-50.0, -350.0])
def test_detect_polynomial_shear_ignores_overflowing_funnel_neck_gradients(v0):
    example = examples.funnel(3)
    target = Target(example.log_prob, grad=example.grad, vectorize=True)
    mode = np.array([v0, 0.01, 0.01])
    hess = np.eye(3)
    cov = np.diag([100.0, 1.0, 1.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warp = detect_polynomial_shear(target, mode, hess, cov)
    assert warp is None


def test_detect_polynomial_shear_returns_none_when_the_target_zeroes_a_probe_gradient():
    example = examples.banana()

    def grad(x):
        # Not finite below x_0 = 0, where the log-density stays finite: one probe is
        # zeroed, and fitting it as flat gave the shear (1.32, 1.73) for the exact (1, 2).
        g = example.grad(x)
        g[x[:, 0] < 0] = np.nan
        return g

    target = Target(example.log_prob, grad=grad, vectorize=True)
    hessian = np.array([[82.0, -40.0], [-40.0, 20.0]])
    assert detect_polynomial_shear(target, [1.0, 1.0], hessian, np.linalg.inv(hessian)) is None
    assert target.n_grad_zeroed == 1


# The Gaussian block warp and its detector.


def _exact_block_nodes(example, d, driver, v, block=None):
    # The modes, factors and log marginal at v of a target in d dimensions whose gradient
    # is linear in every coordinate but driver, in the order of block: its gradient at
    # x_R = 0 and at unit steps gives -H_RR and the mode to rounding, and
    # ell = log pi(m, v) - sum_i log L_ii.
    block = np.delete(np.arange(d), driver) if block is None else block
    x = np.zeros((len(v), d, d))
    x[:, :, driver] = v[:, None]
    x[:, 1:, block] += np.eye(d - 1)
    g = example.grad(x.reshape(-1, d)).reshape(len(v), d, d)[:, :, block]
    precision = -(g[:, 1:] - g[:, :1])
    factors = np.linalg.cholesky(0.5 * (precision + precision.transpose(0, 2, 1)))
    modes = np.linalg.solve(precision, g[:, 0, :, None])[:, :, 0]
    at = np.insert(modes, driver, v, axis=1)
    log_marginal = example.log_prob(at) - np.log(np.diagonal(factors, axis1=1, axis2=2)).sum(1)
    return modes, factors, log_marginal


def _normal_means_warp(block=None):
    # normal_means:10 (telescopic.testsuite), driver log tau, from exact node values,
    # from log tau = -8: below, the conditioning of -H_RR, tau^-2 > e^16, leaves rounding
    # of 1e-5 in the reference's slopes, which decides the sign of its end curvature and
    # so the kind of its left tail by platform. In the order of block, whose factors are
    # sparse when mu, coordinate 0, comes late.
    case = testsuite.load("normal_means", d=10)
    nodes = np.linspace(-8.0, 4.0, 241)
    fields = _exact_block_nodes(case, 10, 1, nodes, block)
    return case, GaussianBlockWarp(1, nodes, *fields, block)


def _funnel_block_warp(d):
    # Neal's funnel from exact node values: mode 0, factor e^(-v/2) I, log marginal
    # -v^2 / 18 (examples.funnel).
    v = np.linspace(-15.0, 15.0, 61)
    factors = np.exp(-v / 2)[:, None, None] * np.eye(d - 1)
    return GaussianBlockWarp(0, v, np.zeros((61, d - 1)), factors, -(v**2) / 18)


def _random_block_warp(block=None):
    # A warp on random node values: no target is behind them.
    rng = np.random.default_rng(80)
    v = np.linspace(-3.0, 3.0, 25)
    factors = np.tril(0.3 * rng.standard_normal((25, 3, 3)), -1)
    factors[:, np.arange(3), np.arange(3)] = np.exp(0.3 * rng.standard_normal((25, 3)))
    log_marginal = -0.5 * v**2 + 0.1 * rng.standard_normal(25)
    return GaussianBlockWarp(2, v, rng.standard_normal((25, 3)), factors, log_marginal, block)


def _probe_points(case, seed):
    # The draws at which the automatic mode probes the target under seed.
    target = Target(case.log_prob, grad=case.grad, vectorize=True)
    plan_root = namespace_seed(root_seed(seed), TUNING)
    return target, auto._starts(target, as_initial(case.starts["matched"]), plan_root)


@pytest.mark.parametrize("make", [lambda: _normal_means_warp()[1], _random_block_warp])
def test_gaussian_block_warp_is_exactly_invertible(make):
    warp = make()
    d = warp.ndim
    # 1000 draws of N(0, I), then u_D from 10 below the first knot to 10 above the last.
    u = np.random.default_rng(81).standard_normal((1081, d))
    u[1000:, warp.block] = 0.7
    u[1000:, warp.driver] = np.linspace(warp._u[0] - 10, warp._u[-1] + 10, 81)
    x = warp.u_to_x(u)
    finite = np.isfinite(x).all(axis=1)
    assert finite[:1000].all()
    assert finite.sum() >= 1070
    back = warp.x_to_u(x[finite])
    u = u[finite]
    np.testing.assert_allclose(back[:, warp.driver], u[:, warp.driver], rtol=0, atol=1e-13)
    # The block to the backward error of a triangular solve, r eps cond(L) |u_R|: cond(L)
    # grows without bound where the fields continue past the end nodes.
    r = d - 1
    cond = np.linalg.cond(warp._fields(x[finite, warp.driver])[4])
    bound = r * np.finfo(float).eps * cond * (1 + np.abs(u[:, warp.block]).max(axis=1))
    assert np.all(np.abs(back - u)[:, warp.block].max(axis=1) <= bound)


def test_gaussian_block_warp_jacobian_and_gradient_match_finite_differences():
    # normal_means' left tail is exponential and its right tail Gaussian, the funnel's
    # both Gaussian; points inside, on a knot and in both tails. On the knot, where the
    # score jumps, its driver component is checked against its one-sided limits instead.
    case, nm_warp = _normal_means_warp()
    funnel = examples.funnel(4)
    for example, warp in ((case, nm_warp), (funnel, _funnel_block_warp(4))):
        gaussian = [tail.c > 0 for tail in warp._tails]
        assert gaussian == ([True, True] if example is funnel else [False, True])
        d = warp.ndim
        u = np.random.default_rng(82).standard_normal((7, d))
        u[3:, warp.driver] = [warp._u[40], warp._u[0] - 0.5, warp._u[-1] + 0.7, 0.0]
        log_det = warp.log_det_jacobian(u)
        x = warp.u_to_x(u)
        grad_u = warp.grad_x_to_grad_u(x, example.grad(x))
        eps = 1e-6
        # x_R is linear in u_R and the pulled-back log density quadratic, so unit steps
        # there difference both exactly, without the cancellation of x_R = m + L^-T u_R
        # against small steps where L is large.
        unit_steps = np.where(np.arange(d) == warp.driver, eps, 1.0)
        for row in range(len(u)):
            u_row = u[row : row + 1]
            moves = np.diag(unit_steps)
            jacobian = (warp.u_to_x(u_row + moves) - warp.u_to_x(u_row - moves)).T / (
                2 * unit_steps
            )
            fd_log_det = np.linalg.slogdet(jacobian)[1]
            np.testing.assert_allclose(log_det[row], fd_log_det, rtol=1e-7, atol=1e-6)

            def log_pulled(points, warp=warp, example=example):
                return example.log_prob(warp.u_to_x(points)) + warp.log_det_jacobian(points)

            fd_grad = (log_pulled(u_row + moves) - log_pulled(u_row - moves)) / (2 * unit_steps)
            if row == 3:
                # On a knot, (log G')' jumps, so the score in u_D is one of its limits from
                # either side, which rounding of the knot can choose: the scores 1e-9 away.
                near = u_row + [[-1e-9], [1e-9]] * (np.arange(d) == warp.driver)
                x_near = warp.u_to_x(near)
                limits = warp.grad_x_to_grad_u(x_near, example.grad(x_near))[:, warp.driver]
                assert np.isclose(grad_u[row, warp.driver], limits, rtol=1e-7).any()
                fd_grad[warp.driver] = grad_u[row, warp.driver]
            scale = max(1.0, np.abs(fd_grad).max())
            np.testing.assert_allclose(grad_u[row], fd_grad, rtol=0, atol=1e-6 * scale)


@pytest.mark.parametrize("dense", [True, False])
def test_gaussian_block_warp_of_a_correlated_funnel_stays_exact_past_its_end_nodes(dense):
    # x_R | v ~ N(0, e^v S) has L_ij / L_ii constant and log L_ii linear in v, so the warp is
    # exact past its nodes too. With L_ij itself continued linearly, x_R / e^(v/2) grew to
    # about 1e35 at u_D = 20, where the target returned NaN. S^-1 is full or tridiagonal, whose
    # factor is stored whole or by its entries.
    r = 5
    inverse = np.linalg.inv(np.full((r, r), 0.9) + 0.1 * np.eye(r))
    if not dense:
        inverse = 2.0 * np.eye(r) - 0.9 * (np.eye(r, k=1) + np.eye(r, k=-1))
    v = np.linspace(-15.0, 15.0, 61)
    factors = np.exp(-v / 2)[:, None, None] * np.linalg.cholesky(inverse)
    warp = GaussianBlockWarp(0, v, np.zeros((61, r)), factors, -(v**2) / 18)
    assert warp._pattern.dense == dense

    def log_prob(x):
        whitened = x[:, 1:] * np.exp(-x[:, :1] / 2)
        square = np.einsum("ni,ij,nj->n", whitened, inverse, whitened)
        return -(x[:, 0] ** 2) / 18 - r * x[:, 0] / 2 - square / 2

    def grad(x):
        whitened = x[:, 1:] * np.exp(-x[:, :1] / 2)
        pull = whitened @ inverse
        g_driver = -x[:, 0] / 9 - r / 2 + (whitened * pull).sum(axis=1) / 2
        return np.column_stack([g_driver, -pull * np.exp(-x[:, :1] / 2)])

    u = np.random.default_rng(83).standard_normal((9, r + 1))
    u[:, 0] = [-40.0, -20.0, -9.0, -6.0, 0.0, 6.0, 9.0, 20.0, 40.0]
    target = Target(log_prob, grad=grad, vectorize=True)
    log_pulled, grad_u = _PullbackTarget(target, warp, cache=False).log_prob_and_grad(u)
    constant = -0.5 * np.linalg.slogdet(inverse)[1] + np.log(3.0)
    np.testing.assert_allclose(log_pulled + 0.5 * (u**2).sum(axis=1), constant, rtol=0, atol=1e-6)
    np.testing.assert_allclose(grad_u, -u, rtol=0, atol=1e-6 * np.abs(u).max())
    np.testing.assert_allclose(warp.x_to_u(warp.u_to_x(u)), u, rtol=0, atol=1e-10)


def test_gaussian_block_warp_inverts_a_bin_whose_knot_slopes_differ_by_1e13():
    # A grid that misses two narrow modes: the old root's subtraction canceled to NaN
    # at u_D = 1.3210829493020344. The round trip stays within its conditioning,
    # spacing(x) / G' + spacing(u).
    nodes = np.linspace(-1, 1, 28) * 5.626591081127403
    means = np.array([[-3.75971077], [3.0943409], [-2.38298724]])
    scales = np.array([[0.04286095], [0.04828816], [0.61709859]])
    weights = np.array([0.19047233, 0.30923533, 0.50029234])
    densities = np.exp(-0.5 * ((nodes - means) / scales) ** 2) / scales
    log_marginal = np.log(weights @ densities)
    warp = GaussianBlockWarp(0, nodes, np.zeros((28, 1)), np.ones((28, 1, 1)), log_marginal)
    u_driver = np.r_[np.linspace(warp._u[0], warp._u[-1], 100001), 1.3210829493020344]
    u = np.c_[u_driver, np.zeros_like(u_driver)]
    x = warp.u_to_x(u)
    resolution = np.spacing(np.abs(x[:, 0])) / np.exp(warp.log_det_jacobian(u))
    error = np.abs(warp.x_to_u(x)[:, 0] - u_driver)
    assert np.all(error <= 4 * (resolution + np.spacing(np.abs(u_driver))))


def test_gaussian_block_warp_fused_paths_equal_its_public_methods():
    case, warp = _normal_means_warp()
    u = np.random.default_rng(83).standard_normal((50, 10))
    u[0, 1] = warp._u[0] - 2.0
    u[1, 1] = warp._u[40]
    x, log_det, pull = warp._forward(u)
    grad_x = case.grad(x)
    np.testing.assert_array_equal(x, warp.u_to_x(u))
    np.testing.assert_array_equal(log_det, warp.log_det_jacobian(u))
    np.testing.assert_array_equal(pull(grad_x[5:], slice(5, None)), pull(grad_x)[5:])
    u_back, log_det_back, grad_u = warp._inverse(x, grad_x)
    np.testing.assert_array_equal(u_back, warp.x_to_u(x))
    np.testing.assert_array_equal(grad_u, warp.grad_x_to_grad_u(x, grad_x))
    # The two directions find the driver's map in their own bins: equal to rounding.
    np.testing.assert_allclose(log_det_back, log_det, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(grad_u, pull(grad_x), rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("block", [None, np.r_[2:10, 0], np.r_[2:9, 0, 9]])
def test_gaussian_block_warp_maps_each_row_independently_of_its_batch(block):
    # A coupled kernel needs a state's bits not to depend on the batch it is mapped in;
    # einsum summed a batch of one differently (#270). Dense factors, and sparse ones in
    # two and three levels.
    case, warp = _normal_means_warp(block)
    u = np.random.default_rng(91).standard_normal((16, 10))
    x = warp.u_to_x(u)
    grad_x = case.grad(x)
    grad_u = warp.grad_x_to_grad_u(x, grad_x)
    u_back = warp.x_to_u(x)
    for i in range(16):
        np.testing.assert_array_equal(warp.u_to_x(u[i : i + 1])[0], x[i])
        np.testing.assert_array_equal(warp.x_to_u(x[i : i + 1])[0], u_back[i])
        np.testing.assert_array_equal(
            warp.grad_x_to_grad_u(x[i : i + 1], grad_x[i : i + 1])[0], grad_u[i]
        )


def test_gaussian_block_warp_tail_is_no_heavier_than_gaussian():
    # A regression of the design's prototype on the funnel (#261): an exponential tail of
    # the driver mapped u_D = -108 to x_D = -2084, where the funnel's density is not
    # finite.
    warp = _funnel_block_warp(10)
    np.testing.assert_allclose([tail.c for tail in warp._tails], 1 / 9, atol=1e-3)
    u = np.zeros((2, 10))
    u[:, 0] = [-108.0, 108.0]
    np.testing.assert_allclose(warp.u_to_x(u)[:, 0], 3 * u[:, 0], rtol=1e-2)
    # The left tail of log tau in normal_means is exponential.
    assert _normal_means_warp()[1]._tails[0].c == 0.0


@pytest.mark.parametrize(("slope", "curvature"), [(84.0, 1.0), (85.0, 0.0)])
def test_gaussian_block_warp_tail_turns_exponential_past_100_standard_deviations(slope, curvature):
    # The right tail continues ell = l0 - b t - t^2 / 2 with b = 99 and 100.14: Gaussian
    # up to b / sqrt(c) = 100, exponential past it, and finite either way.
    v = np.linspace(-3.0, 3.0, 7)
    log_marginal = np.where(v < 0, -0.5 * v**2, -0.5 * v**2 - slope * v)
    warp = GaussianBlockWarp(**_block_arguments(log_marginal=log_marginal))
    assert warp._tails[1].c == curvature
    u = np.zeros((2, 3))
    u[:, 0] = warp._u[-1] + np.array([1.0, 5.0])
    x = warp.u_to_x(u)[:, 0]
    assert np.all(np.isfinite(x))
    assert np.all(np.diff(np.r_[v[-1], x]) > 0)


def test_gaussian_block_warp_is_exact_on_normal_means():
    case, warp = _normal_means_warp()
    target = Target(case.log_prob, grad=case.grad, vectorize=True)
    u = np.random.default_rng(84).standard_normal((2000, 10))
    residual = _PullbackTarget(target, warp, cache=False).log_prob(u) + 0.5 * np.sum(u**2, 1)
    assert np.ptp(residual) <= 1e-4
    # The exact quantiles of log tau, by Simpson's rule on 32,000 cells; below the grid
    # the marginal of log tau is e^v times a function of tau^2, so its mass there is
    # e^ell(v_0) to e^-24.
    fine = np.linspace(-12.0, 4.0, 32001)
    density = np.exp(_exact_block_nodes(case, 10, 1, fine)[2] - warp._log_marginal.max())
    cdf = np.concatenate([[0.0], integrate.cumulative_simpson(density, x=fine)]) + density[0]
    rising = np.diff(cdf, prepend=-1.0) > 0
    quantile = interpolate.CubicSpline(cdf[rising] / cdf[-1], fine[rising])
    grid = np.zeros((17, 10))
    grid[:, 1] = np.linspace(-4.0, 4.0, 17)
    np.testing.assert_allclose(
        warp.u_to_x(grid)[:, 1], quantile(special.ndtr(grid[:, 1])), rtol=0, atol=1e-5
    )


def test_gaussian_block_warp_with_a_sparse_factor_is_the_map_of_its_dense_factor():
    # normal_means:10 with its block in the order of an arrow whose hub, mu, is last: the
    # factors' entries between two thetas are zero. Filled with 1e-300, the same factors
    # take the dense path and must give the same map to rounding.
    _, sparse = _normal_means_warp(np.r_[2:10, 0])
    factors = sparse._factors
    filled = np.where(np.tri(9, dtype=bool) & (factors == 0), 1e-300, factors)
    dense = GaussianBlockWarp(
        1, sparse.nodes, sparse._modes, filled, sparse._log_marginal, sparse.block
    )
    assert len(_entries(sparse._factors)[0]) == 8
    assert dense._pattern.dense
    rng = np.random.default_rng(86)
    u = rng.standard_normal((50, 10)) * 3
    grad_x = rng.standard_normal((50, 10))
    x = sparse.u_to_x(u)
    np.testing.assert_allclose(x, dense.u_to_x(u), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(sparse.x_to_u(x), dense.x_to_u(x), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        sparse.log_det_jacobian(u), dense.log_det_jacobian(u), rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        sparse.grad_x_to_grad_u(x, grad_x),
        dense.grad_x_to_grad_u(x, grad_x),
        rtol=1e-12,
        atol=1e-12,
    )


def test_gaussian_block_warp_with_any_sparse_pattern_is_the_map_of_its_dense_factor():
    # Entries (2, 1), (3, 0), (4, 2) and (4, 3): sorted by column, not by row, with three
    # levels in each substitution and a column of two entries.
    rng = np.random.default_rng(88)
    v = np.linspace(-2.0, 2.0, 9)
    mask = np.eye(5, dtype=bool)
    mask[[2, 3, 4, 4], [1, 0, 2, 3]] = True
    factors = np.where(mask, 0.5 * rng.standard_normal((9, 5, 5)), 0.0)
    factors[:, np.arange(5), np.arange(5)] = np.exp(0.3 * rng.standard_normal((9, 5)))
    modes, ell = rng.standard_normal((9, 5)), -0.5 * v**2
    sparse = GaussianBlockWarp(0, v, modes, factors, ell)
    filled = np.where(np.tri(5, dtype=bool) & (factors == 0), 1e-300, factors)
    dense = GaussianBlockWarp(0, v, modes, filled, ell)
    assert not sparse._pattern.dense
    assert dense._pattern.dense
    u, grad_x = rng.standard_normal((2, 40, 6))
    x = sparse.u_to_x(u)
    np.testing.assert_allclose(x, dense.u_to_x(u), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sparse.x_to_u(x), dense.x_to_u(x), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        sparse.grad_x_to_grad_u(x, grad_x),
        dense.grad_x_to_grad_u(x, grad_x),
        rtol=1e-12,
        atol=1e-12,
    )


def test_gaussian_block_warp_pickles_its_nodes_and_rebuilds_the_same_map():
    warp = _random_block_warp(block=[3, 0, 1])
    copy = pickle.loads(pickle.dumps(warp))
    u = np.random.default_rng(85).standard_normal((20, 4))
    np.testing.assert_array_equal(copy.block, [3, 0, 1])
    np.testing.assert_array_equal(copy.u_to_x(u), warp.u_to_x(u))
    assert repr(copy) == repr(warp) == "GaussianBlockWarp(driver=2, ndim=4, nodes=25)"


# Two nodes 1e-300 apart at the median: the mass of the cell between them, 4e-301, cannot
# move the quantile, 0.5, whose float64 spacing is 1e-16.
_CRAMPED_NODES = np.array([-3.0, -2.0, -1.0, 0.0, 1e-300, 2.0, 3.0])


def _block_arguments(**changes):
    v = np.linspace(-3.0, 3.0, 7)
    arguments = {
        "driver": 0,
        "nodes": v,
        "modes": np.zeros((7, 2)),
        "factors": np.tile(np.eye(2), (7, 1, 1)),
        "log_marginal": -0.5 * v**2,
    }
    return {**arguments, **changes}


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"driver": 3}, r"driver must be in \[0, 3\)"),
        ({"driver": -1}, "driver must be at least 0"),
        ({"nodes": [0.0, 1.0, np.nan, 3, 4, 5, 6]}, "nodes must be finite"),
        ({"nodes": [0.0, 2.0, 1.0, 3, 4, 5, 6]}, "nodes must be at least 3 strictly increasing"),
        (
            {"nodes": [0.0, 1.0], "modes": np.zeros((2, 2)), "factors": np.ones((2, 2, 2))},
            "at least 3",
        ),
        ({"modes": np.zeros((6, 2))}, r"modes must have shape \(7, r\)"),
        ({"modes": np.full((7, 2), np.inf)}, "modes must be finite"),
        ({"factors": np.ones((7, 2, 3))}, r"factors must have shape \(7, 2, 2\)"),
        ({"factors": np.full((7, 2, 2), np.nan)}, "factors must be finite"),
        ({"factors": np.ones((7, 2, 2))}, "lower triangular"),
        ({"factors": np.zeros((7, 2, 2))}, r"positive diagonal, not factors\[0, 0, 0\] = 0.0"),
        ({"log_marginal": np.zeros(6)}, r"log_marginal must have shape \(7,\)"),
        ({"log_marginal": np.full(7, np.inf)}, "log_marginal must be finite"),
        ({"block": [1, 1]}, "block must be every coordinate other than driver 0 once"),
        ({"block": [0, 1]}, "block must be every coordinate other than driver 0 once"),
        ({"block": [2]}, "block must be every coordinate other than driver 0 once"),
        (
            {"log_marginal": np.linspace(0.0, 1.0, 7)},
            "must increase at the first node and decrease",
        ),
        (
            {
                "nodes": _CRAMPED_NODES,
                "log_marginal": -0.5 * _CRAMPED_NODES**2,
            },
            "between nodes 3 and 4 too little mass",
        ),
    ],
)
def test_gaussian_block_warp_rejects_invalid_inputs(changes, match):
    with pytest.raises(ValueError, match=match):
        GaussianBlockWarp(**_block_arguments(**changes))


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"driver": 1.5}, "driver must be an integer"),
        ({"nodes": "abc"}, "nodes must be real numbers"),
        ({"modes": [["a", "b"]] * 7}, "modes must be real numbers"),
        ({"factors": "abc"}, "factors must be real numbers"),
        ({"log_marginal": "abc"}, "log_marginal must be real numbers"),
        ({"block": [1.0, 2.0]}, "block must be integers"),
    ],
)
def test_gaussian_block_warp_rejects_inputs_of_the_wrong_type(changes, match):
    with pytest.raises(TypeError, match=match):
        GaussianBlockWarp(**_block_arguments(**changes))


def test_gaussian_block_warp_leaves_its_inputs_unmodified():
    arguments = _block_arguments()
    saved = {name: np.copy(value) for name, value in arguments.items()}
    warp = GaussianBlockWarp(**arguments)
    u = np.ones((3, 3))
    x = warp.u_to_x(u)
    x_saved = x.copy()
    grad_x = np.ones((3, 3))
    warp.grad_x_to_grad_u(x, grad_x)
    warp.x_to_u(x)
    for name, value in arguments.items():
        np.testing.assert_array_equal(value, saved[name])
    np.testing.assert_array_equal(u, 1.0)
    np.testing.assert_array_equal(x, x_saved)
    np.testing.assert_array_equal(grad_x, 1.0)


def test_detect_gaussian_block_warp_recovers_normal_means_and_the_funnel():
    # normal_means' precision of the block is an arrow whose hub is mu: minimum degree puts
    # mu second to last, so the factors hold 7 entries in mu's row and 1 in the last
    # theta's, with no fill; the funnel's is diagonal.
    for case, driver, entries in (
        (testsuite.load("normal_means", d=10), 1, 8),
        (testsuite.load("funnel", d=10), 0, 0),
    ):
        target, points = _probe_points(case, 0)
        saved = points.copy()
        warp = detect_gaussian_block_warp(target, points, rng=1)
        np.testing.assert_array_equal(points, saved)
        assert warp.driver == driver
        np.testing.assert_array_equal(np.sort(warp.block), np.delete(np.arange(10), driver))
        assert len(_entries(warp._factors)[0]) == entries
        # Where the exact factors are themselves accurate, tau^-2 below e^16, in the
        # warp's order of the block.
        keep = warp.nodes > -8.0
        v = warp.nodes[keep]
        modes, factors, _ = _exact_block_nodes(case, 10, driver, v, warp.block)
        error_m = np.einsum("nji,nj->ni", factors, warp._modes[keep] - modes)
        whitened = np.linalg.solve(factors, warp._factors[keep]) - np.eye(9)
        assert np.abs(error_m).max() <= 1e-6
        assert np.abs(whitened).max() <= 1e-6


def test_minimum_degree_orders_an_arrow_without_fill():
    # Eliminating the hub first would join all its neighbors; the leaves first add nothing.
    graph = np.zeros((5, 5), dtype=bool)
    graph[0, 1:] = graph[1:, 0] = True
    order, filled = _minimum_degree(graph)
    np.testing.assert_array_equal(order, [1, 2, 3, 0, 4])
    np.testing.assert_array_equal(filled, (graph | np.eye(5, dtype=bool))[np.ix_(order, order)])


def _correlated(scale):
    # x_R | v Gaussian at 0 with precision scale * [[1, v / 6], [v / 6, 1]]: correlation 0
    # at v = 0 and 0.5 at v = 3.
    def log_prob(x):
        v, a, b = x[:, 0], x[:, 1], x[:, 2]
        return -0.5 * scale * (a * a + v / 3 * a * b + b * b)

    def grad(x):
        v, a, b = x[:, 0], x[:, 1], x[:, 2]
        return scale * np.stack([-a * b / 6, -(a + v / 6 * b), -(b + v / 6 * a)], axis=1)

    return Target(log_prob, grad=grad, vectorize=True)


@pytest.mark.parametrize("scale", [1.0, 1e-6])
def test_block_grid_refuses_a_node_whose_factor_leaves_its_pattern(scale):
    # The diagonal pattern holds at v = 0, and at v = 3 the entry outside it is 0.5
    # whitened, 5e-4 unwhitened at the scale 1e-6: the check is in whitened units.
    grid = _BlockGrid(_correlated(scale), np.array([1, 2]), 0, 1.0)
    grid.pattern = np.eye(2, dtype=bool)
    parent = np.tile(np.sqrt(scale) * np.eye(2), (2, 1, 1))
    _, chol, _, ok, _ = grid._nodes(np.array([0.0, 3.0]), np.zeros((2, 2)), parent)
    np.testing.assert_array_equal(ok, [True, False])
    np.testing.assert_array_equal(chol[:, 1, 0], 0.0)
    assert grid.departed


def test_block_grid_keeps_the_increasing_order_when_the_sparse_start_fails(monkeypatch):
    # A diagonal pattern forced on start nodes up to v = 3, where the correlation is 0.5.
    monkeypatch.setattr(
        warps._block_detect,
        "_sparse_order",
        lambda chol: (np.array([1, 0]), np.eye(2, dtype=bool)),
    )
    grid = _BlockGrid(_correlated(1.0), np.array([1, 2]), 0, 1.0)
    points = np.zeros((5, 3))
    points[:, 0] = np.linspace(0.0, 3.0, 5)
    assert grid.start(points, np.ones(2), sparse=True) == ""
    np.testing.assert_array_equal(grid.block, [1, 2])
    assert grid.pattern is None
    assert not grid.departed
    assert np.count_nonzero(grid.chol[:, 1, 0]) > 0


def test_block_grid_refines_each_cell_once_where_the_fields_are_cubic():
    # L(v) = [[1, 0], [v, 1]], m = 0 and ell = -v^2 / 2 are cubic in v, so the splines of
    # the start nodes predict every midpoint, and no cell is split twice.
    def log_prob(x):
        v, a, b = x[:, 0], x[:, 1], x[:, 2]
        return -0.5 * v * v - 0.5 * (a * a + 2 * v * a * b + (1 + v * v) * b * b)

    def grad(x):
        v, a, b = x[:, 0], x[:, 1], x[:, 2]
        return np.stack([-v - a * b - v * b * b, -(a + v * b), -(v * a + (1 + v * v) * b)], 1)

    grid = _BlockGrid(Target(log_prob, grad=grad, vectorize=True), np.array([1, 2]), 0, 1.0)
    points = np.zeros((5, 3))
    points[:, 0] = np.linspace(-4.0, 4.0, 5)
    assert grid.start(points, np.ones(2), sparse=True) == ""
    before = len(grid.v)
    grid.refine()
    assert len(grid.v) == 2 * before - 1


def test_minimum_degree_fills_a_cycle():
    # Eliminating vertex 0 of the 4-cycle 0-1-2-3-0 joins 1 and 3.
    graph = np.zeros((4, 4), dtype=bool)
    for i in range(4):
        graph[i, (i + 1) % 4] = graph[(i + 1) % 4, i] = True
    order, filled = _minimum_degree(graph)
    np.testing.assert_array_equal(order, [0, 1, 2, 3])
    expected = graph | np.eye(4, dtype=bool)
    expected[1, 3] = expected[3, 1] = True
    np.testing.assert_array_equal(filled, expected)


def test_sparse_order_covers_the_factor_of_a_cycle():
    precision = 2.0 * np.eye(4)
    for i in range(4):
        precision[i, (i + 1) % 4] = precision[(i + 1) % 4, i] = 0.5
    order, pattern = _sparse_order(np.linalg.cholesky(precision)[None])
    factor = np.linalg.cholesky(precision[np.ix_(order, order)])
    assert np.all(pattern[factor != 0])


def test_sparse_order_keeps_a_correlation_above_the_accuracy_tolerance():
    # A correlation of 1e-4 between coordinates 0 and 1 of three is an entry of the pattern.
    precision = np.eye(3)
    precision[0, 1] = precision[1, 0] = 1e-4
    order, pattern = _sparse_order(np.linalg.cholesky(precision)[None])
    i, j = sorted(np.argsort(order)[:2], reverse=True)
    assert pattern[i, j]
    assert pattern.sum() == 4


def test_detect_gaussian_block_warp_grows_dense_factors_where_the_start_pattern_fails():
    # x_0 ~ N(0, 4) and x_R | x_0 Gaussian at 0 with precision (2 + tanh v) I + rho(v) J,
    # J = 1 1^T - I, r = 5: diagonal over the points' range, rho(v) = 0.6 expit(5 (v - 9))
    # equicorrelated past v = 8. The grid must leave the diagonal pattern and fit there.
    r, ones = 5, np.ones((5, 5)) - np.eye(5)

    def precision(v):
        rho = 0.6 * special.expit(5 * (v - 9))
        q = (2 + np.tanh(v))[:, None, None] * np.eye(r) + rho[:, None, None] * ones
        dq = (1 / np.cosh(v) ** 2)[:, None, None] * np.eye(r) + (5 * rho * (1 - rho / 0.6))[
            :, None, None
        ] * ones
        return q, dq

    def log_prob(x):
        v, z = x[:, 0], x[:, 1:]
        q = precision(v)[0]
        quad = np.einsum("ni,nij,nj->n", z, q, z)
        return -(v**2) / 8 - 0.5 * quad + 0.5 * np.linalg.slogdet(q)[1]

    def grad(x):
        v, z = x[:, 0], x[:, 1:]
        q, dq = precision(v)
        out = np.empty_like(x)
        out[:, 1:] = -np.einsum("nij,nj->ni", q, z)
        out[:, 0] = (
            -v / 4
            - 0.5 * np.einsum("ni,nij,nj->n", z, dq, z)
            + 0.5 * np.einsum("nii->n", np.linalg.solve(q, dq))
        )
        return out

    rng = np.random.default_rng(0)
    v = 2.0 * rng.standard_normal(400)
    factors = np.linalg.cholesky(precision(v)[0])
    z = np.linalg.solve(factors.transpose(0, 2, 1), rng.standard_normal((400, r, 1)))[:, :, 0]
    target = Target(log_prob, grad=grad, vectorize=True)
    warp = detect_gaussian_block_warp(target, np.column_stack([v, z]), rng=1)
    assert warp is not None
    assert warp.nodes[-1] > 10.0
    exact = np.linalg.cholesky(precision(warp.nodes)[0][:, warp.block - 1][:, :, warp.block - 1])
    whitened = np.linalg.solve(exact, warp._factors) - np.eye(r)
    assert np.abs(whitened).max() <= 1e-6


def _student_t(x):
    return -3.0 * np.sum(np.log1p(x**2 / 5), axis=-1)


def _student_t_grad(x):
    return -6.0 * x / (5 + x**2)


def _logistic():
    case = testsuite.load("logistic", d=6)
    return case.log_prob, case.grad, 6


@pytest.mark.parametrize(
    ("make", "reason"),
    [
        (
            lambda: (examples.banana().log_prob, examples.banana().grad, 2),
            "no coordinate changes the curvature",
        ),
        (
            lambda: (examples.gaussian(4).log_prob, examples.gaussian(4).grad, 4),
            "no coordinate changes the curvature",
        ),
        (lambda: (_student_t, _student_t_grad, 3), "no coordinate enters quadratically"),
        (_logistic, "no coordinate enters quadratically"),
    ],
)
def test_detect_gaussian_block_warp_finds_nothing_where_no_block_is_gaussian(make, reason):
    log_prob, grad, d = make()
    target = Target(log_prob, grad=grad, vectorize=True)
    points = np.random.default_rng(86).standard_normal((16, d))
    warp, found, _ = warps._detect_gaussian_block(target, points, np.random.default_rng(0))
    assert warp is None
    assert reason in found, found
    # Without a block, only the quadratic test and the screen: no (d + 1)^2 Hessian test.
    assert target.n_grad <= 16 * (2 * d + 1) + 2 * (d + 1)


def test_detect_gaussian_block_warp_leaves_a_nearly_quadratic_coordinate_out_of_the_block():
    # A funnel whose last coordinate has a quartic term of 1e-3: it is not in the block,
    # and outside it beside the driver.
    funnel = examples.funnel(3)

    def grad(x):
        g = funnel.grad(x)
        g[..., 2] -= 4e-3 * x[..., 2] ** 3
        return g

    target = Target(
        lambda x: funnel.log_prob(x) - 1e-3 * x[..., 2] ** 4, grad=grad, vectorize=True
    )
    points = np.random.default_rng(86).standard_normal((16, 3))
    warp, reason, _ = warps._detect_gaussian_block(target, points, np.random.default_rng(0))
    assert warp is None
    assert "1 coordinates outside the block that are not drivers" in reason, reason


def test_detect_gaussian_block_warp_takes_the_driver_out_of_a_block_of_every_coordinate():
    # Both coordinates enter quadratically, and each changes the other's curvature: one
    # leaves the block as the driver, and the target in u is the standard Gaussian.
    def log_prob(x):
        return -0.5 * x[..., 0] ** 2 - 0.5 * x[..., 1] ** 2 * (1 + x[..., 0] ** 2)

    def grad(x):
        return np.stack([-x[..., 0] * (1 + x[..., 1] ** 2), -x[..., 1] * (1 + x[..., 0] ** 2)], -1)

    target = Target(log_prob, grad=grad, vectorize=True)
    points = np.random.default_rng(88).standard_normal((16, 2))
    warp, reason, _ = warps._detect_gaussian_block(target, points, np.random.default_rng(0))
    assert warp is not None, reason
    u = np.random.default_rng(89).standard_normal((200, 2))
    residual = log_prob(warp.u_to_x(u)) + warp.log_det_jacobian(u) + 0.5 * np.sum(u**2, axis=1)
    assert np.ptp(residual) <= 1e-2


def test_detect_gaussian_block_warp_refuses_a_driver_whose_spread_float64_cannot_resolve():
    # At 1e16 the floats are 2 apart, too coarse for the grid of a driver of spread 3,
    # whose midpoints would round onto their cells' ends.
    funnel = examples.funnel(3)
    shift = np.array([1e16, 0.0, 0.0])
    target = Target(
        lambda x: funnel.log_prob(x - shift), grad=lambda x: funnel.grad(x - shift), vectorize=True
    )
    points = np.random.default_rng(90).standard_normal((16, 3)) * [3.0, 1.0, 1.0] + shift
    warp, reason, _ = warps._detect_gaussian_block(target, points, np.random.default_rng(0))
    assert warp is None
    assert "too small for its values in float64" in reason, reason


def test_detect_gaussian_block_warp_never_probes_from_a_node_too_narrow_to_invert():
    # A Student-t(3) prior on the funnel's v: the grid grows to |v| ~ 1400, where L
    # underflows and its inverse is not finite. Probing from it evaluated the target at
    # NaN, which raised.
    funnel = examples.funnel(4)

    def log_prob(x):
        v = x[..., 0]
        return funnel.log_prob(x) + v**2 / 18 - 2 * np.log1p(v**2 / 27)

    def grad(x):
        g = funnel.grad(x)
        g[..., 0] += x[..., 0] / 9 - 4 * x[..., 0] / (27 + x[..., 0] ** 2)
        return g

    target = Target(log_prob, grad=grad, vectorize=True)
    points = np.random.default_rng(0).standard_normal((16, 4)) * 3
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        warps._detect_gaussian_block(target, points, np.random.default_rng(0))


def _heavy_left_tail(power):
    # The normal means model with tau^-power times its prior on tau, and 16 draws of its start.
    case = testsuite.load("normal_means", d=10)
    tilt = power * (np.arange(10) == 1)
    target = Target(
        lambda x: case.log_prob(x) - x @ tilt, grad=lambda x: case.grad(x) - tilt, vectorize=True
    )
    draws = np.random.default_rng(87)
    return target, np.array([case.starts["matched"].rvs(random_state=draws) for _ in range(16)])


def test_detect_gaussian_block_warp_refuses_mass_past_a_grid_end_it_cannot_check():
    # A prior on tau of tau^-0.9 times a half-normal: below log tau = -21 the block is no
    # longer Gaussian to working precision, yet 4% to 8% of the mass lies there, which
    # the extrapolated warp walled off in every run (#270).
    target, points = _heavy_left_tail(0.9)
    with pytest.warns(ConvergenceWarning, match="covered in at most 10% of runs"):
        warp, reason, marginal = warps._detect_gaussian_block(
            target, points, np.random.default_rng(0)
        )
    assert warp is None
    assert "of the driver's mass lies beyond the grid's refined cells" in reason, reason
    # The accuracy rule ended this side where the block's spread is about 1e6 float64
    # spacings of its values, past which the detector cannot check it (#274).
    assert "cannot check the block's fields" in reason, reason
    # The run's reference comes from the grid, whose exponential left tail holds the mass
    # past it to 0.002, where the warp's Gaussian tail was off by up to 0.064 (#283). The
    # exact marginal of log tau collapses the mean and the effects, which are Gaussian.
    driver, q, p = marginal
    assert driver == 1
    np.testing.assert_array_equal(p, [0.25, 0.5])
    sigma2 = np.linspace(0.7, 2.0, 8) ** 2
    y = 1 + np.sqrt(4 + sigma2) * np.random.default_rng(_normal_means.DATA_SEED).standard_normal(8)
    v = np.linspace(-500.0, 6.0, 500001)
    precision = 1 / (np.exp(2 * v)[:, None] + sigma2)
    mean_variance = 1 / (1 / _normal_means.MEAN_SCALE**2 + precision.sum(1))
    shift = mean_variance * (precision * y).sum(1)
    log_marginal = (
        0.5 * np.log(precision).sum(1)
        + 0.5 * np.log(mean_variance)
        - 0.5 * (y**2 * precision).sum(1)
        + 0.5 * shift**2 / mean_variance
        + 0.1 * v
        - 0.5 * np.exp(2 * v) / _normal_means.GROUP_SCALE**2
    )
    cdf = integrate.cumulative_trapezoid(np.exp(log_marginal - log_marginal.max()), v, initial=0)
    np.testing.assert_allclose(np.interp(q, v, cdf / cdf[-1]), p, atol=2e-3)


def test_detect_gaussian_block_warp_refuses_a_mass_of_one_in_10000_past_its_grid():
    # The same with tau^-0.6: the mass below the end of the grid is far below 0.1%.
    target, points = _heavy_left_tail(0.6)
    with pytest.warns(ConvergenceWarning, match="of the driver's mass lies beyond") as caught:
        assert detect_gaussian_block_warp(target, points, rng=0) is None
    mass = float(re.search(r"(\S+) of the driver's mass", str(caught[0].message))[1])
    assert 1e-6 < mass < 1e-3


@pytest.mark.parametrize(
    ("ell", "quantiles"),
    [
        # Laplace, e^-|v|: P(v < q) = e^q / 2 below 0.
        (lambda v: -np.abs(v), np.log([0.1, 0.5, 1.0])),
        # Flat on [-1, 1], falling with slope 1 outside, of mass 4: e^(q + 1) / 4 below -1.
        (lambda v: -np.maximum(np.abs(v) - 1, 0), [np.log(0.2) - 1, -1.0, 0.0]),
    ],
)
def test_the_grid_marginal_is_exact_on_a_piecewise_linear_log_density(ell, quantiles):
    # Its log-linear cells and exponential tails hold such a density exactly, here past
    # both ends of nodes on [-3, 3], and in a cell of zero slope.
    v = np.linspace(-3.0, 3.0, 13)
    grid = types.SimpleNamespace(v=v, ell=ell(v), driver=3)
    driver, q, p = warps._grid_marginal(grid, np.array([0, 12]))
    assert driver == 3
    np.testing.assert_array_equal(p, [0.05, 0.25, 0.5])
    np.testing.assert_allclose(q, quantiles, rtol=0, atol=1e-12)
    # A quantile outside the refined cells is left out, and none inside gives None.
    np.testing.assert_array_equal(warps._grid_marginal(grid, np.array([5, 12]))[2], [0.5])
    assert warps._grid_marginal(grid, np.array([9, 12])) is None


def test_the_grid_marginal_needs_end_cells_that_fall_outward():
    v = np.linspace(-2.0, 2.0, 9)
    grid = types.SimpleNamespace(v=v, ell=-np.abs(v - 2), driver=0)
    assert warps._grid_marginal(grid, np.array([0, 8])) is None


def test_detect_gaussian_block_warp_blames_no_rounding_where_a_support_boundary_ends_its_grid():
    # A scale s > 0 whose density is positive at 0: the accuracy rule ends the grid at the
    # boundary, where the block's spread is about 1e13 float64 spacings (#282's review).
    cov = 0.5 * np.eye(3) + 0.5
    precision = np.linalg.inv(cov)

    def log_prob(x):
        s, z = x[..., 0], x[..., 1:] - 1
        with np.errstate(divide="ignore", invalid="ignore"):
            quadratic = np.einsum("...i,ij,...j->...", z, precision, z) / s**2
            out = -0.5 * (s - 1.5) ** 2 - 0.5 * quadratic - 3 * np.log(s)
        return np.where(s > 0, out, -np.inf)

    def grad(x):
        s, z = x[..., 0], x[..., 1:] - 1
        with np.errstate(divide="ignore", invalid="ignore"):
            pz = z @ precision
            g_s = -(s - 1.5) + np.sum(z * pz, axis=-1) / s**3 - 3 / s
            g = np.concatenate([g_s[..., None], -pz / s[..., None] ** 2], axis=-1)
        return np.where((s > 0)[..., None], g, 0.0)

    target = Target(log_prob, grad=grad, vectorize=True)
    draws = np.random.default_rng(0)
    s = np.abs(1.5 + draws.standard_normal(16))
    points = np.column_stack([s, 1 + s[:, None] * draws.multivariate_normal(np.zeros(3), cov, 16)])
    with pytest.warns(ConvergenceWarning, match="no Gaussian block warp"):
        warp, reason, marginal = warps._detect_gaussian_block(
            target, points, np.random.default_rng(0)
        )
    assert warp is None
    assert "of the driver's mass lies beyond the grid's refined cells" in reason, reason
    assert "float64 spacings" not in reason, reason
    # The reason names the edge at 0 instead, and there is no reference marginal: the grid's,
    # continued past the edge, told 18 of 20 correct runs that they missed the driver's tail.
    assert "the support ends there, between x_D = " in reason, reason
    assert "lower= or upper=" in reason, reason
    assert marginal is None


def test_detect_gaussian_block_warp_extends_a_slow_tail_without_a_fixed_limit():
    # The design's prototype, with a fixed limit of the grid, gave up on this case (#261).
    case = testsuite.load("normal_means", d=32)
    target, points = _probe_points(case, np.random.SeedSequence([20261101, 11]))
    warp, reason, _ = warps._detect_gaussian_block(target, points, np.random.default_rng(0))
    assert warp is not None, reason
    assert "30 nats below the maximum" in reason
    assert warp._u[0] < -6.5


def test_detect_gaussian_block_warp_rejects_a_spike():
    # x_R | v ~ N(0, e^-v I), and the marginal of v is N(0, 1) with a bump of height e^-20
    # at v = -12, past the grid's end 30 nats down, where the warp's Gaussian tail of the
    # driver puts e^-72.
    def parts(x):
        v = x[:, 0]
        logs = np.stack([-0.5 * v**2, -20.0 - 2 * (v + 12) ** 2])
        share = np.exp(logs - np.logaddexp(*logs))
        with np.errstate(divide="ignore"):
            energy = np.exp(v + np.log(0.5 * np.sum(x[:, 1:] ** 2, axis=1)))
        return np.logaddexp(*logs), -share[0] * v - share[1] * 4 * (v + 12), energy

    def log_prob(x):
        log_marginal, _, energy = parts(x)
        return log_marginal + x[:, 0] - energy

    def grad(x):
        _, slope, energy = parts(x)
        g = -np.exp(x[:, :1]) * x
        g[:, 0] = slope + 1 - energy
        return g

    target = Target(log_prob, grad=grad, vectorize=True)
    points = np.random.default_rng(87).standard_normal((16, 3))
    warp, reason, marginal = warps._detect_gaussian_block(target, points, np.random.default_rng(0))
    assert warp is None
    assert reason.startswith("a spike of +"), reason
    assert "at the left end" in reason, reason
    # A grid refused for a spike, past the refined cells, still gives the run the warp's
    # marginal of v, N(0, 1) there.
    driver, q, p = marginal
    assert driver == 0
    np.testing.assert_array_equal(p, [0.05, 0.25, 0.5])
    np.testing.assert_allclose(special.ndtr(q), p, atol=1e-6)


def _funnel_block(mean, scale, correlation, sigma):
    # v ~ N(0, sigma^2) and x_R | v ~ N(mean, e^v S), S of these scales and correlation.
    mean, scale = np.asarray(mean), np.asarray(scale)
    r = len(mean)
    cov = np.outer(scale, scale) * ((1 - correlation) * np.eye(r) + correlation)
    draws = np.random.default_rng(0)
    points = np.column_stack(
        [sigma * draws.standard_normal(16), mean + 9 * scale * draws.standard_normal((16, r))]
    )
    return _scaled_funnel(np.linalg.inv(cov), np.full(r, 0.5), mean, sigma), points


def _record_grids(monkeypatch):
    # The grids that the detector grows from here on.
    grids = []
    grow = warps._grow

    def recorded(grid, *args):
        grids.append(grid)
        return grow(grid, *args)

    monkeypatch.setattr(warps._block_detect, "_grow", recorded)
    return grids


@pytest.mark.parametrize(
    ("mean", "correlation"),
    [
        # Points down to v = -46, where log pi at their mean is about -1e21 (#284).
        (1.0, 0.5),
        # A separable block, whose A stays symmetric however its values round (#274).
        (100.0, 0.0),
    ],
)
def test_detect_gaussian_block_warp_ends_its_grid_where_float64_stops_resolving_the_block(
    mean, correlation, monkeypatch
):
    target, points = _funnel_block(np.full(3, mean), np.ones(3), correlation, 20.0)
    grids = _record_grids(monkeypatch)
    with pytest.warns(ConvergenceWarning, match="no Gaussian block warp of coordinate 0"):
        warp, reason, _ = warps._detect_gaussian_block(target, points, np.random.default_rng(0))
    assert warp is None
    assert "of the driver's mass lies beyond the grid's refined cells on the left" in reason, (
        reason
    )
    assert "cannot check the block's fields" in reason, reason
    assert warps._rounding(grids[-1].m, grids[-1].chol).max() <= 1e-2
    # The log marginal of every node it kept is -v^2 / (2 sigma^2) up to a constant.
    assert np.ptp(grids[-1].ell + grids[-1].v ** 2 / (2 * 20.0**2)) <= 1e-2


@pytest.mark.parametrize(("slope", "sigma"), [(3.0, 3.0), (0.1, 8.0)])
def test_detect_gaussian_block_warp_computes_each_node_from_its_own_mode(
    slope, sigma, monkeypatch
):
    # The mode of x_R | v ~ N(slope v, e^v I) moves by many standard deviations from one
    # node to the next, which left a rounding error of 400 nats in the log marginal (#284).
    # In the second case the rounding of the probes' steps, and not of the gradients,
    # makes that error.
    grids = _record_grids(monkeypatch)
    target = _scaled_funnel(np.eye(3), np.full(3, 0.5), sigma=sigma, slope=slope)
    points = np.random.default_rng(0).standard_normal((16, 4))
    warp, reason, _ = warps._detect_gaussian_block(target, points, np.random.default_rng(0))
    assert warp is not None, reason
    assert np.ptp(grids[-1].ell + grids[-1].v ** 2 / (2 * sigma**2)) <= 1e-2


def test_detect_gaussian_block_warp_names_float64_where_one_step_shrinks_the_block_past_it():
    # x_R | v ~ N(1, e^(4 v) I): a step of the grid shrinks the block by e^30 or so, from
    # well resolved to not at all.
    target = _scaled_funnel(np.eye(3), np.full(3, 2.0), mean=1.0, sigma=30.0)
    points = np.random.default_rng(0).standard_normal((16, 4)) * [30.0, 1.0, 1.0, 1.0]
    with pytest.warns(ConvergenceWarning, match="float64 spacings"):
        assert detect_gaussian_block_warp(target, points, rng=0) is None


def test_detect_gaussian_block_warp_warns_when_float64_ends_a_grid_that_still_rises():
    # v ~ N(-60, 25) from points at v = -10: the grid ends at v = -47, short of the mode.
    base, points = _funnel_block(np.ones(2), np.ones(2), 0.5, 5.0)

    def log_prob(x):
        return base.log_prob(x) - (x[:, 0] + 60) ** 2 / 50 + x[:, 0] ** 2 / 50

    def grad(x):
        g = base.log_prob_and_grad(x)[1]
        g[:, 0] -= 60 / 25
        return g

    points[:, 0] = points[:, 0] / 5 - 10
    target = Target(log_prob, grad=grad, vectorize=True)
    with pytest.warns(ConvergenceWarning, match="end slope on the left points outward; the grid"):
        assert detect_gaussian_block_warp(target, points, rng=0) is None


def _mixture_block(weights, means, sds):
    # v from a mixture of normals and x_R | v ~ N(0, e^(v / 3) I), of 2 coordinates.
    weights, means, sds = (np.asarray(a, dtype=np.float64) for a in (weights, means, sds))

    def parts(v):
        return np.log(weights / sds) - 0.5 * ((v[:, None] - means) / sds) ** 2

    def log_prob(x):
        energy = 0.5 * np.exp(-x[:, 0] / 3) * np.sum(x[:, 1:] ** 2, axis=1)
        return special.logsumexp(parts(x[:, 0]), axis=1) - x[:, 0] / 3 - energy

    def grad(x):
        v, pull = x[:, 0], np.exp(-x[:, :1] / 3) * x[:, 1:]
        share = special.softmax(parts(v), axis=1)
        g_v = np.sum(share * (means - v[:, None]) / sds**2, axis=1) - 1 / 3
        return np.column_stack([g_v + np.sum(x[:, 1:] * pull, axis=1) / 6, -pull])

    return Target(log_prob, grad=grad, vectorize=True)


def _mixture_points(center, width, n=16):
    draws = np.random.default_rng(0)
    v = center + width * draws.standard_normal(n)
    return np.column_stack([v, np.exp(v / 6)[:, None] * draws.standard_normal((n, 2))])


@pytest.mark.parametrize("seed", [3, 9, 20, 28])
def test_detect_gaussian_block_warp_accepts_the_centered_eight_schools_from_a_wide_start(seed):
    # The effects and their mean are exactly Gaussian given log tau. From draws 3 times as wide
    # as the posterior, seeds 3 and 9 were refused for a spike of 1 to 2 nats where the
    # density is e^-100, in a right tail that the nodes past the grid's end show, and seeds
    # 20 and 28 for one first node at a small tau whose probes, scaled for the points, lose
    # the block to rounding.
    y = np.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0])
    sigma = np.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0])

    def log_prob_and_grad(x):
        theta, mu, log_tau = x[:, :8], x[:, 8:9], x[:, 9:]
        tau2 = np.exp(2 * log_tau)
        r = theta - mu
        square = np.sum(r**2, axis=1, keepdims=True) / tau2
        log_prob = -0.5 * (((y - theta) / sigma) ** 2).sum(axis=1, keepdims=True) - square / 2
        log_prob += -7 * log_tau - mu**2 / 50 - np.log1p(tau2 / 25)
        g_theta = (y - theta) / sigma**2 - r / tau2
        g_mu = r.sum(axis=1, keepdims=True) / tau2 - mu / 25
        return log_prob[:, 0], np.hstack([g_theta, g_mu, square - 7 - 2 * tau2 / (25 + tau2)])

    target = _paired(log_prob_and_grad)
    rng = np.random.default_rng(seed)
    center = np.r_[np.full(9, 4.4), 0.8]
    width = 3 * np.r_[np.full(8, 5.2), 3.3, 1.2]
    points = center + width * rng.standard_normal((16, 10))
    warp, reason, _ = warps._detect_gaussian_block(target, points, rng)
    assert warp is not None, reason


@pytest.mark.parametrize(
    ("weights", "means", "sds", "width"),
    [
        # Half of the mass past the last probe, which sees its flank alone: a density
        # there of e^-57, and a probe before it where that mode adds nothing.
        ([0.5, 0.5], [0.0, 21.5], [1.0, 1.0], 1.0),
        # A mode narrower than the probes' spacing, seen by its flank at one of them.
        ([0.6, 0.4], [0.0, 9.4], [1.0, 0.05], 1.0),
        # A mode seen 3 standard deviations past the first nodes, which reach v = 13, and
        # not past the grid's end at v = 10.
        ([0.99, 0.01], [0.0, 21.0], [1.0, 0.5], 8.0),
        # A mode that raises the density at the outermost probe by 1.6 nats.
        ([0.99, 0.01], [0.0, 25.1], [1.0, 1.0], 6.0),
    ],
)
def test_detect_gaussian_block_warp_refuses_a_driver_with_mass_past_its_grid(
    weights, means, sds, width
):
    target = _mixture_block(weights, means, sds)
    points = _mixture_points(0.0, width)
    warp, reason, _ = warps._detect_gaussian_block(target, points, np.random.default_rng(0))
    assert warp is None
    assert reason.startswith("a spike of +"), reason


def test_detect_gaussian_block_warp_grows_to_a_mode_whose_flank_its_first_nodes_reach():
    # The points reach v = 9, where the density starts to rise to the second mode: the
    # first nodes there are kept, over 30 nats down as they are.
    target = _mixture_block([0.97, 0.03], [0.0, 22.0], [1.0, 1.6])
    points = _mixture_points(5.0, 3.0)
    warp, reason, _ = warps._detect_gaussian_block(target, points, np.random.default_rng(0))
    assert warp is not None, reason
    share = special.ndtr(warp.x_to_u(np.array([[11.0, 0.0, 0.0]]))[0, 0])
    np.testing.assert_allclose(share, 0.97, atol=1e-3)


def test_detect_gaussian_block_warp_keeps_both_modes_of_its_driver():
    # A valley 112 nats deep between them: a grid of one mode would leave out half of the
    # mass without a warning.
    target = _mixture_block([0.5, 0.5], [-15.0, 15.0], [1.0, 1.0])
    points = np.concatenate([_mixture_points(-15.0, 1.0), _mixture_points(15.0, 1.0)])
    warp, reason, _ = warps._detect_gaussian_block(target, points, np.random.default_rng(0))
    assert warp is None
    assert "too little mass for the driver's quantiles" in reason, reason


def test_detect_gaussian_block_warp_resolves_each_coordinate_by_its_own_values():
    # A coordinate of values and spread 1e8 leaves one of values and spread 1 resolved.
    target, points = _funnel_block([1e8, 1.0], [1e8, 1.0], 0.5, 3.0)
    warp, reason, _ = warps._detect_gaussian_block(target, points, np.random.default_rng(0))
    assert warp is not None, reason


@pytest.mark.parametrize(("width", "seed"), [(3.0, 0), (10.0, 2), (20.0, 24)])
def test_detect_gaussian_block_warp_accepts_a_non_centered_model_from_a_wide_start(width, seed):
    # v ~ N(0, 1), z ~ N(0, I), y | v, z ~ N(e^v z, I). Points far out in v reach nodes and
    # extrapolated fields hundreds of nats down, which hold no mass; the cases were
    # refused for a spike there, a cell of too little mass and an end slope (#284). The
    # last also needs its grid's coarse end cell refined.
    y = np.array([1.0, -2.0, 0.5])

    def log_prob(x):
        residual = np.exp(x[:, :1]) * x[:, 1:] - y
        return -0.5 * np.sum(x**2, axis=1) - 0.5 * np.sum(residual**2, axis=1)

    def grad(x):
        pull = (np.exp(x[:, :1]) * x[:, 1:] - y) * np.exp(x[:, :1])
        return -x - np.column_stack([np.sum(pull * x[:, 1:], axis=1), pull])

    draws = np.random.default_rng(seed)
    points = np.column_stack([width * draws.standard_normal(16), draws.standard_normal((16, 3))])
    target = Target(log_prob, grad=grad, vectorize=True)
    warp, reason, _ = warps._detect_gaussian_block(target, points, np.random.default_rng(0))
    assert warp is not None, reason
    # Through it the target is the standard Gaussian, up to its fit's tolerance of 1e-2.
    u = np.random.default_rng(1).standard_normal((1000, 4))
    residual = _PullbackTarget(target, warp, cache=False).log_prob(u) + 0.5 * np.sum(u**2, axis=1)
    assert np.std(residual) <= 0.02


def test_detect_gaussian_block_warp_is_deterministic_under_its_seed():
    case = testsuite.load("funnel", d=4)
    target, points = _probe_points(case, 3)
    first = detect_gaussian_block_warp(target, points, rng=5)
    second = detect_gaussian_block_warp(target, points, rng=np.random.SeedSequence(5))
    u = np.random.default_rng(88).standard_normal((10, 4))
    np.testing.assert_array_equal(first.u_to_x(u), second.u_to_x(u))
    # The screen and the spike check draw from the generator given.
    generator = np.random.default_rng(5)
    before = generator.bit_generator.state
    detect_gaussian_block_warp(target, points, rng=generator)
    assert generator.bit_generator.state != before


def test_detected_gaussian_block_warp_has_no_spike_next_to_its_left_end():
    # The prototype's interior spikes sat within about 2 units of u_D of its left end knot
    # (#268). Holes, where the residual falls, are not spikes, and are checked otherwise.
    case = testsuite.load("normal_means", d=10)
    target, points = _probe_points(case, 20261101)
    warp = detect_gaussian_block_warp(target, points, rng=0)
    pulled = _PullbackTarget(target, warp, cache=False)
    rng = np.random.default_rng(89)
    u = rng.standard_normal((41, 50, 10))
    u[:, :, 1] = np.linspace(warp._u[0], warp._u[0] + 2.0, 41)[:, None]
    residual = pulled.log_prob(u.reshape(-1, 10)) + 0.5 * np.sum(u.reshape(-1, 10) ** 2, axis=1)
    center = rng.standard_normal((1000, 10))
    median = np.median(pulled.log_prob(center) + 0.5 * np.sum(center**2, axis=1))
    # A tenth of the spike check's threshold of 1 nat.
    assert residual.max() - median <= 0.1


def test_detect_gaussian_block_warp_resolves_a_driver_marginal_that_varies_faster_than_its_block():
    # Neal's funnel with 0.3 cos(3v) added to the log marginal of v, whose period, 2.1, is
    # near the first spacing of the nodes, s_D / 2 = 1.5. The refinement splits a cell
    # whose splines miss its midpoint by 0.01 nats, so the target in u is flat to about that.
    funnel = examples.funnel(4)

    def grad(x):
        return funnel.grad(x) - 0.9 * np.sin(3 * x[:, :1]) * (np.arange(4) == 0)

    target = Target(
        lambda x: funnel.log_prob(x) + 0.3 * np.cos(3 * x[:, 0]), grad=grad, vectorize=True
    )
    points = np.random.default_rng(90).standard_normal((16, 4)) * [3.0, 1.0, 1.0, 1.0]
    warp = detect_gaussian_block_warp(target, points, rng=0)
    assert warp is not None
    u = np.zeros((401, 4))
    u[:, 0] = np.linspace(-3, 3, 401)
    pulled = target.log_prob(warp.u_to_x(u)) + warp.log_det_jacobian(u) + 0.5 * u[:, 0] ** 2
    assert np.ptp(pulled) < 0.03


def test_detect_gaussian_block_warp_validates_its_inputs():
    example = examples.funnel(3)
    target = Target(example.log_prob, grad=example.grad, vectorize=True)
    with pytest.raises(ValueError, match="requires a target with a gradient"):
        detect_gaussian_block_warp(Target(example.log_prob, vectorize=True), np.ones((4, 3)))
    with pytest.raises(ValueError, match=r"points must have shape \(n, d\) with n >= 2"):
        detect_gaussian_block_warp(target, np.ones((1, 3)))
    with pytest.raises(ValueError, match="points must be finite"):
        detect_gaussian_block_warp(target, np.full((4, 3), np.nan))
    assert detect_gaussian_block_warp(target, np.ones((4, 3))) is None


class _Scripted(Kernel):
    # Moves one chain (``mover``, "x" or "y") onto the other's u and leaves the other, or
    # leaves both (``mover=None``), for the reconciliation of Pullback.coupled_step;
    # evaluating the target at the new point fills the cache.
    def __init__(self, mover: str | None, evaluate_target: bool) -> None:
        self.mover = mover
        self.evaluate_target = evaluate_target

    def step(self, target, state, draws):
        return state, np.zeros(len(state))

    def coupled_step(self, target, state_x, state_y, draws):
        if self.mover is None:
            return state_x, state_y
        stay, move = (state_y, state_x) if self.mover == "x" else (state_x, state_y)
        log_prob = target.log_prob(stay.x) if self.evaluate_target else stay.log_prob.copy()
        moved = State(stay.x.copy(), log_prob, None, move.extra)
        return (moved, state_y) if self.mover == "x" else (state_x, moved)


@pytest.mark.parametrize("mover", ["x", "y"])
@pytest.mark.parametrize("evaluate_target", [True, False], ids=["cached", "uncached"])
def test_pullback_chain_moving_onto_a_stayed_chain_takes_its_exact_x(mover, evaluate_target):
    target = Target(lambda x: -0.5 * np.sum(x**2, axis=1), vectorize=True)
    warp = ExponentialScaleWarp(driver=0, gamma=[0.0, 0.5])
    # A point whose round trip T(T^-1(x)) is inexact; which points are depends on the
    # platform's exp and log, so search a fixed grid for one.
    grid = np.column_stack([np.full(200, 0.7), np.linspace(0.1, 2.0, 200)])
    inexact = np.any(warp.u_to_x(warp.x_to_u(grid)) != grid, axis=1)
    assert np.any(inexact)
    stayed = grid[np.argmax(inexact)][None, :]
    kernel = Pullback(_Scripted(mover, evaluate_target), warp)
    other = kernel.init_state(target, np.array([[-1.0, 2.0]]))
    still = kernel.init_state(target, stayed)
    pair = (other, still) if mover == "x" else (still, other)
    new_x, new_y = kernel.coupled_step(target, *pair, random_draws(1, 0))
    np.testing.assert_array_equal(new_x.x, stayed)
    np.testing.assert_array_equal(new_y.x, stayed)
    np.testing.assert_array_equal(new_y.log_prob, new_x.log_prob)


def test_pullback_chains_that_both_stay_keep_their_own_x_when_they_share_a_u():
    target = Target(lambda x: -0.5 * np.sum(x**2, axis=1), vectorize=True)
    warp = ExponentialScaleWarp(driver=0, gamma=[0.0, 0.5])
    x, y = np.array([[1.0, 1.7]]), np.array([[1.0, 1.7000000000000002]])
    np.testing.assert_array_equal(warp.x_to_u(x), warp.x_to_u(y))
    kernel = Pullback(_Scripted(None, evaluate_target=False), warp)
    new_x, new_y = kernel.coupled_step(
        target, kernel.init_state(target, x), kernel.init_state(target, y), random_draws(1, 0)
    )
    np.testing.assert_array_equal(new_x.x, x)
    np.testing.assert_array_equal(new_y.x, y)


@pytest.mark.parametrize("nested", [False, True])
def test_pullback_counts_a_pulled_back_gradient_that_overflows(nested):
    # At u = (1000, 1e-200), x = (1000, 1.4e17) and log pi(x) are finite, but the pulled-back
    # gradient exp(500) * 1e300 is not.
    target = Target(
        lambda x: -0.5 * x[:, 0] ** 2,
        lambda x: np.column_stack([-x[:, 0], np.full(len(x), 1e300)]),
        vectorize=True,
    )
    warp = ExponentialScaleWarp(driver=0, gamma=[0.0, 0.5])
    kernel = Pullback(RandomWalk(np.eye(2), scale=1.0), warp)
    if nested:  # the count still reaches the target
        kernel = Pullback(kernel, BoxWarp([-np.inf] * 2, [np.inf] * 2))
    points = np.array([[0.0, 1e-200], [0.0, 1e-200]])
    start = State(points, *target.log_prob_and_grad(points))  # a carried gradient
    zeroed = target.n_grad_zeroed
    moved, accept = kernel.step(
        target, start, fixed_draws([[1000.0, 0.0], [0.0, 0.0]], [[0.5], [0.5]])
    )
    assert target.n_grad_zeroed == zeroed + 1
    np.testing.assert_array_equal(accept, [0.0, 1.0])
    np.testing.assert_array_equal(moved.x[0], start.x[0])


def test_pullback_takes_a_carried_gradient_that_overflows_in_u_as_zero():
    # The state's gradient is finite in x, and exp(500) * 1e300 in u. MALA's proposal from
    # there is that of a zero gradient, and not a NaN point.
    target = Target(
        lambda x: np.zeros(len(x)),
        lambda x: np.column_stack([np.zeros(len(x)), 1e300 * (x[:, 0] == 1000.0)]),
        vectorize=True,
    )
    kernel = Pullback(MALA(1.0, cov=np.eye(2)), ExponentialScaleWarp(0, [0.0, 0.5]))
    x = np.array([[1000.0, 0.0]])
    start = State(x, *target.log_prob_and_grad(x))
    moved, _ = kernel.step(target, start, fixed_draws([[-1.0, 0.0]], [[0.5]]))
    np.testing.assert_array_equal(moved.x, [[999.0, 0.0]])


def test_warps_and_pullback_repr_and_inferred_ndim():
    e_warp = ExponentialScaleWarp(driver=0, gamma=[0.0, 0.5])
    p_warp = PolynomialShearWarp({1: {0: (1.0, 0.0)}})
    assert p_warp.ndim == 2
    assert repr(e_warp) == "ExponentialScaleWarp(driver=0, ndim=2)"
    assert repr(p_warp) == "PolynomialShearWarp(ndim=2, n_edges=1)"
    pb = Pullback(RandomWalk(np.eye(2)), e_warp)
    assert "Pullback(" in repr(pb)
    assert "ExponentialScaleWarp(" in repr(pb)


# Pullback kernel: oracle, marginals, faithfulness, absorbing diagonal, counts, tuning.


def _funnel_setup(d: int = 4):
    example = examples.funnel(d)
    target = Target(example.log_prob, grad=example.grad, vectorize=True)
    gamma = [0.0] + [0.5] * (d - 1)
    warp = ExponentialScaleWarp(driver=0, gamma=gamma)
    cov_u = np.diag([9.0] + [1.0] * (d - 1))
    return example, target, warp, cov_u


def _block_setup(d: int = 4):
    # The funnel's Gaussian block warp is exact: the pulled-back target is N(0, I).
    example = examples.funnel(d)
    target = Target(example.log_prob, grad=example.grad, vectorize=True)
    return example, target, _funnel_block_warp(d), np.eye(d)


def _banana_setup():
    example = examples.banana()
    target = Target(example.log_prob, grad=example.grad, vectorize=True)
    warp = PolynomialShearWarp({1: {0: (1.0, 2.0)}}, shifts=[1.0, 1.0])
    cov_u = np.diag([0.5, 0.05])
    return example, target, warp, cov_u


@pytest.mark.parametrize("setup", [_funnel_setup, _block_setup])
@pytest.mark.parametrize("kernel_kind", ["rw", "mala", "independence"])
def test_pullback_step_matches_direct_u_space_oracle(setup, kernel_kind):
    _, target_x, warp, cov_u = setup(3)
    d = 3
    if kernel_kind == "rw":
        inner = RandomWalk(cov_u, scale=0.8)
    elif kernel_kind == "mala":
        inner = MALA(0.7, cov=cov_u)
    else:
        inner = Independence(MultivariateT(np.zeros(d), 1.5 * cov_u, df=5))

    def lp_u(u):
        return target_x.log_prob(warp.u_to_x(u)) + warp.log_det_jacobian(u)

    def grad_u(u):
        x = warp.u_to_x(u)
        _, gx = target_x.log_prob_and_grad(x)
        return warp.grad_x_to_grad_u(x, gx)

    target_u = Target(lp_u, grad=grad_u, vectorize=True)
    pullback = Pullback(inner, warp)

    rng = np.random.default_rng(20)
    x0 = warp.u_to_x(rng.standard_normal((12, d)))
    y0 = warp.u_to_x(rng.standard_normal((12, d)))
    u0, v0 = warp.x_to_u(x0), warp.x_to_u(y0)

    n_norm = d + 5
    normals = rng.standard_normal((12, n_norm))
    uniforms = rng.random((12, 3))

    sx = pullback.init_state(target_x, x0)
    su = inner.init_state(target_u, u0)
    new_x, acc_x = pullback.step(target_x, sx, fixed_draws(normals, uniforms))
    new_u, acc_u = inner.step(target_u, su, fixed_draws(normals, uniforms))
    np.testing.assert_allclose(acc_x, acc_u, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(warp.x_to_u(new_x.x), new_u.x, rtol=1e-12, atol=1e-12)

    sy = pullback.init_state(target_x, y0)
    sv = inner.init_state(target_u, v0)
    cx, cy = pullback.coupled_step(target_x, sx, sy, fixed_draws(normals, uniforms))
    cu, cv = inner.coupled_step(target_u, su, sv, fixed_draws(normals, uniforms))
    np.testing.assert_allclose(warp.x_to_u(cx.x), cu.x, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(warp.x_to_u(cy.x), cv.x, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("start", ["funnel", "block", "block past its end"])
@pytest.mark.parametrize("kernel_kind", ["rw", "mala", "independence", "mixture"])
def test_pullback_passes_check_coupling(start, kernel_kind):
    if start == "funnel":
        _, target, warp, cov_u = _funnel_setup(3)
        x0, y0 = np.array([0.0, 0.0, 0.0]), np.array([0.5, 0.3, -0.2])
    else:
        _, target, warp, cov_u = _block_setup(3)
        u0, u1 = np.array([0.0, 0.0, 0.0]), np.array([0.5, 0.3, -0.2])
        if start == "block past its end":
            # Starts 1 and 2 units past the last knot, in the warp's right tail.
            u0[0], u1[0] = warp._u[-1] + 1.0, warp._u[-1] + 2.0
        x0, y0 = warp.u_to_x(np.stack([u0, u1]))
    d = warp.ndim

    if kernel_kind == "rw":
        inner = RandomWalk(cov_u, scale=0.9)
    elif kernel_kind == "mala":
        inner = MALA(0.8, cov=cov_u)
    elif kernel_kind == "independence":
        inner = Independence(MultivariateT(np.zeros(d), 1.5 * cov_u, df=5))
    else:
        inner = Mixture(
            [MALA(0.8, cov=cov_u), Independence(MultivariateT(np.zeros(d), 1.5 * cov_u, df=5))],
            [0.7, 0.3],
        )

    kernel = Pullback(inner, warp)
    report = check_coupling(kernel, target, x0, y0, n=10_000, rng=30)
    assert report.passed(alpha=P_MIN), report


@pytest.mark.parametrize("warp_kind", ["funnel", "block", "banana"])
@pytest.mark.parametrize("kernel_kind", ["rw", "mala", "independence", "mixture"])
def test_pullback_equal_states_stay_equal(warp_kind, kernel_kind):
    if warp_kind == "funnel":
        _, target, warp, cov_u = _funnel_setup(4)
    elif warp_kind == "block":
        _, target, warp, cov_u = _block_setup(4)
    else:
        _, target, warp, cov_u = _banana_setup()
    d = warp.ndim

    if kernel_kind == "rw":
        inner = RandomWalk(cov_u, scale=0.8)
    elif kernel_kind == "mala":
        inner = MALA(0.7, cov=cov_u)
    elif kernel_kind == "independence":
        inner = Independence(MultivariateT(np.zeros(d), 1.5 * cov_u, df=5))
    else:
        inner = Mixture(
            [MALA(0.7, cov=cov_u), Independence(MultivariateT(np.zeros(d), 1.5 * cov_u, df=5))],
            [0.6, 0.4],
        )

    kernel = Pullback(inner, warp)
    rng = np.random.default_rng(31)
    pts = warp.u_to_x(rng.standard_normal((30, d)))
    sx = kernel.init_state(target, pts)
    sy = kernel.init_state(target, pts.copy())
    for step in range(40):
        sx, sy = kernel.coupled_step(target, sx, sy, random_draws(30, step))
        np.testing.assert_array_equal(sx.x, sy.x)
        np.testing.assert_array_equal(sx.log_prob, sy.log_prob)
        if kernel.needs_grad:
            np.testing.assert_array_equal(sx.grad, sy.grad)


def test_pullback_preserves_target_evaluation_counts_and_state_invariants():
    example, target, warp, cov_u = _funnel_setup(3)
    kernel = Pullback(MALA(0.7, cov=cov_u), warp)
    pts = warp.u_to_x(np.random.default_rng(40).standard_normal((20, 3)))
    sx = kernel.init_state(target, pts)
    sy = kernel.init_state(target, pts.copy())
    assert target.n_log_prob == 40
    assert target.n_grad == 40

    # Equal states propose identical points: evaluated once per row, no re-evaluation on accept.
    before_x = (sx.x.copy(), sx.log_prob.copy(), sx.grad.copy())
    new_x, new_y = kernel.coupled_step(target, sx, sy, random_draws(20, 41))
    assert target.n_log_prob == 60
    assert target.n_grad == 60
    np.testing.assert_array_equal(sx.x, before_x[0])
    np.testing.assert_array_equal(sx.log_prob, before_x[1])
    np.testing.assert_array_equal(sx.grad, before_x[2])
    np.testing.assert_allclose(new_x.log_prob, example.log_prob(new_x.x), rtol=1e-12)
    np.testing.assert_allclose(new_x.grad, example.grad(new_x.x), rtol=1e-12)
    np.testing.assert_array_equal(new_x.x, new_y.x)


def test_pullback_random_walk_works_without_grad_and_preserves_grad_when_carried():
    example = examples.banana()
    warp = PolynomialShearWarp({1: {0: (1.0, 2.0)}}, shifts=[1.0, 1.0])
    cov_u = np.diag([0.5, 0.05])
    kernel = Pullback(RandomWalk(cov_u, scale=0.9), warp)
    assert not kernel.needs_grad

    # Gradient-free target works cleanly.
    no_grad_target = Target(example.log_prob, vectorize=True)
    sx = kernel.init_state(no_grad_target, np.array([[1.0, 1.0], [1.2, 1.5]]))
    assert sx.grad is None
    moved, _ = kernel.step(no_grad_target, sx, random_draws(2, 42))
    assert moved.grad is None

    # When states carry gradients (for example, inside a Mixture with MALA), gradients stay valid.
    grad_target = Target(example.log_prob, grad=example.grad, vectorize=True)
    pts = np.array([[1.0, 1.0], [1.2, 1.5], [0.5, 0.2]])
    lp, g = grad_target.log_prob_and_grad(pts)
    state_with_grad = State(pts, lp, g)
    moved_g, _ = kernel.step(grad_target, state_with_grad, random_draws(3, 43))
    assert moved_g.grad is not None
    np.testing.assert_allclose(moved_g.grad, example.grad(moved_g.x), rtol=1e-12)


def test_pullback_rejects_overflowing_proposals_and_handles_zero_density_starts():
    example = examples.funnel(3)
    target = Target(example.log_prob, grad=example.grad, vectorize=True)
    warp = ExponentialScaleWarp(driver=0, gamma=[0.0, 0.5, 0.5])
    kernel = Pullback(RandomWalk(np.eye(3), scale=1.0), warp)

    start = kernel.init_state(target, np.array([[0.0, 0.5, -0.5]]))
    # Proposal jumps to u_0 = 2000 where exp(0.5 * 2000) overflows float64: must reject cleanly.
    moved, accept = kernel.step(target, start, fixed_draws([[2000.0, 0.0, 0.0]], [[0.5]]))
    np.testing.assert_array_equal(moved.x, start.x)
    np.testing.assert_array_equal(accept, [0.0])

    # Zero-density start accepts a finite-density proposal cleanly without NaN warnings.
    truncated = Target(
        lambda x: np.where(x[:, 0] > 0, -0.5 * np.sum(x**2, axis=1), -np.inf),
        grad=lambda x: -x,
        vectorize=True,
    )
    mala = Pullback(MALA(0.5, cov=np.eye(3)), warp)
    zero_start = mala.init_state(truncated, np.array([[-1.0, 0.1, 0.1]]))
    assert zero_start.log_prob[0] == -np.inf
    moved_z, accept_z = mala.step(truncated, zero_start, fixed_draws([[4.0, 0.0, 0.0]], [[0.5]]))
    assert moved_z.log_prob[0] > -np.inf
    assert accept_z[0] == 1.0


@pytest.mark.parametrize("warp_kind", ["banana", "block"])
def test_pullback_row_transition_is_independent_of_batch_for_pointwise_target(warp_kind):
    if warp_kind == "banana":
        example, _, warp, cov_u = _banana_setup()
    else:
        example, _, warp, cov_u = _block_setup(3)
    target = Target(example.log_prob, grad=example.grad, vectorize=False)
    kernel = Pullback(MALA(0.7, cov=cov_u), warp)

    rng = np.random.default_rng(44)
    n, d = 8, warp.ndim
    x = warp.u_to_x(rng.standard_normal((n, d)) + 1.0)
    y = warp.u_to_x(rng.standard_normal((n, d)) + 1.0)
    normals = rng.standard_normal((n, 2 * d))
    uniforms = rng.random((n, 3))

    sx = kernel.init_state(target, x)
    sy = kernel.init_state(target, y)
    bx, by = kernel.coupled_step(target, sx, sy, fixed_draws(normals, uniforms))

    for i in range(n):
        ax, ay = kernel.coupled_step(
            target,
            sx.take([i]),
            sy.take([i]),
            fixed_draws(normals[i : i + 1], uniforms[i : i + 1]),
        )
        np.testing.assert_array_equal(ax.x[0], bx.x[i])
        np.testing.assert_array_equal(ay.x[0], by.x[i])


@pytest.mark.parametrize("inner", [RandomWalk(), MALA(), Independence()])
def test_pullback_tunes_untuned_inner_kernels_in_u_space(inner):
    example = examples.banana()
    target = Target(example.log_prob, grad=example.grad, vectorize=True)
    warp = PolynomialShearWarp({1: {0: (1.0, 2.0)}}, shifts=[1.0, 1.0])
    kernel = Pullback(inner, warp)
    assert not kernel.is_tuned
    tuned, report = kernel.tune(target, example.initial, rng=50)
    assert isinstance(tuned, Pullback)
    assert tuned.is_tuned
    # The variances of u are 0.5 and 0.05, and those of x 0.5 and 2.55.
    np.testing.assert_allclose(np.diag(report.cov), [0.5, 0.05], rtol=0.5)
    scale = tuned.kernel.proposal if isinstance(inner, Independence) else tuned.kernel
    np.testing.assert_array_equal(scale.cov, report.cov)
    # Already tuned kernel returns itself with None report.
    again, report2 = tuned.tune(target, example.initial, rng=50)
    assert again is tuned
    assert report2 is None


def test_pullback_mixture_shares_warped_pilot_during_tuning():
    example = examples.banana()
    target = Target(example.log_prob, grad=example.grad, vectorize=True)
    warp = PolynomialShearWarp({1: {0: (1.0, 2.0)}}, shifts=[1.0, 1.0])
    mix = Mixture([Pullback(RandomWalk(), warp), Pullback(Independence(), warp)], [0.5, 0.5])
    tuned, _ = mix.tune(target, example.initial, rng=51)
    # Both components take the covariance in u of the states of the mixture's one pilot.
    states = adaptive_metropolis(target, example.initial, 51).samples.reshape(-1, 2)
    expected = np.cov(warp.x_to_u(states), rowvar=False)
    walk, independence = (pullback.kernel for pullback in tuned.kernels)
    np.testing.assert_allclose(walk.cov, expected, rtol=1e-3)
    np.testing.assert_array_equal(independence.proposal.cov, walk.cov)


def test_pullback_reports_the_weights_of_the_pulled_back_density():
    # The largest weight of an independence kernel over the pilot's states, relative to
    # the median, by hand in u: through the funnel's warp the log-determinant varies.
    example = examples.funnel(3)
    target = Target(example.log_prob, grad=example.grad, vectorize=True)
    warp = ExponentialScaleWarp(0, [0.0, 0.5, 0.5])
    pilot = adaptive_metropolis(target, example.initial, 0, n_steps=500)
    tuned, report = Pullback(Independence(), warp).tune(target, example.initial, pilot=pilot)
    x = pilot.samples.reshape(-1, 3)
    u = warp.x_to_u(x)
    log_weights = example.log_prob(x) + u[:, 0] - tuned.kernel.proposal.log_density(u)
    expected = np.exp(log_weights.max() - np.median(log_weights))
    assert report.max_weight_ratio == pytest.approx(expected, rel=1e-9)


# Input validation tests.


@pytest.mark.parametrize(
    ("kwargs", "exc", "match"),
    [
        ({"driver": -1, "gamma": [0.0, 0.5]}, ValueError, "driver must be at least 0"),
        ({"driver": 2, "gamma": [0.0, 0.5]}, ValueError, r"driver must be in \[0, 2\)"),
        ({"driver": True, "gamma": [0.0, 0.5]}, TypeError, "driver must be"),
        ({"driver": 0, "gamma": [0.5, 0.5]}, ValueError, r"gamma\[0\] must be 0"),
        ({"driver": 0, "gamma": [0.0, np.nan]}, ValueError, "gamma must be finite"),
        ({"driver": 0, "gamma": [0.0, 0.5], "shifts": [0.0]}, ValueError, "shifts must have"),
    ],
)
def test_exponential_scale_warp_rejects_invalid_inputs(kwargs, exc, match):
    with pytest.raises(exc, match=match):
        ExponentialScaleWarp(**kwargs)


@pytest.mark.parametrize(
    ("kwargs", "exc", "match"),
    [
        ({"coeffs": "bad"}, TypeError, "coeffs must be a mapping"),
        ({"coeffs": {}}, ValueError, "ndim or shifts must be given"),
        ({"coeffs": {0: {0: (1.0, 0.0)}}, "ndim": 2}, ValueError, "acyclic"),
        ({"coeffs": {1: {0: (1.0, 0.0)}, 0: {1: (1.0, 0.0)}}, "ndim": 2}, ValueError, "cycle"),
        (
            {"coeffs": {1: {0: (1.0, 0.0)}, 2: {1: (1.0, 0.0)}, 0: {2: (1.0, 0.0)}}, "ndim": 3},
            ValueError,
            "cycle",
        ),
        ({"coeffs": {2: {0: (1.0, 0.0)}}, "ndim": 2}, ValueError, "child index"),
        ({"coeffs": {1: {3: (1.0, 0.0)}}, "ndim": 2}, ValueError, "parent index"),
        ({"coeffs": {1: {0: (1.0,)}}, "ndim": 2}, ValueError, r"\(a, b\) pair"),
        ({"coeffs": {1: {0: (np.inf, 0.0)}}, "ndim": 2}, ValueError, "must be in"),
        ({"coeffs": {}, "shifts": [0.0, 0.0], "ndim": 3}, ValueError, "shifts must have shape"),
    ],
)
def test_polynomial_shear_warp_rejects_invalid_inputs(kwargs, exc, match):
    with pytest.raises(exc, match=match):
        PolynomialShearWarp(**kwargs)


def test_warp_point_validation_and_pullback_validation():
    warp = ExponentialScaleWarp(driver=0, gamma=[0.0, 0.5])
    with pytest.raises(ValueError, match=r"u must have shape \(n, 2\)"):
        warp.u_to_x(np.zeros((3, 3)))
    with pytest.raises(ValueError, match="same number of rows"):
        warp.grad_x_to_grad_u(np.zeros((2, 2)), np.zeros((3, 2)))

    with pytest.raises(TypeError, match="kernel must be a Kernel"):
        Pullback("mala", warp)
    with pytest.raises(TypeError, match="warp must be a Warp"):
        Pullback(RandomWalk(np.eye(2)), "warp")
    with pytest.raises(ValueError, match="kernel works in 3 dimensions, but warp works in 2"):
        Pullback(RandomWalk(np.eye(3)), warp)
    with pytest.raises(ValueError, match="Gibbs"):
        Pullback(Gibbs(lambda x, b: initial.Normal([0.0], [[1.0]]), [[0], [1]]), warp)

    no_grad = Target(gaussian_log_prob, vectorize=True)
    with pytest.raises(ValueError, match="requires a target with a gradient"):
        detect_exponential_warp(no_grad, np.zeros((4, 2)))
    with pytest.raises(ValueError, match="requires a target with a gradient"):
        detect_polynomial_shear(no_grad, np.zeros(2), np.eye(2), np.eye(2))

    # 1D targets return None cleanly.
    t1 = Target(gaussian_log_prob, grad=lambda x: -x, vectorize=True)
    assert detect_exponential_warp(t1, np.zeros((4, 1))) is None
    assert detect_polynomial_shear(t1, np.zeros(1), np.eye(1), np.eye(1)) is None


# End-to-end sampling and unbiasedness verification.


def test_pullback_end_to_end_sample_on_banana_and_funnel():
    ban = examples.banana()
    b_warp = PolynomialShearWarp({1: {0: (1.0, 2.0)}}, shifts=[1.0, 1.0])
    b_kernel = Pullback(
        Mixture(
            [
                MALA(0.8, cov=np.diag([0.5, 0.05])),
                Independence(MultivariateT(np.zeros(2), np.diag([1.0, 0.1]), df=5)),
            ],
            [0.5, 0.5],
        ),
        b_warp,
    )
    b_res = sample(
        ban.log_prob,
        ban.initial,
        grad=ban.grad,
        kernel=b_kernel,
        n_replicates=32,
        k=5,
        m=20,
        lag=1,
        vectorize=True,
        rng=60,
    )
    assert b_res.n_censored == 0
    assert np.all(np.isfinite(b_res.mean().value))

    fun = examples.funnel(4)
    f_warp = ExponentialScaleWarp(driver=0, gamma=[0.0, 0.5, 0.5, 0.5])
    f_cov = np.diag([9.0, 1.0, 1.0, 1.0])
    f_kernel = Pullback(
        Mixture(
            [MALA(0.8, cov=f_cov), Independence(MultivariateT(np.zeros(4), 1.5 * f_cov, df=5))],
            [0.5, 0.5],
        ),
        f_warp,
    )
    # The variance of the funnel's x2 is heavy-tailed, so one of 32 replicates can hold most
    # of the variance of its estimate, which the variance warning reports.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "replicate .* holds", ConvergenceWarning)
        f_res = sample(
            fun.log_prob,
            fun.initial,
            grad=fun.grad,
            kernel=f_kernel,
            n_replicates=32,
            k=5,
            m=20,
            lag=1,
            vectorize=True,
            rng=61,
        )
    assert f_res.n_censored == 0
    assert np.all(np.isfinite(f_res.mean().value))


@pytest.mark.slow
def test_pullback_gives_unbiased_expectations_on_detected_funnel():
    example = examples.funnel(6)
    target = Target(example.log_prob, grad=example.grad, vectorize=True)
    pts = np.array(
        [example.initial.rvs(random_state=np.random.default_rng(70 + i)) for i in range(32)]
    )
    warp = detect_exponential_warp(target, pts)
    assert warp is not None
    cov_u = np.diag([9.0] + [1.0] * 5)
    kernel = Pullback(
        Mixture(
            [MALA(0.8, cov=cov_u), Independence(MultivariateT(np.zeros(6), 1.5 * cov_u, df=5))],
            [0.5, 0.5],
        ),
        warp,
    )

    def z_scores(n, rng):
        reps = engine.run(
            target, kernel, example.initial, range(n), k=5, m=25, lag=2, rng=rng, lanes=256
        )
        res = Result(reps)
        assert res.n_censored == 0
        # Check all 6 coordinate means and the driver variance (v^2 has exact expectation 9.0),
        # of the plain estimator: the kernel's, not the control variates'.
        mean_est = res.mean(control_variates=False)
        mean_z = (mean_est.value - example.mean) / mean_est.standard_error
        v2_est = res.estimate(lambda x: x[:, 0] ** 2, control_variates=False)
        v2_z = np.array([(v2_est.value - 9.0) / v2_est.standard_error])
        return np.concatenate([mean_z, v2_z])

    assert_z_scores(z_scores, n=256, seed=71)


@pytest.mark.slow
def test_pullback_gives_unbiased_expectations_on_detected_banana():
    example = examples.banana()
    target = Target(example.log_prob, grad=example.grad, vectorize=True)
    mode = np.array([1.0, 1.0])
    hess = np.array([[82.0, -40.0], [-40.0, 20.0]])
    warp = detect_polynomial_shear(target, mode, hess, np.linalg.inv(hess))
    assert warp is not None
    cov_u = np.diag([0.5, 0.05])
    kernel = Pullback(
        Mixture(
            [MALA(0.8, cov=cov_u), Independence(MultivariateT(np.zeros(2), 1.5 * cov_u, df=5))],
            [0.5, 0.5],
        ),
        warp,
    )

    def z_scores(n, rng):
        reps = engine.run(
            target, kernel, example.initial, range(n), k=5, m=25, lag=2, rng=rng, lanes=256
        )
        res = Result(reps)
        assert res.n_censored == 0
        # The plain estimator: with control variates both means are exact, with errors and
        # standard errors of rounding, whatever law the kernel samples.
        mean_est = res.mean(control_variates=False)
        mean_z = (mean_est.value - example.mean) / mean_est.standard_error
        sq_est = res.estimate(lambda x: x**2, control_variates=False)
        true_sq = np.diag(example.cov) + example.mean**2
        sq_z = (sq_est.value - true_sq) / sq_est.standard_error
        return np.concatenate([mean_z, sq_z])

    assert_z_scores(z_scores, n=2048, seed=72)


# The box warp of declared bounds.


def box_log_prob(x):
    # Gamma(1.5) above 0, 2 - Gamma(2) below 2, and Beta(2, 5) on (0, 1).
    with np.errstate(divide="ignore", invalid="ignore"):
        lp = (
            0.5 * np.log(x[:, 0])
            - x[:, 0]
            + np.log(2.0 - x[:, 1])
            - (2.0 - x[:, 1])
            + np.log(x[:, 2])
            + 4.0 * np.log1p(-x[:, 2])
        )
    inside = (x[:, 0] > 0) & (x[:, 1] < 2) & (x[:, 2] > 0) & (x[:, 2] < 1)
    return np.where(inside, lp, -np.inf)


def box_grad(x):
    return np.column_stack(
        [0.5 / x[:, 0] - 1.0, -1.0 / (2.0 - x[:, 1]) + 1.0, 1.0 / x[:, 2] - 4.0 / (1.0 - x[:, 2])]
    )


BOX = {"lower": [0.0, -np.inf, 0.0], "upper": [np.inf, 2.0, 1.0]}
BOX_MEAN = np.array([1.5, 0.0, 2.0 / 7.0])
BOX_SQUARE = np.array([3.75, 2.0, 3.0 / 28.0])


def test_box_warp_is_invertible_and_matches_finite_differences():
    warp = BoxWarp(lower=[0.0, -np.inf, 0.0, -np.inf], upper=[np.inf, 1.0, 2.0, np.inf])
    # Every coordinate at -15, -1, 1 and 15, then random points.
    grid = np.repeat([[-15.0], [-1.0], [1.0], [15.0]], 4, axis=1)
    u = np.vstack([grid, 5.0 * np.random.default_rng(80).standard_normal((20, 4))])
    x = warp.u_to_x(u)
    np.testing.assert_allclose(warp.x_to_u(x), u, rtol=1e-9, atol=1e-9)
    eps = 1e-6

    def pulled_back(points):
        return -0.5 * np.sum(warp.u_to_x(points) ** 2, axis=1) + warp.log_det_jacobian(points)

    # At |u| = 15 the derivatives are near exp(-15) and finite differences lose them to
    # rounding, so there the reference is the closed form: log sigma(u) for one bound,
    # log 2 + log sigma(u) + log sigma(-u) for two, and 0 for none.
    for t in (-15.0, 15.0):
        closed = np.log(2.0) - 3 * np.logaddexp(0, -t) - np.logaddexp(0, t)
        np.testing.assert_allclose(warp.log_det_jacobian([[t] * 4])[0], closed, rtol=1e-12)
    for row in u[(u[:, 0] != -15) & (u[:, 0] != 15), None]:
        log_det = np.linalg.slogdet(_fd_jacobian(warp, row))[1]
        np.testing.assert_allclose(warp.log_det_jacobian(row)[0], log_det, rtol=1e-6, atol=1e-6)
        steps = eps * np.eye(4)
        fd = (pulled_back(row + steps) - pulled_back(row - steps)) / (2 * eps)
        grad = warp.grad_x_to_grad_u(warp.u_to_x(row), -warp.u_to_x(row))[0]
        np.testing.assert_allclose(grad, fd, rtol=1e-6, atol=1e-6)


def test_box_warp_keeps_precision_far_from_and_close_to_a_bound():
    # Far from one bound, the inverse softplus does not overflow; close to a bound, x
    # keeps that bound's precision, the upper one's included.
    np.testing.assert_array_equal(BoxWarp(lower=[0.0]).x_to_u([[1000.0]]), [[1000.0]])
    np.testing.assert_array_equal(BoxWarp(upper=[0.0]).x_to_u([[-1000.0]]), [[1000.0]])
    # A start one ulp inside any bound has a finite log-density in u.
    box = BoxWarp(lower=[1.0, 0.0, -np.inf], upper=[np.inf, 1e-3, 5.0])
    for x in ([np.nextafter(1.0, 2), 1e-4, 0], [2, np.nextafter(1e-3, 0), np.nextafter(5.0, 0)]):
        assert np.isfinite(box.log_det_jacobian(box.x_to_u([x]))[0])
    warp = BoxWarp(lower=[-1.0], upper=[0.0])
    x = warp.u_to_x([[40.0]])
    assert -1e-17 < x[0, 0] < 0
    np.testing.assert_allclose(warp.x_to_u(x), [[40.0]], rtol=1e-12)
    assert np.isfinite(warp.log_det_jacobian([[40.0]])[0])


def test_box_warp_rejects_points_on_or_outside_its_bounds():
    warp = BoxWarp(lower=[1.0, 0.0, -0.3, -np.inf], upper=[np.inf, 2.0, 0.1, 5.0])
    # Far enough out, x rounds onto a bound, at either end of each kind of coordinate.
    u = np.zeros((5, 4))
    u[0, 0], u[1, 1], u[2, 1], u[3, 2], u[4, 3] = -800.0, 800.0, -800.0, 800.0, -800.0
    np.testing.assert_array_equal(warp.log_det_jacobian(u), -np.inf)
    assert np.all(np.isfinite(warp.u_to_x(u)))
    assert np.isfinite(warp.log_det_jacobian(np.array([[800.0, -3.0, 0.0, 800.0]]))[0])
    # On or past each end of each coordinate, from a point inside.
    for j, value in [(0, 1.0), (0, 0.5), (1, 0.0), (1, 2.0), (2, -0.3), (2, 0.1), (3, 5.0)]:
        x = np.array([[2.0, 1.0, 0.0, 0.0]])
        x[0, j] = value
        with pytest.raises(ValueError, match="outside the bounds"):
            warp.x_to_u(x)
    with pytest.raises(ValueError, match="same number of rows"):
        warp.grad_x_to_grad_u(np.ones((1, 4)), np.ones((2, 4)))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({}, "needs lower, upper or both"),
        ({"lower": [0.0, 0.0], "upper": [1.0]}, "one shape"),
        ({"lower": [np.nan]}, "lower must not hold NaN"),
        ({"lower": [0.0, 1.0], "upper": [1.0, 1.0]}, "lower must be below upper, not 1.0 and 1.0"),
        ({"upper": [[1.0]]}, "upper must have shape"),
        ({"lower": []}, "lower must have shape"),
        ({"lower": [-1e308], "upper": [1e308]}, "upper - lower overflows at 0"),
    ],
)
def test_box_warp_rejects_invalid_bounds(kwargs, match):
    with pytest.raises(ValueError, match=match):
        BoxWarp(**kwargs)
    with pytest.raises(TypeError, match="lower must be real numbers"):
        BoxWarp(lower=["a"])


def test_pullback_refuses_a_mixture_with_a_gibbs_component():
    gibbs = Gibbs(lambda x, b: initial.Normal([0.0], [[1.0]]), [[0], [1]])
    mixture = Mixture([RandomWalk(np.eye(2)), gibbs], [0.5, 0.5])
    with pytest.raises(ValueError, match="all of whose components evaluate log_prob"):
        Pullback(mixture, BoxWarp(lower=[0.0, 0.0]))


@pytest.mark.parametrize(
    "inner",
    [
        RandomWalk(0.8 * np.eye(3)),
        MALA(0.7, cov=np.eye(3)),
        HMC(0.3, 4, cov=np.eye(3), meeting_weight=0.3, meeting_scale=0.5),
    ],
)
def test_box_pullback_passes_check_coupling(inner):
    target = Target(box_log_prob, box_grad, vectorize=True)
    kernel = Pullback(inner, BoxWarp(**BOX))
    report = check_coupling(kernel, target, [0.5, 1.0, 0.3], [0.6, 0.9, 0.32], n=10_000, rng=81)
    assert report.passed(alpha=P_MIN), report


@pytest.mark.slow
@pytest.mark.parametrize("kernel", ["rwmh", "mala", "hmc"])
def test_sampling_within_bounds_is_unbiased(kernel):
    def z_scores(n, rng):
        result = sample(
            box_log_prob,
            lambda g: np.array([g.gamma(3.0), 2.0 - g.gamma(1.0), g.beta(5.0, 2.0)]),
            n,
            grad=box_grad,
            vectorize=True,
            kernel=kernel,
            rng=rng,
            **BOX,
        )
        assert result.n_censored == 0
        # The plain estimator: with control variates the Beta coordinate's mean is exact,
        # its error 2e-16 and its standard error 1e-17, so the z-score measures rounding.
        estimates = [
            result.mean(control_variates=False),
            result.estimate(lambda x: x**2, control_variates=False),
        ]
        truths = [BOX_MEAN, BOX_SQUARE]
        return np.concatenate(
            [(e.value - t) / e.standard_error for e, t in zip(estimates, truths, strict=True)]
        )

    assert_z_scores(z_scores, n=200, seed=82)


def test_the_composed_warp_agrees_with_finite_differences():
    warp = _ComposedWarp(BoxWarp([0.0, -1.0], [np.inf, 2.0]), ExponentialScaleWarp(0, [0.0, 0.7]))
    report = check_warp(warp, warp.u_to_x(np.random.default_rng(0).normal(size=(5, 2))))
    assert report.passed(), report


def _conditionally_gaussian(log_prob, slope, contrast, contrast_slope):
    # x_0 of log-density log_prob, and x_1, x_2 | x_0 Gaussian of mean 0 whose sum has
    # precision 1 and whose difference exp(contrast(x_0)), all up to one scale.
    def value(x):
        v, total, difference = x[:, 0], x[:, 1] + x[:, 2], x[:, 1] - x[:, 2]
        c = contrast(v)
        return log_prob(v) + 0.5 * c - 0.25 * (total**2 + np.exp(c) * difference**2)

    def grad(x):
        v, total, difference = x[:, 0], x[:, 1] + x[:, 2], x[:, 1] - x[:, 2]
        weight = np.exp(contrast(v))
        first = slope(v) + contrast_slope(v) * (0.5 - 0.25 * weight * difference**2)
        parts = -0.5 * total, -0.5 * weight * difference
        return np.column_stack([first, parts[0] + parts[1], parts[0] - parts[1]])

    return Target(value, grad=grad, vectorize=True)


@pytest.mark.parametrize(("mode", "width"), [(10, 10), (15, 5), (20, 5)])
def test_detect_gaussian_block_warp_refuses_one_mode_of_a_driver_behind_inaccurate_nodes(
    mode, width
):
    # x_0 has modes at -mode and mode, and between them the block is too ill conditioned for the
    # nodes: the detector built the warp on one mode, and the run missed the other.
    target = _conditionally_gaussian(
        lambda v: np.logaddexp(-0.5 * (v - mode) ** 2, -0.5 * (v + mode) ** 2),
        lambda v: -v + mode * np.tanh(mode * v),
        lambda v: 32 * np.exp(-(v**2) / 8),
        lambda v: -8 * v * np.exp(-(v**2) / 8),
    )
    for seed in range(4):
        rng = np.random.default_rng(seed)
        points = np.column_stack([rng.normal(0, width, 8), rng.normal(0, 2, (8, 2))])
        warp = detect_gaussian_block_warp(target, points, rng=0)
        assert warp is None or (warp.nodes[0] < -mode and warp.nodes[-1] > mode)


@pytest.mark.parametrize("power", [0, -24, 24])
def test_detect_gaussian_block_warp_does_not_depend_on_the_units_of_its_block(power):
    # x_1 and x_2 are N(0, e^{x_0}) given x_0. A small unit of x_3, N(0, 1) alone, hid the
    # change of their curvature, and the detector found no driver.
    unit = 2.0**power

    def log_prob(x):
        squares = x[:, 1] ** 2 + x[:, 2] ** 2
        value = x[:, 0] ** 2 + np.exp(-x[:, 0]) * squares + (x[:, 3] / unit) ** 2
        return -0.5 * value - x[:, 0]

    def grad(x):
        scale = np.exp(-x[:, 0])
        first = -x[:, 0] - 1 + 0.5 * scale * (x[:, 1] ** 2 + x[:, 2] ** 2)
        return np.column_stack([first, -scale * x[:, 1], -scale * x[:, 2], -x[:, 3] / unit**2])

    points = 1.5 * np.random.default_rng(0).normal(size=(32, 4)) * [1, 1, 1, unit]
    target = Target(log_prob, grad=grad, vectorize=True)
    warp = detect_gaussian_block_warp(target, points, rng=0)
    assert warp is not None
    assert warp.driver == 0


def test_detect_polynomial_shear_costs_in_proportion_to_the_dimension():
    # A wide logistic regression gives nearly every pair of coordinates a quadratic response.
    d = 40
    rng = np.random.default_rng(3)
    design, labels = rng.normal(size=(30, d)) * 2 / np.sqrt(d), rng.random(30) < 0.5
    target = Target(
        lambda x: (
            np.sum(x @ design.T * labels - np.logaddexp(0, x @ design.T), axis=1)
            - 0.005 * np.sum(x**2, axis=1)
        ),
        grad=lambda x: (labels - special.expit(x @ design.T)) @ design - 0.01 * x,
        vectorize=True,
    )
    modes, covs = find_modes(target, initial.Normal(np.zeros(d), np.ones(d)), rng=0)
    before = target.n_grad
    detect_polynomial_shear(target, modes[0], np.linalg.inv(covs[0]), covs[0])
    assert target.n_grad - before <= 54 * d + 1
