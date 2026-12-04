import numpy as np
import pytest
from scipy.special import expit

from references import assert_z_scores
from telescopic import Estimate, SignedMeasure, Target, examples, initial, kernels, sample
from telescopic.control_variates import (
    apply_control_variates,
    fit_control_weights,
    make_stein_field,
    pushforward_stein_field,
    stein_basis,
)


def _finite_difference_divergence(field, points, eps=1e-6):
    # Central-difference divergence of every basis vector field at points of shape (n, d).
    n, d = points.shape
    phi0, _ = field(points)
    q = phi0.shape[1]
    num_div = np.zeros((n, q), dtype=np.float64)
    for axis in range(d):
        shift = np.zeros(d, dtype=np.float64)
        shift[axis] = eps
        phi_plus, _ = field(points + shift)
        phi_minus, _ = field(points - shift)
        num_div += (phi_plus[:, :, axis] - phi_minus[:, :, axis]) / (2.0 * eps)
    return num_div


def _logistic_target(seed=0, n_obs=120, ndim=6):
    # Deterministic Bayesian logistic regression target with standard normal prior.
    rng = np.random.default_rng(seed)
    x_design = rng.standard_normal((n_obs, ndim)) / np.sqrt(ndim)
    beta_true = np.linspace(-0.8, 0.8, ndim)
    y_obs = (rng.uniform(size=n_obs) < expit(x_design @ beta_true)).astype(np.float64)

    def log_prob(beta):
        beta = np.asarray(beta, dtype=np.float64)
        logits = beta @ x_design.T
        log_lik = np.sum(y_obs * logits - np.logaddexp(0.0, logits), axis=-1)
        log_prior = -0.5 * np.sum(beta**2, axis=-1)
        return log_lik + log_prior

    def grad(beta):
        beta = np.asarray(beta, dtype=np.float64)
        probs = expit(beta @ x_design.T)
        return (y_obs - probs) @ x_design - beta

    return log_prob, grad


def test_stein_field_divergence_matches_finite_differences_across_all_basis_kinds():
    rng = np.random.default_rng(10)
    d = 3
    loc = np.array([0.4, -0.7, 1.2])
    a = rng.standard_normal((d, d))
    cov = a @ a.T + np.eye(d)
    q50 = loc + np.array([0.1, -0.2, 0.05])
    q90 = loc + np.array([1.5, 1.2, 1.8])

    # max_features=80 covers constant, linear, and every nonlinear basis template.
    field = make_stein_field(loc, cov, quantiles=(q50, q90), max_features=80)
    points = rng.standard_normal((10, d)) * 1.5 + loc
    points_copy = points.copy()
    phi, div_phi = field(points)

    np.testing.assert_array_equal(points, points_copy)
    assert phi.shape == (10, 75, d)
    assert div_phi.shape == (10, 75)
    num_div = _finite_difference_divergence(field, points)
    np.testing.assert_allclose(div_phi, num_div, rtol=1e-4, atol=1e-5)


def test_bounded_stein_field_omits_polynomials_and_stays_bounded():
    rng = np.random.default_rng(11)
    d = 2
    loc = np.zeros(d)
    cov = np.array([[1.0, 0.6], [0.6, 1.5]])

    bounded = make_stein_field(loc, cov, allow_unbounded_poly=False, max_features=60)
    unbounded = make_stein_field(loc, cov, allow_unbounded_poly=True, max_features=60)

    probe = rng.standard_normal((8, d))
    _, div_b = bounded(probe)
    np.testing.assert_allclose(
        div_b, _finite_difference_divergence(bounded, probe), rtol=1e-4, atol=1e-5
    )

    far = np.array([[50.0, -50.0], [-40.0, 45.0]])
    phi_b, _ = bounded(far)
    phi_u, _ = unbounded(far)
    # Nonlinear columns start at index 2 * d: bounded stays O(1), unbounded grows cubically.
    assert np.max(np.abs(phi_b[:, 2 * d :, :])) < 10.0
    assert np.max(np.abs(phi_u[:, 2 * d :, :])) > 1e4


@pytest.mark.parametrize("max_features", [1, 3, 4, 7])
def test_stein_field_honors_max_features_below_and_above_2d(max_features):
    d = 3
    field = make_stein_field(np.zeros(d), np.eye(d), max_features=max_features)
    points = np.ones((4, d))
    phi, div_phi = field(points)
    assert phi.shape == (4, max_features, d)
    assert div_phi.shape == (4, max_features)
    np.testing.assert_allclose(
        div_phi, _finite_difference_divergence(field, points), rtol=1e-4, atol=1e-5
    )


def test_pushforward_stein_field_matches_finite_differences_and_stein_identity_for_shear():
    # Volume-preserving quadratic shear: x_0 = u_0, x_1 = u_1 + a u_0^2 + b u_0, x_2 = u_2.
    a_coef, b_coef = 0.35, -0.25

    def u_to_x(u):
        x = u.copy()
        x[:, 1] += a_coef * u[:, 0] ** 2 + b_coef * u[:, 0]
        return x

    def x_to_u(x):
        u = x.copy()
        u[:, 1] -= a_coef * x[:, 0] ** 2 + b_coef * x[:, 0]
        return u

    def pushforward_fn(u, psi, div_psi):
        phi = psi.copy()
        deriv = (2.0 * a_coef * u[:, 0] + b_coef)[:, None]
        phi[:, :, 1] += deriv * psi[:, :, 0]
        return phi, div_psi.copy()

    field_u = make_stein_field(np.zeros(3), np.eye(3), max_features=20)
    field_x = pushforward_stein_field(field_u, x_to_u, pushforward_fn)

    rng = np.random.default_rng(12)
    u_pts = rng.standard_normal((8, 3))
    x_pts = u_to_x(u_pts)
    phi_x, div_x = field_x(x_pts)

    np.testing.assert_allclose(
        div_x, _finite_difference_divergence(field_x, x_pts), rtol=1e-4, atol=1e-5
    )

    # Exact Stein identity A_pi phi(x) == A_{pi_tilde} psi(u) on a banana-like density.
    def grad_log_pi_x(x):
        gx = np.zeros_like(x)
        r = x[:, 1] - a_coef * x[:, 0] ** 2 - b_coef * x[:, 0]
        gx[:, 0] = -x[:, 0] + 4.0 * r * (2.0 * a_coef * x[:, 0] + b_coef)
        gx[:, 1] = -4.0 * r
        gx[:, 2] = -2.0 * x[:, 2]
        return gx

    def grad_log_pi_u(u):
        return np.column_stack([-u[:, 0], -4.0 * u[:, 1], -2.0 * u[:, 2]])

    psi_u, div_u = field_u(u_pts)
    stein_x = np.einsum("nqd,nd->nq", phi_x, grad_log_pi_x(x_pts)) + div_x
    stein_u = np.einsum("nqd,nd->nq", psi_u, grad_log_pi_u(u_pts)) + div_u
    np.testing.assert_allclose(stein_x, stein_u, rtol=1e-11, atol=1e-11)


def test_pushforward_stein_field_matches_liouville_divergence_for_exponential_funnel():
    # Non-volume-preserving exponential scale warp: x_0 = u_0, x_j = u_j * exp(gamma_j * u_0).
    gamma = np.array([0.0, 0.5, -0.3])
    sum_gamma = float(np.sum(gamma))

    def u_to_x(u):
        scale = np.exp(u[:, :1] * gamma[None, :])
        x = u * scale
        x[:, 0] = u[:, 0]
        return x

    def x_to_u(x):
        inv_scale = np.exp(-x[:, :1] * gamma[None, :])
        u = x * inv_scale
        u[:, 0] = x[:, 0]
        return u

    def pushforward_fn(u, psi, div_psi):
        scale = np.exp(u[:, :1] * gamma[None, :])
        x = u * scale
        phi = psi.copy()
        for j in (1, 2):
            phi[:, :, j] = (
                psi[:, :, j] * scale[:, None, j] + psi[:, :, 0] * (gamma[j] * x[:, j])[:, None]
            )
        div_phi = div_psi + psi[:, :, 0] * sum_gamma
        return phi, div_phi

    field_u = make_stein_field(np.zeros(3), np.eye(3), max_features=20)
    field_x = pushforward_stein_field(field_u, x_to_u, pushforward_fn)

    rng = np.random.default_rng(13)
    u_pts = rng.standard_normal((8, 3)) * 0.8
    x_pts = u_to_x(u_pts)
    phi_x, div_x = field_x(x_pts)

    np.testing.assert_allclose(
        div_x, _finite_difference_divergence(field_x, x_pts), rtol=1e-4, atol=1e-5
    )

    # Pullback target u ~ N(0, I) gives pi(x) = N(x_0; 0, 1) prod_j N(x_j; 0, exp(2 gamma_j x_0)).
    def grad_log_pi_x(x):
        inv_var = np.exp(-2.0 * x[:, :1] * gamma[None, :])
        gx = -x * inv_var
        gx[:, 0] = -x[:, 0] + np.sum(gamma[1:] * (x[:, 1:] ** 2 * inv_var[:, 1:] - 1.0), axis=1)
        return gx

    psi_u, div_u = field_u(u_pts)
    stein_x = np.einsum("nqd,nd->nq", phi_x, grad_log_pi_x(x_pts)) + div_x
    stein_u = np.einsum("nqd,nd->nq", psi_u, -u_pts) + div_u
    np.testing.assert_allclose(stein_x, stein_u, rtol=1e-11, atol=1e-11)


def test_stein_basis_exact_gaussian_identities_and_deduplication():
    example = examples.gaussian(3, rho=0.7)
    target = Target(example.log_prob, example.grad, vectorize=True)
    rng = np.random.default_rng(14)
    chol = np.linalg.cholesky(example.cov)
    unique_pts = rng.standard_normal((5, 3)) @ chol.T
    # Repeat atoms to confirm deduplication avoids redundant gradient calls.
    atoms = np.vstack([unique_pts, unique_pts[:3]])
    weights = np.array([0.2, 0.3, 0.5, 0.4, 0.6, 0.0, 0.0, 0.0])
    replicate = np.array([0, 0, 0, 1, 1, 1, 1, 1])
    measure = SignedMeasure(atoms, weights, replicate, n_replicates=2)

    field = make_stein_field(example.mean, example.cov, max_features=6)
    z = stein_basis(target, measure, field)

    assert target.n_grad == 5
    # On N(mu, Sigma): A_pi(Sigma[:, j]) = -(x_j - mu_j), A_pi((x_j - mu_j) Sigma[:, j]) =
    # Sigma_jj - (x_j - mu_j)^2.
    expected_score = -measure.per_replicate(lambda x: x - example.mean)
    expected_linear = np.diag(example.cov) - measure.per_replicate(
        lambda x: (x - example.mean) ** 2
    )
    np.testing.assert_allclose(z[:, :3], expected_score, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(z[:, 3:6], expected_linear, rtol=1e-12, atol=1e-12)


def test_stein_basis_handles_empty_signed_measure():
    example = examples.gaussian(2, rho=0.5)
    target = Target(example.log_prob, example.grad, vectorize=True)
    measure = SignedMeasure(
        np.zeros((0, 2)), np.zeros(0), np.zeros(0, dtype=np.int64), n_replicates=3
    )
    field = make_stein_field(example.mean, example.cov, max_features=5)
    z = stein_basis(target, measure, field)
    assert z.shape == (3, 5)
    np.testing.assert_array_equal(z, 0.0)


def test_stein_basis_chunked_evaluation_matches_direct_evaluation():
    # At d=40 with 400 unique atoms, block = 2**19 // 1600 = 327 exercises multi-block stacking.
    rng = np.random.default_rng(140)
    d = 40
    atoms = rng.standard_normal((400, d))
    weights = np.full(400, 0.1)
    replicate = np.repeat(np.arange(40), 10)
    measure = SignedMeasure(atoms, weights, replicate, n_replicates=40)
    target = Target(
        lambda x: -0.5 * np.sum(x**2, axis=-1),
        lambda x: -x,
        vectorize=True,
    )
    field = make_stein_field(np.zeros(d), np.eye(d), max_features=2 * d)
    z = stein_basis(target, measure, field)
    expected_score = -measure.per_replicate(lambda x: x)
    expected_linear = 1.0 - measure.per_replicate(lambda x: x**2)
    np.testing.assert_allclose(z[:, :d], expected_score, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(z[:, d : 2 * d], expected_linear, rtol=1e-12, atol=1e-12)


def test_stein_basis_has_zero_expectation_on_gaussian_target():
    example = examples.gaussian(3, rho=0.75)
    chol = np.linalg.cholesky(example.cov)
    field = make_stein_field(example.mean, example.cov, max_features=40)

    def z_scores(n, rng):
        draws = rng.standard_normal((n, 3)) @ chol.T
        measure = SignedMeasure(draws, np.ones(n), np.arange(n), n_replicates=n)
        target = Target(example.log_prob, example.grad, vectorize=True)
        z = stein_basis(target, measure, field)
        se = np.std(z, axis=0, ddof=1) / np.sqrt(n)
        return np.mean(z, axis=0) / se

    assert_z_scores(z_scores, n=4000, seed=15)


def test_apply_control_variates_preserves_exact_unbiasedness_and_calibrated_variance():
    # Even an aggressively overfitting custom fitter preserves exact E[h_cv] = E[h]
    # under strict K-fold cross-fitting, and the default fitter maintains calibrated SEs.
    true_mean = np.array([1.5, -0.75])

    def generate_pair(rng, r_count):
        z = rng.standard_normal((r_count, 6))
        noise = rng.standard_normal((r_count, 2)) * 0.4
        signal = np.column_stack([1.2 * z[:, 0] - 0.5 * z[:, 1], 0.9 * z[:, 2] + 0.3 * z[:, 3]])
        h = true_mean + signal + noise
        return h, z

    def ols_fitter(z_tr, h_tr):
        beta, _, _, _ = np.linalg.lstsq(z_tr, h_tr - h_tr.mean(axis=0), rcond=None)
        return beta

    def unbiased_z(n_trials, rng):
        errs_default = np.empty((n_trials, 2))
        errs_ols = np.empty((n_trials, 2))
        z_ratios = np.empty((n_trials, 2))
        for i in range(n_trials):
            h, z = generate_pair(rng, 24)
            est_def = apply_control_variates(h, z, n_folds=4)
            est_ols = apply_control_variates(h, z, n_folds=4, fitter=ols_fitter)
            errs_default[i] = est_def.value - true_mean
            errs_ols[i] = est_ols.value - true_mean
            z_ratios[i] = errs_default[i] / est_def.standard_error

        # Check calibration of reported standard errors on the default fitter.
        z_rms = float(np.sqrt(np.mean(z_ratios**2)))
        assert 0.8 <= z_rms <= 1.25

        all_errs = np.hstack([errs_default, errs_ols])
        return all_errs.mean(axis=0) / (all_errs.std(axis=0, ddof=1) / np.sqrt(n_trials))

    assert_z_scores(unbiased_z, n=300, seed=16)


def test_apply_control_variates_isolates_folds_and_does_not_mutate_inputs():
    rng = np.random.default_rng(17)
    r_count = 16
    z = rng.standard_normal((r_count, 4))
    h_2d = 2.0 * z[:, :2] + 0.1 * rng.standard_normal((r_count, 2))
    h_1d = 2.0 * z[:, 0] + 0.1 * rng.standard_normal(r_count)
    h_2d_orig, z_orig = h_2d.copy(), z.copy()

    seen_sizes = []

    def spy_fitter(z_tr, h_tr):
        assert not z_tr.flags.writeable
        assert not h_tr.flags.writeable
        seen_sizes.append(len(z_tr))
        return fit_control_weights(z_tr, h_tr)

    est_2d = apply_control_variates(h_2d, z, n_folds=4, fitter=spy_fitter)
    est_1d = apply_control_variates(h_1d, z, n_folds=4)

    assert isinstance(est_2d, Estimate)
    assert isinstance(est_1d, Estimate)
    assert seen_sizes == [12, 12, 12, 12]
    assert est_2d.value.shape == (2,)
    assert est_2d.replicates.shape == (r_count, 2)
    assert est_2d.interval.shape == (2, 2)
    assert est_1d.value.shape == ()
    assert est_1d.replicates.shape == (r_count,)
    assert est_1d.interval.shape == (2,)
    np.testing.assert_array_equal(h_2d, h_2d_orig)
    np.testing.assert_array_equal(z, z_orig)


def test_fit_control_weights_edge_cases_and_ndim_grouping():
    rng = np.random.default_rng(18)
    # Fewer than 4 rows or zero columns returns zeros cleanly.
    np.testing.assert_array_equal(
        fit_control_weights(rng.standard_normal((3, 4)), rng.standard_normal((3, 2))),
        np.zeros((4, 2)),
    )
    np.testing.assert_array_equal(
        fit_control_weights(np.zeros((10, 0)), rng.standard_normal(10)),
        np.zeros(0),
    )
    # Constant z columns or constant h columns produce zero weights without warning.
    z_const = np.ones((12, 3))
    h_var = rng.standard_normal((12, 2))
    np.testing.assert_array_equal(fit_control_weights(z_const, h_var), np.zeros((3, 2)))
    z_var = rng.standard_normal((12, 3))
    h_const = np.full((12, 2), 5.0)
    np.testing.assert_array_equal(fit_control_weights(z_var, h_const), np.zeros((3, 2)))

    # Explicit ndim grouping matches stacked [x, x^2] observables.
    z_stacked = rng.standard_normal((40, 8))
    h_stacked = np.column_stack(
        [
            1.5 * z_stacked[:, 0],
            -2.0 * z_stacked[:, 1],
            0.8 * z_stacked[:, 2],
            1.2 * z_stacked[:, 3],
        ]
    )
    beta = fit_control_weights(z_stacked, h_stacked, ndim=2)
    np.testing.assert_allclose(
        [beta[0, 0], beta[1, 1], beta[2, 2], beta[3, 3]],
        [1.5, -2.0, 0.8, 1.2],
        atol=1e-2,
    )


def test_stein_control_variates_sharply_reduce_variance_on_correlated_gaussian():
    example = examples.gaussian(5, rho=0.9)
    kernel = kernels.MALA(step_size=0.9, cov=example.cov)
    result = sample(
        example.log_prob,
        example.initial,
        grad=example.grad,
        kernel=kernel,
        n_replicates=48,
        k=5,
        m=25,
        lag=5,
        vectorize=True,
        rng=20,
    )
    target = Target(example.log_prob, example.grad, vectorize=True)
    field = make_stein_field(example.mean, example.cov)
    z = stein_basis(target, result.measure, field)

    plain = result.mean()
    adjusted = apply_control_variates(plain.replicates, z)

    plain_var = float(np.mean(np.var(plain.replicates, axis=0, ddof=1)))
    cv_var = float(np.mean(np.var(adjusted.replicates, axis=0, ddof=1)))
    assert cv_var < 1e-4 * plain_var

    # Also verify strong variance reduction on second moments.
    plain_sq = result.estimate(lambda x: x**2)
    adjusted_sq = apply_control_variates(plain_sq.replicates, z)
    plain_sq_var = float(np.mean(np.var(plain_sq.replicates, axis=0, ddof=1)))
    cv_sq_var = float(np.mean(np.var(adjusted_sq.replicates, axis=0, ddof=1)))
    assert cv_sq_var < 1e-3 * plain_sq_var


@pytest.mark.slow
def test_stein_control_variates_reduce_variance_on_logistic_posterior():
    log_prob, grad = _logistic_target(seed=30, n_obs=120, ndim=6)
    init = initial.Normal(np.zeros(6), np.eye(6))
    result = sample(
        log_prob,
        init,
        grad=grad,
        kernel=kernels.MALA(),
        n_replicates=64,
        vectorize=True,
        rng=31,
    )
    target = Target(log_prob, grad, vectorize=True)
    # Use a fixed prior-centered Gaussian proxy so the Stein field is independent of the run.
    field = make_stein_field(np.zeros(6), 0.25 * np.eye(6))
    z = stein_basis(target, result.measure, field)

    plain = result.mean()
    adjusted = apply_control_variates(plain.replicates, z)

    plain_var = float(np.mean(np.var(plain.replicates, axis=0, ddof=1)))
    cv_var = float(np.mean(np.var(adjusted.replicates, axis=0, ddof=1)))
    assert cv_var < 0.25 * plain_var

    # Verify agreement between plain and adjusted estimates within combined standard error.
    combined_se = np.hypot(plain.standard_error, adjusted.standard_error)
    assert np.all(np.abs(adjusted.value - plain.value) < 4.0 * combined_se)


@pytest.mark.parametrize(
    ("call", "error", "match"),
    [
        (lambda: make_stein_field("bad", np.eye(2)), TypeError, "loc must be"),
        (
            lambda: make_stein_field([0.0, 0.0], [[1.0, 2.0], [2.0, 1.0]]),
            ValueError,
            "positive definite",
        ),
        (lambda: make_stein_field([0.0, 0.0], np.eye(2), quantiles="bad"), TypeError, "quantiles"),
        (
            lambda: make_stein_field([0.0, 0.0], np.eye(2), quantiles=([0.0, 0.0],)),
            ValueError,
            "quantiles",
        ),
        (
            lambda: make_stein_field([0.0, 0.0], np.eye(2), allow_unbounded_poly="yes"),
            TypeError,
            "allow_unbounded_poly",
        ),
        (
            lambda: make_stein_field([0.0, 0.0], np.eye(2), max_features=0),
            ValueError,
            "max_features",
        ),
        (
            lambda: make_stein_field([0.0, 0.0], np.eye(2))(np.zeros(2)),
            ValueError,
            "points must have shape",
        ),
        (
            lambda: make_stein_field([0.0, 0.0], np.eye(2))(np.zeros((3, 3))),
            ValueError,
            "points must have shape",
        ),
        (
            lambda: make_stein_field([0.0, 0.0], np.eye(2))(np.array([[0.0, np.nan]])),
            ValueError,
            "points must be finite",
        ),
        (
            lambda: pushforward_stein_field("bad", lambda x: x, lambda u, p, d: (p, d)),
            TypeError,
            "field_u must be callable",
        ),
        (
            lambda: pushforward_stein_field(
                make_stein_field([0.0], [[1.0]]), "bad", lambda u, p, d: (p, d)
            ),
            TypeError,
            "x_to_u must be callable",
        ),
        (
            lambda: pushforward_stein_field(make_stein_field([0.0], [[1.0]]), lambda x: x, "bad"),
            TypeError,
            "pushforward_fn must be callable",
        ),
        (
            lambda: pushforward_stein_field(
                make_stein_field([0.0], [[1.0]]),
                lambda x: np.zeros((len(x), 2)),
                lambda u, p, d: (p, d),
            )(np.zeros((2, 1))),
            ValueError,
            "x_to_u must return",
        ),
        (
            lambda: stein_basis(
                "not_a_target",
                SignedMeasure(np.zeros((2, 1)), np.ones(2), np.arange(2), 2),
                make_stein_field([0.0], [[1.0]]),
            ),
            TypeError,
            "target must be a Target instance",
        ),
        (
            lambda: stein_basis(
                Target(lambda x: -0.5 * np.sum(x**2, axis=-1), vectorize=True),
                SignedMeasure(np.zeros((2, 1)), np.ones(2), np.arange(2), 2),
                make_stein_field([0.0], [[1.0]]),
            ),
            ValueError,
            "target must have a gradient",
        ),
        (
            lambda: stein_basis(
                Target(
                    lambda x: -0.5 * np.sum(x**2, axis=-1),
                    lambda x: -x,
                    vectorize=True,
                ),
                "not_a_measure",
                make_stein_field([0.0], [[1.0]]),
            ),
            TypeError,
            "measures must be a SignedMeasure instance",
        ),
        (
            lambda: stein_basis(
                Target(
                    lambda x: -0.5 * np.sum(x**2, axis=-1),
                    lambda x: -x,
                    vectorize=True,
                ),
                SignedMeasure(np.zeros((2, 1)), np.ones(2), np.arange(2), 2),
                "not_callable",
            ),
            TypeError,
            "field must be callable",
        ),
        (
            lambda: stein_basis(
                Target(
                    lambda x: -0.5 * np.sum(x**2, axis=-1),
                    lambda x: -x,
                    vectorize=True,
                ),
                SignedMeasure(np.zeros((2, 1)), np.ones(2), np.arange(2), 2),
                lambda x: (np.zeros((len(x), 2)), np.zeros((len(x), 2))),
            ),
            ValueError,
            "field must return phi of shape",
        ),
        (
            lambda: stein_basis(
                Target(
                    lambda x: -0.5 * np.sum(x**2, axis=-1),
                    lambda x: -x,
                    vectorize=True,
                ),
                SignedMeasure(np.zeros((2, 1)), np.ones(2), np.arange(2), 2),
                lambda x: (np.zeros((len(x), 2, 1)), np.zeros((len(x), 3))),
            ),
            ValueError,
            "field must return div_phi of shape",
        ),
        (
            lambda: stein_basis(
                Target(
                    lambda x: -0.5 * np.sum(x**2, axis=-1),
                    lambda x: -x,
                    vectorize=True,
                ),
                SignedMeasure(np.zeros((2, 1)), np.ones(2), np.arange(2), 2),
                lambda x: (np.full((len(x), 1, 1), np.nan), np.zeros((len(x), 1))),
            ),
            ValueError,
            "non-finite",
        ),
        (
            lambda: fit_control_weights(np.zeros(5), np.zeros(5)),
            ValueError,
            "z_train must have shape",
        ),
        (
            lambda: fit_control_weights(np.zeros((5, 2)), np.zeros((4, 1))),
            ValueError,
            "same number of rows",
        ),
        (
            lambda: fit_control_weights(np.array([[np.nan]]), np.zeros(1)),
            ValueError,
            "z_train must be finite",
        ),
        (
            lambda: fit_control_weights(np.zeros((5, 2)), np.zeros((5, 1, 1))),
            ValueError,
            "h_train must have shape",
        ),
        (
            lambda: fit_control_weights(np.zeros((5, 2)), np.array([0.0, np.inf, 0.0, 0.0, 0.0])),
            ValueError,
            "h_train must be finite",
        ),
        (
            lambda: fit_control_weights(np.zeros((5, 2)), np.zeros(5), ndim=0),
            ValueError,
            "ndim must be at least 1",
        ),
        (
            lambda: apply_control_variates(np.zeros((4, 1, 1)), np.zeros((4, 2))),
            ValueError,
            "h_replicates must have shape",
        ),
        (
            lambda: apply_control_variates(np.array([0.0, np.nan, 0.0, 0.0]), np.zeros((4, 2))),
            ValueError,
            "h_replicates must be finite",
        ),
        (
            lambda: apply_control_variates(np.zeros((4, 2)), np.zeros(4)),
            ValueError,
            "z_replicates must have shape",
        ),
        (
            lambda: apply_control_variates(
                np.zeros((4, 2)), np.array([[0.0], [np.inf], [0.0], [0.0]])
            ),
            ValueError,
            "z_replicates must be finite",
        ),
        (
            lambda: apply_control_variates(np.zeros((4, 2)), np.zeros((5, 2))),
            ValueError,
            "same number of replicates",
        ),
        (
            lambda: apply_control_variates(np.zeros((3, 2)), np.zeros((3, 2)), n_folds=4),
            ValueError,
            "at least n_folds = 4",
        ),
        (
            lambda: apply_control_variates(np.zeros((4, 2)), np.zeros((4, 2)), n_folds=1),
            ValueError,
            "n_folds must be at least 2",
        ),
        (
            lambda: apply_control_variates(np.zeros((4, 2)), np.zeros((4, 2)), level=1.0),
            ValueError,
            "level must be in",
        ),
        (
            lambda: apply_control_variates(np.zeros((4, 2)), np.zeros((4, 2)), fitter="bad"),
            TypeError,
            "fitter must be callable or None",
        ),
        (
            lambda: apply_control_variates(
                np.zeros((4, 2)), np.zeros((4, 3)), fitter=lambda z, h: np.zeros((2, 2))
            ),
            ValueError,
            "fitter must return weights of shape",
        ),
        (
            lambda: apply_control_variates(
                np.zeros((4, 2)), np.zeros((4, 3)), fitter=lambda z, h: np.full((3, 2), np.nan)
            ),
            ValueError,
            "non-finite weights",
        ),
    ],
)
def test_control_variates_validate_inputs(call, error, match):
    with pytest.raises(error, match=match):
        call()
