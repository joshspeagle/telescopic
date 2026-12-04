import numpy as np
import pytest
from scipy import integrate, special, stats

from references import P_MIN, assert_z_scores, dense
from telescopic import Target, examples, initial, sample
from telescopic.kernels import MALA, Independence, Mixture, MixtureStudentT, MultivariateT, State
from telescopic.testing import check_coupling, fixed_draws, random_draws


def _gmm_target(means, covs, weights, *, vectorize=True):
    means = np.asarray(means, dtype=np.float64)
    covs = np.asarray(covs, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    weights = weights / weights.sum()
    log_weights = np.log(weights)
    d = means.shape[1]
    precs = np.linalg.inv(covs)
    _, log_dets = np.linalg.slogdet(covs)
    log_norms = -0.5 * (d * np.log(2.0 * np.pi) + log_dets)

    def log_prob(x):
        x_arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        diffs = x_arr[:, None, :] - means[None, :, :]
        quad = np.einsum("nkd,kde,nke->nk", diffs, precs, diffs)
        terms = log_weights[None, :] + log_norms[None, :] - 0.5 * quad
        out = special.logsumexp(terms, axis=1)
        return out[0] if np.ndim(x) == 1 else out

    def grad(x):
        x_arr = np.atleast_2d(np.asarray(x, dtype=np.float64))
        diffs = x_arr[:, None, :] - means[None, :, :]
        quad = np.einsum("nkd,kde,nke->nk", diffs, precs, diffs)
        terms = log_weights[None, :] + log_norms[None, :] - 0.5 * quad
        log_z = special.logsumexp(terms, axis=1, keepdims=True)
        resp = np.exp(terms - log_z)
        comp_grads = -np.einsum("kde,nke->nkd", precs, diffs)
        out = np.einsum("ij,ijk->ik", resp, comp_grads)
        return out[0] if np.ndim(x) == 1 else out

    return Target(log_prob, grad=grad, vectorize=vectorize)


# Log-density normalization, exactness, and overflow safety.


@pytest.mark.parametrize("df", [None, 1, 5])
@pytest.mark.parametrize(
    "weights",
    [[0.25, 0.75], [1.0, 3.0], [0.0, 1.0]],
    ids=["normalized", "unnormalized", "zero-weight"],
)
def test_mixture_student_t_log_density_matches_scipy_logsumexp(df, weights):
    means = np.array([[0.5, -1.0, 2.0], [-2.0, 1.5, -0.5]])
    covs = np.array([dense(3), 1.7 * dense(3)])
    x = np.random.default_rng(10).standard_normal((12, 3))
    proposal = MixtureStudentT(means, covs, weights=weights, df=df)

    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    active_terms = []
    for wi, mu, cov in zip(w, means, covs, strict=True):
        if wi > 0:
            dist = (
                stats.multivariate_normal(mu, cov)
                if df is None
                else stats.multivariate_t(mu, cov, df=df)
            )
            active_terms.append(np.log(wi) + dist.logpdf(x))
    expected = special.logsumexp(np.column_stack(active_terms), axis=1)
    np.testing.assert_allclose(proposal.log_density(x), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("df", [None, 3, 5])
def test_mixture_student_t_log_density_integrates_to_one(df):
    proposal = MixtureStudentT(
        means=[[-3.5], [0.5], [4.0]],
        covs=[[[0.7]], [[2.0]], [[0.4]]],
        weights=[0.2, 0.5, 0.3],
        df=df,
    )
    total, _ = integrate.quad(
        lambda t: float(np.exp(proposal.log_density(np.array([[t]]))[0])),
        -np.inf,
        np.inf,
        epsabs=1e-10,
        epsrel=1e-10,
    )
    np.testing.assert_allclose(total, 1.0, rtol=1e-8, atol=1e-8)


def test_mixture_student_t_single_component_matches_multivariate_t():
    mean = np.array([1.2, -0.7])
    cov = np.array([[2.0, 0.4], [0.4, 0.9]])
    x = np.random.default_rng(11).standard_normal((10, 2))
    single = MultivariateT(mean, cov, df=5)
    mixture = MixtureStudentT([mean], [cov], df=5)
    np.testing.assert_array_equal(mixture.log_density(x), single.log_density(x))
    np.testing.assert_array_equal(mixture.mean, single.mean)


@pytest.mark.parametrize(
    ("scale", "distance"), [(1.0, 1e155), (1.0, 1e300), (1e-300, 1e5), (1e-300, 1e160)]
)
def test_mixture_student_t_log_density_is_finite_where_squared_distance_overflows(scale, distance):
    df = 5
    means = np.array([[0.0, 0.0], [1.0, -1.0]]) * np.sqrt(scale)
    covs = np.array(
        [
            scale * np.array([[2.0, 0.3], [0.3, 0.5]]),
            scale * np.array([[1.0, -0.2], [-0.2, 1.5]]),
        ]
    )
    weights = np.array([0.4, 0.6])
    proposal = MixtureStudentT(means, covs, weights=weights, df=df)

    points = np.array([[1.0, 0.5], [-0.3, 1.0], [0.0, 0.0]]) * distance
    points[2] = np.sqrt(scale) * np.array([0.3, 0.2])
    expected = special.logsumexp(
        np.column_stack(
            [
                np.log(w) + c.log_density(points)
                for w, c in zip(weights, proposal.components, strict=True)
            ]
        ),
        axis=1,
    )
    actual = proposal.log_density(points)
    assert np.all(np.isfinite(actual))
    np.testing.assert_allclose(actual, expected, rtol=1e-12)


def test_mixture_student_t_log_density_handles_infinite_coordinates_and_empty_batches():
    proposal = MixtureStudentT([[-2.0, 0.0], [2.0, 0.0]], [np.eye(2), 2.0 * np.eye(2)], df=5)
    points = np.array([[np.inf, 0.0], [-np.inf, 1.0], [np.nan, np.inf], [0.0, 0.0]])
    values = proposal.log_density(points)
    assert values[0] == -np.inf
    assert values[1] == -np.inf
    assert np.isnan(values[2])
    assert np.isfinite(values[3])

    empty = proposal.log_density(np.empty((0, 2)))
    assert empty.shape == (0,)
    assert empty.dtype == np.float64


# Sampling: oracle draw-for-draw, determinism, moments, and batch invariance.


@pytest.mark.parametrize("df", [None, 5])
def test_mixture_student_t_sample_matches_fixed_draws_oracle_and_is_deterministic(df):
    means = np.array([[-3.0, 1.0], [2.0, -1.0], [5.0, 4.0]])
    covs = np.array(
        [
            [[1.0, 0.2], [0.2, 0.8]],
            [[2.0, -0.3], [-0.3, 1.2]],
            [[0.5, 0.1], [0.1, 0.5]],
        ]
    )
    # Middle component has weight 0 and must never be selected, including at u = 0.25.
    weights = [0.25, 0.0, 0.75]
    proposal = MixtureStudentT(means, covs, weights=weights, df=df)

    rng = np.random.default_rng(21)
    n_normals = 2 if df is None else 2 + df
    normals = rng.standard_normal((4, n_normals))
    uniforms = np.array([[0.1], [0.25], [0.9], [1.0 - 1e-16]])

    draws_a = proposal.sample(fixed_draws(normals, uniforms))
    draws_b = proposal.sample(fixed_draws(normals, uniforms))
    np.testing.assert_array_equal(draws_a, draws_b)

    expected_idx = [0, 2, 2, 2]
    z = normals[:, :2]
    if df is not None:
        chi2 = np.sum(normals[:, 2:] ** 2, axis=1) / df
        z = z / np.sqrt(chi2)[:, None]
    expected = np.array(
        [means[k] + np.linalg.cholesky(covs[k]) @ z[i] for i, k in enumerate(expected_idx)]
    )
    np.testing.assert_allclose(draws_a, expected, rtol=1e-14, atol=1e-14)


def test_mixture_student_t_sample_handles_empty_draws():
    proposal = MixtureStudentT([[-1.0, 0.0], [1.0, 0.0]], [np.eye(2), np.eye(2)], df=5)
    draws = proposal.sample(random_draws(1, 0).subset(np.empty(0, dtype=np.intp)))
    assert draws.shape == (0, 2)
    assert draws.dtype == np.float64


@pytest.mark.parametrize("df", [None, 7])
def test_mixture_student_t_draws_have_the_exact_marginal_moments(df):
    means = np.array([[-2.5, 1.0], [1.5, -0.5], [3.0, 2.5]])
    covs = np.array(
        [
            [[1.0, 0.3], [0.3, 1.5]],
            [[0.8, -0.2], [-0.2, 0.6]],
            [[1.4, 0.5], [0.5, 1.1]],
        ]
    )
    weights = np.array([0.2, 0.5, 0.3])
    proposal = MixtureStudentT(means, covs, weights=weights, df=df)

    true_mean = np.sum(weights[:, None] * means, axis=0)
    np.testing.assert_allclose(proposal.mean, true_mean, rtol=1e-14)
    scale_factor = 1.0 if df is None else df / (df - 2)
    true_second = sum(
        w * (scale_factor * c + np.outer(m, m))
        for w, m, c in zip(weights, means, covs, strict=True)
    )
    true_cov = true_second - np.outer(true_mean, true_mean)

    def z_scores(n, rng):
        x = proposal.sample(random_draws(n, rng))
        mean_se = np.sqrt(np.diag(true_cov) / n)
        z_mean = (x.mean(axis=0) - true_mean) / mean_se
        centered = x - true_mean
        outer = centered[:, :, None] * centered[:, None, :]
        emp_cov = outer.mean(axis=0)
        cov_se = outer.std(axis=0, ddof=1) / np.sqrt(n)
        z_cov = (emp_cov - true_cov) / cov_se
        return np.concatenate([z_mean, z_cov.ravel()])

    assert_z_scores(z_scores, n=40_000, seed=31)


def test_mixture_student_t_leaves_caller_inputs_unchanged():
    means = np.array([[-1.0, 0.0], [1.0, 0.0]])
    covs = np.array([np.eye(2), 2.0 * np.eye(2)])
    weights = np.array([2.0, 3.0])
    m_copy, c_copy, w_copy = means.copy(), covs.copy(), weights.copy()

    proposal = MixtureStudentT(means, covs, weights=weights, df=5)
    np.testing.assert_array_equal(means, m_copy)
    np.testing.assert_array_equal(covs, c_copy)
    np.testing.assert_array_equal(weights, w_copy)

    means[:] = 999.0
    covs[:] = 999.0
    weights[:] = 999.0
    np.testing.assert_array_equal(proposal.means, m_copy)
    np.testing.assert_array_equal(proposal.covs, c_copy)
    np.testing.assert_allclose(proposal.weights, [0.4, 0.6])


def test_mixture_student_t_row_transitions_do_not_depend_on_the_batch():
    means = np.array([[-2.0, 0.5, -1.0], [2.5, -1.0, 1.5]])
    covs = np.array([dense(3), 1.4 * dense(3)])
    proposal = MixtureStudentT(means, covs, weights=[0.35, 0.65], df=5)
    target = _gmm_target(means, covs, [0.35, 0.65], vectorize=False)
    kernel = Independence(proposal)

    n, d = 16, 3
    rng = np.random.default_rng(42)
    x = rng.standard_normal((n, d))
    y = rng.standard_normal((n, d))
    normals = rng.standard_normal((n, d + 5))
    uniforms = rng.random((n, 2))

    def make_draws(rows):
        return fixed_draws(normals[rows], uniforms[rows])

    def run_rows(rows):
        sx = kernel.init_state(target, x[rows])
        sy = kernel.init_state(target, y[rows])
        moved, _ = kernel.step(target, sx, make_draws(rows))
        nx, ny = kernel.coupled_step(target, sx, sy, make_draws(rows))
        return np.stack([moved.x, nx.x, ny.x], axis=1)

    batch = run_rows(np.arange(n))
    alone = np.concatenate([run_rows(np.array([i])) for i in range(n)])
    np.testing.assert_array_equal(batch, alone)


# Coupling faithfulness, one-step marginals, and absorbing diagonal.


def test_independence_with_mixture_student_t_is_faithful_and_keeps_marginals():
    means = np.array([[-2.5, 0.0, 0.5], [2.5, -0.5, -0.5]])
    covs = np.array([dense(3), 1.3 * dense(3)])
    target = _gmm_target(means, covs, [0.4, 0.6])
    proposal = MixtureStudentT(means, 1.3 * covs, weights=[0.4, 0.6], df=5)
    kernel = Independence(proposal)
    assert kernel.ndim == 3

    x0 = np.array([-2.2, 0.3, 0.1])
    y0 = np.array([2.8, -0.9, -0.2])
    report = check_coupling(kernel, target, x0, y0, n=20_000, rng=51)
    assert report.passed(alpha=P_MIN), report
    assert report.stale == 0, report
    assert report.near_misses == 0, report
    assert report.met > 0, report


@pytest.mark.parametrize("gap", [0.0, 0.2, 6.0])
def test_independence_mixture_student_t_matches_exact_one_step_law_in_1d(gap):
    example = examples.mixture()
    target = Target(example.log_prob, vectorize=True)
    proposal = MixtureStudentT(means=[[-4.0], [4.0]], covs=[[[1.5]], [[1.5]]], df=5)
    kernel = Independence(proposal)

    n = 20_000
    x0, y0 = -3.5, -3.5 + gap
    sx = kernel.init_state(target, np.full((n, 1), x0))
    sy = kernel.init_state(target, np.full((n, 1), y0))
    nx, ny = kernel.coupled_step(target, sx, sy, random_draws(n, 61))

    grid = np.linspace(-25.0, 25.0, 60_001)
    grid_2d = grid[:, None]
    lp_grid = target.log_prob(grid_2d)
    lq_grid = proposal.log_density(grid_2d)
    q_grid = np.exp(lq_grid)

    for start, moved_samples in ((x0, nx.x[:, 0]), (y0, ny.x[:, 0])):
        s_arr = np.array([[start]])
        log_w_start = target.log_prob(s_arr)[0] - proposal.log_density(s_arr)[0]
        log_alpha = (lp_grid - lq_grid) - log_w_start
        density_move = q_grid * np.minimum(1.0, np.exp(np.minimum(0.0, log_alpha)))
        cdf = integrate.cumulative_trapezoid(density_move, grid, initial=0.0)
        stay = max(0.0, 1.0 - cdf[-1])
        stayed = moved_samples == start
        assert stats.binomtest(int(stayed.sum()), n, stay).pvalue > P_MIN
        assert (
            stats.kstest(
                moved_samples[~stayed], lambda t, c=cdf: np.interp(t, grid, c / c[-1])
            ).pvalue
            > P_MIN
        )


def test_independence_with_mixture_student_t_keeps_equal_states_equal():
    means = np.array([[-3.0, 0.0], [3.0, 0.0]])
    covs = np.array([np.eye(2), 1.5 * np.eye(2)])
    target = _gmm_target(means, covs, [0.4, 0.6])
    proposal = MixtureStudentT(means, 1.25 * covs, weights=[0.4, 0.6], df=5)
    kernel = Mixture([MALA(0.5, cov=np.eye(2)), Independence(proposal)], [0.4, 0.6])

    points = np.random.default_rng(71).standard_normal((40, 2))
    sx = kernel.init_state(target, points)
    sy = kernel.init_state(target, points.copy())
    for step in range(80):
        sx, sy = kernel.coupled_step(target, sx, sy, random_draws(40, step))
        np.testing.assert_array_equal(sx.x, sy.x)
        np.testing.assert_array_equal(sx.log_prob, sy.log_prob)
        np.testing.assert_array_equal(sx.grad, sy.grad)


# from_modes: Laplace weighting, finite-difference Hessians, and multimodal sampling.


def test_from_modes_recovers_laplace_weights_and_covariances_with_unequal_widths():
    # Mode 0 is narrower (sigma = 0.5) so its peak density is higher than mode 1
    # (sigma = 2.0) despite carrying less total mass (0.3 vs 0.7). Laplace weighting
    # includes 0.5 * log det(Sigma) and recovers the true 0.3 / 0.7 weights.
    means = np.array([[-6.0], [6.0]])
    covs = np.array([[[0.25]], [[4.0]]])
    true_weights = np.array([0.3, 0.7])
    target = _gmm_target(means, covs, true_weights)

    proposal = MixtureStudentT.from_modes(target, means, df=5, scale=1.25, weight_floor=0.0)
    np.testing.assert_allclose(proposal.weights, true_weights, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(proposal.covs, 1.25 * covs, rtol=1e-4, atol=1e-4)

    floored = MixtureStudentT.from_modes(target, means, df=5, scale=1.25, weight_floor=0.1)
    expected_floored = 0.9 * true_weights + 0.05
    np.testing.assert_allclose(floored.weights, expected_floored, rtol=1e-4, atol=1e-4)

    uniform = MixtureStudentT.from_modes(target, means, df=5, scale=1.25, weight_floor=1.0)
    np.testing.assert_allclose(uniform.weights, [0.5, 0.5], rtol=1e-12)


def test_from_modes_estimates_anisotropic_multidimensional_hessian_covariances():
    means = np.array([[-5.0, 2.0, -1.0], [4.0, -3.0, 2.0], [0.0, 6.0, 5.0]])
    cov0 = np.array([[1.2, 0.5, -0.2], [0.5, 0.8, 0.1], [-0.2, 0.1, 0.5]])
    cov1 = np.array([[2.0, -0.6, 0.4], [-0.6, 1.5, -0.3], [0.4, -0.3, 1.0]])
    cov2 = np.array([[0.4, 0.1, 0.0], [0.1, 0.6, 0.2], [0.0, 0.2, 0.9]])
    covs = np.array([cov0, cov1, cov2])
    true_weights = np.array([0.2, 0.5, 0.3])
    target = _gmm_target(means, covs, true_weights)

    proposal = MixtureStudentT.from_modes(target, means, scale=1.5, weight_floor=0.0)
    np.testing.assert_allclose(proposal.covs, 1.5 * covs, rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(proposal.weights, true_weights, rtol=1e-3, atol=1e-3)


def test_from_modes_uses_explicit_covs_without_evaluating_gradients():
    means = np.array([[-4.0, 0.0], [4.0, 0.0]])
    covs = np.array([[[0.5, 0.0], [0.0, 0.5]], [[2.0, 0.0], [0.0, 2.0]]])
    true_weights = np.array([0.25, 0.75])
    target = _gmm_target(means, covs, true_weights)

    proposal = MixtureStudentT.from_modes(
        target, means, covs=covs, df=None, scale=2.0, weight_floor=0.0
    )
    assert target.n_log_prob == 2
    assert target.n_grad == 0
    assert proposal.df is None
    np.testing.assert_allclose(proposal.covs, 2.0 * covs, rtol=1e-14)
    np.testing.assert_allclose(proposal.weights, true_weights, rtol=1e-5)


@pytest.mark.parametrize("sd", [1e-5, 1e4])
def test_from_modes_recovers_covariances_far_from_unit_scale(sd):
    # A fixed step, threshold or clip replaced these by the identity.
    target = Target(
        lambda x: -0.5 * np.sum(x**2, axis=1) / sd**2, lambda x: -x / sd**2, vectorize=True
    )
    proposal = MixtureStudentT.from_modes(target, [[0.0, 0.0]], scale=1.0)
    np.testing.assert_allclose(proposal.covs[0], sd**2 * np.eye(2), rtol=1e-6)


def _saddle(x):
    # Peaks at x_0 = +-3 and a saddle between them, at the origin.
    log_prob = np.logaddexp(-0.5 * (x[:, 0] - 3.0) ** 2, -0.5 * (x[:, 0] + 3.0) ** 2)
    weight = 1.0 / (1.0 + np.exp(-6.0 * x[:, 0]))
    grad_0 = -(x[:, 0] - 3.0) * weight - (x[:, 0] + 3.0) * (1.0 - weight)
    return log_prob - 0.5 * x[:, 1] ** 2, np.column_stack([grad_0, -x[:, 1]])


def _edge(x):
    # A mode on the edge x_0 = 0 of the support: half the probes are outside it.
    inside = x[:, 0] >= 0.0
    return np.where(inside, -0.5 * np.sum(x**2, axis=1), -np.inf), -x


@pytest.mark.parametrize("density", [_saddle, _edge], ids=["saddle", "edge"])
def test_from_modes_raises_where_the_negative_hessian_is_not_positive_definite(density):
    target = Target(lambda x: density(x)[0], lambda x: density(x)[1], vectorize=True)
    with pytest.raises(ValueError, match=r"at \[0.0, 0.0\] is not finite"):
        MixtureStudentT.from_modes(target, [[3.0, 0.0], [0.0, 0.0]])


def test_from_modes_names_the_mode_where_the_target_zeroes_a_gradient():
    # The gradient is NaN beyond x = 10, which the target counts and zeroes.
    target = Target(
        lambda x: -0.5 * np.sum((x - 5.0) ** 2, axis=1),
        lambda x: np.where(x > 10.0, np.nan, -(x - 5.0)),
        vectorize=True,
    )
    with pytest.raises(ValueError, match=r"at \[10.0\] is not finite"):
        MixtureStudentT.from_modes(target, [[5.0], [10.0]])


def test_from_modes_requires_covs_without_a_gradient():
    target = Target(lambda x: -0.5 * np.sum(x**2, axis=1), vectorize=True)
    with pytest.raises(ValueError, match="covs is required when target has no gradient"):
        MixtureStudentT.from_modes(target, [[0.0]])
    proposal = MixtureStudentT.from_modes(target, [[0.0]], covs=[[[2.0]]], scale=1.0)
    np.testing.assert_array_equal(proposal.covs, [[[2.0]]])


@pytest.mark.slow
def test_independence_mixture_student_t_is_unbiased_on_anisotropic_three_mode_target():
    means = np.array([[-5.0, 1.0, -2.0], [4.5, -2.0, 1.5], [0.5, 5.0, 4.0]])
    covs = np.array(
        [
            [[0.8, 0.3, -0.1], [0.3, 0.6, 0.2], [-0.1, 0.2, 0.5]],
            [[1.5, -0.4, 0.2], [-0.4, 1.2, -0.3], [0.2, -0.3, 0.9]],
            [[0.5, 0.1, 0.1], [0.1, 0.7, -0.1], [0.1, -0.1, 0.6]],
        ]
    )
    true_weights = np.array([0.45, 0.35, 0.20])
    target = _gmm_target(means, covs, true_weights)
    true_mean = np.sum(true_weights[:, None] * means, axis=0)
    true_second = np.sum(
        [w * (np.diag(c) + m**2) for w, m, c in zip(true_weights, means, covs, strict=True)],
        axis=0,
    )
    proposal = MixtureStudentT.from_modes(target, means, df=5, scale=1.25, weight_floor=0.1)
    kernel = Independence(proposal)
    init = initial.Normal(np.zeros(3), 16.0 * np.eye(3))

    def z_scores(n, rng):
        res = sample(
            target.log_prob,
            init,
            n_replicates=n,
            kernel=kernel,
            k=4,
            m=20,
            lag=1,
            vectorize=True,
            rng=rng,
        )
        mean_est = res.mean()
        sq_est = res.estimate(lambda x: x**2)
        mode0_est = res.estimate(lambda x: (x[:, 0] < -2.0).astype(np.float64))
        z_mean = (mean_est.value - true_mean) / mean_est.standard_error
        z_sq = (sq_est.value - true_second) / sq_est.standard_error
        z_mode0 = np.array([(mode0_est.value - true_weights[0]) / mode0_est.standard_error])
        return np.concatenate([z_mean, z_sq, z_mode0])

    assert_z_scores(z_scores, n=1_000, seed=202)


# Input validation.


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"means": "abc"}, TypeError, "means must be"),
        ({"means": [[0.0, 1.0], [2.0]]}, TypeError, "means must be"),
        ({"means": [0.0, 1.0]}, ValueError, "means must have shape"),
        ({"means": np.empty((0, 2))}, ValueError, "means must have shape"),
        ({"means": [[np.nan, 0.0], [1.0, 0.0]]}, ValueError, "means must be finite"),
        ({"covs": "abc"}, TypeError, "covs must be"),
        ({"covs": np.eye(2)}, ValueError, r"covs must have shape \(2, 2, 2\)"),
        (
            {"covs": [np.eye(2), [[1.0, 2.0], [2.0, 1.0]]]},
            ValueError,
            r"covs\[1\]: cov must be positive definite",
        ),
        (
            {"covs": [np.eye(2), [[1.0, 0.5], [0.0, 1.0]]]},
            ValueError,
            r"covs\[1\]: cov must be symmetric",
        ),
        ({"weights": ["a", "b"]}, TypeError, "weights must be"),
        ({"weights": [0.5]}, ValueError, "weights must be one finite"),
        ({"weights": [-0.1, 1.1]}, ValueError, "weights must be one finite"),
        ({"weights": [0.0, 0.0]}, ValueError, "weights must be one finite"),
        ({"weights": [np.nan, 1.0]}, ValueError, "weights must be one finite"),
        ({"weights": [1e308, 1e308]}, ValueError, "weights must be one finite"),
        ({"df": 0}, ValueError, "df must be at least 1"),
        ({"df": 1.5}, TypeError, "df must be"),
        ({"df": True}, TypeError, "df must be"),
    ],
)
def test_mixture_student_t_rejects_invalid_parameters(kwargs, error, message):
    defaults = {
        "means": np.array([[0.0, 0.0], [2.0, 0.0]]),
        "covs": np.array([np.eye(2), np.eye(2)]),
    }
    with pytest.raises(error, match=message):
        MixtureStudentT(**(defaults | kwargs))


@pytest.mark.parametrize(
    ("call", "error", "message"),
    [
        (
            lambda: MixtureStudentT.from_modes(lambda x: 0.0, [[0.0]]),
            TypeError,
            "target must be a Target instance",
        ),
        (
            lambda: MixtureStudentT.from_modes(Target(None), [[0.0]]),
            ValueError,
            "target must have a log_prob",
        ),
        (
            lambda: MixtureStudentT.from_modes(
                Target(
                    lambda x: np.where(x[:, 0] > 0, -0.5 * x[:, 0] ** 2, -np.inf), vectorize=True
                ),
                [[-1.0], [1.0]],
                covs=[[[1.0]], [[1.0]]],
            ),
            ValueError,
            r"target log_prob is -inf at modes\[0\]",
        ),
        (
            lambda: MixtureStudentT.from_modes(
                Target(lambda x: -0.5 * np.sum(x**2, axis=1), vectorize=True),
                [[0.0]],
                scale=0.0,
            ),
            ValueError,
            r"scale must be in \(0, inf\)",
        ),
        (
            lambda: MixtureStudentT.from_modes(
                Target(lambda x: -0.5 * np.sum(x**2, axis=1), vectorize=True),
                [[0.0]],
                scale=np.inf,
            ),
            ValueError,
            r"scale must be in \(0, inf\)",
        ),
        (
            lambda: MixtureStudentT.from_modes(
                Target(lambda x: -0.5 * np.sum(x**2, axis=1), vectorize=True),
                [[0.0]],
                weight_floor=-0.1,
            ),
            ValueError,
            r"weight_floor must be in \[0, 1\]",
        ),
        (
            lambda: MixtureStudentT.from_modes(
                Target(lambda x: -0.5 * np.sum(x**2, axis=1), vectorize=True),
                [[0.0]],
                weight_floor=1.2,
            ),
            ValueError,
            r"weight_floor must be in \[0, 1\]",
        ),
        (
            lambda: MixtureStudentT.from_modes(
                Target(lambda x: -0.5 * np.sum(x**2, axis=1), vectorize=True),
                [[0.0]],
                covs=np.eye(1),
            ),
            ValueError,
            r"covs must have shape \(1, 1, 1\)",
        ),
    ],
)
def test_from_modes_rejects_invalid_parameters(call, error, message):
    with pytest.raises(error, match=message):
        call()


def test_mixture_student_t_repr_and_state_cache_in_independence():
    proposal = MixtureStudentT([[-2.0, 0.0], [2.0, 0.0]], [np.eye(2), np.eye(2)], df=5)
    assert repr(proposal) == "MixtureStudentT(n_components=2, ndim=2, df=5)"
    # Verify Independence with a State carrying no cache still works.
    target = _gmm_target([[-2.0, 0.0], [2.0, 0.0]], [np.eye(2), np.eye(2)], [0.5, 0.5])
    kernel = Independence(proposal)
    pts = np.array([[0.0, 0.0], [1.0, -1.0]])
    bare = State(pts, target.log_prob(pts))
    moved, probs = kernel.step(target, bare, random_draws(2, 99))
    assert moved.x.shape == (2, 2)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_mixture_rvs_draws_the_mixture_as_an_initial_distribution():
    # Components far apart: the sign of a draw names its component. Within component j,
    # a t_5 draw has mean mu_j and variance 5/3 sigma_j^2.
    proposal = MixtureStudentT([[-20.0], [20.0]], [[[1.0]], [[4.0]]], weights=[0.3, 0.7], df=5)
    start = initial.as_initial(proposal)
    generator = np.random.default_rng(3)
    n = 20_000
    x = np.array([start.rvs(random_state=generator)[0] for _ in range(n)])
    right = x > 0
    p = 0.7
    assert abs(right.mean() - p) < 5 * np.sqrt(p * (1 - p) / n)
    for side, mean, variance in [(~right, -20.0, 5 / 3), (right, 20.0, 4 * 5 / 3)]:
        draws = x[side]
        assert abs(draws.mean() - mean) < 5 * np.sqrt(variance / len(draws))
        # A t_5 has excess kurtosis 6, so the sample variance over the exact one has
        # variance about (2 + 6) / n.
        assert abs(draws.var() / variance - 1) < 5 * np.sqrt(8 / len(draws))


@pytest.mark.parametrize("df", [5, None])
def test_multivariate_t_rvs_draws_the_covariance_of_its_scale_matrix(df):
    # The draws' covariance is cov * df / (df - 2), or cov for the Gaussian. A sample
    # variance of n draws has a relative standard deviation sqrt((2 + kappa) / n), with
    # kappa the excess kurtosis, 6 for a t_5 and 0 for a Gaussian; covariances have less.
    cov = np.array([[1.0, 0.9], [0.9, 1.81]])
    proposal = MultivariateT([1.0, -2.0], cov, df=df)
    generator = np.random.default_rng(4)
    n = 20_000
    x = np.array([proposal.rvs(random_state=generator) for _ in range(n)])
    largest = (1.0 if df is None else df / (df - 2)) * 1.81
    error = largest * np.sqrt((2.0 if df is None else 8.0) / n)
    np.testing.assert_allclose(np.cov(x.T), largest / 1.81 * cov, atol=5 * error)
    np.testing.assert_allclose(x.mean(axis=0), [1.0, -2.0], atol=5 * np.sqrt(largest / n))
