import numpy as np
import pytest
from scipy import linalg, stats
from scipy.special import logsumexp

import references
from telescopic import Target, examples, sample
from telescopic.initial import Empirical, Normal, StudentT, as_initial, draw
from telescopic.kernels import MALA, Kernel, RandomWalk
from telescopic.tuning import find_modes, laplace_covariance, scan_step_size

# A correlated 5D Gaussian with condition number 100, shifted away from the origin.
_q, _ = np.linalg.qr(np.random.default_rng(11).standard_normal((5, 5)))
MEAN = np.array([1.5, -0.5, 0.8, -1.2, 0.3])
COV = _q @ np.diag(np.logspace(0, 2, 5)) @ _q.T
PRECISION = np.linalg.inv(COV)


def _gauss_log_prob(x):
    diff = x - MEAN
    return -0.5 * np.einsum("ij,jk,ik->i", diff, PRECISION, diff)


def _gauss_grad(x):
    return -(x - MEAN) @ PRECISION


GAUSS_GRAD = Target(_gauss_log_prob, grad=_gauss_grad, vectorize=True)
GAUSS_NO_GRAD = Target(_gauss_log_prob, vectorize=True)


def _bimodal_target(separation=6.0, weights=(0.6, 0.4), with_grad=True):
    centers = np.array([[-separation / 2, 0.0], [separation / 2, 0.0]])
    log_w = np.log(np.asarray(weights, dtype=np.float64))

    def log_prob(x):
        diff = x[:, None, :] - centers[None, :, :]
        terms = log_w[None, :] - 0.5 * np.sum(diff**2, axis=2)
        return logsumexp(terms, axis=1)

    def grad(x):
        diff = x[:, None, :] - centers[None, :, :]
        terms = log_w[None, :] - 0.5 * np.sum(diff**2, axis=2)
        resp = np.exp(terms - logsumexp(terms, axis=1, keepdims=True))
        return np.sum(resp[:, :, None] * (-diff), axis=1)

    return Target(log_prob, grad=grad if with_grad else None, vectorize=True), centers


# ---------------------------------------------------------------------------
# StudentT initial distribution
# ---------------------------------------------------------------------------


def test_student_t_single_component_full_and_diagonal_draws_are_valid():
    full = StudentT([1.0, -2.0], [[2.0, 0.5], [0.5, 1.0]], df=4)
    diag = StudentT([1.0, -2.0], [2.0, 1.0], df=4)
    for init in (full, diag):
        wrapped = as_initial(init)
        pt = draw(wrapped, np.random.default_rng(0), ndim=2)
        assert pt.shape == (2,)
        assert pt.dtype == np.float64
        assert np.all(np.isfinite(pt))
    assert "StudentT(mean=" in repr(full)


def test_student_t_single_component_moments_match_exact_values():
    mean = np.array([1.0, -1.5])
    scale = np.array([[2.0, 0.6], [0.6, 1.0]])
    df = 6.0
    init = StudentT(mean, scale, df=df)
    rng = np.random.default_rng(17)
    n = 40_000
    draws = np.array([init.rvs(random_state=rng) for _ in range(n)])
    expected_cov = scale * df / (df - 2.0)
    np.testing.assert_allclose(draws.mean(axis=0), mean, atol=5 * np.sqrt(expected_cov[0, 0] / n))
    np.testing.assert_allclose(np.cov(draws.T), expected_cov, rtol=0.06, atol=0.06)


def test_student_t_has_heavier_tails_than_normal():
    rng_t = np.random.default_rng(3)
    rng_n = np.random.default_rng(3)
    t_init = StudentT([0.0], [1.0], df=3)
    n_init = Normal([0.0], [1.0])
    t_draws = np.array([t_init.rvs(random_state=rng_t)[0] for _ in range(20_000)])
    n_draws = np.array([n_init.rvs(random_state=rng_n)[0] for _ in range(20_000)])
    assert np.quantile(np.abs(t_draws), 0.995) > 1.5 * np.quantile(np.abs(n_draws), 0.995)


def test_student_t_mixture_samples_components_according_to_weights():
    means = np.array([[-20.0, 0.0], [0.0, 0.0], [20.0, 0.0]])
    covs_full = np.stack([0.1 * np.eye(2), 0.1 * np.eye(2), 0.1 * np.eye(2)])
    covs_diag = np.full((3, 2), 0.1)
    weights = [1.0, 2.0, 5.0]
    for covs in (covs_full, covs_diag):
        init = StudentT(means, covs, df=10, weights=weights)
        assert "3 components" in repr(init)
        np.testing.assert_allclose(init.weights, [0.125, 0.25, 0.625])
        rng = np.random.default_rng(5)
        draws = np.array([init.rvs(random_state=rng) for _ in range(4000)])
        dists = np.linalg.norm(draws[:, None, :] - means[None, :, :], axis=2)
        counts = np.bincount(np.argmin(dists, axis=1), minlength=3)
        expected = 4000 * init.weights
        assert stats.chisquare(counts, expected).pvalue > references.P_MIN


def test_student_t_mixture_default_weights_and_zero_weight_component():
    means = np.array([[-10.0], [10.0]])
    covs = np.array([[0.05], [0.05]])
    equal = StudentT(means, covs, df=5)
    np.testing.assert_allclose(equal.weights, [0.5, 0.5])

    # A zero-weight component must never be chosen, including at boundary u values.
    only_first = StudentT(means, covs, df=20, weights=[1.0, 0.0])
    rng = np.random.default_rng(7)
    draws = np.array([only_first.rvs(random_state=rng)[0] for _ in range(200)])
    assert np.all(draws < 0.0)

    class _FixedUniformRng:
        def __init__(self, u: float) -> None:
            self._u = u

        def random(self) -> float:
            return self._u

        def standard_normal(self, size: int) -> np.ndarray:
            return np.zeros(size)

        def chisquare(self, df: float) -> float:
            return df

    # Leading zero weight at u = 0.0 must select component 1, never component 0.
    leading_zero = StudentT([[-10.0], [10.0]], [[0.01], [0.01]], df=5, weights=[0.0, 1.0])
    np.testing.assert_array_equal(leading_zero.rvs(random_state=_FixedUniformRng(0.0)), [10.0])

    # Middle zero weight at boundary u = 0.5 must skip component 1 and select component 2.
    middle_zero = StudentT(
        [[-10.0], [0.0], [10.0]], [[0.01], [0.01], [0.01]], df=5, weights=[0.5, 0.0, 0.5]
    )
    np.testing.assert_array_equal(middle_zero.rvs(random_state=_FixedUniformRng(0.5)), [10.0])


def test_student_t_is_deterministic_and_does_not_alias_inputs():
    mean = np.array([[0.0, 1.0], [2.0, 3.0]])
    cov = np.stack([np.eye(2), 2.0 * np.eye(2)])
    weights = np.array([0.3, 0.7])
    init = StudentT(mean, cov, df=5, weights=weights)
    mean[0, 0], cov[0, 0, 0], weights[0] = 99.0, 99.0, 0.99
    np.testing.assert_array_equal(init.mean, [[0.0, 1.0], [2.0, 3.0]])
    np.testing.assert_array_equal(init.cov[0], np.eye(2))
    np.testing.assert_allclose(init.weights, [0.3, 0.7])

    a = init.rvs(random_state=np.random.default_rng(123))
    b = init.rvs(random_state=np.random.default_rng(123))
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(
    ("factory", "error", "message"),
    [
        (lambda: StudentT([0.0], [1.0], df=0), ValueError, "df must be in"),
        (lambda: StudentT([0.0], [1.0], df=-2.0), ValueError, "df must be in"),
        (lambda: StudentT([0.0], [1.0], df=np.inf), ValueError, "df must be in"),
        (lambda: StudentT([0.0], [1.0], df=True), TypeError, "df must be a real number"),
        (lambda: StudentT(np.zeros((1, 1, 1)), np.eye(1)), ValueError, "mean must have shape"),
        (lambda: StudentT(np.zeros((0, 2)), np.zeros((0, 2, 2))), ValueError, "K >= 1"),
        (lambda: StudentT(np.zeros((2, 0)), np.zeros((2, 0, 0))), ValueError, "d >= 1"),
        (lambda: StudentT([np.nan, 0.0], [1.0, 1.0]), ValueError, "mean must be finite"),
        (
            lambda: StudentT([[0.0, 1.0], [np.inf, 0.0]], [[1.0, 1.0], [1.0, 1.0]]),
            ValueError,
            "row 1",
        ),
        (lambda: StudentT([0.0, 0.0], np.eye(3)), ValueError, "cov must have shape"),
        (lambda: StudentT([0.0, 0.0], [[1.0, 2.0], [2.0, 1.0]]), ValueError, "positive definite"),
        (lambda: StudentT([[0.0, 0.0], [1.0, 1.0]], np.eye(2)), ValueError, "positive definite"),
        (
            lambda: StudentT([[0.0, 0.0], [1.0, 1.0]], np.ones((3, 2))),
            ValueError,
            "cov must have shape",
        ),
        (
            lambda: StudentT([[0.0, 0.0], [1.0, 1.0]], np.ones((2, 3, 3))),
            ValueError,
            "cov must have shape",
        ),
        (
            lambda: StudentT([[0.0, 0.0], [1.0, 1.0]], np.ones((2, 2, 2, 2))),
            ValueError,
            "cov must have shape",
        ),
        (
            lambda: StudentT([0.0, 0.0], [1.0, 1.0], weights=[0.5, 0.5]),
            ValueError,
            "weights must be",
        ),
        (
            lambda: StudentT([[0.0], [1.0]], [[1.0], [1.0]], weights=[0.0, 0.0]),
            ValueError,
            "weights must be",
        ),
        (
            lambda: StudentT([[0.0], [1.0]], [[1.0], [1.0]], weights=[-0.1, 1.0]),
            ValueError,
            "weights must be",
        ),
        (
            lambda: StudentT([[0.0], [1.0]], [[1.0], [1.0]], weights=[np.inf, 1.0]),
            ValueError,
            "weights must be",
        ),
    ],
)
def test_student_t_rejects_invalid_inputs(factory, error, message):
    with pytest.raises(error, match=message):
        factory()


# ---------------------------------------------------------------------------
# find_modes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target", [GAUSS_GRAD, GAUSS_NO_GRAD], ids=["grad", "no-grad"])
def test_find_modes_recovers_unimodal_rotated_gaussian(target):
    init = Normal(np.zeros(5), 4.0 * np.eye(5))
    modes, lps = find_modes(target, init, rng=0)
    assert modes.shape == (1, 5)
    assert lps.shape == (1,)
    np.testing.assert_allclose(modes[0], MEAN, atol=1e-2)
    np.testing.assert_allclose(lps[0], 0.0, atol=1e-3)


@pytest.mark.parametrize("with_grad", [True, False], ids=["grad", "no-grad"])
def test_find_modes_recovers_separated_modes_sorted_descending(with_grad):
    target, centers = _bimodal_target(separation=8.0, weights=(0.25, 0.75), with_grad=with_grad)
    init = Normal(np.zeros(2), np.diag([25.0, 4.0]))
    modes, lps = find_modes(target, init, rng=2, n_starts=12)
    assert modes.shape == (2, 2)
    assert lps[0] > lps[1]
    # Higher-weight mode is at (+4, 0), lower-weight mode at (-4, 0).
    np.testing.assert_allclose(modes[0], centers[1], atol=1e-2)
    np.testing.assert_allclose(modes[1], centers[0], atol=1e-2)


def test_find_modes_valley_check_rejects_shallow_bridge_and_keeps_deep_valley():
    # Two Gaussians at +-1.4 have a slight dip (~0.17) between them:
    # valley_drop=0.5 collapses them to one mode, while valley_drop=0.05 keeps both.
    target, _ = _bimodal_target(separation=2.8, weights=(0.5, 0.5), with_grad=True)
    starts = np.array([[-1.4, 0.0], [1.4, 0.0]])
    merged, _ = find_modes(
        target,
        Empirical(starts),
        rng=0,
        n_starts=6,
        min_separation=1.0,
        valley_drop=0.5,
    )
    split, _ = find_modes(
        target,
        Empirical(starts),
        rng=0,
        n_starts=6,
        min_separation=1.0,
        valley_drop=0.05,
    )
    assert len(merged) == 1
    assert len(split) == 2


def test_find_modes_filters_by_max_log_prob_drop_and_respects_max_modes():
    # log(0.99) - log(0.01) ~ 4.595 > 4.0: secondary mode dropped at default max_log_prob_drop=4.0,
    # kept when max_log_prob_drop=np.inf.
    target, _ = _bimodal_target(separation=8.0, weights=(0.99, 0.01), with_grad=True)
    starts = np.array([[-4.0, 0.0], [4.0, 0.0]])
    dropped, _ = find_modes(target, starts, rng=0, n_starts=8, max_log_prob_drop=4.0)
    kept, _ = find_modes(target, starts, rng=0, n_starts=8, max_log_prob_drop=np.inf)
    capped, _ = find_modes(
        target, starts, rng=0, n_starts=8, max_modes=1, max_log_prob_drop=np.inf
    )
    assert len(dropped) == 1
    assert len(kept) == 2
    assert len(capped) == 1


def test_find_modes_handles_partial_and_total_out_of_support_starts():
    def bounded_lp(x):
        inside = x[:, 0] > 0.0
        return np.where(inside, -0.5 * np.sum((x - 2.0) ** 2, axis=1), -np.inf)

    def bounded_grad(x):
        return -(x - 2.0)

    target = Target(bounded_lp, grad=bounded_grad, vectorize=True)
    mixed_starts = np.array([[-5.0, 0.0], [1.0, 1.0], [-3.0, 2.0], [3.0, 3.0]])
    modes, lps = find_modes(target, mixed_starts, rng=0, n_starts=6)
    np.testing.assert_allclose(modes[0], [2.0, 2.0], atol=1e-2)
    assert np.isfinite(lps[0])

    outside_only = np.array([[-5.0, 0.0], [-2.0, 1.0]])
    with pytest.raises(ValueError, match="all initial draws had -inf"):
        find_modes(target, outside_only, rng=0, n_starts=4)


def test_find_modes_is_deterministic_across_same_seed():
    target, _ = _bimodal_target(separation=8.0, weights=(0.4, 0.6), with_grad=True)
    init = Normal(np.zeros(2), 16.0 * np.eye(2))
    m1, lp1 = find_modes(target, init, rng=42)
    m2, lp2 = find_modes(target, init, rng=42)
    np.testing.assert_array_equal(m1, m2)
    np.testing.assert_array_equal(lp1, lp2)


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"n_starts": 0}, ValueError, "n_starts must be at least 1"),
        ({"max_modes": 0}, ValueError, "max_modes must be at least 1"),
        ({"max_iter": 0}, ValueError, "max_iter must be at least 1"),
        ({"min_separation": -1.0}, ValueError, "min_separation must be in"),
        ({"valley_drop": -0.1}, ValueError, "valley_drop must be in"),
        ({"max_log_prob_drop": -1.0}, ValueError, "max_log_prob_drop must be in"),
    ],
)
def test_find_modes_rejects_invalid_arguments(kwargs, error, message):
    with pytest.raises(error, match=message):
        find_modes(GAUSS_GRAD, Normal(np.zeros(5), np.eye(5)), rng=0, **kwargs)


def test_find_modes_rejects_non_target_or_gibbs_target():
    with pytest.raises(TypeError, match="Target"):
        find_modes(lambda x: 0.0, Normal([0.0], [1.0]))
    with pytest.raises(ValueError, match="log-density"):
        find_modes(Target(None), Normal([0.0], [1.0]))


# ---------------------------------------------------------------------------
# laplace_covariance
# ---------------------------------------------------------------------------


def test_laplace_covariance_recovers_exact_rotated_gaussian_with_grad():
    target = Target(_gauss_log_prob, grad=_gauss_grad, vectorize=True)
    mode = MEAN.copy()
    cov, hess = laplace_covariance(target, mode)
    assert target.n_log_prob == 2 * len(MEAN)
    assert target.n_grad == 2 * len(MEAN)
    np.testing.assert_array_equal(mode, MEAN)
    np.testing.assert_allclose(hess, PRECISION, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(cov, COV, rtol=1e-5, atol=1e-5)


def test_laplace_covariance_recovers_exact_rotated_gaussian_without_grad():
    target = Target(_gauss_log_prob, vectorize=True)
    cov, hess = laplace_covariance(target, MEAN, step=1e-3)
    d = len(MEAN)
    assert target.n_log_prob == 2 * d * d + 1
    assert target.n_grad == 0
    np.testing.assert_allclose(hess, PRECISION, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(cov, COV, rtol=1e-4, atol=1e-4)


def test_laplace_covariance_handles_saddle_flat_and_clipped_eigenvalues():
    # -log_prob = 0.5 * (1e6 * x0^2 + 1e-6 * x1^2 - 2 * x2^2 + 0 * x3^2)
    def lp(x):
        return -0.5 * (1e6 * x[:, 0] ** 2 + 1e-6 * x[:, 1] ** 2 - 2.0 * x[:, 2] ** 2)

    def grad(x):
        return np.column_stack([-1e6 * x[:, 0], -1e-6 * x[:, 1], 2.0 * x[:, 2], np.zeros(len(x))])

    target = Target(lp, grad=grad, vectorize=True)
    cov, hess = laplace_covariance(
        target, np.zeros(4), min_var=1e-3, max_var=100.0, fallback_var=2.5
    )
    np.testing.assert_allclose(np.diag(hess), [1e6, 1e-6, -2.0, 0.0], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.diag(cov), [1e-3, 100.0, 2.5, 2.5], rtol=1e-6)
    # Strictly positive definite.
    np.linalg.cholesky(cov)


def test_laplace_covariance_handles_out_of_support_probes_gracefully():
    # Support is x[:, 0] >= 0; probing at mode = [0, 0] puts x0 - step outside support.
    def lp(x):
        return np.where(x[:, 0] >= 0.0, -0.5 * np.sum(x**2, axis=1), -np.inf)

    def grad(x):
        return -x

    for target in (Target(lp, grad=grad, vectorize=True), Target(lp, vectorize=True)):
        cov, _ = laplace_covariance(target, [0.0, 0.0], fallback_var=3.0)
        np.linalg.cholesky(cov)
        assert cov[0, 0] == pytest.approx(3.0, rel=1e-6)
        assert cov[1, 1] == pytest.approx(1.0, rel=1e-4)

    # Mode completely outside support gives fallback_var * I without error.
    cov_out, hess_out = laplace_covariance(
        Target(lp, vectorize=True), [-5.0, 0.0], fallback_var=2.0
    )
    np.testing.assert_allclose(hess_out, np.zeros((2, 2)))
    np.testing.assert_allclose(cov_out, 2.0 * np.eye(2))


def test_laplace_covariance_handles_underflowing_step_without_warnings():
    # step=1e-200 underflows step**2 to 0.0; must fall back cleanly with zero warnings.
    for target in (GAUSS_NO_GRAD, GAUSS_GRAD):
        cov, _ = laplace_covariance(target, MEAN, step=1e-200, fallback_var=2.0)
        np.linalg.cholesky(cov)
        assert np.all(np.isfinite(cov))


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"step": 0.0}, ValueError, "step must be in"),
        ({"min_var": -1.0}, ValueError, "min_var must be in"),
        ({"min_var": 2.0, "max_var": 1.0}, ValueError, "max_var must be at least min_var"),
        ({"fallback_var": 0.0}, ValueError, "fallback_var must be in"),
    ],
)
def test_laplace_covariance_rejects_invalid_arguments(kwargs, error, message):
    with pytest.raises(error, match=message):
        laplace_covariance(GAUSS_GRAD, np.zeros(5), **kwargs)


def test_laplace_covariance_rejects_bad_target_and_mode():
    with pytest.raises(TypeError, match="Target"):
        laplace_covariance(lambda x: 0.0, [0.0])
    with pytest.raises(ValueError, match="log-density"):
        laplace_covariance(Target(None), [0.0])
    with pytest.raises(ValueError, match="mode must be finite"):
        laplace_covariance(GAUSS_GRAD, [np.nan, 0.0, 0.0, 0.0, 0.0])


# ---------------------------------------------------------------------------
# scan_step_size
# ---------------------------------------------------------------------------


def test_scan_step_size_selects_moderate_step_and_rejects_extremes():
    init = StudentT(MEAN, COV, df=4)
    eps = scan_step_size(
        lambda step: MALA(step, cov=COV),
        GAUSS_GRAD,
        init,
        COV,
        rng=0,
        candidates=[1e-4, 0.5, 1.0, 50.0],
    )
    assert eps in (0.5, 1.0)


def test_scan_step_size_default_grid_and_determinism():
    init = StudentT(MEAN, COV, df=4)
    eps1 = scan_step_size(lambda step: MALA(step, cov=COV), GAUSS_GRAD, init, COV, rng=7)
    eps2 = scan_step_size(lambda step: MALA(step, cov=COV), GAUSS_GRAD, init, COV, rng=7)
    assert eps1 == eps2
    assert 0.0 < eps1 < 5.0


def test_scan_step_size_works_with_gradient_free_kernel():
    init = Normal(MEAN, COV)
    eps = scan_step_size(
        lambda step: RandomWalk(COV, scale=step),
        GAUSS_NO_GRAD,
        init,
        COV,
        rng=3,
        candidates=[0.01, 1.0, 20.0],
        target_acceptance=0.234,
    )
    assert eps == 1.0


def test_scan_step_size_handles_diverging_and_collapsed_candidates_without_warnings():
    # A kernel whose step returns non-finite states for step_size > 10.
    class Explosive(Kernel):
        def __init__(self, step_size, cov):
            self.step_size = step_size
            self._inner = MALA(min(step_size, 1.0), cov=cov)

        @property
        def needs_grad(self):
            return True

        @property
        def ndim(self):
            return self._inner.ndim

        def step(self, target, state, draws):
            return self._inner.step(target, state, draws)

        def coupled_step(self, target, state_x, state_y, draws):
            if self.step_size > 10.0:
                bad_x = state_x.take(slice(None))
                bad_x.x = np.full_like(bad_x.x, np.nan)
                return bad_x, state_y
            return self._inner.coupled_step(target, state_x, state_y, draws)

    init = StudentT(MEAN, COV, df=4)
    eps = scan_step_size(
        lambda step: Explosive(step, COV),
        GAUSS_GRAD,
        init,
        COV,
        rng=0,
        candidates=[0.8, 50.0],
    )
    assert eps == 0.8

    # All candidates collapsed: falls back cleanly to a member of candidates.
    fallback = scan_step_size(
        lambda step: MALA(step, cov=COV),
        GAUSS_GRAD,
        init,
        COV,
        rng=0,
        candidates=[1e3, 2e3],
    )
    assert fallback in (1e3, 2e3)


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"n_pairs": 0}, ValueError, "n_pairs must be at least 1"),
        ({"n_steps": 0}, ValueError, "n_steps must be at least 1"),
        ({"target_acceptance": 1.2}, ValueError, "target_acceptance must be in"),
        ({"candidates": []}, ValueError, "candidates must be"),
        ({"candidates": [-0.5, 1.0]}, ValueError, "candidates must be"),
        ({"candidates": [np.nan]}, ValueError, "candidates must be"),
        ({"candidates": [[0.5, 1.0]]}, ValueError, "candidates must be"),
    ],
)
def test_scan_step_size_rejects_invalid_arguments(kwargs, error, message):
    with pytest.raises(error, match=message):
        scan_step_size(
            lambda step: MALA(step, cov=COV),
            GAUSS_GRAD,
            Normal(MEAN, COV),
            COV,
            rng=0,
            **kwargs,
        )


def test_scan_step_size_rejects_bad_kernel_factory_and_target():
    init = Normal(MEAN, COV)
    with pytest.raises(TypeError, match="kernel_at must be callable"):
        scan_step_size("not_callable", GAUSS_GRAD, init, COV, rng=0)
    with pytest.raises(TypeError, match="Kernel"):
        scan_step_size(lambda step: object(), GAUSS_GRAD, init, COV, rng=0)
    with pytest.raises(ValueError, match="needs the gradient"):
        scan_step_size(lambda step: MALA(step, cov=COV), GAUSS_NO_GRAD, init, COV, rng=0)
    with pytest.raises(ValueError, match="works in 2 dimensions"):
        scan_step_size(lambda step: MALA(step, cov=np.eye(2)), GAUSS_GRAD, init, COV, rng=0)


# ---------------------------------------------------------------------------
# End-to-end slow statistical unbiasedness test
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_laplace_tuned_mala_with_student_t_initial_is_unbiased():
    example = examples.gaussian(5)
    target = Target(example.log_prob, grad=example.grad, vectorize=True)
    modes, _ = find_modes(target, example.initial, rng=10)
    cov, _ = laplace_covariance(target, modes[0])
    # Whitened condition number of exact covariance vs Laplace estimate is near 1.
    eigs = linalg.eigh(example.cov, cov, eigvals_only=True)
    assert eigs.max() / eigs.min() < 1.05

    init = StudentT(modes[0], cov, df=4)
    step = scan_step_size(lambda eps: MALA(eps, cov=cov), target, init, cov, rng=11)
    kernel = MALA(step, cov=cov)
    truth = np.concatenate([example.mean, example.mean**2 + np.diag(example.cov)])

    def z_scores(n, rng):
        result = sample(
            example.log_prob,
            init,
            grad=example.grad,
            kernel=kernel,
            n_replicates=n,
            vectorize=True,
            rng=rng,
        )
        estimates = result.estimate(lambda x: np.column_stack([x, x**2]))
        return (estimates.value - truth) / estimates.standard_error

    references.assert_z_scores(z_scores, 400, seed=12)
