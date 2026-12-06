import numpy as np
import pytest
from scipy import stats

from telescopic import Result, Target, sample
from telescopic.control_variates import (
    _cross_fit,
    _guarded_least_squares,
    control_variate_estimate,
)
from telescopic.kernels import MALA, RandomWalk
from telescopic.warnings import InputWarning
from telescopic.warps import Pullback, Warp


class LogWarp(Warp):
    # x = e^u in every coordinate, onto (0, inf)^d.
    def __init__(self, ndim):
        self._ndim = ndim

    @property
    def ndim(self):
        return self._ndim

    def u_to_x(self, u):
        return np.exp(np.asarray(u, dtype=float))

    def x_to_u(self, x):
        return np.log(np.asarray(x, dtype=float))

    def log_det_jacobian(self, u):
        return np.asarray(u, dtype=float).sum(axis=1)

    def grad_x_to_grad_u(self, x, grad_x):
        return np.asarray(x) * np.asarray(grad_x) + 1.0


def gamma_log_prob(x, a=1.5):
    with np.errstate(divide="ignore", invalid="ignore"):
        lp = np.sum((a - 1) * np.log(x) - x, axis=1)
    return np.where(np.all(x > 0, axis=1), lp, -np.inf)


def gamma_grad(x, a=1.5):
    return (a - 1) / x - 1.0


def gaussian_log_prob(x):
    return -0.5 * np.sum((x - 1.0) ** 2, axis=1)


def gaussian_grad(x):
    return -(x - 1.0)


def gaussian_run(n_replicates=24, rng=0):
    result = sample(
        gaussian_log_prob,
        lambda g: g.normal(size=2),
        grad=gaussian_grad,
        n_replicates=n_replicates,
        vectorize=True,
        rng=rng,
    )
    return result, Target(gaussian_log_prob, gaussian_grad, vectorize=True)


def gamma_run(n_replicates=24, rng=0):
    result = sample(
        gamma_log_prob,
        lambda g: np.exp(g.normal(size=1)),
        grad=gamma_grad,
        kernel=Pullback(RandomWalk(), LogWarp(1)),
        n_replicates=n_replicates,
        vectorize=True,
        rng=rng,
    )
    return result, Target(gamma_log_prob, gamma_grad, vectorize=True)


def test_control_variates_are_exact_where_h_is_in_the_span_of_the_fields():
    # On N(1, I), x = 1 + grad log pi, a constant field's Stein term, so every adjusted
    # replicate is the mean itself.
    result, target = gaussian_run()
    estimate = control_variate_estimate(result, lambda x: x, target)
    np.testing.assert_allclose(estimate.replicates, 1.0, atol=1e-9)
    np.testing.assert_allclose(estimate.value, 1.0, atol=1e-12)


def test_control_variates_use_the_scale_of_a_pullback():
    # Under x = e^u, Gamma(a)'s score in u is a - e^u, so E x = a exactly on the u scale;
    # on the x scale, the fields' span does not hold x.
    result, target = gamma_run()
    estimate = control_variate_estimate(result, lambda x: x[:, 0], target)
    np.testing.assert_allclose(estimate.replicates, 1.5, atol=1e-9)


def test_control_variates_fall_back_to_the_plain_estimate_outside_the_support():
    result = sample(
        gamma_log_prob,
        lambda g: np.exp(g.normal(size=1)),
        grad=gamma_grad,
        kernel=MALA(),
        n_replicates=12,
        vectorize=True,
        rng=1,
    )
    assert result.n_outside_support > 0
    target = Target(gamma_log_prob, gamma_grad, vectorize=True)
    with pytest.warns(InputWarning, match="-inf"):
        estimate = control_variate_estimate(result, lambda x: x**2, target)
    np.testing.assert_array_equal(estimate.replicates, result.estimate(lambda x: x**2).replicates)


def test_cross_fit_corrects_a_fold_without_its_own_values():
    rng = np.random.default_rng(3)
    z = rng.normal(size=(40, 2))
    values = z @ np.array([[1.0], [-2.0]]) + rng.normal(size=(40, 1))
    changed = values.copy()
    changed[::4] += 100.0  # fold 0
    np.testing.assert_array_equal(_cross_fit(z, values)[::4], _cross_fit(z, changed)[::4])


def brute_force_loo(design, y):
    errors = []
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        coefficients, *_ = np.linalg.lstsq(design[keep], y[keep], rcond=None)
        errors.append(y[i] - design[i] @ coefficients)
    return np.mean(np.square(errors))


@pytest.mark.parametrize("q", [1, 4, 12])
def test_guarded_least_squares_keeps_the_fit_only_where_it_wins_leave_one_out(q):
    rng = np.random.default_rng(q)
    for _ in range(20):
        z, y = rng.normal(size=(20, q)), rng.normal(size=20)
        y += rng.uniform(0, 1) * z[:, 0]
        design = np.column_stack([np.ones(20), z])
        wins = brute_force_loo(design, y) < brute_force_loo(design[:, :1], y)
        coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
        expected = coefficients[1:] if wins else np.zeros(q)
        np.testing.assert_allclose(_guarded_least_squares(z, y), expected, atol=1e-12)


def test_control_variates_reject_another_target():
    result, _ = gaussian_run(n_replicates=8)
    other = Target(gamma_log_prob, gamma_grad, vectorize=True)
    with pytest.raises(ValueError, match="is it the run's target"):
        control_variate_estimate(result, lambda x: x, other)


def test_control_variates_reject_a_loaded_pullback_result(tmp_path):
    result, target = gamma_run(n_replicates=8)
    result.save(tmp_path / "run.npz")
    with pytest.raises(ValueError, match="lost its kernel's warp"):
        control_variate_estimate(Result.load(tmp_path / "run.npz"), lambda x: x, target)


@pytest.mark.slow
def test_control_variate_estimates_are_unbiased():
    # Gamma(1.5) through x = e^u: E x^2 = a (a + 1) = 3.75, over 200 runs of R = 16, where
    # the weights fitted on 12 replicates are noisiest.
    estimates = [_gamma_square(seed) for seed in range(200)]
    values = np.array([e.value for e in estimates])
    z = (values.mean() - 3.75) / stats.sem(values)
    assert abs(z) < 3.5


def _gamma_square(seed):
    result, target = gamma_run(16, rng=seed)
    return control_variate_estimate(result, lambda x: x[:, 0] ** 2, target)
