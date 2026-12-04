import numpy as np
import pytest
from scipy.special import logsumexp

from telescopic import Target
from telescopic.initial import Normal
from telescopic.tuning import find_modes, laplace_covariance
from telescopic.warnings import ConvergenceWarning


def _gaussian_mixture(means, sds, weights):
    # Isotropic Gaussian components; returns the target and its exact log-masses' order.
    means = np.asarray(means, dtype=np.float64)
    sds = np.asarray(sds, dtype=np.float64)
    d = means.shape[1]
    log_weights = np.log(weights) - d * np.log(sds)

    def terms(x):
        squared = ((x[:, None, :] - means[None]) ** 2).sum(axis=2)
        return log_weights - 0.5 * squared / sds**2

    def log_prob(x):
        return logsumexp(terms(x), axis=1)

    def grad(x):
        t = terms(x)
        resp = np.exp(t - logsumexp(t, axis=1, keepdims=True))
        return -np.einsum("ik,ikl->il", resp / sds**2, x[:, None, :] - means[None])

    return Target(log_prob, grad=grad, vectorize=True)


def _rotated_gaussian():
    q, _ = np.linalg.qr(np.random.default_rng(11).standard_normal((5, 5)))
    mean = np.array([1.5, -0.5, 0.8, -1.2, 0.3])
    cov = q @ np.diag(np.logspace(0, 2, 5)) @ q.T
    precision = np.linalg.inv(cov)
    target = Target(
        lambda x: -0.5 * np.einsum("ij,jk,ik->i", x - mean, precision, x - mean),
        grad=lambda x: -(x - mean) @ precision,
        vectorize=True,
    )
    return target, mean, cov


def test_laplace_covariance_is_exact_for_a_gaussian_of_any_scale():
    # Variances from 1e-6 to 1e8: a fixed step or a clip of the variances gets these wrong.
    variances = np.array([1e8, 1e-6, 1.0])
    mean = np.array([3e4, 1e-3, -2.0])
    target = Target(
        lambda x: -0.5 * (((x - mean) ** 2) / variances).sum(axis=1),
        grad=lambda x: -(x - mean) / variances,
        vectorize=True,
    )
    np.testing.assert_allclose(np.diag(laplace_covariance(target, mean)), variances, rtol=1e-6)
    rotated, rotated_mean, rotated_cov = _rotated_gaussian()
    np.testing.assert_allclose(laplace_covariance(rotated, rotated_mean), rotated_cov, rtol=1e-6)


def test_laplace_covariance_needs_a_gradient():
    with pytest.raises(ValueError, match="needs a target with a gradient"):
        laplace_covariance(Target(lambda x: -0.5 * (x**2).sum(axis=1), vectorize=True), [0.0])


def test_find_modes_finds_one_mode_of_a_gaussian_with_its_covariance():
    target, mean, cov = _rotated_gaussian()
    modes, covs = find_modes(target, Normal(np.zeros(5), 25.0 * np.eye(5)), rng=0)
    np.testing.assert_allclose(modes, [mean], atol=1e-3)
    np.testing.assert_allclose(covs, [cov], rtol=1e-4)


def test_find_modes_ranks_modes_by_mass_not_by_height():
    # In d = 10 the wide mode holds 70% of the mass, but its peak is 5 nats lower.
    d = 10
    means = np.zeros((2, d))
    means[1, 0] = 20.0
    target = _gaussian_mixture(means, [1.0, 1.6], [0.3, 0.7])
    modes, covs = find_modes(target, means + 0.5, rng=0, n_starts=8)
    np.testing.assert_allclose(modes, means[::-1], atol=1e-3)
    np.testing.assert_allclose(covs[:, 0, 0], [1.6**2, 1.0], rtol=1e-3)


def test_find_modes_keeps_a_narrow_mode_beside_a_wide_one():
    # The narrow mode at 0 holds 10% of the mass, and the density at the midpoint between
    # the modes is only 0.28 nats below the lower peak.
    means = np.array([[0.0, 0.0], [30.0, 0.0]])
    target = _gaussian_mixture(means, [1.0, 20.0], [0.1, 0.9])
    modes, _ = find_modes(target, means + 0.5, rng=0, n_starts=8)
    np.testing.assert_allclose(modes, means[::-1], atol=1e-2)


def test_find_modes_separates_modes_in_units_of_their_width():
    # Equal modes 100 standard deviations apart, but 1.0 apart in the coordinates.
    means = np.array([[0.0, 0.0], [1.0, 0.0]])
    target = _gaussian_mixture(means, [0.01, 0.01], [0.5, 0.5])
    modes, _ = find_modes(target, means + 0.005, rng=0, n_starts=8)
    np.testing.assert_allclose(np.sort(modes[:, 0]), [0.0, 1.0], atol=1e-6)


def test_find_modes_warns_with_the_mass_of_the_modes_beyond_max_modes():
    means = np.array([[-10.0], [0.0], [10.0]])
    target = _gaussian_mixture(means, [1.0, 1.0, 1.0], [0.5, 0.3, 0.2])
    with pytest.warns(ConvergenceWarning, match="drops 1, with 0.2 of the Laplace mass"):
        modes, _ = find_modes(target, means + 0.5, rng=0, n_starts=8, max_modes=2)
    np.testing.assert_allclose(modes, means[:2], atol=1e-4)


def test_find_modes_rejects_an_optimum_short_of_the_maximum():
    target, _, _ = _rotated_gaussian()
    with (
        pytest.warns(ConvergenceWarning, match="1 optima were not kept"),
        pytest.raises(ValueError, match="no optimum of the 1 starts"),
    ):
        find_modes(target, np.full((1, 5), 40.0), rng=0, n_starts=1, max_iter=1)


@pytest.mark.parametrize(
    ("target", "initial", "error", "message"),
    [
        (lambda x: 0.0, [[0.0]], TypeError, "target must be a Target"),
        (
            Target(lambda x: -0.5 * (x**2).sum(axis=1), vectorize=True),
            [[0.0]],
            ValueError,
            "needs a target with a gradient",
        ),
        (
            Target(lambda x: np.full(len(x), -np.inf), grad=lambda x: x, vectorize=True),
            [[0.0]],
            ValueError,
            "every start drawn from initial has log-density -inf",
        ),
    ],
)
def test_find_modes_rejects_bad_targets(target, initial, error, message):
    with pytest.raises(error, match=message):
        find_modes(target, initial, rng=0)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n_starts": 0}, "n_starts must be at least 1"),
        ({"max_modes": 0}, "max_modes must be at least 1"),
        ({"max_iter": 0}, "max_iter must be at least 1"),
    ],
)
def test_find_modes_rejects_invalid_arguments(kwargs, message):
    target, _, _ = _rotated_gaussian()
    with pytest.raises(ValueError, match=message):
        find_modes(target, np.zeros((1, 5)), rng=0, **kwargs)
