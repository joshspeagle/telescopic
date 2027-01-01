import warnings

import numpy as np
import pytest
from scipy.special import logsumexp

from telescopic import Target, examples
from telescopic._random import TUNING, replicate_generator, root_seed
from telescopic.initial import Normal, Uniform, as_initial, draw
from telescopic.tuning import find_modes, laplace_covariance
from telescopic.warnings import ConvergenceWarning, InputWarning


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
    # Condition numbers of 1e17 and 1e16 that come from the units alone (#254).
    for diagonal in ([1.0, 1e17], [1e8, 1e-8]):
        target = _quadratic(np.diag(diagonal))
        np.testing.assert_allclose(
            np.diag(laplace_covariance(target, [0.0, 0.0])), 1 / np.array(diagonal), rtol=1e-6
        )
    rotated, rotated_mean, rotated_cov = _rotated_gaussian()
    np.testing.assert_allclose(laplace_covariance(rotated, rotated_mean), rotated_cov, rtol=1e-6)


@pytest.mark.parametrize(("center", "scale"), [(2459000.5, 1e-3), (0.0, 1e-8), (-1e6, 1.0)])
def test_laplace_covariance_shortens_its_step_at_a_mode_narrow_against_its_place(center, scale):
    # The log-density of a logistic distribution, with -(log pi)'' = 1/2 at the center: one
    # step of eps^(1/3) max(1, |m|) gave 86 times the standard deviation at the epoch.
    target = Target(
        lambda x: -2 * np.logaddexp(z := (x[:, 0] - center) / scale / 2, -z),
        grad=lambda x: -np.tanh((x - center) / scale / 2) / scale,
        vectorize=True,
    )
    cov = laplace_covariance(target, [center])
    np.testing.assert_allclose(cov, [[2 * scale**2]], rtol=1e-4)
    assert target.n_grad <= 6


def test_laplace_covariance_of_a_student_t_mode_is_its_curvature():
    # log pi = -(nu + 1)/2 log(1 + x^2/nu) has -(log pi)'' = (nu + 1)/nu at 0; a step that
    # is not small against the width, such as 0.1, misses it by about 2%.
    nu = 5.0
    target = Target(
        lambda x: -0.5 * (nu + 1) * np.log1p(x[:, 0] ** 2 / nu),
        grad=lambda x: -(nu + 1) * x / (nu + x**2),
        vectorize=True,
    )
    np.testing.assert_allclose(laplace_covariance(target, [0.0]), [[nu / (nu + 1)]], rtol=1e-6)


ROTATION = np.array([[np.cos(0.3), -np.sin(0.3)], [np.sin(0.3), np.cos(0.3)]])


def _quadratic(negative_hessian, zero_beyond=np.inf):
    # A gradient that is NaN where x_0 > zero_beyond, which the target zeroes.
    h = np.asarray(negative_hessian, dtype=np.float64)
    return Target(
        lambda x: -0.5 * np.einsum("ij,jk,ik->i", x, h, x),
        grad=lambda x: np.where(x[:, :1] > zero_beyond, np.nan, -x @ h),
        vectorize=True,
    )


@pytest.mark.parametrize(
    "target",
    [
        _quadratic(np.diag([1.0, 0.0])),
        _quadratic([[1.0, 2.0], [2.0, 1.0]]),
        _quadratic(np.eye(2), zero_beyond=0.0),
        _quadratic(ROTATION @ np.diag([1.0, 1e17]) @ ROTATION.T),
    ],
    ids=["flat", "rotated-saddle", "zeroed-gradient", "singular-to-working-precision"],
)
def test_laplace_covariance_raises_where_the_negative_hessian_is_not_reliable(target):
    with pytest.raises(ValueError, match=r"at \[0.0, 0.0\] is not finite and positive"):
        laplace_covariance(target, [0.0, 0.0])


def test_laplace_covariance_needs_a_gradient():
    with pytest.raises(ValueError, match="needs a target with a gradient"):
        laplace_covariance(Target(lambda x: -0.5 * (x**2).sum(axis=1), vectorize=True), [0.0])


def test_find_modes_finds_one_mode_of_a_gaussian_with_its_covariance():
    target, mean, cov = _rotated_gaussian()
    modes, covs = find_modes(target, Normal(np.zeros(5), 25.0 * np.eye(5)), rng=0)
    np.testing.assert_allclose(modes, [mean], atol=1e-3)
    np.testing.assert_allclose(covs, [cov], rtol=1e-4)


def test_find_modes_ignores_scipys_overflow_in_an_inverse_hessian_it_does_not_use(monkeypatch):
    # L-BFGS-B builds its result's inverse Hessian from 1 / (s'y), which can overflow near
    # a maximum; under warnings as errors that failed the suite on Windows.
    import scipy.optimize

    minimize = scipy.optimize.minimize

    def overflows(*args, **kwargs):
        result = minimize(*args, **kwargs)
        warnings.warn_explicit(
            "overflow encountered in divide",
            RuntimeWarning,
            "_lbfgsb_py.py",
            1,
            module="scipy.optimize._lbfgsb_py",
        )
        return result

    monkeypatch.setattr(scipy.optimize, "minimize", overflows)
    target, mean, _ = _rotated_gaussian()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        modes, _ = find_modes(target, Normal(np.zeros(5), 25.0 * np.eye(5)), rng=0)
    np.testing.assert_allclose(modes, [mean], atol=1e-3)


def test_find_modes_ranks_modes_by_mass_not_by_height():
    # In d = 10 the wide mode holds 70% of the mass, but its peak is 3.85 nats lower.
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


def test_find_modes_keeps_a_narrow_mode_found_after_a_wide_one():
    # The start of highest density is in the wide mode, and the start (1.6, 1.6) lies
    # within 2 of its standard deviations but in the basin of the narrow mode.
    means = np.array([[0.0, 0.0], [7.0, 0.0]])
    target = _gaussian_mixture(means, [1.0, 4.0], [0.3, 0.7])
    modes, _ = find_modes(target, [[7.0, 0.0], [1.6, 1.6]], rng=0, n_starts=8)
    # The wide component's slope moves the narrow maximum to x = 0.0139.
    np.testing.assert_allclose(modes, means[::-1], atol=0.02)
    np.testing.assert_allclose(target.log_prob_and_grad(modes)[1], 0.0, atol=1e-8)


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
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(find_modes(target, means + 0.5, rng=0, n_starts=8, max_modes=3)[0]) == 3


@pytest.mark.parametrize(
    ("target", "start"),
    [
        (_rotated_gaussian()[0], np.full(5, 40.0)),
        # One iteration from 5 standard deviations away: the decrement, in standard
        # deviations, rejects the point it stops at, whatever the units.
        (
            Target(lambda x: -0.5 * (x[:, 0] / 1e3) ** 2, grad=lambda x: -x / 1e6, vectorize=True),
            np.array([5e3]),
        ),
    ],
    ids=["rotated", "wide"],
)
def test_find_modes_rejects_an_optimum_short_of_the_maximum(target, start):
    with (
        pytest.warns(ConvergenceWarning, match="1 of 1 optimizations ended at a point"),
        pytest.raises(ValueError, match="none of the 1 optimizations ended at a mode"),
    ):
        find_modes(target, start[None, :], rng=0, n_starts=1, max_iter=1)


@pytest.mark.parametrize(("d", "ridge", "width", "seed"), [(8, 100, 100, 4), (32, 1000, 20, 0)])
def test_find_modes_goes_on_along_a_curved_ridge_to_its_one_mode(d, ridge, width, seed):
    # Searches that stop short on the ridge x_i = x_0^2, where the decrement is below 0.5, lie
    # several local standard deviations from the maximum. Each counted as a mode (#294). The
    # second target needs more than one further search.
    def grad(x):
        away = x[:, 1:] - x[:, :1] ** 2
        first = 2 * (1 - x[:, :1]) + 4 * ridge * x[:, :1] * away.sum(axis=1, keepdims=True)
        return np.hstack([first, -2 * ridge * away])

    target = Target(
        lambda x: -((1 - x[:, 0]) ** 2) - ridge * ((x[:, 1:] - x[:, :1] ** 2) ** 2).sum(axis=1),
        grad=grad,
        vectorize=True,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)  # searches that end far away
        modes, covs = find_modes(target, Uniform(np.full(d, -width), np.full(d, width)), rng=seed)
    assert len(modes) == 1
    np.testing.assert_allclose(modes[0], 1.0, atol=1e-3)
    # x_0 ~ N(1, 1/2), and x_i - x_0^2 has slope 2 at the mode.
    slope = np.r_[1.0, np.full(d - 1, 2.0)]
    exact = 0.5 * np.outer(slope, slope) + np.diag(np.r_[0.0, np.full(d - 1, 0.5 / ridge)])
    np.testing.assert_allclose(covs[0], exact, rtol=0.05)


def test_find_modes_raises_where_the_log_density_is_nan_on_the_way_to_a_mode():
    target = Target(
        lambda x: np.where(np.abs(x[:, 0]) < 0.5, np.nan, -0.5 * (x**2).sum(axis=1)),
        grad=lambda x: -x,
        vectorize=True,
    )
    with pytest.raises(ValueError, match="log_prob returned nan"):
        find_modes(target, np.array([[3.0, 1.0]]), rng=0, n_starts=1)


def test_find_modes_warns_when_an_optimum_ends_on_the_edge_of_the_support():
    # A half-normal on x > 0 has its maximum on the edge, where no Hessian exists.
    target = Target(
        lambda x: np.where(x[:, 0] > 0, -0.5 * x[:, 0] ** 2, -np.inf),
        grad=lambda x: -x,
        vectorize=True,
    )
    with (
        pytest.warns(ConvergenceWarning, match="not positive definite"),
        pytest.raises(ValueError, match="none of the 1 optimizations"),
    ):
        find_modes(target, [[3.0]], rng=0, n_starts=1)


def test_find_modes_counts_its_default_starts_in_its_messages():
    # It printed "None" for the default n_starts (#255).
    target = Target(
        lambda x: np.where(x[:, 0] > 0, -0.5 * x[:, 0] ** 2, -np.inf),
        grad=lambda x: -x,
        vectorize=True,
    )
    with (
        pytest.warns(ConvergenceWarning, match="32 of 32 optimizations"),
        pytest.raises(ValueError, match="none of the 32 optimizations"),
    ):
        find_modes(target, Normal([3.0], [[0.01]]), rng=0)


@pytest.mark.parametrize(("scale", "offset"), [(1e6, 0.0), (1.0, -1e12)])
def test_find_modes_converges_whatever_the_units_or_the_constant_of_log_pi(scale, offset):
    target = Target(
        lambda x: offset - 0.5 * ((x / scale) ** 2).sum(axis=1),
        grad=lambda x: -x / scale**2,
        vectorize=True,
    )
    modes, covs = find_modes(target, Normal([0.0, 0.0], 4 * scale**2 * np.eye(2)), rng=0)
    np.testing.assert_allclose(modes, [[0.0, 0.0]], atol=1e-3 * scale)
    np.testing.assert_allclose(covs, [scale**2 * np.eye(2)], rtol=1e-4)


def test_find_modes_iterates_enough_for_an_ill_conditioned_gaussian_in_100_dimensions():
    # A condition number of 1e4 in d = 100: L-BFGS-B stops short at 100 iterations.
    d = 100
    basis, _ = np.linalg.qr(np.random.default_rng(91).standard_normal((d, d)))
    cov = (basis * np.geomspace(1.0, 1e-4, d)) @ basis.T
    precision = np.linalg.inv(cov)
    target = Target(
        lambda x: -0.5 * np.einsum("ni,ij,nj->n", x, precision, x),
        grad=lambda x: -x @ precision,
        vectorize=True,
    )
    modes, covs = find_modes(target, Normal(np.ones(d), np.eye(d)), rng=0)
    assert modes[0] @ precision @ modes[0] <= 0.5**2
    np.testing.assert_allclose(covs[0], cov, atol=1e-8)


def test_find_modes_finds_both_modes_of_the_mixture_from_its_default_starts():
    # The initial distribution of the example puts a share of about 0.16 of its draws in
    # the basin of one mode: 8 starts missed it at 23 of 100 seeds, and 32 miss it with
    # probability 0.004, so 2 of 40 or more with probability 0.01.
    example = examples.mixture()
    target = Target(example.log_prob, grad=example.grad, vectorize=True)
    missed = sum(len(find_modes(target, example.initial, rng=i)[0]) < 2 for i in range(40))
    assert missed <= 1


def test_find_modes_stops_a_search_that_reaches_a_mode_it_keeps():
    # One search polishes the maximum; the 31 others cost a few evaluations each.
    target = _quadratic(np.array([[10.0, 9.0, 0.0], [9.0, 10.0, 0.0], [0.0, 0.0, 1.0]]))
    initial = Normal(np.zeros(3), 9 * np.eye(3))
    find_modes(target, initial, rng=0, n_starts=1)
    one = target.n_grad
    modes, _ = find_modes(target, initial, rng=0, n_starts=32)
    assert len(modes) == 1
    assert target.n_grad - 2 * one < 31 * one / 2


def test_find_modes_draws_its_starts_from_the_tuning_stream_of_chain_0():
    seen = []

    def log_prob(x):
        seen.append(x.copy())
        return -0.5 * (x**2).sum(axis=1)

    initial = Normal([0.0, 0.0], 4 * np.eye(2))
    find_modes(Target(log_prob, grad=lambda x: -x, vectorize=True), initial, rng=7)
    generator = replicate_generator(root_seed(7), TUNING, 0)
    expected = [draw(as_initial(initial), generator, 2) for _ in range(32)]
    np.testing.assert_array_equal(seen[0], expected)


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


def test_find_modes_keeps_the_best_point_when_the_optimizer_returns_nan(monkeypatch):
    # SciPy 1.12's L-BFGS-B can step from an exact maximum to NaN and return that point.
    import scipy.optimize

    minimize = scipy.optimize.minimize

    def returns_nan(*args, **kwargs):
        result = minimize(*args, **kwargs)
        result.x = np.full_like(result.x, np.nan)
        return result

    monkeypatch.setattr(scipy.optimize, "minimize", returns_nan)
    target, mean, _ = _rotated_gaussian()
    modes, _ = find_modes(target, Normal(np.zeros(5), 25.0 * np.eye(5)), rng=0)
    np.testing.assert_allclose(modes, [mean], atol=1e-3)


@pytest.mark.parametrize(
    ("returned", "sd"), [(np.float32, 0.1), (np.float64, 0.1), (np.float64, 1e-3)]
)
def test_laplace_covariance_of_a_float32_computation_keeps_its_first_differences(returned, sd):
    # At a step shorter than the first a gradient computed in float32 has few digits left, or
    # none, whatever the type it returns.
    center = 2015.5 + 1e-3 / 6

    def scaled(x):
        return (np.float32(x) - np.float32(center)) / np.float32(sd)

    target = Target(
        lambda x: returned(-0.5 * scaled(x)[:, 0] ** 2),
        grad=lambda x: returned(-scaled(x) / np.float32(sd)),
        vectorize=True,
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", ".*returned float32", InputWarning)
        cov = laplace_covariance(target, [center])
    np.testing.assert_allclose(cov, [[sd**2]], rtol=0.01)
