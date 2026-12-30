import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from telescopic.estimators import (
    averaging_times,
    correction_coefficients,
    unbiased_covariance,
    unbiased_variance,
    weighted_quantile,
)

# (k, m, lag, thin) with 0 <= k <= m.
configurations = st.integers(0, 30).flatmap(
    lambda k: st.tuples(st.just(k), st.integers(k, k + 40), st.integers(1, 12), st.integers(1, 6))
)


def telescoping_average(hx, hy, k, m, lag, thin):
    # H_S = |S|^-1 sum_{l in S} [h(X_l) + sum_{j >= 1} (h(X_{l+jL}) - h(Y_{l+(j-1)L}))]
    # (spec section 3.2), with h(X_t) = hx[t] and h(Y_s) = hy[s].
    total = 0.0
    for l in averaging_times(k, m, thin):
        total += hx[l] + sum(hx[t] - hy[t - lag] for t in range(l + lag, len(hx), lag))
    return total / len(averaging_times(k, m, thin))


@given(configuration=configurations, delay=st.integers(0, 60), seed=st.integers(0, 2**32 - 1))
def test_the_weighted_sum_equals_the_average_of_telescoping_sums(configuration, delay, seed):
    k, m, lag, thin = configuration
    tau = lag + delay
    rng = np.random.default_rng(seed)
    hx = rng.standard_normal(max(tau, m) + 1)
    hy = rng.standard_normal(len(hx) - lag)
    hy[tau - lag :] = hx[tau:]  # the pair stays together from the meeting on
    t = np.arange(lag, tau)
    coefficients = correction_coefficients(t, k, m, lag, thin)
    weighted = hx[averaging_times(k, m, thin)].mean() + np.sum(
        coefficients * (hx[t] - hy[t - lag])
    )
    assert abs(weighted - telescoping_average(hx, hy, k, m, lag, thin)) < 1e-12


@given(configuration=configurations, rate=st.floats(0.05, 0.8))
def test_the_coefficients_telescope_to_the_limit(configuration, rate):
    # With E h(X_t) = a_t, E[H_S] = |S|^-1 sum_{l in S} a_l + sum_t c_t (a_t - a_{t-L}),
    # which must equal lim a_t for every sequence converging fast enough: the
    # unbiasedness of the weights, checked against the truth rather than a reference.
    k, m, lag, thin = configuration
    horizon = m + lag + 200  # rate**200 < 1e-19
    a = 1.0 + rate ** np.arange(horizon)
    t = np.arange(lag, horizon)
    expectation = a[averaging_times(k, m, thin)].mean() + np.sum(
        correction_coefficients(t, k, m, lag, thin) * (a[t] - a[t - lag])
    )
    assert abs(expectation - 1.0) < 1e-12


def test_the_covariance_is_the_mean_second_moment_minus_the_u_statistic():
    rng = np.random.default_rng(1)
    first, b = rng.standard_normal((7, 3)), rng.standard_normal((3, 3))
    second = b + b.T  # second moments are symmetric
    u_statistic = np.zeros((3, 3))
    for r in range(7):
        for s in range(7):
            if r != s:
                u_statistic += np.outer(first[r], first[s]) / (7 * 6)
    np.testing.assert_allclose(
        unbiased_covariance(first, second), second - u_statistic, atol=1e-14
    )


def test_the_covariance_is_exactly_symmetric_for_a_second_moment_that_is_not():
    # A pooled second moment computed as a matrix product can differ from its transpose
    # in the last bits; here by about 4e-16, seven units in the last place of 0.3.
    first = np.random.default_rng(2).standard_normal((5, 2))
    second = np.array([[1.0, 0.3], [0.3 + 4e-16, 1.0]])
    assert second[0, 1] != second[1, 0]
    covariance = unbiased_covariance(first, second)
    np.testing.assert_array_equal(covariance, covariance.T)


@given(
    counts=st.lists(st.integers(1, 5), min_size=1, max_size=12),
    q=st.floats(0.0, 1.0),
    seed=st.integers(0, 2**32 - 1),
)
def test_quantiles_of_positive_weights_are_inverted_cdf_quantiles(counts, q, seed):
    # Integer weights are repeated values, so NumPy's inverted-CDF quantile is the
    # reference.
    values = np.random.default_rng(seed).integers(0, 6, size=len(counts)).astype(float)
    weights = np.array(counts) / sum(counts)
    expected = np.quantile(np.repeat(values, counts), q, method="inverted_cdf")
    assert weighted_quantile(values, weights, q) == expected


def test_quantiles_of_a_signed_measure_merge_project_and_clip_its_cdf():
    # Merged: [-1, 0, 1, 2, 3] with masses [-0.1, 0.5, 0.2, -0.2, 0.6]; cumulative
    # [-0.1, 0.4, 0.6, 0.4, 1.0]; isotonic [-0.1, 0.4, 0.5, 0.5, 1.0]; clipped at 0.
    values = np.array([1.0, -1.0, 0.0, 1.0, 2.0, 3.0])
    weights = np.array([0.5, -0.1, 0.5, -0.3, -0.2, 0.6])
    levels = [0.0, 0.45, 0.5, 0.55, 1.0]
    np.testing.assert_array_equal(weighted_quantile(values, weights, levels), [-1, 1, 1, 3, 3])


@pytest.mark.parametrize(
    ("settings", "error", "message"),
    [
        ((4, 2, 1, 1), ValueError, "m must be at least k = 4, not 2"),
        ((0, 5, 0, 1), ValueError, "lag must be at least 1, not 0"),
        ((0, 5, 1, 0), ValueError, "thin must be at least 1, not 0"),
        ((1.5, 5, 1, 1), TypeError, "k must be an integer"),
        ((0, 5, 1, 2.0), TypeError, "thin must be an integer"),
    ],
)
def test_the_estimator_weights_refuse_invalid_settings(settings, error, message):
    with pytest.raises(error, match=message):
        correction_coefficients([5, 6, 7], *settings)


@pytest.mark.parametrize(
    "t",
    [[5, 6.5], [1e19], np.array([2**63 + 5], dtype=np.uint64)],
    ids=["fraction", "beyond int64", "unsigned beyond int64"],
)
def test_the_estimator_weights_refuse_times_that_are_not_integers(t):
    # 6.5 was truncated to 6, and 1e19 and 2**63 + 5 cast to negative times, which gave
    # c_t = 0 for 1.
    with pytest.raises(ValueError, match="t must be integers"):
        correction_coefficients(t, 0, 5, 1, 1)


def test_the_estimator_weights_are_exact_up_to_the_largest_int64():
    # The congruence's product overflowed int64 from t near 2**61.
    k, m, lag, thin = 3, 40, 7, 3
    t = np.array([2**62 + 5, 2**63 - 1, 2**63 - 2])
    counts = [sum((u - s) % lag == 0 for s in range(k, m + 1, thin)) for u in t.tolist()]
    expected = np.array(counts) / len(range(k, m + 1, thin))
    np.testing.assert_array_equal(correction_coefficients(t, k, m, lag, thin), expected)


def test_the_estimator_weights_are_exact_for_a_lag_beyond_3e9():
    # The congruence's product, here (lag - 1)**2, overflowed int64: the last weight was 0.
    lag, thin = 3037000501, 3037000500
    c = correction_coefficients([lag, lag + 1, thin + lag], 0, thin, lag, thin)
    np.testing.assert_array_equal(c, [0.5, 0, 0.5])
    # A single time took another path to int64.
    assert correction_coefficients(thin + lag, 0, thin, lag, thin) == 0.5


@pytest.mark.parametrize(
    ("first", "second", "message"),
    [
        # A second of shape (2,) was broadcast to every row of the (2, 2) result.
        (np.zeros((3, 2)), np.zeros(2), "second"),
        (np.zeros(3), np.zeros((1, 1)), "first must have shape"),
        (np.zeros((1, 2)), np.zeros((2, 2)), "at least 2 replicates"),
    ],
)
def test_the_unbiased_covariance_refuses_moments_of_the_wrong_shape(first, second, message):
    with pytest.raises(ValueError, match=message):
        unbiased_covariance(first, second)


def test_weighted_quantiles_refuse_weights_that_do_not_sum_to_one():
    # Pooled weights of R replicates sum to R; the quantiles were silently wrong.
    with pytest.raises(ValueError, match="weights must sum to 1"):
        weighted_quantile(np.arange(4.0), np.ones(4), 0.5)
    with pytest.raises(ValueError, match="one shape"):
        weighted_quantile(np.arange(4.0), np.full(3, 1 / 3), 0.5)


@pytest.mark.parametrize(
    ("values", "weights"),
    [([0.0, np.nan], [0.5, 0.5]), ([0.0, np.inf], [0.5, 0.5]), ([0.0, 1.0], [np.inf, -np.inf])],
)
def test_weighted_quantiles_refuse_values_or_weights_that_are_not_finite(values, weights):
    with pytest.raises(ValueError, match="values and weights must be finite"):
        weighted_quantile(np.array(values), np.array(weights), 0.5)


def test_the_quantile_at_one_is_the_largest_atom_when_the_weights_sum_below_one():
    # Ten weights of 0.1 sum to 0.9999999999999999.
    assert weighted_quantile(np.arange(10.0), np.full(10, 0.1), 1.0) == 9.0


def test_weighted_quantiles_refuse_levels_outside_the_unit_interval():
    with pytest.raises(ValueError, match="q must be in"):
        weighted_quantile(np.arange(3.0), np.full(3, 1 / 3), np.nan)


@pytest.mark.parametrize("estimator", [unbiased_variance, unbiased_covariance])
def test_unbiased_variance_and_covariance_of_a_scalar_raise_value_error(estimator):
    # The shape of first was read before its dimension was checked: IndexError.
    with pytest.raises(ValueError, match=r"first must have shape \(R, p\)"):
        estimator(np.float64(1.0), np.float64(1.0))
