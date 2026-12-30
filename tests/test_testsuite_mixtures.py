"""Check the benchmark oracles independently of the sampling engine."""

import numpy as np
import pytest
from scipy import stats

from benchmarks import targets
from telescopic import testsuite


@pytest.fixture(params=["rotated_gaussian", "banana", "funnel", "mixture", "four_mode"])
def case(request: pytest.FixtureRequest) -> testsuite.Problem:
    return targets.load(request.param, 10)


def test_exact_draws_agree_with_analytic_expectations(case: testsuite.Problem) -> None:
    size = 20_000
    draws = case.draws(size, np.random.default_rng(91))
    assert draws.shape == (size, case.ndim)
    for estimand in targets.summary(case):
        error = abs(estimand.function(draws).mean() - estimand.mean)
        assert error < 5 * np.sqrt(estimand.variance / size)


def test_wide_start_scales_each_standard_deviation_by_ten(case: testsuite.Problem) -> None:
    np.testing.assert_array_equal(case.starts["matched"].mean, case.starts["wide"].mean)
    np.testing.assert_allclose(case.starts["wide"].cov, 100 * case.starts["matched"].cov)


def test_batch_scores_match_finite_differences(case: testsuite.Problem) -> None:
    points = case.draws(3, np.random.default_rng(7))
    step = 1e-5
    offsets = step * np.eye(case.ndim)
    central = (
        case.log_prob(points[:, None, :] + offsets) - case.log_prob(points[:, None, :] - offsets)
    ) / (2 * step)
    np.testing.assert_allclose(case.grad(points), central, atol=1e-7, rtol=1e-6)


def test_single_component_draws_fail_mixture_region_oracle() -> None:
    case = targets.load("mixture_equal_6", 10)
    region = targets.summary(case)[1]
    size = 2_000
    draws = np.random.default_rng(23).standard_normal((size, case.ndim))
    draws[:, 0] -= 3.0
    assert region.mean != pytest.approx(0.7)
    assert region.function(draws).mean() - region.mean > 5 * np.sqrt(region.variance / size)


@pytest.mark.parametrize("name", ["rotated_gaussian", "banana", "funnel", "mixture", "four_mode"])
def test_targets_with_two_estimands_require_two_dimensions(name) -> None:
    with pytest.raises(ValueError, match="d must be"):
        targets.load(name, 1)


def test_mixture_density_preserves_the_narrow_components_mass() -> None:
    case = targets.load("mixture", 10)
    points = np.zeros((3, 10))
    points[:, 0] = [-6.0, 0.0, 6.0]
    center = points[0]
    left = np.log(0.7) + stats.multivariate_normal.logpdf(points, mean=center)
    right = np.log(0.3) + stats.multivariate_normal.logpdf(points, mean=-center, cov=0.01)
    expected = np.logaddexp(left, right)
    actual = case.log_prob(points)
    np.testing.assert_allclose(actual - actual[0], expected - expected[0], atol=1e-10, rtol=0)


def test_four_mode_curved_density_includes_the_jacobian() -> None:
    case = targets.load("four_mode", 2)
    points = np.array([[-2.0, -3.0], [2.0, 4.0], [6.0, 5.0]])
    linear = np.array(
        [
            np.log(weight) + stats.multivariate_normal.logpdf(points, mean=[first, second])
            for weight, first, second in [(0.4, -4, -4), (0.3, 4, -4), (0.2, -4, 4)]
        ]
    )
    scale = np.exp(0.1 * (points[:, 0] - 4) ** 2)
    unbent = np.column_stack([points[:, 0], points[:, 1] / scale])
    bent = np.log(0.1) + stats.multivariate_normal.logpdf(unbent, mean=[4, 4]) - np.log(scale)
    expected = np.logaddexp.reduce(np.vstack([linear, bent]), axis=0)
    actual = case.log_prob(points)
    np.testing.assert_allclose(actual - actual[0], expected - expected[0], atol=1e-10, rtol=0)


@pytest.mark.parametrize("name", ["mixture", "four_mode"])
def test_all_mode_regions_partition_points_and_match_exact_draws(name) -> None:
    case = targets.load(name, 10)
    draws = case.draws(20_000, np.random.default_rng(702))
    points = np.concatenate([np.zeros((1, 10)), draws])
    membership = np.stack([mode.function(points) for mode in targets.modes(case)], axis=1)
    np.testing.assert_array_equal(membership.sum(axis=1), 1)
    assert sum(mode.mean for mode in targets.modes(case)) == pytest.approx(1.0)
    for index, mode in enumerate(targets.modes(case)):
        error = abs(membership[1:, index].mean() - mode.mean)
        assert error < 5 * np.sqrt(mode.variance / len(draws))
    assert len({item.name for item in targets.scored(case)}) == len(targets.scored(case))
