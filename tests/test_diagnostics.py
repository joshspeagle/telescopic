import numpy as np
import pytest
from scipy.special import ndtri

from references import gaussian_log_prob, synthetic
from telescopic._random import root_seed
from telescopic.diagnostics import (
    _lagged_tail,
    hill,
    issues,
    slow_pair_threshold,
    tuning_disagreement,
    tv_bound,
    variance_share,
    w1_bound,
    wide_start,
)
from telescopic.engine import Replicates, Settings, run
from telescopic.initial import Normal
from telescopic.kernels import RandomWalk
from telescopic.results import Result
from telescopic.target import Target
from telescopic.tuning import TuningReport, adaptive_metropolis


def test_the_tv_bound_sums_the_survival_function_at_lagged_times():
    rng = np.random.default_rng(1)
    tau = rng.geometric(0.05, size=300) + 2
    for lag in (1, 3):
        t = np.arange(0, 80)
        expected = [sum(np.mean(tau > s + j * lag) for j in range(1, 200)) for s in t]
        np.testing.assert_allclose(tv_bound(tau, lag, t)[0], np.minimum(1, expected), atol=1e-12)


@pytest.mark.parametrize("lag", [1, 3])
def test_the_tv_bound_from_the_exact_meeting_law_exceeds_the_exact_tv(lag):
    # A 3-state chain from state 0, coupled by the maximal coupling of discrete_maximal:
    # common moves from min(P_i, P_j), else independent moves from the residuals. The
    # pair (X_s, Y_{s-L}) starts from the law of X_L times that of Y_0 and evolves by the
    # coupled matrix, absorbed on the diagonal, which gives P(tau > s) exactly.
    P = np.array([[0.5, 0.4, 0.1], [0.2, 0.5, 0.3], [0.1, 0.3, 0.6]])
    coupled = np.zeros((3, 3, 3, 3))
    for i, j in np.ndindex(3, 3):
        common = np.minimum(P[i], P[j])
        coupled[i, j] = np.diag(common)
        if i != j:
            coupled[i, j] += np.outer(P[i] - common, P[j] - common) / (1 - common.sum())
    coupled = coupled.reshape(9, 9)
    start = np.eye(3)[0]
    apart = ~np.eye(3, dtype=bool).ravel()
    pair = np.outer(start @ np.linalg.matrix_power(P, lag), start).ravel()
    survival = np.ones(lag + 300)
    for s in range(lag, len(survival)):
        survival[s] = pair[apart].sum()
        pair = pair @ coupled
    eigenvalues, eigenvectors = np.linalg.eig(P.T)
    pi = np.real(eigenvectors[:, np.argmax(np.real(eigenvalues))])
    pi /= pi.sum()
    t = np.arange(21)
    tv = [0.5 * np.abs(start @ np.linalg.matrix_power(P, u) - pi).sum() for u in t]
    # From t = 16 the two agree within 3e-16, rounding; the bound exceeds the distance by
    # 4e-14 at t = 13, so the tolerance leaves t <= 13 checked.
    assert np.all(_lagged_tail(survival, lag, t) >= np.array(tv) - 1e-14)


def test_the_w1_bound_sums_the_distances_at_lagged_times():
    rng = np.random.default_rng(2)
    time, distance, lag, n = rng.integers(3, 40, size=200), rng.random(200), 3, 25
    owner = rng.integers(0, n, size=200)
    t = np.arange(45)
    expected = [distance[(time > s) & ((time - s) % lag == 0)].sum() / n for s in t]
    np.testing.assert_allclose(w1_bound(owner, time, distance, n, lag, t)[0], expected, atol=1e-12)
    with pytest.raises(ValueError, match="n_replicates must be at least 1"):
        w1_bound(owner, time, distance, 0, lag, t)


def test_the_w1_bound_refuses_invalid_owners():
    with pytest.raises(ValueError, match="one shape"):
        w1_bound([0], [1, 2], [0.5, 0.5], 2, 1, [0])
    with pytest.raises(ValueError, match="distance_owner must be non-negative integers"):
        w1_bound([-1, 0], [1, 2], [0.5, 0.5], 2, 1, [0])
    with pytest.raises(ValueError, match="distance_owner holds 3 replicates, more than"):
        w1_bound([0, 4, 7], [1, 2, 2], [0.5, 0.5, 0.5], 2, 1, [0])


def test_the_bounds_standard_errors_are_those_of_the_per_pair_terms():
    # Pairs without records, records in any order and shared times all enter the sum.
    rng = np.random.default_rng(10)
    tau = rng.geometric(0.1, size=40) + 1
    owner, time = np.repeat(np.arange(40), tau), np.concatenate([np.arange(n) for n in tau])
    distance = rng.random(len(time))
    order = rng.permutation(len(time))
    t = np.arange(60)
    for lag in (1, 4):
        terms = np.maximum(0, np.ceil((tau[:, None] - lag - t) / lag))
        error = terms.std(axis=0, ddof=1) / np.sqrt(len(tau))
        np.testing.assert_allclose(tv_bound(tau, lag, t)[1], error, rtol=1e-12, atol=1e-15)
        kept = time[order] >= lag
        records = owner[order][kept], time[order][kept], distance[order][kept]
        own = np.array(
            [w1_bound(*(x[records[0] == r] for x in records), 1, lag, t)[0] for r in range(45)]
        )
        bound, error = w1_bound(*records, 45, lag, t)
        np.testing.assert_allclose(bound, own.mean(axis=0), rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(
            error, own.std(axis=0, ddof=1) / np.sqrt(45), rtol=1e-9, atol=1e-15
        )
    assert np.isnan(tv_bound([3], 1, [0])[1]).all()


def test_the_bounds_standard_errors_match_their_spread_over_independent_runs():
    # 1,000 independent sets of 200 pairs, at times where no set's TV bound reaches 1. A
    # squared standard error is unbiased for the variance of its bound, so the mean of
    # the squares, a, is compared with the bounds' sample variance, v, by log(a / v),
    # within 4 of its Monte Carlo error by the delta method over the sets, which counts
    # the spread of the squares, the kurtosis of the bounds and their correlation.
    rng = np.random.default_rng(11)
    n_sets, n_pairs, lag, t = 1000, 200, 2, np.array([13, 16, 19])
    tv, w1 = [], []
    for _ in range(n_sets):
        tau = rng.geometric(0.15, size=n_pairs) + lag
        tv.append(tv_bound(tau, lag, t))
        owner = np.repeat(np.arange(n_pairs), tau - lag)
        time = np.concatenate([np.arange(lag, n) for n in tau])
        distance = rng.exponential(np.exp(-0.1 * time))
        w1.append(w1_bound(owner, time, distance, n_pairs, lag, t))
    assert np.all(np.array(tv)[:, 0] < 1)
    for bound, error in (np.array(tv).transpose(1, 0, 2), np.array(w1).transpose(1, 0, 2)):
        squares, deviations = error**2, (bound - bound.mean(axis=0)) ** 2
        a, v = squares.mean(axis=0), deviations.sum(axis=0) / (n_sets - 1)
        covariance = np.mean(
            (squares - squares.mean(axis=0)) * (deviations - deviations.mean(axis=0)), axis=0
        )
        spread = np.sqrt(
            (squares.var(axis=0) / a**2 + deviations.var(axis=0) / v**2 - 2 * covariance / (a * v))
            / n_sets
        )
        assert np.all(np.abs(np.log(a / v)) < 4 * spread)


@pytest.mark.parametrize("alpha", [1.5, 3.0])
def test_hill_recovers_a_pareto_tail_index(alpha):
    n = 10_000
    values = np.random.default_rng(3).pareto(alpha, size=n) + 1
    assert abs(hill(values, n // 10) - alpha) < 4 * alpha / np.sqrt(n // 10)


@pytest.mark.parametrize("p_apart", [0.15, 0.312, 0.6, 0.9, 0.98])
def test_hill_reads_geometric_meeting_times_as_a_light_tail(p_apart):
    # docs/reference/warnings.md: for pairs that are apart at the lag and then stay apart with
    # one probability at every step, the limit of the estimate from the largest tenth is at
    # least 2.6, above the threshold 2 of the tail warning. Exact quantiles stand for a sample.
    n = 200_000
    steps = np.ceil(np.log1p(-(np.arange(n) + 0.5) / n) / np.log(p_apart))
    assert hill(steps + 1, n // 10) > 2.55


def test_hill_measures_the_tail_from_the_largest_value_below_it():
    # The 2 largest of [1, 2, 4, 8] over the next, 2: log 4 and log 2. In uint8, -n_tail
    # would wrap.
    for n_tail in (2, np.uint8(2)):
        assert hill([1.0, 2.0, 4.0, 8.0], n_tail) == pytest.approx(2 / (3 * np.log(2)), rel=1e-12)


def test_the_tv_bound_refuses_censored_pairs_given_as_infinite():
    with pytest.raises(ValueError, match="censored pair as its cap plus 1"):
        tv_bound([3.0, np.inf], 1, [0])


@pytest.mark.parametrize(
    ("meeting_times", "values", "options", "message"),
    [
        ([3, -1, 4], [0.0, 0.0, 1.0], {"max_iter": 50}, "reached max_iter = 50"),
        ([2] * 70 + [9] * 30, np.arange(100.0), {"k": 5}, "30% of the pairs were still unmet at"),
        ([2] * 100, [0.0] * 99 + [100.0], {}, "replicate 99 holds 99%"),
        (
            np.random.default_rng(4).pareto(1.0, size=500).astype(int) + 2,
            np.random.default_rng(5).standard_normal(500),
            {},
            "look heavy-tailed",
        ),
        ([2, 20_000], [0.0, 1.0], {}, "still unmet after 10000"),
    ],
    ids=["censored", "late", "variance share", "tail index", "slow"],
)
def test_each_warning_fires_on_a_result_built_to_trigger_it(
    meeting_times, values, options, message
):
    found = issues(synthetic(meeting_times, values, **options))
    assert any(message in issue.message for issue in found), found


@pytest.mark.parametrize(
    ("meeting_times", "values", "options", "remedy"),
    [
        ([2] * 70 + [9] * 30, np.arange(100.0), {"k": 5}, "; run a new sampler with a larger k"),
        (
            [2] * 100,
            [0.0] * 99 + [100.0],
            {},
            "; check the initial distribution, and look for a mode that the other",
        ),
        (
            np.random.default_rng(4).pareto(1.0, size=500).astype(int) + 2,
            np.random.default_rng(5).standard_normal(500),
            {},
            "; look at the survival function of plot_meeting_times, and at the kernel",
        ),
        ([2, 20_000], [0.0, 1.0], {}, "; look at the kernel and the initial distribution"),
    ],
    ids=["late", "variance share", "tail index", "slow"],
)
def test_each_warning_ends_with_its_remedy(meeting_times, values, options, remedy):
    found = issues(synthetic(meeting_times, values, **options))
    assert any(remedy in issue.message for issue in found), found


@pytest.mark.parametrize("met", [9, 0], ids=["some met", "none met"])
def test_a_pair_censored_at_the_slow_threshold_is_slow(met):
    # Its chains were compared at the cap, 10^4, so it was unmet there. Where no pair
    # met, the largest meeting time was nan, and max(nan, max_iter) nan.
    found = issues(synthetic([2] * met + [-1] * 3, np.zeros(met + 3), max_iter=10_000))
    assert {"censored", "slow"} <= {issue.kind for issue in found}


@pytest.mark.parametrize(
    ("excludes", "effect"),
    [
        (
            False,
            (
                "without meeting; their estimates stop there, which gives the result the bias "
                "of one chain after about 40 steps (max_iter - lag); run a new sampler"
            ),
        ),
        (True, "without meeting and are excluded, which biases the estimates; run"),
    ],
    ids=["kept", "left out"],
)
def test_the_censored_warning_says_what_happens_to_the_pairs(excludes, effect):
    result = synthetic(
        [13, -1, 14], [0.0, 0.0, 1.0], lag=10, max_iter=50, excludes_censored=excludes
    )
    (message,) = [issue.message for issue in issues(result) if issue.kind == "censored"]
    assert message.startswith("1 of 3 pairs reached max_iter = 50 ")
    assert effect in message


def test_the_censored_warning_does_not_advise_no_cap_after_zero_density_starts():
    result = synthetic([3, -1, 4], [0.0, 0.0, 1.0], max_iter=50)
    result._replicates.zero_density = np.array([1])
    (message,) = [issue.message for issue in issues(result) if issue.kind == "censored"]
    assert "or none" not in message
    assert "1 of them started where the target density is zero" in message


def test_the_censored_warning_advises_no_cap_when_the_zero_density_starts_met():
    result = synthetic([3, -1, 4], [0.0, 0.0, 1.0], max_iter=50)
    result._replicates.zero_density = np.array([0, 2])
    (message,) = [issue.message for issue in issues(result) if issue.kind == "censored"]
    assert message.endswith("or none")


def test_changing_the_diagnostics_returned_leaves_the_results_own():
    result = synthetic([2] * 50, np.zeros(50), k=5)
    result.diagnostics()["late_fraction"] = 1.0
    assert result.diagnostics()["late_fraction"] == 0


def test_the_variance_warning_needs_one_replicate_to_hold_more_than_half_the_variance():
    # Shares of 0.5 and 0.58 in the variance of the mean or the second moment.
    assert issues(synthetic([2] * 200, [0.0] * 198 + [10.0, -10.0], k=5)) == []
    found = issues(synthetic([2] * 200, [0.0] * 198 + [11.0, -10.0], k=5))
    assert [issue.kind for issue in found] == ["variance"]


@pytest.mark.parametrize(("outlier", "kinds"), [(2.1, []), (2.2, ["variance"])])
def test_below_161_replicates_the_variance_warning_needs_160_times_the_others_mean(outlier, kinds):
    # At R = 20 the threshold is 160/179 = 0.894: these hold 0.886 and 0.895 of the variance
    # of the second moment.
    result = synthetic([2] * 20, np.r_[np.zeros(18), outlier, -1.0], k=5)
    assert [issue.kind for issue in issues(result)] == kinds


@pytest.mark.parametrize(("n", "kinds"), [(13, []), (14, ["variance"])])
def test_the_variance_warning_can_fire_from_14_replicates(n, kinds):
    # One outlier holds (n - 1)/n of each variance, the most possible: 0.923 against the
    # threshold 160/172 = 0.930 at n = 13, and 0.929 against 160/173 = 0.925 at n = 14.
    result = synthetic([2] * n, np.r_[1.0, np.zeros(n - 1)], k=5)
    assert [issue.kind for issue in issues(result)] == kinds


def test_tuning_chains_disagree_when_their_means_spread_wider_than_the_chains():
    def result(rhat):
        report = TuningReport(np.zeros(2), np.eye(2), np.full(4, 0.23), rhat, 100)
        return synthetic([2, 3], [0.0, 1.0], k=5, tuning=report)

    assert issues(result(np.array([1.0, 1.41]))) == []
    assert [issue.kind for issue in issues(result(np.array([1.0, 1.42])))] == ["tuning"]


@pytest.mark.parametrize(
    ("rhat", "disagree"), [([np.nan, 1.0], False), ([np.nan, 3.0, np.nan], True)]
)
def test_the_tuning_warning_names_coordinates_whose_r_hat_is_nan(rhat, disagree):
    # A NaN, where all four chains sat at one value of a coordinate, made the largest R-hat
    # NaN, which passed the check and hid a disagreement in another coordinate.
    report = TuningReport(np.zeros(2), np.eye(2), np.full(4, 0.23), np.array(rhat), 100)
    message = tuning_disagreement(report)
    assert ("disagree (R-hat up to 3.00)" in message) == disagree
    assert ("several modes" in message) == disagree
    # Conditional: the initial distribution may already cover every mode.
    conditional = "; unless the initial distribution already covers every mode, use one that does"
    assert (conditional in message) == disagree
    nan = [i for i, value in enumerate(rhat) if np.isnan(value)]
    assert f"never moved in coordinates {nan} (R-hat NaN)" in message


@pytest.mark.parametrize(
    ("width", "k_rule", "kinds"),
    [
        (None, 5, []),
        (30.0, 5, []),
        (30.1, 5, ["wide"]),
        (30.1, 9, ["wide"]),
        (30.1, 4, []),
        (30.1, None, []),
    ],
)
def test_a_start_wider_than_thirty_times_the_target_is_listed_unless_k_passes_the_rules(
    width, k_rule, kinds
):
    # The run's k is 5: listed while it is at most the pilot rule's k.
    report = TuningReport(np.zeros(2), np.eye(2), np.full(4, 0.23), np.ones(2), 100, None, width)
    result = synthetic([2, 3], [0.0, 1.0], k=5, tuning=report)
    result._k_rule = k_rule
    assert [issue.kind for issue in issues(result)] == kinds
    if kinds:
        message = wide_start(report)
        assert message.startswith("the initial distribution is about 30 times wider")
        assert "use a narrower initial distribution, or else give a larger k" in message


def test_the_tuning_warning_names_a_coordinate_whose_steps_round_away():
    # At 2^70 a float64 is a multiple of 2^18, so steps of the target's scale, 1e3, round
    # away: every chain stays at 2^70, whose mean and variance are exact, and R-hat is NaN.
    start = np.column_stack([np.linspace(-2.0, 2.0, 100), np.full(100, 2.0**70)])

    def log_prob(x):
        return -0.5 * (x[..., 0] ** 2 + ((x[..., 1] - 2.0**70) / 1e3) ** 2)

    pilot = adaptive_metropolis(Target(log_prob, vectorize=True), start, 1, n_steps=200)
    message = tuning_disagreement(pilot.report())
    assert message.startswith("the tuning chains never moved in coordinates [1]")


def test_no_warning_fires_on_a_clean_gaussian_run():
    replicates = run(
        Target(gaussian_log_prob, vectorize=True),
        RandomWalk(np.eye(2)),
        Normal([1.0, 1.0], [1.0, 1.0]),
        range(100),
        rng=6,
        k=30,
        m=300,
        lag=30,
    )
    assert issues(Result(replicates)) == []


@pytest.mark.parametrize("column", [0, 1])
def test_the_variance_share_names_the_moment_and_coordinate_that_hold_it(column):
    # The coordinate is 1 or -1 about its mean 0 but for one replicate at 3, whose squared
    # deviation, the only one apart from the 99 others, holds the share 1 - 1/R of their
    # variance; it holds less of the mean's. Far from 0 the share is the same.
    normal = np.random.default_rng(7).standard_normal((100, 2))
    outlier = np.r_[np.repeat([1.0, -1.0], [48, 51]), 3.0]
    for offset in (0.0, 1000.0):
        values = np.insert(normal, column, outlier + offset, axis=1)
        found = synthetic([2] * 100, values, k=5).diagnostics()
        assert found["variance_share_of"] == f"the variance of x{column}"
        assert found["variance_share"] == pytest.approx(0.99)


def test_the_variance_share_names_the_replicate_that_holds_it():
    # Replicate 3 is the outlier; the pair 0, left out of the estimates, shifts the rows of
    # the others by one, so a row would read 2.
    values = np.r_[0.0, np.repeat([1.0, -1.0], [50, 49])]
    values = np.insert(values, 3, 30.0)
    result = synthetic([-1] + [2] * 100, values, k=5, max_iter=50, excludes_censored=True)
    assert result.diagnostics()["variance_share_replicate"] == 3
    assert any(issue.message.startswith("replicate 3 holds") for issue in issues(result))


def test_the_tail_index_is_that_of_tau_minus_the_lag_from_500_replicates():
    # With L = 30, tau - L + 1 = tau' for meeting times tau' + 29.
    tau = np.random.default_rng(8).geometric(0.1, size=500) + 1
    found = synthetic(tau[:499] + 29, np.zeros(499), lag=30).diagnostics()["tail_index"]
    assert np.isnan(found)
    found = synthetic(tau + 29, np.zeros(500), lag=30).diagnostics()["tail_index"]
    assert found == hill(tau, 50)


def test_the_tail_index_reads_the_pairs_that_met():
    # 505 of 520 pairs met: the tail holds a tenth of these, 50, and 499 are too few.
    tau = np.r_[np.random.default_rng(8).geometric(0.1, size=505) + 1, np.full(15, -1)]
    found = synthetic(tau, np.zeros(520), max_iter=500).diagnostics()["tail_index"]
    assert found == hill(tau[:505], 50)
    found = synthetic(tau[6:], np.zeros(514), max_iter=500).diagnostics()["tail_index"]
    assert np.isnan(found)


def test_without_late_pairs_the_upper_bound_of_the_late_fraction_is_the_rule_of_three():
    # Pairs that meet at k + L need no bias correction, so they are not late.
    found = synthetic([6] * 50, np.zeros(50), k=5).diagnostics()
    assert found["late_fraction"] == 0
    assert abs(found["late_fraction_upper"] - (1 - 0.05 ** (1 / 50))) < 1e-12


def test_censored_pairs_count_as_late():
    found = synthetic([2] * 8 + [-1] * 2, np.zeros(10), k=5, max_iter=50).diagnostics()
    assert found["late_fraction"] == 0.2


def test_pairs_censored_before_k_plus_lag_are_not_known_to_be_late():
    # A pair stopped at 7 can still meet at k + L = 8, so only the upper bound counts it.
    result = synthetic([4] * 6 + [-1] * 4, np.zeros(10), k=5, lag=3, max_iter=7)
    found = result.diagnostics()
    assert found["late_fraction"] == found["tv_bound_at_k"] == 0
    late = synthetic([4] * 6 + [-1] * 4, np.zeros(10), k=5, lag=3, max_iter=8).diagnostics()
    assert late["late_fraction"] == late["tv_bound_at_k"] == 0.4
    assert found["late_fraction_upper"] == late["late_fraction_upper"] > 0.4
    assert "late" not in {issue.kind for issue in issues(result)}


def test_the_slow_pair_threshold_is_ten_times_the_larger_of_the_lag_and_m():
    assert slow_pair_threshold(1, 10) == 10_000
    assert slow_pair_threshold(1, 2_000) == slow_pair_threshold(2_000, 1) == 20_000
    with pytest.raises(TypeError, match="lag must be an integer"):
        slow_pair_threshold("1", 2)


def test_the_relative_cost_divides_the_mean_cost_by_the_averaged_times():
    # Costs max(tau, m) + tau - L: 13, 15, 23 and 39.
    found = synthetic([3, 5, 12, 20], np.zeros(4), k=2, m=11).diagnostics()
    assert (found["mean_cost"], found["relative_cost"]) == (22.5, 2.25)


def test_hill_is_undefined_where_ties_make_the_smallest_value_the_threshold():
    # 92% ones and 8% twos gave 1.80, and a threshold moved to 2 gave inf; a light tail
    # above 98% twos read as heavy (DECISIONS #57).
    assert np.isnan(hill([1.0] * 460 + [2.0] * 40, 50))
    assert np.isnan(hill(np.r_[np.full(490, 2.0), np.arange(3.0, 13.0)], 50))
    # Without ties, the smallest value is the threshold at n_tail = n - 1.
    assert hill([1.0, 2.0, 4.0, 8.0], 3) == pytest.approx(1 / (2 * np.log(2)), rel=1e-12)


def test_variance_share_ignores_spreads_of_rounding():
    assert variance_share(np.r_[np.ones(99), 1 + 2**-52]) == 0


@pytest.mark.parametrize(
    ("values", "message"),
    [
        # NaN read as no variance, a share of 0.
        ([0.0, 0.0, np.nan, 100.0], "values must be finite"),
        (np.zeros((0, 2)), "R >= 1"),
        (np.zeros((2, 2, 2)), "shape"),
    ],
)
def test_variance_share_refuses_invalid_values(values, message):
    with pytest.raises(ValueError, match=message):
        variance_share(values)


@pytest.mark.parametrize(
    ("meeting_times", "lag", "t", "message"),
    [
        ([], 1, [0], "non-empty"),
        ([3, 4], 0, [0], "lag must be"),
        ([3, 4], 1, [2.9], "integers"),
        # Truncated to 2, silently.
        ([2.9, 3.0], 1, [1], "integers"),
        # A cast warning, then an IndexError.
        ([3, 4], 1, [np.inf], "integers"),
    ],
)
def test_the_tv_bound_refuses_invalid_arguments(meeting_times, lag, t, message):
    with pytest.raises(ValueError, match=message):
        tv_bound(meeting_times, lag, t)


def test_the_tv_bound_is_zero_long_after_every_meeting():
    # t = 1e20 overflowed the cast to int64 and raised IndexError.
    np.testing.assert_array_equal(tv_bound([3, 4], 1, [10, 1e20]), [[0.0, 0.0], [0.0, 0.0]])


@pytest.mark.parametrize(
    ("times", "distances", "message"),
    [
        ([-1, 2], [0.5, 0.5], "non-negative integers"),
        ([1.5, 2.5], [1.0, 1.0], "non-negative integers"),
        ([1, 2, 3], [0.5, 0.5], "one shape"),
        ([[1, 2]], [[1.0, 1.0]], "one shape"),
        ([1, 2], [np.nan, 1.0], "finite and non-negative"),
        ([1, 2], [-5.0, 1.0], "finite and non-negative"),
    ],
)
def test_the_w1_bound_refuses_invalid_distances(times, distances, message):
    with pytest.raises(ValueError, match=message):
        w1_bound(np.zeros(np.shape(times), dtype=int), times, distances, 2, 1, [0])


def test_the_tv_bound_at_k_of_the_diagnostics_is_the_bounds():
    rng = np.random.default_rng(9)
    result = synthetic(rng.geometric(0.2, size=200) + 3, rng.standard_normal(200), k=4, lag=3)
    assert result.diagnostics()["tv_bound_at_k"] == pytest.approx(
        result.tv_bound([4])[0][0], rel=1e-12
    )


@pytest.mark.parametrize(
    ("values", "n_tail", "error", "message"),
    [
        ([0.0, 1.0, 2.0], 1, ValueError, "values must be positive and finite"),
        ([1.0, 2.0, np.inf], 1, ValueError, "values must be positive and finite"),
        ([1.0, 2.0, np.nan], 1, ValueError, "values must be positive and finite"),
        ([], 1, ValueError, "below the number of values, 0"),
        ([1.0, 2.0, 3.0], 1.0, TypeError, "n_tail must be an integer"),
        (np.ones((4, 3)), 1, ValueError, r"values must have shape \(n,\)"),
        (2.0, 1, ValueError, r"values must have shape \(n,\)"),
    ],
)
def test_hill_refuses_invalid_arguments(values, n_tail, error, message):
    with pytest.raises(error, match=message):
        hill(values, n_tail)


@pytest.mark.parametrize(("lag", "m", "name"), [(0, 5, "lag"), (1, -5, "m")])
def test_slow_pair_threshold_refuses_a_lag_below_1_or_a_negative_m(lag, m, name):
    # slow_pair_threshold(0, -5) returned 10000.
    with pytest.raises(ValueError, match=f"{name} must be at least"):
        slow_pair_threshold(lag, m)


def marginal_report(q, p):
    return TuningReport(np.zeros(1), np.eye(1), marginal=(0, np.atleast_1d(q), np.atleast_1d(p)))


@pytest.mark.parametrize(("p", "kinds"), [(0.295, []), (0.28, ["marginal"])])
def test_the_marginal_warning_fires_beyond_the_t_cutoff(p, kinds):
    # Half of 100 replicates below q: the estimate 0.5 has the standard error
    # sqrt(100 / 396) / 10 = 0.0503, so 0.295 is 4.08 of them away and 0.28 is 4.38, about
    # the two-sided cutoff 4.18 of the t distribution with 99 degrees of freedom, whose
    # one-sided one is 3.99.
    result = synthetic([2] * 100, np.repeat([-1.0, 1.0], 50), k=5, tuning=marginal_report(0, p))
    assert [issue.kind for issue in issues(result)] == kinds


def test_the_marginal_warning_widens_its_cutoff_for_few_replicates():
    # 8 of 10 replicates below q: 0.8 has the standard error 0.133, 4.5 of them from 0.2,
    # inside the cutoff 7.0 of the t distribution with 9 degrees of freedom; four normal
    # standard errors warned on valid runs of 2 to 5 replicates.
    values = np.array([-1.0] * 8 + [1.0] * 2)
    assert issues(synthetic([2] * 10, values, k=5, tuning=marginal_report(0, 0.2))) == []


def test_the_marginal_warning_stays_silent_on_equal_replicates_strictly_inside_0_and_1():
    # Each of 20 replicates holds two atoms of weight 1/2, one each side of q: every
    # estimate is 1/2, the standard error is 0, and no binomial bound applies.
    replicates = Replicates(
        seed=root_seed(0),
        settings=Settings(5, 5, 1),
        index=np.arange(20),
        meeting_time=np.full(20, 2.0),
        atoms=np.tile([[-1.0], [1.0]], (20, 1)),
        weights=np.full(40, 0.5),
        owner=np.repeat(np.arange(20), 2),
        distance_owner=np.zeros(0, dtype=np.int64),
        distance_time=np.zeros(0, dtype=np.int64),
        distance=np.zeros(0),
        zero_density=np.zeros(0, dtype=np.int64),
        requested=np.arange(20),
    )
    assert issues(Result(replicates, tuning=marginal_report(0, 0.1))) == []


def test_the_marginal_warning_needs_two_replicates():
    # One replicate below q has the binomial chance 1e-5 under p = 1e-5, yet one replicate
    # has no spread to judge it by.
    result = synthetic([2], [-1.0], k=5, tuning=marginal_report(0, 1e-5))
    assert [issue.kind for issue in issues(result)] == []


@pytest.mark.parametrize(
    ("value", "p", "kinds"),
    [(1.0, 0.37, []), (1.0, 0.40, ["marginal"]), (-1.0, 0.63, []), (-1.0, 0.60, ["marginal"])],
)
def test_equal_replicates_warn_when_their_binomial_chance_is_below_that_of_four_errors(
    value, p, kinds
):
    # 20 replicates all above q, so all 0, have the chance (1 - p)^20 under p, below
    # 2 Phi(-4) = 6.3e-5 for p above 0.383; all below q, so all 1, p^20, for p below 0.617.
    result = synthetic([2] * 20, np.full(20, value), k=5, tuning=marginal_report(0, p))
    assert [issue.kind for issue in issues(result)] == kinds


def test_the_marginal_warning_names_what_a_run_on_a_shifted_reference_misses():
    replicates = run(
        Target(gaussian_log_prob, vectorize=True),
        RandomWalk(np.eye(1) * 2.4**2),
        Normal([1.0], [2.0]),
        range(100),
        rng=6,
        k=20,
        m=200,
        lag=20,
    )
    p = np.array([0.1, 0.5, 0.9])
    # The standard normal's own quantiles: each estimate is about normal about p, so the
    # three exceed the t cutoff, 4.18 standard errors at R = 100, with chance about
    # 3 * 2 Phi(-4) = 2e-4.
    assert issues(Result(replicates, tuning=marginal_report(ndtri(p), p))) == []
    # A reference shifted by 3: P(x < 3 + ndtri(0.1)) is 0.957, not 0.1.
    (issue,) = issues(Result(replicates, tuning=marginal_report(3 + ndtri(p), p)))
    assert issue.kind == "marginal"
    assert "reference marginal of coordinate 0 (x0)" in issue.message
    assert "P(x0 < 1.718) is 0.953 ± 0.004 against 0.1" in issue.message
    assert "the run likely missed part of the distribution of x0" in issue.message
    # Every replicate is 1 at q = 50 only to within rounding, about 1e-15 with a standard
    # error near 1e-17: they count as all 1, whose chance is 0.9999^100 under 0.9999 and
    # 0.5^100 under 0.5.
    assert issues(Result(replicates, tuning=marginal_report(50.0, 0.9999))) == []
    (issue,) = issues(Result(replicates, tuning=marginal_report(50.0, 0.5)))
    assert "P(x0 < 50) is 1 in all 100 replicates, against 0.5" in issue.message
