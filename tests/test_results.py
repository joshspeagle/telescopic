import itertools
import sys
from dataclasses import replace
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np
import pytest
from scipy import stats

from references import (
    assert_same_outputs,
    assert_same_replicates,
    assert_z_scores,
    gaussian_log_prob,
    synthetic,
)
from telescopic import examples, results, sample
from telescopic.diagnostics import w1_bound
from telescopic.engine import run
from telescopic.estimators import unbiased_covariance, unbiased_variance, weighted_quantile
from telescopic.initial import Normal
from telescopic.kernels import Independence, Kernel, RandomWalk, State
from telescopic.results import Result
from telescopic.target import Target
from telescopic.warnings import ConvergenceWarning

TARGET = Target(gaussian_log_prob, vectorize=True)
SETTINGS = {"k": 2, "m": 12, "lag": 2}


def gaussian_run(indices, seed=1, target=TARGET, **settings):
    return run(
        target,
        RandomWalk(np.eye(2)),
        Normal([2.0, -1.0], [1.0, 1.0]),
        indices,
        rng=seed,
        **settings,
    )


def gaussian_result(n=40, **options):
    settings = SETTINGS | options
    return Result(gaussian_run(range(n), **settings), names=["a", "b"])


RESULT = gaussian_result()


@pytest.mark.parametrize(
    "result",
    [gaussian_result(2), gaussian_result(30, k=3, m=3, lag=1, max_iter=4)],
    ids=["two replicates", "some censored"],
)
def test_an_estimate_averages_the_replicates_with_a_student_t_interval(result):
    estimate = result.estimate(lambda x: x**2, level=0.9)
    values = result.measure.per_replicate(lambda x: x**2)
    error = values.std(axis=0, ddof=1) / np.sqrt(len(values))
    half_width = stats.t.ppf(0.95, len(values) - 1) * error
    np.testing.assert_array_equal(estimate.value, values.mean(axis=0))
    np.testing.assert_allclose(estimate.standard_error, error, rtol=1e-12)
    # One array, lower ends first, as the credible interval of the result.
    assert estimate.interval.shape == (2, 2)
    np.testing.assert_allclose(estimate.interval[0], estimate.value - half_width, rtol=1e-12)
    np.testing.assert_allclose(estimate.interval[1], estimate.value + half_width, rtol=1e-12)


@pytest.mark.parametrize(
    ("returned", "shown"),
    [
        (lambda x: None, "None"),
        (lambda x: [None] * len(x), r"\[None, "),
        (lambda x: ["1"] * len(x), r"\['1', "),
        (lambda x: np.exp(1j * x[:, 0]), "array"),
        (lambda x: {"a": x[:, 0]}, "an object of type dict"),
        (lambda x: [[1.0], [1.0, 2.0]], r"\[\[1.0\], "),
    ],
    ids=["None", "Nones", "strings", "complex", "dict", "ragged"],
)
def test_a_function_that_returns_no_real_numbers_raises_naming_h(returned, shown):
    # Nones gave nan, strings were parsed, and an imaginary part was dropped.
    match = f"h must return real numbers or booleans, .* not {shown}"
    for method in (RESULT.estimate, lambda h: RESULT.quantile(0.5, h)):
        with pytest.raises(TypeError, match=match):
            method(returned)


def test_a_function_may_return_booleans_integers_or_real_objects():
    expected = RESULT.estimate(lambda x: (x > 0).astype(float)).value
    for same in (
        lambda x: x > 0,
        lambda x: (x > 0).astype(np.int8),
        lambda x: (x > 0).astype(int).astype(object),
        lambda x: (x > 0).astype(object),
    ):
        np.testing.assert_array_equal(RESULT.estimate(same).value, expected)


def test_an_estimate_prints_its_value_to_two_digits_of_its_error():
    # A transit time printed as 2.459e+06 ± 4e-05, and its quantiles alike.
    times = 2459000.1234 + 1e-3 * np.linspace(-1, 1, 21)
    result = synthetic(np.arange(21) + 12_340, times)
    assert repr(result.mean()) == "Estimate([2459000.1234 ± 0.00014], R=21)"
    row = repr(result.summary()).splitlines()[1].split()
    assert row[:2] == ["x0", "2459000.1234"]
    assert row[4:] == ["2459000.1227", "2459000.1234", "2459000.1241"]
    assert "median 12350, 90% 12358, 99% 12360, max 12360" in repr(result.summary())


@pytest.mark.parametrize(
    ("value", "error", "text"),
    [
        (1.23456789, 0.1, "1.23457"),  # 6 digits at least
        (1.23456789, 2e-8, "1.23456789"),
        (5.000000000000001, 3e-16, "5"),  # 15 at most, so that rounding stays out
        (0.0, 1e-9, "0"),
        (2.0, 0.0, "2"),
        (1234567.0, np.nan, "1.23457e+06"),
        (1234567.0, np.inf, "1.23457e+06"),
    ],
)
def test_the_digits_of_a_value_follow_its_error(value, error, text):
    assert results._to_error(value, error) == text


def test_result_repr_names_its_settings_without_computing_diagnostics():
    result = gaussian_result(30, k=3, m=3, lag=1, max_iter=4)
    expected = (
        f"Result(R={result.n_replicates}, d=2, k=3, m=3, lag=1, "
        f"censored={result.n_censored}, interrupted=False)"
    )
    assert repr(result) == expected
    assert "_diagnostics" not in vars(result)


def test_an_estimate_from_one_replicate_raises_instead_of_an_undefined_interval():
    with pytest.raises(ValueError, match="at least 2 replicates, not 1"):
        gaussian_result(1).estimate(lambda x: x)


@pytest.mark.parametrize(
    ("meeting_times", "method", "needed"),
    [
        ([2, -1], lambda result: result.mean(), 2),
        ([2, -1], lambda result: result.cov(), 2),
        ([2, -1], lambda result: result.var(), 2),
        ([-1, -1], lambda result: result.quantile(0.5), 1),
    ],
    ids=["mean", "cov", "var", "quantile"],
)
def test_estimates_from_too_few_replicates_raise(meeting_times, method, needed):
    # Pairs left out of the estimates do not count: without the check, cov and var raised
    # the estimator's message and quantile an IndexError.
    result = synthetic(meeting_times, np.ones((2, 2)), max_iter=8, excludes_censored=True)
    message = f"at least {needed} replicates, not {needed - 1}"
    with pytest.raises(ValueError, match=message):
        method(result)


@pytest.mark.parametrize("block", [results._BLOCK, 14])
def test_the_covariance_combines_first_and_second_moments_coordinate_by_coordinate(
    block, monkeypatch
):
    # In one block of rows, and in blocks of 7 rows, the last one partial.
    monkeypatch.setattr(results, "_BLOCK", block)
    assert len(RESULT.measure.weights) % 7
    first = RESULT.measure.per_replicate(lambda x: x)
    second = np.array(
        [
            [
                RESULT.measure.per_replicate(lambda x, i=i, j=j: x[:, i] * x[:, j]).mean()
                for j in range(2)
            ]
            for i in range(2)
        ]
    )
    covariance = RESULT.cov()
    np.testing.assert_allclose(covariance, unbiased_covariance(first, second), atol=1e-12)
    np.testing.assert_array_equal(covariance, covariance.T)
    np.testing.assert_allclose(RESULT.var(), np.diag(covariance), rtol=1e-12)
    np.testing.assert_allclose(RESULT.std(), np.sqrt(np.maximum(0, np.diag(covariance))))


def test_variances_are_the_same_before_and_after_the_diagnostics():
    # var and the diagnostics read the same cached moments, which neither may change.
    before, after = gaussian_result(), gaussian_result()
    variances = before.var()
    after.diagnostics()
    np.testing.assert_array_equal(after.var(), variances)
    np.testing.assert_array_equal(before.var(), variances)


def test_variances_stay_exact_far_from_the_origin():
    # Moments about 0 would cancel catastrophically at an offset of 1e8 for a spread of 1.
    replicates = RESULT._replicates
    shifted = Result(replace(replicates, atoms=replicates.atoms + 1e8))
    np.testing.assert_allclose(shifted.cov(), RESULT.cov(), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(shifted.var(), RESULT.var(), rtol=1e-6)


def test_without_bias_corrections_quantiles_are_those_of_the_pooled_draws():
    # With k past every meeting, all weights are 1 / |S|: an ordinary empirical measure.
    # The levels avoid multiples of 1 / N, where rounding of the cumulative weights
    # decides between two neighboring atoms; the interval's are 0.2225 and 0.7775.
    result = gaussian_result(k=40, m=45, lag=1, max_iter=None)
    assert not result.measure.weights.min() < 0
    levels = [0.137, 0.503, 0.911]
    for dim in range(2):
        atoms = result.measure.atoms[:, dim]
        expected = np.quantile(atoms, levels, method="inverted_cdf")
        np.testing.assert_array_equal(result.quantile(levels)[:, dim], expected)
        central = np.quantile(atoms, [(1 - 0.555) / 2, (1 + 0.555) / 2], method="inverted_cdf")
        np.testing.assert_array_equal(result.credible_interval(0.555)[:, dim], central)


def test_quantile_of_h_equals_weighted_quantile_recipe():
    # The recipe applies h to every atom and divides the pooled weights by R; RESULT has
    # bias corrections, so some weights are negative.
    assert RESULT.measure.weights.min() < 0
    weights = RESULT.measure.weights / RESULT.n_replicates
    atoms = RESULT.measure.atoms
    product = atoms[:, 0] * atoms[:, 1]
    levels = [0.137, 0.503, 0.911]
    expected = weighted_quantile(product, weights, levels)
    np.testing.assert_array_equal(RESULT.quantile(levels, lambda x: x[:, 0] * x[:, 1]), expected)
    one_level = RESULT.quantile(0.503, lambda x: x[:, 0] * x[:, 1])
    assert one_level.shape == ()
    assert one_level == expected[1]
    # Values of shape (n, p) give a column per value, as the coordinates do.
    both = RESULT.quantile(levels, lambda x: np.column_stack([x[:, 0] * x[:, 1], x[:, 0]]))
    np.testing.assert_array_equal(both, np.column_stack([expected, RESULT.quantile(levels)[:, 0]]))
    central = weighted_quantile(product, weights, [0.16, 0.84])
    np.testing.assert_array_equal(RESULT.credible_interval(h=lambda x: x[:, 0] * x[:, 1]), central)


def test_quantiles_keep_apart_atoms_that_share_some_coordinates():
    # A Gibbs sweep changes some coordinates of consecutive atoms and keeps the others.
    values = [[0.0, 1.0], [0.0, 2.0], [0.0, 3.0], [0.0, 4.0]]
    np.testing.assert_array_equal(synthetic([2] * 4, values).quantile(0.6), [0.0, 3.0])


@pytest.mark.parametrize(
    ("dims", "limits"), [(0, (-2.0, 3.0)), ([1, 0], [(-3.0, 2.0), (-2.0, 3.0)])]
)
def test_histogram_bins_average_each_replicates_signed_mass_closing_only_the_last_bin(
    dims, limits
):
    masses, errors, edges = RESULT.histogram(dims, bins=7, range=limits)
    if np.ndim(dims) == 0:
        dims, edges, limits = [dims], [edges], [limits]
    for edge, limit in zip(edges, limits, strict=True):
        assert (edge[0], edge[-1]) == limit
    atoms, weights, owner = (
        RESULT.measure.atoms[:, dims],
        RESULT.measure.weights,
        RESULT.measure.replicate,
    )
    cells = itertools.product(*(itertools.pairwise(edge) for edge in edges))
    inside = [
        np.all(
            [
                (atoms[:, i] >= a) & ((atoms[:, i] < b) | (b == edges[i][-1]) & (atoms[:, i] == b))
                for i, (a, b) in enumerate(cell)
            ],
            axis=0,
        )
        for cell in cells
    ]
    per_replicate = np.array(
        [[weights[(owner == r) & cell].sum() for cell in inside] for r in range(40)]
    ).reshape(40, *masses.shape)
    np.testing.assert_allclose(masses, per_replicate.mean(axis=0), atol=1e-12)
    np.testing.assert_allclose(errors, per_replicate.std(axis=0, ddof=1) / np.sqrt(40), atol=1e-12)
    total, _, _ = RESULT.histogram(dims, bins=7)
    assert abs(total.sum() - 1) < 1e-12


@pytest.mark.parametrize("dims", [0, [0, 1]])
def test_histogram_keeps_an_atom_on_the_upper_edge_of_its_range(dims):
    # Each replicate's one atom of weight 1 lies on the edges [0, 1] of the range, so
    # closing the last bin counts all of the mass, as numpy.histogram does.
    values = np.array([[0.0, 0.0], [1.0, 1.0], [0.5, 1.0], [1.0, 0.25]])
    result = synthetic([1] * 4, values)
    limits = (0.0, 1.0) if np.ndim(dims) == 0 else [(0.0, 1.0)] * 2
    masses, _, _ = result.histogram(dims, bins=4, range=limits)
    assert masses.sum() == 1
    expected, _ = np.histogramdd(
        values[:, np.atleast_1d(dims)], bins=4, range=np.reshape(limits, (-1, 2))
    )
    np.testing.assert_array_equal(masses, expected / 4)
    # The default range ends at the largest atom, which the same rule keeps.
    automatic, _, _ = result.histogram(dims, bins=4)
    np.testing.assert_array_equal(automatic, masses)


def test_a_numpy_integer_of_bins_computes_as_a_python_integer():
    # 20 ** 2 wraps to 144 in uint8.
    masses, _, _ = RESULT.histogram([0, 1], bins=np.uint8(20))
    assert masses.shape == (20, 20)


class Redraw(Kernel):
    # Two states, 0 and 1: a step redraws from the target, P(1) = 0.2, with probability 1/4
    # and otherwise stays. The two chains of a pair move independently until they meet.
    def step(self, target, state, draws):
        u = draws.uniform()
        x = np.where(u < 0.25, (u < 0.05).astype(float), state.x[:, 0])[:, None]
        return State(x, target.log_prob(x)), np.ones(len(x))

    def coupled_step(self, target, state_x, state_y, draws):
        return self.step(target, state_x, draws)[0], self.step(target, state_y, draws)[0]


@pytest.mark.parametrize(
    ("settings", "p", "kept", "met_alone"),
    [
        ({"k": 0, "m": 0, "lag": 1, "max_iter": 2}, 0.2, 0.2, 0.12643312),
        ({"k": 0, "m": 1, "lag": 2, "max_iter": 4}, 1.0, 317 / 640, 0.81689937),
    ],
    ids=["stationary start", "far start"],
)
def test_a_capped_estimate_has_the_mean_of_the_chain_near_the_cap(settings, p, kept, met_alone):
    # From P(X_0 = 1) = p, E[X_t] = 0.2 + 0.75^t (p - 0.2), and the mean is its average over
    # l = k, ..., m at the last of l, l + L, ... up to the cap. An enumeration of the paths
    # gives the same number, and the mean over the pairs that met alone, which is off even
    # where the chain starts in its stationary law.
    target = Target(lambda x: np.log(np.where(x[:, 0] == 1, 0.2, 0.8)), vectorize=True)

    def start(rng):
        return np.array([float(rng.uniform() < p)])

    def z_scores(n, rng):
        result = Result(run(target, Redraw(), start, range(n), rng=rng, lanes=1024, **settings))
        assert result.n_replicates == n
        values = result.estimate(lambda x: x[:, 0], control_variates=False).replicates
        met = values[np.isfinite(result.meeting_times)]
        return np.array(
            [
                (values.mean() - kept) / stats.sem(values),
                (met.mean() - met_alone) / stats.sem(met),
            ]
        )

    assert_z_scores(z_scores, 10_000, seed=31)


def test_censored_pairs_are_listed_as_infinite_and_kept_in_the_estimates():
    result = gaussian_result(n=30, k=3, m=3, lag=1, max_iter=4)
    censored = np.isinf(result.meeting_times)
    assert 0 < result.n_censored == censored.sum() < 30
    assert result.n_replicates == result.n_kept == 30
    weights = result.measure.per_replicate(lambda x: np.ones(len(x)))
    np.testing.assert_allclose(weights, np.ones(30), rtol=1e-12)
    with pytest.warns(ConvergenceWarning) as record:  # censored pairs are also late
        result.check()
    assert any("reached max_iter = 4" in str(warning.message) for warning in record)
    with pytest.raises(RuntimeError, match="reached max_iter"):
        result.check(strict=True)


@pytest.mark.parametrize("excludes", [False, True], ids=["kept", "left out"])
def test_variance_and_quantiles_of_a_censored_run_use_the_replicates_it_counts(excludes):
    # 7 of 10 pairs met, each pair with one atom of weight 1: the moments are those of the 10
    # values, or of the 7 where the censored pairs are left out, divided by their number.
    values = np.random.default_rng(9).standard_normal((10, 2))
    result = synthetic(
        [1, 2, 3, 4, 5, 6, 7, -1, -1, -1], values, max_iter=8, excludes_censored=excludes
    )
    used = values[:7] if excludes else values
    assert (result.n_replicates, result.n_censored) == (len(used), 3)
    expected = unbiased_variance(used, np.mean(used**2, axis=0))
    np.testing.assert_allclose(result.var(), expected, rtol=1e-12)
    np.testing.assert_allclose(result.var(), np.diag(result.cov()), rtol=1e-12)
    np.testing.assert_allclose(result.std(), np.sqrt(expected), rtol=1e-12)
    median = np.quantile(used, 0.5, axis=0, method="inverted_cdf")
    np.testing.assert_array_equal(result.quantile(0.5), median)


def test_the_summary_reports_every_parameter_and_the_run():
    summary = RESULT.summary()
    as_dict = summary.to_dict()
    assert set(as_dict["parameters"]) == {"a", "b"}
    assert as_dict["parameters"]["a"]["mean"] == RESULT.mean().value[0]
    assert as_dict["n_replicates"] == 40
    assert "meeting times: median" in repr(summary)


def test_summary_repr_html_holds_every_column():
    summary = RESULT.summary()
    page = ElementTree.fromstring(summary._repr_html_())
    header, *rows = page.iter("tr")
    assert [cell.text for cell in header] == [None, *summary.table]
    for i, (row, name) in enumerate(zip(rows, summary.names, strict=True)):
        values = [f"{column[i]:.6g}" for column in summary.table.values()]
        assert [cell.text for cell in row] == [name, *values]
    items = [item.text for item in page.iter("li")]
    assert items == summary._footer_lines()
    assert any(item.startswith("meeting times: median") for item in items)


def test_summary_repr_html_escapes_the_names():
    summary = Result(RESULT._replicates, names=["<b>", "a&b"]).summary()
    text = summary._repr_html_()
    assert "<b>" not in text
    page = ElementTree.fromstring(text)
    assert [row[0].text for row in list(page.iter("tr"))[1:]] == ["<b>", "a&b"]


@pytest.mark.parametrize("d", [2, 10])
def test_summary_of_the_default_runs_fits_in_80_characters(d):
    # The issue's two-dimensional run printed a line of 130 characters, past the 83 that
    # a code output of the documentation holds at 1440 px. At d = 2 and 10 the longest
    # lines are now 75 and 76 characters (notes/experiments/i85_summary_width.py at
    # 46da27f).
    example = examples.gaussian(d)
    result = sample(example.log_prob, example.initial, vectorize=True, rng=0)
    assert max(len(line) for line in repr(result.summary()).splitlines()) <= 80


def test_summary_prints_the_kernel_on_its_own_line_to_4_significant_figures():
    kernel = RandomWalk(np.eye(2), scale=2.3812345678)
    lines = repr(Result(RESULT._replicates, kernel=kernel).summary()).splitlines()
    assert "kernel: RandomWalk(cov=<2x2>, scale=2.381, coupling='reflection')" in lines
    assert "scale=2.3812345678" in repr(kernel)


def test_summary_rounds_floats_but_not_dotted_tokens_in_the_kernel():
    # A version in a proposal's repr printed as '3.1.12', and 123456.7 as 123500.0.
    class Fitted:
        def sample(self, draws):
            raise NotImplementedError

        def log_density(self, x):
            raise NotImplementedError

        def __repr__(self):
            return "Fitted(version='3.10.12', scale=123456.7, shift=0.8989355)"

    summary = Result(RESULT._replicates, kernel=Independence(Fitted())).summary()
    expected = "Independence(proposal=Fitted(version='3.10.12', scale=1.235e+05, shift=0.8989))"
    assert f"kernel: {expected}" in summary._footer_lines()


def test_the_summary_prints_the_tail_index_on_its_own_line_from_500_replicates():
    tau = np.random.default_rng(8).geometric(0.1, size=500) + 1
    result = synthetic(tau, np.zeros(500))
    line = f"tail index of the meeting times: {result.diagnostics()['tail_index']:.3g}"
    assert line in repr(result.summary()).splitlines()
    assert "tail index" not in repr(synthetic(tau[:499], np.zeros(499)).summary())


def test_the_summary_converts_to_pandas():
    pytest.importorskip("pandas")
    assert list(RESULT.summary().to_pandas().index) == ["a", "b"]


def test_without_pandas_the_summary_names_the_extra_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "pandas", None)  # import pandas then fails
    with pytest.raises(ImportError, match=r"telescopic\[pandas\]"):
        RESULT.summary().to_pandas()


def test_a_result_missing_requested_replicates_is_interrupted_until_they_run():
    # Replicates 0 to 39 ran of 0 to 59 requested; a run of 40 to 59 completes them.
    interrupted = Result(replace(RESULT._replicates, requested=np.arange(60)))
    assert interrupted.interrupted
    assert "not exactly unbiased" in repr(interrupted.summary())
    rest = Result(gaussian_run(range(40, 60), **SETTINGS))
    assert not interrupted.merge(rest).interrupted


@pytest.mark.parametrize(
    ("names", "error", "message"),
    [
        (["a"], ValueError, "the atoms are points of dimension 2, but names gives 1"),
        (["a", "a"], ValueError, "names must be distinct"),
        ([0, 1], TypeError, "names must be a sequence of strings"),
        ("ab", TypeError, "names must be a sequence of strings"),
    ],
)
def test_names_must_be_distinct_strings_one_per_coordinate(names, error, message):
    with pytest.raises(error, match=message):
        Result(RESULT._replicates, names=names)


def test_names_from_an_iterator_are_read_once():
    assert Result(RESULT._replicates, names=iter(["a", "b"])).names == ["a", "b"]


def test_merging_two_runs_equals_one_run_over_both_sets_of_replicates():
    # Point by point, so that a replicate's bits do not depend on the rest of its run.
    def part(indices):
        return Result(gaussian_run(indices, 4, Target(gaussian_log_prob), **SETTINGS))

    merged, whole = part(range(5)).merge(part(range(5, 12))), part(range(12))
    np.testing.assert_array_equal(merged.meeting_times, whole.meeting_times)
    np.testing.assert_array_equal(merged.measure.atoms, whole.measure.atoms)
    np.testing.assert_array_equal(merged.measure.replicate, whole.measure.replicate)


def test_a_result_needs_the_signed_measures_of_its_replicates():
    # Every pair censored, so no missing atom shows that none were stored.
    replicates = run(
        TARGET,
        RandomWalk(np.eye(2), scale=1e-6),
        Normal([2.0, -1.0], [1.0, 1.0]),
        range(3),
        k=0,
        m=0,
        lag=1,
        max_iter=5,
        rng=1,
        store=False,
    )
    assert np.all(np.isinf(replicates.meeting_time))
    with pytest.raises(ValueError, match="store=True"):
        Result(replicates)


def test_a_result_with_no_replicates_raises_at_construction():
    # diagnostics() and check() divided by zero, and tv_bound() reduced an empty array.
    with pytest.raises(ValueError, match="at least one replicate"):
        synthetic([], [])


def test_meeting_time_quantiles_sort_censored_pairs_above_the_cap():
    # 4 of 10 pairs censored: the median is the 5th smallest meeting time, and the 90%
    # and 99% quantiles and the maximum fall on censored pairs. Over the pairs that met,
    # the median was 3.5 and the others at most 6.
    result = synthetic([1, 2, 3, 4, 5, 6, -1, -1, -1, -1], np.arange(10.0), max_iter=8)
    values = result.diagnostics()
    assert values["meeting_time_50"] == 5
    for key in ("meeting_time_90", "meeting_time_99", "meeting_time_max"):
        assert values[key] == np.inf
    assert "median 5, 90% > 8, 99% > 8, max > 8; censored 4" in repr(result.summary())


def test_censored_pairs_need_the_cap_of_their_run():
    tau = RESULT._replicates.meeting_time.copy()
    tau[0] = np.inf
    with pytest.raises(ValueError, match="max_iter of their run"):
        Result(replace(RESULT._replicates, meeting_time=tau))


def test_results_from_equal_array_seeds_merge():
    def part(indices):
        seed = np.random.SeedSequence(np.array([1, 2, 3, 4]))
        return Result(gaussian_run(indices, seed, **SETTINGS))

    assert part(range(3)).merge(part(range(3, 5))).n_replicates == 5


@pytest.mark.parametrize(
    ("call", "error", "message"),
    [
        (lambda r: r.histogram(5), ValueError, r"dims must be in \[0, 2\)"),
        (lambda r: r.histogram([0, 1.0]), TypeError, "dims must be an integer"),
        (lambda r: r.histogram([]), ValueError, "dims must name at least one coordinate"),
        (lambda r: r.histogram(0, bins=0), ValueError, "bins must be at least 1"),
        (lambda r: r.histogram([0, 1], range=(0.0, 1.0)), ValueError, r"range must have shape"),
        (lambda r: r.tv_bound([-1]), ValueError, "t must be non-negative"),
        (lambda r: r.w1_bound([-1]), ValueError, "t must be non-negative"),
        (lambda r: r.quantile(np.nan), ValueError, "q must be in"),
        (lambda r: r.quantile(0.5, lambda x: x[:1]), ValueError, "h must map atoms"),
    ],
)
def test_invalid_arguments_of_the_result_raise(call, error, message):
    with pytest.raises(error, match=message):
        call(RESULT)


def test_runs_with_equal_scipy_initial_distributions_merge():
    # Each prints its own address, as in two processes.
    first, second = (
        Result(
            gaussian_run(indices, **SETTINGS),
            initial=stats.multivariate_normal([2.0, -1.0], np.eye(2)),
        )
        for indices in (range(3), range(3, 5))
    )
    assert first.merge(second).n_replicates == 5


def test_a_merge_keeps_this_results_records_and_fills_the_missing_ones_from_the_other():
    kernel, initial, pilot = RandomWalk(np.eye(2)), Normal([2.0, -1.0], [1.0, 1.0]), np.ones(3)
    bare = Result(gaussian_run(range(3), **SETTINGS))
    full = Result(gaussian_run(range(3, 5), **SETTINGS), kernel=kernel, pilot=pilot)
    other = Result(gaussian_run(range(5, 7), **SETTINGS), kernel=RandomWalk(), initial=initial)
    for merged in (bare.merge(full).merge(other), bare.merge(full, other)):
        assert merged.kernel is kernel
        assert merged.initial is initial
        assert merged.pilot is pilot
        assert merged.tuning is None


def test_a_merge_of_many_results_equals_the_merges_of_pairs_and_one_run():
    parts = [
        Result(gaussian_run(indices, **SETTINGS))
        for indices in (range(3), range(6, 9), range(3, 6))
    ]
    parts[1]._k_rule = 4
    merged = parts[0].merge(*parts[1:])
    assert_same_replicates(
        merged._replicates, parts[0].merge(parts[1]).merge(parts[2])._replicates
    )
    assert_same_outputs(merged._replicates, gaussian_run(range(9), **SETTINGS))
    assert merged._k_rule == 4


def test_a_merge_needs_another_result():
    with pytest.raises(TypeError, match="at least one other Result"):
        RESULT.merge()
    with pytest.raises(TypeError, match=r"others must be telescopic\.Result objects, not list"):
        RESULT.merge([RESULT])


@pytest.mark.parametrize(
    ("rules", "merged_rule"), [((3, 7), 7), ((5, None), 5), ((None, None), None)]
)
def test_a_merge_takes_the_larger_of_the_pilot_rules_k(rules, merged_rule):
    # A wide start stays listed when either part's pilot rule reached the shared k.
    first = Result(gaussian_run(range(3), **SETTINGS))
    second = Result(gaussian_run(range(3, 5), **SETTINGS))
    first._k_rule, second._k_rule = rules
    assert first.merge(second)._k_rule == merged_rule
    assert second.merge(first)._k_rule == merged_rule


def test_the_default_w1_times_reach_a_censored_pairs_last_distance():
    replicates = gaussian_run(range(40), **SETTINGS, max_iter=13)
    result = Result(replicates)
    assert result.n_censored
    bound, error = result.w1_bound()
    assert len(bound) == replicates.distance_time.max() - result.lag + 1
    assert bound[-1] > 0
    # The bound averages over every replicate, censored ones included, as the TV bound.
    times = np.arange(len(bound))
    expected = w1_bound(
        replicates.distance_owner,
        replicates.distance_time,
        replicates.distance,
        40,
        result.lag,
        times,
    )
    np.testing.assert_array_equal((bound, error), expected)


def test_tv_bound_counts_a_censored_pair_as_meeting_after_its_cap():
    # The engine compares the chains at the cap, 25, before censoring a pair, so its
    # meeting time is at least 26. With L = 3 the term of a pair is
    # max(0, ceil((tau - L - t) / L)), and 26 adds 1 to the cap's where 3 divides 22 - t.
    tau = np.array([4, 7, 9, 12, 20, -1, -1])
    result = synthetic(tau, np.zeros(7), k=19, lag=3, max_iter=25)
    known = np.where(tau < 0, 26, tau)
    t = np.arange(30)
    terms = np.maximum(0, np.ceil((known[:, None] - 3 - t) / 3))
    expected = np.minimum(1, terms.mean(axis=0))
    np.testing.assert_allclose(result.tv_bound(t)[0], expected, rtol=1e-12)
    np.testing.assert_allclose(result.tv_bound()[0], expected[: 26 - 3], rtol=1e-12)
    assert result.diagnostics()["tv_bound_at_k"] == pytest.approx(4 / 7, rel=1e-12)


def test_the_default_bound_times_end_where_the_bound_vanishes():
    bound = RESULT.tv_bound()[0]
    assert len(bound) == int(RESULT.meeting_times.max()) - RESULT.lag
    assert bound[-1] > 0


POINTWISE = Target(gaussian_log_prob)


def kept_and_alone(keep=13, n=40):
    # A run of n replicates that keeps those below keep, and a run of those alone, both
    # evaluated point by point so that a replicate is bitwise the same in either; the cap
    # censors some kept pairs.
    options = SETTINGS | {"max_iter": 14, "target": POINTWISE}
    reduced = Result(gaussian_run(range(n), keep=keep, **options))
    alone = Result(gaussian_run(range(keep), **options))
    return reduced, alone


def test_kept_subset_methods_equal_those_of_a_run_of_the_kept_indices():
    reduced, alone = kept_and_alone()
    assert reduced.n_censored
    assert 0 < reduced.n_kept == alone.n_replicates < reduced.n_replicates
    for name in ("atoms", "weights", "replicate"):
        np.testing.assert_array_equal(getattr(reduced.measure, name), getattr(alone.measure, name))
    mine, theirs = reduced.estimate(np.sin, level=0.9), alone.estimate(np.sin, level=0.9)
    for name in ("value", "standard_error", "interval", "replicates"):
        np.testing.assert_array_equal(getattr(mine, name), getattr(theirs, name), name)
    np.testing.assert_array_equal(reduced.quantile([0.1, 0.5]), alone.quantile([0.1, 0.5]))
    np.testing.assert_array_equal(reduced.credible_interval(), alone.credible_interval())
    for dims in (0, [0, 1]):
        for mine, theirs in zip(reduced.histogram(dims, 7), alone.histogram(dims, 7), strict=True):
            np.testing.assert_array_equal(mine, theirs)
    np.testing.assert_array_equal(reduced.w1_bound(), alone.w1_bound())


def test_reduced_mean_and_cov_agree_with_full_ones_within_rounding():
    # Claim M1: the moments give the estimators of the atoms, whatever the centers.
    full = gaussian_result(max_iter=14)
    reduced = gaussian_result(max_iter=14, keep=5)
    mine, theirs = reduced.mean(), full.mean()
    for name in ("value", "standard_error", "interval", "replicates"):
        np.testing.assert_allclose(getattr(mine, name), getattr(theirs, name), rtol=1e-13)
    scale = np.max(np.abs(full.cov()))
    np.testing.assert_allclose(reduced.cov(), full.cov(), rtol=0, atol=1e-13 * scale)
    np.testing.assert_allclose(reduced.var(), full.var(), rtol=0, atol=1e-13 * scale)
    np.testing.assert_allclose(reduced.std(), full.std(), rtol=1e-12)


def test_variance_share_agrees_with_and_without_keep():
    # Both modes take the second moments about the mean estimate.
    full = gaussian_result(n=60).diagnostics()
    reduced = gaussian_result(n=60, keep=5).diagnostics()
    assert abs(reduced["variance_share"] - full["variance_share"]) < 1e-12
    for key in ("variance_share_of", "variance_share_replicate"):
        assert reduced[key] == full[key]


def test_summary_names_the_replicates_behind_each_column():
    result = gaussian_result(n=60, keep=20, max_iter=14)
    summary = result.summary()
    assert summary.footer["keep"] == 20
    assert summary.footer["n_kept"] == result.n_kept == result.measure.n_replicates
    assert result.n_kept < result.n_replicates
    line = (
        f"mean, standard error and std from all R = {result.n_replicates}; quantiles from "
        f"the R = {result.n_kept} kept replicates (indices below 20)"
    )
    assert line in " ".join(repr(summary).split())
    assert summary.to_dict()["n_kept"] == result.n_kept
    assert repr(result).startswith(f"Result(R={result.n_replicates}, kept={result.n_kept}, d=2")
    assert "kept" not in repr(gaussian_result())


def test_summary_with_no_kept_replicate_shows_nan_quantiles():
    result = gaussian_result(keep=0)
    summary = result.summary()
    for column in ("q16", "q50", "q84"):
        assert np.isnan(summary.table[column]).all()
    assert np.isfinite(summary.table["mean"]).all()
    assert f"all R = {result.n_replicates}; no kept replicate" in repr(summary)
    with pytest.raises(ValueError, match="at least 2 kept replicates, not 0; run with"):
        result.estimate(np.sin)
    with pytest.raises(ValueError, match="at least 1 kept replicate, not 0"):
        result.w1_bound()


def test_chains_are_the_averaged_states_of_the_kept_replicates():
    replicates = gaussian_run(
        range(30), k=3, m=15, lag=2, thin=4, max_iter=17, keep=20, keep_paths=True
    )
    result = Result(replicates)
    chains = result.chains()
    kept = np.arange(20)
    assert result.n_censored
    assert chains.shape == (len(kept), 4, 2)
    for chain, index in zip(chains, kept, strict=True):
        np.testing.assert_array_equal(chain, replicates.paths[index][0][[3, 7, 11, 15]])
    with pytest.raises(ValueError, match="without the times"):
        synthetic([1, 2, 3], [0.0, 1.0, 2.0]).chains()


def test_datatree_holds_the_chains_by_name_replicate_and_time():
    pytest.importorskip("arviz_base")
    result = Result(
        gaussian_run(range(30), k=3, m=15, lag=2, thin=4, max_iter=17, keep=20),
        names=["a", "b"],
    )
    posterior = result.to_datatree()["posterior"]
    np.testing.assert_array_equal(posterior["chain"], np.arange(20))
    np.testing.assert_array_equal(posterior["draw"], [3, 7, 11, 15])
    assert list(posterior.data_vars) == result.names
    chains = result.chains()
    for i, name in enumerate(result.names):
        assert posterior[name].dims == ("chain", "draw")
        np.testing.assert_array_equal(posterior[name], chains[..., i])


@pytest.mark.parametrize("names", [["chain", "b"], ["a", "draw"], ["a/1", "b"]])
def test_to_datatree_refuses_names_that_arviz_reserves(names):
    result = Result(RESULT._replicates, names=names)
    with pytest.raises(ValueError, match=r"names \[.+\] cannot name ArviZ variables"):
        result.to_datatree()


@pytest.mark.parametrize("arviz_base", [None, SimpleNamespace(__version__="0.6.0")])
def test_without_arviz_1_to_datatree_names_the_extra_to_install(monkeypatch, arviz_base):
    # None makes the import fail; the namespace stands for the standalone arviz-base 0.x.
    monkeypatch.setitem(sys.modules, "arviz_base", arviz_base)
    with pytest.raises(ImportError, match=r"ArviZ 1\.0 or later.*telescopic\[arviz\]"):
        RESULT.to_datatree()


def test_writing_to_the_replicates_of_a_reduced_mean_changes_no_later_estimate():
    result = gaussian_result(keep=5)
    mean, cov = result.mean(), result.cov()
    mean.replicates[:] = 0.0
    np.testing.assert_array_equal(result.mean().value, mean.value)
    np.testing.assert_array_equal(result.cov(), cov)
