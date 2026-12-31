from dataclasses import replace

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

import matplotlib.pyplot as plt

import telescopic
from references import gaussian_log_prob, synthetic
from telescopic import plotting
from telescopic.engine import run
from telescopic.initial import Normal
from telescopic.kernels import RandomWalk
from telescopic.target import Target
from telescopic.warnings import ConvergenceWarning

INIT = Normal([2.0, -1.0], [4.0, 4.0])
# A cap that censors some pairs, so that the plots show them.
with pytest.warns(ConvergenceWarning):
    RESULT = telescopic.sample(
        gaussian_log_prob, INIT, 30, kernel=RandomWalk(np.eye(2)), k=5, m=10, max_iter=12, rng=1
    )


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_a_late_pair_leaves_the_histogram_of_meeting_times_few_bars(monkeypatch):
    # NumPy 1.26's "auto" has no cap: 499 pairs that met by t = 40 and one at 20,000 gave
    # a histogram of 15,873 bars.
    module = getattr(np.lib, "_histograms_impl", None)  # NumPy 2, given 1.26's rule
    if module is not None:
        selectors = module._hist_bin_selectors
        monkeypatch.setitem(selectors, "auto", selectors["fd"])
    times = np.append(1.0 + np.random.default_rng(0).geometric(0.2, 499), 20_000.0)
    histogram, _ = synthetic(times, np.zeros(500)).plot_meeting_times()
    assert len(histogram.patches) == np.ceil(2 * np.sqrt(500))
    assert sum(patch.get_height() for patch in histogram.patches) == 500


def test_the_survival_curve_ends_at_the_censored_fraction():
    # Censored pairs counted as meeting at the cap, so the curve dropped to 0 there.
    histogram, survival = RESULT.plot_meeting_times()
    shifted = RESULT.meeting_times - RESULT.lag
    met = np.isfinite(shifted).sum()
    assert sum(patch.get_height() for patch in histogram.patches) == met
    assert histogram.patches[0].get_x() == np.min(shifted)
    t, above = survival.lines[0].get_data()
    assert RESULT.n_censored > 0
    assert t[-1] == RESULT.max_iter - RESULT.lag
    assert above[-1] == RESULT.n_censored / len(shifted)
    np.testing.assert_allclose(above, [np.mean(shifted > s) for s in t])
    assert survival.get_yscale() == "log"


def test_the_survival_curve_of_an_array_is_that_of_its_result():
    # RESULT has censored pairs, which the array gives as inf with the cap beside it.
    _, expected = RESULT.plot_meeting_times()
    ax = plotting.survival(RESULT.meeting_times, RESULT.lag, max_iter=RESULT.max_iter)
    for mine, theirs in zip(ax.lines[0].get_data(), expected.lines[0].get_data(), strict=True):
        np.testing.assert_array_equal(mine, theirs)
    assert ax.get_yscale() == "log"
    plotting.survival(RESULT.meeting_times[np.isfinite(RESULT.meeting_times)], RESULT.lag, ax)
    assert len(ax.lines) == 2


@pytest.mark.parametrize(
    ("times", "options", "message"),
    [
        ([3.0, np.inf], {}, "give their max_iter"),
        ([0.0, 3.0], {}, "integers from lag = 1 on"),
        ([2.5, 3.0], {}, "integers from lag = 1 on"),
        ([3.0, -np.inf], {"max_iter": 9}, "integers from lag = 1 on"),
        ([3.0, np.nan], {"max_iter": 9}, "integers from lag = 1 on"),
        ([], {}, "non-empty"),
    ],
)
def test_the_survival_curve_refuses_invalid_meeting_times(times, options, message):
    with pytest.raises(ValueError, match=message):
        plotting.survival(times, 1, **options)


def test_the_tv_bound_plot_draws_the_bound_and_marks_k():
    ax = RESULT.plot_tv_bound()
    t, bound = ax.lines[0].get_data()
    assert t[0] == 0
    np.testing.assert_array_equal(bound, RESULT.tv_bound(t)[0])
    # Two standard errors about the average before its cap, capped and cut at the bottom
    # of the axis: where the cap holds the average 2 standard errors above 1, the band is
    # the line at 1, not an interval below it.
    band = ax.collections[0].get_paths()[0].vertices
    assert band[:, 1].max() <= 1
    assert band[:, 1].min() >= ax.get_ylim()[0]
    average, error = RESULT._tv_average(t)
    capped = t[average - 2 * error >= 1]
    assert len(capped)
    np.testing.assert_array_equal(band[np.isin(band[:, 0], capped), 1], 1)
    assert ax.get_yscale() == "log"
    assert ax.lines[-1].get_xdata()[0] == RESULT.k


def test_pairs_that_all_met_at_the_lag_plot_without_a_log_scale():
    replicates = RESULT._replicates
    met = np.full(len(replicates.index), float(RESULT.lag))
    result = telescopic.Result(replace(replicates, meeting_time=met))
    assert result.plot_meeting_times()[1].get_yscale() == "linear"
    assert result.plot_tv_bound().get_yscale() == "linear"


def test_marginal_plots_draw_signed_densities_with_error_boxes():
    axes = RESULT.plot_marginals(bins=10)
    assert [ax.get_xlabel() for ax in axes] == RESULT.names
    for dim, ax in enumerate(axes):
        masses, errors, edges = RESULT.histogram(dim, bins=10)
        widths = np.diff(edges)
        bars, boxes = ax.patches[:10], ax.patches[10:]
        np.testing.assert_allclose([bar.get_height() for bar in bars], masses / widths)
        np.testing.assert_allclose([box.get_y() for box in boxes], (masses - 2 * errors) / widths)
        np.testing.assert_allclose([box.get_height() for box in boxes], 4 * errors / widths)


def test_corner_plots_put_marginals_on_the_diagonal_and_joint_densities_below():
    grid = RESULT.plot_corner(bins=8)
    assert grid.shape == (2, 2)
    assert grid[0, 0].patches
    assert not grid[0, 1].axison
    density = np.asarray(grid[1, 0].collections[0].get_array()).reshape(8, 8)
    (masses_x, _, edges_x), (masses_y, _, edges_y) = (RESULT.histogram(dim, 8) for dim in (0, 1))
    masses = density * np.outer(np.diff(edges_y), np.diff(edges_x))
    np.testing.assert_allclose(masses.sum(axis=0), masses_x, atol=1e-12)
    np.testing.assert_allclose(masses.sum(axis=1), masses_y, atol=1e-12)


def test_plots_draw_on_the_axes_they_are_given():
    axes = plt.subplots(1, 4)[1]
    assert RESULT.plot_meeting_times(axes[:2]) == list(axes[:2])
    assert RESULT.plot_tv_bound(axes[2]) is axes[2]
    assert RESULT.plot_marginals(1, axes=axes[3]) == [axes[3]]


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda axes: RESULT.plot_meeting_times(axes[:3]), "axes must hold 2 Axes, not 3"),
        (lambda axes: RESULT.plot_marginals([0, 1], axes=axes[:1]), "axes must hold 2 Axes"),
        (lambda axes: RESULT.plot_marginals([0, 2]), r"dims must be in \[0, 2\)"),
        (lambda axes: RESULT.plot_corner([-1]), r"dims must be in \[0, 2\)"),
    ],
)
def test_invalid_plot_arguments_raise_before_drawing(call, message):
    axes = plt.subplots(1, 3)[1]
    with pytest.raises(ValueError, match=message):
        call(axes)
    assert not any(ax.has_data() for ax in axes)


ONE = telescopic.Result(
    run(Target(gaussian_log_prob), RandomWalk(np.eye(2)), INIT, range(1), rng=2, k=1, m=5, lag=1)
)


@pytest.mark.parametrize("plot", ["plot_marginals", "plot_corner"])
@pytest.mark.parametrize(
    ("result", "bins", "message"),
    [(RESULT, 0, "bins must be at least 1"), (ONE, 20, "at least 2 replicates")],
)
def test_histogram_plots_refuse_their_arguments_before_opening_a_figure(
    plot, result, bins, message
):
    with pytest.raises(ValueError, match=message):
        getattr(result, plot)(bins=bins)
    assert plt.get_fignums() == []


def test_paths_need_the_paths_of_the_engine():
    replicates = run(
        Target(gaussian_log_prob),
        RandomWalk(np.eye(2)),
        INIT,
        range(3),
        rng=2,
        k=1,
        m=5,
        lag=1,
        keep_paths=True,
    )
    ax = plotting.paths(replicates)
    assert [line.get_color() for line in ax.lines].count(plotting.CHAIN_Y) == 3
    with pytest.raises(ValueError, match="keep_paths=True"):
        plotting.paths(RESULT._replicates)
    with pytest.raises(ValueError, match="n must be at least 1"):
        plotting.paths(replicates, n=0)
    # An integer raised an error that did not name dims.
    for dims, message in (((0, 2), r"dims must be in \[0, 2\)"), (1, "dims must be two")):
        with pytest.raises(ValueError, match=message):
            plotting.paths(replicates, dims=dims)


def test_paths_in_one_dimension_shift_y_by_the_lag():
    initial = Normal([3.0], [[1.0]])
    replicates = run(
        Target(gaussian_log_prob),
        RandomWalk(np.eye(1)),
        initial,
        [0],
        rng=3,
        k=1,
        m=5,
        lag=3,
        keep_paths=True,
    )
    x, y = plotting.paths(replicates).lines
    assert (x.get_xdata()[0], y.get_xdata()[0]) == (0, 3)


# Four pairs from x = 5 in one dimension, which meet at t = 3, 2, 2 and 9, before m.
PAIRS = run(
    Target(gaussian_log_prob),
    RandomWalk(np.eye(1)),
    Normal([5.0], [[1.0]]),
    range(4),
    rng=1,
    k=5,
    m=20,
    lag=1,
    keep_paths=True,
)


def test_paths_time_axis_has_integer_ticks():
    # The ticks were 0.0, 2.5, 5.0, ..., though time is an integer.
    ticks = plotting.paths(PAIRS, n=4).get_xticks()
    np.testing.assert_array_equal(ticks, np.round(ticks))


def test_paths_turn_to_the_met_color_at_the_meeting_time():
    lines = plotting.paths(PAIRS, n=4).lines
    assert len(lines) == 12
    for i in range(4):
        x, y, met = lines[3 * i : 3 * i + 3]
        tau = int(PAIRS.meeting_time[i])
        x_path, y_path = PAIRS.paths[i]
        assert (x.get_color(), y.get_color(), met.get_color()) == (
            plotting.CHAIN_X,
            plotting.CHAIN_Y,
            plotting.MET,
        )
        np.testing.assert_array_equal(x.get_xdata(), np.arange(tau + 1))
        np.testing.assert_array_equal(x.get_ydata(), x_path[: tau + 1, 0])
        np.testing.assert_array_equal(y.get_xdata(), 1 + np.arange(tau))
        np.testing.assert_array_equal(y.get_ydata(), y_path[:, 0])
        np.testing.assert_array_equal(met.get_xdata(), np.arange(tau, PAIRS.settings.m + 1))
        np.testing.assert_array_equal(met.get_ydata(), x_path[tau:, 0])


def test_paths_keep_the_legend_entries_of_the_axes_they_are_given():
    # The legend of the three lines replaced the caller's legend.
    ax = plt.subplots()[1]
    ax.axhline(0, label="target mean")
    ax.legend()
    plotting.paths(PAIRS, ax=ax)
    labels = [text.get_text() for text in ax.get_legend().get_texts()]
    assert labels == ["target mean", "$X$", "$Y$ (shifted by the lag)", "after the meeting"]


def test_plots_of_a_reduced_run_draw_its_kept_replicates():
    # The marginals and the pairs of a run that keeps replicates 0 to 12 are those of a run
    # of them alone; the divisors are the kept replicates', not R.
    def result(indices, **options):
        replicates = run(
            Target(gaussian_log_prob),
            RandomWalk(np.eye(2)),
            INIT,
            indices,
            rng=3,
            k=2,
            m=8,
            lag=2,
            **options,
        )
        return telescopic.Result(replicates)

    reduced, alone = result(range(40), keep=13), result(range(13))
    for ax, other in zip(reduced.plot_marginals(), alone.plot_marginals(), strict=True):
        heights = [patch.get_height() for patch in ax.patches]
        assert heights == [patch.get_height() for patch in other.patches]
    mine, theirs = reduced.plot_corner(), alone.plot_corner()
    np.testing.assert_array_equal(
        mine[1, 0].collections[0].get_array(), theirs[1, 0].collections[0].get_array()
    )
