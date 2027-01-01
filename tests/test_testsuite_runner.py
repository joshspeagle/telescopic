"""Check the runner of the test suite and the rules by which it judges runs."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from telescopic import testsuite
from telescopic.initial import Normal
from telescopic.kernels import RandomWalk
from telescopic.testsuite import _runner

RUNS, PARAMETERS = 20, 3
ERROR, REFERENCE_ERROR = 0.02, 0.01
KINDS = {"means": slice(0, 3), "second moments": slice(3, 6), "probabilities": slice(6, 15)}
INDEPENDENT = {"means": 1 / 3, "second moments": 1 / 3, "probabilities": 1 / 9}


def judge(value, error, reference, reference_error, overlap=INDEPENDENT):
    """The rules on estimates of shape (runs, 5, parameters): one row of means, one of second
    moments and three of probabilities."""
    known = {
        kind: testsuite.Reference(
            ["q"] * (columns.stop - columns.start),
            lambda x: x,
            reference.ravel()[columns],
            reference_error.ravel()[columns],
            overlap=overlap[kind],
        )
        for kind, columns in KINDS.items()
    }
    problem = testsuite.Problem("known", None, None, None, np.zeros(1), reference=known)
    return _runner.judge(value.reshape(len(value), -1), error.reshape(len(error), -1), problem)


def simulated(seed, error=ERROR, reference_error=REFERENCE_ERROR):
    """Estimates that are right by construction, with the errors they claim."""
    rng = np.random.default_rng(seed)
    truth = rng.normal(size=(5, PARAMETERS))
    error = np.broadcast_to(error, (RUNS, 5, PARAMETERS)).copy()
    reference = truth + reference_error * rng.normal(size=truth.shape)
    value = truth + error * rng.normal(size=error.shape)
    return value, error, reference, np.full(truth.shape, reference_error)


def failures(coverage):
    return {name for name, share in coverage.items() if share < 0.8}


def gaussian(**changes):
    return dataclasses.replace(testsuite.load("gaussian", d=2), **changes)


def once(problem, seed=20261201, **options):
    return _runner.run_once(problem, problem.initial, seed, options)


def test_a_run_on_a_known_target_agrees_with_its_reference():
    problem = testsuite.load("mixture_equal_6", d=2)
    assert "probabilities" in problem.reference
    record = once(problem)
    assert record["status"] == "done"
    comparison = problem.check(record["value"], record["standard_error"])
    assert comparison.ok
    assert np.abs(comparison.z).max() <= 5
    assert record["evaluations"] > 0
    json.dumps(record)


def test_the_runner_counts_each_point_once_with_its_gradient():
    problem = gaussian()
    counted = _runner._Counted(problem)
    x = np.zeros((3, 2))
    counted.log_prob(x)
    value, gradient = counted.log_prob_and_grad(x)
    np.testing.assert_array_equal(value, problem.log_prob(x))
    np.testing.assert_array_equal(gradient, problem.grad(x))
    assert counted.evaluations == 6


def test_a_run_past_its_budget_and_an_error_are_recorded():
    assert once(gaussian(budget=50))["status"] == "over budget"

    def constrain(x):
        raise RuntimeError("no transformed parameters here")

    record = once(gaussian(constrain=constrain))
    assert record["status"] == "error"
    assert "no transformed parameters" in record["error"]


def test_an_estimate_that_is_not_finite_counts_as_an_error():
    record = once(gaussian(constrain=lambda x: np.where(x > 0, np.inf, x)))
    assert record["status"] == "error"


@pytest.mark.parametrize(
    "error",
    [
        ERROR,
        REFERENCE_ERROR / 20,  # all runs then share the reference's error
        np.where(np.arange(RUNS) == 0, 1.0, ERROR)[:, None, None],  # one imprecise run
    ],
)
def test_the_rules_pass_right_estimates(error):
    verdicts = [judge(*simulated(seed, error)) for seed in range(100)]
    assert np.mean([verdict["accurate"] for verdict in verdicts]) >= 0.95
    assert np.mean([verdict["covers"] for verdict in verdicts]) >= 0.95


def test_quantities_that_move_together_miss_a_coarse_reference_together():
    # Every run and every quantity then shares the one error of the reference.
    passed = 0
    for seed in range(100):
        rng = np.random.default_rng(seed)
        reference_error = np.full((5, PARAMETERS), REFERENCE_ERROR)
        reference = reference_error * rng.normal()
        error = np.full((RUNS, 5, PARAMETERS), REFERENCE_ERROR / 20)
        value = error * rng.normal(size=error.shape)
        verdict = judge(value, error, reference, reference_error, dict.fromkeys(KINDS, 1.0))
        passed += verdict["covers"]
    assert passed >= 95


def test_the_limit_of_coverage_follows_the_error_that_the_runs_share():
    # Half of each interval's variance is shared, and all intervals cover.
    ones, zeros = np.ones((RUNS, 15)), np.zeros((RUNS, 15))
    overlap = dict(zip(KINDS, [1.0, 0.5, 0.0], strict=True))
    result = _runner._coverage(zeros, ones, ones[0], KINDS, overlap, "reference")
    for (share, limit), together, n in zip(
        result.values(), [1.0, 0.5, 0.0], [60, 60, 180], strict=True
    ):
        expected = 0.95 - 3 * np.sqrt(0.95 * 0.05 * (1 / n + together / 4))
        assert share == 1
        assert limit == pytest.approx(min(0.90, expected))


def test_two_wrong_means_fail_a_cell_and_one_does_not():
    value, error, reference, reference_error = simulated(941)
    value[0, 0, 1] = reference[0, 1] + 6 * ERROR
    value[1:5, 1, 0] += 6 * ERROR  # the rule reads the means alone
    verdict = judge(value, error, reference, reference_error)
    assert verdict["wrong_runs"] == 1
    value[1:5, 1, 0] -= 6 * ERROR
    assert judge(value, error, reference, reference_error)["accurate"]
    value[1, 0, 2] = reference[0, 2] - 6 * ERROR
    verdict = judge(value, error, reference, reference_error)
    assert (verdict["wrong_runs"], verdict["accurate"]) == (2, False)


@pytest.mark.parametrize(("n", "wrong"), [(5, True), (1_000, False)])
def test_a_mean_4_5_errors_away_is_wrong_among_5_means_and_not_among_1000(n, wrong):
    # A run of 1,000 right estimates has a mean more than 4 errors away in 1 case of 9.
    problem = testsuite.Problem("known", None, None, None, mean=np.zeros(n), cov=np.eye(n))
    value, error = np.zeros((RUNS, 2 * n)), np.full((RUNS, 2 * n), ERROR)
    value[:, n:] = 1.0  # the second moments
    value[:2, 1] = 4.5 * ERROR
    assert _runner.judge(value, error, problem)["wrong_runs"] == (2 if wrong else 0)
    assert problem.check(value[0], error[0]).ok != wrong
    value[0, 1] = 5.5 * ERROR
    assert not problem.check(value[0], error[0]).ok


def test_the_pooled_comparison_allows_for_the_number_of_quantities():
    value, error, reference, reference_error = simulated(946, reference_error=1e-9)
    noise = np.resize([-1.0, 1.0], RUNS)
    value = reference + ERROR * np.broadcast_to(noise[:, None, None], value.shape)
    value[:, 2, 0] += 4.2 * ERROR / np.sqrt(RUNS - 1)  # p = 5e-4, above 1e-3 / 15
    verdict = judge(value, error, reference, reference_error)
    assert _runner.POOLED / reference.size < verdict["smallest_pooled_p"] < _runner.POOLED
    assert verdict["accurate"]


def test_a_bias_too_small_to_see_in_one_run_fails_the_pooled_comparison():
    value, error, reference, reference_error = simulated(942, reference_error=0.001)
    value[:, 3, 1] += 2 * ERROR
    verdict = judge(value, error, reference, reference_error)
    assert verdict["wrong_runs"] == 0
    assert verdict["smallest_pooled_p"] < _runner.POOLED / reference.size
    assert not verdict["accurate"]


@pytest.mark.parametrize(
    ("row", "group"), [(0, "means"), (1, "second moments"), (slice(2, 5), "probabilities")]
)
def test_errors_that_are_too_small_fail_their_group(row, group):
    value, error, reference, reference_error = simulated(943, reference_error=0.001)
    error[:, row] /= 3
    verdict = judge(value, error, reference, reference_error)
    assert failures(verdict["coverage"]) == {f"{group}, reference", f"{group}, other runs"}
    assert not verdict["covers"]


def test_each_comparison_fails_a_cell_by_itself():
    # A coarse reference hides errors that are too small; the other runs show them.
    value, error, reference, reference_error = simulated(944, reference_error=1.0)
    verdict = judge(value, error / 3, reference, reference_error)
    assert failures(verdict["coverage"]) == {f"{group}, other runs" for group in KINDS}
    assert not verdict["covers"]
    # One imprecise run does not hide them.
    error[0] = 1.0
    verdict = judge(value, error / 3, reference, reference_error)
    assert failures(verdict["coverage"]) == {f"{group}, other runs" for group in KINDS}
    # A bias that all runs share shows only against the reference.
    value, error, reference, reference_error = simulated(945, reference_error=0.001)
    value[:, 0] += 3 * ERROR
    verdict = judge(value, error, reference, reference_error)
    assert failures(verdict["coverage"]) == {"means, reference"}
    assert not verdict["covers"]


def test_probabilities_estimated_as_exactly_zero_are_compared():
    value, error, reference, reference_error = simulated(947)
    value[:, 2] = error[:, 2] = 0.0  # every run: no atom below the cut
    assert "probabilities, other runs" not in failures(
        judge(value, error, reference, reference_error)["coverage"]
    )
    value[0, 2], error[0, 2] = 1.0, ERROR  # one run disagrees
    coverage = judge(value, error, reference, reference_error)["coverage"]
    assert np.isfinite(list(coverage.values())).all()


def test_an_exact_reference_is_met_exactly_or_missed():
    # No run errs and none claims an error, as where a run finds all of a mode's mass.
    value, error, reference, reference_error = simulated(948, reference_error=0.0)
    value[:] = reference
    error[:] = 0.0
    assert judge(value, error, reference, reference_error)["accurate"]
    value[:, 0, 0] += 1e-3
    assert judge(value, error, reference, reference_error)["wrong_runs"] == RUNS


def records(finished, unfinished=0, value=(0.0, 0.0, 1.0, 1.0)):
    row = {"status": "done", "evaluations": 10, "value": list(value)}
    row["standard_error"] = [0.01] * 4
    return [row] * finished + [{"status": "error", "evaluations": 10}] * unfinished


def test_a_cell_is_decided_when_its_runs_can_no_longer_change_it():
    def verdict(*args, **kwargs):
        result = _runner.verdict(records(*args, **kwargs), gaussian())
        return result["holds"], result["verdict"]

    assert verdict(18, 2) == (True, "holds")
    assert verdict(17, 3) == (False, "does not finish")
    assert verdict(20, value=[0.03, 0.0, 1.0, 1.0]) == (False, "biased")
    assert verdict(0, 3) == (False, "does not finish")
    assert verdict(17, 2) == (None, "undecided")
    assert verdict(0) == (None, "undecided")
    wrong = [1.0, 0.0, 1.0, 1.0]
    assert verdict(1, value=wrong) == (None, "undecided")
    assert verdict(2, value=wrong) == (False, "wrong means")


def test_error_bars_that_miss_too_often_fail_by_themselves():
    rng = np.random.default_rng(949)
    problem = gaussian()
    cell = records(20)
    for i, row in enumerate(cell):
        # The means err as the runs claim, the second moments by three times that.
        error = np.array([0.01, 0.01, 0.03, 0.03]) * rng.normal(size=4)
        cell[i] = row | {"value": (np.array(row["value"]) + error).tolist()}
    result = _runner.verdict(cell, problem)
    assert (result["accurate"], result["verdict"]) == (True, "error bars")


def test_a_stopped_set_continues_and_ends_at_three_failures(tmp_path, monkeypatch):
    called = []

    def run_once(problem, initial, seed, options):
        called.append(seed)
        if len(called) == 3:
            raise KeyboardInterrupt
        return {"seed": seed, "status": "error", "evaluations": 1}

    monkeypatch.setattr(_runner, "run_once", run_once)
    with pytest.raises(KeyboardInterrupt):
        testsuite.run("gaussian", folder=tmp_path)
    report = testsuite.run("gaussian", folder=tmp_path)
    first, second, third, again = called
    assert (first, second, third) == tuple(_runner.SEEDS)[:3]
    assert again == third
    assert [row["seed"] for row in report.runs] == [first, second, third]
    assert not list(tmp_path.glob("*.tmp"))
    with pytest.raises(ValueError, match="other versions or settings"):
        testsuite.run("gaussian", folder=tmp_path, kernel="other")


def test_a_folder_tells_apart_kernels_budgets_and_problems(tmp_path, monkeypatch):
    monkeypatch.setattr(
        _runner,
        "run_once",
        lambda *args: {"seed": 1, "status": "error", "evaluations": 1},
    )
    problem = testsuite.load("gaussian", d=np.int64(2))
    testsuite.run(problem, folder=tmp_path, seeds=1, kernel=RandomWalk(np.eye(2)))
    # The same kernel reads the runs back; its repr is that of one with another matrix.
    testsuite.run(problem, folder=tmp_path, seeds=1, kernel=RandomWalk(np.eye(2)))
    with pytest.raises(ValueError, match="other versions or settings"):
        testsuite.run(problem, folder=tmp_path, seeds=1, kernel=RandomWalk(9 * np.eye(2)))
    with pytest.raises(ValueError, match="another problem or with another budget"):
        testsuite.run(
            dataclasses.replace(problem, budget=100),
            folder=tmp_path,
            seeds=1,
            kernel=RandomWalk(np.eye(2)),
        )
    with pytest.raises(ValueError, match="two problems are called"):
        testsuite.run([problem, problem], seeds=1)


def test_the_description_of_a_function_is_the_same_in_every_process():
    described = _runner._described({"kwargs": {"g": once}, "n": 3, "x": [1.5]})
    assert described == {
        "kwargs": {"g": f"{__name__}.once"},
        "n": "3",
        "x": ["1.5"],
    }


def test_a_model_that_does_not_compile_stops_the_set(tmp_path):
    def fail():
        raise RuntimeError("no compiler")

    with pytest.raises(RuntimeError, match="no compiler"):
        testsuite.run(gaussian(prepare=fail), folder=tmp_path)
    assert [path.name for path in tmp_path.iterdir()] == ["setup.json"]


def test_a_pool_is_refused():
    with pytest.raises(ValueError, match="several processes with one folder"):
        testsuite.run("gaussian", pool=2)


def test_a_set_runs_each_start_but_the_matched_one(monkeypatch):
    monkeypatch.setattr(
        _runner,
        "run_once",
        lambda problem, initial, seed, options: {
            "seed": seed,
            "status": "over budget",
            "evaluations": problem.ndim,
        },
    )
    report = testsuite.run(["banana", testsuite.load("pumps"), "banana"], seeds=1)
    cells = [(row["problem"], row["start"]) for row in report.verdicts()]
    assert cells == [
        *((f"banana(d={d})", start) for d in (2, 20, 100) for start in ("default", "wide")),
        ("pumps", "default"),
    ]
    assert "wide* " in report.table()
    assert "built from the reference" in report.table()
    matched = testsuite.run("funnel", starts=["matched"], seeds=1)
    assert {row["start"] for row in matched.runs} == {"matched"}
    with pytest.raises(ValueError, match="these problems start at"):
        testsuite.run("pumps", starts=["wide"])
    assert testsuite.run("pumps", starts=[]).runs == []


def test_a_report_reads_back_and_judges_the_same(tmp_path):
    report = testsuite.run(testsuite.load("gaussian", d=2), seeds=2)
    report.save(tmp_path / "runs.json.gz")
    again = testsuite.Report.load(tmp_path / "runs.json.gz")
    assert again.verdicts() == report.verdicts()
    assert again.setup == report.setup
    (row,) = report.verdicts()
    assert (row["problem"], row["finished"], row["wrong_runs"]) == ("gaussian(d=2)", 2, 0)


def test_the_published_stan_results_give_their_published_verdicts():
    path = Path(__file__).parents[1] / "benchmarks/results/stan-posteriordb-laplace.json.gz"
    if not path.exists():
        pytest.skip("the published runs are in the repository alone")
    rows = testsuite.Report.load(path).verdicts()
    assert len(rows) == 48
    assert {row["verdict"] for row in rows} == {"holds"}


def test_a_problem_of_your_own_runs_beside_the_suite(monkeypatch):
    problem = testsuite.Problem(
        "mine",
        lambda x: -0.5 * np.sum(x**2, axis=-1),
        lambda x: -x,
        Normal(np.zeros(2), 4 * np.eye(2)),
        np.zeros(2),
        np.eye(2),
    )
    report = testsuite.run([problem], seeds=1)
    assert report.runs[0]["status"] == "done"
    with pytest.raises(ValueError, match="no reference values"):
        testsuite.run(dataclasses.replace(problem, cov=None, reference={}))
