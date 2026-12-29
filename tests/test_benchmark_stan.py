"""Check the Stan benchmark's runner and rules without Stan."""

import json
from collections import Counter
from functools import partial

import numpy as np
import pytest

from benchmarks import stan

RUNS, PARAMETERS = 20, 3
ERROR, REFERENCE_ERROR = 0.02, 0.01
INDEPENDENT = np.array([1 / 3, 1 / 3, 1 / 9])


class Gaussian:
    """Stands in for a BridgeStan model: independent unit normals, constrained as they are."""

    def param_unc_num(self):
        return 2

    def param_names(self, include_tp):
        return ["a", "b.1"]

    def log_density_gradient(self, x, propto):
        return -0.5 * float(x @ x), -x

    def param_constrain(self, x, include_tp):
        return x


REFERENCE = {
    "names": ["a", "b[1]"],
    "mean": [0.0, 0.0],
    "quantiles": [[-1.6448536, -1.6448536], [0.0, 0.0], [1.6448536, 1.6448536]],
    "start_mean": [0.0, 0.0],
    "start_variance": [9.0, 9.0],
    "value": [[0.0, 0.0], [1.0, 1.0], [0.05, 0.05], [0.5, 0.5], [0.95, 0.95]],
    "standard_error": [[0.001, 0.001]] * 5,
    "overlap": [0.5, 0.5, 0.2],
    "budget": 1e6,
}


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


def test_a_run_on_a_known_target_agrees_with_its_reference():
    record = stan.run(stan.StanTarget(Gaussian()), REFERENCE, "wide", 20261201)
    assert record["status"] == "done"
    value, error = np.array(record["value"]), np.array(record["standard_error"])
    assert (np.abs(value - REFERENCE["value"]) <= 5 * error + 1e-12).all()
    assert record["evaluations"] > 0
    json.dumps(record)


def test_a_run_past_its_budget_and_a_model_error_are_recorded():
    record = stan.run(stan.StanTarget(Gaussian(), budget=50), REFERENCE, "stan", 20261201)
    assert record["status"] == "over budget"

    class Broken(Gaussian):
        def param_constrain(self, x, include_tp):
            raise RuntimeError("no transformed parameters here")

    record = stan.run(stan.StanTarget(Broken()), REFERENCE, "wide", 20261201)
    assert record["status"] == "error"
    assert "no transformed parameters" in record["error"]


def test_an_error_of_the_density_means_zero_density():
    class Truncated(Gaussian):
        def log_density_gradient(self, x, propto):
            if x[0] > 0:
                raise RuntimeError("a scale is not positive")
            return (np.nan, x) if x[1] > 0 else super().log_density_gradient(x, propto)

    target = stan.StanTarget(Truncated())
    x = np.array([[1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]])
    value, gradient = target.log_prob_and_grad(x)
    np.testing.assert_array_equal(value, [-np.inf, -np.inf, -1.0])
    np.testing.assert_array_equal(gradient, [[0, 0], [0, 0], [1, 1]])
    assert target.evaluations == 3


def test_an_estimate_that_is_not_finite_counts_as_an_error():
    class Unbounded(Gaussian):
        def param_constrain(self, x, include_tp):
            return np.where(x > 0, np.inf, x)

    assert stan.run(stan.StanTarget(Unbounded()), REFERENCE, "wide", 20261201)["status"] == "error"


@pytest.mark.parametrize(
    "error",
    [
        ERROR,
        REFERENCE_ERROR / 20,  # all runs then share the reference's error
        np.where(np.arange(RUNS) == 0, 1.0, ERROR)[:, None, None],  # one imprecise run
    ],
)
def test_the_rules_pass_right_estimates(error):
    verdicts = [stan.judge(*simulated(seed, error), INDEPENDENT) for seed in range(100)]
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
        verdict = stan.judge(value, error, reference, reference_error, np.ones(3))
        passed += verdict["covers"]
    assert passed >= 95


def test_the_limit_of_coverage_follows_the_error_that_the_runs_share():
    # Half of each interval's variance is shared, and all intervals cover.
    ones, zeros = np.ones((RUNS, 5, PARAMETERS)), np.zeros((RUNS, 5, PARAMETERS))
    result = stan._coverage(zeros, ones, ones[0], np.array([1.0, 0.5, 0.0]), "reference")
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
    verdict = stan.judge(value, error, reference, reference_error, INDEPENDENT)
    assert verdict["wrong_runs"] == 1
    value[1:5, 1, 0] -= 6 * ERROR
    assert stan.judge(value, error, reference, reference_error, INDEPENDENT)["accurate"]
    value[1, 0, 2] = reference[0, 2] - 6 * ERROR
    verdict = stan.judge(value, error, reference, reference_error, INDEPENDENT)
    assert (verdict["wrong_runs"], verdict["accurate"]) == (2, False)


def test_the_pooled_comparison_allows_for_the_number_of_quantities():
    value, error, reference, reference_error = simulated(946, reference_error=1e-9)
    noise = np.resize([-1.0, 1.0], RUNS)
    value = reference + ERROR * np.broadcast_to(noise[:, None, None], value.shape)
    value[:, 2, 0] += 4.2 * ERROR / np.sqrt(RUNS - 1)  # p = 5e-4, above 1e-3 / 15
    verdict = stan.judge(value, error, reference, reference_error, INDEPENDENT)
    assert stan.POOLED / reference.size < verdict["smallest_pooled_p"] < stan.POOLED
    assert verdict["accurate"]


def test_a_bias_too_small_to_see_in_one_run_fails_the_pooled_comparison():
    value, error, reference, reference_error = simulated(942, reference_error=0.001)
    value[:, 3, 1] += 2 * ERROR
    verdict = stan.judge(value, error, reference, reference_error, INDEPENDENT)
    assert verdict["wrong_runs"] == 0
    assert verdict["smallest_pooled_p"] < stan.POOLED / reference.size
    assert not verdict["accurate"]


@pytest.mark.parametrize(
    ("row", "group"), [(0, "means"), (1, "second moments"), (slice(2, 5), "probabilities")]
)
def test_errors_that_are_too_small_fail_their_group(row, group):
    value, error, reference, reference_error = simulated(943, reference_error=0.001)
    error[:, row] /= 3
    verdict = stan.judge(value, error, reference, reference_error, INDEPENDENT)
    assert failures(verdict["coverage"]) == {f"{group}, reference", f"{group}, other runs"}
    assert not verdict["covers"]


def test_each_comparison_fails_a_cell_by_itself():
    # A coarse reference hides errors that are too small; the other runs show them.
    value, error, reference, reference_error = simulated(944, reference_error=1.0)
    verdict = stan.judge(value, error / 3, reference, reference_error, INDEPENDENT)
    assert failures(verdict["coverage"]) == {f"{group}, other runs" for group in stan.GROUPS}
    assert not verdict["covers"]
    # One imprecise run does not hide them.
    error[0] = 1.0
    verdict = stan.judge(value, error / 3, reference, reference_error, INDEPENDENT)
    assert failures(verdict["coverage"]) == {f"{group}, other runs" for group in stan.GROUPS}
    # A bias that all runs share shows only against the reference.
    value, error, reference, reference_error = simulated(945, reference_error=0.001)
    value[:, 0] += 3 * ERROR
    verdict = stan.judge(value, error, reference, reference_error, INDEPENDENT)
    assert failures(verdict["coverage"]) == {"means, reference"}
    assert not verdict["covers"]


def test_probabilities_estimated_as_exactly_zero_are_compared():
    value, error, reference, reference_error = simulated(947)
    value[:, 2] = error[:, 2] = 0.0  # every run: no atom below the cut
    assert "probabilities, other runs" not in failures(
        stan.judge(value, error, reference, reference_error, INDEPENDENT)["coverage"]
    )
    value[0, 2], error[0, 2] = 1.0, ERROR  # one run disagrees
    coverage = stan.judge(value, error, reference, reference_error, INDEPENDENT)["coverage"]
    assert np.isfinite(list(coverage.values())).all()


def records(finished, unfinished=0, value=None):
    row = {"status": "done", "evaluations": 10, "value": value or REFERENCE["value"]}
    row["standard_error"] = [[0.01, 0.01]] * 5
    return [row] * finished + [{"status": "error", "evaluations": 10}] * unfinished


def test_a_cell_is_decided_when_its_runs_can_no_longer_change_it():
    def holds(*args, **kwargs):
        return stan.verdict(records(*args, **kwargs), REFERENCE)["holds"]

    assert holds(18, 2) is True
    assert holds(17, 3) is False
    assert holds(20, value=[[0.03, 0.0], *REFERENCE["value"][1:]]) is False
    assert holds(0, 3) is False
    assert holds(17, 2) is None
    assert holds(0) is None
    wrong = [[1.0, 0.0], *REFERENCE["value"][1:]]
    assert holds(1, value=wrong) is None
    assert holds(2, value=wrong) is False


def test_a_stopped_cell_continues_and_ends_at_three_failures(tmp_path, monkeypatch):
    (tmp_path / "runs").mkdir()
    called = []

    def run(target, reference, start, seed):
        called.append(seed)
        if len(called) == 3:
            raise KeyboardInterrupt
        return {"seed": seed, "status": "error", "evaluations": 1}

    monkeypatch.setattr(stan, "run", run)
    target = partial(stan.StanTarget, Gaussian())
    with pytest.raises(KeyboardInterrupt):
        stan.finish(tmp_path, "dogs", "stan", REFERENCE, target)
    stan.finish(tmp_path, "dogs", "stan", REFERENCE, target)
    first, second, third, again = called
    assert (first, second, third) == tuple(stan.SEEDS)[:3]
    assert again == third
    ((key, cell),) = stan.cells(tmp_path).items()
    assert key == ("dogs", "stan")
    assert len(cell) == 3


def test_every_model_has_a_reference_for_each_parameter():
    models = stan.references()
    assert Counter(model["set"] for model in models.values()) == {
        "development": 24,
        "held out": 16,
    }
    for model in models.values():
        d = len(model["names"])
        assert np.shape(model["value"]) == np.shape(model["standard_error"]) == (5, d)
        assert np.shape(model["quantiles"]) == (3, d)
        assert np.min(model["start_variance"]) > 0
        assert (np.array(model["overlap"]) >= 1 / np.array([d, d, 3 * d]) - 1e-4).all()
