"""Check the problems of the test suite and their references."""

import builtins
import dataclasses
import hashlib
import json
import pickle

import numpy as np
import pytest

from telescopic import Result, examples, sample, testsuite
from telescopic.initial import Uniform
from telescopic.testsuite import _problem, _registry, _runner, _stan

CELLS = [
    (name, parameters)
    for name in testsuite.names()
    if "stan" not in _registry.entries()[name].tags
    for parameters in _registry.entries()[name].configurations
    if parameters.get("d", 0) not in (300, 501, 1000)
]
PROBLEMS = {}


def problem_of(name, parameters):
    key = name, *parameters.items()
    if key not in PROBLEMS:
        PROBLEMS[key] = testsuite.load(name, **parameters)
    return PROBLEMS[key]


def test_the_problems_without_exact_draws_are_known():
    without = {name for name, parameters in CELLS if problem_of(name, parameters).draws is None}
    assert without == {"pumps", "logistic", "supernova", "parallax"}


@pytest.mark.parametrize(
    ("name", "parameters"),
    [cell for cell in CELLS if cell[0] not in ("pumps", "logistic", "supernova", "parallax")],
)
def test_each_reference_agrees_with_exact_draws(name, parameters):
    problem = problem_of(name, parameters)
    n = 20_000
    x = problem.draws(n, np.random.default_rng(951))
    assert x.shape == (n, problem.ndim)
    values = problem.quantities(x)
    error = values.std(axis=0) / np.sqrt(n)
    comparison = problem.check(values.mean(axis=0), error)
    assert comparison.ok
    assert np.abs(comparison.z).max() < 5
    # The variances, where given, by their own standard errors.
    column = 0
    for reference in problem.reference.values():
        y = values[:, column : column + len(reference.value)]
        column += y.shape[1]
        if reference.variance is not None and name not in ("funnel", "four_mode"):
            squares = (y - reference.value) ** 2
            z = (squares.mean(axis=0) - reference.variance) / (squares.std(axis=0) / np.sqrt(n))
            assert np.abs(z).max() < 5


@pytest.mark.parametrize(("name", "parameters"), CELLS)
def test_each_start_has_finite_log_density_and_the_gradient_matches(name, parameters):
    problem = problem_of(name, parameters)
    rng = np.random.default_rng(952)
    for start in problem.starts.values():
        x = np.array([start.rvs(random_state=rng) for _ in range(4)])
        assert x.shape == (4, problem.ndim)
        assert np.isfinite(problem.log_prob(x)).all()
    x = np.array([problem.initial.rvs(random_state=rng) for _ in range(3)])
    direction = rng.normal(size=problem.ndim)
    step = 1e-6
    slope = (problem.log_prob(x + step * direction) - problem.log_prob(x - step * direction)) / (
        2 * step
    )
    np.testing.assert_allclose(problem.grad(x) @ direction, slope, rtol=1e-4, atol=1e-3)


def test_names_and_tags_select_problems():
    assert testsuite.names("examples") == ["gaussian", "banana", "mixture", "funnel", "pumps"]
    assert len(testsuite.names("stan")) == 40
    assert len(testsuite.names("development")) == 24
    assert len(testsuite.names("held out")) == 16
    synthetic = testsuite.names("synthetic")
    cells = sum(len(_registry.entries()[name].configurations) for name in synthetic)
    assert (len(synthetic), cells) == (11, 24)
    assert len(set(testsuite.names())) == len(testsuite.names()) == 54
    with pytest.raises(ValueError, match="the tags are"):
        testsuite.names("astrology")
    with pytest.raises(ValueError, match="names\\(\\) lists them"):
        testsuite.load("donut")
    # The accuracy of a reference is not a parameter of its problem.
    with pytest.raises(ValueError, match="takes the parameters"):
        testsuite.load("supernova", order=8)


def test_every_stan_model_has_one_family():
    families = [name for members in _stan.FAMILIES.values() for name in members.split()]
    assert sorted(families) == sorted(testsuite.names("stan"))


def test_parameters_reach_the_problem_and_its_label():
    problem = testsuite.load("gaussian", d=3, rho=0.5)
    assert problem.label == "gaussian(d=3, rho=0.5)"
    assert problem.cov[0, 1] == 0.5
    assert testsuite.load("gaussian").label == "gaussian"


def test_the_examples_are_problems_of_the_suite():
    assert examples.Example is testsuite.Problem
    x = np.random.default_rng(953).normal(size=(5, 10))
    for name in ("gaussian", "funnel"):
        one, other = getattr(examples, name)(), testsuite.load(name)
        assert one.name == other.name == name
        np.testing.assert_array_equal(one.log_prob(x), other.log_prob(x))
    # The suite's funnel does not start from its own covariance, as the example does.
    assert isinstance(testsuite.load("funnel").initial, Uniform)
    assert testsuite.load("funnel").starts["default"] is not examples.funnel().initial


@pytest.mark.parametrize("name", ["gaussian", "banana", "mixture", "funnel", "pumps"])
def test_an_example_pickles(name):
    # So that a run with one takes worker processes.
    example = getattr(examples, name)()
    again = pickle.loads(pickle.dumps(example))
    x = np.array([example.initial.rvs(random_state=np.random.default_rng(1))])
    np.testing.assert_array_equal(again.log_prob(x), example.log_prob(x))
    np.testing.assert_array_equal(again.quantities(x), example.quantities(x))


def test_check_compares_a_result_or_estimates_from_elsewhere():
    problem = testsuite.load("gaussian", d=2)
    result = sample(problem.log_prob, problem.initial, vectorize=True, rng=1)
    assert isinstance(result, Result)
    comparison = problem.check(result)
    assert comparison.ok
    assert comparison.kinds == ["means"] * 2 + ["second moments"] * 2
    text = str(comparison)
    assert text.count("x[1]") == 2
    assert "second moments" in text
    off = comparison.value + comparison.standard_error * np.array([0, 6, 0, 0])
    assert not problem.check(off, comparison.standard_error).ok
    # A second moment that is off does not make a run wrong, but shows.
    off = comparison.value + comparison.standard_error * np.array([0, 0, 9, 0])
    assert problem.check(off, comparison.standard_error).ok
    assert problem.check(off, comparison.standard_error).z[2] > 4
    with pytest.raises(ValueError, match="need their standard_error"):
        problem.check(off)
    with pytest.raises(ValueError, match="must have shape"):
        problem.check(off[:2], off[:2])


def test_an_exact_estimate_of_an_exact_reference_has_no_deviation():
    problem = testsuite.load("gaussian", d=2)
    exact = np.array([0.0, 0.0, 1.0, 1.0])
    np.testing.assert_array_equal(problem.check(exact, np.zeros(4)).z, 0)
    # Rounding is no deviation, and an error far below any sampler's is one.
    assert np.abs(problem.check(exact + 1e-9, np.zeros(4)).z).max() < 0.01
    assert not problem.check(exact + 1e-5, np.zeros(4)).ok


def test_estimates_that_are_not_finite_are_not_ok():
    problem = testsuite.load("gaussian", d=2)
    exact, ones = np.array([0.0, 0.0, 1.0, 1.0]), np.ones(4)
    assert problem.check(exact, ones).ok
    assert not problem.check(np.nan * exact, ones).ok
    assert not problem.check(exact, np.nan * ones).ok
    assert not problem.check(exact, np.inf * ones).ok


def test_another_initial_distribution_is_the_default_start():
    problem = testsuite.load("banana")
    initial = Uniform([0.0, 0.0], [1.0, 1.0])
    changed = dataclasses.replace(problem, initial=initial)
    assert changed.starts["default"] is initial
    assert changed.starts["wide"] is problem.starts["wide"]


def test_a_reference_of_an_unknown_kind_raises():
    with pytest.raises(ValueError, match="the kinds of a reference are"):
        testsuite.Problem("x", None, None, None, np.zeros(1), reference={"modes": None})


def test_quantities_are_the_same_in_blocks(monkeypatch):
    problem = testsuite.load("supernova")
    x = problem.initial.rvs(random_state=np.random.default_rng(1)) * np.ones((7, 1))
    whole = problem.quantities(x)
    monkeypatch.setattr("telescopic.testsuite._problem.BLOCK", 3)
    np.testing.assert_array_equal(problem.quantities(x), whole)


# The Stan models, without Stan.


class Compiled:
    """Stands in for a BridgeStan model of ``dogs``, whose parameters are beta[1..3]."""

    def param_names(self, include_tp):
        return ["lp", "beta.1", "beta.2", "beta.3"]

    def log_density_gradient(self, x, propto):
        if x[0] > 0:
            raise RuntimeError("a scale is not positive")
        return (np.nan, x) if x[1] > 0 else (-0.5 * float(x @ x), -x)

    def param_constrain(self, x, include_tp):
        return np.array([99.0, *x])


def test_an_error_of_the_density_means_zero_density(monkeypatch):
    monkeypatch.setattr(_stan, "compiled", lambda name: Compiled())
    model = _stan.StanModel("dogs", ["beta[3]", "beta[1]"])
    x = np.array([[1.0, -1.0, 0.0], [-1.0, 1.0, 0.0], [-1.0, -1.0, 0.0]])
    value, gradient = model.log_prob_and_grad(x)
    np.testing.assert_array_equal(value, [-np.inf, -np.inf, -1.0])
    np.testing.assert_array_equal(gradient, [[0, 0, 0], [0, 0, 0], [1, 1, 0]])
    np.testing.assert_array_equal(model.log_prob(x), value)
    np.testing.assert_array_equal(model.grad(x), gradient)
    np.testing.assert_array_equal(model.constrain(x), x[:, [2, 0]])


def test_a_failure_to_compile_is_not_a_density_of_zero(monkeypatch):
    def compiled(name):
        raise RuntimeError("no compiler")

    monkeypatch.setattr(_stan, "compiled", compiled)
    problem = testsuite.load("dogs")
    for function in (problem.log_prob, problem.grad, problem.constrain):
        with pytest.raises(RuntimeError, match="no compiler"):
            function(np.zeros((1, 3)))
    with pytest.raises(RuntimeError, match="no compiler"):
        testsuite.run("dogs")


def test_points_of_zero_density_count_as_evaluations(monkeypatch):
    monkeypatch.setattr(_stan, "compiled", lambda name: Compiled())
    counted = _runner._Counted(testsuite.load("dogs"))
    counted.log_prob_and_grad(np.array([[1.0, -1.0, 0.0], [-1.0, 1.0, 0.0], [-1.0, -1.0, 0.0]]))
    assert counted.evaluations == 3


def test_every_stan_model_loads_without_stan():
    for name in testsuite.names("stan"):
        problem = testsuite.load(name)
        p = len(problem.reference["means"].names)
        assert list(problem.starts) == ["stan", "wide"]
        assert [len(reference.value) for reference in problem.reference.values()] == [p, p, 3 * p]
        assert all(reference.standard_error.min() > 0 for reference in problem.reference.values())
        overlaps = np.array([reference.overlap for reference in problem.reference.values()])
        assert (overlaps >= 1 / np.array([p, p, 3 * p]) - 1e-4).all()
        d = problem.ndim
        assert np.shape(_stan.references()[name]["quantiles"]) == (3, p)
        assert problem.starts["wide"].cov.shape == (d, d)
        assert np.diag(problem.starts["wide"].cov).min() > 0
        # The three functions at the reference's own means.
        parameters = problem.reference["means"].value[None]
        for kind in ("second moments", "probabilities"):
            assert problem.reference[kind].function(parameters).shape == (
                1,
                len(problem.reference[kind].value),
            )


def test_a_stan_model_without_bridgestan_says_what_it_needs(monkeypatch):
    def refuse(name, *args, **kwargs):
        if name == "bridgestan":
            raise ImportError(name)
        return original(name, *args, **kwargs)

    original = builtins.__import__
    monkeypatch.setattr(builtins, "__import__", refuse)
    problem = testsuite.load("dogs")
    with pytest.raises(ImportError, match=r"telescopic\[stan\]"):
        problem.log_prob(np.zeros((1, 3)))


def test_a_download_that_changed_is_refused(monkeypatch, tmp_path):
    index = json.loads((_stan.DATA / "posteriordb-files.json").read_text())
    assert set(index["models"]) == set(testsuite.names("stan"))
    assert index["commit"] in _stan.POSTERIORDB.format(commit=index["commit"])
    page = tmp_path / "model.stan"
    page.write_text("parameters { real x; }")
    monkeypatch.setattr(_stan.urllib.request, "urlopen", lambda url, timeout: page.open("rb"))
    with pytest.raises(RuntimeError, match="is not the file"):
        _stan._download("dogs", "model")
    digest = hashlib.sha256(page.read_bytes()).hexdigest()
    index["models"]["dogs"]["model"]["sha256"] = digest
    (tmp_path / "posteriordb-files.json").write_text(json.dumps(index))
    monkeypatch.setattr(_stan, "DATA", tmp_path)
    assert _stan._download("dogs", "model") == page.read_bytes()


def test_a_file_is_written_whole(tmp_path):
    path = tmp_path / "a"
    _problem.write_whole(path, b"one")
    _problem.write_whole(path, b"two")
    assert path.read_bytes() == b"two"
    assert list(tmp_path.iterdir()) == [path]


def test_the_cache_folder_follows_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("TELESCOPIC_CACHE", str(tmp_path))
    assert _stan.cache_folder() == tmp_path
    monkeypatch.delenv("TELESCOPIC_CACHE")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert _stan.cache_folder() == tmp_path / "telescopic"
