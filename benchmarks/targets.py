"""The scalar functions by which the efficiency benchmarks score the test suite's problems."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from telescopic import testsuite
from telescopic._types import FloatArray

# A problem of the suite, by the name that the benchmarks' records give it.
SUITE_NAMES = {"mixture": "mixture_narrow"}
# The two functions of each problem that a summary reports, as a kind and a column of its
# reference. Probabilities of modes are scored as well.
SCORED = {
    "rotated_gaussian": {"slow_projection": ("means", 0), "fast_projection": ("means", 1)},
    "banana": {"first_mean": ("means", 0), "second_mean": ("means", 1)},
    "funnel": {
        "log_variance_mean": ("means", 0),
        "log_variance_square": ("second moments", 0),
    },
    "mixture": {"first_mean": ("means", 0), "left_probability": ("probabilities", 0)},
    "four_mode": {
        "lower_left_probability": ("probabilities", 0),
        "upper_right_probability": ("probabilities", 3),
    },
    "normal_means": {"log_tau_mean": ("means", 1), "first_effect_mean": ("means", 2)},
    "logistic": {"intercept_mean": ("means", 0), "last_signal_mean": ("means", 1)},
    "supernova": {"omega_m": ("means", 4), "w": ("means", 5)},
    "parallax": {"population_scale_kpc": ("means", -2), "first_distance_kpc": ("means", -1)},
}
SCORED["mixture_equal_6"] = SCORED["mixture_equal_12"] = SCORED["mixture"]
NAMES = tuple(SCORED)
COVARIANCE_SOURCES = {
    "logistic": "independent_gibbs_marginal_variances",
    "parallax": "nested_quadrature_marginal_variances",
    "supernova": "gauss_hermite_quadrature",
}


@dataclass(frozen=True)
class Estimand:
    """A function on points of shape (..., d) and its reference moments."""

    name: str
    function: Callable[[FloatArray], FloatArray]
    mean: float
    variance: float
    mean_standard_error: float = 0.0


def load(name: str, dimension: int) -> testsuite.Problem:
    """Build a problem by its name in the benchmarks' records."""
    return testsuite.load(SUITE_NAMES.get(name, name), d=dimension)


def recorded_name(problem: testsuite.Problem) -> str:
    """The name of a problem in the benchmarks' records."""
    names = {suite: name for name, suite in SUITE_NAMES.items()}
    return names.get(problem.name, problem.name)


def covariance_source(problem: testsuite.Problem) -> str:
    """Where the covariance of the matched start comes from."""
    return COVARIANCE_SOURCES.get(problem.name, "reference_moments")


def _estimand(problem: testsuite.Problem, name: str, kind: str, column: int) -> Estimand:
    reference, constrain = problem.reference[kind], problem.constrain
    assert reference.variance is not None

    def function(points: FloatArray) -> FloatArray:
        parameters = points if constrain is None else constrain(points)
        return np.asarray(reference.function(parameters)[..., column])

    return Estimand(
        name,
        function,
        float(reference.value[column]),
        float(reference.variance[column]),
        float(reference.standard_error[column]),
    )


def summary(problem: testsuite.Problem) -> tuple[Estimand, ...]:
    """The two functions of a problem that a summary reports."""
    return tuple(
        _estimand(problem, name, *place) for name, place in SCORED[recorded_name(problem)].items()
    )


def modes(problem: testsuite.Problem) -> tuple[Estimand, ...]:
    """The probability of each region that holds a mode."""
    reference = problem.reference.get("probabilities")
    regions = () if reference is None else reference.names
    return tuple(
        _estimand(problem, f"{region.replace(' ', '_')}_probability", "probabilities", i)
        for i, region in enumerate(regions)
    )


def scored(problem: testsuite.Problem) -> tuple[Estimand, ...]:
    """Every function that is scored, each once."""
    return tuple({item.name: item for item in (*summary(problem), *modes(problem))}.values())
