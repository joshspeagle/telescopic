"""A logistic regression on synthetic data."""

import hashlib
import json
from dataclasses import dataclass
from importlib.resources import files

import numpy as np
from scipy import special

from telescopic._types import FloatArray
from telescopic.testsuite._problem import Problem, Reference, gaussian_starts, stan_default

DATA_SEED = 1
PRIOR_VARIANCE = 25.0
ESTIMAND_INDICES = (0, 5)


@dataclass(frozen=True)
class LogisticDesign:
    """Synthetic binary responses and their design matrix, including an intercept."""

    matrix: FloatArray
    outcomes: FloatArray

    def log_prob(self, points: FloatArray) -> FloatArray:
        """Return log posterior densities at unitless points of shape (..., d)."""
        linear = points @ self.matrix.T
        margin = np.where(self.outcomes, -linear, linear)
        return -np.logaddexp(0.0, margin).sum(axis=-1) - (points**2).sum(axis=-1) / (
            2 * PRIOR_VARIANCE
        )

    def grad(self, points: FloatArray) -> FloatArray:
        """Return the log posterior score of the same shape as points."""
        residual = self.outcomes - special.expit(points @ self.matrix.T)
        return residual @ self.matrix - points / PRIOR_VARIANCE


def design(dimension: int) -> LogisticDesign:
    """Reproduce the six-parameter experiment and extend its signal to 300 dimensions."""
    if dimension not in (6, 300):
        raise ValueError("logistic dimension must be 6 or 300")
    size = 200 if dimension == 6 else 1500
    rng = np.random.default_rng(DATA_SEED)
    matrix = np.column_stack([np.ones(size), rng.standard_normal((size, dimension - 1))])
    signal = np.zeros(dimension)
    signal[:6] = [-0.5, 1, -1, 0.5, 0, 2]
    outcomes = (rng.random(size) < special.expit(matrix @ signal)).astype(np.float64)
    return LogisticDesign(matrix, outcomes)


def design_digest(data: LogisticDesign) -> str:
    """Hash the float64 design and responses in little-endian row order."""
    encoded = np.column_stack([data.matrix, data.outcomes]).astype("<f8")
    return hashlib.sha256(encoded.tobytes()).hexdigest()


def logistic(d: int = 6) -> Problem:
    """A logistic regression with moments measured by a separate Polya-Gamma sampler."""
    data = design(d)
    path = files("telescopic.testsuite") / "data" / f"logistic-{d}.json"
    measured = json.loads(path.read_text(encoding="utf-8"))
    if (
        not measured["converged"]
        or measured["dimension"] != d
        or measured["prior_variance"] != PRIOR_VARIANCE
        or measured["dataset_sha256"] != design_digest(data)
        or tuple(measured["indices"]) != ESTIMAND_INDICES
    ):
        raise ValueError(
            "logistic reference must match the design and estimands and pass diagnostics"
        )
    columns = list(ESTIMAND_INDICES)
    names = ["intercept", "last signal"]
    mean, variance = np.array(measured["mean"]), np.array(measured["variance"])
    start_mean = np.array(measured["start_mean"])
    return Problem(
        "logistic",
        data.log_prob,
        data.grad,
        stan_default(d),
        start_mean,
        starts=gaussian_starts(stan_default(d), start_mean, np.diag(measured["start_variance"])),
        reference={
            "means": Reference(
                names,
                lambda x: x[..., columns],
                mean,
                np.array(measured["mean_standard_error"]),
                variance,
            ),
            "second moments": Reference(
                names,
                lambda x: (x[..., columns] - mean) ** 2,
                variance,
                np.array(measured["variance_standard_error"]),
            ),
        },
        source="four chains of a Polya-Gamma Gibbs sampler",
    )
