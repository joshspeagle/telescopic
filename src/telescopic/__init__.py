"""Unbiased Markov chain Monte Carlo with coupled chains and telescoping sums."""

# telescopic.plotting is left out: it needs matplotlib, which is optional.
from telescopic import (
    couplings,
    diagnostics,
    engine,
    estimators,
    examples,
    initial,
    kernels,
    planning,
    testing,
    tuning,
    warps,
)
from telescopic.measure import SignedMeasure
from telescopic.results import Estimate, Result, Summary
from telescopic.sampler import CoupledSampler, sample
from telescopic.target import Target
from telescopic.warnings import ConvergenceWarning, InputWarning, TelescopicWarning

__version__ = "0.1.0"

__all__ = [
    "ConvergenceWarning",
    "CoupledSampler",
    "Estimate",
    "InputWarning",
    "Result",
    "SignedMeasure",
    "Summary",
    "Target",
    "TelescopicWarning",
    "__version__",
    "couplings",
    "diagnostics",
    "engine",
    "estimators",
    "examples",
    "initial",
    "kernels",
    "planning",
    "sample",
    "testing",
    "tuning",
    "warps",
]
