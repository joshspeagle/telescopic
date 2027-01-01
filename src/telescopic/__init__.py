"""Unbiased Markov chain Monte Carlo with coupled chains and telescoping sums."""

# telescopic.plotting is left out: it needs matplotlib, which is optional.
from telescopic import (
    auto,
    control_variates,
    couplings,
    diagnostics,
    engine,
    estimators,
    examples,
    initial,
    kernels,
    testing,
    testsuite,
    tuning,
    warps,
)
from telescopic.measure import SignedMeasure
from telescopic.results import Configuration, Estimate, Result, Summary
from telescopic.sampler import CoupledSampler, sample
from telescopic.target import Target
from telescopic.warnings import ConvergenceWarning, InputWarning, TelescopicWarning

__version__ = "0.5.0"

__all__ = [
    "Configuration",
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
    "auto",
    "control_variates",
    "couplings",
    "diagnostics",
    "engine",
    "estimators",
    "examples",
    "initial",
    "kernels",
    "sample",
    "testing",
    "testsuite",
    "tuning",
    "warps",
]
