"""Problems with known answers, to load for tests of your own or to run as configured."""

from telescopic.testsuite._problem import Comparison, Problem, Reference
from telescopic.testsuite._registry import load, names
from telescopic.testsuite._runner import Report, run

__all__ = ["Comparison", "Problem", "Reference", "Report", "load", "names", "run"]
