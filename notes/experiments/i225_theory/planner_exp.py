# Runs from the repository root at 4d72848, the head of #220, with PYTHONPATH=src:.
"""Does SamplingPlan.estimate inherit the Stein boundary bias on Exp(1) restricted to x > 0?

Target: log pi(x) = -x for x > 0, -inf otherwise; gradient -1. Initial: Uniform-like draws
from an Exponential(1) via a callable. One plan from rng=0, then 5 runs of R = 64 from
independent seeds; the plain estimate and the plan's control-variate estimate of E[x] = 1.
"""

import warnings

import numpy as np
from telescopic.planning import plan_sampler

from telescopic import Target

warnings.simplefilter("ignore")


def log_prob(x):
    x = np.atleast_2d(x)
    with np.errstate(invalid="ignore"):
        return np.where(x[:, 0] > 0, -x[:, 0], -np.inf)


def grad(x):
    return -np.ones_like(np.atleast_2d(x))


target = Target(log_prob, grad=grad, vectorize=True)
plan = plan_sampler(target, lambda g: g.exponential(size=1), rng=0)
print(plan)
print("notes:", plan.notes)
for seed in range(1, 6):
    result = plan.run(target, 64, rng=seed)
    plain = result.estimate(lambda x: x[:, 0])
    cv = plan.estimate(target, result, lambda x: x[:, 0])
    print(
        f"seed {seed}: plain {float(plain.value):.4f} +- {float(plain.standard_error):.4f};"
        f" control variates {float(cv.value):.4f} +- {float(cv.standard_error):.4f}  (exact 1)"
    )
