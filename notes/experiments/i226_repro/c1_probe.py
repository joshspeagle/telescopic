# Runs from the repository root at 4d72848, the head of #220, with PYTHONPATH=src:.
import time

import numpy as np
from telescopic.control_variates import stein_basis
from telescopic.planning import plan_sampler

from telescopic import Target


def lp(x):
    x = np.asarray(x)[:, 0]
    return np.where(x > 0, -x, -np.inf)


def gr(x):
    x = np.asarray(x)
    return np.where(x > 0, -1.0, 0.0)


target = Target(lp, gr, vectorize=True)
init = lambda rng: rng.exponential(size=1)
t = time.time()
plan = plan_sampler(target, init, rng=0)
print("plan", plan.strategy, plan.k, plan.m, plan.lag, type(plan.kernel).__name__, time.time() - t)
print(plan.notes)
t = time.time()
res = plan.run(target, 64, rng=1)
print("run", time.time() - t)
h = lambda x: x[:, 0]
b = res.estimate(h)
c = plan.estimate(target, res, h)
print("plain", b.value, b.interval, "cv", c.value, c.interval)
z = stein_basis(target, res.measure, plan.stein_field)
print(
    "Z column means / se:", np.round(z.mean(0), 3), np.round(z.std(0, ddof=1) / np.sqrt(len(z)), 3)
)
