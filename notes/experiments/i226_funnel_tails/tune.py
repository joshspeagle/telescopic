# Runs from the repository root at 657483f, the head of #211, with PYTHONPATH=src:.
"""Reproduce the tuned kernels of i223_funnel_bias.py and save step size, cov, k, m, lag."""

from pathlib import Path

HERE = Path(__file__).parent
import sys
import time

import numpy as np

sys.argv = ["x"]
from notes.experiments import i223_funnel_bias as E

t = time.time()
out = {}
for a in E.ALPHAS:
    kern, s = E.tuned(a)
    out[f"step_{a}"] = kern.step_size
    out[f"cov_{a}"] = kern.cov
    out[f"kml_{a}"] = np.array([s.k, s.m, s.lag])
    print(a, kern.step_size, s.k, s.m, s.lag, time.time() - t, flush=True)
np.savez(HERE / "tuned.npz", **out)
