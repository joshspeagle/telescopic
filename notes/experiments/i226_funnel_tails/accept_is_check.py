# Runs from the repository root at 657483f, the head of #211, with PYTHONPATH=src:.
"""Stability of the IS estimate of a(v): two seeds, 4000 points x 100 draws, selected v."""

import numpy as np
from accept_is import TamedMALA, a_of_v, tuned

for alpha in (0.5, 0.05):
    k = TamedMALA(float(tuned[f"step_{alpha}"]), cov=tuned[f"cov_{alpha}"], alpha=alpha)
    for v in (-3.0, -4.0, -5.0, -6.0, -8.0):
        vals = [
            a_of_v(k, v, np.random.default_rng(s), n_pts=4000, n_draw=100)[0] / np.log(10)
            for s in (31, 32)
        ]
        print(
            f"alpha={alpha} v={v:+.0f}: log10 a(v) seeds 31, 32: {vals[0]:+.2f} {vals[1]:+.2f}",
            flush=True,
        )
