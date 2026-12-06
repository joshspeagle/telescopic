# Runs from the repository root at 657483f, the head of #211, with PYTHONPATH=src:.
"""Single chains from the matched start, alpha = 0.05: E[v_t] and P(v_t < -2) up to t = 5e5.

Complements B1 long of i223_funnel_bias.out, which ran alpha = 0.5 only.
"""

from pathlib import Path

HERE = Path(__file__).parent
import sys
import time

import numpy as np

from telescopic import examples
from telescopic.kernels import TamedMALA
from telescopic.target import Target
from telescopic.testing import random_draws

ex = examples.funnel(10)
TARGET = Target(ex.log_prob, grad=ex.grad, vectorize=True)
tuned = np.load(HERE / "tuned.npz")
alpha = float(sys.argv[1])
n = int(sys.argv[2])
T = int(sys.argv[3])
k = TamedMALA(float(tuned[f"step_{alpha}"]), cov=tuned[f"cov_{alpha}"], alpha=alpha)
rng = np.random.default_rng(41)
x = rng.multivariate_normal(np.zeros(10), np.diag([9.0] + [np.exp(4.5)] * 9), size=n)
st = k.init_state(TARGET, x)
dr = random_draws(n, rng)
marks = {10**4, 5 * 10**4, 10**5, 2 * 10**5, 5 * 10**5, 10**6}
t0 = time.time()
for s in range(1, T + 1):
    st, _ = k.step(TARGET, st, dr)
    if s in marks:
        v = st.x[:, 0]
        p = np.mean(v < -2)
        print(
            f"alpha={alpha} t={s:7d}: E[v_t] = {v.mean():+.3f} +- {v.std(ddof=1) / np.sqrt(n):.3f}, "
            f"P(v_t<-2) = {p:.3f} +- {np.sqrt(p * (1 - p) / n):.3f} (target 0.2525), "
            f"P(v_t<-3) = {np.mean(v < -3):.4f} (target 0.1587), min v_t {v.min():+.2f}, "
            f"wall {time.time() - t0:.0f} s",
            flush=True,
        )
