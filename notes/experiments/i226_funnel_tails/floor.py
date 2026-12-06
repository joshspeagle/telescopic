# Runs from the repository root at 657483f, the head of #211, with PYTHONPATH=src:.
"""Effective floor v_R with R p(v_R) = 1 (p from missing.py) and the predicted center pi(h) - M(v_R)."""

from pathlib import Path

HERE = Path(__file__).parent
import numpy as np
from scipy import integrate, optimize, stats

loga = np.load(HERE / "loga_is.npz")
setups = {"0.5": (0.903, 4713), "0.05": (1.262, 1716)}
observed = {
    ("0.5", 200): "median of 40 repeats +0.821",
    ("0.5", 8000): "pooled +0.578 +- 0.239",
    ("0.05", 200): "median of 100 repeats +1.204",
    ("0.05", 20000): "pooled +1.220 +- 0.099",
}
for alpha, (vbar, n0) in setups.items():
    g = loga[alpha]
    g = g[g[:, 0] <= -1]
    logp = lambda v, n0=n0, g=g: (
        np.log(n0 * stats.norm.cdf(v / 3)) + np.interp(v, g[:, 0], g[:, 1])
    )
    for R in (200, 8000, 20000):
        if (alpha, R) not in observed:
            continue
        vR = optimize.brentq(lambda v, logp=logp, R=R: logp(v) + np.log(R), -12, -1)
        M = integrate.quad(lambda v, vbar=vbar: (v - vbar) * stats.norm.pdf(v, 0, 3), -np.inf, vR)[
            0
        ]
        print(
            f"alpha={alpha} R={R}: v_R = {vR:+.2f}, predicted center 0 - M(v_R) = {-M:+.2f}; observed {observed[(alpha, R)]}"
        )
