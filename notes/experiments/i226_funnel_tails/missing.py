# Runs from the repository root at 657483f, the head of #211, with PYTHONPATH=src:.
"""Where the expected bias correction of H(v) lives, and how often a replicate samples it.

M(v*) = E_pi[(V - vbar); V < v*]: the part of pi(h) - E[time average] that the bias
correction must supply from depths below v*, with vbar the mean of the time average
(0.903 for alpha 0.5, 1.262 for alpha 0.05, section B1 of i223_funnel_bias.out).
p(v*) = n0 * P_pi(V < v*) * a(v*): a stationary-flux proxy for the probability that a
replicate's chain enters and holds at depth v* before meeting (n0 = median meeting time),
with a(v) from the importance-sampling estimates of accept_is.py (heuristic, see derivation).
S2 = E_pi[(V - vbar)^2 / a(V); V >= -16]: the heuristic second-moment integral, a lower
bound because the grid stops at -16.
"""

from pathlib import Path

HERE = Path(__file__).parent
import numpy as np
from scipy import integrate, stats

loga = np.load(HERE / "loga_is.npz")
setups = {"0.5": (0.903, 4713, 4369), "0.05": (1.262, 1716, 1495)}
for alpha, (vbar, n0, L) in setups.items():
    grid = loga[alpha]
    grid = grid[grid[:, 0] <= -1]
    la = lambda v, grid=grid: np.interp(v, grid[:, 0], grid[:, 1])
    print(f"alpha={alpha}: vbar {vbar}, n0 {n0}, L {L}")
    for vs in (-1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -8.0):
        M = integrate.quad(lambda v, vbar=vbar: (v - vbar) * stats.norm.pdf(v, 0, 3), -np.inf, vs)[
            0
        ]
        p = n0 * stats.norm.cdf(vs / 3) * np.exp(la(vs))
        print(
            f"  v* = {vs:+.0f}: M(v*) = {M:+.3f}, P(V<v*) = {stats.norm.cdf(vs / 3):.4f}, "
            f"log10 a(v*) = {la(vs) / np.log(10):+.2f}, p(v*) ~ {p:.1e}, "
            f"replicates needed to see it once ~ {1 / p:.1e}"
        )
    vv = np.linspace(-16, -1, 3001)
    log_terms = np.log((vv - vbar) ** 2 * stats.norm.pdf(vv, 0, 3)) - la(vv)
    m = log_terms.max()
    S2 = np.exp(m) * np.trapezoid(np.exp(log_terms - m), vv)
    print(
        f"  log10 S2 = {np.log10(S2):.1f} (integrand peaks at v = {vv[np.argmax(log_terms)]:+.1f});"
        f" heuristic Var(H) ~ 2 n0 S2 / L^2, log10 = {np.log10(2 * n0 * S2 / L**2):.1f}"
    )
