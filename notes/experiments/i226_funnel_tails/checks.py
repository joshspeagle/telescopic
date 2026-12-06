# Runs from the repository root at 657483f, the head of #211, with PYTHONPATH=src:.
"""Numerical checks for the TamedMALA-on-funnel derivation (issue 226 scratch).

N1: acceptance probability a(v) = E[min(1, r)] at x ~ pi(x | v), and its log-slope in v.
N2: rigorous TV lower bound B(t) = max_{v,S} [pi(D) - pi0_max Leb(D) - t q_max Leb(D)].
N3: exit times of single chains started at x ~ pi(. | v0): steps until v > v0 + 1.
Seeded; uses the tuned step sizes and covariances saved by tune.py.
"""

from pathlib import Path

HERE = Path(__file__).parent
import sys
import time

import numpy as np
from scipy import special, stats

from telescopic import examples
from telescopic.kernels import TamedMALA
from telescopic.target import Target
from telescopic.testing import random_draws

D = 10
NX = D - 1
ex = examples.funnel(D)
TARGET = Target(ex.log_prob, grad=ex.grad, vectorize=True)
tuned = np.load(HERE / "tuned.npz")


def kernel(alpha):
    return TamedMALA(float(tuned[f"step_{alpha}"]), cov=tuned[f"cov_{alpha}"], alpha=alpha)


def log_accept(k, x, rng):
    state = k.init_state(TARGET, x)
    factor, _ = k._ready()
    drift = k._drift(state, factor, True)
    z = rng.standard_normal(x.shape)
    from telescopic.kernels.base import evaluate_proposal

    with np.errstate(all="ignore"):
        prop = evaluate_proposal(TARGET, x + (0.5 * drift + z) @ factor.T)
    la = k._log_alpha(state, prop, z, drift, factor, True)
    return np.minimum(0.0, np.where(np.isnan(la), -np.inf, la))


def n1():
    print("## N1. acceptance probability a(v) at x ~ pi(x|v), 40000 draws per v")
    rng = np.random.default_rng(11)
    vs = np.arange(-14.0, 8.1, 1.0)
    for alpha in (0.5, 0.05):
        k = kernel(alpha)
        logs = []
        for v in vs:
            n = 40000
            x = np.column_stack([np.full(n, v), np.exp(v / 2) * rng.standard_normal((n, NX))])
            la = log_accept(k, x, rng)
            la = la[np.isfinite(la)]
            loga = special.logsumexp(la) - np.log(n)
            logs.append(loga)
            print(
                f"alpha={alpha} v={v:+5.1f}: log10 a(v) = {loga / np.log(10):+8.3f}, "
                f"median log10 r = {np.median(la) / np.log(10):+8.3f}"
            )
        logs = np.array(logs)
        deep = vs <= -6
        slope = np.polyfit(vs[deep], logs[deep], 1)
        print(
            f"alpha={alpha}: fit log a(v) = {slope[0]:.3f} v + {slope[1]:.3f} on v in [-14, -6] "
            f"(predicted slope (d-1)/2 = {NX / 2})"
        )
        np.save(HERE / f"loga_{alpha}.npy", np.column_stack([vs, logs]))


def n2():
    print("\n## N2. TV lower bound from the matched start, B(t) = max over v, S")
    # Leb(D_{v,S}) = V_9 S^{9/2} (2/9) e^{9v/2}; pi(D) = Phi(v/3) F_chi2_9(S).
    log_V = (NX / 2) * np.log(np.pi) - special.gammaln(NX / 2 + 1)
    cov0 = np.diag([9.0] + [np.exp(4.5)] * NX)
    log_p0max = -0.5 * D * np.log(2 * np.pi) - 0.5 * np.linalg.slogdet(cov0)[1]
    vs = np.linspace(-40, 2, 4201)
    Ss = np.linspace(0.5, 40, 400)
    V, S = np.meshgrid(vs, Ss, indexing="ij")
    log_leb = log_V + (NX / 2) * np.log(S) + np.log(2 / NX) + (NX / 2) * V
    pi_D = stats.norm.cdf(V / 3) * stats.chi2.cdf(S, NX)
    for alpha in (0.5, 0.05):
        eps, cov = float(tuned[f"step_{alpha}"]), tuned[f"cov_{alpha}"]
        log_qmax = -0.5 * D * np.log(2 * np.pi) - 0.5 * np.linalg.slogdet(eps**2 * cov)[1]
        L = int(tuned[f"kml_{alpha}"][2])
        print(
            f"alpha={alpha}: log10 q_max = {log_qmax / np.log(10):.3f}, log10 sup pi0 density = "
            f"{log_p0max / np.log(10):.3f}, lag L = {L}"
        )
        for t in (1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e10, 1e15, 1e20):
            bound = pi_D - np.exp(log_leb + log_p0max) - t * np.exp(log_leb + log_qmax)
            i = np.unravel_index(np.argmax(bound), bound.shape)
            print(
                f"  t = {t:8.0e}: B(t) >= {bound[i]:.4f} at v = {V[i]:+.2f}, S = {S[i]:.1f};"
                f" so E[(tau - t)^+] >= L B(t) = {L * bound[i]:.1f}"
            )


def n3():
    print("\n## N3. single chains at x ~ pi(.|v0): steps until v exceeds v0 + 1 (cap 20000)")
    rng = np.random.default_rng(12)
    for alpha in (0.5, 0.05):
        k = kernel(alpha)
        for v0 in (-2.0, -3.0, -4.0, -5.0):
            n, cap = 2000, 20000
            x = np.column_stack([np.full(n, v0), np.exp(v0 / 2) * rng.standard_normal((n, NX))])
            st = k.init_state(TARGET, x)
            dr = random_draws(n, rng)
            exit_t = np.full(n, cap)
            moved = np.zeros(n, bool)
            for s in range(1, cap + 1):
                new, _ = k.step(TARGET, st, dr)
                moved |= np.any(new.x != st.x, axis=1)
                st = new
                hit = (st.x[:, 0] > v0 + 1) & (exit_t == cap)
                exit_t[hit] = s
            q = np.quantile(exit_t, [0.1, 0.5, 0.9])
            print(
                f"alpha={alpha} v0={v0:+.0f}: exit-time quantiles 10/50/90% {q.tolist()}, "
                f"censored at {cap}: {np.mean(exit_t == cap):.3f}, moved at least once: {moved.mean():.3f}"
            )


if __name__ == "__main__":
    t = time.time()
    {"n1": n1, "n2": n2, "n3": n3}[sys.argv[1]]()
    print(f"wall {time.time() - t:.0f} s")
