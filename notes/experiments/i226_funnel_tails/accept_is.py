# Runs from the repository root at 657483f, the head of #211, with PYTHONPATH=src:.
"""N1': acceptance probability a(v) of TamedMALA on funnel:10 by importance sampling.

a(x) = E_{y ~ q(x, .)}[min(1, r(x, y))]. For each current point x = (v, x_1..9) with
x_j ~ N(0, e^v), draw y = (v', x') from g: v' from the exact v-marginal of q(x, .) and
x' | v' ~ N(0, e^{v'} I), the target's conditional; weight q(x, y) / g(y). The
plain Monte Carlo estimate (proposals from q) is printed beside it where it is reliable.
a(v) is the average of a(x) over x ~ pi(. | v), here over 400 points x, 200 draws each.
"""

from pathlib import Path

HERE = Path(__file__).parent
import time

import numpy as np
from scipy import special

from telescopic import examples
from telescopic.kernels import TamedMALA
from telescopic.kernels.base import evaluate_proposal
from telescopic.target import Target

D = 10
NX = D - 1
ex = examples.funnel(D)
TARGET = Target(ex.log_prob, grad=ex.grad, vectorize=True)
tuned = np.load(HERE / "tuned.npz")


def gauss_logpdf_white(w):  # log N(w; 0, I) per row
    return -0.5 * np.einsum("ij,ij->i", w, w) - 0.5 * w.shape[1] * np.log(2 * np.pi)


def a_of_v(k, v, rng, n_pts=400, n_draw=200, plain=False):
    factor, inv = k._ready()
    logdet = np.sum(np.log(np.diag(factor)))
    x = np.column_stack([np.full(n_pts, v), np.exp(v / 2) * rng.standard_normal((n_pts, NX))])
    X = np.repeat(x, n_draw, axis=0)
    st = k.init_state(TARGET, X)
    drift = k._drift(st, factor, True)
    mu = X + (0.5 * drift) @ factor.T
    cov = factor @ factor.T
    if plain:
        z = rng.standard_normal(X.shape)
        y = mu + z @ factor.T
        logw = np.zeros(len(X))
    else:
        sd_v = np.sqrt(cov[0, 0])
        vp = mu[:, 0] + sd_v * rng.standard_normal(len(X))
        xp = np.exp(vp / 2)[:, None] * rng.standard_normal((len(X), NX))
        y = np.column_stack([vp, xp])
        z = (y - mu) @ inv.T  # whitened residual B^{-1}(y - mu)
        log_q = gauss_logpdf_white(z) - logdet
        log_g = (
            -0.5 * ((vp - mu[:, 0]) / sd_v) ** 2
            - 0.5 * np.log(2 * np.pi)
            - np.log(sd_v)
            - 0.5 * np.sum(xp**2, axis=1) * np.exp(-vp)
            - 0.5 * NX * (np.log(2 * np.pi) + vp)
        )
        logw = log_q - log_g
    with np.errstate(all="ignore"):
        prop = evaluate_proposal(TARGET, y)
        la = k._log_alpha(st, prop, z, drift, factor, True)
    la = np.where(np.isnan(la), -np.inf, np.minimum(0.0, la))
    terms = (logw + la).reshape(n_pts, n_draw)
    log_ax = special.logsumexp(terms, axis=1) - np.log(n_draw)  # log a(x) per point
    log_av = special.logsumexp(log_ax) - np.log(n_pts)  # log a(v)
    # spread over points of the a(x) estimate, and a crude check on the IS weights
    return log_av, np.median(log_ax), np.log(np.mean(np.exp(logw - logw.max()))) + logw.max()


if __name__ == "__main__":
    t0 = time.time()
    rng = np.random.default_rng(21)
    out = {}
    for alpha in (0.5, 0.05):
        k = TamedMALA(float(tuned[f"step_{alpha}"]), cov=tuned[f"cov_{alpha}"], alpha=alpha)
        rows = []
        for v in np.arange(-16.0, 4.1, 1.0):
            la, med, lw = a_of_v(k, v, rng)
            line = (
                f"alpha={alpha} v={v:+5.1f}: IS log10 a(v) = {la / np.log(10):+9.3f}, "
                f"median over x of log10 a(x) = {med / np.log(10):+9.3f}, "
                f"log10 mean IS weight = {lw / np.log(10):+7.3f}"
            )
            if v >= -3:
                lp, _, _ = a_of_v(k, v, rng, plain=True)
                line += f"; plain MC log10 a(v) = {lp / np.log(10):+8.3f}"
            print(line, flush=True)
            rows.append((v, la))
        rows = np.array(rows)
        out[alpha] = rows
        for lo, hi in ((-16, -10), (-10, -6), (-6, -3)):
            s = (rows[:, 0] >= lo) & (rows[:, 0] <= hi)
            print(
                f"alpha={alpha}: slope of log a(v) on [{lo}, {hi}] = "
                f"{np.polyfit(rows[s, 0], rows[s, 1], 1)[0]:.2f} (asymptotic prediction 4.5)"
            )
    np.savez(HERE / "loga_is.npz", **{str(a): r for a, r in out.items()})
    print(f"wall {time.time() - t0:.0f} s")
