# Runs from the repository root at 4d72848, the head of #220, with PYTHONPATH=src:.
"""Why does the cross-fitted Stein control-variate interval undercover while unbiased?

Replicates are replaced by exact i.i.d. draws, so that nothing about MCMC enters: each
"replicate" r is one exact draw x_r of the target, with H_r = h(x_r) and
Z_r = (A phi)(x_r) for the package's default field (make_stein_field, q = 25 at d = 1).
For each design, M independent repeats; reported: bias and its SE, the empirical variance
of the estimate across repeats, the mean over repeats of the interval's variance s^2 / R,
their ratio, coverage of the nominal 95% Student-t interval, and the excess kurtosis of
the adjusted replicates.

Part 1 checks the exact variance identity derived in the notes,
  Var(mu_hat) = V1 / R + C / R^2,  E[s^2] / R = V1 / R - C / (R^2 (R - 1)),
on a Gaussian linear model with OLS weights, where C, the cross-fold term, is
estimated from the simulated fold products.
"""

import sys

import numpy as np
from scipy import stats

from telescopic.control_variates import (
    apply_control_variates,
    fit_control_weights,
    make_stein_field,
)


def ols(z, h):
    zc = z - z.mean(0)
    hc = h - h.mean()
    beta, *_ = np.linalg.lstsq(zc, hc, rcond=None)
    return beta


def summarize(name, estimates, s2_over_r, cover, kurt, truth):
    m = len(estimates)
    bias = estimates.mean() - truth
    se = estimates.std(ddof=1) / np.sqrt(m)
    v_emp = estimates.var(ddof=1)
    v_int = s2_over_r.mean()
    print(
        f"  {name:28s} bias {bias:+.2e} (z {bias / se:+.1f})  Var(est) {v_emp:.3e}  "
        f"mean s2/R {v_int:.3e}  ratio {v_int / v_emp:.3f}  cover {cover.mean():.3f} "
        f"(MCSE {np.sqrt(0.95 * 0.05 / m):.3f})  median excess kurtosis of H_cv {np.median(kurt):.1f}"
    )


def part1(rng, m_rep=4000, r=32, k=4, q=8, b=1.0, sigma=0.3):
    # H = Z_1 + b (Z_2^2 - 1) + sigma eps, Z ~ N(0, I_q): beta* = e_1, residual
    # e~ = b (Z_2^2 - 1) + sigma eps, B = E[e~ Z Z^T] = 2 b e_2 e_2^T, tr(B^2) = 4 b^2.
    print(
        f"Part 1: Gaussian linear model, OLS cross-fit, R={r}, K={k}, q={q}, b={b}, sigma={sigma}"
    )
    folds = np.arange(r) % k
    est = np.empty(m_rep)
    s2r = np.empty(m_rep)
    cover = np.empty(m_rep, dtype=bool)
    dsd = []
    cross = np.empty(m_rep)
    tq = stats.t.ppf(0.975, r - 1)
    for i in range(m_rep):
        z = rng.standard_normal((r, q))
        h = z[:, 0] + b * (z[:, 1] ** 2 - 1) + sigma * rng.standard_normal(r)
        hcv = np.empty(r)
        sd = np.empty(k)
        for f in range(k):
            tr, te = folds != f, folds == f
            beta = ols(z[tr], h[tr])
            delta = beta - np.eye(q)[0]
            dsd.append(delta @ delta)
            hcv[te] = h[te] - z[te] @ beta
            sd[f] = z[te].sum(0) @ delta
        cross[i] = sd.sum() ** 2 - (sd**2).sum()  # sum over k != l of S_k d_k S_l d_l
        est[i] = hcv.mean()
        s2r[i] = hcv.var(ddof=1) / r
        cover[i] = abs(est[i]) <= tq * np.sqrt(s2r[i])
    sigma_e2 = 2 * b**2 + sigma**2
    v1 = sigma_e2 + np.mean(dsd)
    c_hat = cross.mean()
    print(
        f"  sigma_e^2 = {sigma_e2:.4f}, E[delta' Sigma delta] = {np.mean(dsd):.4f}, V1 = {v1:.4f}"
    )
    print(
        f"  C (simulated) = {c_hat:.4f} +- {cross.std(ddof=1) / np.sqrt(m_rep):.4f};"
        f" first-order prediction K/(K-1) tr((Sigma^-1 B)^2) = {k / (k - 1) * 4 * b**2:.4f}"
    )
    print(
        f"  Var(est): simulated {est.var(ddof=1):.5f}, identity V1/R + C/R^2 = {v1 / r + c_hat / r**2:.5f}"
    )
    print(
        f"  E[s^2/R]: simulated {s2r.mean():.5f}, identity V1/R - C/(R^2(R-1)) = "
        f"{v1 / r - c_hat / (r**2 * (r - 1)):.5f}"
    )
    print(f"  coverage {cover.mean():.3f}")


def gamma_designs(rng, r, m_rep, k=4):
    shape = 4.0
    truth = shape
    field = make_stein_field([4.0], [[4.0]])

    def zfeat(x):
        phi, div = field(x[:, None])
        grad = (shape - 1) / x - 1.0
        return phi[:, :, 0] * grad[:, None] + div

    pilot_x = rng.gamma(shape, size=4000)
    beta_pilot = fit_control_weights(zfeat(pilot_x), pilot_x, ndim=1)
    out = {
        name: ([], [], [], [])
        for name in (
            "A none",
            "B cross-fit FCW (PR)",
            "B' cross-fit OLS",
            "F pilot FCW",
            "D split FCW (half)",
        )
    }
    for _ in range(m_rep):
        x = rng.gamma(shape, size=r)
        z = zfeat(x)
        variants = {}
        variants["A none"] = x
        variants["B cross-fit FCW (PR)"] = apply_control_variates(x, z, n_folds=k).replicates
        variants["B' cross-fit OLS"] = apply_control_variates(
            x,
            z,
            n_folds=k,
            fitter=lambda zz, hh: np.linalg.lstsq(zz - zz.mean(0), hh - hh.mean(), rcond=None)[0],
        ).replicates
        variants["F pilot FCW"] = x - z @ beta_pilot
        half = r // 2
        bsplit = fit_control_weights(z[:half], x[:half], ndim=1)
        variants["D split FCW (half)"] = x[half:] - z[half:] @ bsplit
        for name, hcv in variants.items():
            n = len(hcv)
            e = hcv.mean()
            s2 = hcv.var(ddof=1) / n
            t = stats.t.ppf(0.975, n - 1)
            out[name][0].append(e)
            out[name][1].append(s2)
            out[name][2].append(abs(e - truth) <= t * np.sqrt(s2))
            out[name][3].append(stats.kurtosis(hcv))
    print(
        f"Part 2: Gamma(4), i.i.d. exact draws as replicates, h = x, q = 25, R = {r}, K = {k}, M = {m_rep}"
    )
    for name, (e, s2, c, kk) in out.items():
        summarize(name, np.array(e), np.array(s2), np.array(c), np.array(kk), truth)


if __name__ == "__main__":
    rng = np.random.default_rng(225)
    part1(rng)
    part1(rng, q=16, b=1.0, sigma=0.05)
    for r in (32, 128):
        gamma_designs(rng, r, m_rep=1500)
    sys.stdout.flush()
