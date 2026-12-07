"""Experiment e4: an interval for the control variates that covers at small R (#213).

Question. The cross-fitted estimate is unbiased, but its interval, Student's t with
R - 1 degrees of freedom on the adjusted replicates, covers 0.91 on Gamma(1.5), x^2, at
R = 16 and 0.94 at R = 64, where the oracle (weights fitted on the whole pool) covers
0.95 (diagnosis on #213: the weights fitted on about 3R/4 replicates add heavy-tailed
noise to each adjusted replicate, which the t quantile does not allow for). Which
interval covers like the plain estimate's at every R the package fits, keeping the
variance reduction?

Candidates, all on the package's cross-fitted point estimate:
  A   the package now: t_{R-1} times the standard error of the adjusted replicates;
  B   t_{R-1-q} times the same standard error, q = 2d the number of control variates;
  J   t_{R-1} times the jackknife standard error: the estimate recomputed with each
      replicate left out (fold labels kept, the weights refitted with the package's
      checks), sqrt((R-1)/R sum (theta_(i) - mean)^2);
  JB  t_{R-1-q} times the jackknife standard error.
References: plain (t_{R-1} on the unadjusted replicates) and oracle (weights fitted on
the whole pool, t_{R-1}).

Design (fixed before the run, at the commit that adds this file). Targets, each a pool
of independent replicates from one run with seeds 20261401 to 20261404:
  gamma  Gamma(1.5) through x = e^u, RandomWalk, 128,000 replicates; h = x^2, log x; q = 2;
  gauss2 N(0, [[1, .7], [.7, 1]]), MALA, 128,000; h = x0^2, x0 x1; q = 4;
  gauss5 N(0, S), S_ij = 0.5^|i-j|, d = 5, MALA, 64,000; h = x0^2, x0 x4; q = 10;
  beta   Beta(2, 5) through BoxWarp(0, 1), RandomWalk, 128,000; h = x^2, 1{x > 0.5}, x; q = 2.
R in 12, 16, 24, 32, 64 (gauss5: 20, 24, 32, 64, where the package fits, R - R/4 > 2d + 2);
disjoint groups of R, at most 4,000 per cell (Monte Carlo SE of a coverage of 0.95 at
4,000 groups: 0.0034). 95% intervals.

Tests (fixed before the run):
  D1 calibration. In a cell (target, h, R), a candidate passes when its coverage lies in
     [min(0.94, plain - 0.01), 0.97]. A candidate passes D1 when it passes in every cell.
  D2 efficiency (report). The median width of the candidate over that of plain, per cell.
  D3 unbiasedness (sanity). |mean - truth| / (sd / sqrt(groups)) <= 3.5 for the
     cross-fitted estimate in every cell.
  D4 (report; excluded from D1 to D3). Beta's h = x, which the Stein term of the
     constant field, 2 - 7x on this scale, spans exactly: the cross-fitted estimate is
     exact up to rounding, and an interval whose width is of the rounding's order can
     miss the truth. Coverage and median width are reported.
Decision rule: among candidates that pass D1, the one with the smallest mean log width
ratio of D2 replaces A. If none passes, the smallest R_min such that the best candidate
passes D1 in every cell with R >= R_min is reported, and below R_min the package would
return the plain estimate.

Run: PYTHONPATH=src:notes/experiments/i213_coverage python notes/experiments/i213_coverage/e4_interval.py > notes/experiments/i213_coverage/e4_interval.out

Result (e4_interval.out; each cell "coverage/median width over plain's"). No candidate
passes D1. A fails 21 of 36 cells and B 17, all by undercovering, down to 0.906 (gamma,
x^2, R = 12); A still covers 0.922 there at R = 64. J fails 10 cells and JB 12, all by
overcovering, at R <= 32 where q is large against R: gauss5 at R = 20 covers 0.999
with an interval 1.95 times plain's. At R = 64 J passes every cell, at widths 0.23 to
1.04 of plain's (oracle 0.21 to 1.00). By the decision rule, R_min = 64 for J (gauss5,
R = 32, fails) and A, B never pass; so J for R >= 64, the plain estimate below. D3
passes (|bias z| <= 2.34). D4: with h = x on beta the estimate is exact up to rounding;
A's interval, of rounding width, covers 0.25 at R = 64, J's 0.88 to 1.00. The tests
cover q <= 10 only: R_min for larger q is not established by this run. The coverage of
A on gamma at R = 64 was 0.942 on a separate pool of 256,000 replicates (diagnosis on
#213), against 0.922 here: on this heavy-tailed target the coverage varies between
pools by more than its binomial error.
"""

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from common import LogWarp, gamma_grad, gamma_log_prob
from scipy import stats

from telescopic import Target, sample
from telescopic.control_variates import (
    _FALSE_ALARM,
    _FOLDS,
    _cross_fit,
    _guarded_least_squares,
    _stein_terms,
)
from telescopic.kernels import MALA, RandomWalk
from telescopic.warps import BoxWarp, Pullback

GROUPS = int(os.environ.get("E4_GROUPS", "4000"))  # fewer only for a smoke test


def cross_fit(z, y, folds):
    # The package's _cross_fit with given fold labels (checked against it below).
    correction = np.zeros_like(y)
    for fold in range(_FOLDS):
        train = folds != fold
        n = int(train.sum())
        error = z[train].std(axis=0, ddof=1) / np.sqrt(n)
        limit = stats.t.ppf(1 - _FALSE_ALARM / (2 * _FOLDS * z.shape[1]), n - 1)
        if np.any(np.abs(z[train].mean(axis=0)) > limit * error):
            continue
        weights, _ = _guarded_least_squares(z[train], y[train], z[~train].sum(axis=0))
        correction[~train] = z[~train] @ weights
    return correction


def gaussian(cov):
    precision = np.linalg.inv(cov)

    def log_prob(x):
        return -0.5 * np.einsum("ni,ij,nj->n", x, precision, x)

    def grad(x):
        return -x @ precision

    return log_prob, grad


def beta_log_prob(x):
    with np.errstate(divide="ignore", invalid="ignore"):
        lp = np.log(x[:, 0]) + 4 * np.log1p(-x[:, 0])
    return np.where((x[:, 0] > 0) & (x[:, 0] < 1), lp, -np.inf)


def beta_grad(x):
    return (1 / x[:, 0] - 4 / (1 - x[:, 0]))[:, None]


def h_gamma(x):
    return np.column_stack([x[:, 0] ** 2, np.log(x[:, 0])])


def h_gauss2(x):
    return np.column_stack([x[:, 0] ** 2, x[:, 0] * x[:, 1]])


def h_gauss5(x):
    return np.column_stack([x[:, 0] ** 2, x[:, 0] * x[:, 4]])


def h_beta(x):
    return np.column_stack([x[:, 0] ** 2, x[:, 0] > 0.5, x[:, 0]])


def pool(name):
    # (z, values of h, truths, q) for the target's pool.
    if name == "gamma":
        log_prob, grad, n, seed = gamma_log_prob, gamma_grad, 128_000, 20261401
        kernel, init = Pullback(RandomWalk(), LogWarp(1)), lambda g: np.exp(g.normal(size=1))
        h = h_gamma
        truth = [3.75, stats.gamma(1.5).expect(np.log)]
    elif name == "gauss2":
        cov = np.array([[1.0, 0.7], [0.7, 1.0]])
        (log_prob, grad), n, seed = gaussian(cov), 128_000, 20261402
        kernel, init = MALA(), lambda g: 3 * g.normal(size=2)
        h = h_gauss2
        truth = [1.0, 0.7]
    elif name == "gauss5":
        cov = 0.5 ** np.abs(np.subtract.outer(np.arange(5), np.arange(5)))
        (log_prob, grad), n, seed = gaussian(cov), 64_000, 20261403
        kernel, init = MALA(), lambda g: 3 * g.normal(size=5)
        h = h_gauss5
        truth = [1.0, 0.5**4]
    else:
        log_prob, grad, n, seed = beta_log_prob, beta_grad, 128_000, 20261404
        kernel, init = Pullback(RandomWalk(), BoxWarp([0.0], [1.0])), lambda g: [g.beta(2, 2)]
        h = h_beta
        truth = [3 / 28, stats.beta(2, 5).sf(0.5), 2 / 7]
    result = sample(
        log_prob,
        init,
        grad=grad,
        kernel=kernel,
        n_replicates=n,
        vectorize=True,
        rng=seed,
        progress=False,
        pool=4,
    )
    target = Target(log_prob, grad, vectorize=True)
    warp = result.kernel.warp if isinstance(result.kernel, Pullback) else None
    return _stein_terms(result, target, warp), result.measure.per_replicate(h), truth


def cell(args):
    z, values, truth, R, oracle_beta = args
    q = z.shape[1]
    G = min(GROUPS, len(values) // R)
    folds = np.arange(R) % _FOLDS
    t1, tq = stats.t.ppf(0.975, R - 1), stats.t.ppf(0.975, R - 1 - q)
    out = {k: [] for k in ("plain", "oracle", "A", "B", "J", "JB")}
    est = []
    for g in range(G):
        rows = slice(g * R, (g + 1) * R)
        zz, vv = z[rows], values[rows]
        adjusted = vv - cross_fit(zz, vv, folds)
        theta = adjusted.mean(axis=0)
        se = adjusted.std(axis=0, ddof=1) / np.sqrt(R)
        loo = np.empty((R, vv.shape[1]))
        for i in range(R):
            keep = np.arange(R) != i
            loo[i] = (vv[keep] - cross_fit(zz[keep], vv[keep], folds[keep])).mean(axis=0)
        se_j = np.sqrt((R - 1) / R * np.sum((loo - loo.mean(axis=0)) ** 2, axis=0))
        plain = vv.mean(axis=0), vv.std(axis=0, ddof=1) / np.sqrt(R)
        o = vv - zz @ oracle_beta
        oracle = o.mean(axis=0), o.std(axis=0, ddof=1) / np.sqrt(R)
        for key, (m, half) in {
            "plain": (plain[0], t1 * plain[1]),
            "oracle": (oracle[0], t1 * oracle[1]),
            "A": (theta, t1 * se),
            "B": (theta, tq * se),
            "J": (theta, t1 * se_j),
            "JB": (theta, tq * se_j),
        }.items():
            out[key].append((np.abs(m - truth) <= half, 2 * half))
        est.append(theta)
    est = np.array(est)
    summary = {}
    for key, rows in out.items():
        hits = np.array([r[0] for r in rows])
        widths = np.array([r[1] for r in rows])
        summary[key] = (hits.mean(axis=0), np.median(widths, axis=0))
    bias_z = (est.mean(axis=0) - truth) / (est.std(axis=0) / np.sqrt(G))
    return R, G, summary, bias_z


def main():
    names = sys.argv[1:] or ["gamma", "gauss2", "gauss5", "beta"]
    # The experiment's cross_fit is the package's on its default folds.
    rng = np.random.default_rng(0)
    z, y = rng.standard_normal((16, 2)), rng.standard_normal((16, 2))
    assert np.array_equal(cross_fit(z, y, np.arange(16) % _FOLDS), _cross_fit(z, y)[0])
    for name in names:
        t0 = time.time()
        z, values, truth = pool(name)
        truth = np.array(truth)
        design = np.column_stack([np.ones(len(z)), z])
        oracle_beta = np.linalg.lstsq(design, values, rcond=None)[0][1:]
        ratio = values.var(axis=0) / (values - z @ oracle_beta).var(axis=0)
        print(
            f"{name}: {len(values)} replicates in {time.time() - t0:.0f} s; q = {z.shape[1]}; "
            f"oracle variance ratio {np.round(ratio, 1)}",
            flush=True,
        )
        sizes = (20, 24, 32, 64) if name == "gauss5" else (12, 16, 24, 32, 64)
        with ProcessPoolExecutor(4) as executor:
            results = executor.map(cell, [(z, values, truth, R, oracle_beta) for R in sizes])
            for R, G, summary, bias_z in results:
                for j in range(len(truth)):
                    plain_width = summary["plain"][1][j]
                    parts = []
                    for key, (cover, width) in summary.items():
                        parts.append(f"{key} {cover[j]:.3f}/{width[j] / plain_width:.2f}")
                    print(
                        f"  h{j} R={R:2d} G={G}: "
                        + "  ".join(parts)
                        + f"  bias z {bias_z[j]:+.2f}",
                        flush=True,
                    )
        print(f"  ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
