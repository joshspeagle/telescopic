"""Experiment e5: from which R the jackknife interval of the control variates covers (#213).

Question. In e4 the jackknife interval (t_{R-1} times the leave-one-out jackknife
standard error of the cross-fitted estimate, each leave-one-out estimate refitted with
the package's checks) never undercovered, but overcovered where
the number of control variates q = 2d was large against R, and passed every cell from
R = 64 with q <= 10. Hypothesis, read from e4's cells: J passes e4's test D1 whenever
R >= max(64, 8q). Does it hold on fresh seeds, and for q = 20 and 40?

The exact jackknife refits 4 least-squares problems per replicate left out, too slow at
q = 40 (about 15 s per group of 320) and in the package. J here is its closed form: the
leave-one-out coefficients of each training fold from the full fit's by the rank-one
identity b_(-i) = b - (D^T D)^+ d_i r_i / (1 - h_ii), with the package's decisions (the
fold check and the guard) kept from the full fit rather than retaken. Jx, the exact
jackknife of e4, is computed where it is cheap (gamma, gauss5) to check J against it.

Design (fixed before the run, at the commit that adds this file). Targets, each a pool of
independent replicates from one run, seeds 20261501 to 20261505:
  gamma   Gamma(1.5) through x = e^u, RandomWalk (e4's), q = 2; h = x^2, log x;
  gauss5  e4's N(0, 0.5^|i-j|), d = 5, MALA, q = 10; h = x0^2, x0 x4;
  gauss10 N(0, 0.5^|i-j|), d = 10, MALA, q = 20; h = x0^2, x0 x9;
  gauss20 N(0, 0.5^|i-j|), d = 20, MALA, q = 40; h = x0^2, x0 x19;
  gammas10 ten independent Gamma(1.5) through x = e^u, RandomWalk, q = 20; h = x0^2, log x0.
R: gamma 16, 64; gauss5 48, 80; gauss10 96, 160; gauss20 192, 320; gammas10 96, 160:
for each target one R inside the hypothesis (R >= max(64, 8q)) and one outside it
except gamma, whose 16 and 64 are both inside. At most 1,000 groups per cell (Monte
Carlo SE of a coverage of 0.95: 0.007); 95% intervals.

Tests (fixed before the run):
  E0. Where both are computed, the coverages of J and Jx differ by at most 0.01. If E0
      fails, E1 is judged on Jx where available and the closed form is not adopted.
  E1. In every cell with R >= max(64, 8q), J's coverage lies in [min(0.94, plain - 0.01),
      0.97] (e4's D1). The hypothesis stands if E1 holds in every such cell.
  E2 (report). The cells outside the hypothesis: J's coverage and width over plain's.
  E3 (report). J's median width over plain's in the cells of E1, against the oracle's.
  E4 (sanity). |bias z| <= 3.5 for the cross-fitted estimate in every cell.

Run: PYTHONPATH=src:notes/experiments/i213_coverage python notes/experiments/i213_coverage/e5_threshold.py > notes/experiments/i213_coverage/e5_threshold.out

Departures from the design: the run ran out of memory at gauss20, after gamma, gauss5 and
gauss10; gauss20 and gammas10 were rerun (`... e5_threshold.py gauss20 gammas10` with
E5_GROUPS=300, at 8def97b) with 300 groups per cell (Monte Carlo SE 0.013) and pools
built from runs of 16,000 replicates, seeded SeedSequence([seed, chunk]), so that a
group can hold replicates of two runs, each unbiased and independent.

Result (e5_threshold.out). E0 holds: J and Jx differ by at most 0.006 where both ran.
E1 holds in 11 of the 12 cells inside the hypothesis and fails in one by overcovering:
gauss5, x0^2, R = 80, 0.978. So the hypothesis is refuted as stated. In every cell of e4
and e5, J covers at least min(0.94, plain - 0.01): it never undercovered, whereas A
covers 0.910 on gauss20 at R = 320 and 0.930 on gammas10 at R = 160. J's width over
plain's in the cells of E1: 0.09 to 1.00, against the oracle's 0.08 to 1.00. E4 holds
(|bias z| <= 2.25).
"""

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import e4_interval
import numpy as np
from common import LogWarp
from e4_interval import cross_fit, gaussian, h_gamma
from scipy import stats

from telescopic import Target, sample
from telescopic.control_variates import _FALSE_ALARM, _FOLDS, _stein_terms
from telescopic.kernels import MALA, RandomWalk
from telescopic.warps import Pullback

e4_interval.GROUPS = int(os.environ.get("E5_GROUPS", "1000"))  # fewer only for a smoke test


def gammas_log_prob(x):
    with np.errstate(divide="ignore", invalid="ignore"):
        lp = np.sum(0.5 * np.log(x) - x, axis=1)
    return np.where(np.all(x > 0, axis=1), lp, -np.inf)


def gammas_grad(x):
    return 0.5 / x - 1.0


def h_first_and_last(x):
    return np.column_stack([x[:, 0] ** 2, x[:, 0] * x[:, -1]])


def h_gammas(x):
    return np.column_stack([x[:, 0] ** 2, np.log(x[:, 0])])


def make_pool(name, n):
    seeds = {"gamma": 20261501, "gauss5": 20261502, "gauss10": 20261503}
    seeds |= {"gauss20": 20261504, "gammas10": 20261505}
    if name.startswith("gauss"):
        d = int(name[5:])
        cov = 0.5 ** np.abs(np.subtract.outer(np.arange(d), np.arange(d)))
        log_prob, grad = gaussian(cov)
        kernel, h = MALA(), h_first_and_last
        truth = [1.0, 0.5 ** (d - 1)]

        def init(g):
            return 3 * g.normal(size=d)
    else:
        d = 1 if name == "gamma" else 10
        log_prob, grad = gammas_log_prob, gammas_grad
        kernel = Pullback(RandomWalk(), LogWarp(d))
        h = h_gamma if name == "gamma" else h_gammas
        truth = [3.75, stats.gamma(1.5).expect(np.log)]

        def init(g):
            return np.exp(g.normal(size=d))

    # In chunks of 16,000 replicates, keeping only z and h: a whole run of gauss20 does
    # not fit in memory.
    target = Target(log_prob, grad, vectorize=True)
    zs, values = [], []
    for chunk in range(-(-n // 16_000)):
        result = sample(
            log_prob,
            init,
            grad=grad,
            kernel=kernel,
            n_replicates=min(16_000, n - 16_000 * chunk),
            vectorize=True,
            rng=np.random.SeedSequence([seeds[name], chunk]),
            progress=False,
        )
        warp = result.kernel.warp if isinstance(result.kernel, Pullback) else None
        zs.append(_stein_terms(result, target, warp))
        values.append(result.measure.per_replicate(h))
        del result
    return np.vstack(zs), np.vstack(values), truth


def jackknife(z, y, folds):
    # (adjusted replicates, leave-one-out estimates (R, p)) in closed form, the package's
    # decisions kept from the full fit.
    R, p = y.shape
    correction = np.zeros_like(y)
    # sums[i] is the change of the adjusted total when replicate i is left out
    removed = np.zeros((R, p))
    for fold in range(_FOLDS):
        train, test = folds != fold, folds == fold
        n = int(train.sum())
        zt, yt = z[train], y[train]
        error = zt.std(axis=0, ddof=1) / np.sqrt(n)
        limit = stats.t.ppf(1 - _FALSE_ALARM / (2 * _FOLDS * z.shape[1]), n - 1)
        if np.any(np.abs(zt.mean(axis=0)) > limit * error):
            continue
        design = np.column_stack([np.ones(n), zt])
        inverse = np.linalg.pinv(design)
        leverage = np.einsum("ij,ji->i", design, inverse)
        if np.max(leverage) > 1 - 1e-8:
            continue
        coefficients = inverse @ yt
        residual = yt - design @ coefficients
        loo = np.mean((residual / (1 - leverage)[:, None]) ** 2, axis=0)
        kept = loo < np.var(yt, axis=0) * (n / (n - 1)) ** 2
        beta = np.where(kept, coefficients[1:], 0.0)
        correction[test] = z[test] @ beta
        zsum = z[test].sum(axis=0)
        # change of beta when training row k is left out: -inverse[1:, k] r_k / (1 - h_k)
        delta = -inverse[1:].T[:, :, None] * (residual / (1 - leverage)[:, None])[:, None, :]
        delta = np.where(kept, delta, 0.0)
        # the fold's correction total changes by zsum @ delta when row k leaves training
        removed[train] -= np.einsum("q,kqp->kp", zsum, delta)
    adjusted = y - correction
    total = adjusted.sum(axis=0)
    # leaving out i: drop its own adjusted value, and the other folds' weights move
    loo_estimates = (total - adjusted + removed) / (R - 1)
    return adjusted, loo_estimates


def cell(args):
    z, values, truth, R, oracle_beta, exact = args
    G = min(e4_interval.GROUPS, len(values) // R)
    folds = np.arange(R) % _FOLDS
    t1 = stats.t.ppf(0.975, R - 1)
    out = {k: [] for k in ("plain", "oracle", "A", "J", "Jx")}
    est = []
    for g in range(G):
        rows = slice(g * R, (g + 1) * R)
        zz, vv = z[rows], values[rows]
        adjusted, loo = jackknife(zz, vv, folds)
        theta = adjusted.mean(axis=0)
        se = adjusted.std(axis=0, ddof=1) / np.sqrt(R)
        se_j = np.sqrt((R - 1) / R * np.sum((loo - loo.mean(axis=0)) ** 2, axis=0))
        o = vv - zz @ oracle_beta
        arms = {
            "plain": (vv.mean(axis=0), t1 * vv.std(axis=0, ddof=1) / np.sqrt(R)),
            "oracle": (o.mean(axis=0), t1 * o.std(axis=0, ddof=1) / np.sqrt(R)),
            "A": (theta, t1 * se),
            "J": (theta, t1 * se_j),
        }
        if exact:
            loo_x = np.empty_like(loo)
            for i in range(R):
                keep = np.arange(R) != i
                loo_x[i] = (vv[keep] - cross_fit(zz[keep], vv[keep], folds[keep])).mean(axis=0)
            se_x = np.sqrt((R - 1) / R * np.sum((loo_x - loo_x.mean(axis=0)) ** 2, axis=0))
            arms["Jx"] = (theta, t1 * se_x)
        for key, (m, half) in arms.items():
            out[key].append((np.abs(m - truth) <= half, 2 * half))
        est.append(theta)
    est = np.array(est)
    summary = {}
    for key, rows in out.items():
        if rows:
            summary[key] = (
                np.mean([r[0] for r in rows], axis=0),
                np.median([r[1] for r in rows], axis=0),
            )
    bias_z = (est.mean(axis=0) - truth) / (est.std(axis=0) / np.sqrt(G))
    return R, G, summary, bias_z


SIZES = {
    "gamma": (16, 64),
    "gauss5": (48, 80),
    "gauss10": (96, 160),
    "gauss20": (192, 320),
    "gammas10": (96, 160),
}


def main():
    names = sys.argv[1:] or list(SIZES)
    for name in names:
        sizes = SIZES[name]
        t0 = time.time()
        z, values, truth = make_pool(name, e4_interval.GROUPS * max(sizes))
        truth = np.array(truth)
        q = z.shape[1]
        design = np.column_stack([np.ones(len(z)), z])
        oracle_beta = np.linalg.lstsq(design, values, rcond=None)[0][1:]
        print(f"{name}: {len(values)} replicates in {time.time() - t0:.0f} s; q = {q}", flush=True)
        with ProcessPoolExecutor(2) as executor:
            exact = name in ("gamma", "gauss5")
            jobs = [(z, values, truth, R, oracle_beta, exact) for R in sizes]
            for R, G, summary, bias_z in executor.map(cell, jobs):
                inside = max(64, 8 * q) <= R
                for j in range(len(truth)):
                    plain_cover, plain_width = summary["plain"][0][j], summary["plain"][1][j]
                    j_cover, j_width = summary["J"][0][j], summary["J"][1][j]
                    passed = min(0.94, plain_cover - 0.01) <= j_cover <= 0.97
                    print(
                        f"  h{j} R={R:3d} G={G} {'inside ' if inside else 'outside'}: "
                        f"plain {plain_cover:.3f}  oracle {summary['oracle'][0][j]:.3f}/"
                        f"{summary['oracle'][1][j] / plain_width:.2f}  "
                        f"A {summary['A'][0][j]:.3f}/{summary['A'][1][j] / plain_width:.2f}  "
                        f"J {j_cover:.3f}/{j_width / plain_width:.2f} "
                        f"{'pass' if passed else 'FAIL'}"
                        + (f"  Jx {summary['Jx'][0][j]:.3f}" if "Jx" in summary else "")
                        + f"  bias z {bias_z[j]:+.2f}",
                        flush=True,
                    )
        print(f"  ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
