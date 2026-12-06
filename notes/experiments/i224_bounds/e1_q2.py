"""Q2 of experiment e1 (issue #224): the control variates' boundary bias, x scale against u scale.

Question. With the procedure of DECISIONS row 300 (4-fold cross-fit, least squares on
the constant and linear Stein fields, kept only when the exact leave-one-out error beats
the plain mean's), is the control-variate estimate biased when its fields are those of
the untransformed density on x, and unbiased, with intervals that cover like the plain
estimator's, when they are those of the pulled-back density on u? Falsification (fixed
in advance): the u-scale estimate FAILS if its pooled |z| > 3 on any of Exp(1),
Gamma(1.5), Beta(2, 5), or if the coverage of its nominal 95% intervals at R = 128 is
more than 0.03 + 2 MCSE below the plain estimator's.

Design. Per target, RandomWalk through Pullback with the log / logit BoxWarp (MALA
was dropped: through the log transform its pairs on Exp(1) and Gamma(1.5) censor, see
e1_main; the features depend on the target, not on the kernel), tuned by CoupledSampler with seed 20261101, k, m, lag by the
package's rule), 5 runs (seeds 20261201 to 20261205) of BLOCKS * 128 replicates, cut
into independent blocks of R = 128 consecutive replicates. In each block: the plain
estimate (mean and t interval of the 128 replicates), the x-scale and u-scale control
variates (cross-fitted replicates, mean and t interval with 127 degrees of freedom, as
Estimate.interval computes). Per arm: the pooled mean over blocks, its z against the
exact value with the standard error from the spread of block estimates, the coverage
with its MCSE, the variance ratio var(plain)/var(arm) over blocks, and that ratio at
equal cost, counting one gradient per unique atom for the features (RandomWalk's run
evaluates no gradient).

Result. PASSES. The u-scale estimate has pooled |z| <= 1.41 on every non-exact cell (6),
and its coverage is at most 0.027 below the plain estimator's (Exp(1), P(x > 3): 0.923
against 0.950, MCSE 0.015; threshold 0.03 + 2 MCSE). E x is an exact control variate on
the u scale for all three targets. On the x scale, Exp(1) is biased (E x: 0.5 against 1;
E x^2: z = -929; P(x > 3): z = -306; coverage 0), while Gamma(1.5) and Beta(2, 5), whose
densities vanish at the bound, are unbiased but cover 0.903 and 0.880 on E x^2. Variance
reduction at equal cost on the u scale: E x^2 7.9 / 10.9 / 116, tail 1.50 / 1.66 / 1.51.

An exact control variate (h in the span of the features, so every block gives one value)
is printed as such; its z and coverage are not defined and it is left out of the test.

Run: PYTHONPATH=src:<this folder> python e1_q2.py > e1_q2.out
"""

from __future__ import annotations

import os
import sys
from multiprocessing import Pool

import numpy as np
from common import (
    EVAL_SEEDS,
    TUNE_SEEDS,
    BoxWarp,
    Counted,
    build_cases,
    cross_fit,
    initial_for,
    per_replicate_features,
)
from scipy import stats

from telescopic import CoupledSampler
from telescopic.sampler import KERNELS
from telescopic.warps import Pullback

RB = 128
BLOCKS = int(os.environ.get("E1_BLOCKS", "60"))
CAP = 10_000
NAMES = ("exp1", "gamma1.5", "beta2,5")
TQ = stats.t.ppf(0.975, RB - 1)


def job(args):
    name, kn = args
    case = next(c for c in build_cases() if c.name == name)
    warp = BoxWarp(case.lower, case.upper)
    cnt = Counted(case)
    s = CoupledSampler(
        cnt.lp,
        initial_for(case),
        grad=cnt.gr,
        vectorize=True,
        kernel=Pullback(KERNELS[kn](), warp),
        rng=TUNE_SEEDS[0],
    )
    s.meeting_times(100, max_iter=CAP)
    st = s.plan()
    setup = sum(cnt.n_lp.values()) + sum(cnt.n_gr.values())
    blocks = []  # per block: (n_stats, 3 arms, [estimate, half-width])
    cost = []
    extra = []
    censored = 0
    meet = []
    for seed in EVAL_SEEDS:
        cnt.n_lp, cnt.n_gr = {}, {}
        run_s = CoupledSampler(
            cnt.lp,
            initial_for(case),
            grad=cnt.gr,
            vectorize=True,
            kernel=s.kernel,
            check_grad=False,
            rng=seed,
        )
        res = run_s.run(BLOCKS * RB, k=st.k, m=st.m, lag=st.lag, max_iter=st.m + CAP)
        censored += res.n_censored
        meet.append(np.asarray(res.meeting_times))
        h = np.column_stack([res.measure.per_replicate(f) for _, f, _ in case.stats])
        zx, zu, n_unique = per_replicate_features(res.measure, case, warp)
        n_ev = sum(cnt.n_lp.values()) + sum(cnt.n_gr.values())
        nb = len(h) // RB
        for b in range(nb):
            sl = slice(b * RB, (b + 1) * RB)
            out = np.zeros((h.shape[1], 3, 2))
            for j in range(h.shape[1]):
                for a, adj in enumerate(
                    (h[sl, j], cross_fit(h[sl, j], zx[sl]), cross_fit(h[sl, j], zu[sl]))
                ):
                    out[j, a] = adj.mean(), TQ * adj.std(ddof=1) / np.sqrt(RB)
            blocks.append(out)
            cost.append(n_ev / len(h) * RB)
            extra.append(n_unique / len(h) * RB)
    meet = np.concatenate(meet)
    return (
        name,
        kn,
        {
            "blocks": np.array(blocks),
            "cost": np.array(cost),
            "extra": np.array(extra),
            "setup": setup,
            "settings": (st.k, st.m, st.lag),
            "censored": censored,
            "meet_q": np.quantile(meet, [0.5, 0.9, 0.99, 1.0], method="inverted_cdf"),
        },
    )


def main():
    jobs = [(n, "rwmh") for n in NAMES]
    with Pool(int(os.environ.get("E1_WORKERS", "3"))) as pool:
        results = pool.map(job, jobs)
    cases = {c.name: c for c in build_cases()}
    print(
        f"R = {RB} per block; blocks per run {BLOCKS}; runs {len(EVAL_SEEDS)}; "
        f"tuning seed {TUNE_SEEDS[0]}; evaluation seeds {EVAL_SEEDS}"
    )
    print(
        "columns: arm, pooled mean, its MCSE, z, coverage (MCSE), misses low/high, "
        "var(plain)/var(arm), the same at equal cost"
    )
    for name, kn, d in results:
        bl = d["blocks"]
        n = len(bl)
        print()
        print(
            f"{name} / {kn}: k, m, lag = {d['settings']}, setup evaluations {d['setup']}, "
            f"blocks {n}, censored pairs {d['censored']}, meeting-time quantiles "
            f"(50, 90, 99, 100%) {d['meet_q'].tolist()}, mean run cost per block "
            f"{d['cost'].mean():.0f}, unique atoms per block {d['extra'].mean():.0f}"
        )
        for j, (label, _, truth) in enumerate(cases[name].stats):
            v_plain = np.var(bl[:, j, 0, 0], ddof=1)
            for a, arm in enumerate(("plain", "cv-x", "cv-u")):
                est, hw = bl[:, j, a, 0], bl[:, j, a, 1]
                se = est.std(ddof=1) / np.sqrt(n)
                if se < 1e-12 * (1 + abs(truth)):
                    # h lies in the span of the features: an exact control variate.
                    print(
                        f"  {label:8s} {arm:6s} {est.mean():10.5f}   exact control variate "
                        f"(block sd < 1e-12); error {est.mean() - truth:+.3g}"
                    )
                    continue
                z = (est.mean() - truth) / se
                lo = np.mean(truth < est - hw)
                hi = np.mean(truth > est + hw)
                cov = 1 - lo - hi
                mc = np.sqrt(cov * (1 - cov) / n)
                vr = v_plain / np.var(est, ddof=1)
                c0 = d["cost"].mean()
                vr_cost = vr * c0 / (c0 + (d["extra"].mean() if a else 0))
                print(
                    f"  {label:8s} {arm:6s} {est.mean():10.5f} {se:9.5f} {z:8.2f} "
                    f"{cov:6.3f} ({mc:.3f}) {lo:5.3f}/{hi:5.3f} {vr:8.2f} {vr_cost:8.2f}"
                )
    print("done", file=sys.stderr)


if __name__ == "__main__":
    main()
