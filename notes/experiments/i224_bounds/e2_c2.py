"""C2 of experiment e2 (issue #224): control variates on the unbounded scale u, for RandomWalk, MALA and HMC.

Question. With the procedure of DECISIONS row 300 as e1 used it (4-fold cross-fit by
replicate index mod 4, least squares on the constant and linear diagonal Stein fields, a
fit kept only when its exact leave-one-out error beats the plain mean's), are the
control-variate estimates built on the u scale of the softplus/logit box warp, the scale
the kernel runs on, unbiased, with intervals that cover like the plain estimator's?

Falsification (fixed and posted before the run): C2 FAILS if, for any kernel and cell
(target and statistic), the u-scale estimate has pooled |z| > 3, or the coverage of its
nominal 95% intervals at R = 128 is more than 0.03 + 2 MCSE below the plain estimator's
(MCSE: sqrt(c (1 - c) / n_blocks) of the u-scale coverage c, as e1_q2 used). A cell where
h lies in the span of the features (an exact control variate, block sd < 1e-12) has no
z or coverage and is left out of the test, as in e1_q2.

Design. Targets Exp(1), Gamma(1.5), Beta(2, 5) and x = 2 - Gamma(1.5); kernels
RandomWalk, MALA, HMC through Pullback(kernel, BoxWarp(lower, upper,
one_bound="softplus")), tuned by CoupledSampler with seed 20261103 (100 pilot pairs,
max_iter 10,000; k, m, lag by plan(), a refusal handled as in e2_main.py); then 5 runs
(seeds 20261211 to 20261215) of 40 * 128 replicates, cut into 200 independent blocks of
R = 128 consecutive replicates. In each block: the plain estimate (mean and t interval
of the 128 replicates), the x-scale and the u-scale control variates (cross-fitted
replicates, mean and t interval with 127 degrees of freedom). Per arm: pooled mean over
blocks, its z against the exact value with the standard error from the spread of the
block estimates, coverage with its MCSE, var(plain)/var(arm) over blocks, and that ratio
at equal cost counting one gradient per unique atom for the features. A job stops at
600 s and keeps its finished runs.

Run: PYTHONPATH=src at 785f08f:<this folder> python e2_c2.py > e2_c2.out

Result. PASSES: 33 tested cells, max |z| of the u-scale estimate 1.99 (upper / MALA /
E x^2), largest coverage shortfall against plain 0.030 (gamma1.5 / HMC / P x > 4: 0.890
against 0.920, threshold 0.074). The x-scale control variates are biased on Exp(1) for
every kernel (E x^2 z = -114 to -2198). 620 CPU seconds.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import signal
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
from common import BoxWarp, Counted, cross_fit, initial_for, per_replicate_features
from e2_common import EVAL_SEEDS, build_cases_e2
from scipy import stats

from telescopic import CoupledSampler
from telescopic.sampler import KERNELS
from telescopic.warps import Pullback

RB = 128
BLOCKS = 40  # per run; 5 runs give 200 blocks
CAP = 10_000
LIMIT = 600
TUNE_SEED = 20261103
NAMES = ("exp1", "gamma1.5", "beta2,5", "upper2-gamma1.5")
KN = ("rwmh", "mala", "hmc")
TQ = stats.t.ppf(0.975, RB - 1)


class _Timeout(BaseException):
    pass


def _alarm(signum, frame):
    raise _Timeout()


def job(args):
    name, kn = args
    case = next(c for c in build_cases_e2() if c.name == name)
    warp = BoxWarp(case.lower, case.upper, one_bound="softplus")
    out = {"blocks": [], "cost": [], "extra": [], "censored": 0, "meet": [], "timed_out": False}
    t0 = time.time()
    c0 = time.process_time()
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(LIMIT)
    try:
        _job(case, kn, warp, out)
    except _Timeout:
        out["timed_out"] = True
    finally:
        signal.alarm(0)
    out["seconds"] = time.time() - t0
    out["cpu"] = time.process_time() - c0
    print(
        f"{name} {kn}: {out['seconds']:.1f} s, {len(out['blocks'])} blocks",
        file=sys.stderr,
        flush=True,
    )
    return name, kn, out


def _job(case, kn, warp, out):
    cnt = Counted(case)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = CoupledSampler(
            cnt.lp,
            initial_for(case),
            grad=cnt.gr,
            vectorize=True,
            kernel=Pullback(KERNELS[kn](), warp),
            rng=TUNE_SEED,
        )
        s.tune()
        pilot = s.meeting_times(100, max_iter=CAP)
        try:
            st = s.plan()
            out["refused"] = None
        except ValueError as exc:
            out["refused"] = str(exc).splitlines()[0][:160]
            k = max(1, int(np.max(pilot[np.isfinite(pilot)])) - 1)
            st = s.plan(k=k, m=10 * k, lag=k)
    out["setup"] = sum(cnt.n_lp.values()) + sum(cnt.n_gr.values())
    out["settings"] = (st.k, st.m, st.lag)
    for seed in EVAL_SEEDS:
        cnt.n_lp, cnt.n_gr = {}, {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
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
        out["censored"] += res.n_censored
        out["meet"].append(np.asarray(res.meeting_times))
        h = np.column_stack([res.measure.per_replicate(f) for _, f, _ in case.stats])
        zx, zu, n_unique = per_replicate_features(res.measure, case, warp)
        n_ev = sum(cnt.n_lp.values()) + sum(cnt.n_gr.values())
        for b in range(len(h) // RB):
            sl = slice(b * RB, (b + 1) * RB)
            blk = np.zeros((h.shape[1], 3, 2))
            for j in range(h.shape[1]):
                for a, adj in enumerate(
                    (h[sl, j], cross_fit(h[sl, j], zx[sl]), cross_fit(h[sl, j], zu[sl]))
                ):
                    blk[j, a] = adj.mean(), TQ * adj.std(ddof=1) / np.sqrt(RB)
            out["blocks"].append(blk)
            out["cost"].append(n_ev / len(h) * RB)
            out["extra"].append(n_unique / len(h) * RB)


def main():
    jobs = [(n, kn) for kn in KN for n in NAMES]
    with Pool(3) as pool:
        results = pool.map(job, jobs, chunksize=1)
    cases = {c.name: c for c in build_cases_e2()}
    print(
        f"R = {RB} per block; blocks per run {BLOCKS}; runs {len(EVAL_SEEDS)}; tuning seed "
        f"{TUNE_SEED}; evaluation seeds {EVAL_SEEDS}; numpy {np.__version__}"
    )
    print(
        "columns: arm, pooled mean, its MCSE, z, coverage (MCSE), misses low/high, "
        "var(plain)/var(arm), the same at equal cost"
    )
    fails = []
    tested = 0
    cpu = 0.0
    for name, kn, d in results:
        cpu += d["cpu"]
        bl = np.array(d["blocks"])
        n = len(bl)
        meet = np.concatenate(d["meet"]) if d["meet"] else np.array([np.nan])
        print()
        print(
            f"{name} / {kn}: k, m, lag = {d.get('settings')}, refusal: {d.get('refused')}, "
            f"setup evaluations {d.get('setup')}, blocks {n}, censored pairs {d['censored']}, "
            f"timed out {d['timed_out']} ({d['seconds']:.0f} s), meeting-time quantiles "
            f"(50, 90, 99, 100%) {np.quantile(meet, [0.5, 0.9, 0.99, 1.0], method='inverted_cdf').tolist()}, "
            f"mean run cost per block {np.mean(d['cost']):.0f}, unique atoms per block {np.mean(d['extra']):.0f}"
        )
        if n < 2:
            continue
        for j, (label, _, truth) in enumerate(cases[name].stats):
            v_plain = np.var(bl[:, j, 0, 0], ddof=1)
            covs = {}
            for a, arm in enumerate(("plain", "cv-x", "cv-u")):
                est, hw = bl[:, j, a, 0], bl[:, j, a, 1]
                se = est.std(ddof=1) / np.sqrt(n)
                if se < 1e-12 * (1 + abs(truth)):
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
                covs[arm] = (cov, mc, z)
                vr = v_plain / np.var(est, ddof=1)
                c0 = np.mean(d["cost"])
                vr_cost = vr * c0 / (c0 + (np.mean(d["extra"]) if a else 0))
                print(
                    f"  {label:8s} {arm:6s} {est.mean():10.5f} {se:9.5f} {z:8.2f} "
                    f"{cov:6.3f} ({mc:.3f}) {lo:5.3f}/{hi:5.3f} {vr:8.2f} {vr_cost:8.2f}"
                )
            if "cv-u" in covs:
                tested += 1
                cu, mcu, zu = covs["cv-u"]
                cp = covs["plain"][0]
                if abs(zu) > 3:
                    fails.append(f"{name}/{kn}/{label}: |z| = {abs(zu):.2f}")
                if cu < cp - (0.03 + 2 * mcu):
                    fails.append(
                        f"{name}/{kn}/{label}: coverage {cu:.3f} vs plain {cp:.3f} (MCSE {mcu:.3f})"
                    )
    print()
    print(
        f"C2: {tested} tested cells (exact control variates excluded); failures: {fails or 'none'}"
    )
    print(f"C2 verdict: {'FAILS' if fails else 'passes'}")
    print(f"CPU seconds of the jobs (process time of each job, summed): {cpu:.0f}")
    print("done", file=sys.stderr)


if __name__ == "__main__":
    main()
