"""Q1, Q3, Q4 of experiment e1 (issue #224): the box transform against the package as it is.

Question. Declared bounds turn into a transform x = T(u) (log for one bound, scaled
logit for two) through which every kernel runs (Pullback with common.BoxWarp). Is it
correct for RandomWalk, MALA and HMC as the package tunes them (Q1), what does it cost
against the baseline with -inf outside the support (Q3), and how often does the baseline
see -inf in tuning, warmup or proposals, with what natural-scale control-variate bias
where it does not (Q4)?

Design. Seven targets with exact expectations (common.build_cases). Arms per kernel:
  base      the package today: log density -inf outside the support, gradient 0 there;
  log       Pullback(kernel, BoxWarp(lower, upper)): the ruling's transform;
  softplus  the same with x = lower + softplus(u) for one-bound coordinates (an extra
            arm, added after the log arm's MALA pilot on Exp(1) censored 2 of 100 pairs
            at 20,000 iterations; only for targets with a one-bound coordinate).
Initial distribution, the same for all arms: x = T_log(u), u ~ N(0, I) (common.initial_for).
Per (target, kernel, arm), for each tuning seed t in TUNE_SEEDS: CoupledSampler(...,
rng=t); 100 lag-1 pilot pairs with max_iter 10,000 (meeting_times), then plan() (k, m,
lag from the package's rule; where the rule refuses, k = largest finite pilot meeting
time - 1, recorded as a refusal); then for each evaluation seed s in EVAL_SEEDS a run of R
replicates with that frozen kernel and settings, rng = SeedSequence(s, spawn_key=(i,))
for the i-th tuning seed, max_iter = m + CAP. So 2 x 5 = 10 runs, 10 R replicates per
configuration. Every log-density and gradient row is counted by phase (setup = gradient
check, tuning and pilot; run), with the -inf values and the rows exactly on a bound.
Per replicate it stores h for each statistic, and the Stein features of the constant
and linear diagonal fields on the x scale and on the u scale of the log transform
(gradient evaluated once per unique atom, not counted in the run's cost).

Budget cut: the first pass (e1_main_part1.npy, 7 configurations) was stopped after
15 CPU minutes per worker on the hierarchy; the second pass keeps those and runs the rest
with a limit of LIMIT = 480 s per configuration, keeping the runs finished by then. The
second pass (e1_main_part2.npy) did not enforce the limit (the timeout was caught as
an error of a run) and was stopped after 20 minutes; the third keeps the configurations
of both and runs the rest.

Censoring biases the estimates: censored pairs are excluded from them and counted.

Result (tables in e1_analyze.out). Q1: the log arm FAILS the fixed test: 5 of 90
comparisons have |z| > 3.5, all in hier2 / MALA, where 65 of 300 pairs censored (the
baseline there censors 149 of 1000 and has |z| up to 19); the other 85 have |z| <= 2.71.
Q3: the log arm FAILS for MALA (Exp(1), Gamma(1.5), TN[1, inf) worse by 1,376 to 6,364
times) and for HMC (TN 81 times, hier2 682 times), from the doubly exponential right tail
of u = log(x - lower); it gains 1.1 to 8.3 times for RandomWalk on every target. The
softplus arm: 3 of 72 |z| > 3.5, all hier2 / MALA (75 of 600 pairs censored); Q3 passes for
every kernel (one target worse than 2 times each: TN / MALA, hier2 / HMC).
Q4: every baseline tuning and run that finished saw -inf (shares 0.06% to 66% of
evaluations).

The passes' logs are concatenated in e1_main.out.

Run: PYTHONPATH=src:<this folder> python e1_main.py > e1_main.out  (writes e1_main.npy;
e1_analyze.py reads it and prints the tables). The .npy files, about 10 MB, are not
committed; the run at 785f08f writes them again in about 4 CPU-hours.
"""

from __future__ import annotations

import os
import signal
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
from common import (
    EVAL_SEEDS,
    TUNE_SEEDS,
    BoxWarp,
    Counted,
    build_cases,
    initial_for,
    per_replicate_features,
)

from telescopic import CoupledSampler
from telescopic.sampler import KERNELS
from telescopic.warps import Pullback

R = int(os.environ.get("E1_R", "100"))
CAP = 10_000
WORKERS = int(os.environ.get("E1_WORKERS", "3"))
KERNEL_NAMES = ("rwmh", "mala", "hmc")
# A configuration stops at LIMIT seconds and keeps the runs finished by then (budget cut,
# applied after the first pass spent 15 CPU minutes per worker on the hierarchy).
LIMIT = int(os.environ.get("E1_LIMIT", "480"))


class _Timeout(BaseException):  # not caught by the handlers of errors below
    pass


def _alarm(signum, frame):
    raise _Timeout()


def configs():
    out = []
    for ci, case in enumerate(build_cases()):
        one_bound = np.any(np.isfinite(case.lower) ^ np.isfinite(case.upper))
        for kn in KERNEL_NAMES:
            for arm in ("base", "log", "softplus"):
                if arm == "softplus" and not one_bound:
                    continue
                out.append((ci, kn, arm))
    return out


def run_config(cfg):
    ci, kn, arm = cfg
    case = build_cases()[ci]
    log_warp = BoxWarp(case.lower, case.upper)
    rec = {"runs": [], "setup": [], "errors": [], "warnings": [], "timed_out": False}
    t0 = time.time()
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(LIMIT)
    try:
        _tunings(case, kn, arm, log_warp, rec)
    except _Timeout:
        rec["timed_out"] = True
    finally:
        signal.alarm(0)
    rec["seconds"] = time.time() - t0
    print(
        f"{case.name:18s} {kn:5s} {arm:8s} {rec['seconds']:7.1f} s, "
        f"{len(rec['runs'])} runs, {len(rec['errors'])} errors"
        f"{', timed out' if rec['timed_out'] else ''}",
        flush=True,
    )
    return cfg, rec


def _tunings(case, kn, arm, log_warp, rec):
    for ti, tseed in enumerate(TUNE_SEEDS):
        cnt = Counted(case)
        kernel = KERNELS[kn]()
        if arm != "base":
            kernel = Pullback(kernel, BoxWarp(case.lower, case.upper, one_bound=arm))
        try:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                s = CoupledSampler(
                    cnt.lp,
                    initial_for(case),
                    grad=cnt.gr,
                    vectorize=True,
                    kernel=kernel,
                    rng=tseed,
                )
                s.tune()
                cnt.phase = "pilot"
                pilot = s.meeting_times(100, max_iter=CAP)
                refused = None
                try:
                    settings = s.plan()
                except ValueError as exc:
                    # The package refuses to choose k; measure anyway with k from the
                    # largest finite pilot meeting time, lag = k, m = 10 k.
                    refused = str(exc).splitlines()[0][:160]
                    k = max(1, int(np.max(pilot[np.isfinite(pilot)])) - 1)
                    settings = s.plan(k=k, m=10 * k, lag=k)
            rec["warnings"] += [f"tune{ti}: {str(m.message)[:160]}" for m in w]
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            rec["errors"].append(f"tune{ti}: {type(exc).__name__}: {str(exc)[:300]}")
            continue
        rec["setup"].append(
            {
                "tune_seed": tseed,
                "kernel": repr(s.kernel),
                "k": settings.k,
                "m": settings.m,
                "lag": settings.lag,
                "pilot": pilot,
                "refused": refused,
                "n_lp": dict(cnt.n_lp),
                "n_gr": dict(cnt.n_gr),
                "n_neginf": dict(cnt.n_neginf),
                "n_on_bound": dict(cnt.n_on_bound),
            }
        )
        for eseed in EVAL_SEEDS:
            cnt.n_lp, cnt.n_gr, cnt.n_neginf, cnt.n_on_bound = {}, {}, {}, {}
            cnt.phase = "run"
            try:
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    run_s = CoupledSampler(
                        cnt.lp,
                        initial_for(case),
                        grad=cnt.gr,
                        vectorize=True,
                        kernel=s.kernel,
                        check_grad=False,
                        rng=np.random.SeedSequence(eseed, spawn_key=(ti,)),
                    )
                    res = run_s.run(
                        R, k=settings.k, m=settings.m, lag=settings.lag, max_iter=settings.m + CAP
                    )
                rec["warnings"] += [f"run{ti}/{eseed}: {str(m.message)[:160]}" for m in w]
            except (ValueError, RuntimeError, FloatingPointError) as exc:
                rec["errors"].append(f"run{ti}/{eseed}: {type(exc).__name__}: {str(exc)[:300]}")
                continue
            h = np.column_stack([res.measure.per_replicate(f) for _, f, _ in case.stats])
            zx, zu, n_unique = per_replicate_features(res.measure, case, log_warp)
            rec["runs"].append(
                {
                    "tune": ti,
                    "seed": eseed,
                    "h": h,
                    "zx": zx,
                    "zu": zu,
                    "n_unique": n_unique,
                    "meeting": np.asarray(res.meeting_times),
                    "costs": np.asarray(res.costs),
                    "n_censored": res.n_censored,
                    "n_lp": cnt.n_lp.get("run", 0),
                    "n_gr": cnt.n_gr.get("run", 0),
                    "n_neginf": cnt.n_neginf.get("run", 0),
                    "n_on_bound": cnt.n_on_bound.get("run", 0),
                }
            )


def main():
    out = {}
    for part in ("e1_main_part1.npy", "e1_main_part2.npy"):
        # Configurations finished before an earlier pass was stopped (see LIMIT).
        if os.path.exists(part):
            out |= dict(np.load(part, allow_pickle=True)[0])
    cfgs = [c for c in configs() if c not in out]
    # The hierarchy last, so that a cut of the budget falls on it.
    cfgs.sort(key=lambda c: (c[0] == 6, c[1] == "rwmh"))
    with Pool(WORKERS) as pool:
        for cfg, rec in pool.imap_unordered(run_config, cfgs):
            out[cfg] = rec
            np.save("e1_main.npy", np.array([out], dtype=object), allow_pickle=True)
    print("done", file=sys.stderr)


if __name__ == "__main__":
    main()
