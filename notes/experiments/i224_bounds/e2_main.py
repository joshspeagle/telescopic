"""C1, C3 and the C4 rerun of experiment e2 (issue #224): the softplus/logit box transform against the package as it is.

Question. Declared per-coordinate bounds become x = T(u): identity with no bound,
x = lower + softplus(u) (or upper - softplus(u)) with one, a scaled logit with two, the
log-Jacobian included; every kernel runs on the pulled-back density through
telescopic.warps.Pullback. Is it unbiased (C1) and no less efficient than the package as
it is (C3), for RandomWalk, MALA and HMC as CoupledSampler tunes them?

Design (fixed before the run). Nine targets with exact expectations: the seven of e1
(common.build_cases), x = 2 - Gamma(1.5) (bounded above only) and an 8-dimensional
product of free, lower-only, upper-only and two-bound coordinates (e2_common). Arms:
  base  the package today: log density -inf outside the support, gradient 0 there;
  box   Pullback(kernel, BoxWarp(lower, upper, one_bound="softplus"));
  cap   (C4 tuning fix, MALA only, every target) the box arm with the package's tuning
        followed by the step cap of e2_common.CappedPullback (seed of the cap's initial
        draws: the tuning seed);
  gbox  (C4 transform variant, MALA only, the truncated normal and product3)
        Pullback(MALA(), GaussSoftplusBoxWarp(lower, upper)): x = lower + g(u),
        g(u) = u Phi(u) + phi(u), for one bound; the scaled logit for two.
The cap and gbox arms were added after e2_c4_diag.py had run, before this script ran.
Initial distribution of every arm: x = T_log(u), u ~ N(0, I) (common.initial_for).
Per (target, kernel, arm) and tuning seed t in 20261103, 20261104, 20261105:
CoupledSampler(..., rng=t), tune(), 100 lag-1 pilot pairs with max_iter 10,000, plan()
(k, m, lag by the package's rule; where it refuses, k = largest finite pilot meeting
time - 1, m = 10 k, lag = k, recorded as a refusal, as e1 did); then for each
evaluation seed s in 20261211..20261215 a run of R = 100 replicates with that frozen
kernel and settings, rng = SeedSequence(s, spawn_key=(i,)) for the i-th tuning seed,
max_iter = m + 10,000. So 15 runs and 1,500 replicates per configuration. Every
log-density and gradient row is counted by phase (setup = gradient check, tuning and
pilot; run). A configuration stops at 600 s and keeps the runs finished by then.

Run: PYTHONPATH=src at 785f08f:<this folder> python e2_main.py > e2_main.out (writes
e2_main.npy; e2_analyze.py prints the tables).

Result (tables in e2_analyze.out). 81 configurations, 5,778 CPU seconds; 7 cut at
600 s (base HMC on Exp(1), Beta(0.5, 0.5), TN and product8 with 0 runs; hier2 base HMC 8,
box MALA 3, box HMC 2, cap MALA 13 runs of 15). See e2_analyze.py for C1 and C3.
"""

from __future__ import annotations

import os
import signal
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
from common import BoxWarp, Counted, initial_for
from e2_common import (
    EVAL_SEEDS,
    TUNE_SEEDS,
    CappedPullback,
    GaussSoftplusBoxWarp,
    build_cases_e2,
)

from telescopic import CoupledSampler
from telescopic.sampler import KERNELS
from telescopic.warps import Pullback

R = 100
CAP = 10_000
WORKERS = 3
LIMIT = 600
KERNEL_NAMES = ("rwmh", "mala", "hmc")


class _Timeout(BaseException):  # not caught by the handlers of errors below
    pass


def _alarm(signum, frame):
    raise _Timeout()


def configs():
    out = []
    for ci, case in enumerate(build_cases_e2()):
        for kn in KERNEL_NAMES:
            for arm in ("base", "box", "cap", "gbox"):
                if arm in ("cap", "gbox") and kn != "mala":
                    continue
                if arm == "gbox" and case.name not in ("truncnorm[1,inf)", "product3"):
                    continue
                out.append((ci, kn, arm))
    return out


def make_kernel(kn, arm, case):
    kernel = KERNELS[kn]()
    if arm in ("box", "cap"):
        return Pullback(kernel, BoxWarp(case.lower, case.upper, one_bound="softplus"))
    if arm == "gbox":
        return Pullback(kernel, GaussSoftplusBoxWarp(case.lower, case.upper))
    return kernel


def run_config(cfg):
    ci, kn, arm = cfg
    case = build_cases_e2()[ci]
    rec = {"runs": [], "setup": [], "errors": [], "warnings": [], "timed_out": False}
    t0 = time.time()
    c0 = time.process_time()
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(LIMIT)
    try:
        _tunings(case, kn, arm, rec)
    except _Timeout:
        rec["timed_out"] = True
    finally:
        signal.alarm(0)
    rec["seconds"] = time.time() - t0
    rec["cpu"] = time.process_time() - c0
    print(
        f"{case.name:18s} {kn:5s} {arm:5s} {rec['seconds']:7.1f} s, "
        f"{len(rec['runs'])} runs, {len(rec['errors'])} errors"
        f"{', timed out' if rec['timed_out'] else ''}",
        flush=True,
    )
    return cfg, rec


def _inner(kernel):
    k = kernel.kernel if isinstance(kernel, Pullback) else kernel
    step = getattr(k, "step_size", None)
    cov = getattr(k, "cov", None)
    return step, None if cov is None else np.diag(np.asarray(cov)).copy()


def _tunings(case, kn, arm, rec):
    for ti, tseed in enumerate(TUNE_SEEDS):
        cnt = Counted(case)
        try:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                s = CoupledSampler(
                    cnt.lp,
                    initial_for(case),
                    grad=cnt.gr,
                    vectorize=True,
                    kernel=make_kernel(kn, arm, case),
                    rng=tseed,
                )
                cap_info = None
                if arm == "cap":
                    cap = CappedPullback(s.kernel.warp, tseed)
                    _, cap_info = cap.tune_and_cap(s, cnt.lp, cnt.gr, initial_for(case))
                else:
                    s.tune()
                cnt.phase = "pilot"
                pilot = s.meeting_times(100, max_iter=CAP)
                refused = None
                try:
                    settings = s.plan()
                except ValueError as exc:
                    refused = str(exc).splitlines()[0][:160]
                    k = max(1, int(np.max(pilot[np.isfinite(pilot)])) - 1)
                    settings = s.plan(k=k, m=10 * k, lag=k)
            rec["warnings"] += [f"tune{ti}: {str(m.message)[:160]}" for m in w]
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            rec["errors"].append(f"tune{ti}: {type(exc).__name__}: {str(exc)[:300]}")
            continue
        step, cov_diag = _inner(s.kernel)
        rec["setup"].append(
            {
                "tune_seed": tseed,
                "kernel": repr(s.kernel)[:200],
                "step": step,
                "cov_diag": cov_diag,
                "k": settings.k,
                "m": settings.m,
                "lag": settings.lag,
                "pilot": pilot,
                "refused": refused,
                "cap": cap_info,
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
            rec["runs"].append(
                {
                    "tune": ti,
                    "seed": eseed,
                    "h": h,
                    "meeting": np.asarray(res.meeting_times),
                    "n_censored": res.n_censored,
                    "n_lp": cnt.n_lp.get("run", 0),
                    "n_gr": cnt.n_gr.get("run", 0),
                    "n_neginf": cnt.n_neginf.get("run", 0),
                    "n_on_bound": cnt.n_on_bound.get("run", 0),
                }
            )


def main():
    out = {}
    if os.path.exists("e2_main.npy"):  # resume after an interruption of the machine
        out = dict(np.load("e2_main.npy", allow_pickle=True)[0])
    cfgs = [c for c in configs() if c not in out]
    # The hierarchy and the 8-d product last, so that a cut of the budget falls on them.
    cfgs.sort(key=lambda c: (c[0] in (6, 8), c[1] == "rwmh"))
    with Pool(WORKERS) as pool:
        for cfg, rec in pool.imap_unordered(run_config, cfgs):
            out[cfg] = rec
            np.save("e2_main.npy", np.array([out], dtype=object), allow_pickle=True)
    print("done", file=sys.stderr)


if __name__ == "__main__":
    main()
