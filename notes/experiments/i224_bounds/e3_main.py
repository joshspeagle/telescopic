"""Experiment e3 (issue #224): confirm or refute the MALA step cap of e2 on fresh seeds, with HMC and a wider start.

Question. Declared bounds run through Pullback(kernel, BoxWarp(lower, upper,
one_bound="softplus")). The candidate fix for MALA, designed after e2's diagnosis on a
tuning seed of e2, caps the step after the package's tuning:
eps <- min(eps, sqrt(c / max over 100 initial draws of lambda_max(C^T H C))), H the
Hessian of -log pi~ on u, C the Cholesky factor of the kernel's cov, c = 2. Does it hold
on fresh seeds (D1, D2), from a wider start (D3), and does it change HMC (D4)? What does
it cost against the box arm, and how does it depend on c (D5)?

Design (fixed before the run; the settings of e2_main.py otherwise). Nine targets: the
seven of e1, upper2-gamma1.5 and product8 (e2_common.build_cases_e2). Arms:
  base  the package as it is: kernel on x, log density -inf outside the support;
  box   Pullback(kernel, softplus BoxWarp), the package's tuning;
  cap   box, then e3_common.tune_and_cap (seed of its 100 draws: the tuning seed).
Kernels: MALA and HMC for all arms, RandomWalk for base and box. Initial distributions:
I1 x = T_log(u), I2 x = T_log(2u), u ~ N(0, I) (e3_common.initial_for).
Part "i1": every arm and kernel under I1, except base HMC on exp1, beta0.5,0.5,
truncnorm[1,inf) and product8 (cut: e2 got 0 runs of them in 600 s each, and base HMC
enters no test of e3), and the D5 sensitivity: cap MALA with c = 1 and c = 3 on exp1 and
truncnorm[1,inf). Part "i2": base and cap MALA under I2 on the nine targets.
Per configuration and tuning seed t in 20261301..20261303: CoupledSampler(..., rng=t),
tune() (and the cap), 100 lag-1 pilot pairs with max_iter 10,000, plan() (on refusal
k = largest finite pilot meeting time - 1, m = 10 k, lag = k, recorded); then for each
evaluation seed s in 20261311..20261315 a run of R = 100 with the frozen kernel,
rng = SeedSequence(s, spawn_key=(i,)) for the i-th tuning seed, max_iter = m + 10,000.
Log-density and gradient rows counted by phase. A configuration stops at 600 s and keeps
the runs finished by then. Three worker processes, one thread each.

Run: PYTHONPATH=src at 8e67b3b:<this folder> python e3_main.py i1 > e3_main_i1.out, then the
same with i2 (writes e3_main_i1.npy, e3_main_i2.npy; e3_analyze.py prints the tables).

Result (tables in e3_analyze.out). CPU seconds summed over configurations: I1 4,070
(64 configurations; hier2 box MALA, cap MALA and base HMC cut at 600 s with 10, 11 and
4 of 15 runs), I2 5,042 (18 configurations; base MALA cut at 600 s on gamma1.5,
beta0.5,0.5, beta2,5, product3, hier2 and product8, cap MALA on hier2 with 3 runs).
"""

from __future__ import annotations

import os
import signal
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
from common import BoxWarp, Counted
from e2_common import build_cases_e2
from e3_common import EVAL_SEEDS, TUNE_SEEDS, initial_for, tune_and_cap

from telescopic import CoupledSampler
from telescopic.sampler import KERNELS
from telescopic.warps import Pullback

R = 100
CAP = 10_000
WORKERS = 3
LIMIT = 600
BASE_HMC_CUT = ("exp1", "beta0.5,0.5", "truncnorm[1,inf)", "product8")


class _Timeout(BaseException):  # not caught by the handlers of errors below
    pass


def _alarm(signum, frame):
    raise _Timeout()


def configs(part):
    """(target index, kernel, arm, initial scale, cap constant) of a part."""
    cases = build_cases_e2()
    out = []
    if part == "i1":
        for ci, case in enumerate(cases):
            for kn in ("rwmh", "mala", "hmc"):
                for arm in ("base", "box", "cap"):
                    if arm == "cap" and kn == "rwmh":
                        continue
                    if arm == "base" and kn == "hmc" and case.name in BASE_HMC_CUT:
                        continue
                    out.append((ci, kn, arm, 1.0, 2.0 if arm == "cap" else None))
            if case.name in ("exp1", "truncnorm[1,inf)"):
                out += [(ci, "mala", "cap", 1.0, 1.0), (ci, "mala", "cap", 1.0, 3.0)]
    else:
        for ci in range(len(cases)):
            out += [(ci, "mala", "base", 2.0, None), (ci, "mala", "cap", 2.0, 2.0)]
    return out


def make_kernel(kn, arm, case):
    kernel = KERNELS[kn]()
    if arm in ("box", "cap"):
        return Pullback(kernel, BoxWarp(case.lower, case.upper, one_bound="softplus"))
    return kernel


def run_config(cfg):
    ci, kn, arm, scale, c = cfg
    case = build_cases_e2()[ci]
    rec = {"runs": [], "setup": [], "errors": [], "warnings": [], "timed_out": False}
    t0 = time.time()
    c0 = time.process_time()
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(LIMIT)
    try:
        _tunings(case, kn, arm, scale, c, rec)
    except _Timeout:
        rec["timed_out"] = True
    finally:
        signal.alarm(0)
    rec["seconds"] = time.time() - t0
    rec["cpu"] = time.process_time() - c0
    print(
        f"{case.name:18s} {kn:5s} {arm:4s} I{int(scale)} c={c} {rec['seconds']:7.1f} s "
        f"cpu {rec['cpu']:7.1f} s, {len(rec['runs'])} runs, {len(rec['errors'])} errors"
        f"{', timed out' if rec['timed_out'] else ''}",
        flush=True,
    )
    return cfg, rec


def _inner(kernel):
    k = kernel.kernel if isinstance(kernel, Pullback) else kernel
    step = getattr(k, "step_size", None)
    cov = getattr(k, "cov", None)
    return step, None if cov is None else np.diag(np.asarray(cov)).copy()


def _tunings(case, kn, arm, scale, c, rec):
    init = initial_for(case, scale)
    for ti, tseed in enumerate(TUNE_SEEDS):
        cnt = Counted(case)
        try:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                s = CoupledSampler(
                    cnt.lp,
                    init,
                    grad=cnt.gr,
                    vectorize=True,
                    kernel=make_kernel(kn, arm, case),
                    rng=tseed,
                )
                cap_info = None
                if arm == "cap":
                    cap_info = tune_and_cap(s, cnt.gr, init, tseed, c)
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
                        init,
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
                }
            )


def main():
    part = sys.argv[1]
    path = f"e3_main_{part}.npy"
    out = {}
    if os.path.exists(path):  # resume after an interruption of the machine
        out = dict(np.load(path, allow_pickle=True)[0])
    cfgs = [c for c in configs(part) if c not in out]
    # The hierarchy and the 8-d product last, so that a cut of the budget falls on them.
    cfgs.sort(key=lambda c: (c[0] in (6, 8), c[1] == "rwmh"))
    t0 = time.process_time()
    with Pool(WORKERS) as pool:
        for cfg, rec in pool.imap_unordered(run_config, cfgs):
            out[cfg] = rec
            np.save(path, np.array([out], dtype=object), allow_pickle=True)
    total = sum(r["cpu"] for r in out.values())
    print(
        f"CPU seconds: workers, summed over configurations {total:.0f}; parent {time.process_time() - t0:.0f}"
    )


if __name__ == "__main__":
    main()
