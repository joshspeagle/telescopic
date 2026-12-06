"""Tables of Q1, Q3 and Q4 from e1_main.npy (experiment e1, issue #224).

Q1: per (target, kernel, arm, statistic) the mean over all replicates of the 10 runs,
its standard error (replicate sd / sqrt(N)) and z against the exact value. The test
(fixed in advance): the log arm FAILS if any |z| > 3.5.
Q3: cost per replicate c (log-density plus gradient rows per replicate in the runs),
setup S (gradient check, tuning and 100 pilot pairs, per tuning seed), and per
statistic the inefficiency (c + S / n_t) * var(replicate), n_t being the replicates each
tuning serves (500 when all 10 runs finished). The ratio arm / base per statistic, summarised per (target, kernel) by
the geometric mean over the target's statistics. The test (fixed in advance): the
transform FAILS for a kernel if that summary exceeds 2 on more than one target whose
baseline is unbiased (no |z| > 3.5 there).
Q4: for the base arm, the share of tunings (2) and of runs (10) in which a -inf log
density was seen, the share of evaluations that were -inf, and the control-variate
estimates (row 300, cross-fitted within each run of R = 100) with the fields of the
untransformed density (cv-x) and of the log/logit-pulled-back density (cv-u), pooled
over runs, with z.

Result: see the header of e1_main.py and the report.

Run: PYTHONPATH=src:<this folder> python e1_analyze.py > e1_analyze.out (after e1_main.py)
"""

from __future__ import annotations

import numpy as np
from common import build_cases, cross_fit

data = np.load("e1_main.npy", allow_pickle=True)[0]
cases = build_cases()
KN = ("rwmh", "mala", "hmc")
ARMS = ("base", "log", "softplus")


def pooled(rec, key="h"):
    return np.vstack([r[key] for r in rec["runs"]]) if rec["runs"] else None


print("=" * 100)
print("Configurations: seconds, runs, errors, refusals of the k rule, warnings (first 2)")
for ci, case in enumerate(cases):
    for kn in KN:
        for arm in ARMS:
            rec = data.get((ci, kn, arm))
            if rec is None:
                continue
            refused = [s["refused"] for s in rec["setup"] if s["refused"]]
            print(
                f"{case.name:17s} {kn:5s} {arm:8s} {rec['seconds']:7.1f}s runs={len(rec['runs']):2d} "
                f"errors={len(rec['errors'])} refusals={len(refused)}"
            )
            for e in rec["errors"][:2]:
                print("     error:", e[:150])
            for e in refused[:1]:
                print("     refusal:", e[:150])
            for w in rec["warnings"][:2]:
                print("     warning:", w[:150])

print()
print("=" * 100)
print("Q1 correctness: pooled mean, SE, z (|z| > 3.5 flagged with *)")
zs = {arm: [] for arm in ARMS}
unbiased = {}
for ci, case in enumerate(cases):
    for kn in KN:
        for arm in ARMS:
            rec = data.get((ci, kn, arm))
            if rec is None or not rec["runs"]:
                continue
            h = pooled(rec)
            n = len(h)
            cens = sum(r["n_censored"] for r in rec["runs"])
            cells = []
            for j, (label, _, truth) in enumerate(case.stats):
                m, se = h[:, j].mean(), h[:, j].std(ddof=1) / np.sqrt(n)
                z = (m - truth) / se
                zs[arm].append((case.name, kn, label, z))
                cells.append(f"{label}={m:.4f}({se:.4f},z={z:+.2f}{'*' if abs(z) > 3.5 else ''})")
            if arm == "base":
                unbiased[(ci, kn)] = all(
                    abs(z) <= 3.5 for (cn, k, _, z) in zs[arm] if cn == case.name and k == kn
                )
            print(
                f"{case.name:17s} {kn:5s} {arm:8s} N={n:5d} censored={cens:3d} " + " ".join(cells)
            )
for arm in ARMS:
    z = np.array([v[3] for v in zs[arm]])
    if len(z):
        worst = max(zs[arm], key=lambda v: abs(v[3]))
        print(
            f"{arm:8s}: {len(z)} comparisons, |z| > 3.5: {int(np.sum(np.abs(z) > 3.5))}, "
            f"|z| > 2: {int(np.sum(np.abs(z) > 2))} (expected {0.0455 * len(z):.1f}), "
            f"mean z^2 {np.mean(z**2):.2f}, worst {worst[0]} {worst[1]} {worst[2]} z={worst[3]:+.2f}"
        )

print()
print("=" * 100)
print(
    "Q3 efficiency: k, m (tuning seed 1 / 2), cost per replicate c, setup S (mean of 2), "
    "meeting-time quantiles 50/90/99/max over the 10 runs, censored, "
    "inefficiency ratio arm/base per statistic, geometric mean"
)
for ci, case in enumerate(cases):
    for kn in KN:
        base = data.get((ci, kn, "base"))
        for arm in ARMS:
            rec = data.get((ci, kn, arm))
            if rec is None or not rec["runs"]:
                continue
            h = pooled(rec)
            n_run = sum(len(r["h"]) for r in rec["runs"])
            c = sum(r["n_lp"] + r["n_gr"] for r in rec["runs"]) / n_run
            S = np.mean([sum(s["n_lp"].values()) + sum(s["n_gr"].values()) for s in rec["setup"]])
            ineff = (c + S / (n_run / max(1, len(rec["setup"])))) * h.var(axis=0, ddof=1)
            rec["ineff"] = ineff
            mt = np.concatenate([r["meeting"] for r in rec["runs"]])
            q = np.quantile(mt, [0.5, 0.9, 0.99, 1.0], method="inverted_cdf")
            km = "/".join(f"{s['k']},{s['m']}" for s in rec["setup"])
            line = (
                f"{case.name:17s} {kn:5s} {arm:8s} k,m={km:16s} c={c:9.0f} S={S:8.0f} "
                f"tau={q[0]:.0f}/{q[1]:.0f}/{q[2]:.0f}/{q[3]:.0f} cens={int(np.sum(~np.isfinite(mt)))}"
            )
            if arm != "base" and base is not None and "ineff" in base:
                ratio = ineff / base["ineff"]
                line += " ratio " + " ".join(f"{r:.2f}" for r in ratio)
                line += f" gm={np.exp(np.mean(np.log(ratio))):.2f}"
                rec["gm"] = float(np.exp(np.mean(np.log(ratio))))
            print(line)
print("Test per kernel: targets with unbiased baseline where the arm's geometric-mean ratio > 2")
for arm in ("log", "softplus"):
    for kn in KN:
        bad, considered = [], []
        for ci, case in enumerate(cases):
            rec = data.get((ci, kn, arm))
            if rec is None or "gm" not in rec or not unbiased.get((ci, kn), False):
                continue
            considered.append(case.name)
            if rec["gm"] > 2:
                bad.append(f"{case.name}({rec['gm']:.2f})")
        verdict = "FAILS" if len(bad) > 1 else "passes"
        print(f"  {arm:8s} {kn:5s}: considered {considered}; worse than 2x: {bad} -> {verdict}")

print()
print("=" * 100)
print(
    "Q4 backstop (base arm): tunings with -inf, runs with -inf, share of -inf evaluations "
    "(setup / run), rows exactly on a bound"
)
for ci, case in enumerate(cases):
    for kn in KN:
        rec = data.get((ci, kn, "base"))
        if rec is None:
            continue
        t_inf = sum(1 for s in rec["setup"] if sum(s["n_neginf"].values()) > 0)
        r_inf = sum(1 for r in rec["runs"] if r["n_neginf"] > 0)
        s_share = sum(sum(s["n_neginf"].values()) for s in rec["setup"]) / max(
            1, sum(sum(s["n_lp"].values()) for s in rec["setup"])
        )
        r_share = sum(r["n_neginf"] for r in rec["runs"]) / max(
            1, sum(r["n_lp"] for r in rec["runs"])
        )
        onb = sum(r["n_on_bound"] for r in rec["runs"]) + sum(
            sum(s["n_on_bound"].values()) for s in rec["setup"]
        )
        print(
            f"{case.name:17s} {kn:5s} tunings {t_inf}/{len(rec['setup'])} runs {r_inf}/{len(rec['runs'])} "
            f"share {s_share:.4f} / {r_share:.4f} on-bound rows {onb}"
        )
print(
    "Rows exactly on a bound in the transform arms (all phases):",
    {
        f"{cases[ci].name}/{kn}/{arm}": sum(r["n_on_bound"] for r in rec["runs"])
        + sum(sum(s["n_on_bound"].values()) for s in rec["setup"])
        for (ci, kn, arm), rec in data.items()
        if arm != "base"
        and (
            sum(r["n_on_bound"] for r in rec["runs"])
            + sum(sum(s["n_on_bound"].values()) for s in rec["setup"])
        )
    },
)

print()
print(
    "Control variates per run (R = 100, row 300), pooled over runs: mean, SE, z, "
    "var(plain)/var(cv) over replicates; 'exact' where h is in the features' span"
)
for ci, case in enumerate(cases):
    for kn in KN:
        for arm in ("base", "log"):
            rec = data.get((ci, kn, arm))
            if rec is None or not rec["runs"]:
                continue
            cells = []
            for j, (label, _, truth) in enumerate(case.stats):
                for scale in ("zx", "zu"):
                    adj = []
                    for r in rec["runs"]:
                        z = r[scale]
                        if not np.all(np.isfinite(z)):
                            adj = None
                            break
                        adj.append(cross_fit(r["h"][:, j], z))
                    if adj is None:
                        cells.append(f"{label}/{scale[1]}=nonfinite")
                        continue
                    adj = np.concatenate(adj)
                    plain = pooled(rec)[:, j]
                    m, sd = adj.mean(), adj.std(ddof=1)
                    if sd < 1e-10 * (1 + abs(truth)):
                        cells.append(f"{label}/{scale[1]}=exact({m - truth:+.1e})")
                        continue
                    zz = (m - truth) / (sd / np.sqrt(len(adj)))
                    cells.append(
                        f"{label}/{scale[1]}={m:.4f}(z={zz:+.1f},vr={plain.var() / sd**2:.1f})"
                    )
            print(f"{case.name:17s} {kn:5s} {arm:5s} " + " ".join(cells))
