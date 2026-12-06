"""Tables of C1, C3 and the C4 rerun from e2_main.npy (experiment e2, issue #224).

C1 (fixed in advance): the box arm FAILS if any comparison has pooled |z| > 3.5 in a
configuration whose pairs all met; configurations with unmet pairs are reported
separately. Pooled: the mean over all replicates of the configuration's runs, its
standard error replicate sd / sqrt(N), z against the exact value.
C3 (fixed in advance): per statistic the inefficiency (c + S / n_t) * var(replicate),
c the run's log-density plus gradient rows per replicate, S the setup rows (gradient
check, tuning, 100 pilot pairs) per tuning seed, n_t the replicates each tuning serves;
per (target, kernel) the geometric mean over the target's statistics of the ratio
box / base. The box arm FAILS for a kernel if that summary exceeds 10 on any target, or 2
on more than one target, counting only targets where base is unbiased (base finished at
least one run and has no |z| > 3.5).
C4 rerun: the same two tests for the cap arm (MALA, the step cap of
e2_common.CappedPullback) and the gbox arm (MALA, Gaussian softplus), against base.

Run: PYTHONPATH=src at 785f08f:<this folder> python e2_analyze.py > e2_analyze.out (after e2_main.py)

Result. C1 FAILS for box by the fixed rule: 1 of 162 comparisons in all-met
configurations has |z| > 3.5, product3 / HMC / E x1^2, z = -4.12 (e2_c1_followup.py: a
heavy-tailed statistic; z = -0.65 on fresh seeds); the other 161 have |z| < 3.5, mean
z^2 1.38. hier2 / MALA (37 unmet of 300) is biased (z up to +13.3), reported separately.
C3: box passes for RandomWalk (all 9 targets, gm 0.034 to 1.36) and HMC (5 counted,
hier2 3.38 the only one over 2; 4 targets have no base runs) and FAILS for MALA on TN
(gm 9.2e4, 4 unmet). The cap arm (C4 fix) passes C1 (57 comparisons, max |z| 1.36) and
C3 for MALA (TN gm 0.854; every target <= 0.854).
"""

from __future__ import annotations

import numpy as np
from e2_common import build_cases_e2

data = np.load("e2_main.npy", allow_pickle=True)[0]
cases = build_cases_e2()
KN = ("rwmh", "mala", "hmc")
ARMS = ("base", "box", "cap", "gbox")


def pooled(rec):
    return np.vstack([r["h"] for r in rec["runs"]]) if rec["runs"] else None


def unmet(rec):
    return sum(r["n_censored"] for r in rec["runs"])


print("=" * 100)
print(
    "Configurations: wall seconds, CPU seconds, runs (of 15), timed out, errors, refusals of the k rule; "
    "per tuning: k, m, step, B^2 = step^2 diag(cov) (gradient kernels); warnings (first 2)"
)
cpu = 0.0
for ci, case in enumerate(cases):
    for kn in KN:
        for arm in ARMS:
            rec = data.get((ci, kn, arm))
            if rec is None:
                continue
            cpu += rec["cpu"]
            refused = [s["refused"] for s in rec["setup"] if s["refused"]]
            print(
                f"{case.name:17s} {kn:5s} {arm:5s} {rec['seconds']:6.1f}s cpu={rec['cpu']:6.1f}s "
                f"runs={len(rec['runs']):2d} {'TIMED OUT ' if rec['timed_out'] else ''}"
                f"errors={len(rec['errors'])} refusals={len(refused)}"
            )
            for s in rec["setup"]:
                b2 = (
                    ""
                    if s["step"] is None or s["cov_diag"] is None
                    else " B^2=" + ",".join(f"{v:.2f}" for v in s["step"] ** 2 * s["cov_diag"])
                )
                capi = (
                    ""
                    if not s.get("cap")
                    else f" cap: step {s['cap']['eps_tuned']:.3f}->{s['cap']['eps']:.3f}, lambda_max {s['cap']['lam']:.3g}"
                )
                step = "" if s["step"] is None else f" step={s['step']:.4f}"
                print(f"     tune {s['tune_seed']}: k={s['k']} m={s['m']}{step}{b2}{capi}")
            for e in rec["errors"][:2]:
                print("     error:", e[:150])
            for e in refused[:1]:
                print("     refusal:", e[:150])
            for w in rec["warnings"][:2]:
                print("     warning:", w[:150])
print(f"CPU seconds of e2_main.py, summed over configurations: {cpu:.0f}")

print()
print("=" * 100)
print("C1 correctness: N, unmet pairs, per statistic pooled mean (SE, z); |z| > 3.5 flagged *")
zs = {arm: [] for arm in ARMS}  # (target, kernel, label, z, all_met)
unbiased = {}
for ci, case in enumerate(cases):
    for kn in KN:
        for arm in ARMS:
            rec = data.get((ci, kn, arm))
            if rec is None or not rec["runs"]:
                continue
            h = pooled(rec)
            n = len(h)
            cens = unmet(rec)
            cells = []
            zz = []
            for j, (label, _, truth) in enumerate(case.stats):
                m, se = h[:, j].mean(), h[:, j].std(ddof=1) / np.sqrt(n)
                z = (m - truth) / se if se > 0 else (0.0 if m == truth else np.inf)
                zz.append(z)
                zs[arm].append((case.name, kn, label, z, cens == 0))
                cells.append(f"{label}={m:.4f}({se:.4f},{z:+.2f}{'*' if abs(z) > 3.5 else ''})")
            if arm == "base":
                unbiased[(ci, kn)] = all(abs(z) <= 3.5 for z in zz)
            print(f"{case.name:17s} {kn:5s} {arm:5s} N={n:5d} unmet={cens:3d}")
            for k0 in range(0, len(cells), 6):
                print("      " + " ".join(cells[k0 : k0 + 6]))
for arm in ARMS:
    v = zs[arm]
    if not v:
        continue
    met = [t for t in v if t[4]]
    unm = [t for t in v if not t[4]]
    z = np.array([t[3] for t in v])
    zm = np.array([t[3] for t in met]) if met else np.array([])
    worst = max(v, key=lambda t: abs(t[3]))
    flagged_met = [f"{t[0]}/{t[1]}/{t[2]} z={t[3]:+.2f}" for t in met if abs(t[3]) > 3.5]
    flagged_unmet = [f"{t[0]}/{t[1]}/{t[2]} z={t[3]:+.2f}" for t in unm if abs(t[3]) > 3.5]
    print(
        f"{arm:5s}: {len(z)} comparisons ({len(met)} in configurations whose pairs all met), "
        f"|z| > 3.5 there: {len(flagged_met)} {flagged_met}; in configurations with unmet pairs: "
        f"{len(unm)} comparisons, |z| > 3.5: {flagged_unmet}; |z| > 2 overall {int(np.sum(np.abs(z) > 2))} "
        f"(expected {0.0455 * len(z):.1f}); mean z^2 (all-met) {np.mean(zm**2) if len(zm) else float('nan'):.2f}; "
        f"worst {worst[0]}/{worst[1]}/{worst[2]} z={worst[3]:+.2f}"
    )
    if arm != "base":
        print(f"   C1 verdict for {arm}: {'FAILS' if flagged_met else 'passes'}")

print()
print("=" * 100)
print(
    "C3 efficiency: k,m per tuning, cost per replicate c, setup S (mean over tunings), meeting-time "
    "quantiles 50/90/99/max, unmet; inefficiency ratio arm/base per statistic, geometric mean gm"
)
gms = {}
for ci, case in enumerate(cases):
    for kn in KN:
        base = data.get((ci, kn, "base"))
        for arm in ARMS:
            rec = data.get((ci, kn, arm))
            if rec is None or not rec["runs"]:
                continue
            h = pooled(rec)
            n_run = len(h)
            c = sum(r["n_lp"] + r["n_gr"] for r in rec["runs"]) / n_run
            S = np.mean([sum(s["n_lp"].values()) + sum(s["n_gr"].values()) for s in rec["setup"]])
            n_t = n_run / max(1, len(rec["setup"]))
            rec["ineff"] = (c + S / n_t) * h.var(axis=0, ddof=1)
            mt = np.concatenate([r["meeting"] for r in rec["runs"]])
            q = np.quantile(mt, [0.5, 0.9, 0.99, 1.0], method="inverted_cdf")
            km = "/".join(f"{s['k']},{s['m']}" for s in rec["setup"])
            line = (
                f"{case.name:17s} {kn:5s} {arm:5s} k,m={km:22s} c={c:9.0f} S={S:9.0f} "
                f"tau={q[0]:.0f}/{q[1]:.0f}/{q[2]:.0f}/{q[3]:.0f} unmet={int(np.sum(~np.isfinite(mt)))}"
            )
            if arm != "base" and base is not None and "ineff" in base:
                ratio = rec["ineff"] / base["ineff"]
                gm = float(np.exp(np.mean(np.log(ratio))))
                gms[(ci, kn, arm)] = gm
                line += f" gm={gm:.3g} ratios " + " ".join(f"{r:.3g}" for r in ratio)
            print(line)
print(
    "Test per kernel and arm: targets with unbiased base; gm > 10 on any, or gm > 2 on more than one, fails"
)
for arm in ("box", "cap", "gbox"):
    for kn in KN:
        considered, over2, over10, skipped = [], [], [], []
        for ci, case in enumerate(cases):
            if (ci, kn, arm) not in gms:
                if data.get((ci, kn, arm)) is not None:
                    skipped.append(f"{case.name}(no base)")
                continue
            if not unbiased.get((ci, kn), False):
                skipped.append(f"{case.name}(base biased, gm={gms[(ci, kn, arm)]:.3g})")
                continue
            gm = gms[(ci, kn, arm)]
            considered.append(f"{case.name}({gm:.3g})")
            if gm > 2:
                over2.append(case.name)
            if gm > 10:
                over10.append(case.name)
        if not considered and not skipped:
            continue
        verdict = "FAILS" if over10 or len(over2) > 1 else "passes"
        print(
            f"  {arm:5s} {kn:5s}: considered {considered}; not counted {skipped}; "
            f"> 2: {over2}; > 10: {over10} -> {verdict}"
        )
