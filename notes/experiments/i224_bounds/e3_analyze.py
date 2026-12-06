"""Tables and verdicts of D1 to D5 from e3_main_i1.npy and e3_main_i2.npy (experiment e3, issue #224).

Tests (fixed before the run):
D1 unbiased: for cap (MALA, HMC) and box (RandomWalk, HMC, MALA), I1, every estimand in
   every configuration whose pairs all met has |z| <= 3.5; configurations with unmet pairs
   reported separately. Pooled over the configuration's runs: mean, SE = sd / sqrt(N),
   z against the exact value.
D2 MALA efficiency, I1: per target the geometric mean over its estimands of the ratio of
   inefficiency (c + S / n_t) var(replicate) cap / base, as e2_analyze.py (c run rows
   per replicate, S setup rows per tuning, n_t replicates per tuning); targets where base
   is biased (no run, or some |z| > 3.5) excluded. Fails if any gm > 10 or more than one
   gm > 2.
D3 wider start, I2: cap MALA has unmet pairs in at most 1 of 1,000 pairs over all
   targets, and passes D2's rule against base MALA under I2.
D4 HMC: cap HMC against box HMC per target (gm, unmet). Fails if gm > 2 on more than one
   target, or box HMC has unmet pairs on a target where cap HMC has none.
D5 report only: cap MALA against box MALA per target (I1); c = 1 and 3 against c = 2 and
   base on exp1 and truncnorm[1,inf) (MALA, I1).

Run: PYTHONPATH=src at 8e67b3b:<this folder> python e3_analyze.py > e3_analyze.out

Result. D1 FAILS: cap HMC has |z| > 3.5 in all-met configurations on hier2 (E tau
+7.52, E tau^2 +4.75) and product3 (E x1^2 -5.90); cap MALA (max |z| 2.15) and box with
every kernel (max |z| 3.03) pass. D2 passes (7 targets counted, gm 1.6e-6 to 0.889).
D3 FAILS: cap MALA has 270 of 12,300 pairs unmet under I2 (262 of 300 on hier2, where
the cap cut the step from 0.64 to 0.0022), and gm 14.1 (gamma1.5) and 12.9
(upper2-gamma1.5), from E x^2 alone, against a base that dropped 132 and 174 unmet
pairs. D4 FAILS by its second clause: on hier2 box HMC has 33 of 1,500 pairs unmet and
cap HMC none, but cap HMC is the configuration D1 finds biased; gm 0.82 to 1.2
elsewhere. D5: cap MALA costs 1.08 to 2.83 times box MALA where box was fine.
"""

from __future__ import annotations

import os

import numpy as np
from e2_common import build_cases_e2

data = {}
for path in ("e3_main_i1.npy", "e3_main_i2.npy"):
    if os.path.exists(path):
        data.update(np.load(path, allow_pickle=True)[0])
cases = build_cases_e2()


def get(ci, kn, arm, scale=1.0, c=None):
    if arm == "cap" and c is None:
        c = 2.0
    return data.get((ci, kn, arm, scale, c))


def pooled(rec):
    return np.vstack([r["h"] for r in rec["runs"]]) if rec["runs"] else None


def unmet(rec):
    return sum(r["n_censored"] for r in rec["runs"])


def n_pairs(rec):
    return sum(len(r["meeting"]) for r in rec["runs"])


def label(key):
    ci, kn, arm, scale, c = key
    return f"{cases[ci].name:17s} {kn:5s} {arm:4s} I{int(scale)}" + (f" c={c:g}" if c else "     ")


keys = sorted(data, key=lambda k: (k[3], k[0], k[1], k[2], k[4] or 0))

print("=" * 100)
print(
    "Configurations: wall s, CPU s, runs (of 15), timed out, errors, refusals; per tuning k, m, step, B^2, cap"
)
cpu = {1.0: 0.0, 2.0: 0.0}
for key in keys:
    rec = data[key]
    cpu[key[3]] += rec["cpu"]
    refused = [s["refused"] for s in rec["setup"] if s["refused"]]
    print(
        f"{label(key)} {rec['seconds']:6.1f}s cpu={rec['cpu']:6.1f}s runs={len(rec['runs']):2d} "
        f"{'TIMED OUT ' if rec['timed_out'] else ''}errors={len(rec['errors'])} refusals={len(refused)}"
    )
    for s in rec["setup"]:
        b2 = (
            ""
            if s["step"] is None or s["cov_diag"] is None
            else " B^2=" + ",".join(f"{v:.2f}" for v in s["step"] ** 2 * s["cov_diag"])
        )
        cap = s.get("cap")
        capi = (
            ""
            if not cap
            else f" cap: step {cap['eps_tuned']:.3f}->{cap['eps']:.3f} lambda_max {cap['lam']:.3g}"
            + (f" n_steps {cap['n_steps']}" if cap["n_steps"] else "")
        )
        step = "" if s["step"] is None else f" step={s['step']:.4f}"
        pq = np.quantile(s["pilot"], [0.5, 0.99, 1.0], method="inverted_cdf")
        print(
            f"     tune {s['tune_seed']}: k={s['k']} m={s['m']}{step}{b2}{capi} pilot 50/99/max {pq[0]:.0f}/{pq[1]:.0f}/{pq[2]:.0f}"
        )
    for e in rec["errors"][:2]:
        print("     error:", e[:150])
    for e in refused[:1]:
        print("     refusal:", e[:150])
    for w in rec["warnings"][:2]:
        print("     warning:", w[:150])
print(
    f"CPU seconds of e3_main.py summed over configurations: I1 part {cpu[1.0]:.0f}, I2 part {cpu[2.0]:.0f}"
)

print()
print("=" * 100)
print("Raw table: N, unmet, meeting-time quantiles 50/90/99/max, cost per replicate c, setup S;")
print("per estimand pooled mean (SE, z), * if |z| > 3.5")
zinfo, unbiased, ineff = {}, {}, {}
for key in keys:
    rec = data[key]
    if not rec["runs"]:
        print(f"{label(key)} no runs")
        continue
    ci = key[0]
    case = cases[ci]
    h = pooled(rec)
    n = len(h)
    cens = unmet(rec)
    zz = []
    cells = []
    for j, (lab, _, truth) in enumerate(case.stats):
        m, se = h[:, j].mean(), h[:, j].std(ddof=1) / np.sqrt(n)
        z = (m - truth) / se if se > 0 else (0.0 if m == truth else np.inf)
        zz.append((lab, z))
        cells.append(f"{lab}={m:.4f}({se:.4f},{z:+.2f}{'*' if abs(z) > 3.5 else ''})")
    zinfo[key] = (zz, cens)
    unbiased[key] = all(abs(z) <= 3.5 for _, z in zz)
    c = sum(r["n_lp"] + r["n_gr"] for r in rec["runs"]) / n
    S = np.mean([sum(s["n_lp"].values()) + sum(s["n_gr"].values()) for s in rec["setup"]])
    n_t = n / max(1, len(rec["setup"]))
    ineff[key] = (c + S / n_t) * h.var(axis=0, ddof=1)
    mt = np.concatenate([r["meeting"] for r in rec["runs"]])
    q = np.quantile(mt, [0.5, 0.9, 0.99, 1.0], method="inverted_cdf")
    print(
        f"{label(key)} N={n:5d} unmet={cens:3d} tau={q[0]:.0f}/{q[1]:.0f}/{q[2]:.0f}/{q[3]:.0f} "
        f"c={c:9.0f} S={S:9.0f}"
    )
    for k0 in range(0, len(cells), 6):
        print("      " + " ".join(cells[k0 : k0 + 6]))


def gm(a, b):
    if a not in ineff or b not in ineff:
        return None
    return float(np.exp(np.mean(np.log(ineff[a] / ineff[b]))))


def verdict_line(ok):
    return "passes" if ok else "FAILS"


print()
print("=" * 100)
print("D1: |z| over estimands, I1, by kernel and arm")
d1_fail = []
for arm, kns in (("cap", ("mala", "hmc")), ("box", ("rwmh", "hmc", "mala"))):
    for kn in kns:
        met_z, unm = [], []
        for ci, case in enumerate(cases):
            key = (ci, kn, arm, 1.0, 2.0 if arm == "cap" else None)
            if key not in zinfo:
                rec = data.get(key)
                print(
                    f"   {arm} {kn} {case.name}: no runs"
                    if rec is not None
                    else f"   {arm} {kn} {case.name}: not run"
                )
                continue
            zz, cens = zinfo[key]
            if cens == 0:
                met_z += [(case.name, lab, z) for lab, z in zz]
            else:
                worst = max(zz, key=lambda t: abs(t[1]))
                unm.append(
                    f"{case.name}(unmet {cens} of {n_pairs(data[key])}, worst {worst[0]} z={worst[1]:+.2f})"
                )
        bad = [f"{t[0]}/{t[1]} z={t[2]:+.2f}" for t in met_z if abs(t[2]) > 3.5]
        d1_fail += [f"{arm}/{kn}/{b}" for b in bad]
        zs = np.array([t[2] for t in met_z])
        worst = max(met_z, key=lambda t: abs(t[2])) if met_z else ("none", "", 0.0)
        print(
            f"   {arm} {kn:5s}: {len(met_z)} estimands in all-met configurations, |z| > 3.5: {bad}; "
            f"|z| > 2: {int(np.sum(np.abs(zs) > 2))} (expected {0.0455 * len(zs):.1f}); mean z^2 {np.mean(zs**2) if len(zs) else float('nan'):.2f}; "
            f"worst {worst[0]}/{worst[1]} z={worst[2]:+.2f}; configurations with unmet pairs: {unm}"
        )
print(f"D1 verdict: {verdict_line(not d1_fail)} {d1_fail}")


def d2_rule(scale, title):
    considered, skipped, over2, over10 = [], [], [], []
    for ci, case in enumerate(cases):
        b, c = (ci, "mala", "base", scale, None), (ci, "mala", "cap", scale, 2.0)
        g = gm(c, b)
        cap_un = unmet(data[c]) if c in data else None
        if g is None:
            skipped.append(f"{case.name}(no runs: base {b in ineff}, cap {c in ineff})")
            continue
        if not unbiased.get(b, False):
            skipped.append(
                f"{case.name}(base biased, gm={g:.3g}, base unmet {unmet(data[b])}, cap unmet {cap_un})"
            )
            continue
        considered.append(f"{case.name}({g:.3g}, unmet base {unmet(data[b])} cap {cap_un})")
        if g > 2:
            over2.append(case.name)
        if g > 10:
            over10.append(case.name)
    ok = not over10 and len(over2) <= 1
    print(
        f"{title}: considered {considered}; not counted {skipped}; > 2: {over2}; > 10: {over10} -> {verdict_line(ok)}"
    )
    return ok


print()
print("=" * 100)
print("D2: cap MALA / base MALA, I1, geometric mean of inefficiency ratios per target")
d2 = d2_rule(1.0, "D2 verdict")

print()
print("=" * 100)
print("D3: cap MALA under I2")
tot_un = tot_pairs = 0
for ci, case in enumerate(cases):
    key = (ci, "mala", "cap", 2.0, 2.0)
    if key in data:
        u, p = unmet(data[key]), n_pairs(data[key])
        tot_un += u
        tot_pairs += p
        bkey = (ci, "mala", "base", 2.0, None)
        bu = f"{unmet(data[bkey])} of {n_pairs(data[bkey])}" if bkey in data else "not run"
        print(
            f"   {case.name:17s} cap unmet {u} of {p} (runs {len(data[key]['runs'])}); base unmet {bu}"
        )
rate_ok = tot_pairs > 0 and tot_un <= tot_pairs / 1000
print(
    f"   unmet over all targets: {tot_un} of {tot_pairs} -> {'within' if rate_ok else 'OVER'} 1 per 1,000"
)
d3_eff = d2_rule(2.0, "   D2 rule under I2")
print(f"D3 verdict: {verdict_line(rate_ok and d3_eff)}")

print()
print("=" * 100)
print("D4: cap HMC / box HMC, I1")
over2, removed = [], []
for ci, case in enumerate(cases):
    c, b = (ci, "hmc", "cap", 1.0, 2.0), (ci, "hmc", "box", 1.0, None)
    g = gm(c, b)
    cu = unmet(data[c]) if c in data else None
    bu = unmet(data[b]) if b in data else None
    steps = (
        [f"{s['cap']['eps_tuned']:.3f}->{s['cap']['eps']:.3f}" for s in data[c]["setup"]]
        if c in data
        else []
    )
    print(
        f"   {case.name:17s} gm={'n/a' if g is None else f'{g:.3g}'} unmet cap {cu} box {bu} "
        f"runs cap {len(data[c]['runs']) if c in data else 0} box {len(data[b]['runs']) if b in data else 0}; cap steps {steps}"
    )
    if g is not None and g > 2:
        over2.append(case.name)
    if bu and cu == 0:
        removed.append(case.name)
d4_ok = len(over2) <= 1 and not removed
print(
    f"D4 verdict: {verdict_line(d4_ok)} (gm > 2 on {over2}; unmet removed by the cap on {removed})"
)

print()
print("=" * 100)
print("D5 (report only): cap MALA / box MALA, I1")
for ci, case in enumerate(cases):
    c, b = (ci, "mala", "cap", 1.0, 2.0), (ci, "mala", "box", 1.0, None)
    g = gm(c, b)
    print(
        f"   {case.name:17s} gm={'n/a' if g is None else f'{g:.3g}'} unmet cap "
        f"{unmet(data[c]) if c in data else None} box {unmet(data[b]) if b in data else None}"
    )
print(
    "D5 (report only): the constant c, MALA, I1: gm against c = 2, against base, against box; unmet"
)
for ci, case in enumerate(cases):
    if case.name not in ("exp1", "truncnorm[1,inf)"):
        continue
    for cc in (1.0, 2.0, 3.0):
        k = (ci, "mala", "cap", 1.0, cc)
        if k not in data:
            continue
        g2 = gm(k, (ci, "mala", "cap", 1.0, 2.0))
        gb = gm(k, (ci, "mala", "base", 1.0, None))
        gx = gm(k, (ci, "mala", "box", 1.0, None))
        f = lambda v: "n/a" if v is None else f"{v:.3g}"
        zz = zinfo.get(k, ([], 0))[0]
        print(
            f"   {case.name:17s} c={cc:g}: vs c=2 {f(g2)} vs base {f(gb)} vs box {f(gx)} unmet {unmet(data[k])}; "
            f"max |z| {max(abs(z) for _, z in zz):.2f}"
            if zz
            else ""
        )
