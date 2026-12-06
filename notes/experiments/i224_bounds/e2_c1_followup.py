"""Follow-up of the one C1 failure of e2 (issue #224): HMC through the softplus box on product3, E x1^2.

Question. e2_main gave pooled z = -4.12 for E x1^2 (x1 ~ LogNormal(0, 1), so x1^2 ~
LogNormal(0, 2)) for HMC in the box arm on product3, in a configuration whose 1,500
pairs all met. Is that a bias of the transform, or the left skew of a mean of a
heavy-tailed statistic whose standard error is estimated from the same replicates?

Design (post hoc: written after seeing the failure; it does not change the C1 verdict).
 1. From e2_main.npy: per tuning seed, the mean, SE and z of E x1 and E x1^2; the largest
    share of the sum of squared deviations held by one replicate; the same for base.
 2. The sampling distribution of that z for i.i.d. draws: 2,000 repetitions of the
    t-statistic of the mean of n = 1,500 values of exp(2 Z), Z ~ N(0, 1) (seed 20261216),
    as a reference for how often |z| > 3.5 arises from skew alone without any MCMC; and
    the same for means of blocks of 50 such values (n = 1,500 block means), closer to a
    replicate that averages many draws.
 3. A fresh evaluation of the frozen box/HMC kernels of the three tuning seeds with new
    evaluation seeds 20261216 to 20261220 (R = 100 each, 1,500 replicates), the base arm
    with the same seeds, z for every statistic.

Run: PYTHONPATH=src at 785f08f:<this folder> python e2_c1_followup.py > e2_c1_followup.out

Result. Per tuning seed, the box z for E x1^2 are -2.62, -3.22, -1.87 (base: -2.57,
+0.93, -1.57). For i.i.d. means of n = 1,500 values of exp(2 Z), P(z < -4.12) = 0.0125
(blocks of 50: 0.0025) and P(z > 3.5) = 0: the statistic's z is left-skewed without any
MCMC. With fresh evaluation seeds the box arm gives E x1^2 z = -0.65 (E x1 +0.64, 0 unmet).
This suggests the failure is the heavy tail of E x1^2, not a bias; it does not show it,
and the fixed C1 verdict stands.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import warnings

import numpy as np
from common import BoxWarp, Counted, initial_for
from e2_common import TUNE_SEEDS, build_cases_e2

from telescopic import CoupledSampler
from telescopic.kernels import HMC
from telescopic.warps import Pullback

cases = build_cases_e2()
CI = next(i for i, c in enumerate(cases) if c.name == "product3")
case = cases[CI]
data = np.load("e2_main.npy", allow_pickle=True)[0]
J = [3, 4]  # E x1, E x1^2

print("1. Per tuning seed (e2_main.npy)")
for arm in ("base", "box"):
    rec = data[(CI, "hmc", arm)]
    for ti in range(3):
        h = np.vstack([r["h"] for r in rec["runs"] if r["tune"] == ti])
        cells = []
        for j in J:
            label, _, truth = case.stats[j]
            m, se = h[:, j].mean(), h[:, j].std(ddof=1) / np.sqrt(len(h))
            dev2 = (h[:, j] - m) ** 2
            cells.append(
                f"{label}: {m:.4f} ({se:.4f}, z={(m - truth) / se:+.2f}, top replicate {dev2.max() / dev2.sum():.2f} of SS)"
            )
        print(f"  {arm:4s} tune {TUNE_SEEDS[ti]} N={len(h)}: " + "; ".join(cells))

print("\n2. z of the mean of exp(2 Z) (truth e^2) over 2,000 repetitions, seed 20261216")
gen = np.random.default_rng(20261216)
for block in (1, 50):
    zs = []
    for _ in range(2000):
        v = np.exp(2 * gen.standard_normal((1500, block))).mean(axis=1)
        zs.append((v.mean() - np.exp(2)) / (v.std(ddof=1) / np.sqrt(1500)))
    zs = np.array(zs)
    print(
        f"  block {block:3d}: P(z < -3.5) = {np.mean(zs < -3.5):.4f}, P(z < -4.12) = {np.mean(zs < -4.12):.4f}, "
        f"P(z > 3.5) = {np.mean(zs > 3.5):.4f}, median z {np.median(zs):+.2f}"
    )

print(
    "\n3. Fresh evaluation seeds 20261216..20261220 with the kernels and settings of e2_main's tunings"
)
for arm in ("base", "box"):
    hs, cens = [], 0
    for ti, tseed in enumerate(TUNE_SEEDS):
        cnt = Counted(case)
        kernel = (
            HMC()
            if arm == "base"
            else Pullback(HMC(), BoxWarp(case.lower, case.upper, one_bound="softplus"))
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s = CoupledSampler(
                cnt.lp, initial_for(case), grad=cnt.gr, vectorize=True, kernel=kernel, rng=tseed
            )
            s.tune()
            st = data[(CI, "hmc", arm)]["setup"][ti]
            for eseed in range(20261216, 20261221):
                r = CoupledSampler(
                    cnt.lp,
                    initial_for(case),
                    grad=cnt.gr,
                    vectorize=True,
                    kernel=s.kernel,
                    check_grad=False,
                    rng=np.random.SeedSequence(eseed, spawn_key=(ti,)),
                )
                res = r.run(100, k=st["k"], m=st["m"], lag=st["lag"], max_iter=st["m"] + 10_000)
                cens += res.n_censored
                hs.append(
                    np.column_stack([res.measure.per_replicate(f) for _, f, _ in case.stats])
                )
    h = np.vstack(hs)
    cells = []
    for j, (label, _, truth) in enumerate(case.stats):
        m, se = h[:, j].mean(), h[:, j].std(ddof=1) / np.sqrt(len(h))
        cells.append(f"{label}={m:.4f}({se:.4f},{(m - truth) / se:+.2f})")
    print(f"  {arm:4s} N={len(h)} unmet={cens}: " + " ".join(cells))
