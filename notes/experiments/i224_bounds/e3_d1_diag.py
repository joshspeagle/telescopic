"""Diagnosis of the D1 failures of cap HMC in e3 (issue #224); not part of any verdict.

Question. In e3_main (I1), cap HMC on hier2 gives E tau = 0.8045 (SE 0.0009, z = +7.52)
and E tau^2 z = +4.75 with every pair met, and all three tunings are high (z = +5.5,
+5.0, +2.3); the replicates of E tau lie in [0.45, 0.89], with no heavy tail. On
product3, E x1^2 (a LogNormal(0, 2) moment) has z = -5.90. Is the marginal chain of the
capped kernel still away from the target at the times k..m the plan uses (meeting before
mixing, so the bias correction is carried by events too rare to appear in 1,500 pairs),
or is the kernel's stationary distribution wrong?

Design. For hier2 and product3: the cap HMC kernel and the box HMC kernel of tuning seed
20261301 (rebuilt as e3_main builds them: tuning is a function of the seed), then
N independent single chains from the I1 initial distribution (seed 20261391, a
diagnostic seed that enters no verdict), each run T steps with kernel.step. Printed: the
mean over chains of h(X_t) at t in a grid, and the mean over chains of each chain's time
average of h over the windows [t0, t1) of WINDOWS (SE across chains), against the exact
value, with the acceptance rate. hier2: N = 1,000, T = 20,000; product3: N = 2,000,
T = 5,000.

Run: PYTHONPATH=src at 8e67b3b:<this folder> python e3_d1_diag.py > e3_d1_diag.out

Result. hier2: the cap HMC chains' time averages of tau stay at 0.803 to 0.805 over
[300, 3000), [3000, 10000) and [10000, 20000) (z +5.1 to +6.4 against 0.7979): the chain
does not reach the target's neck (small tau) within 20,000 steps, so the coupled pairs
meet in the mouth before the chains mix, and the bias correction lives in events too rare
to appear. Box HMC is slow in the same way (time averages +4.2 to +2.1 z, drifting
down), which shows in the main run as 33 unmet pairs instead. product3: E x1^2 time
averages of both cap and box are low over the short windows (z about -2 to -3 over
[300, 1000), +0.4 to +0.7 over [1000, 5000)), the same for both arms: a heavy-tailed
LogNormal(0, 2) moment, not an effect of the cap. 1,550 CPU seconds.
"""

from __future__ import annotations

import time

import numpy as np
from common import BoxWarp
from e2_common import build_cases_e2
from e3_common import initial_for, tune_and_cap

from telescopic import CoupledSampler, Target
from telescopic.sampler import KERNELS
from telescopic.testing import random_draws
from telescopic.warps import Pullback

c0 = time.process_time()
cases = {c.name: c for c in build_cases_e2()}
SEED = 20261391
GRID = (0, 10, 100, 1000, 5000, 20000)
WINDOWS = ((0, 300), (300, 3000), (3000, 10000), (10000, 20000), (300, 1000), (1000, 5000))

for name, n, steps, idx in (("hier2", 1000, 20000, (0, 1)), ("product3", 2000, 5000, (3, 4))):
    case = cases[name]
    target = Target(case.lp, case.gr, vectorize=True)
    init = initial_for(case)
    for arm in ("cap", "box"):
        s = CoupledSampler(
            case.lp,
            init,
            grad=case.gr,
            vectorize=True,
            kernel=Pullback(
                KERNELS["hmc"](), BoxWarp(case.lower, case.upper, one_bound="softplus")
            ),
            rng=20261301,
        )
        info = (
            tune_and_cap(s, case.gr, init, 20261301, 2.0) if arm == "cap" else (s.tune(), None)[1]
        )
        kernel = s.kernel
        print(
            f"{name} {arm}: {kernel.kernel!r}"
            + (f" lambda_max {info['lam']:.3g}" if info else ""),
            flush=True,
        )
        gen = np.random.default_rng(SEED)
        xs = np.array([init(gen) for _ in range(n)])
        state = kernel.init_state(target, xs)
        root = np.random.SeedSequence(SEED).spawn(steps)
        acc = 0.0
        wins = [w for w in WINDOWS if w[1] <= steps]
        sums = {w: np.zeros((n, len(idx))) for w in wins}
        for t in range(steps + 1):
            hv = np.column_stack([case.stats[j][1](state.x) for j in idx])
            for w in wins:
                if w[0] <= t < w[1]:
                    sums[w] += hv
            if t in GRID:
                x = state.x
                cells = []
                for j in idx:
                    label, h, truth = case.stats[j]
                    v = h(x)
                    m, se = v.mean(), v.std(ddof=1) / np.sqrt(n)
                    cells.append(f"{label}={m:.4f}({se:.4f},{(m - truth) / se:+.2f})")
                print(
                    f"   t={t:6d} " + " ".join(cells) + f" acc so far {acc / max(t, 1):.3f}",
                    flush=True,
                )
            if t == steps:
                for w in wins:
                    avg = sums[w] / (w[1] - w[0])
                    cells = []
                    for c, j in enumerate(idx):
                        label, _, truth = case.stats[j]
                        m, se = avg[:, c].mean(), avg[:, c].std(ddof=1) / np.sqrt(n)
                        cells.append(f"{label}={m:.4f}({se:.4f},{(m - truth) / se:+.2f})")
                    print(f"   time average over [{w[0]}, {w[1]}): " + " ".join(cells), flush=True)
                break
            state, a = kernel.step(target, state, random_draws(n, root[t]))
            acc += float(np.mean(a))
print(f"CPU seconds {time.process_time() - c0:.0f}")
