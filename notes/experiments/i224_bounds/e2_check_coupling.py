"""check_coupling for Pullback(kernel, warp) with the warps of e2 (issue #224).

Question. Does each coupled step through the softplus BoxWarp (box arm) and through the
Gaussian-softplus GaussSoftplusBoxWarp (gbox arm, C4) pass the package's check_coupling
(marginals against the uncoupled step, staying together after meeting) on the targets
e1 did not check: the upper-only target, the 8-d product and, for gbox, Exp(1) and the
truncated normal?

Design. RandomWalk, MALA and HMC tuned by CoupledSampler.tune (seed 20261103) inside
Pullback, check_coupling with n = 20,000 pairs (seed 20261211) from two close interior
points and from a point near a bound (for HMC the second point 1e-4 from the first in
u, as e1 did, since HMC meets only through its small random-walk meeting step).

Why the marginals are exact: as in e1_check_coupling.py. Pullback runs the wrapped
kernel, pi~-invariant with its exact coupling, on log pi~(u) = log pi(T(u)) +
log|det J_T(u)|, with T a smooth bijection of R^d onto the open box; the one departure
is the round trip u = T^{-1}(T(u)) at each step (error below 1e-12 for |u| < 5 for both
warps in this folder's checks, larger where x - bound is near the float resolution of
the bound).

Run: PYTHONPATH=src at 785f08f:<this folder> python e2_check_coupling.py > e2_check_coupling.out

Result: 35 of 36 checks passed. product8 / gbox / MALA / near edge fails only on
met = 0.0 (stay and moves p-values 1.0), also with the points 1e-3 apart in u: from that
point the Gaussian-softplus MALA rejects every proposal (e2_c4_diag.out, section 5), so
no pair can meet. Every marginal test passed.
"""

from __future__ import annotations

import numpy as np
from common import BoxWarp, initial_for
from e2_common import GaussSoftplusBoxWarp, build_cases_e2

from telescopic import CoupledSampler, Target
from telescopic.sampler import KERNELS
from telescopic.testing import check_coupling
from telescopic.warps import Pullback

cases = {c.name: c for c in build_cases_e2()}
p8 = np.array([0.0, 1.0, 2.0, 1.0, 0.5, -1.5, 0.2, 3.5])
p8e = np.array([0.0, 1.0, 1e-3, 1e-3, 2.999, -1.0001, -0.999, 4.999])
points = {
    "upper2-gamma1.5": ([0.5], [0.6], [1.999], [1.998]),
    "product8": (
        p8,
        p8 + 0.05,
        p8e,
        p8e + np.array([0, 0, 1e-4, 1e-4, -1e-4, -1e-4, 1e-4, -1e-4]),
    ),
    "exp1": ([1.0], [1.2], [1e-3], [2e-3]),
    "truncnorm[1,inf)": ([1.5], [1.6], [1.001], [1.002]),
}
for name, (x, y, xe, ye) in points.items():
    case = cases[name]
    target = Target(case.lp, case.gr, vectorize=True)
    for arm in ("box", "gbox"):
        if arm == "box" and name in ("exp1", "truncnorm[1,inf)"):
            continue  # checked in e1 for MALA; the box arm's other kernels below
        for kn in ("rwmh", "mala", "hmc"):
            warp = (
                BoxWarp(case.lower, case.upper, one_bound="softplus")
                if arm == "box"
                else GaussSoftplusBoxWarp(case.lower, case.upper)
            )
            s = CoupledSampler(
                case.lp,
                initial_for(case),
                grad=case.gr,
                vectorize=True,
                kernel=Pullback(KERNELS[kn](), warp),
                check_grad=False,
                rng=20261103,
            )
            s.tune()
            for label, a, b in (("interior", x, y), ("near edge", xe, ye)):
                a = np.asarray(a, float)
                if kn == "hmc":
                    b = warp.u_to_x(warp.x_to_u(a[None, :]) + 1e-4)[0]
                rep = check_coupling(
                    s.kernel, target, a, np.asarray(b, float), n=20_000, rng=20261211
                )
                print(f"{name:17s} {arm:5s} {kn:5s} {label:9s} passed={rep.passed()}", flush=True)
                if not rep.passed():
                    print(rep)

# Supplementary, added after product8 / gbox / mala / near edge returned met = 0.0 with
# stay and moves p-values 1.0: the same check with the second point 1e-3 from the first
# in u (the near-edge points of the 8-d product are up to 0.1 apart in u).
case = cases["product8"]
target = Target(case.lp, case.gr, vectorize=True)
warp = GaussSoftplusBoxWarp(case.lower, case.upper)
s = CoupledSampler(
    case.lp,
    initial_for(case),
    grad=case.gr,
    vectorize=True,
    kernel=Pullback(KERNELS["mala"](), warp),
    check_grad=False,
    rng=20261103,
)
s.tune()
ua, ub = warp.x_to_u(p8e[None, :])[0], warp.x_to_u((p8e + points["product8"][3] - p8e)[None, :])[0]
print("product8 near-edge points in u:", np.round(ua, 3).tolist(), "and", np.round(ub, 3).tolist())
b = warp.u_to_x(warp.x_to_u(p8e[None, :]) + 1e-3)[0]
rep = check_coupling(s.kernel, target, p8e, b, n=20_000, rng=20261211)
print(
    f"product8          gbox  mala  near edge, second point 1e-3 away in u: passed={rep.passed()}"
)
print(rep)
