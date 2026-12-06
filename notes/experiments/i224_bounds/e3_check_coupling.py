"""check_coupling for the capped kernels of e3 (issue #224): Pullback(MALA or HMC with a capped step, softplus BoxWarp).

Question. The cap changes only the step of a package kernel (and, for HMC, the leapfrog
count ceil(1/eps) that follows from it), so it adds no new coupled step. Do the capped
kernels still pass check_coupling (marginals against the uncoupled step, staying
together after meeting) on the targets where the cap changes the step most?

Design. exp1, truncnorm[1,inf) and product8; MALA and HMC tuned by CoupledSampler.tune
with tuning seed 20261301 and capped by e3_common.tune_and_cap (c = 2, I1);
check_coupling with n = 20,000 pairs (seed 20261311) from two close interior points and
from a point near a bound (for HMC the second point 1e-4 from the first in u, as e1 and
e2 did, since HMC meets only through its small random-walk meeting step).

Why the marginals are exact: Pullback runs the wrapped kernel, pi~-invariant with its
exact coupling for any fixed step, on log pi~(u) = log pi(T(u)) + log|det J_T(u)|; the
cap fixes the step before any run, from the tuning seed's own draws, so the kernel of
every run is a fixed MALA or HMC kernel (as e1_check_coupling.py and
e2_check_coupling.py argue for the uncapped box arm).

Run: PYTHONPATH=src at 8e67b3b:<this folder> python e3_check_coupling.py > e3_check_coupling.out

Result: 12 of 12 checks passed (11 CPU seconds).
"""

from __future__ import annotations

import time

import numpy as np
from common import BoxWarp
from e2_common import build_cases_e2
from e3_common import initial_for, tune_and_cap

from telescopic import CoupledSampler, Target
from telescopic.sampler import KERNELS
from telescopic.testing import check_coupling
from telescopic.warps import Pullback

c0 = time.process_time()
cases = {c.name: c for c in build_cases_e2()}
p8 = np.array([0.0, 1.0, 2.0, 1.0, 0.5, -1.5, 0.2, 3.5])
p8e = np.array([0.0, 1.0, 1e-3, 1e-3, 2.999, -1.0001, -0.999, 4.999])
points = {
    "exp1": ([1.0], [1.2], [1e-3], [2e-3]),
    "truncnorm[1,inf)": ([1.5], [1.6], [1.001], [1.002]),
    "product8": (
        p8,
        p8 + 0.05,
        p8e,
        p8e + np.array([0, 0, 1e-4, 1e-4, -1e-4, -1e-4, 1e-4, -1e-4]),
    ),
}
n_pass = n_all = 0
for name, (x, y, xe, ye) in points.items():
    case = cases[name]
    target = Target(case.lp, case.gr, vectorize=True)
    for kn in ("mala", "hmc"):
        warp = BoxWarp(case.lower, case.upper, one_bound="softplus")
        init = initial_for(case)
        s = CoupledSampler(
            case.lp,
            init,
            grad=case.gr,
            vectorize=True,
            kernel=Pullback(KERNELS[kn](), warp),
            check_grad=False,
            rng=20261301,
        )
        info = tune_and_cap(s, case.gr, init, 20261301, 2.0)
        print(
            f"{name:17s} {kn:5s} cap: step {info['eps_tuned']:.4f} -> {info['eps']:.4f}, "
            f"lambda_max {info['lam']:.3g}, n_steps {info['n_steps']}"
        )
        for label, a, b in (("interior", x, y), ("near edge", xe, ye)):
            a = np.asarray(a, float)
            if kn == "hmc":
                b = warp.u_to_x(warp.x_to_u(a[None, :]) + 1e-4)[0]
            rep = check_coupling(s.kernel, target, a, np.asarray(b, float), n=20_000, rng=20261311)
            n_all += 1
            n_pass += bool(rep.passed())
            print(f"{name:17s} {kn:5s} {label:9s} passed={rep.passed()} {rep}", flush=True)
print(f"{n_pass} of {n_all} checks passed; CPU seconds {time.process_time() - c0:.0f}")
