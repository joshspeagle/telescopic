"""check_coupling for Pullback(kernel, BoxWarp) (experiment e1, issue #224).

Question. Does each coupled step run through the box transform pass the package's
check_coupling (marginals against the uncoupled step, staying together after meeting)?

Design. For RandomWalk, MALA and HMC, tuned by CoupledSampler.tune (tuning seed
20261101) inside Pullback with the log/logit BoxWarp, and for MALA with the softplus
variant, on Exp(1), Beta(2, 5), Beta(0.5, 0.5) and the 3-d product: check_coupling with
n = 20,000 pairs from two close starting points in x (seed 20261201), and from a point
near an edge of the support (for HMC, the second point 1e-4 from the first in u,
within its meeting step's scale).

Why the marginals are exact. Pullback runs the wrapped kernel, which is pi~-invariant
with its own exact coupling, on log pi~(u) = log pi(T(u)) + log|det J_T(u)|; T is a
smooth bijection of R^d onto the open box, so the image under T of a pi~-invariant
kernel is pi-invariant, and the pair's coupling is the image of the u-coupling. The
one departure is Pullback's storage of x: it recomputes u = T^{-1}(x) each step, so a
state is perturbed by the round-trip error measured in e1_numerics.out (d), which is
below 1e-7 for |u| < 20 and reaches 1e-3 at |u| = 30 for x = 1 + e^u and the logit.

Run: PYTHONPATH=src:<this folder> python e1_check_coupling.py > e1_check_coupling.out
"""

from __future__ import annotations

import numpy as np
from common import BoxWarp, build_cases, initial_for

from telescopic import CoupledSampler, Target
from telescopic.sampler import KERNELS
from telescopic.testing import check_coupling
from telescopic.warps import Pullback

cases = {c.name: c for c in build_cases()}
points = {
    "exp1": ([1.0], [1.2], [1e-3], [2e-3]),
    "beta2,5": ([0.3], [0.32], [0.98], [0.985]),
    "beta0.5,0.5": ([0.5], [0.52], [1e-6], [2e-6]),
    "product3": ([0.0, 1.0, 1.0], [0.1, 1.1, 1.1], [0.0, 1e-3, 3.99], [0.05, 1.2e-3, 3.992]),
}
arms = [(kn, "log") for kn in ("rwmh", "mala", "hmc")] + [("mala", "softplus")]
for name, (x, y, xe, ye) in points.items():
    case = cases[name]
    target = Target(case.lp, case.gr, vectorize=True)
    for kn, ob in arms:
        if ob == "softplus" and name.startswith("beta"):
            continue
        kernel = Pullback(KERNELS[kn](), BoxWarp(case.lower, case.upper, one_bound=ob))
        s = CoupledSampler(
            case.lp,
            initial_for(case),
            grad=case.gr,
            vectorize=True,
            kernel=kernel,
            check_grad=False,
            rng=20261101,
        )
        s.tune()
        for label, a, b in (("interior", x, y), ("near edge", xe, ye)):
            if kn == "hmc":
                # HMC meets only through its random-walk meeting step, whose scale is
                # 1e-3 in u: start the second point 1e-4 away from the first in u.
                w = kernel.warp
                b = w.u_to_x(w.x_to_u(np.array([a])) + 1e-4)[0]
            rep = check_coupling(s.kernel, target, a, b, n=20_000, rng=20261201)
            print(f"{name:12s} {kn:5s} {ob:8s} {label:9s} passed={rep.passed()}")
            if not rep.passed():
                print(rep)
