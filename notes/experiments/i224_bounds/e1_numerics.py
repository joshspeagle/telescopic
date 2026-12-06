"""Q5 of experiment e1 (issue #224): the numerics of the box transform.

Question. How often does float64 put x = T(u) exactly on a bound, what does the
pulled-back log density log pi(T(u)) + log|det J(u)| do there on each target, does the
log-Jacobian need a stable form, and do BoxWarp's log-Jacobian and gradient map agree
with finite differences?

Design. (a) Central finite differences (step 1e-6) of the pulled-back log density on
each target of common.build_cases at 200 points u ~ N(0, 2^2 I) (seed 20261101),
against grad_x_to_grad_u; and of log|det J| against the log of the finite-difference
Jacobian diagonal. (b) For each kind of bound, the |u| beyond which T(u) rounds to the
bound, and the target probability of that region, computed from the exact
distribution of x. (c) The pulled-back log density at u = -800, -40, 0, 40, 800 per
target, with the targets' log densities as written (strict support check, -inf on the
bound) and, for Beta(0.5, 0.5), with a log density that does not check its support
(scipy.stats.beta.logpdf, +inf at the edges); stable and naive log-Jacobians.
(d) The round-trip error |x_to_u(u_to_x(u)) - u| that Pullback incurs because it stores
x and recomputes u each step. (e) One Pullback step from a state stored exactly on a
bound with a finite log density, to see what the kernel does with u = -inf.

Result. (a) grad_x_to_grad_u agrees with finite differences of the pulled-back log
density to <= 9e-9 relative on six targets and 5.6e-6 on hier2 (points with tau = e^-4,
where the difference quotient itself loses digits); log|det J| to <= 1.3e-8.
(b) x = T(u) lands exactly on a bound at u = -745 for x = e^u (no target mass there), and
at |u| = 36.7 to 38.5 wherever the bound is not 0 or an upper bound is involved; the
largest target mass of such a region is 9.5e-9 (Beta(0.5, 0.5), upper edge).
(c) With log densities that return -inf on the bound, the pulled-back density is -inf
there (a rejection, truncating u at |u| ~ 37). With a log density that does not check its
support (scipy's beta(.5, .5).logpdf is +inf at 0 and 1), the stable log-Jacobian gives
+inf at u = 40 and the naive log s + log(1 - s) gives NaN: neither is acceptable, so the
pulled-back target should return -inf whenever T(u) is not strictly inside the box; the
stable form is needed only to keep log|det J| finite where x is still inside.
(d) Pullback stores x and recomputes u = T^{-1}(x): the round trip is exact for x = e^u
and loses 3e-8 at |u| = 20 and 1e-3 at |u| = 30 for x = 1 + e^u and the logit.
(e) A state stored exactly on a bound with a finite log density gives u = -inf, and
Pullback(RandomWalk) rejects every proposal from it: the chain never moves.

Run: PYTHONPATH=src:<this folder> python e1_numerics.py > e1_numerics.out
"""

from __future__ import annotations

import warnings

import numpy as np
from common import BoxWarp, build_cases
from scipy import stats

from telescopic import Target
from telescopic.kernels import RandomWalk, State
from telescopic.testing import random_draws
from telescopic.warps import Pullback

rng = np.random.default_rng(20261101)
cases = build_cases()


def lp_u(case, warp, u):
    x = warp.u_to_x(u)
    with np.errstate(all="ignore"):
        return case.lp(x) + warp.log_det_jacobian(u)


print("(a) finite differences, 200 points u ~ N(0, 4 I), step 1e-6")
print(f"{'target':18s} {'max rel err grad_u':>20s} {'max abs err logdet':>20s}")
for case in cases:
    warp = BoxWarp(case.lower, case.upper)
    d = case.ndim
    u = 2.0 * rng.standard_normal((200, d))
    x = warp.u_to_x(u)
    g = warp.grad_x_to_grad_u(x, case.gr(x))
    eps = 1e-6
    fd = np.zeros_like(u)
    jac = np.zeros_like(u)
    for j in range(d):
        e = np.zeros(d)
        e[j] = eps
        fd[:, j] = (lp_u(case, warp, u + e) - lp_u(case, warp, u - e)) / (2 * eps)
        jac[:, j] = (warp.u_to_x(u + e)[:, j] - warp.u_to_x(u - e)[:, j]) / (2 * eps)
    rel = np.max(np.abs(fd - g) / (1 + np.abs(g)))
    ld = np.max(np.abs(np.log(np.abs(jac)).sum(1) - warp.log_det_jacobian(u)))
    print(f"{case.name:18s} {rel:20.2e} {ld:20.2e}")

print()
print("(b) where T(u) rounds onto a bound in float64, and the target mass there")
grid = np.linspace(0, 800, 800001)


def first_on(warp, sign, bound):
    u = np.zeros((len(grid), warp.ndim))
    u[:, 0] = sign * grid
    x = warp.u_to_x(u)[:, 0]
    hit = np.nonzero(x == bound)[0]
    return sign * grid[hit[0]] if len(hit) else None


rows = [
    (
        "lower 0, x = e^u",
        BoxWarp([0.0], [np.inf]),
        -1,
        0.0,
        "Exp(1)",
        lambda e: stats.expon.cdf(e),
    ),
    (
        "lower 0, x = e^u",
        BoxWarp([0.0], [np.inf]),
        -1,
        0.0,
        "Gamma(1.5)",
        lambda e: stats.gamma(1.5).cdf(e),
    ),
    (
        "lower 1, x = 1 + e^u",
        BoxWarp([1.0], [np.inf]),
        -1,
        1.0,
        "TN[1,inf)",
        lambda e: stats.truncnorm(1, np.inf).cdf(1 + e),
    ),
    (
        "(0,1), lower edge",
        BoxWarp([0.0], [1.0]),
        -1,
        0.0,
        "Beta(.5,.5)",
        lambda e: stats.beta(0.5, 0.5).cdf(e),
    ),
    (
        "(0,1), upper edge",
        BoxWarp([0.0], [1.0]),
        1,
        1.0,
        "Beta(.5,.5)",
        lambda e: stats.beta(0.5, 0.5).sf(1 - e),
    ),
    (
        "(0,1), upper edge",
        BoxWarp([0.0], [1.0]),
        1,
        1.0,
        "Beta(2,5)",
        lambda e: stats.beta(2, 5).sf(1 - e),
    ),
    (
        "(-2,4), lower edge",
        BoxWarp([-2.0], [4.0]),
        -1,
        -2.0,
        "6Beta(3,3)-2",
        lambda e: stats.beta(3, 3).cdf(e / 6),
    ),
    (
        "(-2,4), upper edge",
        BoxWarp([-2.0], [4.0]),
        1,
        4.0,
        "6Beta(3,3)-2",
        lambda e: stats.beta(3, 3).sf(1 - e / 6),
    ),
]
print(
    f"{'map':24s} {'target':14s} {'u where x == bound':>20s} {'x-distance there':>18s} {'target mass':>12s}"
)
for label, warp, sign, bound, tname, mass in rows:
    u0 = first_on(warp, sign, bound)
    # The largest distance from the bound that still rounds onto it: the last u before u0.
    u_prev = u0 - sign * 1e-3
    dist = abs(warp.u_to_x(np.array([[u_prev]]))[0, 0] - bound)
    print(f"{label:24s} {tname:14s} {u0:20.3f} {dist:18.2e} {mass(dist):12.2e}")

print()
print("(c) pulled-back log density at extreme u (stable / naive log-Jacobian)")
us = np.array([-800.0, -40.0, 0.0, 40.0, 800.0])
for case in cases:
    for stable in (True, False):
        warp = BoxWarp(case.lower, case.upper, stable=stable)
        u = np.zeros((len(us), case.ndim))
        for j in range(case.ndim):
            u[:, :] = 0.0
            u[:, j] = us
            vals = lp_u(case, warp, u)
            print(
                f"{case.name:18s} coord {j} {'stable' if stable else 'naive ':6s} "
                + " ".join(f"{v:12.4g}" for v in vals)
            )
print("Beta(0.5, 0.5) with log_prob = scipy.stats.beta(.5, .5).logpdf (no support check):")
for stable in (True, False):
    warp = BoxWarp([0.0], [1.0], stable=stable)
    u = us[:, None]
    with np.errstate(all="ignore"):
        vals = stats.beta(0.5, 0.5).logpdf(warp.u_to_x(u)[:, 0]) + warp.log_det_jacobian(u)
    print(f"  {'stable' if stable else 'naive ':6s} " + " ".join(f"{v:12.4g}" for v in vals))
print(
    "  exact log density of u = logit x at the same u: "
    + " ".join(
        f"{v:12.4g}"
        for v in (-0.5 * np.logaddexp(0, us) - 0.5 * np.logaddexp(0, -us) - np.log(np.pi))
    )
)

print()
print("(d) Pullback stores x and recomputes u: round-trip error |x_to_u(u_to_x(u)) - u|")
for label, warp in (
    ("x = e^u", BoxWarp([0.0], [np.inf])),
    ("x = 1 + e^u", BoxWarp([1.0], [np.inf])),
    ("x = sigmoid(u)", BoxWarp([0.0], [1.0])),
    ("x = -2 + 6 sigmoid(u)", BoxWarp([-2.0], [4.0])),
):
    for uu in (-40.0, -30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0, 40.0):
        u = np.array([[uu]])
        with np.errstate(all="ignore"):
            err = abs(warp.x_to_u(warp.u_to_x(u))[0, 0] - uu)
        print(f"  {label:22s} u = {uu:6.1f}: {err:.2e}")

print()
print("(e) one Pullback(RandomWalk) step from x stored exactly on a bound")


def lp_closed(x):
    # Truncated normal on [1, inf) whose log density is finite on the bound itself.
    x = np.asarray(x)[:, 0]
    return np.where(x >= 1.0, -0.5 * x**2, -np.inf)


target = Target(lp_closed, vectorize=True)
kernel = Pullback(RandomWalk(np.eye(1)), BoxWarp([1.0], [np.inf]))
x0 = np.array([[1.0], [1.5]])
state = State(x0, lp_closed(x0), None, {})
try:
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        draws = random_draws(2, rng=1)
        new, acc = kernel.step(target, state, draws)
    print(
        "  new x:",
        new.x.ravel().tolist(),
        "log_prob:",
        new.log_prob.tolist(),
        "accept:",
        acc.tolist(),
        "warnings:",
        [str(m.message)[:100] for m in w],
    )
except (ValueError, RuntimeError, FloatingPointError) as exc:  # report, do not hide
    print("  raised", type(exc).__name__, str(exc)[:200])
