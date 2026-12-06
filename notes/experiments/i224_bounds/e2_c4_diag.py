"""C4 of experiment e2 (issue #224): why MALA through the softplus box warp is slow on N(0,1) truncated to [1, inf).

Question. In e1, MALA through Pullback(BoxWarp(..., one_bound="softplus")) on the normal
truncated to [1, inf) was 3,071 times less efficient than the baseline, with 3 of 1,000
pairs unmet. What causes it?

Hypothesis (stated before this script ran, from the code): the pulled-back density
log pi~(u) = -(1 + softplus(u))^2 / 2 + log sigmoid(u) has curvature
kappa(u) = -d^2/du^2 log pi~(u) that tends to 0 as u -> -inf (an exponential tail, from
the nonzero density at the bound) and to 1 as u -> +inf (the target's own Gaussian
tail). MALA's tuning (cov from adaptive-Metropolis pilot chains, step by dual averaging
toward acceptance 0.574) is driven by the bulk and the flat left tail, and can return
B^2 = step^2 * cov with B^2 * kappa > 4 in the right tail, where the Langevin proposal of a
Gaussian overshoots (|1 - B^2 kappa / 2| > 1) into the left tail and is rejected because
the reverse proposal is improbable. Chains that start or wander far right then stall.

Design.
 1. Tune Pullback(MALA(), softplus BoxWarp) with CoupledSampler as e1 did, for the tuning
    seeds of e1 (20261101, 20261102) and of e2 (20261103, 20261104, 20261105); print step,
    cov, B^2 and the package's 100 pilot pairs (max_iter 10,000).
 2. The curvature profile kappa(u) by finite differences, and the single-chain MALA
    acceptance probability a(u) = E_z min(1, alpha) from u (4,000 normals per u, seed
    20261103), for the tuned kernel of seed 20261103.
 3. 1,000 lag-1 coupled pairs driven step by step with the tuned kernel's coupled_step
    (draws from numpy.random.default_rng(20261103), initial points from the e1 rule),
    up to 5,000 iterations. For pairs unmet at the end: u, x and the u-gradient of each
    chain, the initial x, and the chain's acceptances over the last 1,000 steps. The
    same pairs for the baseline (MALA tuned on x, the same seed).
 4. The check that removes the cause, with nothing else changed: the same tuned kernel
    with the step shrunk so that B^2 = 3.5 (< 4 / max kappa, max kappa from step 2) on
    the same 1,000 pairs; and the Gaussian-softplus transform x = lower + g(u),
    g(u) = u Phi(u) + phi(u), whose left tail in u is Gaussian, tuned by the package
    (seed 20261103), on the same pairs.

Run: PYTHONPATH=src at 785f08f:<this folder> python e2_c4_diag.py > e2_c4_diag.out

Result. The hypothesis holds. The package tunes B^2 = 5.23 to 5.72 on the u scale (5
tuning seeds) against 0.37 for base MALA on x; the u-curvature runs from 0 (left tail)
to a maximum of 1.22 (u = 1.59) and tends to 1 on the right, so B^2 kappa reaches 7.0,
past the Langevin stability limit 4. The acceptance probability from u falls to 0.0157
at u = 10, 4.2e-4 at u = 15 and 1.3e-8 at u = 20 (x = 21); a(u) < 0.01 from x = 11.25, which
the initial distribution x = 1 + e^u0 reaches with probability 0.0100. Of 1,000 coupled
pairs, the 3 unmet after 5,000 iterations each have one chain at x = 20.2 to 23.8 with 0
acceptances in its last 1,000 steps, which started there; the other chain moves (542 to
581 acceptances). Removing the cause, with nothing else changed, removes the failure:
step shrunk to B^2 = 3.5, max meeting time 14 (0 unmet); the step cap of
e2_common.CappedPullback (B^2 = 1.64), max 13; the Gaussian softplus (B^2 = 2.48 there),
max 10. A second, rarer mechanism: for 2 < B^2 kappa < 4 the proposal from u >= 50 lands
where x = 1 + softplus(u) rounds to 1 (u <= -36.74), log density -inf, so a(100) = 0 even
at B^2 = 2.9. The Gaussian softplus moves the problem rather than removing it: on
product8 near the bounds its lognormal coordinate has a u-gradient of 22.4, and none of
2,000 MALA steps from there moved (0.430 moved with the softplus).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import time
import warnings

import numpy as np
from common import BoxWarp, Counted, build_cases, initial_for
from e2_common import CappedPullback, GaussSoftplusBoxWarp, build_cases_e2

from telescopic import CoupledSampler, Target
from telescopic.kernels import MALA
from telescopic.testing import random_draws
from telescopic.warps import Pullback

CASE = next(c for c in build_cases() if c.name == "truncnorm[1,inf)")
N_PAIRS = 1000
N_ITER = 5000
SEED = 20261103


def tuned(kernel, seed, pilot=True):
    cnt = Counted(CASE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = CoupledSampler(
            cnt.lp, initial_for(CASE), grad=cnt.gr, vectorize=True, kernel=kernel, rng=seed
        )
        s.tune()
        pil = s.meeting_times(100, max_iter=10_000) if pilot else None
    return s.kernel, pil


def log_pi_u(u, warp):
    u = np.atleast_2d(np.asarray(u, float)).reshape(-1, 1)
    x = warp.u_to_x(u)
    return CASE.lp(x) + warp.log_det_jacobian(u)


def grad_u(u, warp):
    u = np.atleast_2d(np.asarray(u, float)).reshape(-1, 1)
    x = warp.u_to_x(u)
    return warp.grad_x_to_grad_u(x, CASE.gr(x))[:, 0]


def accept_prob(u0, b, warp, z):
    g0 = grad_u([u0], warp)[0]
    up = u0 + b * (b * g0 / 2 + z)
    gp = grad_u(up, warp)
    lp0 = log_pi_u([u0], warp)[0]
    lpp = log_pi_u(up, warp)
    zr = (u0 - up) / b - b * gp / 2  # the reverse move's normal
    la = lpp - lp0 + (z**2 - zr**2) / 2
    la = np.where(np.isfinite(la), la, -np.inf)
    return float(np.mean(np.exp(np.minimum(la, 0.0))))


def drive(kernel, warp, n_pairs, n_iter, seed, label):
    """Lag-1 coupled pairs, driven step by step; returns a summary of unmet pairs."""
    cnt = Counted(CASE)
    target = Target(cnt.lp, grad=cnt.gr, vectorize=True)
    gen = np.random.default_rng(seed)
    init = initial_for(CASE)
    x0 = np.array([init(gen) for _ in range(2 * n_pairs)])
    states = kernel.init_state(target, x0)
    sx, sy = states.take(np.arange(n_pairs)), states.take(np.arange(n_pairs, 2 * n_pairs))
    x_init = sx.x[:, 0].copy()
    sx, _ = kernel.step(target, sx, random_draws(n_pairs, gen))
    met = np.full(n_pairs, -1)
    acc_x = np.zeros(n_pairs)
    acc_y = np.zeros(n_pairs)
    t0 = time.time()
    for t in range(1, n_iter + 1):
        live = np.flatnonzero(met < 0)
        if not len(live):
            break
        ax, ay = sx.take(live), sy.take(live)
        nx, ny = kernel.coupled_step(target, ax, ay, random_draws(len(live), gen))
        if t > n_iter - 1000:
            acc_x[live] += np.any(nx.x != ax.x, axis=1)
            acc_y[live] += np.any(ny.x != ay.x, axis=1)
        sx.put(live, nx)
        sy.put(live, ny)
        now = np.all(nx.x == ny.x, axis=1)
        met[live[now]] = t
    unmet = np.flatnonzero(met < 0)
    tm = np.where(met < 0, np.inf, met)
    print(
        f"\n[{label}] {n_pairs} lag-1 pairs, {n_iter} iterations, {time.time() - t0:.1f} s: "
        f"meeting-time quantiles 50/90/99/99.9/max "
        f"{np.quantile(tm, [0.5, 0.9, 0.99, 0.999, 1.0], method='inverted_cdf').tolist()}, "
        f"unmet {len(unmet)}; log-density rows {sum(cnt.n_lp.values())}"
    )
    if len(unmet):
        print(
            "   pair  x_init(chain1)   x1        u1      grad_u1  acc1/1000   x2        u2      grad_u2  acc2/1000"
        )
        for i in unmet[:20]:
            xs = np.array([sx.x[i, 0], sy.x[i, 0]])
            us = warp.x_to_u(xs[:, None])[:, 0] if warp is not None else xs
            gs = grad_u(us, warp) if warp is not None else CASE.gr(xs[:, None])[:, 0]
            print(
                f"   {i:4d}  {x_init[i]:10.4g}  {xs[0]:9.4g} {us[0]:9.4g} {gs[0]:9.3g} "
                f"{acc_x[i]:6.0f}     {xs[1]:9.4g} {us[1]:9.4g} {gs[1]:9.3g} {acc_y[i]:6.0f}"
            )
    # x_init of met pairs by meeting time: is a slow pair one that started far right?
    slow = tm > np.quantile(tm, 0.99, method="inverted_cdf")
    print(
        f"   initial x of chain 1: median over all {np.median(x_init):.3g}, "
        f"over the slowest 1% (tau > q99) {np.median(x_init[slow]) if slow.any() else float('nan'):.3g}, "
        f"share with x_init > 5: all {np.mean(x_init > 5):.3f}, slowest 1% "
        f"{np.mean(x_init[slow] > 5) if slow.any() else float('nan'):.3f}"
    )
    return tm


def main():
    print(f"target {CASE.name}; numpy {np.__version__}")
    print(
        "\n1. Tuning: seed, step, cov, B^2 = step^2 cov, pilot meeting-time quantiles 50/90/99/max, pilot unmet"
    )
    kernels = {}
    for seed in (20261101, 20261102, 20261103, 20261104, 20261105):
        k, pil = tuned(
            Pullback(MALA(), BoxWarp(CASE.lower, CASE.upper, one_bound="softplus")), seed
        )
        kernels[seed] = k
        inner = k.kernel
        b2 = inner.step_size**2 * inner.cov[0, 0]
        q = np.quantile(pil, [0.5, 0.9, 0.99, 1.0], method="inverted_cdf")
        print(
            f"  {seed}: step {inner.step_size:.4f} cov {inner.cov[0, 0]:.4f} B^2 {b2:.3f} "
            f"pilot {q.tolist()} unmet {int(np.sum(~np.isfinite(pil)))}"
        )
    kb, pil = tuned(MALA(), SEED)
    print(
        f"  base (x scale), {SEED}: step {kb.step_size:.4f} cov {kb.cov[0, 0]:.4f} "
        f"B^2 {kb.step_size**2 * kb.cov[0, 0]:.3f} pilot "
        f"{np.quantile(pil, [0.5, 0.9, 0.99, 1.0], method='inverted_cdf').tolist()}"
    )

    k = kernels[SEED]
    warp = k.warp
    b = k.kernel.step_size * np.sqrt(k.kernel.cov[0, 0])
    print(
        f"\n2. Curvature and acceptance profile of the tuned kernel of seed {SEED} (B = {b:.4f}, B^2 = {b * b:.3f})"
    )
    print("   u        x          kappa(u)  B^2 kappa  grad_u     a(u)")
    z = np.random.default_rng(SEED).standard_normal(4000)
    hstep = 1e-3
    kmax = 0.0
    for u in (
        -30,
        -20,
        -10,
        -5,
        -3,
        -2,
        -1,
        -0.5,
        0,
        0.5,
        1,
        1.5,
        2,
        2.5,
        3,
        4,
        5,
        6,
        8,
        10,
        15,
        20,
    ):
        lp = log_pi_u([u - hstep, u, u + hstep], warp)
        kap = -(lp[0] - 2 * lp[1] + lp[2]) / hstep**2
        kmax = max(kmax, kap)
        x = warp.u_to_x(np.array([[u]]))[0, 0]
        print(
            f"   {u:6.1f} {x:10.5g} {kap:9.4f} {b * b * kap:9.3f} {grad_u([u], warp)[0]:10.4g} "
            f"{accept_prob(u, b, warp, z):9.3g}"
        )
    ug = np.linspace(-30, 40, 7001)
    lp = log_pi_u(ug, warp)
    kap = -(lp[2:] - 2 * lp[1:-1] + lp[:-2]) / (ug[1] - ug[0]) ** 2
    print(
        f"   max kappa on [-30, 40] (grid 0.01): {np.nanmax(kap):.4f} at u = {ug[1:-1][np.nanargmax(kap)]:.2f}; 4 / max kappa = {4 / np.nanmax(kap):.3f}"
    )
    # Stationary mass where a(u) < 0.01
    probs = np.array([accept_prob(u, b, warp, z[:1000]) for u in np.arange(-5, 12, 0.25)])
    bad = np.arange(-5, 12, 0.25)[probs < 0.01]
    print(f"   grid points in [-5, 12) (step 0.25) with a(u) < 0.01: {bad.tolist()}")
    if len(bad):
        x_bad = warp.u_to_x(np.array([[bad.min()]]))[0, 0]
        from scipy import stats

        tn = stats.truncnorm(1.0, np.inf)
        print(
            f"   x at the first such u: {x_bad:.4g}; P_target(x > that) = {tn.sf(x_bad):.3g}; "
            f"P_init(x > that) = {stats.norm.sf(np.log(x_bad - 1)):.3g} (x = 1 + e^u0, u0 ~ N(0,1))"
        )

    print("\n   a(u) for other values of B^2 (same normals, the softplus warp):")
    for b2 in (2.0, 2.9, 3.5, 4.0, 4.5, 5.0, b * b):
        print(
            f"   B^2 = {b2:.2f}: "
            + " ".join(
                f"a({u})={accept_prob(u, np.sqrt(b2), warp, z):.3g}"
                for u in (2, 5, 10, 20, 50, 100)
            )
        )
    grid = np.linspace(-45, -30, 1501)
    rounded = grid[warp.u_to_x(grid[:, None])[:, 0] == 1.0].max()
    print(
        f"   x = 1 + softplus(u) rounds to the bound 1 (log density -inf) for u <= {rounded:.2f}"
    )

    print("\n3. Coupled pairs, the tuned kernels as they are")
    drive(kb, None, N_PAIRS, N_ITER, SEED, "base MALA on x")
    drive(k, warp, N_PAIRS, N_ITER, SEED, "softplus MALA, tuned step")

    print("\n4. Checks that remove the cause")
    inner = k.kernel
    step35 = float(np.sqrt(3.5 / inner.cov[0, 0]))
    k35 = Pullback(MALA(step35, cov=inner.cov), warp)
    print(f"   softplus, step shrunk to {step35:.4f} so that B^2 = 3.5 (cov unchanged)")
    drive(k35, warp, N_PAIRS, N_ITER, SEED, "softplus MALA, B^2 = 3.5")
    kg, pil = tuned(Pullback(MALA(), GaussSoftplusBoxWarp(CASE.lower, CASE.upper)), SEED)
    print(
        f"   Gaussian softplus: step {kg.kernel.step_size:.4f} cov {kg.kernel.cov[0, 0]:.4f} "
        f"B^2 {kg.kernel.step_size**2 * kg.kernel.cov[0, 0]:.3f}; pilot "
        f"{np.quantile(pil, [0.5, 0.9, 0.99, 1.0], method='inverted_cdf').tolist()}"
    )
    drive(kg, kg.warp, N_PAIRS, N_ITER, SEED, "Gaussian-softplus MALA, tuned by the package")
    cnt = Counted(CASE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = CoupledSampler(
            cnt.lp,
            initial_for(CASE),
            grad=cnt.gr,
            vectorize=True,
            kernel=Pullback(MALA(), warp),
            rng=SEED,
        )
        kc, info = CappedPullback(warp, SEED).tune_and_cap(s, cnt.lp, cnt.gr, initial_for(CASE))
    print(
        f"   step cap (e2_common.CappedPullback): step {info['eps_tuned']:.4f} -> {info['eps']:.4f}, "
        f"lambda_max {info['lam']:.3f}, B^2 {info['eps'] ** 2 * kc.kernel.cov[0, 0]:.3f}"
    )
    drive(kc, warp, N_PAIRS, N_ITER, SEED, "softplus MALA, step cap")

    print(
        "\n5. The Gaussian softplus elsewhere: one MALA step from a point near the bounds of product8"
    )
    p8 = next(c for c in build_cases_e2() if c.name == "product8")
    p8e = np.array([0.0, 1.0, 1e-3, 1e-3, 2.999, -1.0001, -0.999, 4.999])
    t8 = Target(p8.lp, grad=p8.gr, vectorize=True)
    for w8 in (
        BoxWarp(p8.lower, p8.upper, one_bound="softplus"),
        GaussSoftplusBoxWarp(p8.lower, p8.upper),
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s8 = CoupledSampler(
                p8.lp,
                initial_for(p8),
                grad=p8.gr,
                vectorize=True,
                kernel=Pullback(MALA(), w8),
                check_grad=False,
                rng=SEED,
            )
            s8.tune()
        st = s8.kernel.init_state(t8, np.repeat(p8e[None], 2000, 0))
        new, _ = s8.kernel.step(t8, st, random_draws(2000, SEED))
        u8 = w8.x_to_u(p8e[None])[0]
        g8 = w8.grad_x_to_grad_u(p8e[None], p8.gr(p8e[None]))[0]
        print(
            f"   {type(w8).__name__}: B^2 per coordinate "
            f"{np.round(s8.kernel.kernel.step_size**2 * np.diag(s8.kernel.kernel.cov), 2).tolist()}; "
            f"u {np.round(u8, 2).tolist()}; grad_u {np.round(g8, 2).tolist()}; "
            f"share of 2,000 steps that moved {np.mean(np.any(new.x != st.x, axis=1)):.3f}"
        )


if __name__ == "__main__":
    main()
