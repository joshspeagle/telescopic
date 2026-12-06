"""Shared pieces of experiment e3 (issue #224): seeds, the two initial distributions and the step cap.

Not a script; imported by the e3_*.py scripts (run with PYTHONPATH=<package at
8e67b3b>/src:<this folder>). The box warp, the seven targets of e1 and the counting
wrapper come unchanged from e1's common.py; the upper-only and product8 targets from
e2_common.py; both are copied into this folder unchanged.

The step cap generalizes e2_common.CappedPullback from MALA to HMC and to a constant c
other than 2; for MALA with c = 2 and I1 it computes the same step from the same draws.
"""

from __future__ import annotations

import numpy as np
from common import BoxWarp

from telescopic.kernels import HMC, MALA
from telescopic.warps import Pullback

TUNE_SEEDS = (20261301, 20261302, 20261303)
EVAL_SEEDS = (20261311, 20261312, 20261313, 20261314, 20261315)
CAP_POINTS = 100


def initial_for(case, scale: float = 1.0):
    """x = T_log(scale * u), u ~ N(0, I), with T_log the log-map BoxWarp: I1 is scale 1, I2 scale 2."""
    warp = BoxWarp(case.lower, case.upper)

    def init(rng: np.random.Generator) -> np.ndarray:
        return warp.u_to_x(scale * rng.standard_normal(case.ndim)[None, :])[0]

    return init


def lambda_max(warp, grad_x, xs, chol):
    """max over the points xs of the largest eigenvalue of C^T H(u) C, H the Hessian of -log pi~ on u.

    H by central differences of the u-gradient, step 1e-4 max(1, |u_k|), symmetrized;
    points where H is not finite are skipped (as e2_common.CappedPullback).
    """
    us = warp.x_to_u(xs)
    d = us.shape[1]

    def grad_u(u):
        x = warp.u_to_x(u)
        g = np.asarray(grad_x(x), float).reshape(-1, d)
        return warp.grad_x_to_grad_u(x, g)

    lam = 0.0
    for u in us:
        h = np.empty((d, d))
        for k in range(d):
            dk = 1e-4 * max(1.0, abs(u[k]))
            e = np.zeros(d)
            e[k] = dk
            g = grad_u(np.stack([u + e, u - e]))
            h[:, k] = -(g[0] - g[1]) / (2 * dk)
        h = (h + h.T) / 2
        if np.all(np.isfinite(h)):
            lam = max(lam, float(np.linalg.eigvalsh(chol.T @ h @ chol)[-1]))
    return lam


def tune_and_cap(sampler, grad_x, initial, seed, c=2.0):
    """Tune ``sampler`` (a Pullback of MALA or HMC), then set its step to min(eps, sqrt(c / lambda_max)).

    lambda_max over CAP_POINTS draws of ``initial`` with numpy.random.default_rng(seed).
    HMC keeps its cov, jitter and meeting step; its leapfrog count stays the package's
    rule ceil(1 / eps) (tuning leaves it unset), so a capped step lengthens the count and
    keeps the trajectory length about 1. The gradient rows count as setup.
    """
    sampler.tune()
    tuned = sampler.kernel
    inner, warp = tuned.kernel, tuned.warp
    eps, cov = float(inner.step_size), np.asarray(inner.cov, float)
    chol = np.linalg.cholesky(cov)
    gen = np.random.default_rng(seed)
    xs = np.array([initial(gen) for _ in range(CAP_POINTS)])
    lam = lambda_max(warp, grad_x, xs, chol)
    new_eps = eps if lam <= 0 else min(eps, float(np.sqrt(c / lam)))
    if isinstance(inner, MALA):
        new_inner = MALA(new_eps, cov=cov)
    elif isinstance(inner, HMC):
        new_inner = HMC(
            new_eps,
            inner._leapfrog._n_steps,
            cov=cov,
            jitter=inner.jitter,
            meeting_weight=inner.meeting_weight,
            meeting_scale=inner.meeting_scale,
        )
    else:
        raise TypeError(f"no step cap for {type(inner).__name__}")
    sampler.kernel = Pullback(new_inner, warp)
    return {
        "eps_tuned": eps,
        "eps": new_eps,
        "lam": lam,
        "c": c,
        "n_steps": getattr(new_inner, "n_steps", None),
    }
