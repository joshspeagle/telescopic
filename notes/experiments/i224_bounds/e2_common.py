"""Shared pieces of experiment e2 (issue #224): the new targets, the seeds, and the Gaussian-softplus warp of C4.

Not a script; imported by the e2_*.py scripts (run with PYTHONPATH=src at 785f08f:<this
folder>). The box warp, the seven targets of e1, the counting wrapper and the
control-variate procedure come unchanged from e1's common.py in this folder.
"""

from __future__ import annotations

import numpy as np
from common import BoxWarp, _make, _moment, _tail, build_cases
from scipy import special, stats

TUNE_SEEDS = (20261103, 20261104, 20261105)
EVAL_SEEDS = (20261211, 20261212, 20261213, 20261214, 20261215)


def _below(j, c):
    return lambda x: (x[:, j] < c).astype(float)


def upper_case():
    """x = 2 - y, y ~ Gamma(1.5): bounded above at 2 only."""
    a = 1.5
    return _make(
        "upper2-gamma1.5",
        [-np.inf],
        [2.0],
        lambda x: (a - 1) * np.log(2 - x[:, 0]) - (2 - x[:, 0]),
        lambda x: -(a - 1) / (2 - x) + 1.0,
        [
            ("E x", _moment(0, 1), 2 - a),
            ("E x^2", _moment(0, 2), 4 - 4 * a + a * (a + 1)),
            ("P x<-2", _below(0, -2.0), float(special.gammaincc(a, 4.0))),
        ],
    )


def product8_case():
    """Eight independent coordinates: two free, two lower-only, two upper-only, two two-bound.

    x0 ~ N(0, 1); x1 ~ N(1, 4); x2 ~ Gamma(2) on (0, inf); x3 ~ LogNormal(0, 1) on
    (0, inf); x4 = 3 - Gamma(2.5) on (-inf, 3); x5 ~ N(0, 1) truncated to (-inf, -1];
    x6 = -1 + 4 Beta(2, 5) on (-1, 3); x7 ~ Uniform(2, 5).
    """
    inf = np.inf
    lower = [-inf, -inf, 0.0, 0.0, -inf, -inf, -1.0, 2.0]
    upper = [inf, inf, inf, inf, 3.0, -1.0, 3.0, 5.0]

    def lp(x):
        lx3 = np.log(x[:, 3])
        y6 = (x[:, 6] + 1) / 4
        return (
            -0.5 * x[:, 0] ** 2
            - 0.125 * (x[:, 1] - 1) ** 2
            + np.log(x[:, 2])
            - x[:, 2]
            - lx3
            - 0.5 * lx3**2
            + 1.5 * np.log(3 - x[:, 4])
            - (3 - x[:, 4])
            - 0.5 * x[:, 5] ** 2
            + np.log(y6)
            + 4 * np.log1p(-y6)
            + 0.0 * x[:, 7]
        )

    def gr(x):
        lx3 = np.log(x[:, 3])
        y6 = (x[:, 6] + 1) / 4
        return np.column_stack(
            [
                -x[:, 0],
                -0.25 * (x[:, 1] - 1),
                1 / x[:, 2] - 1,
                -(1 + lx3) / x[:, 3],
                -1.5 / (3 - x[:, 4]) + 1,
                -x[:, 5],
                (1 / y6 - 4 / (1 - y6)) / 4,
                np.zeros(len(x)),
            ]
        )

    tn = stats.truncnorm(1.0, inf)  # x5 = -tn
    b25 = stats.beta(2, 5)
    eb, eb2 = 2 / 7, 6 / 56
    st = [
        ("E x0", _moment(0, 1), 0.0),
        ("E x0^2", _moment(0, 2), 1.0),
        ("P x0>2", _tail(0, 2.0), float(stats.norm.sf(2.0))),
        ("E x1", _moment(1, 1), 1.0),
        ("E x1^2", _moment(1, 2), 5.0),
        ("P x1>4", _tail(1, 4.0), float(stats.norm.sf(1.5))),
        ("E x2", _moment(2, 1), 2.0),
        ("E x2^2", _moment(2, 2), 6.0),
        ("P x2>5", _tail(2, 5.0), float(special.gammaincc(2.0, 5.0))),
        ("E x3", _moment(3, 1), float(np.exp(0.5))),
        ("E x3^2", _moment(3, 2), float(np.exp(2.0))),
        ("P x3>5", _tail(3, 5.0), float(stats.norm.sf(np.log(5.0)))),
        ("E x4", _moment(4, 1), 0.5),
        ("E x4^2", _moment(4, 2), 9 - 6 * 2.5 + 2.5 * 3.5),
        ("P x4>2.5", _tail(4, 2.5), float(special.gammainc(2.5, 0.5))),
        ("E x5", _moment(5, 1), -float(tn.mean())),
        ("E x5^2", _moment(5, 2), float(tn.moment(2))),
        ("P x5<-2", _below(5, -2.0), float(tn.sf(2.0))),
        ("E x6", _moment(6, 1), -1 + 4 * eb),
        ("E x6^2", _moment(6, 2), 1 - 8 * eb + 16 * eb2),
        ("P x6>1.4", _tail(6, 1.4), float(b25.sf(0.6))),
        ("E x7", _moment(7, 1), 3.5),
        ("E x7^2", _moment(7, 2), 13.0),
        ("P x7>4.7", _tail(7, 4.7), 0.1),
    ]
    return _make("product8", lower, upper, lp, gr, st)


def build_cases_e2():
    """The seven targets of e1, then the upper-only target and the 8-dimensional product."""
    return [*build_cases(), upper_case(), product8_case()]


# ---------------------------------------------------------------- C4: Gaussian softplus


def _log_g(u):
    # log g(u), g(u) = u Phi(u) + phi(u) (the integral of Phi). For u < 0,
    # g = phi(u) (1 - t M(t)) with t = -u and M(t) = Phi(-t)/phi(t) = sqrt(pi/2) erfcx(t/sqrt 2).
    u = np.asarray(u, float)
    out = np.empty_like(u)
    neg = u < 0
    t = -u[neg]
    log_phi = -0.5 * t**2 - 0.5 * np.log(2 * np.pi)
    out[neg] = log_phi + np.log1p(-t * np.sqrt(np.pi / 2) * special.erfcx(t / np.sqrt(2)))
    up = u[~neg]
    out[~neg] = np.log(up * special.ndtr(up) + np.exp(-0.5 * up**2) / np.sqrt(2 * np.pi))
    return out


def _g_inv(y):
    # Newton on log g(u) = log y, d log g / du = Phi(u) / g(u); start from u = y for
    # y >= 1 and from the tail approximation g ~ phi(u)/u^2 otherwise.
    y = np.asarray(y, float)
    ly = np.log(y)
    u = np.where(y >= 1, y, -np.sqrt(np.maximum(-2 * ly - np.log(2 * np.pi), 1.0)))
    for _ in range(60):
        lg = _log_g(u)
        d = np.exp(special.log_ndtr(u) - lg)
        step = (lg - ly) / d
        u = u - step
        if np.all(np.abs(step) <= 1e-14 * (1 + np.abs(u))):
            break
    return u


class GaussSoftplusBoxWarp(BoxWarp):
    r"""BoxWarp with ``x = lower + g(u)`` (or ``upper - g(u)``) for one bound, ``g(u) = u Phi(u) + phi(u)``.

    ``g' = Phi``, so ``log|det J| = log Phi(u)`` per one-bound coordinate, and a density
    that is nonzero at the bound pulls back to a Gaussian, not an exponential, left tail
    in u; for u -> +inf, g(u) = u + o(1), as softplus. Two bounds: the scaled logit of
    BoxWarp.
    """

    def __init__(self, lower, upper):
        super().__init__(lower, upper, one_bound="log")

    def u_to_x(self, u):
        u = np.atleast_2d(np.asarray(u, dtype=np.float64))
        x = super().u_to_x(u)
        for c, sign, ref in ((self.low_only, 1.0, self.lower), (self.up_only, -1.0, self.upper)):
            if c.any():
                x[:, c] = ref[c] + sign * np.exp(_log_g(u[:, c]))
        return x

    def x_to_u(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        u = super().x_to_u(x)
        with np.errstate(divide="ignore", invalid="ignore"):
            for c, y in (
                (self.low_only, x[:, self.low_only] - self.lower[self.low_only]),
                (self.up_only, self.upper[self.up_only] - x[:, self.up_only]),
            ):
                if c.any():
                    ok = y > 0
                    out = np.full(y.shape, -np.inf)
                    out[ok] = _g_inv(y[ok])
                    u[:, c] = out
        return u

    def log_det_jacobian(self, u):
        u = np.atleast_2d(np.asarray(u, dtype=np.float64))
        out = np.zeros(len(u))
        one = self.low_only | self.up_only
        if one.any():
            out += special.log_ndtr(u[:, one]).sum(axis=1)
        if self.both.any():
            c = self.both
            uc = u[:, c]
            out += (np.log(self.width[c]) - np.logaddexp(0, uc) - np.logaddexp(0, -uc)).sum(axis=1)
        return out

    def grad_x_to_grad_u(self, x, grad_x):
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        g = np.atleast_2d(np.asarray(grad_x, dtype=np.float64))
        out = super().grad_x_to_grad_u(x, g)  # correct for free and two-bound coordinates
        u = self.x_to_u(x)
        for c, sign in ((self.low_only, 1.0), (self.up_only, -1.0)):
            if c.any():
                uc = u[:, c]
                # dx/du = sign Phi(u); d log Phi / du = phi / Phi = exp(log phi - log Phi)
                hazard = np.exp(-0.5 * uc**2 - 0.5 * np.log(2 * np.pi) - special.log_ndtr(uc))
                out[:, c] = sign * special.ndtr(uc) * g[:, c] + hazard
        return out

    def __repr__(self):
        return f"GaussSoftplusBoxWarp(lower={self.lower.tolist()}, upper={self.upper.tolist()})"


# ---------------------------------------------------------------- C4: the step cap

CAP_STEPS = 2.0  # the cap on lambda_max(B^T H B): the Langevin mean lands no further than the mode
CAP_POINTS = 100


class CappedPullback:
    """Factory for the C4 tuning fix: Pullback(MALA) tuned by the package, then the step capped.

    After the package's tuning (cov Sigma = C C^T and step epsilon, B = epsilon C), draw
    CAP_POINTS points from the initial distribution with numpy.random.default_rng(seed),
    map them to u, and at each estimate the Hessian H of -log pi~(u) by central
    differences of the u-gradient (step 1e-4 max(1, |u_k|)); with L = max over the points
    of the largest eigenvalue of C^T H C, the step becomes min(epsilon, sqrt(CAP_STEPS / L)).
    At a point where the Gaussian approximation holds the Langevin mean u + B B^T grad / 2
    then lands no further past the mode than u is before it, which removes the overshoot
    into the flat side of the pulled-back density (e2_c4_diag.out). The gradient rows used
    are evaluated through the counted target and so count as setup.
    """

    def __init__(self, warp, seed):
        from telescopic.kernels import MALA
        from telescopic.warps import Pullback

        self.warp, self.seed = warp, seed
        self.kernel = Pullback(MALA(), warp)

    def tune_and_cap(self, sampler, target_lp, target_gr, initial):
        """Tune ``sampler`` (whose kernel is self.kernel), then cap its step; returns (kernel, info)."""
        from telescopic.kernels import MALA
        from telescopic.warps import Pullback

        sampler.tune()
        tuned = sampler.kernel
        inner = tuned.kernel
        eps, cov = float(inner.step_size), np.asarray(inner.cov, float)
        c = np.linalg.cholesky(cov)
        gen = np.random.default_rng(self.seed)
        xs = np.array([initial(gen) for _ in range(CAP_POINTS)])
        us = self.warp.x_to_u(xs)
        d = us.shape[1]

        def grad_u(u):
            x = self.warp.u_to_x(u)
            g = np.asarray(target_gr(x), float).reshape(-1, d)
            return self.warp.grad_x_to_grad_u(x, g)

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
                lam = max(lam, float(np.linalg.eigvalsh(c.T @ h @ c)[-1]))
        new_eps = eps if lam <= 0 else min(eps, float(np.sqrt(CAP_STEPS / lam)))
        kernel = Pullback(MALA(new_eps, cov=cov), self.warp)
        sampler.kernel = kernel
        return kernel, {
            "eps_tuned": eps,
            "eps": new_eps,
            "lam": lam,
            "B2_tuned": eps**2 * np.diag(cov),
        }
