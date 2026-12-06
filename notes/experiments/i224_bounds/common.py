"""Shared pieces of experiment e1 (issue #224): the box warp, the targets, counters and
the control-variate procedure of DECISIONS row 300.

Not a script; imported by the e1_*.py scripts (run with PYTHONPATH=src:<this folder>).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from scipy import integrate, special, stats

from telescopic.warps import Warp

TUNE_SEEDS = (20261101, 20261102)
EVAL_SEEDS = (20261201, 20261202, 20261203, 20261204, 20261205)


# ---------------------------------------------------------------- the box warp


class BoxWarp(Warp):
    r"""Per-coordinate transform of a box ``lower < x < upper`` onto R^d.

    Identity with no bound; ``x = lower + e^u`` with a lower bound only;
    ``x = upper - e^u`` with an upper bound only; ``x = lower + w * sigmoid(u)``,
    ``w = upper - lower``, with both. ``log|det J| = sum_j l_j(u_j)`` with ``l = u`` for
    one bound and ``l = log w - softplus(u) - softplus(-u)`` for two (the stable form;
    ``stable=False`` uses ``log w + log s + log(1 - s)`` for the Q5 comparison).
    With ``one_bound="softplus"`` a single bound uses ``x = lower + softplus(u)`` (or
    ``upper - softplus(u)``), ``l = -softplus(-u)``.
    """

    def __init__(
        self,
        lower: npt.ArrayLike,
        upper: npt.ArrayLike,
        *,
        stable: bool = True,
        one_bound: str = "log",
    ):
        lo = np.asarray(lower, dtype=np.float64).copy()
        hi = np.asarray(upper, dtype=np.float64).copy()
        if lo.shape != hi.shape or lo.ndim != 1 or not np.all(lo < hi):
            raise ValueError("lower and upper must be vectors of one length with lower < upper")
        self.lower, self.upper = lo, hi
        fl, fu = np.isfinite(lo), np.isfinite(hi)
        self.free = ~fl & ~fu
        self.low_only = fl & ~fu
        self.up_only = ~fl & fu
        self.both = fl & fu
        self.width = np.where(self.both, hi - lo, 1.0)
        self.stable = stable
        # "log": x = lower + e^u; "softplus": x = lower + log(1 + e^u) (an extra arm
        # of e1, not the ruling's transform: its right tail in u is that of x).
        self.softplus = one_bound == "softplus"

    @property
    def ndim(self) -> int:
        return len(self.lower)

    def u_to_x(self, u: npt.ArrayLike) -> np.ndarray:
        u = np.atleast_2d(np.asarray(u, dtype=np.float64))
        x = u.copy()
        with np.errstate(over="ignore"):
            f = (lambda v: np.logaddexp(0, v)) if self.softplus else np.exp
            if self.low_only.any():
                c = self.low_only
                x[:, c] = self.lower[c] + f(u[:, c])
            if self.up_only.any():
                c = self.up_only
                x[:, c] = self.upper[c] - f(u[:, c])
            if self.both.any():
                c = self.both
                x[:, c] = self.lower[c] + self.width[c] * special.expit(u[:, c])
        return x

    def x_to_u(self, x: npt.ArrayLike) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        u = x.copy()
        with np.errstate(divide="ignore", invalid="ignore"):
            # inverse softplus: log(expm1(y)) = y + log(-expm1(-y)), stable for all y > 0
            f = (lambda y: y + np.log(-np.expm1(-y))) if self.softplus else np.log
            if self.low_only.any():
                c = self.low_only
                u[:, c] = f(x[:, c] - self.lower[c])
            if self.up_only.any():
                c = self.up_only
                u[:, c] = f(self.upper[c] - x[:, c])
            if self.both.any():
                c = self.both
                u[:, c] = np.log(x[:, c] - self.lower[c]) - np.log(self.upper[c] - x[:, c])
        return u

    def log_det_jacobian(self, u: npt.ArrayLike) -> np.ndarray:
        u = np.atleast_2d(np.asarray(u, dtype=np.float64))
        out = np.zeros(len(u))
        one = self.low_only | self.up_only
        if one.any():
            if self.softplus:
                out -= np.logaddexp(0, -u[:, one]).sum(axis=1)
            else:
                out += u[:, one].sum(axis=1)
        if self.both.any():
            c = self.both
            uc = u[:, c]
            if self.stable:
                terms = np.log(self.width[c]) - np.logaddexp(0, uc) - np.logaddexp(0, -uc)
            else:
                s = special.expit(uc)
                with np.errstate(divide="ignore"):
                    terms = np.log(self.width[c]) + np.log(s) + np.log1p(-s)
            out += terms.sum(axis=1)
        return out

    def grad_x_to_grad_u(self, x: npt.ArrayLike, grad_x: npt.ArrayLike) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        g = np.atleast_2d(np.asarray(grad_x, dtype=np.float64))
        out = g.copy()
        if self.softplus:
            # J = sigmoid(u) = 1 - e^{-y}, d log J / du = 1 - sigmoid(u) = e^{-y}
            if self.low_only.any():
                c = self.low_only
                e = np.exp(-(x[:, c] - self.lower[c]))
                out[:, c] = (1 - e) * g[:, c] + e
            if self.up_only.any():
                c = self.up_only
                e = np.exp(-(self.upper[c] - x[:, c]))
                out[:, c] = -(1 - e) * g[:, c] + e
        else:
            if self.low_only.any():
                c = self.low_only
                out[:, c] = (x[:, c] - self.lower[c]) * g[:, c] + 1.0
            if self.up_only.any():
                c = self.up_only
                out[:, c] = -(self.upper[c] - x[:, c]) * g[:, c] + 1.0
        if self.both.any():
            c = self.both
            a = x[:, c] - self.lower[c]
            b = self.upper[c] - x[:, c]
            w = self.width[c]
            out[:, c] = a * b / w * g[:, c] + (b - a) / w
        return out

    def __repr__(self) -> str:
        kind = ", softplus" if self.softplus else ""
        return f"BoxWarp(lower={self.lower.tolist()}, upper={self.upper.tolist()}{kind})"


# ---------------------------------------------------------------- targets


@dataclass
class Case:
    name: str
    ndim: int
    lower: np.ndarray
    upper: np.ndarray
    lp: object  # vectorized log density in x, -inf outside the support
    gr: object  # vectorized gradient in x, 0 outside the support
    stats: list = field(default_factory=list)  # (label, h, exact)


def _inside(x, lower, upper):
    return np.all((x > lower) & (x < upper), axis=1)


def _make(name, lower, upper, lp_in, gr_in, stats_):
    lower = np.asarray(lower, float)
    upper = np.asarray(upper, float)
    d = len(lower)

    def lp(x):
        x = np.asarray(x, float).reshape(-1, d)
        ok = _inside(x, lower, upper)
        out = np.full(len(x), -np.inf)
        if ok.any():
            out[ok] = lp_in(x[ok])
        return out

    def gr(x):
        x = np.asarray(x, float).reshape(-1, d)
        ok = _inside(x, lower, upper)
        out = np.zeros_like(x)
        if ok.any():
            out[ok] = gr_in(x[ok])
        return out

    return Case(name, d, lower, upper, lp, gr, stats_)


def _tail(j, c):
    return lambda x: (x[:, j] > c).astype(float)


def _moment(j, p):
    return lambda x: x[:, j] ** p


def build_cases() -> list[Case]:
    inf = np.inf
    cases = []

    cases.append(
        _make(
            "exp1",
            [0.0],
            [inf],
            lambda x: -x[:, 0],
            lambda x: -np.ones_like(x),
            [
                ("E x", _moment(0, 1), 1.0),
                ("E x^2", _moment(0, 2), 2.0),
                ("P x>3", _tail(0, 3.0), np.exp(-3.0)),
            ],
        )
    )
    a = 1.5
    cases.append(
        _make(
            "gamma1.5",
            [0.0],
            [inf],
            lambda x: (a - 1) * np.log(x[:, 0]) - x[:, 0],
            lambda x: (a - 1) / x - 1.0,
            [
                ("E x", _moment(0, 1), a),
                ("E x^2", _moment(0, 2), a * (a + 1)),
                ("P x>4", _tail(0, 4.0), float(special.gammaincc(a, 4.0))),
            ],
        )
    )
    for (p, q), c in (((0.5, 0.5), 0.95), ((2.0, 5.0), 0.6)):
        cases.append(
            _make(
                f"beta{p:g},{q:g}",
                [0.0],
                [1.0],
                lambda x, p=p, q=q: (p - 1) * np.log(x[:, 0]) + (q - 1) * np.log1p(-x[:, 0]),
                lambda x, p=p, q=q: (p - 1) / x - (q - 1) / (1 - x),
                [
                    ("E x", _moment(0, 1), p / (p + q)),
                    ("E x^2", _moment(0, 2), p * (p + 1) / ((p + q) * (p + q + 1))),
                    (f"P x>{c:g}", _tail(0, c), float(stats.beta(p, q).sf(c))),
                ],
            )
        )
    tn = stats.truncnorm(1.0, inf)
    cases.append(
        _make(
            "truncnorm[1,inf)",
            [1.0],
            [inf],
            lambda x: -0.5 * x[:, 0] ** 2,
            lambda x: -x,
            [
                ("E x", _moment(0, 1), float(tn.mean())),
                ("E x^2", _moment(0, 2), float(tn.moment(2))),
                ("P x>2", _tail(0, 2.0), float(tn.sf(2.0))),
            ],
        )
    )
    b33 = stats.beta(3, 3)

    def prod_lp(x):
        y = (x[:, 2] + 2) / 6
        lx = np.log(x[:, 1])
        return -0.5 * x[:, 0] ** 2 - lx - 0.5 * lx**2 + 2 * np.log(y) + 2 * np.log1p(-y)

    def prod_gr(x):
        y = (x[:, 2] + 2) / 6
        lx = np.log(x[:, 1])
        return np.column_stack([-x[:, 0], -(1 + lx) / x[:, 1], (2 / y - 2 / (1 - y)) / 6])

    cases.append(
        _make(
            "product3",
            [-inf, 0.0, -2.0],
            [inf, inf, 4.0],
            prod_lp,
            prod_gr,
            [
                ("E x0", _moment(0, 1), 0.0),
                ("E x0^2", _moment(0, 2), 1.0),
                ("P x0>2", _tail(0, 2.0), float(stats.norm.sf(2.0))),
                ("E x1", _moment(1, 1), float(np.exp(0.5))),
                ("E x1^2", _moment(1, 2), float(np.exp(2.0))),
                ("P x1>5", _tail(1, 5.0), float(stats.norm.sf(np.log(5.0)))),
                ("E x2", _moment(2, 1), 1.0),
                ("E x2^2", _moment(2, 2), 1.0 + 36 * b33.var()),
                ("P x2>3", _tail(2, 3.0), float(b33.sf(5 / 6))),
            ],
        )
    )

    def hier_lp(x):
        t, y = x[:, 0], x[:, 1]
        return -0.5 * t**2 - np.log(t) - 0.5 * (y / t) ** 2

    def hier_gr(x):
        t, y = x[:, 0], x[:, 1]
        return np.column_stack([-t - 1 / t + y**2 / t**3, -y / t**2])

    p_y2 = integrate.quad(
        lambda t: 2 * stats.norm.pdf(t) * stats.norm.sf(2.0 / t), 0, np.inf, epsabs=1e-13
    )[0]
    cases.append(
        _make(
            "hier2",
            [0.0, -inf],
            [inf, inf],
            hier_lp,
            hier_gr,
            [
                ("E tau", _moment(0, 1), float(np.sqrt(2 / np.pi))),
                ("E tau^2", _moment(0, 2), 1.0),
                ("P tau>2", _tail(0, 2.0), float(2 * stats.norm.sf(2.0))),
                ("E x", _moment(1, 1), 0.0),
                ("E x^2", _moment(1, 2), 1.0),
                ("P x>2", _tail(1, 2.0), p_y2),
            ],
        )
    )
    return cases


def initial_for(case: Case):
    """The initial distribution of both arms: x = T(u), u ~ N(0, I), with T the box warp."""
    warp = BoxWarp(case.lower, case.upper)

    def init(rng: np.random.Generator) -> np.ndarray:
        return warp.u_to_x(rng.standard_normal(case.ndim)[None, :])[0]

    return init


# ---------------------------------------------------------------- counting wrapper


class Counted:
    """Wraps a case's lp and gr, counting rows evaluated and -inf values, by phase."""

    def __init__(self, case: Case):
        self.case = case
        self.phase = "setup"
        self.n_lp: dict[str, int] = {}
        self.n_gr: dict[str, int] = {}
        self.n_neginf: dict[str, int] = {}
        self.n_on_bound: dict[str, int] = {}

    def _add(self, table, n):
        table[self.phase] = table.get(self.phase, 0) + n

    def lp(self, x):
        x = np.asarray(x, float).reshape(-1, self.case.ndim)
        out = self.case.lp(x)
        self._add(self.n_lp, len(x))
        self._add(self.n_neginf, int(np.sum(out == -np.inf)))
        on = np.any((x == self.case.lower) | (x == self.case.upper), axis=1)
        self._add(self.n_on_bound, int(on.sum()))
        return out

    def gr(self, x):
        x = np.asarray(x, float).reshape(-1, self.case.ndim)
        self._add(self.n_gr, len(x))
        return self.case.gr(x)


# ---------------------------------------------------------------- control variates (row 300)
#
# DECISIONS row 300: 4-fold cross-fit (folds r mod 4, as apply_control_variates on the
# branch of #213), least squares on the constant and linear Stein fields only (2d
# features), a fit kept only when its exact leave-one-out error beats the plain mean's.
# ols_guarded is the function of the same name in notes/experiments/
# i226_control_variates.py, copied because that script imports telescopic.control_variates,
# which is not on main. The fields are the diagonal ones, Sigma = I: phi = e_j and
# phi = (z_j - mu_j) e_j, whose Stein terms span {g_j, z_j g_j + 1} (the intercept absorbs
# mu), so the features do not depend on the data.


def ols_guarded(z: np.ndarray, h: np.ndarray) -> np.ndarray:
    n, q = z.shape
    if n <= q + 2:
        return np.zeros(q)
    x = np.column_stack([np.ones(n), z])
    coef, *_ = np.linalg.lstsq(x, h, rcond=None)
    lev = np.einsum("ij,ji->i", x, np.linalg.pinv(x))
    if np.max(lev) > 1 - 1e-8:
        return np.zeros(q)
    loo = np.mean(((h - x @ coef) / (1 - lev)) ** 2)
    base = np.mean((h - h.mean()) ** 2) * (n / (n - 1)) ** 2
    return coef[1:] if loo < base else np.zeros(q)


def cross_fit(h: np.ndarray, z: np.ndarray, n_folds: int = 4) -> np.ndarray:
    folds = np.arange(len(h)) % n_folds
    out = np.empty_like(h)
    for k in range(n_folds):
        tr, te = folds != k, folds == k
        out[te] = h[te] - z[te] @ ols_guarded(z[tr], h[tr])
    return out


def stein_features(points: np.ndarray, grads: np.ndarray) -> np.ndarray:
    """Stein terms of the constant and linear diagonal fields at each point: (n, 2d)."""
    return np.hstack([grads, points * grads + 1.0])


def per_replicate_features(measure, case: Case, warp: BoxWarp):
    """Per-replicate Stein features on the natural x scale and on the u scale.

    Returns (z_x, z_u, n_unique): the gradient is evaluated once per unique atom.
    """
    atoms = np.asarray(measure.atoms)
    uniq, inv = np.unique(atoms, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    gx = case.gr(uniq)
    zx = stein_features(uniq, gx)
    u = warp.x_to_u(uniq)
    gu = warp.grad_x_to_grad_u(uniq, gx)
    zu = stein_features(u, gu)
    zx_r = measure.per_replicate(lambda _: zx[inv])
    zu_r = measure.per_replicate(lambda _: zu[inv])
    return zx_r, zu_r, len(uniq)
