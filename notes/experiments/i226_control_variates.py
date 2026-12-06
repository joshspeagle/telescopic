"""How should the Stein control variates be fitted, and on which features? (issue #226)

Question. With the package's default call (apply_control_variates with
fit_control_weights and the 25-feature make_stein_field), nominal 95% intervals of the
adjusted estimate were measured to undercover on Gamma(4). Which fitting procedure and
which feature set give intervals that cover at their level while keeping the variance
reduction, and what causes each failure: the dependence between the weights and the
replicates they adjust, the tails of the adjusted replicates, or the selection step of
fit_control_weights?

Design. Replicates are exact i.i.d. draws (one draw per replicate, h(x) and the Stein
terms A phi_k(x) of the same draw) for six targets, and genuine coupled-chain replicates
of the package (engine.run with the kernel, k, m and lag that sample() tuned) for two
targets. A coupled case draws its replicates with replacement from a pool of N
replicates, with each Stein feature centered at its pool mean: this is exact i.i.d.
sampling from a population (the pool) in which the Stein identity holds exactly and whose
mean of h is the truth, so coverage is measured without error from the pool's finite
size; the pool is the replicate distribution's empirical estimate.

Each case has one or more scales (the field on the natural coordinates, or a field on an
unbounded coordinate pushed forward with pushforward_stein_field) and feature sets:
"full" is the package's default field make_stein_field(mean, cov); "safe" keeps only the
part of its span whose Stein terms have finite fourth moments under the target (derived
per case in the comments of build_cases); "lin" keeps the constant and linear fields
only. Arms, all on the same replicates of a repeat:

  plain        no control variates
  CF-pkg       apply_control_variates defaults (4-fold cross-fit, fit_control_weights)
  CFK-pkg      the CF-pkg estimate with the standard error of its 4 fold means and t
               with 3 degrees of freedom (an arm added here: fold means are closer to
               independent than single cross-fitted replicates)
  P1-pkg       weights fitted by fit_control_weights on an independent pilot of n = R
  P8-pkg       the same with n = 8R
  SPLIT-pkg    weights fitted on the first half, estimate from the second half alone
  *-ols        the same procedures with plain least squares in place of the fitter
  *-olsg       the same with least squares kept only when its exact leave-one-out
               error beats the mean's (an arm added here: the guard of
               fit_control_weights without its selection and shrinkage)
  INS-ols      in-sample least squares (regression intercept), its classical standard
               error and t with R - q - 1 degrees of freedom; biased by O(1/R)
  ORACLE       weights fitted by least squares on 2^18 independent draws (the pool for a
               coupled case): a reference that isolates the tails of the adjusted
               replicates from the estimation of the weights; its pilot is not counted

Every interval is mean -/+ t quantile * s / sqrt(n) of the adjusted replicates, as
Estimate.interval computes it (CF-pkg uses Estimate.interval itself). Per cell: bias and
its z, the variance of the estimate over repeats, the mean of s^2/n, their ratio, the
coverage with its Monte Carlo standard error, the misses below and above, the variance
reduction at equal cost sigma_h^2 / (cost * var), with cost = R plus pilot draws, the
median over repeats of sd(adjusted)/sd(plain) on the same replicates, the mean sample
skewness and excess kurtosis of the adjusted replicates and the mean number of nonzero
weights. Every repeat's seed is SeedSequence(SEED, spawn_key=(case, R, repeat)).

Run, at 1c886af, the head of #213 before its rework, which removed the functions it calls:
PYTHONPATH=src python notes/experiments/i226_control_variates.py > out
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import multiprocessing as mp
import platform
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import scipy
from scipy import integrate, special, stats

import telescopic
from telescopic import Target, engine, sample
from telescopic.control_variates import (
    _BASIS_TEMPLATES,
    apply_control_variates,
    fit_control_weights,
    make_stein_field,
    pushforward_stein_field,
    stein_basis,
)
from telescopic.results import Result

SEED = 226
REPEATS = int(os.environ.get("I226_REPEATS", "1000"))
R_VALUES = (32, 128, 512)
PILOT_MULT = 8
N_ORACLE = 2**18
N_POOL_GAMMA = 2**15
N_POOL_LOGREG = 2**13
CHUNK = int(os.environ.get("I226_CHUNK", "125"))
LEVEL = 0.95
WORKERS = int(os.environ.get("I226_WORKERS", str(os.cpu_count() or 1)))

Field = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


# ---------------------------------------------------------------- fields and transforms


def stein_terms(field_fn: Field, x: np.ndarray, grad: np.ndarray) -> np.ndarray:
    phi, div = field_fn(x)
    return np.einsum("nqd,nd->nq", phi, grad) + div


def push_log(u, psi, div_psi):
    # x = exp(u) coordinatewise: J = diag(e^u), grad_u log|det J| = 1.
    return psi * np.exp(u)[:, None, :], div_psi + psi.sum(axis=2)


def push_logit(u, psi, div_psi):
    # x = sigmoid(u): J = diag(s(1 - s)), grad_u log|det J| = 1 - 2 s.
    s = special.expit(u)
    return psi * (s * (1 - s))[:, None, :], div_psi + np.einsum("nqd,nd->nq", psi, 1 - 2 * s)


def vanish_at(field_fn: Field, point: np.ndarray, ndim: int) -> Callable:
    # Span {sum c_k phi_k : sum c_k phi_k(point) = 0} of a 1-d field: phi_k - c_k phi_0,
    # c_k = phi_k(point) / phi_0(point), with phi_0 the constant field.
    phi0, _ = field_fn(point.reshape(1, ndim))
    c = phi0[0, 1:, 0] / phi0[0, 0, 0]
    return lambda z: z[:, 1:] - z[:, :1] * c


def drop_kinds(kinds: set[str], ndim: int) -> Callable:
    # Indices of the default field (all templates active) whose kind is in kinds.
    drop = [
        2 * ndim + k * ndim + c
        for k, (kind, _, _) in enumerate(_BASIS_TEMPLATES)
        if kind in kinds
        for c in range(ndim)
    ]
    return lambda z: np.delete(z, drop, axis=1)


def first(n: int) -> Callable:
    return lambda z: z[:, :n]


# ---------------------------------------------------------------- cases


@dataclass
class Scale:
    name: str
    field: Field
    sets: dict[str, Callable]  # feature-set name -> transform of the full Stein matrix


@dataclass
class Case:
    name: str
    ndim: int
    hs: dict[str, Callable]
    truth: dict[str, float]
    scales: list[Scale]
    draw: Callable | None = None  # rng, n -> x (n, d), for i.i.d. cases
    grad: Callable | None = None
    pool_h: np.ndarray | None = None  # (N, n_h)
    pool_z: dict[str, np.ndarray] = field(default_factory=dict)  # scale -> (N, q)
    notes: list[str] = field(default_factory=list)
    oracle: dict = field(default_factory=dict)  # (scale, set, h) -> (beta, stats)
    sigma2: dict = field(default_factory=dict)  # h -> per-replicate variance
    h_stats: dict = field(default_factory=dict)  # h -> (skew, exkurt)

    def replicates(self, rng, n):
        """H of shape (n, n_h) and the full Stein matrix of each scale."""
        if self.pool_h is not None:
            idx = rng.integers(len(self.pool_h), size=n)
            return self.pool_h[idx], {s: z[idx] for s, z in self.pool_z.items()}
        x = self.draw(rng, n)
        h = np.column_stack([fn(x) for fn in self.hs.values()])
        g = self.grad(x)
        return h, {s.name: stein_terms(s.field, x, g) for s in self.scales}


def gamma_case(a: float, hs: dict, truth: dict) -> Case:
    # Natural scale: grad log pi = (a - 1)/x - 1, so A phi = f(x)((a-1)/x - 1) + f'(x)
    # (times sigma^2). Near 0 the density is x^(a-1); with f(x) ~ x^b, E|A phi|^4 < inf
    # iff a - 1 + 4(b - 1) > -1, i.e. b > 1 - a/4. Every template has f(0) != 0 (b = 0),
    # so none qualifies, for a = 4 (needs b > 0) or a = 1.5 (b > 0.625); the subspace of
    # the span that vanishes at 0 (b = 1) qualifies. At infinity every template is fine.
    # Log scale u = log x: grad = a - e^u, all moments finite for every template.
    nat = make_stein_field([a], [[a]])
    mu_u, var_u = special.digamma(a), special.polygamma(1, a)
    logf = pushforward_stein_field(make_stein_field([mu_u], [[var_u]]), np.log, push_log)
    return Case(
        name=f"gamma({a:g})",
        ndim=1,
        hs=hs,
        truth=truth,
        draw=lambda rng, n: rng.gamma(a, size=(n, 1)),
        grad=lambda x: (a - 1) / x - 1,
        scales=[
            Scale(
                "x",
                nat,
                {
                    "full": lambda z: z,
                    "safe": vanish_at(nat, np.zeros(1), 1),
                    "lin": first(2),
                },
            ),
            Scale("log", logf, {"full": lambda z: z, "lin": first(2)}),
        ],
    )


def build_iid_cases() -> list[Case]:
    cases = []
    g4 = {
        "log x": lambda x: np.log(x[:, 0]),
        "1{x>6}": lambda x: (x[:, 0] > 6).astype(float),
        "sqrt x": lambda x: np.sqrt(x[:, 0]),
    }
    cases.append(
        gamma_case(
            4.0,
            g4,
            {
                "log x": special.digamma(4.0),
                "1{x>6}": special.gammaincc(4.0, 6.0),
                "sqrt x": np.exp(special.gammaln(4.5) - special.gammaln(4.0)),
            },
        )
    )
    g15 = {
        "log x": lambda x: np.log(x[:, 0]),
        "1{x>3}": lambda x: (x[:, 0] > 3).astype(float),
    }
    cases.append(
        gamma_case(1.5, g15, {"log x": special.digamma(1.5), "1{x>3}": special.gammaincc(1.5, 3)})
    )

    # Student t, nu = 5: grad = -(nu + 1) x / (nu + x^2) = O(1/x), bounded. A phi for a
    # bounded template with bounded derivative is bounded; linear: x * grad bounded;
    # quadratic ~ x, fourth moment E x^4 < inf (nu > 4); cubic ~ x^2 needs E x^8 = inf.
    # "safe" drops the cubic field.
    nu = 5.0
    tf = make_stein_field([0.0], [[nu / (nu - 2)]])
    e_abs = 2 * np.sqrt(nu) * np.exp(special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2))
    e_abs /= np.sqrt(np.pi) * (nu - 1)
    cases.append(
        Case(
            name="student-t(5)",
            ndim=1,
            hs={
                "1{|x|>3}": lambda x: (np.abs(x[:, 0]) > 3).astype(float),
                "|x|": lambda x: np.abs(x[:, 0]),
            },
            truth={"1{|x|>3}": 2 * stats.t.sf(3, nu), "|x|": e_abs},
            draw=lambda rng, n: rng.standard_t(nu, size=(n, 1)),
            grad=lambda x: -(nu + 1) * x / (nu + x**2),
            scales=[
                Scale(
                    "x",
                    tf,
                    {"full": lambda z: z, "safe": drop_kinds({"cubic"}, 1), "lin": first(2)},
                )
            ],
        )
    )

    # Beta(2, 5). Natural scale: grad = 1/x - 4/(1 - x); pi vanishes at 0 and 1, so the
    # boundary term of the Stein identity is zero for bounded f and the identity holds.
    # Near 0, pi ~ x and A phi ~ f(0)/x: E|A phi|^2 = inf unless f(0) = 0; f ~ x^b needs
    # 1 + 4(b - 1) > -1, b > 1/2, met by the subspace vanishing at 0. Near 1,
    # pi ~ (1-x)^4 and A phi ~ 4 f(1)/(1-x): E|.|^4 = int (1-x)^0 < inf, fine. Logit
    # scale: grad = 2 - 7 sigmoid(u), bounded, exponential tails: every template qualifies.
    ba, bb = 2.0, 5.0
    bmean = ba / (ba + bb)
    bvar = ba * bb / ((ba + bb) ** 2 * (ba + bb + 1))
    bnat = make_stein_field([bmean], [[bvar]])
    mu_u = special.digamma(ba) - special.digamma(bb)
    var_u = special.polygamma(1, ba) + special.polygamma(1, bb)
    blogit = pushforward_stein_field(
        make_stein_field([mu_u], [[var_u]]), special.logit, push_logit
    )
    cases.append(
        Case(
            name="beta(2,5)",
            ndim=1,
            hs={
                "log x": lambda x: np.log(x[:, 0]),
                "1{x>.5}": lambda x: (x[:, 0] > 0.5).astype(float),
            },
            truth={
                "log x": special.digamma(ba) - special.digamma(ba + bb),
                "1{x>.5}": stats.beta.sf(0.5, ba, bb),
            },
            draw=lambda rng, n: rng.beta(ba, bb, size=(n, 1)),
            grad=lambda x: (ba - 1) / x - (bb - 1) / (1 - x),
            scales=[
                Scale(
                    "x",
                    bnat,
                    {
                        "full": lambda z: z,
                        "safe": vanish_at(bnat, np.zeros(1), 1),
                        "lin": first(2),
                    },
                ),
                Scale("logit", blogit, {"full": lambda z: z, "lin": first(2)}),
            ],
        )
    )

    # Exp(1) on its natural scale: pi(0) = 1, so the boundary term -phi(0) pi(0) does not
    # vanish and E[A phi] != 0 for every field with phi(0) != 0: a control for the bias.
    efield = make_stein_field([1.0], [[1.0]])
    cases.append(
        Case(
            name="exp(1)",
            ndim=1,
            hs={"1{x>2}": lambda x: (x[:, 0] > 2).astype(float)},
            truth={"1{x>2}": np.exp(-2.0)},
            draw=lambda rng, n: rng.exponential(size=(n, 1)),
            grad=lambda x: -np.ones_like(x),
            scales=[Scale("x", efield, {"full": lambda z: z, "lin": first(2)})],
        )
    )

    # Banana of examples.banana(): x0 ~ N(1, 1/2), x1 | x0 ~ N(x0^2, 1/20). The score is
    # polynomial and the tails Gaussian, so every template's Stein term has all moments.
    bcov = np.array([[0.5, 1.0], [1.0, 2.55]])
    bfield = make_stein_field([1.0, 1.5], bcov)

    def banana_draw(rng, n):
        x0 = 1 + np.sqrt(0.5) * rng.standard_normal(n)
        return np.column_stack([x0, x0**2 + np.sqrt(0.05) * rng.standard_normal(n)])

    def banana_grad(x):
        bend = x[:, 1] - x[:, 0] ** 2
        return np.column_stack([2 * (1 - x[:, 0]) + 40 * x[:, 0] * bend, -20 * bend])

    s0 = np.sqrt(0.5)
    p_tail = integrate.quad(
        lambda t: stats.norm.pdf(t, 1, s0) * stats.norm.sf(3, t * t, np.sqrt(0.05)),
        -10,
        12,
        epsabs=1e-13,
        epsrel=1e-12,
        limit=200,
    )[0]
    e_abs0 = 1 * (1 - 2 * stats.norm.cdf(-1 / s0)) + 2 * s0 * stats.norm.pdf(1 / s0)
    cases.append(
        Case(
            name="banana",
            ndim=2,
            hs={
                "1{x1>3}": lambda x: (x[:, 1] > 3).astype(float),
                "|x0|": lambda x: np.abs(x[:, 0]),
            },
            truth={"1{x1>3}": p_tail, "|x0|": e_abs0},
            draw=banana_draw,
            grad=banana_grad,
            scales=[Scale("x", bfield, {"full": lambda z: z, "lin": first(4)})],
        )
    )
    return cases


def coupled_pool(name, log_prob, grad, init, ndim, hs, n_pool, fields, seed):
    """Pool of coupled-chain replicates: H (N, n_h) and Stein matrices per scale."""
    tgt = Target(log_prob, grad, vectorize=True)
    tune = sample(log_prob, init, 100, grad=grad, vectorize=True, rng=seed)
    loc = tune.mean().value
    cov = np.atleast_2d(np.cov(tune.measure.atoms.T))
    built = fields(loc, cov, tune)
    hs_out, zs_out = [], {s: [] for s in built}
    batch = 1024
    for start in range(0, n_pool, batch):
        reps = engine.run(
            tgt,
            tune.kernel,
            tune.initial,
            range(start, start + batch),
            k=tune.k,
            m=tune.m,
            lag=tune.lag,
            rng=seed + 1,
        )
        res = Result(reps, kernel=tune.kernel, initial=tune.initial)
        hs_out.append(np.column_stack([res.measure.per_replicate(fn) for fn in hs.values()]))
        for s, f in built.items():
            zs_out[s].append(stein_basis(tgt, res.measure, f))
    note = (
        f"{name}: pool of {n_pool} replicates, kernel {tune.kernel!r}, k = {tune.k}, "
        f"m = {tune.m}, lag = {tune.lag}"
    )
    return np.vstack(hs_out), {s: np.vstack(z) for s, z in zs_out.items()}, note, built


def build_pool_cases() -> list[Case]:
    cases = []
    # Gamma(4) sampled on u = log x with coupled random-walk chains from N(0, 1).
    a = 4.0
    hs = {"log x": lambda u: u[:, 0], "1{x>6}": lambda u: (u[:, 0] > np.log(6)).astype(float)}

    def gfields(loc, cov, tune):
        return {"log": make_stein_field([special.digamma(a)], [[special.polygamma(1, a)]])}

    h, z, note, built = coupled_pool(
        "coupled gamma(4) on log scale",
        lambda u: a * u[..., 0] - np.exp(u[..., 0]),
        lambda u: (a - np.exp(u[..., 0]))[..., None],
        lambda rng: rng.standard_normal(1),
        1,
        hs,
        N_POOL_GAMMA,
        gfields,
        SEED + 1000,
    )
    exact = {"log x": special.digamma(a), "1{x>6}": special.gammaincc(a, 6.0)}
    cases.append(
        Case(
            name="coupled gamma(4)",
            ndim=1,
            hs=hs,
            truth={},
            scales=[Scale("log", built["log"], {"full": lambda z: z, "lin": first(2)})],
            pool_h=h,
            pool_z=z,
            notes=[note, exact],
        )
    )

    # Bayesian logistic regression, d = 8, n = 100 synthetic observations, N(0, I) prior.
    d, n_obs = 8, 100
    beta_true = np.array([1.0, -0.5, 0.25, 0.0, 0.5, -1.0, 0.75, -0.25])
    drng = np.random.default_rng(SEED + 2000)
    xs = drng.standard_normal((n_obs, d))
    ys = (drng.random(n_obs) < special.expit(xs @ beta_true)).astype(float)
    x_new = np.full(d, 0.5)

    def lr_lp(b):
        eta = b @ xs.T
        return (ys * eta - np.logaddexp(0, eta)).sum(-1) - 0.5 * (b**2).sum(-1)

    def lr_grad(b):
        return (ys - special.expit(b @ xs.T)) @ xs - b

    lhs = {
        "sigmoid(x*.b)": lambda b: special.expit(b @ x_new),
        "1{b0>1}": lambda b: (b[:, 0] > 1).astype(float),
    }

    def lfields(loc, cov, tune):
        return {"x": make_stein_field(loc, cov)}

    h, z, note, built = coupled_pool(
        "coupled logistic regression (d = 8)",
        lr_lp,
        lr_grad,
        lambda rng: rng.standard_normal(d),
        d,
        lhs,
        N_POOL_LOGREG,
        lfields,
        SEED + 3000,
    )
    cases.append(
        Case(
            name="coupled logreg(8)",
            ndim=d,
            hs=lhs,
            truth={},
            scales=[Scale("x", built["x"], {"full": lambda z: z, "lin": first(2 * d)})],
            pool_h=h,
            pool_z=z,
            notes=[note, None],
        )
    )
    for c in cases:
        # Center the pool's Stein features at their pool means and record the shift.
        shift = {}
        for s, zz in c.pool_z.items():
            n = len(zz)
            zmax = np.max(np.abs(zz.mean(0)) / (zz.std(0) / np.sqrt(n) + 1e-300))
            shift[s] = zmax
            c.pool_z[s] = zz - zz.mean(0)
        exact = c.notes[1]
        c.truth = {k: float(m) for k, m in zip(c.hs, c.pool_h.mean(0), strict=True)}
        msg = "; largest |z| of a raw pool mean of a Stein feature: " + ", ".join(
            f"{s} {v:.2f}" for s, v in shift.items()
        )
        if exact is not None:
            sd = c.pool_h.std(0) / np.sqrt(len(c.pool_h))
            msg += "; pool mean of h against the exact value, z: " + ", ".join(
                f"{k} {(c.truth[k] - exact[k]) / s:.2f}" for k, s in zip(c.hs, sd, strict=True)
            )
        c.notes = [c.notes[0] + msg]
    return cases


# ---------------------------------------------------------------- oracle and population


def ols_weights(z: np.ndarray, h: np.ndarray) -> np.ndarray:
    zc = z - z.mean(0)
    return np.linalg.lstsq(zc, h - h.mean(), rcond=None)[0]


def ols_guarded(z: np.ndarray, h: np.ndarray) -> np.ndarray:
    # Least squares kept only when its exact leave-one-out error beats that of the mean
    # alone; zero weights otherwise (an arm added here).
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


def moments(v: np.ndarray) -> tuple[float, float]:
    c = v - v.mean()
    m2 = np.mean(c**2)
    if m2 <= 1e-300:
        return float("nan"), float("nan")
    return float(np.mean(c**3) / m2**1.5), float(np.mean(c**4) / m2**2 - 3)


def prepare_oracle(case: Case, idx: int) -> None:
    # The weights are fitted on one sample and the population figures computed on an
    # independent one; for a coupled case both are the pool, which is the population.
    if case.pool_h is None:
        rng = np.random.default_rng(np.random.SeedSequence(SEED, spawn_key=(idx, 99)))
        hf, zfs = case.replicates(rng, N_ORACLE)
        h, zs = case.replicates(rng, N_ORACLE)
    else:
        h, zs = case.pool_h, case.pool_z
        hf, zfs = h, zs
    for j, hn in enumerate(case.hs):
        case.sigma2[hn] = float(np.var(h[:, j]))
        case.h_stats[hn] = moments(h[:, j])
        for sc in case.scales:
            for sn, tr in sc.sets.items():
                z = tr(zs[sc.name])
                beta = ols_weights(tr(zfs[sc.name]), hf[:, j])
                adj = h[:, j] - z @ beta
                zk = np.nanmax([moments(z[:, k])[1] for k in range(z.shape[1])])
                case.oracle[(sc.name, sn, hn)] = (
                    beta,
                    float(np.var(adj)),
                    *moments(adj),
                    zk,
                    float(np.mean(adj)),
                    float(np.std(adj) / np.sqrt(len(adj))),
                )


# ---------------------------------------------------------------- one repeat

T_CACHE: dict[int, float] = {}


def tq(df: int) -> float:
    if df not in T_CACHE:
        T_CACHE[df] = float(stats.t.ppf(0.5 + LEVEL / 2, df))
    return T_CACHE[df]


def summary_of(adj: np.ndarray, plain_sd: float, cost: int, nnz: float):
    n = len(adj)
    mean = adj.mean()
    s = adj.std(ddof=1)
    sk, ku = moments(adj) if s > 0 else (0.0, 0.0)
    return (mean, s / np.sqrt(n), n - 1, cost, s / plain_sd, sk, ku, nnz)


def run_arms(case: Case, h, zs, hp, zps, r) -> dict:
    out = {}
    half = r // 2
    for j, hn in enumerate(case.hs):
        y, yp = h[:, j], hp[:, j]
        psd = y.std(ddof=1)
        out[("-", "-", "plain", hn)] = summary_of(y, psd, r, 0)
        for sc in case.scales:
            for sn, tr in sc.sets.items():
                z, zp = tr(zs[sc.name]), tr(zps[sc.name])
                key = (sc.name, sn)
                fitters = {"pkg": fit_control_weights}
                if sn == "lin":
                    fitters["ols"] = ols_weights
                    fitters["olsg"] = ols_guarded
                for fname, fit in fitters.items():
                    used = []

                    def rec(zt, ht, fit=fit, used=used):
                        b = np.asarray(fit(zt, ht))
                        used.append(np.count_nonzero(b))
                        return b

                    est = apply_control_variates(y, z, fitter=rec)
                    adj = est.replicates
                    row = summary_of(adj, psd, r, float(np.mean(used)))
                    # Package interval for the package arm (identical t construction).
                    out[(*key, f"CF-{fname}", hn)] = row
                    if fname == "pkg":
                        # The same cross-fit estimate with the standard error of its 4
                        # fold means and t with 3 degrees of freedom.
                        fm = np.array([adj[k::4].mean() for k in range(4)])
                        out[(*key, "CFK-pkg", hn)] = (
                            fm.mean(),
                            fm.std(ddof=1) / 2,
                            3,
                            *row[3:],
                        )
                    for mult in (1, PILOT_MULT):
                        b = np.asarray(fit(zp[: mult * r], yp[: mult * r]))
                        out[(*key, f"P{mult}-{fname}", hn)] = summary_of(
                            y - z @ b, psd, r + mult * r, float(np.count_nonzero(b))
                        )
                    b = np.asarray(fit(z[:half], y[:half]))
                    out[(*key, f"SPLIT-{fname}", hn)] = summary_of(
                        y[half:] - z[half:] @ b, psd, r, float(np.count_nonzero(b))
                    )
                if sn == "lin":
                    q = z.shape[1]
                    xm = np.column_stack([np.ones(r), z])
                    coef, *_ = np.linalg.lstsq(xm, y, rcond=None)
                    res = y - xm @ coef
                    dfree = r - q - 1
                    s2 = res @ res / dfree
                    se = np.sqrt(s2 * np.linalg.pinv(xm.T @ xm)[0, 0])
                    sk, ku = moments(res)
                    out[(*key, "INS-ols", hn)] = (
                        coef[0],
                        se,
                        dfree,
                        r,
                        np.sqrt(s2) / psd,
                        sk,
                        ku,
                        float(q),
                    )
                beta = case.oracle[(sc.name, sn, hn)][0]
                out[(*key, "ORACLE", hn)] = summary_of(
                    y - z @ beta, psd, r, float(np.count_nonzero(beta))
                )
    return out


CASES: list[Case] = []


def task(args):
    ci, ri, lo, hi = args
    case, r = CASES[ci], R_VALUES[ri]
    rows: dict = {}
    for rep in range(lo, hi):
        rng = np.random.default_rng(np.random.SeedSequence(SEED, spawn_key=(ci, ri, rep)))
        h, zs = case.replicates(rng, r)
        hp, zps = case.replicates(rng, PILOT_MULT * r)
        for k, v in run_arms(case, h, zs, hp, zps, r).items():
            rows.setdefault(k, []).append(v)
    return ci, ri, {k: np.array(v) for k, v in rows.items()}


# ---------------------------------------------------------------- report

ARM_ORDER = [
    "plain",
    "CF-pkg",
    "CFK-pkg",
    "P1-pkg",
    "P8-pkg",
    "SPLIT-pkg",
    "CF-ols",
    "P1-ols",
    "P8-ols",
    "SPLIT-ols",
    "CF-olsg",
    "P1-olsg",
    "P8-olsg",
    "SPLIT-olsg",
    "INS-ols",
    "ORACLE",
]


def cell(a: np.ndarray, truth: float, sigma2: float):
    est, se, dfree, cost, sdr, sk, ku, nnz = a.T
    n = len(est)
    err = est - truth
    tcrit = np.array([tq(int(v)) for v in dfree])
    lo_miss = np.mean(truth < est - tcrit * se)
    hi_miss = np.mean(truth > est + tcrit * se)
    cov = 1 - lo_miss - hi_miss
    var = np.var(est, ddof=1)
    ms2 = np.mean(se**2)
    return {
        "bias": err.mean(),
        "z": err.mean() / np.sqrt(var / n),
        "var": var,
        "s2R": ms2,
        "ratio": var / ms2,
        "cov": cov,
        "mcse": np.sqrt(cov * (1 - cov) / n),
        "lo": lo_miss,
        "hi": hi_miss,
        "vr": sigma2 / (cost.mean() * var),
        "sdr": np.median(sdr[np.isfinite(sdr)]) if np.any(np.isfinite(sdr)) else np.nan,
        "sk": np.nanmean(np.abs(sk)),
        "ku": np.nanmean(ku),
        "nnz": nnz.mean(),
    }


def header(lines: list[str]) -> None:
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    lines += [
        "i226_control_variates: fitting and features of the Stein control variates",
        f"commit {commit}",
        f"python {platform.python_version()}, numpy {np.__version__}, "
        + f"scipy {scipy.__version__}, telescopic {telescopic.__version__}",
        f"machine {platform.machine()}, {WORKERS} worker processes, "
        + "OMP/OPENBLAS/MKL threads 1",
        f"SEED {SEED}, repeats per cell {REPEATS}, R in {R_VALUES}, K = 4 folds, "
        + f"pilot n = R and {PILOT_MULT}R, oracle {N_ORACLE} draws, level {LEVEL}",
        f"pools: coupled gamma(4) {N_POOL_GAMMA}, coupled logreg(8) {N_POOL_LOGREG} "
        + "replicates",
        "",
        "Columns: bias, z = bias / (sd / sqrt(repeats)), var = variance of the estimate over",
        "repeats, s2/R = mean squared standard error, ratio = var / (s2/R), cov = coverage",
        "of the nominal 95% interval (MCSE in parentheses), lo/hi = share of repeats with",
        "the truth below / above the interval, VR = variance reduction at equal cost",
        "sigma_h^2 / (cost * var), sdr = median sd(adjusted)/sd(plain) on the same",
        "replicates (repeats where sd(plain) = 0 are left out), |sk|/ku = mean absolute",
        "sample skewness / mean sample excess kurtosis of the adjusted replicates,",
        "nnz = mean nonzero weights. Arm labels are scale/set/procedure.",
        "",
    ]


# ---------------------------------------------------------------- diagnostic phase
#
# For a few cells, the same replicates (real) and a Gaussian surrogate: (h, Z) drawn
# jointly normal with the real cell's mean and covariance (from an evaluation sample of
# N_EVAL draws), so second moments, beta* and the residual variance are the same and only
# the tails differ. Arms: CF-pkg and CF-ols (4-fold cross-fit), P34-pkg and P34-ols
# (independent pilot of 3R/4 draws, the training size of one cross-fit fold, so that
# CF - P34 isolates the dependence of cross-fitting), P1-ols, P8-ols and ORACLE. For each
# pilot arm and repeat: delta = beta_hat - beta*, the share of the conditional variance
# due to the error of the weights, share = delta' S delta / (sigma*^2 + delta' S delta),
# and the conditional skewness of the adjusted replicates given beta_hat, computed on the
# evaluation sample (0 for the surrogate). Coverage is then binned by share and by
# |conditional skewness|.

N_EVAL = 2**17
DIAG_CELLS = (
    ("gamma(4)", "x", "lin", "log x"),
    ("gamma(4)", "log", "lin", "log x"),
    ("gamma(4)", "x", "full", "1{x>6}"),
    ("beta(2,5)", "logit", "lin", "log x"),
    ("student-t(5)", "x", "lin", "|x|"),
)
DIAG_R = (32, 128)
DIAG_ARMS = ("CF-pkg", "CF-ols", "P34-pkg", "P34-ols", "P1-ols", "P8-ols", "ORACLE")
DIAG: list[dict] = []


def prepare_diag() -> None:
    names = [c.name for c in CASES]
    for di, (cn, sc, sn, hn) in enumerate(DIAG_CELLS):
        ci = names.index(cn)
        case = CASES[ci]
        j = list(case.hs).index(hn)
        tr = next(x for x in case.scales if x.name == sc).sets[sn]
        rng = np.random.default_rng(np.random.SeedSequence(SEED, spawn_key=(ci, 77, di)))
        h, zs = case.replicates(rng, N_EVAL)
        y, z = h[:, j], tr(zs[sc])
        beta = case.oracle[(sc, sn, hn)][0]
        joint = np.column_stack([y, z])
        DIAG.append(
            {
                "ci": ci,
                "label": f"{cn} h = {hn} on {sc}/{sn} (q = {z.shape[1]})",
                "j": j,
                "scale": sc,
                "tr": tr,
                "beta": beta,
                "y": y,
                "z": z,
                "sz": np.cov(z.T).reshape(z.shape[1], z.shape[1]),
                "s2": float(np.var(y - z @ beta)),
                "mean": np.concatenate([[case.truth[hn]], np.zeros(z.shape[1])]),
                "cov": np.cov(joint.T),
            }
        )


def diag_draw(cell: dict, gauss: bool, rng, n: int):
    if gauss:
        x = rng.multivariate_normal(cell["mean"], cell["cov"], size=n, method="eigh")
        return x[:, 0], x[:, 1:]
    h, zs = CASES[cell["ci"]].replicates(rng, n)
    return h[:, cell["j"]], cell["tr"](zs[cell["scale"]])


def diag_task(args):
    di, gauss, ri, lo, hi = args
    cell, r = DIAG[di], DIAG_R[ri]
    out = {a: [] for a in DIAG_ARMS}
    for rep in range(lo, hi):
        ss = np.random.SeedSequence(SEED, spawn_key=(1000 + di, int(gauss), ri, rep))
        rng = np.random.default_rng(ss)
        y, z = diag_draw(cell, gauss, rng, r)
        yp, zp = diag_draw(cell, gauss, rng, PILOT_MULT * r)
        for fname, fit in (("pkg", fit_control_weights), ("ols", ols_weights)):
            est = apply_control_variates(y, z, fitter=fit)
            adj = est.replicates
            out[f"CF-{fname}"].append((adj.mean(), adj.std(ddof=1) / np.sqrt(r), r - 1, 0, 0))
        for name, n_fit, fit in (
            ("P34-pkg", 3 * r // 4, fit_control_weights),
            ("P34-ols", 3 * r // 4, ols_weights),
            ("P1-ols", r, ols_weights),
            ("P8-ols", PILOT_MULT * r, ols_weights),
            ("ORACLE", 0, None),
        ):
            b = cell["beta"] if fit is None else np.asarray(fit(zp[:n_fit], yp[:n_fit]))
            adj = y - z @ b
            delta = b - cell["beta"]
            ev = delta @ cell["sz"] @ delta
            share = ev / (cell["s2"] + ev)
            cskew = 0.0 if gauss else moments(cell["y"] - cell["z"] @ b)[0]
            out[name].append((adj.mean(), adj.std(ddof=1) / np.sqrt(r), r - 1, share, cskew))
    return di, gauss, ri, {k: np.array(v) for k, v in out.items()}


def diag_report(lines: list[str], collected: dict) -> None:
    lines.append("Diagnostic phase: real replicates against a Gaussian surrogate with the same")
    lines.append("mean and covariance; coverage (MCSE), var/(s2/R); for pilot arms coverage by")
    lines.append("share of the conditional variance due to the weights' error (<0.1, 0.1-0.5,")
    lines.append(">0.5) and by |conditional skewness| (<0.5, 0.5-2, >2), with counts.")
    for di, cell in enumerate(DIAG):
        for ri, r in enumerate(DIAG_R):
            for gauss in (False, True):
                kind = "Gaussian surrogate" if gauss else "real"
                lines.append(f"-- {cell['label']}  R = {r}  {kind}")
                truth = cell["mean"][0]
                for arm in DIAG_ARMS:
                    a = np.vstack(collected[(di, gauss, ri, arm)])
                    est, se, dfree, share, cskew = a.T
                    tcrit = tq(int(dfree[0]))
                    hit = np.abs(est - truth) <= tcrit * se
                    cov = hit.mean()
                    n = len(hit)
                    ratio = np.var(est, ddof=1) / np.mean(se**2)
                    text = (
                        f"   {arm:8s} cov {cov:.3f} ({np.sqrt(cov * (1 - cov) / n):.3f})  "
                        f"ratio {ratio:5.2f}"
                    )
                    if arm.startswith("P"):
                        parts = []
                        for lo_b, hi_b in ((0, 0.1), (0.1, 0.5), (0.5, 1.01)):
                            m = (share >= lo_b) & (share < hi_b)
                            parts.append(f"{hit[m].mean():.3f}/{m.sum()}" if m.any() else "-")
                        text += "  by share " + " ".join(parts)
                        if not gauss:
                            parts = []
                            ask = np.abs(cskew)
                            for lo_b, hi_b in ((0, 0.5), (0.5, 2), (2, np.inf)):
                                m = (ask >= lo_b) & (ask < hi_b)
                                parts.append(f"{hit[m].mean():.3f}/{m.sum()}" if m.any() else "-")
                            text += "  by |skew| " + " ".join(parts)
                    lines.append(text)
    lines.append("")


def main() -> None:
    t0 = time.time()
    lines: list[str] = []
    header(lines)
    CASES.extend(build_iid_cases())
    CASES.extend(build_pool_cases())
    for i, c in enumerate(CASES):
        prepare_oracle(c, i)
    lines.append(f"setup {time.time() - t0:.0f} s")
    for c in CASES:
        lines.extend(c.notes)
    lines.append("")
    lines.append("Population (oracle sample or pool): per-replicate variance and moments of h;")
    lines.append("for each scale/set, the oracle variance ratio var(h - Z b*)/var(h), the")
    lines.append("skewness and excess kurtosis of h - Z b*, the largest excess kurtosis of a")
    lines.append("feature, and the oracle sample's mean of h - Z b* minus the truth in its sd.")
    for c in CASES:
        for hn in c.hs:
            sk, ku = c.h_stats[hn]
            lines.append(
                f"  {c.name:18s} {hn:14s} truth {c.truth[hn]:.6g}  var {c.sigma2[hn]:.4g}  "
                f"skew {sk:.2f}  exkurt {ku:.2f}"
            )
            for (sc, sn, h2), v in c.oracle.items():
                if h2 != hn:
                    continue
                _, var, osk, oku, zk, m, msd = v
                lines.append(
                    f"      {sc}/{sn:5s} q={len(v[0]):2d}  var ratio {var / c.sigma2[hn]:.4f}  "
                    f"skew {osk:6.2f}  exkurt {oku:8.2f}  max feature exkurt {zk:10.1f}  "
                    f"bias z {(m - c.truth[hn]) / msd:6.2f}"
                )
    lines.append("")

    tasks = [
        (ci, ri, lo, min(lo + CHUNK, REPEATS))
        for ci in range(len(CASES))
        for ri in range(len(R_VALUES))
        for lo in range(0, REPEATS, CHUNK)
    ]
    collected: dict = {}
    with mp.get_context("fork").Pool(WORKERS) as pool:
        for ci, ri, rows in pool.imap_unordered(task, tasks):
            for k, v in rows.items():
                collected.setdefault((ci, ri, k), []).append(v)
            sys.stderr.write(f"{time.time() - t0:.0f} s case {ci} R index {ri}\n")
    lines.append(f"simulation done at {time.time() - t0:.0f} s")
    lines.append("")

    hdr = (
        f"{'arm':26s} {'bias':>9s} {'z':>6s} {'var':>9s} {'s2/R':>9s} {'ratio':>6s} "
        f"{'cov (mcse)':>13s} {'lo':>5s} {'hi':>5s} {'VR':>6s} {'sdr':>5s} {'|sk|':>6s} "
        f"{'ku':>7s} {'nnz':>5s}"
    )
    for ci, c in enumerate(CASES):
        for hn in c.hs:
            for ri, r in enumerate(R_VALUES):
                lines.append(f"== {c.name}  h = {hn}  R = {r}  truth {c.truth[hn]:.6g}")
                lines.append(hdr)
                keys = [k for (cj, rj, k) in collected if cj == ci and rj == ri and k[3] == hn]
                keys.sort(key=lambda k: (k[0] != "-", k[0], k[1], ARM_ORDER.index(k[2])))
                for k in keys:
                    arr = np.vstack(collected[(ci, ri, k)])
                    m = cell(arr, c.truth[hn], c.sigma2[hn])
                    label = "plain" if k[2] == "plain" else f"{k[0]}/{k[1]}/{k[2]}"
                    lines.append(
                        f"{label:26s} {m['bias']:9.2e} {m['z']:6.2f} {m['var']:9.3e} "
                        f"{m['s2R']:9.3e} {m['ratio']:6.2f} {m['cov']:6.3f} ({m['mcse']:.3f}) "
                        f"{m['lo']:5.3f} {m['hi']:5.3f} {m['vr']:6.2f} {m['sdr']:5.2f} "
                        f"{m['sk']:6.2f} {m['ku']:7.2f} {m['nnz']:5.1f}"
                    )
                lines.append("")
    prepare_diag()
    dtasks = [
        (di, gauss, ri, lo, min(lo + CHUNK, REPEATS))
        for di in range(len(DIAG))
        for gauss in (False, True)
        for ri in range(len(DIAG_R))
        for lo in range(0, REPEATS, CHUNK)
    ]
    dcollected: dict = {}
    with mp.get_context("fork").Pool(WORKERS) as pool:
        for di, gauss, ri, rows in pool.imap_unordered(diag_task, dtasks):
            for k, v in rows.items():
                dcollected.setdefault((di, gauss, ri, k), []).append(v)
    diag_report(lines, dcollected)
    lines.append(f"total {time.time() - t0:.0f} s")
    sys.stdout.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
