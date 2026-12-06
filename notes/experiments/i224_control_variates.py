"""Which way of fitting Stein control-variate weights should be the default (#224, PR #213)?

Question: given the per-replicate estimates H_r of a coupled run and the per-replicate
Stein expectations Z_r (stein_basis), how should the weights beta of H_r - Z_r beta be
fitted? Eight estimators of E[h], all from the same coupled replicates of each repeat:

  A  none      the plain replicate mean.
  B  PR213     apply_control_variates(H, Z) with the PR's default field
               make_stein_field(mu, Sigma) and its default fitter (4-fold cross-fit).
  C  pilotOLS  the small field below; beta = least squares of h(x_i) on the centered Stein
               values A phi(x_i) over the states of an independent pilot (at most 4000);
               estimate = mean of H_r - Z_r beta over all R replicates.
  D  split     the small field; beta = least squares of H_r on Z_r (with intercept) over
               the first R/2 replicates, applied to the second R/2 only.
  E  pilotOLS  as C, with the PR's field in place of the small field.
  F  pilotFCW  the PR's field, weights from the PR's fitter fit_control_weights(Z_pilot,
               h_pilot, ndim=d) on the pilot states, applied to every replicate.
  G  pilotFCW  as F, with the small field.
  H  pilotRidge the PR's field, plain ridge on the standardized pilot features, the
               penalty of each observable chosen by exact leave-one-out over the pilot
               states on a log grid of 49 values from 1e-10 to 1e2 times s_max^2 (s_max:
               the largest singular value); no subset selection or shrinkage.

mu and Sigma = L L^T come from the pilot, adaptive_metropolis(target, initial, rng=s'),
whose seed s' is independent of the replicates' seed, so that beta in C and E is
independent of the replicates. The small field, in whitened coordinates
u = L^{-1}(x - mu): phi_k = L e_k f(u_k) for f in {1, u_k, tanh(u_k)}, k = 1..d, whose
divergence is f'(u_k) and whose Stein values, with g = grad log pi(x), are (L^T g)_k,
1 + u_k (L^T g)_k and sech^2(u_k) + tanh(u_k) (L^T g)_k.

Method: for each target and each R in (32, 128), M independent repeats (M = 200, 150 for
the banana, whose sample() is about 10 times slower; chosen to fit a 60-minute budget
on 2 worker processes); each repeat is
one sample(log_prob, initial, R, vectorize=True, rng=seed) (random-walk Metropolis, the
default kernel, tuned in the call) plus one pilot. Observables h = x_j and x_j^2. For
each estimator: the bias over the repeats against the exact expectation, with its
standard error; Var(A)/Var(estimator) across repeats; the coverage of the nominal 95%
Student-t interval (degrees of freedom: replicates used minus 1) with its Monte Carlo
standard error; and the wall time of evaluating the features and fitting, relative to
the time of sample(). Flags: coverage more than 3 MC standard errors below 0.95, or
|bias| above 3 standard errors.

Targets: Gaussian d=2 rho=0.7 and d=10 rho=0.7 (examples.gaussian); Gamma(4); Exp(1) in
x on the half line (log_prob -inf for x <= 0, which breaks the Stein identity at the
boundary, run on purpose) and Exp(1) sampled in u = log x by hand (the package has no
log warp), with h = e^u, e^{2u}; Student t with 3 and 2 degrees of freedom; the banana
of examples.banana; a logistic regression posterior (d=5, 100 synthetic observations,
N(0, I) prior), whose reference moments come from self-normalized importance sampling
with a multivariate t_5 proposal at the Laplace approximation (2 x 10^7 draws; its
standard errors are printed and added in quadrature to the SE of the bias).

Run, at 1c886af, the head of #213 before its rework, which removed the functions it calls:
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
     python notes/experiments/i224_control_variates.py > notes/experiments/i224_control_variates.out
"""

from __future__ import annotations

import multiprocessing as mp
import platform
import subprocess
import sys
import time
import warnings

import numpy as np
import scipy
from scipy import special, stats

import telescopic
from telescopic import Target, examples, sample
from telescopic.control_variates import (
    apply_control_variates,
    fit_control_weights,
    make_stein_field,
    stein_basis,
)
from telescopic.initial import Normal, Uniform
from telescopic.tuning import adaptive_metropolis

SEED = 224
R_VALUES = (32, 128)
WORKERS = 2
PILOT_STATES = 4000
DEFAULT_M = 200
REF_CHUNKS = 100  # 200,000 draws each
EST = (
    "A none",
    "B PR213",
    "C pilotOLS",
    "D split",
    "E pilotOLS+PRfield",
    "F pilotFCW+PRfield",
    "G pilotFCW+small",
    "H pilotRidge+PRfield",
)
RIDGE_GRID = np.logspace(-10, 2, 49)  # penalties relative to the largest squared singular value


# ---------------------------------------------------------------- targets
def _t_log_prob(x, nu):
    return -0.5 * (nu + 1) * np.log1p(x[..., 0] ** 2 / nu)


def _t_grad(x, nu):
    return -(nu + 1) * x / (nu + x**2)


def _gamma_log_prob(x):
    with np.errstate(divide="ignore", invalid="ignore"):
        v = 3.0 * np.log(x[..., 0]) - x[..., 0]
    return np.where(x[..., 0] > 0, v, -np.inf)


def _gamma_grad(x):
    return 3.0 / x - 1.0


def _exp_log_prob(x):
    return np.where(x[..., 0] > 0, -x[..., 0], -np.inf)


def _exp_grad(x):
    return -np.ones_like(x)


def _logexp_log_prob(u):
    return u[..., 0] - np.exp(u[..., 0])


def _logexp_grad(u):
    return 1.0 - np.exp(u)


_rng_data = np.random.default_rng(20261206)
LOGIT_X = np.column_stack([np.ones(100), _rng_data.standard_normal((100, 4))])
LOGIT_Y = (
    _rng_data.random(100) < special.expit(LOGIT_X @ np.array([0.5, -1.0, 1.0, 0.25, -0.5]))
).astype(float)


def _logit_log_prob(b):
    eta = b @ LOGIT_X.T
    return np.sum(LOGIT_Y * eta - np.logaddexp(0.0, eta), axis=-1) - 0.5 * np.sum(b**2, axis=-1)


def _logit_grad(b):
    eta = b @ LOGIT_X.T
    return (LOGIT_Y - special.expit(eta)) @ LOGIT_X - b


def _logit_reference():
    # Laplace approximation by Newton, then self-normalized importance sampling with a
    # multivariate t_5 proposal of the Laplace covariance.
    b = np.zeros(5)
    for _ in range(50):
        p = special.expit(LOGIT_X @ b)
        hess = -(LOGIT_X.T * (p * (1 - p))) @ LOGIT_X - np.eye(5)
        b = b - np.linalg.solve(hess, _logit_grad(b))
    cov = np.linalg.inv(-hess)
    prop = stats.multivariate_t(loc=b, shape=cov, df=5)
    rng = np.random.default_rng(7)
    shift = float(_logit_log_prob(b) - prop.logpdf(b))
    sw, sw2, swh, sw2h, sw2h2 = 0.0, 0.0, np.zeros(10), np.zeros(10), np.zeros(10)
    for _ in range(REF_CHUNKS):
        draws = prop.rvs(size=200_000, random_state=rng)
        w = np.exp(_logit_log_prob(draws) - prop.logpdf(draws) - shift)
        hv = np.hstack([draws, draws**2])
        sw, sw2 = sw + w.sum(), sw2 + np.sum(w**2)
        swh, sw2h, sw2h2 = swh + w @ hv, sw2h + w**2 @ hv, sw2h2 + w**2 @ hv**2
    mean = swh / sw
    # Delta-method SE of the ratio: sum w^2 (h - mean)^2 / (sum w)^2, expanded.
    se = np.sqrt(np.maximum(sw2h2 - 2 * mean * sw2h + mean**2 * sw2, 0.0)) / sw
    ess = sw**2 / sw2
    return mean, se, ess


def targets():
    g2, g10, ban = examples.gaussian(2, 0.7), examples.gaussian(10, 0.7), examples.banana()

    def gauss_truth(ex):
        return np.concatenate([ex.mean, np.diag(ex.cov) + ex.mean**2])

    t3 = (lambda x: _t_log_prob(x, 3.0), lambda x: _t_grad(x, 3.0))
    t2 = (lambda x: _t_log_prob(x, 2.0), lambda x: _t_grad(x, 2.0))
    # name, log_prob, grad, initial, h, truth, mask of observables with finite Var(h)
    return {
        "gauss2": (g2.log_prob, g2.grad, g2.initial, None, gauss_truth(g2), None),
        "gauss10": (g10.log_prob, g10.grad, g10.initial, None, gauss_truth(g10), None),
        "gamma4": (
            _gamma_log_prob,
            _gamma_grad,
            Uniform([0.5], [10.0]),
            None,
            np.array([4.0, 20.0]),
            None,
        ),
        "exp_x(-inf)": (
            _exp_log_prob,
            _exp_grad,
            Uniform([0.05], [4.0]),
            None,
            np.array([1.0, 2.0]),
            None,
        ),
        "exp_logx": (
            _logexp_log_prob,
            _logexp_grad,
            Normal([0.0], [[4.0]]),
            "exp",
            np.array([1.0, 2.0]),
            None,
        ),
        "t3": (*t3, Normal([0.0], [[9.0]]), None, np.array([0.0, 3.0]), [True, False]),
        "t2": (*t2, Normal([0.0], [[9.0]]), "x_only", np.array([0.0]), [False]),
        "banana": (
            ban.log_prob,
            ban.grad,
            ban.initial,
            None,
            np.array([1.0, 1.5, 1.5, 4.8]),
            None,
        ),
        "logistic5": (
            _logit_log_prob,
            _logit_grad,
            Normal(np.zeros(5), np.eye(5)),
            None,
            None,  # filled in main from the importance-sampling reference
            None,
        ),
    }


def h_function(kind):
    if kind == "exp":
        return lambda u: np.hstack([np.exp(u), np.exp(2 * u)])
    if kind == "x_only":
        return lambda x: np.asarray(x, dtype=float).copy()
    return lambda x: np.hstack([x, x**2])


# ---------------------------------------------------------------- small field
def small_field(mu, cov):
    chol = np.linalg.cholesky(cov)
    inv = np.linalg.inv(chol)
    d = len(mu)

    def phi_and_div(points):
        u = (np.asarray(points) - mu) @ inv.T
        n = len(u)
        th = np.tanh(u)
        f = np.concatenate([np.ones((n, d)), u, th], axis=1)  # (n, 3d)
        df = np.concatenate([np.zeros((n, d)), np.ones((n, d)), 1 - th**2], axis=1)
        cols = np.concatenate([chol.T] * 3, axis=0)  # row k: L e_k
        phi = f[:, :, None] * cols[None, :, :]
        return phi, df

    return phi_and_div


def stein_values(target, field, points):
    _, grad = target.log_prob_and_grad(points)
    phi, div = field(points)
    return np.einsum("nqd,nd->nq", phi, grad) + div


def ols(features, response):
    fc = features - features.mean(axis=0)
    rc = response - response.mean(axis=0)
    beta, *_ = np.linalg.lstsq(fc, rc, rcond=None)
    return beta


def ridge_loo(features, response):
    # Ridge on standardized, centered features; the penalty of each response column is the
    # grid value of least exact leave-one-out error, from one SVD:
    # LOO residual_i = residual_i / (1 - H_ii).
    fc = features - features.mean(axis=0)
    rc = response - response.mean(axis=0)
    scale = fc.std(axis=0)
    keep = scale > 1e-12 * max(1.0, float(scale.max()))
    beta = np.zeros((features.shape[1], response.shape[1]))
    if not np.any(keep):
        return beta, np.full(response.shape[1], np.nan)
    u, sv, vt = np.linalg.svd(fc[:, keep] / scale[keep], full_matrices=False)
    coef = u.T @ rc  # (k, p)
    lams = RIDGE_GRID * sv[0] ** 2
    shrink = sv[None, :] ** 2 / (sv[None, :] ** 2 + lams[:, None])  # (L, k)
    hat = (u**2) @ shrink.T  # (n, L)
    loo = np.empty((len(lams), response.shape[1]))
    for i, f in enumerate(shrink):
        resid = rc - u @ (f[:, None] * coef)
        loo[i] = np.mean((resid / (1 - hat[:, i : i + 1])) ** 2, axis=0)
    best = np.argmin(loo, axis=0)
    for j, b in enumerate(best):
        w = vt.T @ ((sv / (sv**2 + lams[b])) * coef[:, j])
        beta[keep, j] = w / scale[keep]
    return beta, RIDGE_GRID[best]


def summarize(values):
    n = len(values)
    mean = values.mean(axis=0)
    se = values.std(axis=0, ddof=1) / np.sqrt(n)
    t = stats.t.ppf(0.975, n - 1)
    return mean, mean - t * se, mean + t * se


# ---------------------------------------------------------------- one repeat
def one_repeat(task):
    name, r_count, m, _truth = task
    warnings.simplefilter("ignore")
    log_prob, grad, initial, hkind, _, _ = targets()[name]
    h = h_function(hkind)
    idx = list(targets()).index(name)
    seed_rep = np.random.SeedSequence([SEED, idx, r_count, m, 0])
    seed_pilot = np.random.SeedSequence([SEED, idx, r_count, m, 1])
    target = Target(log_prob, grad, vectorize=True)
    out, times, fails = {}, {}, []

    t0 = time.perf_counter()
    result = sample(log_prob, initial, n_replicates=r_count, vectorize=True, rng=seed_rep)
    times["sample"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    pilot = adaptive_metropolis(target, initial, rng=seed_pilot)
    times["pilot"] = time.perf_counter() - t0
    states = pilot.samples.reshape(-1, pilot.samples.shape[2])
    if len(states) > PILOT_STATES:
        states = states[np.linspace(0, len(states) - 1, PILOT_STATES).astype(int)]
    mu, cov = states.mean(axis=0), np.atleast_2d(np.cov(states, rowvar=False))
    cov = cov + 1e-12 * np.trace(cov) / len(mu) * np.eye(len(mu))
    measure = result.measure
    big = measure.per_replicate(h)  # H, (R, p)
    out["A none"] = summarize(big)

    t0 = time.perf_counter()
    pr_field = make_stein_field(mu, cov)
    z_pr = stein_basis(target, measure, pr_field)
    times["z_pr"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    try:
        est = apply_control_variates(big, z_pr)
        out["B PR213"] = (est.value, est.interval[0], est.interval[1])
    except (ValueError, np.linalg.LinAlgError) as err:  # recorded, not hidden
        fails.append(f"B: {type(err).__name__}: {err}")
    times["fit_B"] = time.perf_counter() - t0

    sm_field = small_field(mu, cov)
    t0 = time.perf_counter()
    z_sm = stein_basis(target, measure, sm_field)
    times["z_sm"] = time.perf_counter() - t0

    hx = h(states)
    d = states.shape[1]
    t0 = time.perf_counter()
    feat_sm = stein_values(target, sm_field, states)
    times["pf_sm"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    feat_pr = stein_values(target, pr_field, states)
    times["pf_pr"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    beta = ols(feat_sm, hx)
    out["C pilotOLS"] = summarize(big - z_sm @ beta)
    times["fit_C"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    half = r_count // 2
    beta_d = ols(z_sm[:half], big[:half])
    out["D split"] = summarize(big[half:] - z_sm[half:] @ beta_d)
    times["fit_D"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    beta_e = ols(feat_pr, hx)
    out["E pilotOLS+PRfield"] = summarize(big - z_pr @ beta_e)
    times["fit_E"] = time.perf_counter() - t0

    for key, feats, z_rep in (("F", feat_pr, z_pr), ("G", feat_sm, z_sm)):
        t0 = time.perf_counter()
        try:
            beta_f = fit_control_weights(feats, hx, ndim=d)
            label = "F pilotFCW+PRfield" if key == "F" else "G pilotFCW+small"
            out[label] = summarize(big - z_rep @ beta_f)
        except (ValueError, np.linalg.LinAlgError) as err:  # recorded, not hidden
            fails.append(f"{key}: {type(err).__name__}: {err}")
        times["fit_" + key] = time.perf_counter() - t0

    t0 = time.perf_counter()
    beta_h, lam_h = ridge_loo(feat_pr, hx)
    out["H pilotRidge+PRfield"] = summarize(big - z_pr @ beta_h)
    times["fit_H"] = time.perf_counter() - t0
    times["lam_H"] = float(np.median(np.log10(lam_h)))
    return name, r_count, m, out, times, fails, z_pr.shape[1], z_sm.shape[1]


# ---------------------------------------------------------------- aggregation
def _records(truth, truth_se, finite, vals, var_a):
    # One record per (estimator, observable): bias, its SE, z, variance ratio, coverage.
    recs = {}
    for e in EST:
        est, lo, hi = vals[e]
        n = len(est)
        for j in range(len(truth)):
            if n < 2:
                recs[e, j] = None
                continue
            sd = est[:, j].std(ddof=1)
            bias = est[:, j].mean() - truth[j]
            se = np.hypot(sd / np.sqrt(n), truth_se[j])
            exact = sd < 1e-9 * max(1.0, abs(truth[j]))
            cover = float(np.mean((lo[:, j] <= truth[j]) & (truth[j] <= hi[:, j])))
            mcse = np.sqrt(0.95 * 0.05 / n)
            infinite = finite is not None and not finite[j]
            flag = ""
            if not exact:
                if cover < 0.95 - 3 * mcse:
                    flag += "UNDERCOVER "
                if abs(bias) > 3 * se:
                    flag += "BIAS"
            recs[e, j] = {
                "bias": bias,
                "se": se,
                "z": bias / se if se > 0 else 0.0,
                "vr": var_a[j] / sd**2 if sd > 0 else np.inf,
                "cover": cover,
                "mcse": mcse,
                "exact": exact,
                "infinite": infinite,
                "flag": flag.strip(),
                "n": n,
            }
    return recs


def report(name, truth, truth_se, finite, runs, labels):
    lines, flags, stats_out = [], [], {}
    p = len(truth)
    for r_count in R_VALUES:
        rows = runs.get(r_count)
        if not rows:
            continue
        tim = {k: np.array([row[4][k] for row in rows]) for k in rows[0][4]}
        ts = tim["sample"]
        over = {
            "A none": np.zeros_like(ts),
            "B PR213": tim["z_pr"] + tim["fit_B"],
            "C pilotOLS": tim["z_sm"] + tim["pf_sm"] + tim["fit_C"],
            "D split": tim["z_sm"] + tim["fit_D"],
            "E pilotOLS+PRfield": tim["z_pr"] + tim["pf_pr"] + tim["fit_E"],
            "F pilotFCW+PRfield": tim["z_pr"] + tim["pf_pr"] + tim["fit_F"],
            "G pilotFCW+small": tim["z_sm"] + tim["pf_sm"] + tim["fit_G"],
            "H pilotRidge+PRfield": tim["z_pr"] + tim["pf_pr"] + tim["fit_H"],
        }
        nfail = {e: sum(e not in row[3] for row in rows) for e in EST}
        lines.append(
            f"\n  R = {r_count}, M = {len(rows)} repeats; q(PR field) = {rows[0][6]}, "
            f"q(small field) = {rows[0][7]}; median time of sample() {np.median(ts):.3f} s, "
            f"of the pilot {np.median(tim['pilot']):.3f} s ({np.median(tim['pilot'] / ts):.2f} x); "
            f"H's LOO penalty / s_max^2: median 10^{np.median(tim['lam_H']):.1f}"
        )
        if any(nfail.values()):
            lines.append(f"  estimator raised in (repeats): {nfail}")
            msgs = sorted({msg for row in rows for msg in row[5]})
            lines.extend(f"    {msg}" for msg in msgs[:3])
        vals = {}
        for e in EST:
            ok = [row[3][e] for row in rows if e in row[3]]
            vals[e] = tuple(np.array([o[i] for o in ok]).reshape(len(ok), p) for i in range(3))
        recs = _records(truth, truth_se, finite, vals, vals["A none"][0].var(axis=0, ddof=1))
        for e in EST:
            good = [recs[e, j] for j in range(p) if recs[e, j] and not recs[e, j]["infinite"]]
            stats_out[r_count, e] = {
                "vr": [g["vr"] for g in good],
                "flags": sum(bool(g["flag"]) for g in good),
                "cover_min": min((g["cover"] for g in good if not g["exact"]), default=np.nan),
                "ovh": float(np.median(over[e] / ts)),
            }
            for j in range(p):
                rec = recs[e, j]
                if rec and rec["flag"]:
                    flags.append((name, r_count, labels[j], e, rec))
        if p <= 4:
            lines.append(
                f"  {'obs':<7}{'estimator':<21}{'bias':>10} {'SE':>8} {'z':>7} {'VarA/Var':>9}"
                f" {'cover':>6} {'MCSE':>5} {'ovh/samp':>8}  flag"
            )
            for j in range(p):
                for e in EST:
                    rec = recs[e, j]
                    if rec is None:
                        lines.append(f"  {labels[j]:<7}{e:<21} (raised in every repeat)")
                        continue
                    note = rec["flag"]
                    if rec["exact"]:
                        note = "exact to rounding (sd < 1e-9): coverage meaningless"
                    if rec["infinite"] and e == EST[0]:
                        note = (note + " [Var_pi(h) infinite]").strip()
                    lines.append(
                        f"  {labels[j]:<7}{e:<21}{rec['bias']:>+10.2e} {rec['se']:>8.1e}"
                        f" {rec['z']:>+7.1f} {rec['vr']:>9.3g} {rec['cover']:>6.3f}"
                        f" {rec['mcse']:>5.3f} {np.median(over[e] / ts):>8.3f}  {note}"
                    )
        else:
            lines.append(
                "  (summarized over coordinates j: median and worst over the group)\n"
                f"  {'group':<7}{'estimator':<21}{'med|z|':>6} {'max|z|':>6} {'medVR':>9}"
                f" {'minVR':>9} {'meanCov':>7} {'minCov':>6} {'MCSE':>5} {'ovh/samp':>8}  flags"
            )
            d = p // 2
            for gname, idx in (("x_j", range(d)), ("x_j^2", range(d, p))):
                for e in EST:
                    rs = [recs[e, j] for j in idx if recs[e, j]]
                    if not rs:
                        lines.append(f"  {gname:<7}{e:<21} (raised in every repeat)")
                        continue
                    z = np.abs([r["z"] for r in rs])
                    vr = np.array([r["vr"] for r in rs])
                    cov = np.array([r["cover"] for r in rs])
                    nflag = sum(bool(r["flag"]) for r in rs)
                    nexact = sum(r["exact"] for r in rs)
                    note = f"{nflag} of {len(rs)} flagged"
                    if nexact:
                        note += f"; {nexact} exact to rounding"
                    lines.append(
                        f"  {gname:<7}{e:<21}{np.median(z):>6.1f} {z.max():>6.1f}"
                        f" {np.median(vr):>9.3g} {vr.min():>9.3g} {cov.mean():>7.3f}"
                        f" {cov.min():>6.3f} {rs[0]['mcse']:>5.3f} {np.median(over[e] / ts):>8.3f}"
                        f"  {note}"
                    )
    return lines, flags, stats_out


def main():
    t_start = time.perf_counter()
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    print("i224: fitting Stein control-variate weights (PR #213)")
    print(
        f"commit {commit}; {platform.machine()} {platform.processor() or ''} "
        f"{mp.cpu_count()} cores, {WORKERS} worker processes, OMP/OPENBLAS threads 1; "
        f"python {platform.python_version()}, numpy {np.__version__}, scipy {scipy.__version__}, "
        f"telescopic {telescopic.__version__}"
    )
    tg = targets()
    ref_mean, ref_se, ref_ess = _logit_reference()
    print(
        f"logistic5 reference (self-normalized IS, {REF_CHUNKS * 200_000:.0e} draws, ESS "
        f"{ref_ess:.0f}): E[x] = {np.round(ref_mean[:5], 4).tolist()}, "
        f"E[x^2] = {np.round(ref_mean[5:], 4).tolist()}, SE {np.array2string(ref_se, precision=1)}"
    )
    # Banana's sample() costs about 10 times the others', so it gets fewer repeats.
    m_by_target = {"banana": 150}
    m_by_target.update({name: int(a) for name, a in (s.split("=") for s in sys.argv[1:])})
    default_m = DEFAULT_M
    tasks = []
    for name in tg:
        for r_count in R_VALUES:
            for m in range(m_by_target.get(name, default_m)):
                tasks.append((name, r_count, m, None))
    print(f"repeats per target and R: {[(n, m_by_target.get(n, default_m)) for n in tg]}")
    collected: dict[str, dict[int, list]] = {name: {} for name in tg}
    with mp.Pool(WORKERS) as pool:
        for row in pool.imap_unordered(one_repeat, tasks, chunksize=1):
            collected[row[0]].setdefault(row[1], []).append(row)

    all_flags, summary = [], {}
    for name, spec in tg.items():
        truth = ref_mean if name == "logistic5" else spec[4]
        truth_se = ref_se if name == "logistic5" else np.zeros_like(truth)
        d = len(truth) // (1 if spec[3] == "x_only" else 2)
        if spec[3] == "x_only":
            labels = [f"x{j}" for j in range(d)]
        elif spec[3] == "exp":
            labels = ["x=e^u", "x^2"]
        else:
            labels = [f"x{j}" for j in range(d)] + [f"x{j}^2" for j in range(d)]
        print(f"\n=== {name} (exact: {np.round(truth, 4).tolist()})")
        lines, flags, stats_out = report(name, truth, truth_se, spec[5], collected[name], labels)
        print("\n".join(lines))
        all_flags.extend(flags)
        summary[name] = stats_out

    print("\n=== flagged (coverage < 0.95 - 3 MCSE or |bias| > 3 SE; exact-to-rounding excluded)")
    for name, r_count, label, e, rec in all_flags:
        tail = "  (Var_pi(h) infinite)" if rec["infinite"] else ""
        print(
            f"  {name:<12} R={r_count:<4} {label:<7} {e:<20} bias {rec['bias']:+.2e} "
            f"(z {rec['z']:+.1f}), coverage {rec['cover']:.3f}{tail}"
        )

    print(
        "\n=== summary table, over the observables with finite Var_pi(h): median and worst "
        "(lowest) VarA/Var ('exact': above 1e12, rounding-level variance), lowest coverage "
        "(exact-to-rounding observables excluded), flagged observables, median overhead / "
        "time of sample()"
    )
    print(
        f"  {'target':<12} {'R':>4}  {'estimator':<21} {'medVR':>9} {'worstVR':>9} "
        f"{'minCov':>6} {'flags':>5} {'ovh':>6}"
    )

    def vr_text(value):
        return "exact" if value > 1e12 else f"{value:.3g}"

    for name in tg:
        for r_count in R_VALUES:
            for e in EST[1:]:
                st = summary[name].get((r_count, e))
                if st is None or not st["vr"]:
                    print(f"  {name:<12} {r_count:>4}  {e:<21} (no finite-variance observable)")
                    continue
                print(
                    f"  {name:<12} {r_count:>4}  {e:<21} {vr_text(np.median(st['vr'])):>9} "
                    f"{vr_text(min(st['vr'])):>9} {st['cover_min']:>6.3f} {st['flags']:>5d} "
                    f"{st['ovh']:>6.3f}"
                )
    print(f"\ntotal wall time {time.perf_counter() - t_start:.0f} s")


if __name__ == "__main__":
    main()
