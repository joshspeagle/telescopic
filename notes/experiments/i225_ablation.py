"""Issue 225: ablation of the planner's building blocks inside its own recipe.

Run from the checkout root:

    PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        python notes/experiments/i225_ablation.py run --workers 3 --raw DIR
    PYTHONPATH=src:. python notes/experiments/i225_ablation.py report --raw DIR > \
        notes/experiments/i225_ablation.out

The run writes one JSON file per (case, arm) into DIR; the report reads them.

Question. Inside ``telescopic.planning.plan_sampler``'s recipe, what does each building
block contribute? Each ablation arm changes exactly one piece of the plan and keeps the
rest of the planner's logic (strategy branch, warp, initial distribution, window
calibration rule, which is re-applied to the changed kernel). Every arm is built by
replacing one name in the ``telescopic.planning`` module namespace for the duration of a
``plan_sampler`` call (``src/`` is not edited):

- ``base``: the plan as #220 builds it.
- ``A1 mala``: ``TamedMALA`` -> ``MALA`` with the same covariance and the same step-size
  rule (the warmup, the scan and the final kernel all use MALA).
- ``A2 bounded``: ``TamedMALA`` -> the H5 kernel of i223 (``ThresholdMALA``): whitened
  drift h unchanged where |h_i| <= c, sign(h_i)(c + c tanh((|h_i| - c)/c)) beyond, c = 5 eps.
- ``A3 dual-avg``: ``scan_step_size`` -> ``tuning.dual_averaging`` for the same kernel
  factory, covariance and target (u-space target where the plan is warped), toward the
  kernel's own target acceptance (0.574) from the kernel's own first step size
  (1.65 d^-1/6), 1000 steps of 4 chains started at 4 draws of the distribution the scan
  would have drawn its pairs from.
- ``A4a no-CV``: the baseline's replicates estimated by ``Result.estimate``.
- ``A4b fixed-CV``: the baseline's Stein field with weights from ``fit_control_weights``
  fitted on 1280 independent pilot states (32 single chains of the plan's kernel from the
  plan's initial distribution, 50 steps, last 40 kept; own seed), applied to every
  replicate (arm F of i224). Pilot-state cost is setup cost.
- ``A5 no-warp``: the detected warp replaced by the identity of the same family
  (``PolynomialShearWarp({})`` or ``ExponentialScaleWarp`` with gamma = 0), with the
  plan's centre mapped to x-space; same TamedMALA + Independence mixture, alpha, warmup
  and calibration rule on the original coordinates.
- ``A6 no-indep``: ``Mixture([k, Independence(..)], w)`` -> ``k``.
- ``A7 normal-init``: ``StudentT(loc, scale, df, weights)`` initial -> a Normal (or
  Normal mixture) with the same locations, scale matrices and weights.
- ``D auto`` and ``D mala``: ``telescopic.CoupledSampler`` with ``kernel="auto"`` and with
  ``MALA()``, all settings automatic, ``Result.estimate``; context only.

Seeds. Repeat j of every arm uses the planning seed TUNING_SEED (j = 0) or
SeedSequence([TUNING_SEED, j]), the replicate seed ESTIMATOR_SEED (j = 0) or
SeedSequence([ESTIMATOR_SEED, j]), and the pilot-state seed SeedSequence([PILOT_STATE_SEED,
j]); so repeat 0 of ``base`` is #220's plan and every arm shares random numbers with the
baseline where its kernel consumes them alike. Each repeat re-plans, so the repeats
measure the whole system, planning randomness included.

Costs are pointwise log-density plus gradient evaluations (``Target`` counters). Setup is
everything before the replicates; the cost per replicate of an estimate with control
variates includes the ``stein_basis`` evaluations.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import signal
import subprocess
import sys
import time
import traceback
import warnings
from concurrent.futures import as_completed
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
from telescopic.control_variates import apply_control_variates, fit_control_weights, stein_basis

from benchmarks import registered, research
from telescopic import CoupledSampler, Target, engine, planning
from telescopic._linalg import matvec
from telescopic._random import TUNING, Streams, replicate_generator, root_seed
from telescopic.initial import StudentT, as_initial, draw
from telescopic.kernels import MALA, TamedMALA
from telescopic.kernels.base import State
from telescopic.results import Result
from telescopic.tuning import N_CHAINS, PilotRun, dual_averaging
from telescopic.warps import ExponentialScaleWarp, PolynomialShearWarp

TUNING_SEED = registered.TUNING_SEED
ESTIMATOR_SEED = 20261206  # #220's estimator seed
PILOT_STATE_SEED = 20261207
R = 64
# I225_M and I225_MD override the repeats, for smoke tests only.
M_PLANNER = int(os.environ.get("I225_M", "200"))
M_DEFAULT = int(os.environ.get("I225_MD", "30"))
MAX_ITER = 10_000
DEFAULT_GIVE_UP = 5  # a default arm stops after this many failed repeats with no success
# A default arm adds no repeat once its task has run DEFAULT_SECONDS, and a default repeat
# still running after REPEAT_TIMEOUT seconds is an error. The first ten default tasks to
# finish (see the report) ran with 600 and 900; the rest with 300 and 300, set lower when
# the run was restarted to fit the time budget.
DEFAULT_SECONDS = int(os.environ.get("I225_DEFAULT_SECONDS", "300"))
REPEAT_TIMEOUT = int(os.environ.get("I225_REPEAT_TIMEOUT", "300"))
PRECISION = 0.01

CASES = (
    ("rotated_gaussian", 100),
    ("banana", 2),
    ("banana", 20),
    ("funnel", 10),
    ("mixture_equal_6", 2),
    ("mixture_equal_6", 10),
    ("mixture", 10),
    ("four_mode", 10),
    ("logistic", 6),
    ("normal_means", 10),
    ("supernova", 4),
)
ARMS = ("base", "A1", "A2", "A3", "A5", "A6", "A7", "Dauto", "Dmala")
ARM_LABEL = {
    "base": "base (plan, 4-fold CV)",
    "A4a": "A4a no CV",
    "A4b": "A4b fixed-weight CV",
    "A1": "A1 TamedMALA->MALA",
    "A2": "A2 TamedMALA->bounded",
    "A3": "A3 scan->dual avg",
    "A5": "A5 warp removed",
    "A6": "A6 Independence removed",
    "A7": "A7 StudentT->Normal init",
    "Dauto": "D sample(auto)",
    "Dmala": "D sample(MALA)",
}
WARPED = ("warped_shear", "warped_exponential")


# ---------------------------------------------------------------------------- arms


class ThresholdMALA(TamedMALA):
    """MALA whose whitened drift is unchanged up to 5 eps and bounded by 10 eps beyond (i223 H5)."""

    def __init__(self, step_size: float | None = None, *, cov: Any = None) -> None:
        super().__init__(step_size, cov=cov, alpha=1.0)

    def _with_cov(self, cov: Any) -> ThresholdMALA:
        return ThresholdMALA(self.step_size, cov=cov)

    def _drift(self, state: State, factor: Any, blas: bool) -> Any:
        raw = matvec(factor.T, state.grad, blas=blas)
        c = 5.0 * float(self.step_size)  # type: ignore[arg-type]
        with np.errstate(over="ignore", invalid="ignore"):
            size = np.abs(raw)
            bounded = np.copysign(c + c * np.tanh((size - c) / c), raw)
            return np.where(size > c, bounded, raw)

    def __repr__(self) -> str:
        return f"ThresholdMALA(step_size={self.step_size}, c=5*step_size)"


class _NormalInit:
    """A Normal (mixture) with the locations, scale matrices and weights of a StudentT."""

    def __init__(self, student: StudentT) -> None:
        self._s = student

    def rvs(self, *, random_state: np.random.Generator) -> np.ndarray:
        s = self._s
        if len(s._means) == 1:
            index = 0
        else:
            u = float(random_state.random())
            index = min(int(np.searchsorted(s._cumulative, u, side="right")), s._last)
        z = random_state.standard_normal(s._means.shape[1])
        return s._means[index] + s._chols[index] @ z


HITS: dict[str, int] = {}


def _hit(key: str) -> None:
    HITS[key] = HITS.get(key, 0) + 1


def _tamed_to_mala(step_size=None, *, cov=None, alpha=0.5):
    _hit("tamed")
    return MALA(step_size, cov=cov)


def _tamed_to_bounded(step_size=None, *, cov=None, alpha=0.5):
    _hit("tamed")
    return ThresholdMALA(step_size, cov=cov)


def _dual_averaging_scan(
    kernel_at,
    target,
    initial,
    cov,
    rng=None,
    *,
    candidates=None,
    n_pairs=8,
    n_steps=8,
    target_acceptance=0.574,
):
    _hit("scan")
    root = root_seed(rng)
    dist = as_initial(initial)
    d = len(np.asarray(cov))
    gen = replicate_generator(root, TUNING, 0)
    starts = []
    for _ in range(200):
        point = draw(dist, gen, d)
        if np.isfinite(target.log_prob(point[None, :])[0]):
            starts.append(point)
        if len(starts) == N_CHAINS:
            break
    starts_arr = np.asarray(starts, dtype=np.float64)
    first_kernel = kernel_at(1.0)
    pilot = PilotRun(
        samples=starts_arr[:, None, :],
        log_prob=target.log_prob(starts_arr)[:, None],
        acceptance=np.zeros(N_CHAINS),
        n_steps=1,
        initial_var=np.var(starts_arr, axis=0),
    )
    return dual_averaging(
        kernel_at,
        target,
        pilot,
        root,
        first_kernel.target_acceptance,
        first_kernel._first_step_size(d),
    )


_ORIGINAL_BUILD_WARPED = planning._build_warped_plan


def _build_without_warp(target, warp, finite_starts, *, u_center, **kwargs):
    _hit("warp")
    d = warp.ndim
    x_center = warp.u_to_x(np.asarray(u_center, dtype=np.float64)[None, :])[0]
    if isinstance(warp, PolynomialShearWarp):
        identity = PolynomialShearWarp({}, shifts=np.zeros(d), ndim=d)
    else:
        identity = ExponentialScaleWarp(warp.driver, np.zeros(d), shifts=warp.shifts)
    return _ORIGINAL_BUILD_WARPED(target, identity, finite_starts, u_center=x_center, **kwargs)


def _first_component(kernels, weights):
    _hit("mixture")
    return kernels[0]


def _student_to_normal(mean, cov, df=4, *, weights=None):
    _hit("studentt")
    return _NormalInit(StudentT(mean, cov, df, weights=weights))


PATCHES: dict[str, dict[str, Any]] = {
    "base": {},
    "A1": {"TamedMALA": _tamed_to_mala},
    "A2": {"TamedMALA": _tamed_to_bounded},
    "A3": {"scan_step_size": _dual_averaging_scan},
    "A5": {"_build_warped_plan": _build_without_warp},
    "A6": {"Mixture": _first_component},
    "A7": {"StudentT": _student_to_normal},
}


@contextmanager
def patched(arm: str):
    saved = {name: getattr(planning, name) for name in PATCHES[arm]}
    for name, value in PATCHES[arm].items():
        setattr(planning, name, value)
    try:
        yield
    finally:
        for name, value in saved.items():
            setattr(planning, name, value)


def applicable(arm: str, strategy: str, kernel_name: str) -> bool:
    """Whether the baseline plan of a case (repeat 0) holds the piece the arm replaces."""
    if arm in ("A1", "A2"):
        return strategy in (*WARPED, "tamed")
    if arm == "A5":
        return strategy in WARPED
    if arm == "A6":
        return kernel_name == "Mixture"
    if arm == "A7":
        return strategy in ("unimodal", "multimodal")
    return True


# ------------------------------------------------------------------------- running


def _seed(base: int, j: int) -> Any:
    return base if j == 0 else np.random.SeedSequence([base, j])


def _count(target: Target) -> int:
    return int(target.n_log_prob + target.n_grad)


def _pointwise_stein(target: Target, field: Any, points: np.ndarray) -> np.ndarray:
    _, grads = target.log_prob_and_grad(points)
    parts = []
    for start in range(0, len(points), 128):
        phi, div = field(points[start : start + 128])
        parts.append(np.einsum("nqd,nd->nq", phi, grads[start : start + 128]) + div)
    return np.vstack(parts)


def _pilot_states(target: Target, plan: Any, seed: Any) -> np.ndarray:
    root = root_seed(seed)
    n_chains, n_steps, burn = 32, 50, 10
    gen = replicate_generator(root, TUNING, 0)
    d = plan.kernel.ndim
    starts = []
    for _ in range(50 * n_chains):
        point = draw(plan.initial, gen, d)
        if np.isfinite(target.log_prob(point[None, :])[0]):
            starts.append(point)
        if len(starts) == n_chains:
            break
    state = plan.kernel.init_state(target, np.asarray(starts, dtype=np.float64))
    streams = Streams(n_chains)
    for lane in range(n_chains):
        streams.assign(lane, replicate_generator(root, TUNING, 1 + lane))
    draws = streams.view(np.arange(n_chains))
    kept = []
    for step in range(n_steps):
        state, _ = plan.kernel.step(target, state, draws)
        if step >= burn:
            kept.append(state.x.copy())
    return np.vstack(kept)


def _planner_repeat(case: Any, arm: str, j: int) -> dict[str, Any]:
    target = Target(case.log_prob, grad=case.grad, vectorize=True)
    HITS.clear()
    t0 = time.perf_counter()
    with patched(arm):
        plan = planning.plan_sampler(target, case.matched, rng=_seed(TUNING_SEED, j))
    setup = _count(target)
    hits = dict(HITS)
    result = plan.run(target, R, rng=_seed(ESTIMATOR_SEED, j), max_iter=MAX_ITER)
    run_cost = int(result.n_log_prob + result.n_grad)
    out: dict[str, Any] = {
        "j": j,
        "strategy": plan.strategy,
        "kernel": type(plan.kernel).__name__,
        "initial": type(plan.initial).__name__,
        "k": plan.k,
        "m": plan.m,
        "lag": plan.lag,
        "hits": hits,
        "setup": setup,
        "run_cost": run_cost,
        "n_censored": int(result.n_censored),
        "meeting_times": [float(t) for t in result.meeting_times],
        "values": {},
    }
    h_reps = {e.name: result.estimate(e.function).replicates for e in case.estimands}
    for name, reps in h_reps.items():
        out["values"].setdefault("nocv", {})[name] = reps.tolist()
    if plan.stein_field is not None and result.n_replicates >= 8:
        before = _count(target)
        z = stein_basis(target, result.measure, plan.stein_field)
        out["stein_cost"] = _count(target) - before
        for name, reps in h_reps.items():
            est = apply_control_variates(reps, z, n_folds=4)
            out["values"].setdefault("cv", {})[name] = est.replicates.tolist()
        if arm == "base":
            before = _count(target)
            states = _pilot_states(target, plan, np.random.SeedSequence([PILOT_STATE_SEED, j]))
            z_pilot = _pointwise_stein(target, plan.stein_field, states)
            out["pilot_state_cost"] = _count(target) - before
            for e in case.estimands:
                beta = fit_control_weights(z_pilot, np.asarray(e.function(states), dtype=float))
                fixed = h_reps[e.name] - z @ beta
                out["values"].setdefault("fixed", {})[e.name] = fixed.tolist()
    out["seconds"] = time.perf_counter() - t0
    return out


def _default_repeat(case: Any, arm: str, j: int) -> dict[str, Any]:
    # sampler.plan() tunes and runs the pilot as sampler.run would; the replicates then run
    # through engine.run with the sampler's own root seed and indices 0..R-1, which are
    # the replicates sampler.run(R) would draw, in batches that bound the stored atoms
    # (one sampler.run(64) at m = 37,550 in 100 dimensions took 12 GB and was killed).
    t0 = time.perf_counter()
    kernel = MALA() if arm == "Dmala" else "auto"
    sampler = CoupledSampler(
        case.log_prob,
        case.matched,
        grad=case.grad,
        vectorize=True,
        kernel=kernel,
        rng=_seed(TUNING_SEED, j),
    )
    settings = sampler.plan()
    setup = _count(sampler.target)
    d = case.dimension
    pilot = sampler.pilot[np.isfinite(sampler.pilot)]
    per_rep = 8.0 * (d + 2) * (settings.m + settings.lag + float(pilot.max(initial=0)))
    batch = int(max(1, min(R, 3e8 // per_rep)))
    values: dict[str, list[float]] = {e.name: [] for e in case.estimands}
    meet: list[float] = []
    run_cost, n_censored = 0, 0
    for start in range(0, R, batch):
        replicates = engine.run(
            sampler.target,
            sampler.kernel,
            sampler.initial,
            range(start, min(R, start + batch)),
            k=settings.k,
            m=settings.m,
            lag=settings.lag,
            thin=settings.thin,
            max_iter=settings.max_iter,
            rng=sampler.seed,
        )
        result = Result(replicates)
        run_cost += int(result.n_log_prob + result.n_grad)
        n_censored += int(result.n_censored)
        meet += [float(t) for t in result.meeting_times]
        for e in case.estimands:
            values[e.name] += result.measure.per_replicate(e.function).tolist()
        del result, replicates
    return {
        "j": j,
        "strategy": f"sample({type(sampler.kernel).__name__})",
        "kernel": type(sampler.kernel).__name__,
        "initial": "Normal(matched)",
        "k": int(settings.k),
        "m": int(settings.m),
        "lag": int(settings.lag),
        "hits": {},
        "setup": setup,
        "run_cost": run_cost,
        "n_censored": n_censored,
        "meeting_times": meet,
        "batch": batch,
        "values": {"nocv": values},
        "seconds": time.perf_counter() - t0,
    }


def _on_alarm(signum: int, frame: Any) -> None:
    raise TimeoutError(f"repeat exceeded {REPEAT_TIMEOUT} s")


def run_task(name: str, d: int, arm: str, raw: str) -> str:
    """Run every repeat of one (case, arm) and write its JSON file."""
    warnings.simplefilter("ignore")
    signal.signal(signal.SIGALRM, _on_alarm)
    import threadpoolctl

    path = Path(raw) / f"{name}_{d}_{arm}.json"
    if path.exists():
        return f"{path.name} exists"
    case = research.TARGETS[name](d)
    t0 = time.perf_counter()
    reps, errors = [], []
    record: dict[str, Any] = {"case": f"{name}:{d}", "arm": arm}
    with threadpoolctl.threadpool_limits(limits=1):
        if arm not in ("base", "Dauto", "Dmala"):
            # Applicability from the baseline plan of repeat 0 (seed TUNING_SEED).
            target = Target(case.log_prob, grad=case.grad, vectorize=True)
            plan = planning.plan_sampler(target, case.matched, rng=TUNING_SEED)
            if not applicable(arm, plan.strategy, type(plan.kernel).__name__):
                record.update(applicable=False, base_strategy=plan.strategy)
                path.write_text(json.dumps(record))
                return f"{path.name} not applicable ({plan.strategy})"
        n_rep = M_DEFAULT if arm.startswith("D") else M_PLANNER
        for j in range(n_rep):
            try:
                if arm.startswith("D"):
                    signal.alarm(REPEAT_TIMEOUT)
                    try:
                        reps.append(_default_repeat(case, arm, j))
                    finally:
                        signal.alarm(0)
                else:
                    reps.append(_planner_repeat(case, arm, j))
            except (ValueError, TimeoutError) as error:  # recorded and reported
                errors.append(
                    {"j": j, "error": repr(error)[:300], "tb": traceback.format_exc()[-600:]}
                )
                if not reps and len(errors) >= DEFAULT_GIVE_UP:
                    break
            if arm.startswith("D") and time.perf_counter() - t0 > DEFAULT_SECONDS:
                break
    record.update(applicable=True, repeats=reps, errors=errors, seconds=time.perf_counter() - t0)
    path.write_text(json.dumps(record))
    return f"{path.name}: {len(reps)} repeats, {len(errors)} errors, {record['seconds']:.0f} s"


def run_all(workers: int, raw: str, only: list[str] | None) -> None:
    # One subprocess per task, so a task killed for memory loses only itself.
    from concurrent.futures import ThreadPoolExecutor

    Path(raw).mkdir(parents=True, exist_ok=True)
    tasks = [(n, d, a) for n, d in CASES for a in ARMS if not only or f"{n}:{d}" in only]
    tasks.sort(key=lambda t: 1 if t[2].startswith("D") else 0)  # planner arms first
    t0 = time.perf_counter()

    def one(task: tuple[str, int, str]) -> str:
        n, d, a = task
        proc = subprocess.run(
            [sys.executable, __file__, "task", "--raw", raw, "--case", f"{n}:{d}", "--arm", a],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode:
            return f"{task} FAILED rc={proc.returncode} {proc.stderr[-300:]!r}"
        return proc.stdout.strip()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(one, t) for t in tasks]
        for future in as_completed(futures):
            print(f"[{time.perf_counter() - t0:7.0f} s] {future.result()}", flush=True)


# -------------------------------------------------------------------------- report


def _t975(dof: int) -> float:
    from scipy import stats

    return float(stats.t.ppf(0.975, dof))


def summarize(case: Any, record: dict[str, Any], variant: str) -> dict[str, Any] | None:
    """Pool the repeats of one arm and one estimate variant."""
    reps = [r for r in record["repeats"] if variant in r["values"]]
    if not reps:
        return None
    setup = np.array([r["setup"] for r in reps], dtype=float)
    if variant == "fixed":
        setup = setup + np.array([r["pilot_state_cost"] for r in reps], dtype=float)
    extra = np.array([r.get("stein_cost", 0) if variant in ("cv", "fixed") else 0 for r in reps])
    cost = (np.array([r["run_cost"] for r in reps], dtype=float) + extra) / R
    tau = np.concatenate([r["meeting_times"] for r in reps])
    finite = tau[np.isfinite(tau)]
    out: dict[str, Any] = {
        "M": len(reps),
        "setup": float(setup.mean()),
        "k0": reps[0]["k"],
        "m0": reps[0]["m"],
        "lag0": reps[0]["lag"],
        "k_range": (min(r["k"] for r in reps), max(r["k"] for r in reps)),
        "m_range": (min(r["m"] for r in reps), max(r["m"] for r in reps)),
        "lag_range": (min(r["lag"] for r in reps), max(r["lag"] for r in reps)),
        "tau_q": [float(np.quantile(finite, q)) for q in (0.5, 0.9, 0.99)] + [float(finite.max())]
        if len(finite)
        else [math.inf] * 4,
        "censored": float(np.mean(~np.isfinite(tau))),
        "cost": float(cost.mean()),
        "strategies": sorted({r["strategy"] for r in reps}),
        "strategy_counts": {
            k: sum(r["strategy"] == k for r in reps) for k in sorted({r["strategy"] for r in reps})
        },
        "estimands": {},
    }
    for e in case.estimands:
        means, variances, covered, shares = [], [], [], []
        for r in reps:
            x = np.asarray(r["values"][variant][e.name], dtype=float)
            n = len(x)
            mean = float(x.mean())
            var = float(x.var(ddof=1))
            # Where the reference has its own standard error, it is added in quadrature to
            # the interval's, so coverage tests the estimator, not the reference's noise.
            half = _t975(n - 1) * math.sqrt(var / n + e.mean_standard_error**2)
            covered.append(abs(mean - e.mean) <= half)
            dev = (x - mean) ** 2
            shares.append(float(dev.max() / dev.sum()) if dev.sum() > 0 else 0.0)
            means.append(mean)
            variances.append(var)
        means_a = np.asarray(means)
        m_rep = len(means_a)
        v = float(np.mean(variances))
        bias = float(means_a.mean() - e.mean)
        bias_se = float(means_a.std(ddof=1) / math.sqrt(m_rep)) if m_rep > 1 else math.inf
        z = bias / math.sqrt(bias_se**2 + e.mean_standard_error**2)
        cov_p = float(np.mean(covered))
        cov_mcse = math.sqrt(max(cov_p * (1 - cov_p), 1e-12) / m_rep)
        nominal_mcse = math.sqrt(0.95 * 0.05 / m_rep)
        ineff = v * out["cost"]
        r_star = v / (PRECISION**2 * e.variance)
        flags = []
        if cov_p < 0.95 - 3 * nominal_mcse:
            flags.append("COVER")
        if abs(z) > 3:
            flags.append("BIAS")
        v_med = float(np.median(variances))
        out["estimands"][e.name] = {
            "v": v,
            "ineff": ineff,
            "v_med": v_med,
            "ineff_med": v_med * out["cost"],
            "total": out["setup"] + r_star * out["cost"],
            "bias": bias,
            "bias_se": bias_se,
            "ref_se": e.mean_standard_error,
            "z": z,
            "coverage": cov_p,
            "coverage_mcse": cov_mcse,
            "share_med": float(np.median(shares)),
            "share_max": float(np.max(shares)),
            "flags": flags,
        }
    return out


def _g(x: float) -> str:
    if x is None or not np.isfinite(x):
        return "inf" if x is not None and x > 0 else "-"
    return f"{x:.3g}"


def _rng(a: tuple[int, int], v0: int) -> str:
    return f"{v0}" if a[0] == a[1] else f"{v0} [{a[0]}-{a[1]}]"


def provenance(raw: str) -> list[str]:
    import scipy

    import telescopic

    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    model = "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return [
        (
            f"commit {commit}; telescopic {telescopic.__version__}; "
            f"Python {platform.python_version()}; NumPy {np.__version__}; SciPy {scipy.__version__}"
        ),
        (
            f"machine: {model}, {os.cpu_count()} CPUs, {platform.system()}; BLAS limited to 1 "
            "thread (threadpoolctl and OMP/OPENBLAS_NUM_THREADS=1); 3 worker processes"
        ),
        (
            f"R = {R} replicates per repeat; M = {M_PLANNER} repeats per planner arm, {M_DEFAULT} per "
            f"default arm (a default arm stops adding repeats after {DEFAULT_SECONDS} s of task time and a "
            f"repeat is cut at {REPEAT_TIMEOUT} s; the default tasks of rotated_gaussian, banana, funnel, "
            f"mixture_equal_6 and mixture:10 MALA ran under 600 s and 900 s; a default arm also stops "
            f"after {DEFAULT_GIVE_UP} failures with no success); replicate max_iter = {MAX_ITER} for planner arms (none for defaults); "
            f"TUNING_SEED {TUNING_SEED}, ESTIMATOR_SEED {ESTIMATOR_SEED}, PILOT_STATE_SEED "
            f"{PILOT_STATE_SEED}"
        ),
    ]


def report(raw: str) -> None:
    records: dict[tuple[str, str], dict[str, Any]] = {}
    for path in sorted(Path(raw).glob("*.json")):
        rec = json.loads(path.read_text())
        records[(rec["case"], rec["arm"])] = rec
    print("# i225: ablation of plan_sampler's building blocks inside its recipe\n")
    for line in provenance(raw):
        print(line)
    wall = sum(rec.get("seconds", 0.0) for rec in records.values())
    print(f"summed task seconds: {wall:.0f} (CPU-seconds over the 3 workers)\n")
    print(
        "Columns: setup = mean evaluations before the replicates (A4b adds its pilot states); "
        "k, m, lag of repeat 0 [range over repeats]; tau = pooled meeting-time quantiles "
        "50/90/99/max (iterations); cens = censored share; cost = mean evaluations per "
        "replicate (+ stein_basis for CV); v = mean per-repeat replicate variance; ineff = "
        "v x cost; ineff noCV = the same arm's replicates without control variates; ineff(med v) = "
        "median over repeats of the per-repeat variance x cost, robust to a few heavy repeats "
        "(mean-based figures are the expectation but can rest on one repeat); tot1% = setup + R* x cost with R* = v / (0.01 sd_ref)^2; bias +- se (z, "
        "z includes the reference's se); cov = share of the M nominal 95% t-intervals that "
        "cover the reference (half-width t x sqrt(se^2 + ref se^2)) +- MC se; share = largest replicate's share of the sum of "
        "squared deviations in a repeat, median/max over repeats. Flags: COVER = coverage "
        "more than 3 MC se (at 0.95) below 0.95; BIAS = |z| > 3.\n"
    )
    summary_rows: dict[str, list[dict[str, Any]]] = {}
    for name, d in CASES:
        label = f"{name}:{d}"
        case = research.TARGETS[name](d)
        print(f"## {label}")
        refs = "; ".join(
            f"{e.name} = {e.mean:.6g} (sd {math.sqrt(e.variance):.4g}, ref se {e.mean_standard_error:.2g})"
            for e in case.estimands
        )
        print(f"references: {refs}")
        base_rec = records.get((label, "base"))
        rows = []
        if base_rec is not None:
            rows += [
                ("base", base_rec, "cv"),
                ("A4a", base_rec, "nocv"),
                ("A4b", base_rec, "fixed"),
            ]
        notes = []
        for arm in ("A1", "A2", "A3", "A5", "A6", "A7", "Dauto", "Dmala"):
            rec = records.get((label, arm))
            if rec is None:
                notes.append(f"{ARM_LABEL[arm]}: not run")
                continue
            if not rec.get("applicable", True):
                notes.append(
                    f"{ARM_LABEL[arm]}: not applicable (plan strategy {rec['base_strategy']})"
                )
                continue
            rows.append((arm, rec, "nocv" if arm.startswith("D") else "cv"))
        base_sum = summarize(case, base_rec, "cv") if base_rec else None
        if base_rec:
            print(f"baseline strategies over repeats: {base_sum['strategy_counts']}")
        print(
            "| arm | M | setup | k | m | lag | tau 50/90/99/max | cens | cost | estimand | v | ineff "
            "| ineff noCV | ineff(med v) | tot1% | bias +- se (z) | cov +- mcse | share med/max | flags |"
        )
        print("|" + "---|" * 19)
        for arm, rec, variant in rows:
            s = summarize(case, rec, variant)
            errs = len(rec.get("errors", []))
            if s is None:
                notes.append(f"{ARM_LABEL[arm]}: no repeat produced this estimate ({errs} errors)")
                continue
            s_nocv = summarize(case, rec, "nocv") if variant == "cv" else None
            if errs:
                notes.append(
                    f"{ARM_LABEL[arm]}: {errs} repeats raised, first: {rec['errors'][0]['error']}"
                )
            if arm not in ("base", "A4a", "A4b") and not arm.startswith("D"):
                hit_key = {
                    "A1": "tamed",
                    "A2": "tamed",
                    "A3": "scan",
                    "A5": "warp",
                    "A6": "mixture",
                    "A7": "studentt",
                }[arm]
                n_hit = sum(1 for r in rec["repeats"] if r["hits"].get(hit_key, 0) > 0)
                if n_hit < len(rec["repeats"]):
                    notes.append(
                        f"{ARM_LABEL[arm]}: replacement used in {n_hit}/{len(rec['repeats'])} repeats"
                    )
            if (
                arm not in ("A4a", "A4b")
                and not arm.startswith("D")
                and (
                    len(s["strategies"]) > 1
                    or (base_sum and s["strategies"] != base_sum["strategies"])
                )
            ):
                notes.append(f"{ARM_LABEL[arm]}: strategies over repeats {s['strategy_counts']}")
            first = True
            for e in case.estimands:
                st = s["estimands"][e.name]
                ineff_nocv = s_nocv["estimands"][e.name]["ineff"] if s_nocv else None
                head = (
                    f"| {ARM_LABEL[arm]} | {s['M']} | {_g(s['setup'])} | {_rng(s['k_range'], s['k0'])} | "
                    f"{_rng(s['m_range'], s['m0'])} | {_rng(s['lag_range'], s['lag0'])} | "
                    f"{'/'.join(_g(q) for q in s['tau_q'])} | {s['censored']:.3f} | {_g(s['cost'])} "
                    if first
                    else "| | | | | | | | | "
                )
                print(
                    head
                    + f"| {e.name} | {_g(st['v'])} | {_g(st['ineff'])} | {_g(ineff_nocv) if ineff_nocv is not None else ''} "
                    f"| {_g(st['ineff_med'])} | {_g(st['total'])} | {st['bias']:+.3g} +- {st['bias_se']:.2g} ({st['z']:+.1f}) | "
                    f"{st['coverage']:.3f} +- {st['coverage_mcse']:.3f} | {st['share_med']:.2f}/{st['share_max']:.2f} | "
                    f"{' '.join(st['flags'])} |"
                )
                first = False
                if base_sum is not None and arm != "base":
                    b = base_sum["estimands"][e.name]
                    summary_rows.setdefault(arm, []).append(
                        {
                            "case": label,
                            "estimand": e.name,
                            "r_ineff": st["ineff"] / b["ineff"] if b["ineff"] > 0 else math.nan,
                            "r_med": st["ineff_med"] / b["ineff_med"]
                            if b["ineff_med"] > 0
                            else math.nan,
                            "r_total": st["total"] / b["total"] if b["total"] > 0 else math.nan,
                            "coverage": st["coverage"],
                            "flags": st["flags"],
                        }
                    )
            if arm == "base":
                for e in case.estimands:
                    st = s["estimands"][e.name]
                    summary_rows.setdefault("base", []).append(
                        {
                            "case": label,
                            "estimand": e.name,
                            "r_ineff": 1.0,
                            "r_total": 1.0,
                            "r_med": 1.0,
                            "coverage": st["coverage"],
                            "flags": st["flags"],
                        }
                    )
        for note in notes:
            print(f"- {note}")
        if base_rec is not None and len({r["strategy"] for r in base_rec["repeats"]}) > 1:
            # The baseline's repeats split by the branch the planner took.
            for strategy in sorted({r["strategy"] for r in base_rec["repeats"]}):
                part = dict(
                    base_rec, repeats=[r for r in base_rec["repeats"] if r["strategy"] == strategy]
                )
                for variant in ("cv", "nocv"):
                    ps = summarize(case, part, variant)
                    cells = "; ".join(
                        f"{n}: v {_g(st['v'])}, med v {_g(st['v_med'])}, cov {st['coverage']:.3f}"
                        for n, st in ps["estimands"].items()
                    )
                    print(
                        f"- baseline repeats on branch {strategy} ({ps['M']}), {variant}: cost "
                        f"{_g(ps['cost'])}, tau max {_g(ps['tau_q'][3])}; {cells}"
                    )
        print()

    print(
        "## Summary: each arm against the baseline (ratio = arm / baseline; above 1 = the arm costs more,"
    )
    print(
        "so the replaced piece helps; per case and estimand, over the cases where the arm applies)\n"
    )
    print(
        "| arm | cases | estimands | median r_ineff | worst r_ineff (case, estimand) | best r_ineff | median r_ineff(med v) | worst r_ineff(med v) | median r_tot1% | worst r_tot1% | worst coverage | flags |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for arm in ("base", "A1", "A2", "A3", "A4a", "A4b", "A5", "A6", "A7", "Dauto", "Dmala"):
        rows = summary_rows.get(arm)
        if not rows:
            print(f"| {ARM_LABEL[arm]} | 0 | | | | | | | | |")
            continue
        ri = np.array([r["r_ineff"] for r in rows])
        rt = np.array([r["r_total"] for r in rows])
        worst = int(np.nanargmax(ri))
        best = int(np.nanargmin(ri))
        wc = int(np.argmin([r["coverage"] for r in rows]))
        flags = [f"{r['case']}/{r['estimand']}:{'+'.join(r['flags'])}" for r in rows if r["flags"]]
        print(
            f"| {ARM_LABEL[arm]} | {len({r['case'] for r in rows})} | {len(rows)} | {_g(float(np.nanmedian(ri)))} | "
            f"{_g(ri[worst])} ({rows[worst]['case']}, {rows[worst]['estimand']}) | {_g(ri[best])} ({rows[best]['case']}, {rows[best]['estimand']}) | "
            f"{_g(float(np.nanmedian([r['r_med'] for r in rows])))} | {_g(float(np.nanmax([r['r_med'] for r in rows])))} | "
            f"{_g(float(np.nanmedian(rt)))} | {_g(float(np.nanmax(rt)))} | {rows[wc]['coverage']:.3f} ({rows[wc]['case']}, {rows[wc]['estimand']}) | "
            f"{'; '.join(flags) if flags else '-'} |"
        )
    print()
    print("Per-row ratios (r_ineff, r_ineff(med v), r_tot1%) for the summary:")
    for arm, rows in summary_rows.items():
        if arm == "base":
            continue
        cells = ", ".join(
            f"{r['case']}/{r['estimand']} {_g(r['r_ineff'])}, {_g(r['r_med'])}, {_g(r['r_total'])}"
            for r in rows
        )
        print(f"- {ARM_LABEL[arm]}: {cells}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=("run", "report", "task"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--raw", required=True)
    parser.add_argument("--case", action="append")
    parser.add_argument("--arm")
    args = parser.parse_args()
    if args.mode == "run":
        run_all(args.workers, args.raw, args.case)
    elif args.mode == "task":
        name, d = args.case[0].split(":")
        print(run_task(name, int(d), args.arm, args.raw))
    else:
        report(args.raw)


if __name__ == "__main__":
    sys.exit(main())
