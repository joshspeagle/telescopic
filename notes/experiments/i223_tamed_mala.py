"""Compare tamed-drift MALA with the shipped MALA on the benchmark suite (issue #223).

Run from the repository root, at commit 2594fcc, where the outputs were made: there
``TamedMALA`` was a standalone kernel whose ``_drift(state, factor, blas)`` the H5 arm
overrides. At later commits that hook is gone, and the H5 arm runs ``TamedMALA(alpha=1)``.

Run:

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        PYTHONPATH=src:. python notes/experiments/i223_tamed_mala.py [--replicates R]

What it does. For each benchmark cell (target, dimension, start) and each arm, it builds
a ``CoupledSampler`` on the harness's target with the harness's matched or wide start,
lets the kernel tune itself with ``sampler.tune()`` (adaptive Metropolis pilot, then dual
averaging of the step size), runs the sampler's 100 lag-1 pilot pairs with
``sampler.meeting_times``, and then ``sampler.run(R)`` with ``k``, ``lag`` and ``m``
chosen by the sampler's own rule from that pilot. Every log-density and gradient row is
counted by a wrapper, so costs are pointwise evaluations (density plus gradient). The
acceptance of the tuned kernel is measured separately, and not charged, on 64 uncoupled
chains started from the matched start: the mean acceptance probability of steps 151 to
300. All arms use the same target, start and seeds: the sampler's root seed is the
registered tuning seed 20261101 and the acceptance chains use the registered meeting
seed 20261201.

Arms.

- ``M``: the shipped ``MALA()``.
- ``T0.5``: ``TamedMALA(alpha=0.5)``, the default of pull request #211:
  d_i = h_i / (1 + 0.5 |h_i|), with h = B^T grad log pi, B = eps C, C C^T = Sigma.
- ``T0.05``: ``TamedMALA(alpha=0.05)``. Rule fixed before any run: the smallest damping
  form of the PR's family whose damping of a whitened drift coordinate of magnitude 1 is
  under 5%, 1 / (1 + alpha) >= 0.95, so alpha <= 0.0526; take alpha = 0.05.
- ``H5``: drift left unchanged below a threshold and bounded beyond it. With
  g = h / eps = C^T grad log pi and c = 5 eps,
  d_i = h_i where |h_i| <= c, and d_i = sign(h_i) (c + c tanh((|h_i| - c) / c)) beyond,
  continuous with slope 1 at the threshold and bounded by 2c. Rule fixed before any run:
  on a Gaussian target whose covariance is Sigma, g ~ N(0, I) at stationarity, and the
  threshold |g_i| = 5 is crossed with probability 5.7e-7 per coordinate, so the drift is
  untouched where no taming is needed.

The proposal covariance eps^2 Sigma does not depend on the state in any arm, so the
reflection-maximal coupling of ``TamedMALA.coupled_step`` stays valid, and its
Metropolis-Hastings ratio is exact for any drift function.

Two departures from a user's defaults, for run time and memory. Above dimension 100
(the rotated Gaussian at d = 1000) the default tuning pilot of 10 d^2 adaptive
Metropolis steps per chain did not finish in 15 minutes for one arm, so there every arm
is given the harness's matched covariance and tunes only its step size, by its own dual
averaging, from a 2000-step adaptive Metropolis pilot, and runs R = 50 replicates. And
runs keep the signed measures of two replicates only (``keep=2``); the first estimand
of every cell is affine, which the script checks, so its per-replicate estimates are its
values at the replicates' means, which every replicate keeps.

Reported per arm and cell: setup cost (tuning, then pilot), the tuned step size, mean
acceptance, the pilot's lag-1 meeting times (median, q90, q99 by the inverted-CDF
quantile, censored at the pilot cap), the chosen k, the run's mean cost per replicate,
the estimate of the harness's first estimand with its standard error and z-score against
the harness reference, total cost at R = 1000 (setup + 1000 x mean cost) and the
inefficiency (per-replicate variance x mean cost).
"""

import argparse
import warnings
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

from benchmarks import research
from benchmarks.run import setup
from benchmarks.targets import BenchmarkCase
from telescopic import CoupledSampler
from telescopic._linalg import matvec
from telescopic.kernels import MALA, Kernel, TamedMALA
from telescopic.kernels.base import State
from telescopic.testing import random_draws
from telescopic.tuning import adaptive_metropolis

ROOT_SEED = 20261101
ACCEPTANCE_SEED = 20261201
PILOT_PAIRS = 100
PILOT_CAP = 100_000  # the sampler's default pilot cap
# Above this dimension the default tuning pilot, max(2000, 200 d, 10 d^2) adaptive
# Metropolis steps per chain, is too long for this run; there the arms get the
# harness's matched covariance and tune only their step size, by the kernel's own dual
# averaging, from a 2000-step adaptive Metropolis pilot (the default's floor).
FULL_TUNING_MAX_DIMENSION = 100
SHORT_PILOT_STEPS = 2000
# Replicates above that dimension, where a d = 1000 replicate costs about 1e6 flops per
# evaluation, so that the whole run stays under about 45 minutes.
HIGH_DIMENSION_REPLICATES = 50
CELLS = (
    ("funnel", 10, "matched"),
    ("funnel", 10, "wide"),
    ("banana", 2, "matched"),
    ("banana", 2, "wide"),
    ("banana", 20, "matched"),
    ("banana", 20, "wide"),
    ("normal_means", 10, "matched"),
    ("logistic", 6, "matched"),
    ("rotated_gaussian", 10, "matched"),
    ("rotated_gaussian", 100, "matched"),
    ("rotated_gaussian", 1000, "matched"),
    ("mixture_equal_6", 2, "matched"),
)


class ThresholdMALA(TamedMALA):
    """MALA whose whitened drift is unchanged up to 5 eps and bounded by 10 eps beyond."""

    def __init__(self, step_size: float | None = None, *, cov: Any = None) -> None:
        super().__init__(step_size, cov=cov, alpha=1.0)

    def _with_cov(self, cov: Any) -> "ThresholdMALA":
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


ARMS: dict[str, Callable[[Any], Kernel]] = {
    "M": lambda cov: MALA(cov=cov),
    "T0.5": lambda cov: TamedMALA(cov=cov, alpha=0.5),
    "T0.05": lambda cov: TamedMALA(cov=cov, alpha=0.05),
    "H5": lambda cov: ThresholdMALA(cov=cov),
}


class Counter:
    """Count pointwise log-density and gradient rows."""

    def __init__(self, case: BenchmarkCase) -> None:
        self.case, self.density, self.gradient = case, 0, 0

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        self.density += len(x)
        return self.case.log_prob(x)

    def grad(self, x: np.ndarray) -> np.ndarray:
        self.gradient += len(x)
        return self.case.grad(x)

    @property
    def total(self) -> int:
        return self.density + self.gradient


def acceptance(kernel: TamedMALA | MALA, case: BenchmarkCase, chains: int = 64) -> float:
    """Mean acceptance probability of steps 151 to 300 of uncoupled chains."""
    sampler = CoupledSampler(
        case.log_prob, case.matched, grad=case.grad, vectorize=True, kernel=kernel,
        check_grad=False, rng=ACCEPTANCE_SEED,
    )  # fmt: skip
    target = sampler.target
    rng = np.random.default_rng(ACCEPTANCE_SEED)
    x = rng.multivariate_normal(case.matched.mean, case.matched.cov, size=chains)
    state = kernel.init_state(target, x)
    draws = random_draws(chains, rng)
    rates = []
    for step in range(300):
        state, rate = kernel.step(target, state, draws)
        if step >= 150:
            rates.append(rate.mean())
    return float(np.mean(rates))


def run_cell(index: int, arm: str, replicates: int) -> dict[str, Any]:
    """Tune, pilot and run one arm on one cell, counting every evaluation."""
    name, dimension, start = CELLS[index]
    case = research.TARGETS[name](dimension)
    points = np.random.default_rng(0).standard_normal((3, dimension))
    function = case.estimands[0].function
    combined = function(0.3 * points[:1] + 0.7 * points[1:2])
    if not np.allclose(combined, 0.3 * function(points[:1]) + 0.7 * function(points[1:2])):
        raise ValueError(f"the first estimand of {name} is not affine")
    counter = Counter(case)
    initial = case.matched if start == "matched" else case.wide
    short = dimension > FULL_TUNING_MAX_DIMENSION
    sampler = CoupledSampler(
        counter.log_prob, initial, grad=counter.grad, vectorize=True,
        kernel=ARMS[arm](case.matched.cov if short else None), check_grad=False,
        rng=ROOT_SEED,
    )  # fmt: skip
    record: dict[str, Any] = {"warnings": []}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if short:
            # As Kernel.tune does, with a shorter adaptive Metropolis pilot.
            pilot = adaptive_metropolis(
                sampler.target, initial, sampler.seed, n_steps=SHORT_PILOT_STEPS
            )
            sampler.kernel, _ = sampler.kernel.tune(
                sampler.target, initial, sampler.seed, pilot=pilot
            )
        else:
            sampler.tune()
        record["tune"] = counter.total
        kernel = sampler.kernel
        record["step"] = kernel.step_size  # type: ignore[attr-defined]
        times = sampler.meeting_times(PILOT_PAIRS, max_iter=PILOT_CAP)
        record["pilot"] = counter.total - record["tune"]
        record["tau"] = times
        before = counter.total
        try:
            # keep=2 stores every replicate's moments but the signed measures of two
            # only, so long runs fit in memory; the estimand is linear (checked below),
            # so its per-replicate estimates are its values at the replicates' means.
            result = sampler.run(replicates, keep=2)
        except ValueError as error:
            record["error"] = str(error).splitlines()[0]
            result = None
        record["run_cost"] = counter.total - before
    for item in caught:
        record["warnings"].append(f"{item.category.__name__}: {str(item.message)[:160]}")
    record["accept"] = acceptance(kernel, case)  # type: ignore[arg-type]
    if result is not None:
        settings = sampler.settings
        record["k"], record["m"] = settings.k, settings.m  # type: ignore[union-attr]
        record["run_censored"] = int(np.sum(~np.isfinite(result.meeting_times)))
        item = case.estimands[0]
        values = item.function(result.mean().replicates)
        record["value"] = float(np.mean(values))
        record["variance"] = float(np.var(values, ddof=1))
        record["se"] = float(np.sqrt(record["variance"] / len(values)))
        error_scale = np.hypot(record["se"], item.mean_standard_error)
        record["z"] = (record["value"] - item.mean) / error_scale
    return record


def show(
    label: str, case: BenchmarkCase, records: dict[str, dict[str, Any]], replicates: int
) -> None:
    """Print one table for a cell."""
    item = case.estimands[0]
    print(f"\n## {label}")
    print(f"estimand {item.name}, reference {item.mean:.6g} +- {item.mean_standard_error:.2g}")
    header = (
        "arm", "tune", "pilot", "step", "accept", "tau50", "tau90", "tau99", "cens",
        "k", "cost/rep", "estimate", "se", "z", "total@1000", "inefficiency",
    )  # fmt: skip
    print(" | ".join(header))
    for arm, rec in records.items():
        tau = rec["tau"]
        quantiles = np.quantile(tau, [0.5, 0.9, 0.99], method="inverted_cdf")
        cells = [
            arm, str(rec["tune"]), str(rec["pilot"]), f"{rec['step']:.4g}",
            f"{rec['accept']:.3f}", *(f"{q:.0f}" for q in quantiles),
            f"{int(np.sum(~np.isfinite(tau)))}/{len(tau)}@{PILOT_CAP}",
        ]  # fmt: skip
        if "value" in rec:
            cost = rec["run_cost"] / replicates
            setup_cost = rec["tune"] + rec["pilot"]
            cells += [
                str(rec["k"]), f"{cost:.1f}", f"{rec['value']:.4g}", f"{rec['se']:.3g}",
                f"{rec['z']:+.2f}", f"{setup_cost + 1000 * cost:.4g}",
                f"{rec['variance'] * cost:.4g}",
            ]  # fmt: skip
        else:
            cells += ["-"] * 7
        print(" | ".join(cells))
    for arm, rec in records.items():
        if "error" in rec:
            print(f"{arm} run error: {rec['error']}")
        if rec.get("run_censored"):
            print(f"{arm} run censored replicates: {rec['run_censored']}")
        for message in dict.fromkeys(rec["warnings"]):
            print(f"{arm} warning: {message}")


def main() -> None:
    """Run every cell and arm and print the tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=200)
    parser.add_argument("--cell", type=int, action="append", help="indices into CELLS")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    research.require_source_checkout()
    with research.threadpoolctl.threadpool_limits(limits=1):
        print(setup())
        print(
            f"root seed {ROOT_SEED}, acceptance seed {ACCEPTANCE_SEED}, pilot pairs "
            f"{PILOT_PAIRS} capped at {PILOT_CAP} iterations, R = {args.replicates} "
            f"replicates ({HIGH_DIMENSION_REPLICATES} above dimension "
            f"{FULL_TUNING_MAX_DIMENSION}) with no cap (the sampler's default); costs are pointwise "
            "density plus gradient evaluations; tasks run in parallel on "
            f"{args.workers} processes, each with one BLAS thread"
        )
        print(
            f"dimension > {FULL_TUNING_MAX_DIMENSION}: matched covariance given, step "
            f"size tuned on a {SHORT_PILOT_STEPS}-step adaptive Metropolis pilot"
        )
        print(
            "total@1000 = tune + pilot + 1000 x cost/rep; inefficiency = per-replicate "
            "variance x cost/rep; z = (estimate - reference) / hypot(se, reference se)"
        )
        chosen = args.cell if args.cell else range(len(CELLS))
        # The highest dimension first, as its tasks are the longest.
        tasks = [(index, arm) for index in chosen for arm in ARMS]
        tasks.sort(key=lambda task: -CELLS[task[0]][1])
        with ProcessPoolExecutor(args.workers, initializer=_one_thread) as pool:
            futures = {
                (index, arm): pool.submit(run_cell, index, arm, count(index, args.replicates))
                for index, arm in tasks
            }
            for index in chosen:
                name, dimension, start = CELLS[index]
                case = research.TARGETS[name](dimension)
                records = {arm: futures[index, arm].result() for arm in ARMS}
                show(
                    f"{name}:{dimension} {start}, R = {count(index, args.replicates)}",
                    case,
                    records,
                    count(index, args.replicates),
                )


def count(index: int, replicates: int) -> int:
    """The replicates of a cell: fewer above FULL_TUNING_MAX_DIMENSION."""
    high = CELLS[index][1] > FULL_TUNING_MAX_DIMENSION
    return HIGH_DIMENSION_REPLICATES if high else replicates


def _one_thread() -> None:
    research.threadpoolctl.threadpool_limits(limits=1)


if __name__ == "__main__":
    main()
