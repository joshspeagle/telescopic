"""Controls for the funnel bias of TamedMALA (issue #223): targets where it must be unbiased.

Run from the repository root:

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:. \
        python notes/experiments/i226_funnel_controls.py > notes/experiments/i226_funnel_controls.out
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:. \
        python notes/experiments/i226_funnel_controls.py --wide >> notes/experiments/i226_funnel_controls.out

``i223_funnel_bias.py`` found pooled z of +2.4 (alpha=0.5) and +12.3 (alpha=0.05) for
E[v] on the centered funnel, d = 10. This script runs the same pipeline (section B2 of
that script) on three targets on which the coupled estimator is unbiased with finite
variance, so that only the target changes:

1. ``noncentered``: the funnel in the coordinates (v, z_1, ..., z_9), v ~ N(0, 9),
   z_j ~ N(0, 1), with every h evaluated at the original point x_j = e^{v/2} z_j.
2. ``truncated``: the centered funnel restricted to v > -1 (log density -inf below).
   Exact expectations from the truncated normal law of v and closed forms in v, checked
   against quadrature.
3. ``gaussian``: N(0, Sigma) in d = 10, Sigma = Q diag(geomspace(10, 0.1)) Q^T with Q a
   seeded random rotation (condition number 100).

Pipeline, per cell (target, kernel), exactly as ``tuned`` and ``repeat`` of
i223_funnel_bias.py: a ``CoupledSampler`` with the target's matched start (the normal
with the target's exact mean and covariance; for the truncated funnel, that normal
conditioned on v > -1, see ``TruncatedStart``), root seed 20261101, ``sampler.tune()``,
the 100-pair pilot ``sampler.meeting_times(100, max_iter=100_000)`` and ``sampler.plan()``
for k, m and lag; then independent runs of R = 200 replicates from seeds 1000 + j with
the tuned kernel and those k, m and lag. Runs store every signed measure (``keep=None``)
so that nonlinear h can be estimated; i223's section C1 showed that the replicates do not
depend on ``keep``. Kernels: TamedMALA(alpha=0.5), TamedMALA(alpha=0.05), and MALA as a
control on targets 1 and 3. On targets 1 and 3 the matched start is the target itself,
so there the bias corrections have mean zero and the test is of the estimator's
bookkeeping and of the coupling; on target 2 the start differs from the target.

Reported per cell and estimand: the pooled bias with its standard error and z; the
smallest bias the pooled test detects with power 0.8 at two-sided level 0.05,
2.8 SE / sd(h), in units of the standard deviation of h under the target (the design
asks for at most 0.1); the coverage of the nominal 95% t intervals of the runs, with its
binomial standard error; the meeting-time quantiles; and the largest replicate's share of
the pooled sum of squares about the pooled mean.
"""

import argparse
import time
import warnings
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import integrate, stats

from benchmarks import research
from benchmarks.run import setup
from telescopic import CoupledSampler
from telescopic.examples import funnel
from telescopic.initial import Normal
from telescopic.kernels import MALA, Kernel, TamedMALA

ROOT_SEED = 20261101  # the tuning seed of i223
D = 10
REPLICATES = 200
LEVEL = 0.95
WORKERS = 4
FUNNEL = funnel(D)
LOWER = -1.0  # the truncation point of target 2
Array = np.ndarray


@dataclass(frozen=True)
class Estimand:
    """A function of the original point, its exact mean and its standard deviation."""

    name: str
    h: Callable[[Array], Array]
    mean: float
    sd: float


# Target 1: the non-centered funnel, y = (v, z).
def nc_log_prob(y: Array) -> Array:
    return -(y[..., 0] ** 2) / 18 - 0.5 * np.sum(y[..., 1:] ** 2, axis=-1)


def nc_grad(y: Array) -> Array:
    return np.concatenate([-y[..., :1] / 9, -y[..., 1:]], axis=-1)


def nc_x1(y: Array) -> Array:
    return np.exp(y[:, 0] / 2) * y[:, 1]


P_NECK = float(stats.norm.cdf(-2 / 3))
NC_ESTIMANDS = (
    Estimand("v", lambda y: y[:, 0], 0.0, 3.0),
    Estimand("v^2", lambda y: y[:, 0] ** 2, 9.0, np.sqrt(162.0)),
    Estimand("x_1 = e^(v/2) z_1", nc_x1, 0.0, np.exp(9 / 4)),
    Estimand("1{v < -2}", lambda y: (y[:, 0] < -2).astype(float), P_NECK,
             np.sqrt(P_NECK * (1 - P_NECK))),
)  # fmt: skip
NC_START = Normal(np.zeros(D), np.r_[9.0, np.ones(D - 1)])


# Target 2: the centered funnel restricted to v > LOWER.
def tr_log_prob(x: Array) -> Array:
    return np.where(x[..., 0] > LOWER, FUNNEL.log_prob(x), -np.inf)


def tr_grad(x: Array) -> Array:
    return FUNNEL.grad(x)


def truncated_moments() -> tuple[dict[str, float], list[str]]:
    """Exact moments under v ~ N(0, 9) given v > LOWER, closed forms against quadrature."""
    law = stats.truncnorm(LOWER / 3, np.inf, scale=3)
    tail = stats.norm.sf(LOWER / 3)
    # E[e^v 1{v > a}] = e^{9/2} P(N(9, 9) > a), and E[e^{2v} 1{v > a}] = e^{18} P(N(18, 9) > a).
    closed = {
        "Ev": law.mean(),
        "Ev2": law.moment(2),
        "Ev3": law.moment(3),
        "Ev4": law.moment(4),
        "Eexp": np.exp(4.5) * stats.norm.sf((LOWER - 9) / 3) / tail,
        "Eexp2": np.exp(18) * stats.norm.sf((LOWER - 18) / 3) / tail,
        "P0": (stats.norm.cdf(0) - stats.norm.cdf(LOWER / 3)) / tail,
    }
    functions = {
        "Ev": lambda v: v, "Ev2": lambda v: v**2, "Ev3": lambda v: v**3,
        "Ev4": lambda v: v**4, "Eexp": np.exp, "Eexp2": lambda v: np.exp(2 * v),
    }  # fmt: skip
    lines = []
    for key, f in functions.items():
        # The integrands are below 1e-300 of their peak beyond v = 60.
        value = integrate.quad(lambda v, f=f: f(v) * law.pdf(v), LOWER, 60.0, limit=200)[0]
        lines.append(
            f"truncated funnel {key}: closed form {closed[key]:.10g}, quadrature {value:.10g}"
        )
    return closed, lines


TR, TR_CHECK = truncated_moments()
TR_ESTIMANDS = (
    Estimand("v", lambda x: x[:, 0], TR["Ev"], np.sqrt(TR["Ev2"] - TR["Ev"] ** 2)),
    Estimand("v^2", lambda x: x[:, 0] ** 2, TR["Ev2"], np.sqrt(TR["Ev4"] - TR["Ev2"] ** 2)),
    Estimand("x_1", lambda x: x[:, 1], 0.0, np.sqrt(TR["Eexp"])),
    Estimand("1{v < 0}", lambda x: (x[:, 0] < 0).astype(float), TR["P0"],
             np.sqrt(TR["P0"] * (1 - TR["P0"]))),
)  # fmt: skip


class TruncatedStart:
    """The normal with the target's mean and covariance, conditioned on v > LOWER.

    The unconditioned normal puts 8.1% of the starts where the density is zero, and the
    sampler's pilot then refuses to choose k; this is the one change to the pipeline.
    """

    normal = Normal(np.r_[TR["Ev"], np.zeros(D - 1)],
                    np.r_[TR["Ev2"] - TR["Ev"] ** 2, np.full(D - 1, TR["Eexp"])])  # fmt: skip

    def rvs(self, *, random_state: np.random.Generator) -> Array:
        while True:
            x = self.normal.rvs(random_state=random_state)
            if x[0] > LOWER:
                return x


TR_START = TruncatedStart()


# Target 3: a Gaussian with condition number 100.
_basis, _ = np.linalg.qr(np.random.default_rng(226).standard_normal((D, D)))
EIGENVALUES = np.geomspace(10.0, 0.1, D)
SIGMA = (_basis * EIGENVALUES) @ _basis.T
PRECISION = (_basis / EIGENVALUES) @ _basis.T
SMALLEST = _basis[:, -1]  # the eigenvector of the eigenvalue 0.1


def g_log_prob(x: Array) -> Array:
    return -0.5 * np.einsum("...i,ij,...j->...", x, PRECISION, x)


def g_grad(x: Array) -> Array:
    return -x @ PRECISION


S11 = float(SIGMA[0, 0])
P_TAIL = float(stats.norm.cdf(-1.0))
G_ESTIMANDS = (
    Estimand("x_1", lambda x: x[:, 0], 0.0, np.sqrt(S11)),
    Estimand("x_1^2", lambda x: x[:, 0] ** 2, S11, np.sqrt(2) * S11),
    Estimand("1{x_1 < -sd_1}", lambda x: (x[:, 0] < -np.sqrt(S11)).astype(float), P_TAIL,
             np.sqrt(P_TAIL * (1 - P_TAIL))),
    Estimand("(u_min . x)^2", lambda x: (x @ SMALLEST) ** 2, 0.1, np.sqrt(2) * 0.1),
)  # fmt: skip
G_START = Normal(np.zeros(D), SIGMA)

TARGETS: dict[str, tuple[Callable, Callable, Any, tuple[Estimand, ...]]] = {
    "noncentered": (nc_log_prob, nc_grad, NC_START, NC_ESTIMANDS),
    "truncated": (tr_log_prob, tr_grad, TR_START, TR_ESTIMANDS),
    "gaussian": (g_log_prob, g_grad, G_START, G_ESTIMANDS),
    # The harness's wide start, N(mean, 100 cov): the start differs from the target, so the
    # time averages are biased and the bias corrections must remove that bias.
    "noncentered wide": (nc_log_prob, nc_grad, Normal(np.zeros(D), 100 * NC_START.cov),
                         NC_ESTIMANDS),
    "gaussian wide": (g_log_prob, g_grad, Normal(np.zeros(D), 100 * SIGMA), G_ESTIMANDS),
}  # fmt: skip
KERNELS: dict[str, Callable[[], Kernel]] = {
    "T0.5": lambda: TamedMALA(alpha=0.5),
    "T0.05": lambda: TamedMALA(alpha=0.05),
    "MALA": MALA,
}
CELLS = (
    ("noncentered", "T0.5"), ("noncentered", "T0.05"), ("noncentered", "MALA"),
    ("truncated", "T0.5"), ("truncated", "T0.05"),
    ("gaussian", "T0.5"), ("gaussian", "T0.05"), ("gaussian", "MALA"),
)  # fmt: skip
# Added after the main run (--wide), because on targets 1 and 3 the matched start is the
# target itself: the same kernels from the wide start.
WIDE_CELLS = tuple((f"{t} wide", k) for t in ("noncentered", "gaussian") for k in KERNELS)


def sampler(target: str, kernel: Kernel, seed: int) -> CoupledSampler:
    log_prob, grad, start, _ = TARGETS[target]
    return CoupledSampler(
        log_prob, start, grad=grad, vectorize=True, kernel=kernel, check_grad=False, rng=seed
    )


def tuned(target: str, label: str) -> tuple[Kernel, Any, list[float]]:
    """Tune as i223 does and fix k, m and lag by the same 100-pair pilot."""
    s = sampler(target, KERNELS[label](), ROOT_SEED)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s.tune()
        pilot = s.meeting_times(100, max_iter=100_000)
        settings = s.plan()
    return s.kernel, settings, np.quantile(pilot, [0.5, 0.9, 0.99, 1.0]).tolist()


def repeat(target: str, kernel: Kernel, settings: Any, seed: int) -> dict[str, Array]:
    """One independent run of R = 200 with the tuned kernel and fixed k, m and lag."""
    s = sampler(target, kernel, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = s.run(REPLICATES, k=settings.k, m=settings.m, lag=settings.lag)
    values = np.column_stack([result.estimate(item.h).replicates for item in TARGETS[target][3]])
    return {"values": values, "tau": np.asarray(result.meeting_times)}


def report(target: str, label: str, results: list[dict[str, Array]]) -> list[str]:
    """Pooled bias and z, detectable bias, coverage, meeting times and largest share."""
    values = np.stack([r["values"] for r in results])  # (repeats, R, estimands)
    tau = np.concatenate([r["tau"] for r in results])
    n_rep, n = values.shape[0], values.shape[0] * values.shape[1]
    quantile = stats.t.ppf((1 + LEVEL) / 2, REPLICATES - 1)
    lines = [
        (
            f"{target} {label}: {n_rep} runs of R = {REPLICATES}, {n} replicates; meeting "
            f"time median {np.median(tau):.0f}, 99% {np.quantile(tau, 0.99):.0f}, max "
            f"{tau.max():.0f}; censored {int(np.sum(~np.isfinite(tau)))}"
        )
    ]
    for j, item in enumerate(TARGETS[target][3]):
        pooled = values[:, :, j].ravel()
        mean, se = pooled.mean(), pooled.std(ddof=1) / np.sqrt(n)
        run_mean = values[:, :, j].mean(axis=1)
        run_se = values[:, :, j].std(axis=1, ddof=1) / np.sqrt(REPLICATES)
        covered = np.abs(run_mean - item.mean) <= quantile * run_se
        c = covered.mean()
        squares = (pooled - mean) ** 2
        lines.append(
            f"  {item.name:18s} exact {item.mean:+.5f}: bias {mean - item.mean:+.5f} +- "
            f"{se:.5f} (z {(mean - item.mean) / se:+.2f}); detectable bias "
            f"{2.8 * se / item.sd:.3f} sd(h); coverage {c:.3f} +- "
            f"{np.sqrt(LEVEL * (1 - LEVEL) / n_rep):.3f}; largest share "
            f"{squares.max() / squares.sum():.4f}; sd of replicates / sd(h) "
            f"{pooled.std(ddof=1) / item.sd:.2f}"
        )
    return lines


def main() -> None:
    """Tune every cell, run its repeats on a pool and print the report."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=None, help="override, for timing")
    parser.add_argument("--wide", action="store_true", help="run WIDE_CELLS instead")
    args = parser.parse_args()
    cells = WIDE_CELLS if args.wide else CELLS
    # Fixed before any full run: 100 runs per cell, 50 for the slow truncated funnel.
    repeats = {cell: 50 if cell[0] == "truncated" else 100 for cell in cells}
    if args.repeats is not None:
        repeats = dict.fromkeys(cells, args.repeats)
    start = time.time()
    with research.threadpoolctl.threadpool_limits(limits=1):
        print(setup())
        print(
            f"workers {WORKERS}, one BLAS thread each; tuning seed {ROOT_SEED}; run seeds "
            f"1000 + j; R = {REPLICATES}; d = {D}; Gaussian eigenvalues "
            f"{np.round(EIGENVALUES, 3).tolist()}, Sigma_11 = {S11:.4f}"
        )
        if not args.wide:
            print("\n## Exact moments of the truncated funnel")
            for line in TR_CHECK:
                print(line)
        plans = {}
        for cell in cells:
            plans[cell] = tuned(*cell)
            kernel, settings, pilot = plans[cell]
            print(
                f"{cell[0]} {cell[1]}: {kernel!r}, step {kernel.step_size:.4f}, k "
                f"{settings.k}, m {settings.m}, lag {settings.lag}; pilot meeting times "
                f"50/90/99/max {np.round(pilot).tolist()} ({time.time() - start:.0f} s)",
                flush=True,
            )
        with ProcessPoolExecutor(WORKERS) as pool:
            futures = {
                cell: [
                    pool.submit(repeat, cell[0], plans[cell][0], plans[cell][1], 1000 + j)
                    for j in range(repeats[cell])
                ]
                for cell in cells
            }
            print("\n## Pooled runs")
            for cell, items in futures.items():
                for line in report(*cell, [f.result() for f in items]):
                    print(line)
                print(f"  ({time.time() - start:.0f} s)", flush=True)
    print(f"\nwall time {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
