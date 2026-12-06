"""Is the z = +12 of TamedMALA on funnel:10 matched a bias of the kernel (issue #223)?

Run from the repository root:

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:. \
        python notes/experiments/i223_funnel_bias.py > notes/experiments/i223_funnel_bias.out

``i223_tamed_mala.py`` estimated E[v] = 0 on funnel:10 (v the log variance, the first
coordinate) from the matched start with TamedMALA(alpha=0.5) and (alpha=0.05) and got
z = +12.0 and +11.0 at R = 200. This script tests three explanations.

(a) The kernel. Section A1 checks the target and its reference. A2 compares the
    kernel's acceptance probability, at funnel points from the mouth to the neck, with
    an independent Metropolis-Hastings ratio from scipy's Gaussian densities. A3 starts
    100,000 chains at exact draws of the target and steps them with the tuned kernels: an
    invariant kernel keeps every step's law exactly the target, so each step's mean of v
    and of 1{v < -2} must agree with the exact values within their i.i.d. standard error.
    A4 runs ``telescopic.testing.check_coupling`` from pairs in the mouth, the neck and
    across, checks that equal states stay equal, and compares the law of each chain after
    300 coupled steps with 300 steps of the kernel alone from the same fixed points.
(b) A statistical artefact. B1 runs independent single chains from the matched start
    and measures E[v_t] and P(v_t < -2) for t from k to m: the time-average part of every
    replicate, which is all of a replicate whose pair meets before k + lag, so it shows
    how large and how rare the bias corrections must be. B2 repeats the R = 200 run of
    i223_tamed_mala.py with the same tuned kernel and the same k, m and lag, from
    independent seeds, and pools the replicates; it splits them by whether their
    meeting time exceeds k + lag, below which a replicate has no bias correction.
(c) The harness. A1 checks the reference; C1 checks the keep=2 shortcut against the
    signed measures of a run that keeps every replicate.

The kernels are tuned exactly as i223_tamed_mala.py tunes them (``sampler.tune()`` with
root seed 20261101, then the 100-pair pilot that fixes k, m and lag), which reproduces its
step sizes and its R = 200 estimates.
"""

import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
from scipy import stats

from benchmarks import research
from telescopic import CoupledSampler
from telescopic.kernels import TamedMALA
from telescopic.target import Target
from telescopic.testing import check_coupling, fixed_draws, random_draws

ROOT_SEED = 20261101  # the tuning seed of i223_tamed_mala.py
ALPHAS = (0.5, 0.05)
DIMENSION = 10
NECK = -2.0  # P(v < -2) = Phi(-2/3) = 0.2525 under the target
STATIONARY_CHAINS, STATIONARY_STEPS = 100_000, 500
SINGLE_CHAINS = 4000
LONG_CHAINS, LONG_STEPS = 1000, 200_000
COUPLED_PAIRS, COUPLED_STEPS = 20_000, 300
REPEATS = {0.5: 40, 0.05: 100}
REPLICATES = 200
WORKERS = 3

CASE = research.TARGETS["funnel"](DIMENSION)
TARGET = Target(CASE.log_prob, grad=CASE.grad, vectorize=True)
P_NECK = float(stats.norm.cdf(NECK / 3.0))


def tuned(alpha: float) -> tuple[TamedMALA, Any]:
    """Tune as i223_tamed_mala.py does and fix k, m and lag by the same pilot."""
    sampler = CoupledSampler(
        CASE.log_prob, CASE.matched, grad=CASE.grad, vectorize=True,
        kernel=TamedMALA(alpha=alpha), check_grad=False, rng=ROOT_SEED,
    )  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sampler.tune()
        sampler.meeting_times(100, max_iter=100_000)
        settings = sampler.plan()
    return sampler.kernel, settings  # type: ignore[return-value]


def summary(x: np.ndarray) -> tuple[float, float, float, float]:
    """Mean of v and P(v < NECK) over chains, each with its i.i.d. standard error."""
    v = x[:, 0]
    p = np.mean(v < NECK)
    return v.mean(), v.std(ddof=1) / np.sqrt(len(v)), p, np.sqrt(p * (1 - p) / len(v))


def stationarity(alpha: float, kernel: TamedMALA) -> list[str]:
    """A3: chains started at exact draws keep the target's law at every step."""
    rng = np.random.default_rng(1)
    state = kernel.init_state(TARGET, CASE.draw_exact(rng, STATIONARY_CHAINS))
    draws = random_draws(STATIONARY_CHAINS, rng)
    lines, accepted = [], []
    for step in range(STATIONARY_STEPS + 1):
        if step in (0, 1, 10, 100, STATIONARY_STEPS):
            m, se, p, sp = summary(state.x)
            lines.append(
                f"alpha={alpha} step {step:4d}: E[v] = {m:+.4f} +- {se:.4f} (z {m / se:+.2f}), "
                f"P(v<{NECK:g}) = {p:.4f} +- {sp:.4f} (z {(p - P_NECK) / sp:+.2f})"
            )
        if step < STATIONARY_STEPS:
            state, rate = kernel.step(TARGET, state, draws)
            accepted.append(rate.mean())
    lines.append(
        f"alpha={alpha} mean acceptance probability at stationarity {np.mean(accepted):.3f}"
    )
    return lines


def from_matched(alpha: float, kernel: TamedMALA, settings: Any) -> list[str]:
    """B1: single chains from the matched start, E[v_t] and P(v_t < NECK) for t in [0, m]."""
    k, m = settings.k, settings.m
    rng = np.random.default_rng(2)
    x = rng.multivariate_normal(CASE.matched.mean, CASE.matched.cov, size=SINGLE_CHAINS)
    state = kernel.init_state(TARGET, x)
    draws = random_draws(SINGLE_CHAINS, rng)
    marks = sorted({0, 100, 1000, k, (k + m) // 2, m})
    window = np.zeros(SINGLE_CHAINS)  # each chain's average of v over steps k..m
    lines = []
    for step in range(m + 1):
        if step >= k:
            window += state.x[:, 0]
        if step in marks:
            mean, se, p, sp = summary(state.x)
            lines.append(
                f"alpha={alpha} t = {step:6d}: E[v_t] = {mean:+.3f} +- {se:.3f}, "
                f"P(v_t<{NECK:g}) = {p:.4f} +- {sp:.4f} (target {P_NECK:.4f})"
            )
        if step < m:
            state, _ = kernel.step(TARGET, state, draws)
    window /= m - k + 1
    lines.append(
        f"alpha={alpha} E[average of v_t over t = k..m] = {window.mean():+.3f} +- "
        f"{window.std(ddof=1) / np.sqrt(SINGLE_CHAINS):.3f} ({SINGLE_CHAINS} chains)"
    )
    return lines


def long_run(alpha: float, kernel: TamedMALA) -> list[str]:
    """B1, continued: fewer chains from the matched start, run much longer."""
    rng = np.random.default_rng(3)
    x = rng.multivariate_normal(CASE.matched.mean, CASE.matched.cov, size=LONG_CHAINS)
    state = kernel.init_state(TARGET, x)
    draws = random_draws(LONG_CHAINS, rng)
    lines = []
    for step in range(LONG_STEPS + 1):
        if step in (10_000, 50_000, 100_000, 200_000):
            mean, se, p, sp = summary(state.x)
            lines.append(
                f"alpha={alpha} t = {step:6d}: E[v_t] = {mean:+.3f} +- {se:.3f}, "
                f"P(v_t<{NECK:g}) = {p:.3f} +- {sp:.3f}, min v_t {state.x[:, 0].min():+.2f} "
                f"({LONG_CHAINS} chains)"
            )
        if step < LONG_STEPS:
            state, _ = kernel.step(TARGET, state, draws)
    return lines


def mh_ratio(alpha: float, kernel: TamedMALA) -> list[str]:
    """A2: the kernel's acceptance probability against an independent MH ratio."""
    rng = np.random.default_rng(4)
    n = 2000
    v = rng.uniform(-8.0, 6.0, n)
    x = np.column_stack([v, np.exp(v[:, None] / 2) * rng.standard_normal((n, DIMENSION - 1))])
    z = rng.standard_normal((n, DIMENSION))
    state = kernel.init_state(TARGET, x)
    _, rate = kernel.step(TARGET, state, fixed_draws(z, np.full((n, 1), 0.5)))
    factor = kernel.step_size * np.linalg.cholesky(kernel.cov)  # type: ignore[operator]
    cov = factor @ factor.T

    def mean(points: np.ndarray) -> np.ndarray:
        raw = CASE.grad(points) @ factor  # B^T grad, row-wise
        return points + (raw / (1 + alpha * np.abs(raw))) @ factor.T / 2

    proposal = mean(x) + z @ factor.T
    back, forth = mean(proposal), mean(x)
    log_ratio = CASE.log_prob(proposal) - CASE.log_prob(x)
    log_ratio += np.array(
        [
            stats.multivariate_normal.logpdf(x[i], back[i], cov)
            - stats.multivariate_normal.logpdf(proposal[i], forth[i], cov)
            for i in range(n)
        ]
    )
    with np.errstate(over="ignore"):
        reference = np.minimum(1.0, np.exp(log_ratio))
    finite = np.isfinite(log_ratio)
    gap = np.abs(rate[finite] - reference[finite])
    return [
        (
            f"alpha={alpha}: {n} points with v in [-8, 6], {finite.sum()} finite ratios, "
            f"max |acceptance - reference| = {gap.max():.2e}, mean acceptance {rate.mean():.3f}"
        )
    ]


def couplings(alpha: float, kernel: TamedMALA) -> list[str]:
    """A4: one-step check_coupling, faithfulness, and 300-step marginals of coupled chains."""
    rng = np.random.default_rng(5)
    lines = []
    pairs = {
        "mouth": (np.r_[1.0, np.full(9, 1.5)], np.r_[1.3, np.full(9, 1.2)]),
        "neck": (np.r_[-3.0, np.full(9, 0.15)], np.r_[-3.05, np.full(9, 0.13)]),
        "across": (np.r_[-1.0, np.full(9, 0.5)], np.r_[-0.6, np.full(9, 0.8)]),
    }
    for name, (x, y) in pairs.items():
        report = check_coupling(kernel, TARGET, x, y, n=20_000, rng=6)
        lines.append(
            f"alpha={alpha} check_coupling {name}: stay p {report.stay[0]:.3f} {report.stay[1]:.3f}, "
            f"moves p {report.moves[0]:.3f} {report.moves[1]:.3f}, met {report.met:.3f}, "
            f"stale {report.stale}, near misses {report.near_misses}, passed {report.passed()}"
        )
    points = CASE.draw_exact(rng, 20_000)
    same = kernel.init_state(TARGET, points)
    new_x, new_y = kernel.coupled_step(TARGET, same, same, random_draws(len(points), rng))
    equal = np.all(new_x.x == new_y.x, axis=1) & (new_x.log_prob == new_y.log_prob)
    lines.append(
        f"alpha={alpha} equal states stay equal after a coupled step: {equal.sum()}/{len(points)}"
    )
    # Mouth against neck: the pair that matters for the funnel's bias corrections.
    x0, y0 = np.r_[1.0, np.full(9, 1.5)], np.r_[-2.5, np.full(9, 0.25)]
    n = COUPLED_PAIRS
    cx = kernel.init_state(TARGET, np.tile(x0, (n, 1)))
    cy = kernel.init_state(TARGET, np.tile(y0, (n, 1)))
    sx, sy = cx, cy
    coupled_draws, dx, dy = (random_draws(n, rng) for _ in range(3))
    for _ in range(COUPLED_STEPS):
        cx, cy = kernel.coupled_step(TARGET, cx, cy, coupled_draws)
        sx, _ = kernel.step(TARGET, sx, dx)
        sy, _ = kernel.step(TARGET, sy, dy)
    met = np.all(cx.x == cy.x, axis=1).mean()
    single_start = {"X from mouth": x0, "Y from neck": y0}
    for label, coupled, single in (("X from mouth", cx, sx), ("Y from neck", cy, sy)):
        a, b = coupled.x[:, 0], single.x[:, 0]
        z = (a.mean() - b.mean()) / np.sqrt(a.var() / n + b.var() / n)
        ks = stats.ks_2samp(a, b).pvalue
        moved = np.mean(single.x[:, 0] != single_start[label][0])
        lines.append(
            f"alpha={alpha} after {COUPLED_STEPS} steps, {label}: E[v] coupled {a.mean():+.4f}, "
            f"alone {b.mean():+.4f}, z {z:+.2f}, KS p on v {ks:.3f} (pairs met: {met:.3f}; "
            f"chains alone that moved: {moved:.3f})"
        )
    return lines


def repeat(alpha: float, kernel: TamedMALA, settings: Any, seed: int) -> dict[str, Any]:
    """B2: one independent R = 200 run with the tuned kernel and fixed k, m and lag."""
    sampler = CoupledSampler(
        CASE.log_prob, CASE.matched, grad=CASE.grad, vectorize=True, kernel=kernel,
        check_grad=False, rng=seed,
    )  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = sampler.run(REPLICATES, k=settings.k, m=settings.m, lag=settings.lag, keep=2)
    return {"values": result.mean().replicates[:, 0], "tau": np.asarray(result.meeting_times)}


def keep_check(kernel: TamedMALA, settings: Any) -> list[str]:
    """C1: the keep=2 replicate means against the signed measures of a full run."""
    runs = {}
    for keep in (2, None):
        sampler = CoupledSampler(
            CASE.log_prob, CASE.matched, grad=CASE.grad, vectorize=True, kernel=kernel,
            check_grad=False, rng=77,
        )  # fmt: skip
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            runs[keep] = sampler.run(10, k=settings.k, m=settings.m, lag=settings.lag, keep=keep)
    measure = runs[None].measure
    direct = np.bincount(
        measure.replicate, weights=measure.weights * measure.atoms[:, 0], minlength=10
    )
    shortcut = runs[2].mean().replicates[:, 0]
    return [
        (
            f"10 replicates: max |keep=2 replicate mean of v - sum of weight x v over each "
            f"replicate's signed measure, full run, same seed| = "
            f"{np.max(np.abs(shortcut - direct)):.2e}; weights sum to 1 per replicate: "
            f"{np.allclose(np.bincount(measure.replicate, weights=measure.weights), 1.0)}"
        )
    ]


def reference_check() -> list[str]:
    """A1: log_prob minus the exact log density is constant, and exact draws have E[v] = 0."""
    rng = np.random.default_rng(8)
    points = CASE.draw_exact(rng, 1_000_000)
    v = points[:, 0]
    exact = stats.norm.logpdf(v, 0, 3) + np.sum(
        stats.norm.logpdf(points[:, 1:], 0, np.exp(v / 2)[:, None]), axis=1
    )
    gap = CASE.log_prob(points) - exact
    item = CASE.estimands[0]
    return [
        (
            f"estimand {item.name}: reference {item.mean} +- {item.mean_standard_error}, "
            f"function at e_1 = {item.function(np.eye(DIMENSION)[:1])[0]}"
        ),
        (
            f"log_prob - exact log density over 1e6 exact draws: spread {np.ptp(gap):.2e} "
            f"(a constant, the normalizing constant {gap.mean():.4f}); exact draws: "
            f"E[v] = {v.mean():+.4f} +- {v.std() / 1e3:.4f}, Var v = {v.var():.3f} (exact 9)"
        ),
    ]


def recheck() -> None:
    """A4 addendum: check_coupling from the mouth pair, alpha=0.5, at five more seeds.

    The main run's p-value of 0.007 for the second chain's moves there is checked by
    ``python notes/experiments/i223_funnel_bias.py --recheck``, appended to the output.
    """
    kernel, _ = tuned(0.5)
    x, y = np.r_[1.0, np.full(9, 1.5)], np.r_[1.3, np.full(9, 1.2)]
    print("\n## A4 addendum: check_coupling mouth, alpha=0.5, seeds 7 to 11")
    for seed in range(7, 12):
        report = check_coupling(kernel, TARGET, x, y, n=20_000, rng=seed)
        print(
            f"seed {seed}: stay p {report.stay[0]:.3f} {report.stay[1]:.3f}, moves p "
            f"{report.moves[0]:.3f} {report.moves[1]:.3f}, met {report.met:.3f}, "
            f"passed {report.passed()}"
        )


def main() -> None:
    """Run every section and print its lines."""
    if "--recheck" in sys.argv:
        recheck()
        return
    start = time.time()
    with research.threadpoolctl.threadpool_limits(limits=1):
        from benchmarks.run import setup

        print(setup())
        print(f"workers {WORKERS}, one BLAS thread each; tuning seed {ROOT_SEED}")
        kernels = {alpha: tuned(alpha) for alpha in ALPHAS}
        for alpha, (kernel, settings) in kernels.items():
            print(
                f"alpha={alpha}: {kernel!r}, step {kernel.step_size:.4f}, diag(cov) "
                f"{np.round(np.diag(kernel.cov), 2).tolist()} (target 9, then 90.0), "  # type: ignore[arg-type]
                f"k {settings.k}, m {settings.m}, lag {settings.lag}"
            )
        with ProcessPoolExecutor(WORKERS) as pool:
            jobs: dict[str, Any] = {"A1": [pool.submit(reference_check)]}
            jobs["A2"] = [pool.submit(mh_ratio, a, kernels[a][0]) for a in ALPHAS]
            jobs["A3"] = [pool.submit(stationarity, a, kernels[a][0]) for a in ALPHAS]
            jobs["A4"] = [pool.submit(couplings, a, kernels[a][0]) for a in ALPHAS]
            jobs["B1"] = [pool.submit(from_matched, a, *kernels[a]) for a in ALPHAS]
            jobs["B1 long"] = [pool.submit(long_run, 0.5, kernels[0.5][0])]
            jobs["C1"] = [pool.submit(keep_check, *kernels[0.05])]
            repeats = {
                a: [pool.submit(repeat, a, *kernels[a], 1000 + j) for j in range(REPEATS[a])]
                for a in ALPHAS
            }
            titles = {
                "A1": "A1. target and reference",
                "A2": "A2. acceptance probability against an independent MH ratio",
                "A3": f"A3. stationarity: {STATIONARY_CHAINS} chains from exact draws",
                "A4": "A4. coupling: marginals and faithfulness",
                "B1": f"B1. single chains from the matched start ({SINGLE_CHAINS} chains)",
                "B1 long": "B1, longer runs from the matched start",
                "C1": "C1. the keep=2 shortcut (alpha=0.05)",
            }
            for key, futures in jobs.items():
                print(f"\n## {titles[key]}")
                for future in futures:
                    for line in future.result():
                        print(line)
            print(f"\n## B2. independent repeats of R = {REPLICATES}, same kernel, k, m, lag")
            for alpha in ALPHAS:
                k, lag = kernels[alpha][1].k, kernels[alpha][1].lag
                results = [future.result() for future in repeats[alpha]]
                estimates = np.array([r["values"].mean() for r in results])
                errors = np.array([r["values"].std(ddof=1) / np.sqrt(REPLICATES) for r in results])
                z = estimates / errors
                values = np.concatenate([r["values"] for r in results])
                tau = np.concatenate([r["tau"] for r in results])
                late = tau > k + lag
                order = np.sort(values)
                share = order[0] ** 2 / np.sum((values - values.mean()) ** 2)
                print(
                    f"alpha={alpha}: {len(results)} repeats; z per repeat: median {np.median(z):+.2f}, "
                    f"min {z.min():+.2f}, max {z.max():+.2f}, {np.mean(z > 2):.2f} of them above +2, "
                    f"{np.mean(z < -2):.2f} below -2"
                )
                print(
                    f"alpha={alpha}: estimate per repeat: median {np.median(estimates):+.3f}, "
                    f"min {estimates.min():+.3f}, max {estimates.max():+.3f}"
                )
                print(
                    f"alpha={alpha}: pooled {len(values)} replicates: mean {values.mean():+.4f} +- "
                    f"{values.std(ddof=1) / np.sqrt(len(values)):.4f} (z {values.mean() / (values.std(ddof=1) / np.sqrt(len(values))):+.2f}); "
                    f"5 lowest {np.round(order[:5], 2).tolist()}, 5 highest {np.round(order[-5:], 2).tolist()}; "
                    f"the lowest holds {share:.2f} of the pooled sum of squares; skewness "
                    f"{stats.skew(values):+.1f}"
                )
                print(
                    f"alpha={alpha}: meeting time <= k + lag = {k + lag} (no bias correction): "
                    f"{(~late).sum()} replicates, mean {values[~late].mean():+.4f} +- "
                    f"{values[~late].std(ddof=1) / np.sqrt((~late).sum()):.4f}; > k + lag: "
                    f"{late.sum()} replicates, mean {values[late].mean():+.3f} +- "
                    f"{values[late].std(ddof=1) / np.sqrt(max(late.sum(), 1)):.3f}; meeting "
                    f"time quantiles 50/90/99/max {np.quantile(tau, [0.5, 0.9, 0.99]).round().tolist()} {tau.max():.0f}"
                )
    print(f"\nwall time {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
