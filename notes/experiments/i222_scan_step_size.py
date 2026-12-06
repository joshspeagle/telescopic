"""MALA with a Laplace covariance and scan_step_size against the shipped MALA tuning (#222).

Run from the repository's root, with BLAS on one thread:

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src:. \
        python notes/experiments/i222_scan_step_size.py > notes/experiments/i222_scan_step_size.out

Ran at the commit in the first line of the output (`git describe --always --dirty`, from
`benchmarks.run.setup`), on the branch of pull request #219 after `scan_step_size` was
taken out of the package; the other part of that pull request, `find_modes` and
`laplace_covariance`, is the package's.

`scan_step_size` is pull request #219's function, copied below unchanged; it was a
module-level function of `src/telescopic/tuning.py` and is not in the package.

Three arms run on each benchmark target, with the target, the initial distribution (the
harness's `matched` start) and the seed held fixed:

- A, shipped: `CoupledSampler` with `MALA()`, which tunes the covariance on adaptive
  Metropolis pilot chains and the step size by dual averaging, as `telescopic.sample`
  does;
- B, Laplace + scan: `find_modes` from the start, `laplace_covariance` at the top mode,
  `scan_step_size(lambda eps: MALA(eps, cov=cov), ...)`, then `MALA(step, cov=cov)`;
  Where `find_modes` with its defaults keeps no mode it is called again with
  `max_iter` 200, then 400, and the evaluations of every call count;
- C, Laplace + shipped step: the covariance of B, and the step size by the shipped
  tuning of `MALA(cov=cov)` (the adaptive Metropolis pilot still runs, for the last
  states dual averaging starts from).

Every evaluation of the log-density and of its gradient goes through a counting wrapper,
pointwise (a batch of n points counts n). The setup is every evaluation before the
replicates: the tuning of each arm, the gradient check that `CoupledSampler` runs, and
the 100 lag-1 pilot pairs that choose k, m = 10 k and the lag. The replicates then run
with those settings; their mean cost per replicate (log-density plus gradient
evaluations) and the per-replicate variance of the estimate of the harness's first
estimand, v = R * se^2, give

- total cost at R = 1000: setup + 1000 * mean cost;
- the inefficiency v * mean cost, the evaluations per unit of precision;
- the total cost to a standard error of 1% of the estimand's reference standard
  deviation: setup + R* * mean cost with R* = v / (0.01^2 * reference variance).

Each target runs 1000 replicates per arm, except the supernova: there a replicate of the
shipped arm took about 17,000 evaluations on average in a trial of 50, one ran 118,000
iterations, and a run of 100 had not finished after 15 minutes, so it runs 200 replicates
with `max_iter` 100,000 (the cap of the pilot), which censors any pair unmet by then and
biases its estimates (a censored count above 0 says so) with the seed 20261201, the first of the
harness's meeting seeds. A second part draws the step size of B and of C with each of the
5 meeting seeds of `benchmarks/registered.py`, on each target. Before the arms of the
mixture, `find_modes` with its defaults reports the modes it finds there. The run takes a
few minutes on one thread.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
import threadpoolctl

from benchmarks import research
from benchmarks.registered import MEETING_SEEDS, TUNING_SEED
from benchmarks.run import setup
from telescopic._linalg import covariance, inverse_lower
from telescopic._random import TUNING, Streams, replicate_generator, root_seed
from telescopic._types import Seed, instance, integer, real, real_array
from telescopic.initial import as_initial, draw
from telescopic.kernels import MALA
from telescopic.kernels.base import Kernel
from telescopic.sampler import CoupledSampler
from telescopic.target import Target
from telescopic.tuning import find_modes, laplace_covariance


# Pull request #219, verbatim.
def scan_step_size(
    kernel_at: Callable[[float], Kernel],
    target: Target,
    initial: Any,
    cov: npt.ArrayLike,
    rng: Seed = None,
    *,
    candidates: npt.ArrayLike | None = None,
    n_pairs: int = 8,
    n_steps: int = 8,
    target_acceptance: float = 0.574,
) -> float:
    r"""Select a step size by scoring short coupled-chain pilots over a candidate grid.

    Draws ``n_pairs`` coupled starting pairs from ``initial`` and advances each
    candidate kernel ``kernel_at(eps)`` for ``n_steps`` iterations of
    :meth:`~telescopic.kernels.Kernel.coupled_step` using shared random streams
    derived from ``rng``. Each candidate is scored by early meetings,
    Mahalanobis distance contraction under ``cov``, and proximity of its
    empirical acceptance rate to ``target_acceptance``; candidates whose states
    become non-finite or whose acceptance collapses below ``0.08`` are rejected.

    Parameters
    ----------
    kernel_at : callable
        Maps a positive float step size to a :class:`~telescopic.kernels.Kernel`
        instance.
    target : Target
        The target distribution to sample.
    initial
        An object with ``rvs(random_state=generator)``, a callable
        ``initial(rng)`` or an array of points of shape ``(n, d)``, as for
        :func:`telescopic.initial.as_initial`.
    cov : array_like, shape (d, d)
        Positive-definite covariance matrix used to measure Mahalanobis
        contraction between the two chains.
    rng : None, int, numpy.random.SeedSequence or numpy.random.Generator
        The root of the random streams for starting pairs and coupled steps.
    candidates : array_like, shape (m,), optional
        Positive finite candidate step sizes to evaluate. Defaults to a
        nine-point geometric grid around :math:`1.4\,d^{-1/6}`.
    n_pairs : int
        Number of coupled pairs simulated per candidate, at least 1.
    n_steps : int
        Number of coupled steps per pair and candidate, at least 1.
    target_acceptance : float
        Target acceptance probability in ``(0, 1)``.

    Returns
    -------
    float
        The highest-scoring step size from the candidate grid.

    Examples
    --------
    >>> from telescopic import Target, examples, kernels
    >>> from telescopic.tuning import scan_step_size
    >>> example = examples.gaussian(2)
    >>> target = Target(example.log_prob, grad=example.grad, vectorize=True)
    >>> step = scan_step_size(
    ...     lambda eps: kernels.MALA(eps, cov=example.cov),
    ...     target, example.initial, example.cov, rng=0,
    ... )
    >>> 0.0 < step < 5.0
    True
    """
    if not callable(kernel_at):
        raise TypeError(f"kernel_at must be callable, not {type(kernel_at).__name__}")
    instance("target", target, Target)
    cov_mat, chol = covariance("cov", cov)
    d = len(cov_mat)
    inv_chol = inverse_lower(chol)
    n_pairs = integer("n_pairs", n_pairs, minimum=1)
    n_steps = integer("n_steps", n_steps, minimum=1)
    target_acceptance = real("target_acceptance", target_acceptance, 0.0, 1.0)
    if candidates is None:
        base = float(1.4 * d ** (-1.0 / 6.0))
        grid = base * np.array([0.20, 0.35, 0.50, 0.70, 0.90, 1.15, 1.40, 1.70, 2.05])
    else:
        grid = real_array(
            "candidates", candidates, "positive finite numbers of shape (m,)", ndmin=1
        )
        if grid.ndim != 1 or len(grid) == 0 or not np.all(np.isfinite(grid) & (grid > 0.0)):
            raise ValueError(
                "candidates must be a non-empty one-dimensional sequence of positive finite "
                "numbers"
            )
    root = root_seed(rng)
    dist = as_initial(initial)

    from telescopic.kernels.base import Kernel, evaluate, meets

    first_kernel = kernel_at(float(grid[0]))
    instance("kernel_at(step_size)", first_kernel, Kernel)
    first_kernel.check_target(target)
    first_kernel.check_ndim(d)

    gen_x = replicate_generator(root, TUNING, 0)
    gen_y = replicate_generator(root, TUNING, 1)
    pts_x = np.asarray([draw(dist, gen_x, d) for _ in range(n_pairs)], dtype=np.float64)
    pts_y = np.asarray([draw(dist, gen_y, d) for _ in range(n_pairs)], dtype=np.float64)
    base_sx = evaluate(target, pts_x, first_kernel.needs_grad)
    base_sy = evaluate(target, pts_y, first_kernel.needs_grad)
    d0 = np.linalg.norm((pts_x - pts_y) @ inv_chol.T, axis=1)

    best_score = -np.inf
    best_eps: float | None = None
    fallback_key: tuple[float, float] = (-1.0, -np.inf)
    fallback_eps = float(np.min(grid))

    for cand_idx, raw_eps in enumerate(grid):
        cand_eps = float(raw_eps)
        cand_kernel = first_kernel if cand_idx == 0 else kernel_at(cand_eps)
        if cand_idx > 0:
            instance("kernel_at(step_size)", cand_kernel, Kernel)
            cand_kernel.check_target(target)
            cand_kernel.check_ndim(d)
        if cand_kernel.needs_grad and base_sx.grad is None:
            sx = evaluate(target, pts_x.copy(), True)
            sy = evaluate(target, pts_y.copy(), True)
        else:
            sx = base_sx.take(slice(None))
            sy = base_sy.take(slice(None))
        sx.extra = cand_kernel.init_extra(sx)
        sy.extra = cand_kernel.init_extra(sy)

        streams = Streams(n_pairs)
        for pair in range(n_pairs):
            streams.assign(pair, replicate_generator(root, TUNING, 2 + pair))
        draws = streams.view(np.arange(n_pairs))

        accepted_count = 0
        met_step = np.full(n_pairs, n_steps, dtype=np.int64)
        finite = True
        for step_idx in range(n_steps):
            sx_prev = sx.x.copy()
            sy_prev = sy.x.copy()
            sx, sy = cand_kernel.coupled_step(target, sx, sy, draws)
            if not (np.all(np.isfinite(sx.x)) and np.all(np.isfinite(sy.x))):
                finite = False
                break
            accepted_count += int(np.sum(np.any(sx.x != sx_prev, axis=1)))
            accepted_count += int(np.sum(np.any(sy.x != sy_prev, axis=1)))
            met_now = meets(cand_kernel.markov_fields, sx, sy, slice(None))
            met_step = np.where(met_now & (met_step == n_steps), step_idx, met_step)

        acc_rate = accepted_count / (2 * n_pairs * n_steps)
        if finite:
            with np.errstate(over="ignore", invalid="ignore"):
                d_final = np.linalg.norm((sx.x - sy.x) @ inv_chol.T, axis=1)
            if not np.all(np.isfinite(d_final)):
                finite = False

        if finite:
            key = (acc_rate, -cand_eps)
            if key > fallback_key:
                fallback_key = key
                fallback_eps = cand_eps

        if finite and acc_rate >= 0.08:
            cand_score = 0.0
            for i in range(n_pairs):
                if met_step[i] < n_steps:
                    cand_score += 50.0 * (1.0 - met_step[i] / (2.0 * n_steps))
                else:
                    ratio = float(d_final[i]) / max(float(d0[i]), 1e-4)
                    cand_score += 18.0 * max(-4.0, min(4.0, -float(np.log(max(ratio, 1e-3)))))
            cand_score += 25.0 * float(np.exp(-12.0 * (acc_rate - target_acceptance) ** 2))
            if acc_rate < 0.20:
                cand_score -= 80.0 * (0.20 - acc_rate)
            if cand_score > best_score:
                best_score = cand_score
                best_eps = cand_eps

    return fallback_eps if best_eps is None else best_eps


# (harness name, dimension, replicates, max_iter of the run). rotated_gaussian:10 is not
# a registered cell of benchmarks/registered.py; the others are. banana:20 is left out:
# in a trial run every arm's pilot failed there, after about 30 million evaluations and
# 10 minutes each.
CASES = (
    ("rotated_gaussian", 10, 1000, None),
    ("rotated_gaussian", 100, 1000, None),
    ("logistic", 6, 1000, None),
    ("banana", 2, 1000, None),
    ("supernova", 4, 200, 100_000),
    ("mixture_equal_6", 2, 1000, None),
)
SEED = MEETING_SEEDS[0]
SPREAD_SEEDS = MEETING_SEEDS
R_TOTAL = 1000
PRECISION = 0.01
# find_modes's default max_iter, then retries.
MAX_ITERS = (100, 200, 400)


class Counter:
    """Pointwise evaluations of a benchmark case's log-density and gradient."""

    def __init__(self, case: Any) -> None:
        self.case, self.n_log_prob, self.n_grad = case, 0, 0

    def log_prob(self, x: np.ndarray) -> np.ndarray:
        self.n_log_prob += len(x) if np.ndim(x) == 2 else 1
        return self.case.log_prob(x)

    def grad(self, x: np.ndarray) -> np.ndarray:
        self.n_grad += len(x) if np.ndim(x) == 2 else 1
        return self.case.grad(x)

    @property
    def total(self) -> int:
        return self.n_log_prob + self.n_grad

    def target(self) -> Target:
        return Target(self.log_prob, grad=self.grad, vectorize=True)


def laplace(counter: Counter, start: Any, seed: int) -> tuple[np.ndarray, np.ndarray, int, int]:
    # find_modes with its defaults first; where it raises (no optimum kept), again with
    # more L-BFGS-B iterations, as a user would. The evaluations of every try count.
    target = counter.target()
    for max_iter in MAX_ITERS:
        try:
            modes, _ = find_modes(target, start, rng=seed, max_iter=max_iter)
        except ValueError:
            continue
        cov = laplace_covariance(target, modes[0])
        return modes, cov, len(modes), max_iter
    raise ValueError(f"find_modes kept no mode at max_iter {MAX_ITERS}")


def arm(
    name: str, case: Any, n_replicates: int, max_iter: int | None, seed: int
) -> dict[str, Any]:
    counter = Counter(case)
    start = case.matched
    caught: list[str] = []
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        n_modes = modes_iter = None
        if name == "A":
            kernel = MALA()
        else:
            _, cov, n_modes, modes_iter = laplace(counter, start, seed)
            if name == "B":
                step = scan_step_size(
                    lambda eps: MALA(eps, cov=cov), counter.target(), start, cov, rng=seed
                )
                kernel = MALA(step, cov=cov)
            else:
                kernel = MALA(cov=cov)
        laplace_evals = counter.total
        sampler = CoupledSampler(
            counter.log_prob, start, grad=counter.grad, vectorize=True, kernel=kernel, rng=seed
        )
        check_evals = counter.total - laplace_evals
        sampler.tune()
        tune_evals = counter.total - laplace_evals - check_evals
        pilot = sampler.meeting_times(100)
        setup_evals = counter.total
        pilot_evals = setup_evals - laplace_evals - check_evals - tune_evals
        failure = None
        try:
            result = sampler.run(n_replicates, max_iter=max_iter)
        except ValueError as error:
            failure = f"{type(error).__name__}: {error}"
        caught = sorted({f"{w.category.__name__}: {str(w.message)[:160]}" for w in record})
    seconds = time.perf_counter() - t0
    setup_row = {
        "arm": name,
        "modes_found": n_modes,
        "find_modes_max_iter": modes_iter,
        "step_size": float(sampler.kernel.step_size),
        "setup_laplace_scan": laplace_evals,
        "setup_grad_check": check_evals,
        "setup_tune": tune_evals,
        "setup_pilot": pilot_evals,
        "setup": setup_evals,
        "pilot_q50_q90_q99_max": [
            float(x) for x in np.quantile(pilot, [0.5, 0.9, 0.99, 1.0], method="inverted_cdf")
        ],
        "pilot_censored": int(np.isinf(pilot).sum()),
    }
    if failure is not None:
        return {**setup_row, "failure": failure, "seconds": seconds, "warnings": caught}
    run_evals = counter.total - setup_evals
    assert run_evals == result.n_log_prob + result.n_grad
    estimand = case.estimands[0]
    estimate = result.estimate(estimand.function)
    value = float(np.ravel(estimate.value)[0])
    se = float(np.ravel(estimate.standard_error)[0])
    mean_cost = run_evals / len(result.index)
    v = float(np.var(np.ravel(estimate.replicates), ddof=1))
    r_star = v / (PRECISION**2 * estimand.variance)
    times = result.meeting_times
    q = np.quantile(times, [0.5, 0.9, 0.99, 1.0], method="inverted_cdf")
    return {
        **setup_row,
        "k_m_lag": [result.k, result.m, result.lag],
        "R": n_replicates,
        "max_iter": max_iter,
        "meeting_q50_q90_q99_max": [float(x) for x in q],
        "censored": int(result.n_censored),
        "mean_cost": mean_cost,
        "total_at_1000": setup_evals + R_TOTAL * mean_cost,
        "estimand": estimand.name,
        "estimate": value,
        "se": se,
        "reference": estimand.mean,
        "reference_se": estimand.mean_standard_error,
        "z": (value - estimand.mean) / np.hypot(se, estimand.mean_standard_error),
        "var_per_replicate": v,
        "inefficiency": v * mean_cost,
        "R_star": r_star,
        "total_to_precision": setup_evals + r_star * mean_cost,
        "seconds": seconds,
        "warnings": caught,
    }


def step_spread(case: Any) -> dict[str, Any]:
    start = case.matched
    steps: dict[str, list[float]] = {"B": [], "C": []}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for seed in SPREAD_SEEDS:
            counter = Counter(case)
            _, cov, _, _ = laplace(counter, start, seed)
            target = counter.target()
            steps["B"].append(
                scan_step_size(
                    lambda eps, cov=cov: MALA(eps, cov=cov), target, start, cov, rng=seed
                )
            )
            tuned, _ = MALA(cov=cov).tune(target, start, seed)
            steps["C"].append(float(tuned.step_size))
    return {
        key: {
            "steps": [round(s, 5) for s in values],
            "mean": float(np.mean(values)),
            "sd": float(np.std(values, ddof=1)),
        }
        for key, values in steps.items()
    }


def main() -> None:
    with threadpoolctl.threadpool_limits(limits=1):
        print(json.dumps({"setup": setup()}, default=str))
        print(
            json.dumps(
                {
                    "seed": SEED,
                    "spread_seeds": SPREAD_SEEDS,
                    "tuning_seed_unused": TUNING_SEED,
                    "R_total": R_TOTAL,
                    "precision": PRECISION,
                }
            )
        )
        only = set(sys.argv[1:])
        for name, dimension, n_replicates, max_iter in CASES:
            label = f"{name}:{dimension}"
            if only and label not in only:
                continue
            case = research.TARGETS[name](dimension)
            if name.startswith("mixture"):
                counter = Counter(case)
                with warnings.catch_warnings(record=True) as record:
                    warnings.simplefilter("always")
                    modes, covs = find_modes(counter.target(), case.matched, rng=SEED)
                print(
                    json.dumps(
                        {
                            "case": label,
                            "find_modes": {
                                "modes": np.round(modes, 4).tolist(),
                                "cov_diagonals": np.round([np.diag(c) for c in covs], 4).tolist(),
                                "evaluations": counter.total,
                                "warnings": [str(w.message)[:160] for w in record],
                            },
                        }
                    )
                )
            for arm_name in ("A", "B", "C"):
                row = arm(arm_name, case, n_replicates, max_iter, SEED)
                print(json.dumps({"case": label, **row}), flush=True)
            print(json.dumps({"case": label, "step_spread": step_spread(case)}), flush=True)


if __name__ == "__main__":
    main()
