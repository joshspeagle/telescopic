"""Sensitivity of the cost to the defaults, as JSON; run by hand.

Run from the repository: OMP_NUM_THREADS=1 python benchmarks/defaults_sensitivity.py. It takes
about 8 minutes. Names of parts run those alone, as in "acceptance hmc". The output holds the
commit, machine and versions (setup() of run.py). docs/design/defaults.md quotes it.

Each row is one setting of a kernel whose other parameters have their defaults. Those with a
name in the package are read from it, and the degrees of freedom are written here. Two measures, for PAIRS lag-1 pairs and for CHAINS uncoupled chains:

- "mean" and "k", the mean of tau - 1, with its standard "error", and its 99% quantile,
  which is the automatic k. A pair "unmet" after CAP steps counts as CAP - 1;
- "inefficiency", the variance of a chain's average over STEPS steps, 10 times as many for the
  random walk, from exact draws of the target, times the steps, over the variance of the
  function. It is the mean over the
  coordinates. With two modes, the coordinate along which they lie apart is replaced by the
  indicator of one mode, which has an entry of its own.

Both count steps, or gradients of one chain where the steps of a kernel differ in cost. All
settings of one table share their random numbers. The part "relaxation" has no random numbers:
it computes the spectral gap of each kernel on a grid.
"""

import argparse
import json
import warnings
from collections.abc import Callable
from typing import Any, NamedTuple, cast

import numpy as np
from run import setup
from scipy import linalg, optimize, special, stats

from telescopic import _strategies as defaults
from telescopic import testsuite
from telescopic._random import root_seed, tuning_draws
from telescopic._types import FloatArray
from telescopic.auto import Auto
from telescopic.engine import run
from telescopic.initial import Normal
from telescopic.kernels import (
    HMC,
    MALA,
    Independence,
    Kernel,
    Mixture,
    MixtureStudentT,
    MultivariateT,
    RandomWalk,
)
from telescopic.target import Target
from telescopic.tuning import OPTIMAL_SCALE, laplace_covariance

SEED = 20270101
PAIRS, CHAINS, STEPS, CAP = 2000, 512, 400, 5000


class Case(NamedTuple):
    """A target, exact draws of it, and functions of x with their standard deviations.

    The inefficiencies of the first n_global functions are averaged apart from the others'.
    """

    target: Target
    draw: Callable[[np.random.Generator, int], FloatArray]
    functions: Callable[[FloatArray], FloatArray]
    sd: FloatArray
    n_global: int = 0


def coordinates(x: FloatArray) -> FloatArray:
    """The coordinates themselves."""
    return x


def normal(d: int) -> Case:
    """The standard normal law."""
    target = Target(lambda x: -0.5 * (x**2).sum(axis=1), grad=lambda x: -x, vectorize=True)
    return Case(target, lambda rng, n: rng.standard_normal((n, d)), coordinates, np.ones(d))


def skewed(d: int, shape: float = 4.0) -> Case:
    """Independent logarithms of Gamma(shape) variables, with a skewness of about -0.5."""
    target = Target(
        lambda x: (shape * x - np.exp(x)).sum(axis=1),
        grad=lambda x: shape - np.exp(x),
        vectorize=True,
    )
    sd = np.full(d, np.sqrt(special.polygamma(1, shape)))
    return Case(target, lambda rng, n: np.log(rng.gamma(shape, size=(n, d))), coordinates, sd)


def two_modes(d: int, df: int | None, distance: float = 8.0, share: float = 0.3) -> Case:
    """A standard normal mode of mass share, and one that is normal or Student-t."""
    centers = np.zeros((2, d))
    centers[1, 0] = distance
    weights = np.array([share, 1 - share])
    # The log-density of the second mode relative to the first's, at their centers.
    height = (
        0.0
        if df is None
        else special.gammaln(0.5 * (df + d))
        - special.gammaln(0.5 * df)
        - 0.5 * d * np.log(0.5 * df)
    )

    def terms(x: FloatArray) -> FloatArray:
        near, far = (x**2).sum(axis=1), ((x - centers[1]) ** 2).sum(axis=1)
        tail = 0.5 * far if df is None else 0.5 * (df + d) * np.log1p(far / df)
        return np.stack([-0.5 * near, height - tail], axis=1) + np.log(weights)

    def grad(x: FloatArray) -> FloatArray:
        share_of = special.softmax(terms(x), axis=1)
        offset = x - centers[1]
        slope = 1.0 if df is None else (df + d) / (df + (offset**2).sum(axis=1, keepdims=True))
        return -share_of[:, :1] * x - share_of[:, 1:] * slope * offset

    def draw(rng: np.random.Generator, n: int) -> FloatArray:
        x = rng.standard_normal((n, d))
        second = rng.random(n) < weights[1]
        if df is not None:
            x[second] /= np.sqrt(rng.chisquare(df, size=second.sum()) / df)[:, None]
        x[second] += centers[1]
        return x

    target = Target(lambda x: special.logsumexp(terms(x), axis=1), grad=grad, vectorize=True)
    spread = share + (1 - share) * (1.0 if df is None else df / (df - 2))

    def functions(x: FloatArray) -> FloatArray:
        return np.column_stack([x[:, 0] < distance / 2, x[:, 1:]])

    sd = np.r_[np.sqrt(share * (1 - share)), np.full(d - 1, np.sqrt(spread))]
    return Case(target, draw, functions, sd, 1)


def funnel(d: int, spread: float) -> Case:
    """Normal variables of standard deviation exp(v / 2), v normal with that spread."""

    def log_prob(x: FloatArray) -> FloatArray:
        v, rest = x[:, 0], (x[:, 1:] ** 2).sum(axis=1)
        return -0.5 * (v**2 / spread**2 + (d - 1) * v + np.exp(-v) * rest)

    def grad(x: FloatArray) -> FloatArray:
        v, rest = x[:, 0], (x[:, 1:] ** 2).sum(axis=1)
        out = -np.exp(-v)[:, None] * x
        out[:, 0] = -v / spread**2 - 0.5 * (d - 1) + 0.5 * np.exp(-v) * rest
        return out

    def draw(rng: np.random.Generator, n: int) -> FloatArray:
        x = rng.standard_normal((n, d))
        x[:, 0] *= spread
        x[:, 1:] *= np.exp(0.5 * x[:, :1])
        return x

    target = Target(log_prob, grad=grad, vectorize=True)
    return Case(target, draw, lambda x: x[:, :1], np.array([spread]))


def chains(case: Case, kernel: Kernel, steps: int) -> tuple[FloatArray, float, float]:
    """The inefficiency of each function, the share of the steps that move, and the gradients a step."""
    x = case.draw(np.random.default_rng(SEED), CHAINS)
    state = kernel.init_state(case.target, x)
    draws = tuning_draws(root_seed(SEED), CHAINS, 0)
    total, moved, before = 0.0, 0.0, case.target.n_grad
    for _ in range(steps):
        last = state.x
        state, _ = kernel.step(case.target, state, draws)
        total = total + case.functions(state.x)
        moved += float((state.x != last).any(axis=1).mean())
    inefficiency = (total / steps).var(axis=0, ddof=1) * steps / case.sd**2
    return inefficiency, moved / steps, (case.target.n_grad - before) / (CHAINS * steps)


def waits(target: Target, kernel: Kernel, start: Any, unit: float = 1.0) -> dict[str, float]:
    """The meeting times of PAIRS lag-1 pairs, in units of a step."""
    pairs = run(
        target, kernel, start, np.arange(PAIRS),
        k=0, m=0, lag=1, max_iter=CAP, store=False, rng=SEED,
    )  # fmt: skip
    wait = np.minimum(pairs.meeting_time, CAP) - 1
    row = {
        "mean": round(float(wait.mean() * unit), 2),
        "error": round(float(wait.std(ddof=1) * unit / np.sqrt(PAIRS)), 2),
        "k": round(float(np.quantile(wait, 0.99, method="inverted_cdf")) * unit, 1),
    }
    unmet = int(np.isinf(pairs.meeting_time).sum())
    return row | ({"unmet": unmet} if unmet else {})


def measure(
    case: Case, kernel: Kernel, start: Any, *, per_gradient: bool = False, steps: int = STEPS
) -> dict:
    """The row of one kernel, in steps or in gradients of one chain."""
    inefficiency, acceptance, gradients = chains(case, kernel, steps)
    unit = gradients if per_gradient else 1.0
    row = waits(case.target, kernel, start, unit) | {
        "inefficiency": round(float(inefficiency[case.n_global :].mean()) * unit, 2),
        "moves": round(acceptance, 3),
    }
    if case.n_global:
        row["inefficiency of a mode"] = round(
            float(inefficiency[: case.n_global].mean()) * unit, 2
        )
    return row


def starts(initial: Any) -> FloatArray:
    """Draws from which dual averaging starts its chains."""
    return np.stack([initial.rvs(random_state=np.random.default_rng([SEED, i])) for i in range(4)])


def acceptance() -> dict:
    """The random walk and MALA at several step sizes, started from N(0, 1.3 I)."""
    out: dict[str, Any] = {}
    factors = {
        "random walk": (0.5, 0.7, 0.85, 1.0, 1.2, 1.45, 2.0),
        "MALA": (0.5, 0.65, 0.8, 1.0, 1.2, 1.4, 1.6),
    }
    for name, d in (("random walk", 10), ("random walk", 50), ("MALA", 10), ("MALA", 50)):
        case, start = normal(d), Normal(np.zeros(d), 1.3 * np.eye(d))
        rows = []
        for factor in factors[name]:
            kernel: Kernel = (
                RandomWalk(np.eye(d), scale=factor * OPTIMAL_SCALE / np.sqrt(d))
                if name == "random walk"
                else MALA(factor * MALA(cov=np.eye(d))._first_step_size(d), cov=np.eye(d))
            )
            steps = 10 * STEPS if name == "random walk" else STEPS
            rows.append({"factor": factor, **measure(case, kernel, start, steps=steps)})
        out[f"{name}, d = {d}"] = rows
    return out


def hmc() -> dict:
    """HMC at several settings of each parameter, in gradients of one chain."""
    out: dict[str, Any] = {}
    for name, case, cov in (
        ("normal, d = 10", normal(10), np.eye(10)),
        ("normal, d = 50", normal(50), np.eye(50)),
        ("skewed, d = 10", skewed(10), 0.25 * np.eye(10)),
    ):
        d = len(cov)
        mean = np.zeros(d) if case.sd[0] == 1 else np.full(d, np.log(4.0))
        start = Normal(mean, 1.3 * cov)
        for rate in (0.65, 0.8, 0.9):
            leapfrog = HMC(cov=cov)._leapfrog
            step = leapfrog._with_tuned_step_size(
                case.target, starts(start), SEED, acceptance=rate
            ).step_size
            kernel = HMC(step, cov=cov)
            row = measure(case, kernel, start, per_gradient=True)
            out[f"{name}, acceptance {rate}"] = {"leapfrogs": kernel.n_steps, **row}
            if rate == HMC(cov=cov)._leapfrog.target_acceptance:
                tuned = step
        for option, values in (
            ("jitter", (0.25, 0.5, 0.9)),
            ("meeting_weight", (0.025, 0.05, 0.1)),
            ("meeting_scale", (1e-4, 1e-3, 1e-2, 1e-1)),
        ):
            for value in values:
                kernel = HMC(tuned, cov=cov, **{option: value})
                row = measure(case, kernel, start, per_gradient=True)
                out[f"{name}, {option} {value}"] = row
    return out


def one_mode() -> dict:
    """MALA and an independence proposal at one mode, as three strategies mix them."""
    out: dict[str, Any] = {}
    for name, make in (("normal", normal), ("skewed", skewed)):
        for d in (4, 10):
            case = make(d)
            center = case.draw(np.random.default_rng(1), 100).mean(axis=0)
            tuned, report = Auto(detect_warps=False).tune(
                case.target, Normal(center, 2 * np.eye(d)), SEED
            )
            assert report is not None
            assert report.strategy == "unimodal"
            mala: Any = cast(Mixture, tuned).kernels[0]
            mode, cov = report.mean, report.cov

            def cost(s: dict, case=case, mala=mala, mode=mode, cov=cov) -> dict:
                # Through a warp, the start is close to the target's law.
                start = (
                    Normal(mode, s["start"] * cov)
                    if "start" in s
                    else case.draw(np.random.default_rng(2), 640)
                )
                proposal = Independence(MultivariateT(mode, s["scale"] * cov, df=s["df"]))
                weights = [1 - s["weight"], s["weight"]]
                return measure(case, Mixture([mala, proposal], weights), start)

            base = {
                "weight": defaults.UNIMODAL_WEIGHTS[1],
                "scale": defaults.UNIMODAL_PROPOSAL_SCALE,
                "df": 4,
                "start": defaults.UNIMODAL_START_SCALE,
            }
            sweep: dict[str, list] = {
                "weight": [0.0, 0.05, 0.1, 0.2],
                "scale": [0.7, 1.4, 2.8],
                "df": [2, 4, 8],
                "start": [0.65, 1.3, 2.6],
            }
            out[f"unimodal, {name}, d = {d}"] = _vary(base, sweep, cost)
            base = {"weight": defaults.WARPED_WEIGHTS[1], "scale": 1.0, "df": 5}
            sweep = {"weight": [0.075, 0.15, 0.3], "scale": [0.5, 1.0, 2.0], "df": [3, 5, 10]}
            out[f"warped, {name}, d = {d}"] = _vary(base, sweep, cost)
            base = {"weight": defaults.LAPLACE_WEIGHTS[1], "scale": 1.0, "df": None}
            sweep = {"weight": [0.25, 0.5, 0.75], "df": [None, 5]}
            out[f"warped_laplace, {name}, d = {d}"] = _vary(base, sweep, cost)
    return out


def _vary(base: dict, sweep: dict, cost: Callable[[dict], dict]) -> dict:
    # The cost at the base and where one setting at a time has each value of the sweep.
    out = {"default": base}
    at_base = cost(base)
    for key, values in sweep.items():
        for value in values:
            same = value == base[key]
            out[f"{key} {value}"] = at_base if same else cost({**base, key: value})
    return out


def several_modes() -> dict:
    """The kernel of the multimodal strategy on two modes."""
    out: dict[str, Any] = {}
    for name, df, d in (
        ("two normal modes", None, 4),
        ("two normal modes", None, 10),
        ("a normal and a t_5 mode", 5, 10),
    ):
        case = two_modes(d, df)
        wide = Normal(np.r_[4.0, np.zeros(d - 1)], np.diag([16.0] + [4.0] * (d - 1)))
        tuned, report = Auto(detect_warps=False).tune(case.target, wide, SEED)
        assert report is not None
        assert report.strategy == "multimodal"
        mala, independence = cast(Mixture, tuned).kernels
        fitted = cast(MixtureStudentT, cast(Independence, independence).proposal)
        modes, covs = fitted.means, fitted.covs / defaults.MODE_SCALE

        def cost(s: dict, case=case, mala=mala, modes=modes, covs=covs) -> dict:
            proposal = MixtureStudentT.from_modes(
                case.target, modes, covs=covs,
                scale=s["scale"], weight_floor=s["floor"], df=s["df"],
            )  # fmt: skip
            start = MixtureStudentT(modes, s["start"] * covs, weights=proposal.weights, df=None)
            weights = [1 - s["weight"], s["weight"]]
            return measure(case, Mixture([mala, Independence(proposal)], weights), start)

        base = {
            "weight": defaults.MULTIMODAL_WEIGHTS[1],
            "scale": defaults.MODE_SCALE,
            "floor": defaults.WEIGHT_FLOOR,
            "df": fitted.df,
            "start": defaults.MODE_SCALE,
        }
        sweep = {
            "weight": [0.225, 0.45, 0.675, 0.9],
            "scale": [0.625, 1.25, 2.5],
            "floor": [0.0, 0.05, 0.1, 0.2],
            "df": [3, 5, 10],
            "start": [0.625, 1.25, 2.5],
        }
        out[f"{name}, d = {d}"] = _vary(base, sweep, cost)
    return out


def without_warp() -> dict:
    """The kernel of the pilot strategy on two funnels, in gradients of one chain."""
    out: dict[str, Any] = {}
    for d, spread in ((10, 1.0), (5, 2.0)):
        case = funnel(d, spread)
        wide = Normal(np.zeros(d), 4 * np.eye(d))
        tuned, report = Auto(detect_warps=False).tune(case.target, wide, SEED)
        assert report is not None
        assert report.strategy == "pilot"
        kernels, start = cast(Mixture, tuned).kernels, report.initial
        cov = cast(HMC, kernels[1]).cov
        points = starts(start)

        def cost(s: dict, case=case, kernels=kernels, start=start, cov=cov, points=points) -> dict:
            parts = list(kernels)
            if s["rates"] != defaults.CAREFUL_ACCEPTANCE:
                step, other = (
                    kernel._with_tuned_step_size(case.target, points, SEED, acceptance=rate)
                    for kernel, rate in zip(
                        (HMC(cov=cov)._leapfrog, MALA(cov=cov)), s["rates"], strict=True
                    )
                )
                whole = HMC(step.step_size, cov=cov)
                half = HMC(step.step_size, -(-cast(int, whole.n_steps) // 2), cov=cov)
                parts[:3] = [half, whole, other]
            return measure(case, Mixture(parts, s["weights"]), start, per_gradient=True)

        base = {"weights": defaults.CAREFUL_WEIGHTS, "rates": defaults.CAREFUL_ACCEPTANCE}
        sweep = {
            "weights": [
                defaults.CAREFUL_WEIGHTS,
                (0.68, 0.0, 0.17, 0.15),  # short trajectories alone
                (0.0, 0.68, 0.17, 0.15),  # long ones alone
                (0.3825, 0.3825, 0.085, 0.15),  # half of MALA
                (0.255, 0.255, 0.34, 0.15),  # twice MALA
                (0.17, 0.17, 0.51, 0.15),
                (0.37, 0.37, 0.185, 0.075),  # half of the independence proposal
                (0.28, 0.28, 0.14, 0.3),  # twice it
            ],
            "rates": [(0.8, 0.574), (0.9, 0.8), (0.95, 0.9), (0.975, 0.95)],
        }
        out[f"d = {d}, spread {spread:g}"] = _vary(base, sweep, cost)
    return out


def light_tails() -> dict:
    """Pairs of the unimodal strategy at several weights, where tails are lighter than normal."""
    d = 30
    walls = Target(
        lambda x: -(0.5 * x**2 + 0.25 * x**4).sum(axis=1), grad=lambda x: -x - x**3, vectorize=True
    )
    parallax = testsuite.load("parallax", d=51)
    sky = Target(parallax.log_prob, grad=parallax.grad, vectorize=True)
    out: dict[str, Any] = {}
    for name, target, wide in (
        ("exp(-x^2/2 - x^4/4), d = 30", walls, Normal(np.zeros(d), np.eye(d))),
        ("parallax, d = 51", sky, parallax.initial),
    ):
        tuned, report = Auto(detect_warps=False).tune(target, wide, SEED)
        assert report is not None
        assert report.strategy == "unimodal"
        rows = {}
        for weight in (0.0, 0.05, 0.1, 0.2):
            kernel = Mixture(cast(Mixture, tuned).kernels, [1 - weight, weight])
            rows[f"weight {weight}"] = waits(target, kernel, report.initial)
        out[name] = rows
    return out


def relaxation() -> dict:
    """1 / (spectral gap) in one dimension, computed on a grid, for several weights.

    It is the time in which the slowest function forgets its start: the largest inefficiency
    of a function is at most 2 / gap - 1. MALA has the step that accepts 0.574 of its
    proposals, and the independence proposals are those of the strategies.
    """

    def normal(x: FloatArray) -> FloatArray:
        return stats.norm.logpdf(x)

    def walls(x: FloatArray) -> FloatArray:  # 1.935 is the integral of exp(-x^2/2 - x^4/4)
        return -0.5 * x**2 - 0.25 * x**4 - np.log(1.935)

    def peak(x: FloatArray) -> FloatArray:
        narrow, wide = stats.norm.logpdf(x, scale=0.3), stats.norm.logpdf(x, scale=2.0)
        return np.logaddexp(narrow, wide) - np.log(2)

    shapes = {"normal": normal, "walls": walls, "narrow peak": peak}
    out: dict[str, Any] = {}
    for name, shape in shapes.items():
        out[f"one mode, {name}"] = _relaxation(shape, [0.0], [0.0, 0.05, 0.1, 0.2])
        joined = _two(shape, normal)
        out[f"two modes, {name} and normal"] = _relaxation(joined, [0.0, 10.0], [0.45, 0.675, 0.9])
    return out


def _relaxation(log_prob: Callable, modes: list[float], weights: list[float]) -> dict:
    # Each kernel is a matrix of accepted moves between the points of a grid, reversible for the
    # target there. I - P, made symmetric, has the gap as its second eigenvalue.
    wide = np.linspace(-30.0, 40.0, 70_001)
    height = log_prob(wide)
    inside = wide[height > height.max() - 150.0]
    x = np.linspace(inside[0], inside[-1], 2400)
    log_pi = log_prob(x)
    root = np.exp(0.5 * (log_pi - special.logsumexp(log_pi)))

    def gradient(y: FloatArray, step: float = 1e-4) -> FloatArray:
        return (log_prob(y + step) - log_prob(y - step)) / (2 * step)

    def generator(log_q: FloatArray) -> FloatArray:  # I - P, proposals from rows to columns
        log_flow = log_q + 0.5 * (log_pi[:, None] - log_pi)
        out: FloatArray = -np.exp(np.minimum(log_flow, log_flow.T)) * (x[1] - x[0])
        np.fill_diagonal(out, 0.0)
        np.fill_diagonal(out, -(out @ root) / root)
        return out

    target = Target(lambda y: log_prob(y[:, 0]), grad=gradient, vectorize=True)
    at = np.array(modes)[:, None]
    covs = np.stack([laplace_covariance(target, mode) for mode in at])
    largest = np.argmax(log_prob(at[:, 0]) + 0.5 * np.log(covs[:, 0, 0]))

    def mala(size: float) -> FloatArray:
        var = size**2 * covs[largest, 0, 0]
        mean = x + 0.5 * var * gradient(x)
        return generator(stats.norm.logpdf(x, mean[:, None], np.sqrt(var)))

    size = optimize.brentq(lambda e: root**2 @ mala(e).diagonal() - 0.574, 0.5, 8.0)
    local = mala(size)
    proposal: Any = (
        MultivariateT(at[0], defaults.UNIMODAL_PROPOSAL_SCALE * covs[0], df=4)
        if len(modes) == 1
        else MixtureStudentT.from_modes(
            target, at, covs=covs, scale=defaults.MODE_SCALE, weight_floor=defaults.WEIGHT_FLOOR
        )
    )
    fitted = generator(proposal.log_density(x[:, None]))
    out = {}
    for weight in weights:
        flow = (1 - weight) * local + weight * fitted
        gap = linalg.eigvalsh(flow, subset_by_index=[1, 1])[0]
        out[f"weight {weight}"] = round(float(1 / gap), 1) if gap > 1e-10 else None
    return out


def _two(first: Callable, second: Callable) -> Callable:
    # 0.4 of the mass in the first shape at 0, the rest in the second at 10.
    return lambda x: np.logaddexp(np.log(0.4) + first(x), np.log(0.6) + second(x - 10.0))


PARTS = {
    "acceptance": acceptance,
    "hmc": hmc,
    "one_mode": one_mode,
    "several_modes": several_modes,
    "without_warp": without_warp,
    "light_tails": light_tails,
    "relaxation": relaxation,
}


def main() -> None:
    """Print the parts named, or all of them."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("parts", nargs="*", choices=[*PARTS, []], help="all by default")
    names = parser.parse_args().parts or list(PARTS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = {name: PARTS[name]() for name in names}
    print(json.dumps({**setup(), "seed": SEED, **out}, indent=1))


if __name__ == "__main__":
    main()
