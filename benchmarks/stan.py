"""Run the automatic mode on published Stan models and compare it with reference values (#94).

Needs BridgeStan, a C++ compiler and a checkout of posteriordb
(https://github.com/stan-dev/posteriordb), none of which the package or its tests use:

    pip install bridgestan
    PYTHONPATH=src python -m benchmarks.stan run POSTERIORDB WORK [MODEL ...]
    PYTHONPATH=src python -m benchmarks.stan score WORK-OR-RESULTS

``run`` compiles each model into WORK and saves one file per run there, so that a stopped
run continues where it was. ``score`` applies the rules that stan-posteriordb.md states to
WORK or to the published results/stan-posteriordb-0.5.0.json.gz.
"""

import argparse
import gzip
import json
import shutil
import warnings
import zipfile
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

import telescopic
from benchmarks import research
from benchmarks.run import setup
from telescopic._types import FloatArray
from telescopic.initial import Normal, Uniform
from telescopic.tuning import choose_k

RESULTS = Path(__file__).parent / "results"
REFERENCES = RESULTS / "stan-references-v1.json.gz"
SEEDS = range(20261201, 20261221)
STARTS = ("stan", "wide")
REPLICATES = 100
# The rules: a wrong run, the family-wise level of the pooled comparison, and coverage.
WRONG = 4.0
POOLED = 1e-3
GROUPS = {"means": slice(0, 1), "second moments": slice(1, 2), "probabilities": slice(2, 5)}
# Stored atoms are thinned below this size, the remedy of the package's memory warning.
ATOM_BYTES = 5e8


class BudgetExhausted(Exception):
    """A run asked for more evaluations than its budget."""


class StanTarget:
    """A compiled Stan model on its unconstrained scale, with the Jacobian, row by row.

    ``log_prob`` returns the value computed with the gradient, since ``telescopic`` needs
    the two to agree exactly. Zero density stands for an error of the model, NaN and +inf.
    """

    def __init__(self, model: Any, budget: float = np.inf) -> None:
        self.model = model  # a bridgestan.StanModel
        self.ndim: int = model.param_unc_num()
        self.names = [_bracketed(name) for name in model.param_names(include_tp=True)]
        self.budget, self.evaluations = budget, 0

    def log_prob_and_grad(self, x: FloatArray) -> tuple[FloatArray, FloatArray]:
        self.evaluations += len(x)
        if self.evaluations > self.budget:
            raise BudgetExhausted(f"more than {self.budget:,} evaluations")
        values, gradients = np.full(len(x), -np.inf), np.zeros(x.shape)
        for i, row in enumerate(np.ascontiguousarray(x)):
            try:
                value, gradient = self.model.log_density_gradient(row, propto=False)
            except RuntimeError:
                continue
            if value < np.inf:  # False for NaN
                values[i], gradients[i] = value, gradient
        return values, gradients

    def log_prob(self, x: FloatArray) -> FloatArray:
        return self.log_prob_and_grad(x)[0]

    def constrain(self, x: FloatArray) -> FloatArray:
        """Parameters and transformed parameters at the rows of ``x``, as ``names``."""
        rows = np.ascontiguousarray(x)
        return np.array([self.model.param_constrain(row, include_tp=True) for row in rows])


def _bracketed(name: str) -> str:
    base, *index = name.split(".")
    return f"{base}[{','.join(index)}]" if index else base


def references() -> dict[str, Any]:
    """Each model's posteriordb name, budget, reference values and wide start."""
    with gzip.open(REFERENCES, "rt") as file:
        models: dict[str, Any] = json.load(file)
    return models


def compiled(posteriordb: Path, work: Path, name: str, posterior: str) -> Any:
    """The BridgeStan model with its data, copied to ``work`` and compiled once."""
    import bridgestan  # type: ignore[import-not-found, unused-ignore]

    folder, database = work / "models" / name, posteriordb / "posterior_database"
    folder.mkdir(parents=True, exist_ok=True)
    entry = json.loads((database / "posteriors" / f"{posterior}.json").read_text())
    data = folder / "data.json"
    with zipfile.ZipFile(database / "data" / "data" / f"{entry['data_name']}.json.zip") as archive:
        data.write_bytes(archive.read(archive.namelist()[0]))
    library = folder / "model_model.so"
    if not library.exists():
        source = database / "models" / "stan" / f"{entry['model_name']}.stan"
        shutil.copy(source, folder / "model.stan")
        library = Path(bridgestan.compile_model(folder / "model.stan"))
    return bridgestan.StanModel(str(library), str(data), warn=False)


def run(target: StanTarget, reference: dict[str, Any], start: str, seed: int) -> dict[str, Any]:
    """One run of the automatic mode from tuning on: its estimates, warnings and cost."""
    d = target.ndim
    initial = (
        Uniform(np.full(d, -2.0), np.full(d, 2.0))
        if start == "stan"
        else Normal(reference["start_mean"], np.array(reference["start_variance"]))
    )
    columns = [target.names.index(name) for name in reference["names"]]
    center, cuts = np.array(reference["mean"]), np.array(reference["quantiles"])

    def quantities(u: FloatArray) -> FloatArray:
        # In blocks and in C order: the whole at once takes twice the memory.
        values = np.empty((len(u), 5, len(columns)))
        for i in range(0, len(u), 10_000):
            x, block = target.constrain(u[i : i + 10_000])[:, columns], values[i : i + 10_000]
            block[:, 0], block[:, 1], block[:, 2:] = x, (x - center) ** 2, x[:, None] < cuts
        return values.reshape(len(u), -1)

    record: dict[str, Any] = {"seed": seed, "status": "done"}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            # The calls of telescopic.sample one by one, to choose thin from the pilot.
            sampler = telescopic.CoupledSampler(
                target.log_prob,
                initial,
                log_prob_and_grad=target.log_prob_and_grad,
                vectorize=True,
                rng=seed,
            )
            report = sampler.tune()
            assert report is not None
            record.update(strategy=report.strategy, notes=report.notes)
            pilot = sampler.meeting_times(REPLICATES)
            k = choose_k(pilot)
            atoms = 9 * k + 1 + 2 * np.minimum(pilot, 1e6).mean()
            thin = max(1, int(np.ceil(REPLICATES * atoms * d * 8 / ATOM_BYTES)))
            result = sampler.run(REPLICATES, thin=thin)
            estimate = result.estimate(quantities)
            if not np.isfinite([estimate.value, estimate.standard_error]).all():
                raise ValueError("an estimate or its standard error is not finite")
            record.update(
                k=k,
                thin=thin,
                longest_meeting=float(result.meeting_times.max()),
                issues=[issue.kind for issue in telescopic.diagnostics.issues(result)],
                value=estimate.value.reshape(5, -1).tolist(),
                standard_error=estimate.standard_error.reshape(5, -1).tolist(),
            )
        except BudgetExhausted:
            record["status"] = "over budget"
        except (ValueError, RuntimeError) as error:  # such as pilot pairs that never met
            record.update(status="error", error=f"{type(error).__name__}: {error}")
    record["warned"] = any(
        issubclass(item.category, telescopic.warnings.ConvergenceWarning) for item in caught
    )
    record["evaluations"] = target.evaluations
    return record


def judge(
    value: FloatArray,
    error: FloatArray,
    reference: FloatArray,
    reference_error: FloatArray,
    overlap: FloatArray,
) -> dict[str, Any]:
    """Apply the rules to the finished runs of one model and start.

    ``value`` and ``error`` have shape (runs, 5, parameters): the mean, the second moment
    about the reference mean and P(x < q) at the reference's 5%, 50% and 95% quantiles.
    ``overlap`` is the mean squared correlation between two quantities of each group under
    the target: 1 when all move together, one over their number when they are independent.
    """
    n = len(value)
    difference = value - reference
    wrong = (np.abs(difference) > WRONG * np.hypot(error, reference_error))[:, 0].any(axis=1)
    spread = np.hypot(value.std(axis=0, ddof=1) / np.sqrt(n), reference_error)
    pooled = 2 * stats.t.sf(np.abs(difference.mean(axis=0)) / spread, n - 1)
    others, others_error = _others(value, error)
    coverage = _coverage(difference, error, reference_error, overlap, "reference")
    coverage |= _coverage(value - others, error, others_error, overlap, "other runs")
    return {
        "wrong_runs": int(wrong.sum()),
        "smallest_pooled_p": float(pooled.min()),
        "coverage": {name: share for name, (share, _) in coverage.items()},
        "accurate": bool(wrong.sum() < 2 and pooled.min() >= POOLED / reference.size),
        "covers": all(share >= limit for share, limit in coverage.values()),
    }


def _others(value: FloatArray, error: FloatArray) -> tuple[FloatArray, FloatArray]:
    # The mean of the other runs weighted by their precision, which needs no reference.
    # The floor keeps a run that claims no error from being the whole mean.
    floor = 1e-3 * error.max(axis=0)
    weight = 1 / np.maximum(error, np.where(floor > 0, floor, 1.0)) ** 2
    total = weight.sum(axis=0) - weight
    mean = ((weight * value).sum(axis=0) - weight * value) / total
    return mean, np.sqrt(((weight * error) ** 2).sum(axis=0) - (weight * error) ** 2) / total


def _coverage(
    difference: FloatArray,
    error: FloatArray,
    other_error: FloatArray,
    overlap: FloatArray,
    against: str,
) -> dict[str, tuple[float, float]]:
    # The share of nominal 95% intervals that cover, by group, and the least that passes.
    # The least float stands in where both errors are zero.
    variance = error**2 + other_error**2 + np.finfo(float).tiny
    hit = np.abs(difference) <= stats.t.ppf(0.975, REPLICATES - 1) * np.sqrt(variance)
    # All runs of a cell share the error of what they are compared with, so its misses
    # repeat. Two intervals whose errors correlate by r have a covariance of at most r^2
    # times the variance of one; r is the shared part times the quantities' correlation.
    shared = np.broadcast_to((other_error**2 / variance) ** 2, hit.shape)
    result = {}
    for (group, rows), together in zip(GROUPS.items(), overlap, strict=True):
        share = hit[:, rows].mean(axis=(1, 2))
        least = np.sqrt(0.95 * 0.05 / hit[:, rows].size)
        margin = np.hypot(
            max(share.std(ddof=1) / np.sqrt(len(hit)), least),
            np.sqrt(0.95 * 0.05 * together * shared[:, rows].mean()),
        )
        result[f"{group}, {against}"] = float(share.mean()), min(0.90, 0.95 - 3 * margin)
    return result


def verdict(cell: list[dict[str, Any]], reference: dict[str, Any]) -> dict[str, Any]:
    """The rules on the runs of one model and start; ``holds`` is None while undecided."""
    done = [row for row in cell if row["status"] == "done"]
    result: dict[str, Any] = {"runs": len(cell), "finished": len(done)}
    if cell:
        result["evaluations"] = float(np.median([row["evaluations"] for row in cell]))
    if len(done) >= 2:
        result |= judge(
            np.array([row["value"] for row in done]),
            np.array([row["standard_error"] for row in done]),
            np.array(reference["value"]),
            np.array(reference["standard_error"]),
            np.array(reference["overlap"]),
        )
    # Three unfinished or two wrong runs settle a cell, however many runs are left.
    if len(cell) - len(done) >= 3 or result.get("wrong_runs", 0) >= 2:
        return result | {"holds": False}
    if len(cell) < len(SEEDS):
        return result | {"holds": None}
    return result | {"holds": result["accurate"] and result["covers"]}


def cells(path: Path) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """The runs of a WORK folder or a file of published results, by model and start."""
    if path.is_dir():
        records = [json.loads(file.read_text()) for file in sorted((path / "runs").glob("*.json"))]
    else:
        with gzip.open(path, "rt") as file:
            records = json.load(file)["runs"]
    result: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in records:
        result.setdefault((row["model"], row["start"]), []).append(row)
    return result


def finish(
    work: Path,
    name: str,
    start: str,
    reference: dict[str, Any],
    make_target: Callable[..., StanTarget],
) -> None:
    """Make the runs that a model and start still lack, until the rules can only fail it."""
    cell = cells(work).get((name, start), [])
    saved = {row["seed"] for row in cell}
    for seed in SEEDS:
        if seed in saved:
            continue
        if verdict(cell, reference)["holds"] is False:
            return
        target = make_target(budget=reference["budget"])
        record = {"model": name, "start": start} | run(target, reference, start, seed)
        path = work / "runs" / f"{name}.{start}.{seed}.json"
        # Renamed when complete, so that a stopped run leaves no broken file.
        unfinished = path.with_suffix(".tmp")
        unfinished.write_text(json.dumps(record))
        unfinished.rename(path)
        cell.append(record)
        print(name, start, seed, record["status"], record["evaluations"], flush=True)


def main() -> None:
    """Run the models or score the saved runs."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    runner = commands.add_parser("run")
    runner.add_argument("posteriordb", type=Path)
    runner.add_argument("work", type=Path)
    runner.add_argument("models", nargs="*")
    commands.add_parser("score").add_argument("runs", type=Path)
    args = parser.parse_args()
    models = references()
    if args.command == "score":
        for (name, start), cell in cells(args.runs).items():
            print(json.dumps({"model": name, "start": start} | verdict(cell, models[name])))
        return
    import bridgestan

    research.require_source_checkout()
    (args.work / "runs").mkdir(parents=True, exist_ok=True)
    with research.threadpoolctl.threadpool_limits(limits=1):
        versions = setup() | {"bridgestan": bridgestan.__version__}
        (args.work / "setup.json").write_text(json.dumps(versions))
        for name in args.models or models:
            model = compiled(args.posteriordb, args.work, name, models[name]["posterior"])
            for start in STARTS:
                finish(args.work, name, start, models[name], partial(StanTarget, model))


if __name__ == "__main__":
    main()
