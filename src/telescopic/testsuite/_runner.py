"""Run problems from fixed seeds and judge the runs against their references."""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import json
import platform
import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import threadpoolctl  # type: ignore[import-untyped]
from scipy.special import stdtr, stdtrit

from telescopic import diagnostics
from telescopic._types import Distribution, FloatArray
from telescopic.sampler import CoupledSampler
from telescopic.testsuite._problem import Problem, _label, write_whole, wrong_limit
from telescopic.testsuite._registry import load, select
from telescopic.tuning import choose_k
from telescopic.warnings import ConvergenceWarning

# A set as configured: these seeds, each tuned from scratch, with this many replicates.
SEEDS = range(20261201, 20261221)
REPLICATES = 100
# The family-wise level of the pooled comparison.
POOLED = 1e-3
# Stored atoms are thinned below this size, the remedy of the package's memory warning.
ATOM_BYTES = 5e8


class BudgetExhausted(Exception):
    """A run asked for more evaluations than its budget."""


class _Counted:
    # The log-density and gradient of a problem, up to its budget. One evaluation is one
    # point, with or without its gradient.
    def __init__(self, problem: Problem) -> None:
        self.problem, self.evaluations = problem, 0

    def _count(self, x: FloatArray) -> None:
        self.evaluations += len(x)
        if self.evaluations > self.problem.budget:
            raise BudgetExhausted(f"more than {self.problem.budget:,} evaluations")

    def log_prob(self, x: FloatArray) -> Any:
        self._count(x)
        return self.problem.log_prob(x)

    def log_prob_and_grad(self, x: FloatArray) -> tuple[Any, FloatArray]:
        self._count(x)
        if self.problem.log_prob_and_grad is not None:
            return self.problem.log_prob_and_grad(x)
        return self.problem.log_prob(x), self.problem.grad(x)


def run_once(
    problem: Problem, initial: Distribution, seed: int, options: Mapping[str, Any]
) -> dict[str, Any]:
    """One run from tuning on: its estimates, warnings and cost."""
    target = _Counted(problem)
    record: dict[str, Any] = {"seed": seed, "status": "done"}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            # The calls of telescopic.sample one by one, to choose thin from the pilot.
            sampler = CoupledSampler(
                target.log_prob,
                initial,
                log_prob_and_grad=target.log_prob_and_grad,
                vectorize=True,
                rng=seed,
                **options,
            )
            report = sampler.tune()
            if report is not None:
                record.update(strategy=report.strategy, notes=report.notes)
            pilot = sampler.meeting_times(REPLICATES)
            k = choose_k(pilot)
            atoms = 9 * k + 1 + 2 * np.minimum(pilot, 1e6).mean()
            thin = max(1, int(np.ceil(REPLICATES * atoms * problem.ndim * 8 / ATOM_BYTES)))
            result = sampler.run(REPLICATES, thin=thin)
            estimate = result.estimate(problem.quantities)
            if not np.isfinite([estimate.value, estimate.standard_error]).all():
                raise ValueError("an estimate or its standard error is not finite")
            record.update(
                k=k,
                thin=thin,
                longest_meeting=float(result.meeting_times.max()),
                issues=[issue.kind for issue in diagnostics.issues(result)],
                value=estimate.value.tolist(),
                standard_error=estimate.standard_error.tolist(),
            )
        except BudgetExhausted:
            record["status"] = "over budget"
        except (ValueError, RuntimeError) as error:  # such as pilot pairs that never met
            record.update(status="error", error=f"{type(error).__name__}: {error}")
    record["warned"] = any(issubclass(item.category, ConvergenceWarning) for item in caught)
    record["evaluations"] = target.evaluations
    return record


def judge(value: FloatArray, error: FloatArray, problem: Problem) -> dict[str, Any]:
    """Apply the rules to the estimates and errors of finished runs, shape (runs, q)."""
    n, kinds = len(value), problem._columns()
    reference, reference_error = problem._expected()
    overlap = {kind: problem.reference[kind].overlap for kind in kinds}
    difference = value - reference
    means = kinds.get("means", slice(0, 0))
    limit = wrong_limit(means.stop - means.start)
    far = np.abs(difference) > limit * np.hypot(error, reference_error)
    wrong = far[:, means].any(axis=1)
    spread = np.hypot(value.std(axis=0, ddof=1) / np.sqrt(n), reference_error)
    # The least float stands in where all runs agree and the reference is exact.
    spread = np.maximum(spread, np.finfo(float).tiny)
    pooled = 2 * stdtr(n - 1, -np.abs(difference.mean(axis=0)) / spread)
    others, others_error = _others(value, error)
    coverage = _coverage(difference, error, reference_error, kinds, overlap, "reference")
    coverage |= _coverage(value - others, error, others_error, kinds, overlap, "other runs")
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
    kinds: Mapping[str, slice],
    overlap: Mapping[str, float],
    against: str,
) -> dict[str, tuple[float, float]]:
    # The share of nominal 95% intervals that cover, by kind, and the least that passes.
    # The least float stands in where both errors are zero.
    variance = error**2 + other_error**2 + np.finfo(float).tiny
    hit = np.abs(difference) <= stdtrit(REPLICATES - 1, 0.975) * np.sqrt(variance)
    # All runs of a cell share the error of what they are compared with, so its misses
    # repeat. Two intervals whose errors correlate by r have a covariance of at most r^2
    # times the variance of one; r is the shared part times the quantities' correlation.
    shared = np.broadcast_to((other_error**2 / variance) ** 2, hit.shape)
    result = {}
    for kind, columns in kinds.items():
        share = hit[:, columns].mean(axis=1)
        least = np.sqrt(0.95 * 0.05 / hit[:, columns].size)
        margin = np.hypot(
            max(share.std(ddof=1) / np.sqrt(len(hit)), least),
            np.sqrt(0.95 * 0.05 * overlap[kind] * shared[:, columns].mean()),
        )
        result[f"{kind}, {against}"] = float(share.mean()), min(0.90, 0.95 - 3 * margin)
    return result


def verdict(runs: list[dict[str, Any]], problem: Problem) -> dict[str, Any]:
    """The rules on the runs of one problem and start; ``holds`` is None while undecided."""
    done = [row for row in runs if row["status"] == "done"]
    result: dict[str, Any] = {"runs": len(runs), "finished": len(done)}
    if runs:
        result["evaluations"] = float(np.median([row["evaluations"] for row in runs]))
    if len(done) >= 2:
        value = np.array([row["value"] for row in done])
        result |= judge(value, np.array([row["standard_error"] for row in done]), problem)
    # Three unfinished or two wrong runs settle a cell, however many runs are left.
    if len(runs) - len(done) >= 3:
        word = "does not finish"
    elif result.get("wrong_runs", 0) >= 2:
        word = "wrong means"
    elif len(runs) < len(SEEDS):
        word = "undecided"
    elif not result["accurate"]:
        word = "biased"
    else:
        word = "holds" if result["covers"] else "error bars"
    return result | {"holds": None if word == "undecided" else word == "holds", "verdict": word}


@dataclass(eq=False)
class Report:
    """The runs of :func:`~telescopic.testsuite.run` and their verdicts.

    Attributes
    ----------
    runs : list of dict
        One record for each run: the problem and its parameters, the start and the seed,
        whether it finished, its evaluations, and its estimates and standard errors in the
        order of :meth:`Problem.quantities`.
    setup : dict
        The versions and settings of the runs.
    problems : dict
        The problems by label.
    """

    runs: list[dict[str, Any]]
    setup: dict[str, Any]
    problems: dict[str, Problem] = field(repr=False)

    def verdicts(self) -> list[dict[str, Any]]:
        """Judge the runs of each problem and start.

        Four rules decide. At least 18 of 20 runs finish within the budget. At most one
        run has a mean more than 4 standard errors from its reference, or more than the
        higher limit of the Notes where it has over 24 means. The average of the runs
        agrees with the reference. And the 95% intervals cover the reference and the
        average of the other runs, in at least 90% of cases or within 3 standard errors
        of 95%.

        Returns
        -------
        list of dict
            For each ``problem`` and ``start``: ``holds``, None until the runs decide,
            which takes all 20 seeds or a failure; ``verdict``, which says it in words,
            ``"holds"``, ``"undecided"``, or the first rule that fails, ``"does not
            finish"``, ``"wrong means"``, ``"biased"`` or ``"error bars"``; the numbers of
            ``runs`` and of those ``finished``; and the median ``evaluations``. With two
            runs or more, what the rules read: ``wrong_runs``, ``smallest_pooled_p``, the
            ``coverage`` of the intervals by kind, and whether the runs are ``accurate``
            (rules 2 and 3) and the intervals ``covers`` (rule 4).

        Notes
        -----
        The limit on a run's means is the larger of 4 and the quantile of Student's t, with
        99 degrees of freedom, that a run of right estimates exceeds somewhere with
        probability at most 0.003. A right sampler then has two such runs of 20 with
        probability at most 0.002, for any number of means, when the reference is exact.
        """
        cells: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for row in self.runs:
            cells.setdefault((_row_label(row), row["start"]), []).append(row)
        return [
            {"problem": label, "start": start} | verdict(runs, self.problems[label])
            for (label, start), runs in cells.items()
        ]

    def table(self) -> str:
        """The verdicts as text.

        Returns
        -------
        str
            One line for each problem and start, with the runs that finished and the
            median evaluations of a run, tuning included.
        """
        rows = self.verdicts()
        width = max((len(row["problem"]) for row in rows), default=7)
        lines = [f"{'problem':{width}}  start    finished  evaluations  verdict"]
        for row in rows:
            finished = f"{row['finished']} / {row['runs']}"
            start = row["start"] + ("*" if _uses_answers(row["start"]) else "")
            lines.append(
                f"{row['problem']:{width}}  {start:8} {finished:>8} "
                f"{row['evaluations']:12,.0f}  {row['verdict']}"
            )
        if any(_uses_answers(row["start"]) for row in rows):
            lines.append("* This start is built from the reference values.")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.table()

    def save(self, path: str | Path) -> None:
        """Write the runs to a compressed JSON file.

        Parameters
        ----------
        path : str or path
            The file, such as ``"runs.json.gz"``.
        """
        with gzip.open(path, "wt", encoding="utf-8") as file:
            json.dump({"setup": self.setup, "runs": self.runs}, file)

    @classmethod
    def load(cls, path: str | Path) -> Report:
        """Read a file written by :meth:`save`, whose problems must be the suite's.

        Parameters
        ----------
        path : str or path
            The file.

        Returns
        -------
        Report
        """
        with gzip.open(path, "rt", encoding="utf-8") as file:
            saved = json.load(file)
        runs, problems = saved["runs"], {}
        for row in runs:
            # The first published results call a problem a model, and hold the estimates in
            # five rows.
            if "model" in row:
                row["problem"] = row.pop("model")
            for name in ("value", "standard_error"):
                if name in row:
                    row[name] = np.ravel(row[name]).tolist()
            if _row_label(row) not in problems:
                problems[_row_label(row)] = load(row["problem"], **row.get("parameters", {}))
        return cls(runs, saved.get("setup", {}), problems)


def _uses_answers(start: str) -> bool:
    return start in ("matched", "wide")


def _row_label(row: dict[str, Any]) -> str:
    return _label(row["problem"], row.get("parameters", {}))


def run(
    problems: str | Problem | Iterable[str | Problem],
    *,
    starts: Iterable[str] | None = None,
    seeds: int | None = None,
    folder: str | Path | None = None,
    progress: bool = False,
    **options: Any,
) -> Report:
    """Run problems as configured and compare them with their references.

    Every run tunes from scratch and draws 100 replicates, within the problem's budget of
    evaluations. The method gets the log-density, its gradient and the starting draws. A
    problem and start stop early once their rules can no longer be met.

    Parameters
    ----------
    problems : str, Problem, or several of them
        Names or tags of :func:`names`, which run in each setting of their set, or
        problems from :func:`load` or of your own.
    starts : iterable of str, optional
        Which of each problem's ``starts``. By default all but ``"matched"``.
    seeds : int, optional
        How many of the 20 fixed seeds to run. A verdict that a problem holds takes all of
        them, the default.
    folder : str or path, optional
        Saves each run there as it ends, and continues from the runs that it holds. Use a
        new folder when the package changes.
    progress : bool
        Print a line for each run.
    **options
        Passed to :class:`~telescopic.CoupledSampler`, such as ``kernel``. Not a pool:
        for several cores, call ``run`` from several processes with one ``folder`` and
        different problems.

    Returns
    -------
    Report

    Examples
    --------
    >>> from telescopic import testsuite
    >>> report = testsuite.run("gaussian", seeds=2)
    >>> [(row["problem"], row["finished"], row["verdict"]) for row in report.verdicts()]
    [('gaussian', 2, 'undecided')]
    """
    if refused := {"pool", "n_workers", "rng", "vectorize"} & set(options):
        raise ValueError(
            f"run sets {sorted(refused)} itself; for several cores, call it from "
            "several processes with one folder and different problems"
        )
    chosen = select(problems)
    known = {start for problem in chosen.values() for start in problem.starts}
    wanted = known - {"matched"} if starts is None else set(starts)
    if not wanted <= known:
        raise ValueError(f"these problems start at {sorted(known)}, not {sorted(wanted)}")
    for label, problem in chosen.items():
        if not problem.reference:
            raise ValueError(f"{label} has no reference values")
    setup = _setup(options)
    path = None if folder is None else _open(Path(folder), setup)
    records = []
    # One thread, as BLAS takes several for matrices too small to gain from them.
    with threadpoolctl.threadpool_limits(limits=1):
        for problem in chosen.values():
            # Here, so that a model that does not compile is an error and no failed run.
            if problem.prepare is not None:
                problem.prepare()
            for start in problem.starts:
                if start not in wanted:
                    continue
                cell: list[dict[str, Any]] = []
                for seed in SEEDS[:seeds]:
                    if verdict(cell, problem)["holds"] is False:
                        break
                    cell.append(_saved_or_run(problem, start, seed, options, path, progress))
                records.extend(cell)
    return Report(records, setup, chosen)


def _saved_or_run(
    problem: Problem,
    start: str,
    seed: int,
    options: Mapping[str, Any],
    folder: Path | None,
    progress: bool,
) -> dict[str, Any]:
    # A run from the folder, or a new one, saved there.
    row: dict[str, Any] = {
        "problem": problem.name,
        "parameters": dict(problem.parameters),
        "start": start,
        "budget": problem.budget,
    }
    file = folder and folder / f"{problem.label.replace(' ', '')}.{start}.{seed}.json"
    if file and file.exists():
        saved: dict[str, Any] = json.loads(file.read_text(encoding="utf-8"))
        if any(saved.get(key) != value for key, value in row.items()):
            raise ValueError(f"{file} holds a run of another problem or with another budget")
        return saved
    row |= run_once(problem, problem.starts[start], seed, options)
    if file:
        write_whole(file, json.dumps(row).encode())
    if progress:
        print(problem.label, start, seed, row["status"], row["evaluations"], flush=True)
    return row


def _setup(options: Mapping[str, Any]) -> dict[str, Any]:
    # Imported here: the package's own module imports this one.
    from telescopic import __version__

    versions: dict[str, Any] = {
        "telescopic": __version__,
        "python": platform.python_version(),
        "machine": platform.platform(),
    }
    for package in ("numpy", "scipy", "bridgestan"):
        with contextlib.suppress(PackageNotFoundError):
            versions[package] = version(package)
    return versions | {"options": {key: _described(value) for key, value in options.items()}}


def _described(value: Any) -> Any:
    # A description that tells two options apart, which a kernel's repr does not: it gives
    # the shape of a matrix. The same in every process, unlike the repr of a function.
    if isinstance(value, np.ndarray):
        digest = hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
        return f"array {value.shape} {value.dtype} {digest}"
    if isinstance(value, list | tuple):
        return [_described(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _described(item) for key, item in value.items()}
    if callable(value) and hasattr(value, "__qualname__"):
        return f"{value.__module__}.{value.__qualname__}"
    if hasattr(value, "__dict__"):
        return {"class": type(value).__qualname__, **_described(vars(value))}
    return repr(value)


def _open(folder: Path, setup: dict[str, Any]) -> Path:
    # A folder of runs, refused where its runs had other settings.
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / "setup.json"
    if not file.exists():
        write_whole(file, json.dumps(setup, indent=2).encode())
    if json.loads(file.read_text(encoding="utf-8")) != setup:
        raise ValueError(f"{folder} holds runs with other versions or settings: see {file.name}")
    return folder
