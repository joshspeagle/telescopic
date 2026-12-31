"""The sampler: the automatic pipeline from a log-density to unbiased estimates."""

from __future__ import annotations

import functools
import os
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import numpy.typing as npt

from telescopic import _autodiff, _io, _target_check, diagnostics, engine
from telescopic._gradient_check import check_gradient
from telescopic._line_check import CHAINS, SPACING, STATES, check_lines, join_checks
from telescopic._parallel import Interrupt, check_pool, check_workers, execute, forks, opened
from telescopic._progress import Progress, tuning
from telescopic._random import (
    LINE_CHECK,
    MAIN,
    PILOT,
    TARGET_CHECK,
    namespace_seed,
    replicate_generator,
    root_seed,
)
from telescopic._types import (
    FloatArray,
    IntArray,
    Seed,
    flag,
    integer,
    parameter_names,
    real_array,
)
from telescopic.auto import Auto
from telescopic.control_variates import _enough, _stein_terms, _why_plain
from telescopic.initial import Empirical, _Inside, as_initial, draw
from telescopic.kernels import HMC, MALA, Independence, Kernel, RandomWalk
from telescopic.results import Choices, Configuration, Result, _configuration
from telescopic.target import Target
from telescopic.tuning import TuningReport, choose_k
from telescopic.warnings import ConvergenceWarning, InputWarning, warn
from telescopic.warps import BoxWarp, Pullback, _ComposedWarp

__all__ = ["CoupledSampler", "sample"]

# What each kernel string makes.
KERNELS: dict[str, Callable[[], Kernel]] = {
    "auto": Auto,
    "rwmh": RandomWalk,
    "mala": MALA,
    "hmc": HMC,
    "independence": Independence,
}
PILOT_REPLICATES = 100
# The default of check_grad on CoupledSampler and sample (DECISIONS #159).
CHECK_GRAD = True
PILOT_MAX_ITER = 100_000
# The meeting-time pilot: lag 1, with nothing stored (spec R-TUNE-2).
PILOT_SETTINGS = engine.Settings(0, 0, 1, max_iter=PILOT_MAX_ITER, store=False)
# A bound on the peak memory of a run and of its first estimates over the bytes the run
# stores, from d = 2 on for a random walk's rejection rate at thin = 1. In one or two
# dimensions the estimates pass it with thin above 1 or a kernel that rarely rejects,
# since Result.quantile sorts the atoms that are not consecutive repeats
# (notes/experiments/i73_memory_peak.out and DECISIONS #131, #183, at 46da27f).
PEAK_PER_STORED = 3
# The draws of the initial distribution at which lower and upper are checked, and the largest
# rounding error of the map to their unbounded scale and back, in the draws' standard
# deviations: at 0.01 it adds 1e-4 to a relative variance.
BOUNDS_DRAWS = 25
MAX_ROUNDING = 0.01
# Two calls of init with equal generators agree within this share of the largest value of each
# coordinate: more than rounding, which can change between calls, as in a sum over threads.
INIT_ROUNDING = 1e-9
# The warnings of spec section 7.4 that a run emits as they happen, not at its end, or as
# it ends for slow pairs on a pool.
_LIVE = ("slow", "tuning", "wide")


# Spec R-API-1 and R-TUNE-2; pool, sections 6.1 and 6.4; rng, section 6.1.
class CoupledSampler:
    r"""Unbiased MCMC with coupled chains: tuning, pilot meeting times and runs.

    The pipeline tunes the kernel's unset parameters on adaptive pilot chains, chooses
    ``k``, ``m`` and the lag from the meeting times of 100 lag-1 pilot pairs, then runs
    replicates of coupled chains whose signed measures give unbiased
    estimates of any expectation under the target.

    Parameters
    ----------
    log_prob : callable or None
        :math:`\log\pi` up to a constant: ``log_prob(x, *args, **kwargs)`` for ``x`` of
        shape ``(d,)``, or of shape ``(n, d)`` with ``vectorize=True``. ``None`` only with
        a kernel that needs no log-density: a :class:`~telescopic.kernels.Gibbs` kernel or
        a mixture of them.
    init
        The initial distribution :math:`\pi_0`: an object with
        ``rvs(random_state=rng)`` (such as a frozen SciPy distribution or
        :class:`telescopic.initial.Normal`), a callable ``init(rng)``, or an array of
        points of shape ``(n, d)``. Every :math:`\pi_0` from which the chain converges
        keeps the estimates unbiased (Guarantees and their limits, in :doc:`/theory`);
        one wider than the target and covering all its modes keeps them reliable.
    args : tuple or list
        Extra positional arguments of ``log_prob``, ``grad`` and
        ``log_prob_and_grad``, such as ``(data,)``.
    kwargs : mapping, optional
        Extra keyword arguments of these functions.
    grad : callable, optional
        :math:`\nabla\log\pi` with the signature of ``log_prob``. The automatic mode, MALA
        and HMC evaluate it, and so do the control variates of the estimates. Without it and
        ``log_prob_and_grad``, a ``log_prob`` that returns a JAX or torch array is
        differentiated by that library, whose arrays it must accept
        (Automatic gradients, in :doc:`/guide/log-density`). ``False`` runs without a gradient.
    log_prob_and_grad : callable, optional
        In place of ``grad``: the pair :math:`(\log\pi, \nabla\log\pi)` from one call
        with the signature of ``log_prob``, as JAX's ``value_and_grad`` gives, which
        MALA and HMC then call wherever they need a gradient; ``log_prob``, whose values
        it must match, still serves tuning's pilot chains. See :class:`Target`.
    vectorize : bool
        Whether ``log_prob``, ``grad`` and ``log_prob_and_grad`` take a batch of points.
        The kernels then also compute their matrix products for a batch of chains at
        once, with BLAS, so a run repeats bitwise only with the same seed and settings,
        ``pool`` and ``n_workers``, type of CPU, BLAS build and number of BLAS threads.
        Otherwise a replicate can differ by rounding, which can move its meeting time and
        its whole output, and the estimates agree within their error bars
        (Reproducibility, in :doc:`/guide/parallel`).
    kernel : Kernel or str
        A kernel, or one of ``"auto"``, the automatic mode
        (:class:`~telescopic.auto.Auto` with its defaults), ``"rwmh"`` (random-walk
        Metropolis with the reflection-maximal coupling), ``"mala"`` and ``"hmc"``
        (which need a gradient) and ``"independence"``. The
        automatic mode chooses the kernel and the initial distribution when tuned.
    lower, upper : float or array_like of shape (d,), optional
        Bounds that contain the support, ``-inf`` or ``inf`` for a coordinate without
        one; bounds narrower than the support truncate the target to them. A bound so large
        that rounding on the unbounded scale moves the draws of ``init`` by more than 0.01
        of their standard deviation, as :math:`-10^{17}` in place of ``-inf``, raises. Given
        either, the kernel runs on the unbounded scale of a
        :class:`~telescopic.warps.BoxWarp`, as ``Pullback(kernel, BoxWarp(lower,
        upper))``, so its proposals never leave the bounds; the estimates are of the
        target itself. A kernel already wrapped in that Pullback, as a result's is, is
        kept; one holding another Pullback, or a Gibbs component, raises. A draw of
        ``init`` outside the bounds is drawn again, so the chains start from
        :math:`\pi_0` restricted to them; it raises after 1,000 draws outside in a row, and
        every point of an array must lie inside. The automatic mode then chooses on the
        unbounded scale, its modes mapped there, and looks for warps there.
    names : sequence of str, optional
        Parameter names for summaries.
    pool : None, int, executor or pool
        Where the pilot pairs and the replicates run: ``None`` in this process; an
        integer, that many worker processes, started for each call of :meth:`run` or
        :meth:`meeting_times`; or an object with ``submit``, such as a
        :class:`concurrent.futures.Executor`, or with ``map``, such as an emcee or
        schwimmbad pool. A pool runs chunks of consecutive indices, at most four per
        worker; a task in a worker process runs with BLAS pinned to one thread and
        Ctrl-C ignored. With a log-density evaluated point by point, no replicate
        depends on the pool. With a vectorized one, a run on a pool can differ by
        rounding from one in this process, through its chunks and through the one BLAS
        thread of its workers (Reproducibility, in :doc:`/guide/parallel`).
    n_workers : int, optional
        The number of workers of an executor or a pool, which sets how many chunks it
        gets: one per worker at least, and four at most unless a chunk would then hold
        more than 1,024 replicates, the most it ever holds; for a pool with only
        ``map``, waves of one per worker. Given, it replaces the size that the pool
        reports; ``None`` reads that size, or else counts the CPUs this process may
        use, which leaves idle the workers of a larger pool that does not report its
        size, such as a cluster's. Only for an executor or a pool: with ``pool`` None or
        an integer it raises ``ValueError``. State the pool's real number of workers: a
        larger value makes smaller chunks, which run fewer replicates together. With
        a log-density evaluated point by point, no replicate depends on it.
    progress : bool
        Show the progress of tuning, of the pilot and of each run: a tqdm bar when
        tqdm is installed, lines on stderr otherwise. Before its first replicate, the first
        run also prints the ``configuration`` on stderr, and lines there say when JAX
        compiles an automatic gradient and when a run checks the gradient along lines.
    check_grad : bool
        Compare the gradient with differences of the log-density at 8 draws of the
        initial distribution when the sampler is built, if the kernel evaluates a
        gradient, and warn where they disagree (Checking the gradient, in
        :doc:`/guide/log-density`): ``grad`` with differences of ``log_prob``, or the
        gradient of ``log_prob_and_grad`` with differences of its own values. With
        ``grad`` it costs 40 evaluations of ``log_prob`` and 8 of ``grad`` for float64
        values, 8 more of each for a float32 ``grad`` and again for a float32
        ``log_prob``, and a second sweep for a ``log_prob`` whose values narrow after the
        first draw; with ``log_prob_and_grad``, 40 evaluations of it for float64 values,
        and for narrower ones at most as many as of ``log_prob`` with the same dtypes,
        unless its gradient is narrower only where its value is ``-inf``.
        It draws 48 points of the initial distribution and changes no replicate. Before the
        replicates of the first run that can hold the :math:`\max(10d, 40)` replicates that
        control variates need, with any kernel, compare also the change of the log-density
        along 128 lines with the integral of its gradient, which decides whether the
        estimates take control variates by default
        (:class:`~telescopic.diagnostics.LineCheck`). The lines join states of 64 chains
        that the check runs for about :math:`2k` steps. That costs 1,664 evaluations of the
        log-density and its gradient on a Gaussian target beside those of the chains, and
        more where the gradient curves or jumps, one group of lines after another in this
        process, with a pool too (Checking the gradient, in :doc:`/guide/log-density`).
        ``False`` skips both checks, which saves time where the log-density is slow, and the
        estimates are then plain by default.
    rng : None, int, numpy.random.SeedSequence or numpy.random.Generator
        The root of every random stream.

    Attributes
    ----------
    kernel : Kernel
        The kernel, replaced by its tuned copy when tuned, or the automatic mode's
        choice; with ``lower`` or ``upper``, a :class:`~telescopic.warps.Pullback` through a
        :class:`~telescopic.warps.BoxWarp`.
    initial : object
        The initial distribution, with ``rvs(random_state=generator)``: ``init``, restricted
        to the bounds with ``lower`` or ``upper``, or the one the automatic mode fitted once
        the kernel is tuned.
    gradient_check : telescopic.diagnostics.GradientCheck or None
        What the gradient check compared; ``None`` when it did not run.
    line_check : telescopic.diagnostics.LineCheck or None
        What the check of the gradient along lines found, from :meth:`plan` or from the
        first run that can hold the :math:`\max(10d, 40)` replicates that control variates
        need. A resumed run keeps that of the run it continues, and after a pass
        checks its own gradient along the same lines. ``None`` when it did not run.
    tuning : TuningReport or None
        The report of the tuning pilot, on the unbounded scale with ``lower`` or
        ``upper``; ``None`` before tuning or with nothing to tune.
    pilot : ndarray or None
        The meeting times of every lag-1 pilot pair run so far; ``None`` before the first.
    seed : numpy.random.SeedSequence
        The root seed.
    ndim : int
        The dimension of the target.
    """

    def __init__(
        self,
        log_prob: Callable[..., Any] | None,
        init: Any,
        *,
        args: tuple[Any, ...] = (),
        kwargs: Mapping[str, Any] | None = None,
        grad: Callable[..., Any] | Literal[False] | None = None,
        log_prob_and_grad: Callable[..., Any] | None = None,
        vectorize: bool = False,
        kernel: Kernel | str = "auto",
        lower: npt.ArrayLike | None = None,
        upper: npt.ArrayLike | None = None,
        names: Sequence[str] | None = None,
        pool: Any = None,
        n_workers: int | None = None,
        progress: bool = False,
        check_grad: bool = CHECK_GRAD,
        rng: Seed = None,
    ) -> None:
        self.pool, self.progress = check_pool(pool), flag("progress", progress)
        self.n_workers = check_workers(n_workers, self.pool)
        self._check_grad = flag("check_grad", check_grad)
        make = functools.partial(Target, log_prob, args=args, kwargs=kwargs, vectorize=vectorize)
        if grad is False and log_prob_and_grad is not None:
            raise ValueError("grad=False runs without a gradient, so leave out log_prob_and_grad")
        self.target = make(grad=grad or None, log_prob_and_grad=log_prob_and_grad)
        self.initial = as_initial(init)
        if isinstance(kernel, str) and kernel in KERNELS:
            kernel = KERNELS[kernel]()
        if not isinstance(kernel, Kernel):
            error = ValueError if isinstance(kernel, str) else TypeError
            known = ", ".join(map(repr, KERNELS))
            raise error(f"kernel must be a Kernel or one of {known}, not {kernel!r}")
        self.kernel = kernel
        self.seed = root_seed(rng)
        self._rng_given = rng is not None  # resume refuses an rng that disagrees
        # One draw from a throwaway generator gives the dimension, so that the kernel's and
        # the names are checked now rather than after tuning. Draws from two equal generators
        # show an init with random numbers of its own: every chunk of a pool would copy their
        # state, and repeat the starts of the others. One that picks among a few points can
        # repeat one draw by chance, hence several.
        first, *equal = (replicate_generator(self.seed, TARGET_CHECK, 1) for _ in range(3))
        self.ndim = len(draw(self.initial, first))
        points, again = (
            np.array([draw(self.initial, each, self.ndim) for _ in range(_target_check.POINTS)])
            for each in equal
        )
        differ = np.abs(again - points) > INIT_ROUNDING * np.abs(points).max(axis=0)
        if differ.any():
            row = int(np.argmax(differ.any(axis=1)))
            raise ValueError(
                f"init drew {points[row].tolist()} and {again[row].tolist()} from two "
                "generators in the same state: take every random number from the generator that "
                "init is given, as in init(rng) with rng.normal(). Otherwise the chunks of a pool "
                "repeat each other's starts, so the replicates are not independent, and no "
                "run can be repeated or resumed"
            )
        self.kernel.check_ndim(self.ndim)
        if lower is not None or upper is not None:
            warp = _box(lower, upper, self.ndim)
            self.kernel = _bounded(self.kernel, warp)
            self.initial = _inside(self.initial, warp, self.seed)
        # The source of the gradient, and why there is none, for the configuration.
        self._gradient = self.target._gradient, ""
        if grad is False:
            self._gradient = "", "grad=False"
        elif not self.target.has_grad:
            generator = replicate_generator(self.seed, TARGET_CHECK, 1)
            automatic, why = _autodiff.differentiated(
                self.target,
                lambda: draw(self.initial, generator, self.ndim),
                forked=forks(self.pool),
                show=self.progress,
            )
            self._gradient = "", why
            if automatic is not None:
                self._gradient = automatic.library, ""
                self.target = make(log_prob_and_grad=automatic)
        try:
            kernel.check_target(self.target)
        except ValueError as error:
            if self._gradient[1]:
                error.add_note(f"the sampler has no gradient, because {self._gradient[1]}")
            raise
        # The dimension comes from a draw, so a length error blames the initial distribution.
        draws = "the initial distribution draws points"
        self.names = None if names is None else parameter_names(names, self.ndim, draws)
        self.tuning: TuningReport | None = None
        self.pilot: FloatArray | None = None
        self._pilot_zero_density = 0  # pilot pairs started where the density is zero
        # The pilot's k when the settings were fixed, if a pilot had run (DECISIONS #259).
        self._k_rule: int | None = None
        # The target's log-density at a few points, against which a resumed run is checked.
        self._check_record: _target_check.TargetCheck | None = None
        self._settings: engine.Settings | None = None
        self._replicates: engine.Replicates | None = None
        # From its own stream, before any tuning, so that it changes no result.
        self.gradient_check: diagnostics.GradientCheck | None = None
        self.line_check: diagnostics.LineCheck | None = None
        self._choices: Choices | None = None  # fixed with the settings
        # Whether the check, or the lack of one, is that of a run whose gradient can be another.
        self._adopted = False
        self._declared = False  # whether a run has printed the configuration
        uses_grad = self.kernel.needs_grad or (_is_auto(self.kernel) and self.target.has_grad)
        if self._check_grad and uses_grad:
            self.gradient_check = check_gradient(
                cast(Callable[..., Any], log_prob),
                self.target._grad,
                self.initial,
                self.seed,
                args=self.target.args,
                kwargs=self.target.kwargs,
                vectorize=self.target.vectorize,
                log_prob_and_grad=self.target._log_prob_and_grad,
            )

    @property
    def settings(self) -> engine.Settings | None:
        """The settings of the runs, fixed by the first run, :meth:`plan` or :meth:`resume`.

        ``None`` until then.

        Returns
        -------
        telescopic.engine.Settings or None
        """
        return self._settings

    @property
    def configuration(self) -> Configuration | None:
        """What the runs use and who chose it, in words, once the settings are fixed.

        ``None`` until then. The entry ``estimates`` says what is known before a run: a
        log-density of ``-inf`` or a gradient that is not finite, met during the run, still
        makes the estimates plain. ``configuration`` of the result has the last word.

        Returns
        -------
        telescopic.Configuration or None
        """
        if self._settings is None:
            return None
        n = None if self._replicates is None else len(self._replicates.index)
        return self._configured(self._settings, n)

    def _configured(self, settings: engine.Settings, n: int | None) -> Configuration:
        # For runs that hold n replicates in all, where that is known.
        return _configuration(self, settings, n, _why_plain(self, _kept(settings, n)))

    # Spec section 8.1; seed and indices, section 6.1; interrupted results, section 6.5.
    def resume(self, result: Result) -> None:
        r"""Continue the run of a result: its replicates, seed, settings, tuning and pilot.

        The next call of :meth:`run` first runs the requested replicates that ``result``
        lacks, then new indices above the highest it requested, with its ``k``, ``m``,
        ``lag``, ``thin`` and ``max_iter``, and returns the result of all of them.

        The sampler must have been built with the target, the initial distribution and
        the kernel of that run. It raises where the log-density differs by more than a
        constant at the 8 points where the run recorded it, or the kernel's class differs. It
        warns where the difference is above 0.01 nats but no larger than rounding can be in
        values of that size. A Gibbs kernel's conditionals are not compared, nor is a
        file written before runs recorded these values: other ones go unnoticed and mix
        replicates of two runs. Where that run checked its gradient along lines and
        passed, the next :meth:`run` or :meth:`plan` checks this sampler's along the same lines,
        and the estimates are plain where it fails. Where that run held too few replicates
        for the check, the first :meth:`run` that reaches :math:`\max(10d, 40)` in all does
        it, and takes the Stein terms of the adopted replicates from this sampler's gradient.

        Pass ``result.kernel`` when it is a kernel. A loaded result holds only the kernel's
        description: pass the kernel as it was built, untuned, and ``resume`` tunes it again
        from the result's seed. The automatic mode chooses again from that seed, with the
        ``init`` of the run, and its fitted initial distribution replaces ``init``; or pass
        ``result.kernel`` and ``result.initial``. It warns when the kernel's tuning or
        description, or the automatic mode's initial distribution, differs from the result's,
        or the covariance of a given kernel does; everything is adopted before any warning.

        Parameters
        ----------
        result : Result
            The result to continue: returned by a run, loaded, or merged.
        """
        if not isinstance(result, Result):
            raise TypeError(f"result must be a telescopic.Result, not {type(result).__name__}")
        record = _io.record_of(result)
        self._check_adoption(record, result.ndim, "the result", "resume")
        _target_check.check(self.target, self.kernel, record.check, "the result")
        self._adopt(record, "the result")

    def _check_adoption(self, record: _io.Record, ndim: int, source: str, action: str) -> None:
        # Whether the sampler can adopt a result's or a plan's run, as resume describes,
        # before it changes anything; source names it in errors, and action what needs a
        # new sampler.
        for used, done in (
            ("run replicates", self._replicates is not None),
            ("fixed its settings", self._settings is not None),
            ("run pilot pairs", self.pilot is not None),
            ("tuned its kernel", self.tuning is not None),
        ):
            if done:
                raise ValueError(f"{action} needs a new sampler: this one has already {used}")
        if ndim != self.ndim:
            raise ValueError(
                f"{source} has dimension {ndim}, but the initial distribution "
                f"draws points of dimension {self.ndim}"
            )
        # Kernels are compared by their descriptions, which a loaded result holds and which
        # start with the class's name; a description without one (an object's default
        # repr) is not compared.
        ran = None if record.kernel is None else str(record.kernel)
        # The automatic mode's kernel is known once it is tuned, in _adopt, which compares it.
        if ran is not None and "(" in ran and not _is_auto(self.kernel):
            ran, mine = ran.split("(", 1)[0], str(self.kernel).split("(", 1)[0]
            if ran != mine:
                raise ValueError(
                    f"{source} was run with {ran}, but the sampler's kernel is {mine}"
                )
        replicates = record.replicates
        if self._rng_given and engine._seed_key(self.seed) != engine._seed_key(replicates.seed):
            raise ValueError(
                f"rng was given, but {source} has another seed; omit rng to resume it"
            )
        if self.names is not None and self.names != record.names:
            raise ValueError(f"names {self.names} differ from {source}'s {record.names}")
        if not self.kernel.is_tuned and record.tuning is None:
            raise ValueError(
                f"{source} holds no tuning report, so the sampler's kernel must have every "
                f"parameter set; pass the kernel {source} was run with"
            )

    def _adopt(self, record: _io.Record, source: str) -> None:
        # Adopts a checked result's or plan's seed, settings, replicates, tuning, pilot and
        # names, tuning an untuned kernel again; source names it in the warning.
        replicates = record.replicates
        seed, kernel, report = root_seed(replicates.seed), self.kernel, record.tuning
        initial, fitted = self.initial, False
        ran = None if record.kernel is None else str(record.kernel)
        if not kernel.is_tuned:
            # From the tuning namespace of the run's seed, as the run tuned it (spec
            # section 6.1). No tolerance: rounding can move a pilot's accept decision.
            with tuning(self.progress):
                kernel, report = kernel.tune(self.target, self.initial, seed)
            if report is not None and report.initial is not None:
                initial, fitted = report.initial, True
            # The automatic mode's choice is compared here, by the classes its description
            # names, so that a choice of another kind raises as another kernel does in resume.
            if _is_auto(self.kernel) and ran is not None and "(" in ran:
                classes = re.findall(r"\b[A-Z]\w*(?=\()", ran)
                if classes != re.findall(r"\b[A-Z]\w*(?=\()", str(kernel)):
                    raise ValueError(
                        f"{source} was run with {ran}, but the automatic mode chose {kernel}; "
                        'pass the kernel it was run with, such as kernel="rwmh" for a run '
                        "of the random walk"
                    )
        # Everything is adopted at once, before any warning, so that a tuning that raises,
        # or a warning made an error, leaves the sampler either as it was or resumed.
        self.seed, self.kernel, self.tuning, self.initial = seed, kernel, report, initial
        self.names, self.pilot = record.names, record.pilot
        self._k_rule, self._check_record = record.k_rule, record.check
        self.line_check, self._choices, self._adopted = record.lines, record.choices, True
        self._settings = replicates.settings
        self._replicates = replicates if len(replicates.index) else None
        differs = record.check is not None and (
            record.check.covariances != _target_check.covariances(kernel)
        )
        if report is not record.tuning:  # tuned again
            new, kept = cast(TuningReport, report), cast(TuningReport, record.tuning)
            _warn_tuning(new)
            differs |= not (
                np.array_equal(new.mean, kept.mean) and np.array_equal(new.cov, kept.cov)
            )
        if fitted and record.initial is not None:
            differs |= str(initial) != str(record.initial)
        elif report is record.tuning and report is not None and report.initial is not None:
            # An automatic run resumed with its kernel: its start is the fitted one.
            differs |= str(initial) != str(report.initial)
        if differs or (ran is not None and str(kernel) != ran):
            warn(
                f"the sampler's kernel differs from that of {source}: the target, the "
                "initial distribution or the kernel differ from the run's, or the kernel was "
                "tuned or chosen again on another machine, library version or number of "
                "BLAS threads; the run keeps the sampler's kernel and initial distribution",
                InputWarning,
            )

    # Spec section 5.3.
    def tune(self) -> TuningReport | None:
        """Tune the kernel's unset parameters on pilot chains, once, and freeze the kernel.

        Warns when the chains disagree, a sign of several modes or of chains that have not
        converged; chains that agree do not show that the target has one mode. Warns too
        of a start far wider than the target (A start far wider than the target, in
        :doc:`/reference/warnings`).

        Returns
        -------
        TuningReport or None
            ``None`` when the kernel had nothing to tune.
        """
        return self._tune(self.progress)

    def _tune(self, progress: bool) -> TuningReport | None:
        if not self.kernel.is_tuned:
            with tuning(progress):
                self.kernel, self.tuning = self.kernel.tune(self.target, self.initial, self.seed)
            if self.tuning is not None and self.tuning.initial is not None:
                self.initial = self.tuning.initial  # the automatic mode's start
            _warn_tuning(self.tuning)
        return self.tuning

    # Spec R-TUNE-2 and section 6.3.
    def meeting_times(
        self, n: int = PILOT_REPLICATES, *, max_iter: int = PILOT_MAX_ITER
    ) -> FloatArray:
        """Meeting times of ``n`` new pilot pairs with lag 1.

        Each call runs new pilot replicates, continuing their indices, and adds them to
        ``pilot``. The first tunes the kernel when it needs tuning, with the warnings of
        :meth:`tune`.

        Parameters
        ----------
        n : int
            Pilot pairs to add, at least 1.
        max_iter : int
            The cap, above 1; a pair still unmet there is censored.

        Returns
        -------
        ndarray, shape (n,)
            Meeting times, ``inf`` for a censored pair.
        """
        n = integer("n", n, minimum=1)
        # Before check_settings, which takes None for no cap: an uncapped pilot can run
        # forever where the coupling never meets (D-23).
        max_iter = integer("max_iter", max_iter)
        settings = engine.check_settings(PILOT_SETTINGS._replace(max_iter=max_iter))
        with opened(self.pool) as pool:
            return self._meeting_times(n, settings, pool, self.progress)

    def _meeting_times(
        self, n: int, settings: engine.Settings, pool: Any, progress: bool
    ) -> FloatArray:
        self._tune(progress)
        start = 0 if self.pilot is None else len(self.pilot)
        indices = np.arange(start, start + n)
        # A pilot keeps nothing of a run that an error stopped (spec section 6.5).
        replicates, error, _ = self._run(PILOT, indices, settings, pool, progress)
        if error is not None:
            try:
                raise error
            finally:
                del error  # the traceback keeps this frame
        replicates = cast(engine.Replicates, replicates)
        times = replicates.meeting_time
        self.pilot = times if self.pilot is None else np.concatenate([self.pilot, times])
        self._pilot_zero_density += len(replicates.zero_density)
        return times

    # Spec sections 6.7 and 8.1.
    def plan(
        self,
        n_replicates: int | None = None,
        *,
        k: int | str = "auto",
        m: int | str = "auto",
        lag: int | str = "auto",
        thin: int | None = None,
        max_iter: int | None = None,
        keep: int | None = None,
        checkpoint: str | os.PathLike[str] | None = None,
        progress: bool | None = None,
    ) -> engine.Settings:
        """Fix the settings of the runs without running replicates, and write them as a plan.

        As the first :meth:`run` would, it tunes the kernel and, for an automatic ``k``,
        completes the pilot to 100 pairs; the runs then keep these settings. With
        ``checkpoint``, it writes them as the plan of that directory, which the tasks of
        a cluster job adopt. A sampler whose settings are fixed returns them.

        Parameters
        ----------
        n_replicates : int, optional
            With ``checkpoint``: the replicates the run will hold, the indices 0 to
            ``n_replicates - 1``, so that the result loaded from the directory is
            ``interrupted`` until all of them have finished, even those of a task that
            never started. A checkpoint that already holds a plan of another total raises.
        k, m, lag, thin, max_iter, keep
            As for :meth:`run`.
        checkpoint : str or path-like, optional
            As for :meth:`run`.
        progress : bool, optional
            Show the progress of the tuning and the pilot; ``None`` takes the sampler's
            setting.

        Returns
        -------
        telescopic.engine.Settings
        """
        planned = np.zeros(0, dtype=np.int64)
        if n_replicates is not None:
            planned = np.arange(integer("n_replicates", n_replicates, minimum=1))
        given = self._check(k, m, lag, thin, max_iter, keep)
        directory = _directory(checkpoint)
        if directory is None and n_replicates is not None:
            raise ValueError(
                "n_replicates is the total a checkpoint's plan holds: give checkpoint"
            )
        show = self.progress if progress is None else flag("progress", progress)
        with opened(self.pool) as pool:
            settings, _, _ = self._fix(given, directory, pool, show, planned=planned)
        self._settings = settings
        return settings

    # Spec R-TUNE-2 and D-21, sections 3.3, 6.5 and 7.4, R-EST-5.
    def run(
        self,
        n_replicates: int,
        *,
        k: int | str = "auto",
        m: int | str = "auto",
        lag: int | str = "auto",
        thin: int | None = None,
        max_iter: int | None = None,
        keep: int | None = None,
        start: int | None = None,
        checkpoint: str | os.PathLike[str] | None = None,
        progress: bool | None = None,
    ) -> Result:
        """Run ``n_replicates`` more replicates and return the result of all of them so far.

        The first call tunes the kernel, completes the pilot to 100 pairs for an automatic
        ``k``, and fixes the settings of the later calls. The result warns about the
        conditions listed under Warnings, in :doc:`/reference/warnings`.

        The first Ctrl-C during the replicates lets those in progress finish and returns a
        result flagged ``interrupted``; the next call runs the missing replicates first. A
        second Ctrl-C raises ``KeyboardInterrupt`` at once, without a result.

        An error during the replicates, such as one of the log-density, is raised again
        once the sampler keeps the replicates finished before it, with its attribute
        ``telescopic_result`` set to the result of all of them so far (``None`` if none
        finished) and a note; the next call runs the missing replicates first. An error
        in tuning or in the pilot is raised as it is.

        Before its first replicate, the first call evaluates the log-density in this
        process at 8 draws of the initial distribution, from a stream of their own, against
        which a checkpoint and :meth:`resume` check the log-density of a later sampler, and
        at 12 points on a short line, which measure its rounding. The result's
        ``n_log_prob`` does not count them.

        Parameters
        ----------
        n_replicates : int
            The number of replicates to add, at least 1.
        k, m, lag : int or "auto"
            ``"auto"`` derives a value on the first call: the pilot's quantile for ``k``,
            then ``lag = max(1, k)`` and ``m = 10 k``. A value given
            explicitly is kept. On later calls ``"auto"`` keeps the first call's value.
        thin : int, optional
            Average every ``thin``-th state from ``k``: 1 on the first
            call, and the first call's value on later ones.
        max_iter : int, optional
            Censor pairs still unmet at this time, which stop there and stay in the
            estimates with what they recorded. ``None`` runs every pair until it meets on
            the first call, and keeps the first call's cap on later ones.
        keep : int, optional
            Store the signed measures and distances of the replicates of index below
            ``keep`` only, and the moments of every replicate, from which the mean, the
            variances and the covariance (up to 100 dimensions) come; the quantiles,
            histograms and :meth:`~telescopic.Result.estimate` come from the kept
            replicates. ``None`` stores every replicate's signed measure on the first
            call, and keeps the first call's setting on later ones.
        start : int, optional
            Run the replicates of indices ``start`` to ``start + n_replicates - 1``, none
            of which this sampler may have requested before, as one task of a run split
            into ranges of indices. ``None`` runs first the requested replicates that
            have not run, then indices above the highest requested so far.
        checkpoint : str or path-like, optional
            A directory, made if missing, to which the run writes its replicates as they
            finish: every 256 in this process, each chunk on a pool. A sampler without
            settings adopts the plan the directory holds, as :meth:`resume` adopts a
            result, without a pilot, and settings given must be the plan's; a sampler
            with settings must have the plan's seed and settings. A log-density that
            differs from the plan's raises, as in :meth:`resume`. Without a plan, the
            sampler's is written there once its tuning and pilot have finished, except
            with ``start``, which needs the plan of :meth:`plan`. A plan written by
            another version of telescopic warns. Replicates of this call's indices that
            the directory holds are read from it, not run again, so the same call
            completes a run that a killed process left unfinished;
            :meth:`Result.load <telescopic.Result.load>` of the directory returns the
            result of every replicate it holds.
        progress : bool, optional
            Show the progress of the run and of the tuning and the pilot it runs;
            ``None`` takes the sampler's setting.

        Returns
        -------
        Result
            Unbiased for an ``n_replicates`` fixed in advance and no ``max_iter``, under the
            conditions of :doc:`/theory`. A cap that leaves pairs unmet gives it the bias
            of one chain after about ``max_iter - lag`` steps, and warns. A Ctrl-C
            interrupts the run, which leaves it consistent and flagged ``interrupted``;
            extending a run after looking at it keeps consistency, not exact unbiasedness.

        Examples
        --------
        A second call runs 25 more replicates and returns the result of all 50:

        >>> from telescopic import CoupledSampler, examples
        >>> example = examples.gaussian(2)
        >>> sampler = CoupledSampler(
        ...     example.log_prob, example.initial, vectorize=True, rng=0
        ... )
        >>> sampler.run(25).n_replicates, sampler.run(25).n_replicates
        (25, 50)
        """
        n_replicates = integer("n_replicates", n_replicates, minimum=1)
        given = self._check(k, m, lag, thin, max_iter, keep)
        directory = _directory(checkpoint)
        if start is not None:
            start = integer("start", start, "None or an integer >= 0", minimum=0)
        show = self.progress if progress is None else flag("progress", progress)
        interrupt = Interrupt()
        with ExitStack() as catching:
            # Worker processes start before tuning, which runs here meanwhile, and serve
            # the pilot and the run (DECISIONS #23).
            with opened(self.pool) as pool:
                settings, indices, plan = self._fix(
                    given, directory, pool, show, n_replicates, start
                )
                done = 0 if self._replicates is None else len(self._replicates.index)
                self._check_memory(settings, done + n_replicates)
                if show and not self._declared:
                    self._declared = True
                    print(self._configured(settings, done + n_replicates), file=sys.stderr)
                indices = cast(IntArray, indices)
                parts: list[_io.Record] = []
                sink = None
                if directory is not None:
                    parts = _io.stored(directory, cast(_io.Record, plan), indices)
                    failed = [part.lines for part in parts if part.lines is not None]
                    self.line_check = join_checks([self.line_check, *failed])
                    sink = functools.partial(self._write_part, directory)
                running, stored = indices, [part.replicates for part in parts]
                if stored:
                    held = np.concatenate([part.index for part in stored])
                    running = np.setdiff1d(indices, held)
                # From the start of the replicates until the result returns, the first
                # Ctrl-C lets the run finish (spec section 6.5): after the replicates,
                # while the workers stop and the result is built, it would lose them.
                catching.enter_context(interrupt.catching())
                part, error, others = engine._Outcome(None, None)
                if len(running):
                    part, error, others = self._run(
                        MAIN, running, settings, pool, show, interrupt, sink
                    )
            # The finished replicates are kept before anything can raise, so that an error,
            # or a warning made one, leaves them in the sampler (spec section 6.5).
            # With a checkpoint, its replicates of this call join them in the one merge.
            records = [*stored, *([] if part is None else [part])]
            if any(len(record.index) for record in records):
                before = 0 if self._replicates is None else len(self._replicates.index)
                if self._replicates is not None:
                    records.insert(0, self._replicates)
                merged = records[0] if len(records) == 1 else engine.merge(records)
                if part is None:  # the call's indices, of which none ran or was recorded
                    merged = replace(merged, requested=np.union1d(merged.requested, indices))
                if stored:
                    # An earlier process may have stopped while it ran the indices that the
                    # checkpoint lacked, of which an error or Ctrl-C can leave some again.
                    left = np.setdiff1d(running, merged.index)
                    merged = replace(merged, abandoned=np.union1d(merged.abandoned, left))
                self._replicates, self._settings = merged, settings
                if error is not None:
                    abandoned = np.zeros(0, dtype=np.int64) if part is None else part.abandoned
                    finished = len(merged.index) - before
                    note = self._stopped(finished, abandoned, len(indices), others)
                    engine._attach(error, "telescopic_result", self._result(), note)
            elif error is not None:
                # The engine's note when it recorded nothing, else none had finished.
                engine._attach(
                    error, "telescopic_result", None, None if part is None else engine._NONE
                )
            if error is not None:
                try:
                    raise error
                finally:
                    del error  # the traceback keeps this frame
            result = self._result()
            for issue in diagnostics.issues(result):
                if issue.kind not in _LIVE:
                    warn(issue.message, ConvergenceWarning)
        return result

    def _result(self) -> Result:
        result = Result(
            cast(engine.Replicates, self._replicates),
            names=self.names,
            kernel=self.kernel,
            initial=self.initial,
            tuning=self.tuning,
            pilot=self.pilot,
        )
        result._k_rule = self._k_rule
        result._target, result._check = self.target, self._check_record
        result.line_check, result._choices = self.line_check, self._choices
        return result

    def _fix(
        self,
        given: dict[str, int],
        directory: Path | None,
        pool: Any,
        progress: bool,
        n: int | None = None,
        start: int | None = None,
        planned: IntArray | None = None,
    ) -> tuple[engine.Settings, IntArray | None, _io.Record | None]:
        # The settings of a run, the indices of a call of n replicates, and a checkpoint's
        # plan (spec section 6.7). Without settings, the sampler adopts the directory's
        # plan, and writes its call's request before tuning; otherwise its settings are
        # its own or the first run's, which a directory without a plan gets as its plan,
        # made with the planned indices. A plan fixes the sampler's settings.
        plan = None if directory is None else _io.read_plan(directory)
        indices = None
        adopts = plan is not None and self._settings is None
        if plan is not None:
            if plan.version != _io.version():
                warn(
                    f"the plan of checkpoint {directory} was written by telescopic "
                    f"{plan.version}, and this is {_io.version()}: replicates of other "
                    "versions can differ, so the run need not repeat bit for bit",
                    InputWarning,
                )
            _check_planned(plan, planned, directory)
            if adopts:
                # Every check before the request, and the request before the tuning.
                source = f"the plan of checkpoint {directory}"
                self._compare(given, plan.replicates.settings, directory)
                self._check_adoption(plan, plan.replicates.atoms.shape[1], source, "adopting it")
                if n is not None:
                    indices = self._next_indices(n, start)
                changed = None
                try:
                    changed = _target_check.difference(
                        self.target, self.kernel, plan.check, source
                    )
                finally:  # a log-density that raises there leaves the request too
                    if indices is not None and not changed:
                        _io.write_request(cast(Path, directory), plan, indices)
                if changed:
                    raise ValueError(changed)
                self._adopt(plan, source)
        elif directory is not None and start is not None:
            raise ValueError(
                f"checkpoint {directory} holds no plan: a run with start runs a range of "
                "the plan that CoupledSampler.plan writes there first"
            )
        elif directory is not None:
            _io.check_links(directory)  # before the tuning and the pilot
        fixed = self.settings
        settings = fixed or self._configure(given, pool, progress)
        if self._check_record is None:
            self._check_record = _target_check.record(
                self.target, self.initial, self.ndim, self.seed, self.kernel
            )
            self.target._compare_with(self._check_record.points, self._check_record.log_prob)
        elif self.target._reference is None:
            # An adopted record's values can differ from the target's by a constant.
            points = self._check_record.points
            self.target._compare_with(
                points, _target_check.values(self.target, self.kernel, points)
            )
        if fixed is None:
            fitted = self.tuning is not None and self.tuning.initial is not None
            checked = self.gradient_check
            self._choices = Choices(
                *self._gradient,
                self._check_grad,
                None if checked is None else (len(checked.gap), checked.n_failed),
                (*given, *([] if fitted else ["init"])),
                f"telescopic {_io.version()}, NumPy {np.__version__}",
            )
        # Before the replicates of this call, which then have no say in it. The total is not
        # known for a plan, a range of indices or a checkpoint, which other calls can extend.
        total = None
        if n is not None and start is None and directory is None:
            total = n + (0 if self._replicates is None else len(self._replicates.index))
        self._settle_lines(settings, pool, total, progress)
        if directory is not None:
            if plan is None:
                nothing = engine._empty(
                    self.seed,
                    settings,
                    self.ndim,
                    np.zeros(0, dtype=np.int64) if planned is None else planned,
                )
                mine = self._record(nothing)._replace(
                    tuning=self.tuning,
                    pilot=self.pilot,
                    check=self._check_record,
                    lines=self.line_check,
                    choices=self._choices,
                )
                plan = _io.write_plan(directory, mine)
                _check_planned(plan, planned, directory)
            planned_run = plan.replicates
            if planned_run.settings != settings or engine._seed_key(
                planned_run.seed
            ) != engine._seed_key(self.seed):
                raise ValueError(
                    f"checkpoint {directory} holds the plan of another run: its seed or its "
                    f"settings, {planned_run.settings}, differ from this sampler's, {settings}"
                )
            if not adopts:  # else checked before the adoption
                _target_check.check(
                    self.target, self.kernel, plan.check, f"the plan of checkpoint {directory}"
                )
            self._settings = settings
        if n is not None and indices is None:
            indices = self._next_indices(n, start)
            if directory is not None:
                _io.write_request(directory, cast(_io.Record, plan), indices)
        return settings, indices, plan

    def _line_ends(self, settings: engine.Settings, pool: Any) -> FloatArray:
        # The ends of the lines of the line check, (n, 2, d): the states at step k and at
        # STATES - 1 later steps of chains run alone, as long as their lag, from the initial
        # distribution, on streams of their own. Each line joins chains of its own.
        gap = -(-settings.k // SPACING) or 1
        last = settings.k + (STATES - 1) * gap
        job = functools.partial(
            engine._run,
            self.target,
            self.kernel,
            self.initial,
            rng=namespace_seed(self.seed, LINE_CHECK),
            **engine.Settings(settings.k, last, last + 1, gap, last + 2)._asdict(),
        )
        chains, error, _ = execute(
            job, np.arange(CHAINS), pool, lambda status: False, self.n_workers
        )
        if error is not None:
            error.add_note(
                f"raised in {CHAINS} chains run before the replicates for the check of the "
                "gradient along lines; check_grad=False turns it off"
            )
            try:
                raise error
            finally:
                del error  # the traceback keeps this frame
        chains = cast(engine.Replicates, chains)
        states = chains.atoms[chains.time <= last].reshape(CHAINS, STATES, self.ndim)
        pairs = np.stack(np.split(states, 2), axis=2)  # (CHAINS / 2, STATES, 2, d)
        # The first lines, which can decide alone, are of different chains.
        return pairs.swapaxes(0, 1).reshape(-1, 2, self.ndim)

    def _settle_lines(
        self, settings: engine.Settings, pool: Any, total: int | None, progress: bool
    ) -> None:
        # The line check, once the run can hold the replicates that control variates need;
        # total is None where that is not known. An error in it leaves it to the next call.
        lines, mine = self.line_check, self._check_grad and self.target.has_grad
        if lines is None:
            kept = _kept(settings, total)
            due = mine and self._choices is not None and self._choices.checks_lines
            due &= kept is None or kept >= _enough(self.ndim)
        else:
            # The gradient can be another than the one that the adopted run checked.
            due = self._adopted and not lines.reason and self.target.has_grad
        if not due:
            return
        if progress and mine:
            print("telescopic: checking the gradient along lines", file=sys.stderr)
        if lines is None:
            lines = self._check_lines(self._line_ends(settings, pool))
            if self._adopted and not lines.reason:
                self._renew_stein_terms()
            self.line_check = lines
        else:
            again = self._check_lines(lines.ends) if mine else None
            self.line_check = join_checks([again, lines])
        self._adopted = False

    def _renew_stein_terms(self) -> None:
        # The Stein terms that an adopted run's kernel kept hold its own gradient, which
        # nothing checked: they are summed again from this sampler's, which passed.
        held = self._replicates
        if held is None or not held.stein.shape[1]:
            return
        result, stein = self._result(), held.stein.copy()
        kept = np.searchsorted(result.index, result._kept_index)
        stein[kept] = _stein_terms(result, self.target)
        self._replicates = replace(held, stein=stein)

    def _check_lines(self, ends: FloatArray) -> diagnostics.LineCheck:
        rounding = cast(_target_check.TargetCheck, self._check_record).rounding or 0.0
        return check_lines(self.target, self.kernel, ends, rounding)

    def _write_part(self, directory: Path, part: engine.Replicates) -> None:
        # The sink of a checkpointed run.
        _io.write_record(directory, self._record(part))

    def _record(self, replicates: engine.Replicates) -> _io.Record:
        # A record of the sampler's replicates, with the digest of its tuning report and
        # without the report and the pilot.
        return _io.Record(
            replicates,
            self.names,
            self.kernel,
            self.initial,
            None,
            None,
            self._k_rule,
            _io.version(),
            _io.digest(self.tuning, self.kernel),
            lines=self.line_check if self.line_check and self.line_check.reason else None,
        )

    def _stopped(self, finished: int, abandoned: IntArray, n: int, others: int) -> str:
        # The note on an error that stopped a run of n replicates, of which finished
        # finished and abandoned were abandoned, once the sampler keeps them.
        replicates = cast(engine.Replicates, self._replicates)
        missing = len(np.setdiff1d(replicates.requested, replicates.index))
        lines = [f"{engine._STOPPED} the run with {finished:,} of its {n:,} replicates finished"]
        if len(abandoned):
            lines[0] += (
                f"; the {len(abandoned):,} that were, or may have been, in progress (indices "
                f"{abandoned[0]:,} to {abandoned[-1]:,}) were abandoned"
            )
        lines.append(
            "The sampler keeps the finished replicates, and its next run starts with the "
            f"{missing:,} missing ones; error.telescopic_result holds the result of all its "
            "replicates so far, which CoupledSampler.resume continues in a new sampler. An "
            "error that recurs at a replicate will recur there."
        )
        if len(abandoned):
            lines.append(
                "Leaving abandoned replicates out would bias the estimates, since the "
                "replicates still running when an error comes tend to be those with long "
                "meeting times."
            )
        if others:
            lines.append(f"Errors stopped {others:,} other chunks of the run too.")
        return f"{lines[0]}. {' '.join(lines[1:])}"

    def _next_indices(self, n: int, start: int | None = None) -> IntArray:
        # The given range, which must be new to the sampler (spec section 8.1), or the
        # requested replicates that an interrupted run never started first, then new
        # indices, so that a run completes an interrupted one (spec section 6.5).
        requested = None if self._replicates is None else self._replicates.requested
        if start is not None:
            if requested is not None:
                overlap = requested[(requested >= start) & (requested < start + n)]
                if len(overlap):
                    raise ValueError(
                        f"start={start} runs the indices {start} to {start + n - 1}, of "
                        f"which {len(overlap)} were requested before, the first "
                        f"{overlap[0]}; each replicate runs once, so choose a range this "
                        "sampler has not run"
                    )
            return np.arange(start, start + n)
        if requested is None:
            return np.arange(n)
        replicates = cast(engine.Replicates, self._replicates)
        missing = np.setdiff1d(requested, replicates.index, assume_unique=True)
        top = int(requested[-1]) + 1
        return np.concatenate([missing, np.arange(top, top + n)])[:n]

    def _run(
        self,
        namespace: int,
        indices: IntArray,
        settings: engine.Settings,
        pool: Any,
        progress: bool,
        interrupt: Interrupt | None = None,
        sink: Callable[[engine.Replicates], None] | None = None,
    ) -> engine._Outcome:
        # The engine on the given replicates, here or on the opened pool, and the error
        # that stopped it, if any. A main run stores its measures and stops on Ctrl-C,
        # through interrupt (spec section 6.5); a pilot run does neither.
        main = namespace == MAIN
        job = functools.partial(
            engine._run,
            self.target,
            self.kernel,
            self.initial,
            rng=self.seed if main else namespace_seed(self.seed, namespace),
            **settings._asdict(),
        )
        kind = "replicate" if main else "pilot pair"
        remedy = diagnostics._support_remedy(self.tuning, self.kernel)
        outside = _ZeroDensityStarts(kind, remedy)
        slow = _SlowPairs(settings.lag, settings.m, kind, remedy, interrupt)
        zeroed = _ZeroedGradients(self.target, kind)
        bar = Progress(len(indices), f"{kind}s") if progress else None

        def monitor(status: engine.Status) -> bool:
            if bar is not None:
                bar.update(status.finished)
            outside(status)
            slow(status)
            zeroed()
            return interrupt is not None and interrupt.stopping

        try:
            replicates, error, others = execute(job, indices, pool, monitor, self.n_workers, sink)
        finally:
            if bar is not None:
                bar.close()
        if replicates is not None:
            error = error or _checked(replicates, outside, slow, zeroed)
        return engine._Outcome(replicates, error, others)

    def _check(
        self,
        k: int | str,
        m: int | str,
        lag: int | str,
        thin: int | None,
        max_iter: int | None,
        keep: int | None,
    ) -> dict[str, int]:
        # The settings given, those not "auto" or None, as integers, checked before any
        # tuning or worker starts: with an automatic k, at k = 0, whose bounds hold for
        # every k. Later runs keep the first run's settings, keep among them (D-21,
        # DECISIONS #4, #8 and #242).
        given = {}
        for name, value, default in (
            ("k", k, "auto"),
            ("m", m, "auto"),
            ("lag", lag, "auto"),
            ("thin", thin, None),
            ("max_iter", max_iter, None),
        ):
            # The type first: == compares an array elementwise.
            if not (isinstance(value, type(default)) and value == default):
                given[name] = integer(name, value, f"an integer or {default!r}")
        if keep is not None:
            given["keep"] = integer("keep", keep, "None or an integer >= 0", minimum=0)
        if self.settings is not None:
            self._compare(given, self.settings)
        else:
            _settings({"k": 0} | given)
        return given

    def _compare(
        self, given: dict[str, int], settings: engine.Settings, checkpoint: Path | None = None
    ) -> None:
        # The settings given must be the sampler's, or those of a checkpoint's plan.
        for name, value in given.items():
            kept = getattr(settings, name)
            if value != kept and checkpoint is not None:
                raise ValueError(
                    f"{name} is {kept} in the plan of checkpoint {checkpoint}, which fixes "
                    f"the settings of its runs: omit {name}, or use another checkpoint for "
                    f"{name}={value}"
                )
            if value != kept:
                raise ValueError(
                    f"{name} was {kept} in the earlier runs; a sampler keeps its "
                    f"settings, so start a new one for {name}={value}"
                )

    def _configure(self, given: dict[str, int], pool: Any, progress: bool) -> engine.Settings:
        # The first run's settings, which tune the kernel and, for an automatic k, complete
        # the pilot to 100 pairs: meeting_times can leave fewer.
        self._tune(progress)
        self._k_rule = None
        if "k" not in given:
            done = 0 if self.pilot is None else len(self.pilot)
            if done < PILOT_REPLICATES:
                self._meeting_times(PILOT_REPLICATES - done, PILOT_SETTINGS, pool, progress)
            given = given | {"k": self._choose_k(cast(FloatArray, self.pilot))}
            self._k_rule = given["k"]
        elif self.pilot is not None:
            # The rule's k for the pilot that has run, which decides whether the warning
            # about a wide start is listed; none where the rule cannot choose one.
            try:
                self._k_rule = choose_k(self.pilot)
            except ValueError:
                self._k_rule = None
        return _settings(given)

    def _choose_k(self, pilot: FloatArray) -> int:
        # choose_k's advice of a wider initial distribution makes zero-density starts,
        # from which a pair may never meet, more frequent.
        try:
            return choose_k(pilot)
        except ValueError as error:
            if not self._pilot_zero_density:
                # self.tuning is None when the kernel came with every parameter.
                if self.kernel.needs_grad and self.tuning is not None:
                    error.add_note(
                        "with MALA or HMC, an automatic step size can fail to couple: try a "
                        "step_size checked on pilot pairs, or, for HMC with jitter=0 and a "
                        "given n_steps or cov, the default jitter (When the automatic step "
                        "fails, in the guide 'Check and set a step size')"
                    )
                raise
            raise ValueError(
                "k cannot be chosen: too many pilot pairs never met within their cap, and "
                f"{self._pilot_zero_density} of the {len(pilot)} started where the target "
                "density is zero, from which a pair may never meet; "
                f"{diagnostics._support_remedy(self.tuning, self.kernel)}"
                ", or give k, lag and m explicitly"
            ) from error

    def _check_memory(self, settings: engine.Settings, n_replicates: int) -> None:
        # Spec R-EXEC-7: estimate the atoms and distances to store before running, and warn
        # when a run and its first estimates, which peak at about three times that, would
        # pass 1 GB. The pilot's meeting times stand in for those of the run, their tau - 1
        # for its tau - L; without a pilot, the run's pairs count as meeting at once. With
        # keep, only the kept replicates store atoms, and the peak adds the moments of every
        # replicate, 8 (p + d) bytes each, and their Stein terms, 16 d each with gradients,
        # the lanes' sums in each engine (one per worker of an integer pool) and the block
        # temporary, at most 1 MiB.
        coupled = np.zeros(1)
        if self.pilot is not None and np.isfinite(self.pilot).any():
            coupled = self.pilot[np.isfinite(self.pilot)] - 1
        keep = n_replicates if settings.keep is None else min(settings.keep, n_replicates)
        # The Stein terms of every replicate, with the atoms or, with keep, the moments.
        grad = self.kernel.needs_grad
        each = engine.stored_bytes(
            settings._replace(keep=None), self.ndim, coupled, grad and settings.keep is None
        )
        stored = keep * each / len(coupled)
        peak = PEAK_PER_STORED * stored
        stored_what = "atoms and distances"
        if settings.keep is not None:
            engines = self.pool if isinstance(self.pool, int) else 1
            moments = engine.stored_bytes(
                settings._replace(keep=0), self.ndim, np.zeros(n_replicates), grad
            )
            stored += moments
            peak += moments + engines * engine.LANES * engine._lane_bytes(self.ndim) + 2**20
            stored_what = "atoms, distances and moments"
        if peak > 1e9:
            # In one or two dimensions the peak can reach twice the factor's figure.
            upto = f" to {2 * peak / 1e9:.1f}" if self.ndim <= 2 else ""
            warn(
                f"the run will store about {stored / 1e9:.1f} GB of {stored_what}, and with "
                f"its first estimates take about {peak / 1e9:.1f}{upto} GB; pass thin= or "
                "keep= to store fewer atoms, or run fewer replicates",
                InputWarning,
            )


# Spec R-API-1 and section 7.4.
def sample(
    log_prob: Callable[..., Any] | None,
    init: Any,
    n_replicates: int = 100,
    *,
    args: tuple[Any, ...] = (),
    kwargs: Mapping[str, Any] | None = None,
    grad: Callable[..., Any] | Literal[False] | None = None,
    log_prob_and_grad: Callable[..., Any] | None = None,
    vectorize: bool = False,
    kernel: Kernel | str = "auto",
    lower: npt.ArrayLike | None = None,
    upper: npt.ArrayLike | None = None,
    k: int | str = "auto",
    m: int | str = "auto",
    lag: int | str = "auto",
    thin: int | None = None,
    max_iter: int | None = None,
    keep: int | None = None,
    start: int | None = None,
    checkpoint: str | os.PathLike[str] | None = None,
    names: Sequence[str] | None = None,
    pool: Any = None,
    n_workers: int | None = None,
    progress: bool = False,
    check_grad: bool = CHECK_GRAD,
    rng: Seed = None,
) -> Result:
    r"""Unbiased estimates of expectations under a target, in one call.

    ``sample(log_prob, init, n, ...)`` is ``CoupledSampler(log_prob, init, ...).run(n,
    ...)``: it tunes the kernel's unset parameters, chooses ``k`` from 100 lag-1 pilot
    pairs when it is ``"auto"``, and runs ``n_replicates`` replicates of coupled chains.

    Parameters
    ----------
    log_prob : callable or None
        :math:`\log\pi` up to a constant, ``log_prob(x, *args, **kwargs)``, for ``x`` of
        shape ``(d,)``, or ``(n, d)`` with ``vectorize=True``; ``None`` for a Gibbs kernel.
    init
        The initial distribution :math:`\pi_0`: an object with ``rvs(random_state=rng)``,
        a callable ``init(rng)`` or an array of points of shape ``(n, d)``.
    n_replicates : int
        The number :math:`R` of replicates, at least 2.
    args : tuple or list
        Extra positional arguments of ``log_prob``, ``grad`` and
        ``log_prob_and_grad``, such as ``(data,)``.
    kwargs : mapping, optional
        Extra keyword arguments of these functions.
    grad : callable, optional
        :math:`\nabla\log\pi` with the signature of ``log_prob``. Without it and
        ``log_prob_and_grad``, a ``log_prob`` that returns a JAX or torch array is
        differentiated by that library. ``False`` runs without a gradient. See
        :class:`CoupledSampler`.
    log_prob_and_grad : callable, optional
        In place of ``grad``: the pair :math:`(\log\pi, \nabla\log\pi)` from one call;
        see :class:`CoupledSampler`.
    vectorize : bool
        Whether ``log_prob``, ``grad`` and ``log_prob_and_grad`` take a batch of points.
        The kernels then also compute their matrix products for a batch of chains at
        once, with BLAS, so a run repeats bitwise only with the same seed and settings,
        ``pool`` and ``n_workers``, type of CPU, BLAS build and number of BLAS threads.
        Otherwise a replicate can differ by rounding, which can move its meeting time and
        its whole output, and the estimates agree within their error bars
        (Reproducibility, in :doc:`/guide/parallel`).
    kernel : Kernel or str
        A kernel, or one of ``"auto"`` (the automatic mode), ``"rwmh"``, ``"mala"``,
        ``"hmc"`` and ``"independence"``, as for :class:`CoupledSampler`.
    lower, upper : float or array_like of shape (d,), optional
        Bounds of the support, ``-inf`` or ``inf`` for none; given either, the kernel
        runs on the unbounded scale of a :class:`~telescopic.warps.BoxWarp`. See
        :class:`CoupledSampler`.
    k, m, lag : int or "auto"
        ``"auto"`` chooses ``k`` from the pilot's meeting times, then ``lag = max(1, k)``
        and ``m = 10 k``. A value given explicitly is kept.
    thin : int, optional
        Average every ``thin``-th state from ``k``; ``None`` averages every state.
    max_iter : int, optional
        Censor pairs still unmet at this time, which stop there and stay in the estimates
        with what they recorded; ``None`` runs every pair until it meets.
    keep : int, optional
        Store the signed measures of the replicates of index below ``keep`` only, and the
        moments of every replicate; see :meth:`CoupledSampler.run`. ``None`` stores every
        replicate's signed measure.
    start : int, optional
        Run the replicates of indices ``start`` to ``start + n_replicates - 1``, as a task
        of a run split into ranges; with a ``checkpoint``, its plan must exist. See
        :meth:`CoupledSampler.run`.
    checkpoint : str or path-like, optional
        A directory to which the run writes its plan and its replicates as they finish, so
        that the same call, with the same ``rng``, completes a run whose process was
        killed; see :meth:`CoupledSampler.run`.
    names : sequence of str, optional
        Parameter names for summaries.
    pool : None, int, executor or pool
        Where the pilot pairs and the replicates run: ``None`` in this process; an
        integer, that many worker processes; or an object with ``submit``, such as a
        :class:`concurrent.futures.Executor`, or with ``map``, such as an emcee or
        schwimmbad pool. See :class:`CoupledSampler` for how a pool runs them.
    n_workers : int, optional
        The number of workers of an executor or a pool, which sets how many chunks it
        gets; ``None`` reads the pool's size, or else counts the CPUs this process may
        use. See :class:`CoupledSampler`.
    progress : bool
        Show the progress of the pilot and of the run: a tqdm bar when tqdm is installed,
        lines on stderr otherwise.
    check_grad : bool
        Compare the gradient with differences of the log-density before tuning, if the
        kernel evaluates a gradient, and warn where they disagree; and before the first
        replicate, to decide whether the estimates take control variates by default. See
        :class:`CoupledSampler`.
    rng : None, int, numpy.random.SeedSequence or numpy.random.Generator
        The root of every random stream.

    Returns
    -------
    Result
        Its estimates are unbiased without ``max_iter``, under the conditions of
        :doc:`/theory`. A cap that leaves pairs unmet gives them the bias of one chain
        after about ``max_iter - lag`` steps, and warns. A Ctrl-C
        interrupts the run, which leaves them consistent and flags the result
        ``interrupted``. It warns about the conditions listed under Warnings, in
        :doc:`/reference/warnings`. An error during the replicates is raised with the result of those finished before it as its attribute
        ``telescopic_result``, which :meth:`CoupledSampler.resume` continues.

    Examples
    --------
    One call runs 50 replicates on a correlated Gaussian in two dimensions and estimates
    the mean of each coordinate:

    >>> from telescopic import examples, sample
    >>> example = examples.gaussian(2)
    >>> result = sample(
    ...     example.log_prob, example.initial,
    ...     n_replicates=50, vectorize=True, rng=0,
    ... )
    >>> result.n_replicates, result.mean().value.shape
    (50, (2,))
    """
    # Checked before tuning: the estimates and the summary need 2 replicates.
    integer("n_replicates", n_replicates, minimum=2)
    sampler = CoupledSampler(
        log_prob,
        init,
        args=args,
        kwargs=kwargs,
        grad=grad,
        log_prob_and_grad=log_prob_and_grad,
        vectorize=vectorize,
        kernel=kernel,
        lower=lower,
        upper=upper,
        names=names,
        pool=pool,
        n_workers=n_workers,
        progress=progress,
        check_grad=check_grad,
        rng=rng,
    )
    return sampler.run(
        n_replicates,
        k=k,
        m=m,
        lag=lag,
        thin=thin,
        max_iter=max_iter,
        keep=keep,
        start=start,
        checkpoint=checkpoint,
    )


def _checked(
    replicates: engine.Replicates,
    outside: _ZeroDensityStarts,
    slow: _SlowPairs,
    zeroed: _ZeroedGradients,
) -> Exception | None:
    # The checks after a run, and the exception one raised, as a warning made an error:
    # it stops the run as any error does, with every replicate kept (spec section 6.5).
    with engine._Caught() as caught:
        outside.after(replicates)
        slow.after(replicates)
        zeroed.after(replicates)
    return caught.error


class _ZeroDensityStarts:
    # Warns once about pairs that start where the target density is zero (spec section
    # 4.2): from the engine's status as soon as one starts, or from the replicates after a
    # run on a pool, whose workers' statuses do not reach the parent. A chain there moves
    # only to a proposal of finite density, so a start far outside the support can keep a
    # run waiting forever. kind names the pairs, and remedy is the advice.
    def __init__(self, kind: str, remedy: str) -> None:
        self.kind, self.remedy = kind, remedy
        self.warned = False

    def __call__(self, status: engine.Status) -> None:
        self._warn(status.zero_density, status.first_zero_density, " so far")

    def after(self, replicates: engine.Replicates) -> None:
        starts = replicates.zero_density
        self._warn(len(starts), int(starts[0]) if len(starts) else -1, "")

    def _warn(self, count: int, first: int, so_far: str) -> None:
        if count and not self.warned:
            self.warned = True
            warn(
                f"{self.kind}s start where the target density is zero ({count}{so_far}, the "
                f"first is {first}): a chain there moves only to a proposal of finite "
                f"density, so its pair may never meet; {self.remedy}",
                InputWarning,
            )


class _SlowPairs:
    # Warns once about a pair still unmet at the slow-pair threshold (spec section 6.3):
    # from the engine's status as it happens, or from the meeting times after a run on a
    # pool, whose workers' statuses do not reach the parent. kind names the pairs, remedy
    # is the advice for a pair that started where the density is zero, and interrupt is
    # the run's Ctrl-C handler, None for a pilot.
    def __init__(
        self, lag: int, m: int, kind: str, remedy: str, interrupt: Interrupt | None = None
    ) -> None:
        self.threshold = diagnostics.slow_pair_threshold(lag, m)
        self.kind, self.remedy, self.interrupt = kind, remedy, interrupt
        self.warned = False

    def __call__(self, status: engine.Status) -> None:
        if status.t >= self.threshold:
            # The first Ctrl-C lets the replicates in progress finish (spec section 6.5),
            # this one too, so it does not end the wait.
            waiting = ", and the run waits for it"
            interrupt = self.interrupt
            if interrupt is not None and interrupt.listening and not interrupt.stopping:
                waiting += (
                    ": a first Ctrl-C starts no new replicate but lets this one finish, "
                    "and a second stops the run without a result"
                )
            self._warn(status.slowest, waiting, status.slowest_zero_density)

    def after(self, replicates: engine.Replicates) -> None:
        # A pair is unmet at the threshold when it meets after it, or is censored at or
        # after it: the engine compared its chains at the cap.
        earliest = replicates.stopped + np.isinf(replicates.meeting_time)
        slow = replicates.index[earliest > self.threshold]
        if len(slow):
            self._warn(int(slow[0]), "", bool(np.isin(slow[0], replicates.zero_density)))

    def _warn(self, replicate: int, waiting: str, outside: bool) -> None:
        if not self.warned:
            self.warned = True
            cause = (
                f"it started where the target density is zero; {self.remedy}"
                if outside
                else "the meeting times may be heavy-tailed, so look at the kernel and the "
                "initial distribution"
            )
            warn(
                f"{self.kind} {replicate} has not met after {self.threshold} "
                f"iterations{waiting}; {cause}",
                ConvergenceWarning,
            )


class _ZeroedGradients:
    # Warns once about gradients taken as 0 where the log-density is finite (spec
    # R-INPUT-1): as soon as this process's target counts one, or from the replicates
    # after a run on a pool, whose workers hold their own targets. kind names the pairs.
    def __init__(self, target: Target, kind: str) -> None:
        self.target, self.kind = target, kind
        self.before = target.n_grad_zeroed, target.n_grad
        self.warned = False

    def __call__(self) -> None:
        zeroed = self.target.n_grad_zeroed - self.before[0]
        if zeroed:
            self._warn(zeroed, self.target.n_grad - self.before[1])

    def after(self, replicates: engine.Replicates) -> None:
        if replicates.n_grad_zeroed:
            self._warn(replicates.n_grad_zeroed, replicates.n_grad)

    def _warn(self, zeroed: int, evaluated: int) -> None:
        if not self.warned:
            self.warned = True
            warn(
                "gradients that were not finite where the log-density is were taken as 0 "
                f"in {zeroed} of {evaluated} evaluations of the {self.kind}s: MALA and HMC "
                "stay exact but lose their drift there, which slows the chains and can keep "
                "HMC pairs from meeting; compute the gradient in log space, as with "
                "scipy.special.logsumexp, or check it",
                InputWarning,
            )


def _is_auto(kernel: Kernel) -> bool:
    # Whether the kernel is the automatic mode, alone or through the BoxWarp of bounds.
    return isinstance(kernel.kernel if isinstance(kernel, Pullback) else kernel, Auto)


def _warn_tuning(report: TuningReport | None) -> None:
    # The warnings about the tuning pilot, emitted when the kernel is tuned (spec 7.4).
    for message in (diagnostics.tuning_disagreement(report), diagnostics.wide_start(report)):
        if message:
            warn(message, ConvergenceWarning)


def _kept(settings: engine.Settings, n: int | None) -> int | None:
    # The replicates of a run of n, where n is known, that Result.estimate uses, at most.
    return min((bound for bound in (n, settings.keep) if bound is not None), default=None)


def _settings(given: dict[str, int]) -> engine.Settings:
    # The first run's settings from those given, k among them; lag = max(1, k) and
    # m = 10 k unless given (spec R-TUNE-2, D-21).
    k = given["k"]
    return engine.check_settings(
        engine.Settings(
            k=k,
            m=given.get("m", 10 * k),
            lag=given.get("lag", max(1, k)),
            thin=given.get("thin", 1),
            max_iter=given.get("max_iter"),
            keep=given.get("keep"),
        )
    )


def _check_planned(plan: _io.Record, planned: IntArray | None, directory: Any) -> None:
    # A total given to plan must be the one the checkpoint's plan holds.
    if (
        planned is not None
        and len(planned)
        and not np.array_equal(planned, plan.replicates.requested)
    ):
        raise ValueError(
            f"checkpoint {directory} holds a plan of {len(plan.replicates.requested)} "
            f"replicates, not {len(planned)}; its plan cannot change"
        )


def _directory(checkpoint: Any) -> Path | None:
    # The checkpoint directory, which may not exist yet.
    if checkpoint is None:
        return None
    if not isinstance(checkpoint, str | os.PathLike):
        raise TypeError(
            f"checkpoint must be None or a path to a directory, not {type(checkpoint).__name__}"
        )
    path = Path(checkpoint)
    if path.exists() and not path.is_dir():
        raise ValueError(f"checkpoint must be a directory, but {path} is a file")
    return path


def _box(lower: npt.ArrayLike | None, upper: npt.ArrayLike | None, ndim: int) -> BoxWarp:
    # The box lower < x < upper; a scalar bound holds in every coordinate.
    bounds = []
    for name, values in (("lower", lower), ("upper", upper)):
        if values is not None:
            values = real_array(name, values, f"a real number or real numbers of shape ({ndim},)")
            if values.ndim == 0:
                values = np.full(ndim, values)
        bounds.append(values)
    warp = BoxWarp(*bounds)
    if warp.ndim != ndim:
        raise ValueError(
            f"lower and upper must have shape ({ndim},), the dimension of the initial "
            f"distribution's draws, not ({warp.ndim},)"
        )
    return warp


def _inside(initial: Any, warp: BoxWarp, seed: np.random.SeedSequence) -> Any:
    # The initial distribution restricted to the bounds, a draw outside them being drawn
    # again; every point of an empirical one must lie inside.
    if isinstance(initial, _Inside):
        initial = initial.initial  # a result's
    if isinstance(initial, Empirical):
        x = initial.points
    else:
        initial = _Inside(initial, warp.lower, warp.upper)
        generator = replicate_generator(seed, TARGET_CHECK, 1)
        x = np.asarray([initial.rvs(random_state=generator) for _ in range(BOUNDS_DRAWS)])
    try:
        u = warp.x_to_u(x)
    except ValueError as error:
        raise ValueError(f"{error}: the initial distribution must draw inside them") from None
    # A bound far larger than the scale of x rounds x away on the unbounded scale, and the
    # chains then target a lattice.
    moved, sd = np.abs(warp.u_to_x(u) - x).max(axis=0), x.std(axis=0)
    coarse = moved > MAX_ROUNDING * np.where(sd > 0, sd, np.maximum(np.abs(x[0]), 1.0))
    if coarse.any():
        j = int(np.argmax(coarse))
        raise ValueError(
            f"the bounds of coordinate {j}, {warp.lower[j]} and {warp.upper[j]}, are so large "
            f"that rounding moves its draws from init by up to {moved[j]:.2g}, against their "
            f"standard deviation of {sd[j]:.2g}: give inf for a coordinate without a bound, or "
            "a wider init"
        )
    return initial


def _bounded(kernel: Kernel, warp: BoxWarp) -> Kernel:
    # The kernel on the unbounded scale of the box.
    if isinstance(kernel, Pullback):
        outer = kernel.warp.outer if isinstance(kernel.warp, _ComposedWarp) else kernel.warp
        if repr(outer) == repr(warp):
            return kernel  # already run through these bounds, as a result's kernel is
    if isinstance(kernel, Auto):
        # Chosen on the unbounded scale, where a warp it finds nests a second Pullback.
        modes = kernel.modes
        if modes is not None:
            try:
                modes = warp.x_to_u(modes)
            except ValueError as error:
                raise ValueError(
                    f"the modes of Auto must lie inside the bounds: {error}"
                ) from None
        return Pullback(Auto(modes, kernel.max_modes, kernel.detect_warps), warp)
    if "Pullback(" in repr(kernel):
        raise ValueError(
            "lower and upper run the kernel through a BoxWarp, but the kernel already holds "
            "a Pullback: compose the warps in one Pullback and omit lower and upper"
        )
    return Pullback(kernel, warp)
