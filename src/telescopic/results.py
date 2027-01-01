"""Results of a run: estimates, moments, quantiles, diagnostics and the summary."""

from __future__ import annotations

import functools
import html
import math
import os
import re
import textwrap
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import groupby
from typing import IO, Any, cast

import numpy as np
import numpy.typing as npt

from telescopic import diagnostics, engine
from telescopic._line_check import join_checks
from telescopic._target_check import TargetCheck, compare
from telescopic._types import (
    FloatArray,
    coordinates,
    flag,
    integer,
    parameter_names,
    real,
    values_of,
)
from telescopic.engine import Replicates
from telescopic.estimators import (
    averaging_times,
    unbiased_covariance,
    unbiased_variance,
    weighted_quantile,
)
from telescopic.measure import SignedMeasure
from telescopic.target import Target
from telescopic.tuning import TuningReport
from telescopic.warnings import ConvergenceWarning, warn

__all__ = ["Configuration", "Estimate", "Result", "Summary"]

# The summary's footer wraps at the width of a terminal, which a code output of the
# documentation also holds at 1440 px (83 characters).
_WRAP = textwrap.TextWrapper(
    80, subsequent_indent="    ", break_long_words=False, break_on_hyphens=False
)
# A float in a kernel's repr: digits with a point or an exponent, not inside a name or a
# dotted token such as a version, 3.10.12.
_FLOAT = re.compile(r"(?<![\w.])\d+(?:\.\d*(?:[eE][-+]?\d+)?|[eE][-+]?\d+)(?![\w.])")
# The floats of the atoms that the covariance weights at a time, 1 MiB (DECISIONS #180).
_BLOCK = 2**17


def _four_figures(match: re.Match[str]) -> str:
    # 4 significant figures, still written as a float (2.0 rather than 2).
    text = f"{float(match[0]):.4g}"
    return text if any(c in text for c in ".en") else text + ".0"


def _to_error(value: float, error: float) -> str:
    # The value to two significant digits of its error, from 6 significant digits, enough
    # beside an error above 1e-4 of the value, to the 15 that a float64 holds.
    digits = 6
    if value and np.isfinite(value) and 0 < error < np.inf:
        digits = 2 + math.floor(math.log10(abs(value))) - math.floor(math.log10(error))
    return f"{value:.{min(max(digits, 6), 15)}g}"


@dataclass(frozen=True)
class Choices:
    # How a run's options were chosen, where neither its settings nor its reports say it.
    gradient: str  # its source: an argument's name, a library, or "" without a gradient
    no_gradient: str  # why there is none, or ""
    checked: bool  # check_grad
    draws: Sequence[int] | None  # the draws that the gradient check compared, and that failed
    given: Sequence[str]  # the names of the options that the user gave
    versions: str  # those that began the run

    @property
    def checks_lines(self) -> bool:
        # Whether the run checks its gradient along lines once it holds enough replicates.
        return self.checked and bool(self.gradient)


# Spec section 7.1.
class Configuration(dict[str, str]):
    """What a run used, option by option, and who chose it, in words.

    A dictionary whose text has a line per entry, wrapped at 80 characters. In brackets
    stands how an option was chosen: given by the caller, by default, tuned on
    pilot chains, or automatically, by :class:`~telescopic.auto.Auto`. The attributes of the
    result hold the same options as numbers and objects.

    ``run``
        The replicates, the dimension, the seed, and the versions that began the run.
    ``settings``
        ``k``, ``m``, ``lag``, ``thin``, ``max_iter``, and ``keep`` where it is given.
    ``gradient``
        Where the gradient came from, and what its checks covered and found.
    ``kernel``
        The kernel as run, with its warp, its floats to 4 significant figures.
    ``auto``
        For a kernel of the automatic mode, its strategy and its notes, one per line.
    ``initial``
        The class of the initial distribution.
    ``estimates``
        Whether the default estimates take control variates, by how much these divide or
        increase the standard errors of the means, and why not where they are plain.
    """

    def _lines(self) -> list[str]:
        return [f"{name}: {line}" for name, text in self.items() for line in text.split("\n")]

    def __repr__(self) -> str:
        return "\n".join(wrapped for line in self._lines() for wrapped in _WRAP.wrap(line))


def _gradient(choices: Choices | None, lines: diagnostics.LineCheck | None) -> str:
    # Where the gradient came from, and what its checks covered and found.
    if choices is None:
        words = ["not recorded"]
    elif not choices.gradient:
        words = [f"none, because {choices.no_gradient}"]
    else:
        library = choices.gradient in ("JAX", "torch")
        words = [f"{'from' if library else 'passed as'} {choices.gradient}"]
        if not choices.checked:
            words[0] += ", not checked"
        if choices.draws is not None:
            n, wrong = choices.draws
            words.append(
                f"an error found at {wrong} of {n} draws"
                if wrong
                else f"no error found at {n} draws"
                if n
                else "no draw could be checked"
            )
    if lines is not None and not lines.n_lines:
        words.append(lines.reason)
    elif lines is not None:
        n, wrong, unsettled = lines.n_lines, lines.n_failed, lines.n_unsettled
        found = (
            f"a jump or an error found on {wrong} of {n}"
            if wrong
            else f"no jump and no error found along {n}"
        )
        words.append(f"{found} lines between draws of the start")
        if unsettled and not wrong:
            words.append(f"{unsettled} of them too rough to tell")
    elif choices is not None and choices.checks_lines:
        words.append("not checked along lines, for lack of replicates")
    return "; ".join(words)


def _estimates(run: Any, settings: engine.Settings, reason: str) -> str:
    # Whether the default estimates of a result or a sampler take control variates, by how
    # much these change the errors of the means, and why not where reason says it.
    words = f"plain averages of the replicates, because {reason}"
    if not reason:
        words = "adjusted by control variates"
        if isinstance(run, Result):
            least, most = run._cut
            low, high = _factor(least), _factor(most)
            if 1 / least >= 1.005:  # else the percentage would round to 0
                words += f", which make the standard error of some mean {1 / least - 1:.0%} larger"
                if most >= 1.05:
                    words += f" and that of another {high} times smaller"
            else:
                words += (
                    ", which divide the standard errors of the means by "
                    f"{low if low == high else f'{low} to {high}'}"
                )
        words += "; this rests on the density having no jump"
    if settings.keep is None:
        return words
    return (
        "the means come from the moments of every replicate, without control variates; "
        f"estimate() uses the kept replicates, {words}"
    )


def _factor(value: float) -> str:
    # To two figures. An error of the size of rounding gives factors that mean nothing more.
    return "over 1,000" if value > 1000 else f"{float(f'{value:.2g}'):g}"


def _configuration(
    run: Any, settings: engine.Settings, n: int | None, reason: str
) -> Configuration:
    # The configuration of a result or a sampler, with n replicates where that is known;
    # reason says why its estimates are plain, or "".
    choices, tuning = run._choices, run.tuning
    replicates = "" if n is None else f"{n} replicates, "
    spawned = f" with spawn key {run.seed.spawn_key}" if run.seed.spawn_key else ""
    versions = "" if choices is None else f", {choices.versions}"
    words = {
        "run": f"{replicates}dimension {run.ndim}, seed {run.seed.entropy}{spawned}{versions}"
    }

    def source(name: str, otherwise: str = "") -> str:
        # Who chose an option: the user, else as otherwise says.
        if choices is None:
            return ""
        otherwise = otherwise or sources.get(name, "default")
        return f" ({'given' if name in choices.given else otherwise})"

    sources = {"k": "tuned on pilot pairs", "m": "from k", "lag": "from k"}
    cap = "no max_iter" if settings.max_iter is None else f"max_iter = {settings.max_iter}"
    shown = {
        "k": f"averages from step k = {settings.k}",
        "m": f"to step m = {settings.m}",
        "lag": f"with lag = {settings.lag} between the chains",
        "thin": f"thin = {settings.thin}",
        "max_iter": cap,
    } | ({} if settings.keep is None else {"keep": f"keep = {settings.keep}"})
    words["settings"] = "; ".join(
        ", ".join(shown[name] for name in group) + how for how, group in groupby(shown, source)
    )
    words["gradient"] = _gradient(choices, run.line_check)
    # The kernel's own repr keeps every digit.
    kernel = _FLOAT.sub(_four_figures, str(run.kernel))
    if tuning is None:
        words["kernel"] = kernel + source("kernel", "given")
    elif tuning.strategy is None:
        words["kernel"] = f"{kernel} (given, its unset parameters tuned)"
    else:
        words["kernel"] = f"{kernel} (chosen and tuned automatically)"
        words["auto"] = "\n".join([f"the {tuning.strategy} strategy", *tuning.notes])
    # The class, or the function's name: a covariance would fill the lines.
    name = re.search(r"\w+(?=\(| object at )", str(run.initial))
    initial = name[0] if name else str(run.initial)
    words["initial"] = initial + source("init", "fitted automatically")
    words["estimates"] = _estimates(run, settings, reason)
    return Configuration(words)


# Spec R-OUT-2.
@dataclass(frozen=True, eq=False)
class Estimate:
    r"""An unbiased estimate of :math:`\pi(h)` with its Monte Carlo error.

    Attributes
    ----------
    value : ndarray, shape () or (p,)
        The mean :math:`\bar H` of the replicates' estimates.
    standard_error : ndarray, shape () or (p,)
        Their sample standard deviation divided by :math:`\sqrt R`, except with control
        variates (:func:`~telescopic.control_variates.control_variate_estimate`), whose
        is the jackknife's.
    interval : ndarray, shape (2,) or (2, p)
        The confidence interval :math:`\bar H` minus and plus :math:`t_{R-1}` times
        ``standard_error``, lower end first, with :math:`t_{R-1}` the quantile of
        ``(1 + level) / 2`` of Student's t with :math:`R - 1` degrees of freedom; valid
        as :math:`R` grows when the variance is finite, and, with the sample standard
        error, exact at every :math:`R \ge 2` for normal replicates.
    level : float
        The confidence level of ``interval``, such as 0.95.
    replicates : ndarray, shape (R,) or (R, p)
        The replicates' estimates :math:`\hat\pi_r(h)`, adjusted by the control
        variates where they were taken.
    """

    value: FloatArray
    standard_error: FloatArray
    interval: FloatArray
    level: float
    replicates: FloatArray

    def __repr__(self) -> str:
        pairs = [
            f"{_to_error(value, error)} ± {error:.2g}"
            for value, error in zip(
                np.ravel(self.value), np.ravel(self.standard_error), strict=True
            )
        ]
        body = pairs[0] if self.value.ndim == 0 else f"[{', '.join(pairs)}]"
        return f"Estimate({body}, R={len(self.replicates)})"


# Spec R-OUT-1; settings, section 3.2; n_grad_zeroed, R-INPUT-1; interrupted,
# section 6.5.
class Result:
    r"""The output of a run of coupled chains.

    Censored pairs appear in ``meeting_times`` as ``inf``. Each stays in the estimates, in
    ``n_replicates`` and in ``measure`` with what it recorded up to ``max_iter``, so the
    estimates have the bias of one chain after more than ``max_iter - lag`` steps
    (:doc:`/theory`). A result loaded from a file of version 0.5.0 or earlier that has
    censored pairs, or merged with one, leaves them out of all three.

    A run with ``keep`` has two sets of replicates, each named where it is used. The
    moments, :meth:`mean`, :meth:`var`, :meth:`std` and :meth:`cov` (up to
    :math:`d = 100`), come from the moments of all :math:`R` replicates, as do the meeting
    times, costs and bounds on total variation. :meth:`estimate`, the quantiles, the
    histograms, the plots of marginals, ``measure``, :meth:`chains`, :meth:`to_datatree`,
    :meth:`cov` above :math:`d = 100` and :meth:`w1_bound` come from the ``n_kept``
    replicates of index below ``keep``. Each set gives unbiased or consistent estimates on
    its own; no joint error statement holds for estimates from both.

    Parameters
    ----------
    replicates : telescopic.engine.Replicates
        The engine's output, with the settings and the root seed of its run.
    names : sequence of str, optional
        Parameter names; ``x0``, ``x1``, ... by default.
    kernel, initial : optional
        The frozen kernel and the initial distribution, for the record.
    tuning : TuningReport, optional
        The report of the tuning pilot.
    pilot : ndarray, shape (R0,), optional
        The sampler's lag-1 pilot meeting times; an automatic ``k`` came from those run
        before the first run.

    Attributes
    ----------
    k, m, lag, thin : int
        The settings of the run.
    max_iter : int or None
        The cap of the run.
    keep : int or None
        The replicates of index below ``keep`` stored their signed measures; ``None`` when
        every replicate did.
    line_check : telescopic.diagnostics.LineCheck or None
        What the check of the gradient along lines, which decides before the run whether the
        estimates can take control variates, found; ``None`` where it did not run, as with
        too few replicates for them.
    seed : numpy.random.SeedSequence
        The root seed, whose ``entropy`` and ``spawn_key`` reproduce the run.
    index : ndarray of int, shape (R_total,)
        Replicate indices, censored ones included.
    meeting_times : ndarray of float, shape (R_total,)
    costs : ndarray of int, shape (R_total,)
        Kernel applications per replicate.
    measure : SignedMeasure
        The signed measures of the kept replicates.
    n_replicates : int
        :math:`R`, the replicates in the estimates, censored ones included.
    n_kept : int
        The kept replicates, ``measure.n_replicates``: :math:`R` without ``keep``.
    n_censored : int
        The pairs that reached ``max_iter`` without meeting.
    ndim : int
    n_log_prob, n_grad : int
        Evaluations of the log-density and its gradient by the replicates, without those
        of tuning and of the meeting-time pilot.
    n_grad_zeroed : int
        Gradients of the replicates taken as 0 because they were not finite where the
        log-density is.
    n_outside_support : int
        Log-densities of the replicates that were ``-inf``: proposals outside the
        support, or starts there. For a target with a gradient a finite penalty counts
        too: a log-density more than :math:`10^5` below the highest of 8 draws of the
        initial distribution, where the gradient does not explain the fall.
    wall_time : float
        Seconds spent running the replicates, without tuning and the pilot.
    interrupted : bool
        Whether a requested replicate never ran, so that the estimates are consistent
        but not exactly unbiased until it does.
    abandoned : ndarray of int
        The replicates that stopped while they ran, or may have, and that have not run
        since: those in progress when an error came, those of the chunks that a pool lost,
        and, in a loaded checkpoint, those that a run there requested. They tend to be
        those with long meeting times, so while there are any the estimates may leave out a
        selection of the replicates.
    """

    def __init__(
        self,
        replicates: Replicates,
        *,
        names: Sequence[str] | None = None,
        kernel: Any = None,
        initial: Any = None,
        tuning: TuningReport | None = None,
        pilot: FloatArray | None = None,
    ) -> None:
        if not len(replicates.index):
            raise ValueError("replicates must hold at least one replicate, not none")
        met = np.isfinite(replicates.meeting_time)
        # The replicates in the estimates: all, but where censored pairs hold no estimate.
        self._used = met if replicates.excludes_censored else np.ones_like(met)
        self.n_replicates = int(self._used.sum())
        self.n_censored = int((~met).sum())
        if not replicates.settings.store:
            raise ValueError(
                "the replicates hold no signed measures: run the engine with store=True"
            )
        if self.n_censored and replicates.settings.max_iter is None:
            raise ValueError("replicates with censored pairs need the max_iter of their run")
        self.ndim = replicates.atoms.shape[1]
        self.names = parameter_names(names, self.ndim, "the atoms are points")
        self.index = replicates.index
        self.meeting_times = replicates.meeting_time
        self.costs = replicates.cost
        self.k, self.m, self.lag, self.thin, self.max_iter, _, self.keep = replicates.settings
        # The replicates that stored distances, which the W1 bound averages over.
        stored = np.ones_like(met) if self.keep is None else replicates.index < self.keep
        self._n_stored = int(stored.sum())
        kept = self._used & stored
        self.n_kept = int(kept.sum())
        self._kept_index = replicates.index[kept]
        self.measure = SignedMeasure(
            replicates.atoms,
            replicates.weights,
            np.searchsorted(self._kept_index, replicates.owner),
            self.n_kept,
        )
        self.seed, self.kernel, self.initial = replicates.seed, kernel, initial
        self._replicates = replicates
        self.n_log_prob, self.n_grad = replicates.n_log_prob, replicates.n_grad
        self.n_grad_zeroed = replicates.n_grad_zeroed
        self.n_outside_support = replicates.n_outside_support
        self.wall_time = replicates.seconds
        self.tuning, self.pilot = tuning, pilot
        # The k of the pilot's rule when the run's settings were fixed, None without a
        # pilot then: issues() lists a wide start only for a k at most this (DECISIONS
        # #259). The sampler sets it.
        self._k_rule: int | None = None
        # The parts of a loaded checkpoint that ran under another tuning than its plan's
        # (DECISIONS #267); 0 otherwise.
        self._tuned_apart = 0
        # Those that ran under another version of telescopic than the plan's.
        self._versions_apart = 0
        # The run's target, from which the control variates take the gradients that the
        # kernel did not keep; None for a loaded result. The sampler sets it.
        self._target: Target | None = None
        # The record against which resume checks a sampler's target. The sampler sets it.
        self._check: TargetCheck | None = None
        # The check of the gradient along lines, made before the run. The sampler sets it.
        self.line_check: diagnostics.LineCheck | None = None
        # How the run's options were chosen. The sampler sets it.
        self._choices: Choices | None = None
        # The engine runs only requested indices, so missing ones make index shorter.
        self.interrupted = len(replicates.index) < len(replicates.requested)
        self.abandoned = np.setdiff1d(replicates.abandoned, replicates.index)
        # Censored pairs make the bounds of section 3.6 at most those without a cap. The
        # engine compared the chains of a pair at the cap before censoring it, so the TV
        # bound counts it as meeting at cap + 1, the least it can.
        self._earliest_meeting = replicates.stopped.astype(np.int64) + ~met

    def __getstate__(self) -> dict[str, object]:
        # A pickled result holds no target, as a loaded one: the log-density may be a
        # lambda, which does not pickle.
        return {**self.__dict__, "_target": None}

    def __repr__(self) -> str:
        # Stored fields only: an echo in a notebook must not compute the diagnostics.
        kept = "" if self.keep is None else f"kept={self.n_kept}, "
        return (
            f"Result(R={self.n_replicates}, {kept}d={self.ndim}, k={self.k}, m={self.m}, "
            f"lag={self.lag}, censored={self.n_censored}, interrupted={self.interrupted})"
        )

    # Spec section 3.3.
    def estimate(
        self,
        h: Callable[[FloatArray], npt.ArrayLike],
        level: float = 0.95,
        control_variates: bool = True,
    ) -> Estimate:
        r"""Estimate :math:`\pi(h)` with a confidence interval.

        From the ``n_kept`` kept replicates, with :math:`n_\mathrm{kept} - 1` degrees of
        freedom. By default with the cross-fitted Stein control variates
        of :func:`~telescopic.control_variates.control_variate_estimate`, which keep the
        estimate unbiased and shrink its error most where :math:`h` is close to a
        quadratic in the kernel's coordinates. They need a density without a jump and the
        right gradient, which a run long enough for them checks along 16 lines beforehand
        (``line_check``). The smaller error rests on this condition. A jump that cuts off a
        share :math:`p` of the mass of the start shows with probability
        :math:`1 - (1 - 2p(1 - p))^{16}`, 0.96 at :math:`p = 0.1` and 0.47 at
        :math:`p = 0.02`. A jump that no line crosses can bias
        the estimate by an amount that the smaller error does not show, and
        ``control_variates=False`` gives an interval that does not rest on the condition.
        They apply when that check passed, the gradient is at hand,
        summed by a kernel that evaluates it as the run went or evaluated with the run's
        target, and there are at least :math:`\max(10d, 40)`
        kept replicates, below which fitting the :math:`2d + 1` coefficients costs more
        accuracy than it gains. Otherwise the estimate is plain, without a warning, as it
        is where the run evaluated a log-density of ``-inf``, or a finite penalty in its
        place (``n_outside_support``) or took a gradient as 0; ``configuration`` and the
        summary give the reason. A quarter of the replicates is left
        unadjusted where one of the others, on which its weights are fitted, holds more
        than half the sample variance of a Stein term, a mark of heavy tails. A result
        loaded from a file has no target: its estimates take
        control variates only where its kernel summed them. For an :math:`h` with
        heavy tails, their interval can cover less than the plain one. A merged or
        resumed result keeps each part's Stein terms on the scale of the kernel that ran
        it; they are unbiased on any scale, but fit best when every part ran the same
        kernel.

        Parameters
        ----------
        h : callable
            Maps points of shape ``(n, d)``, a read-only array, to values of shape ``(n,)``
            or ``(n, p)``.
        level : float
            Confidence level of the interval, in (0, 1).
        control_variates : bool
            Whether to take the control variates where they apply; ``True`` does not force
            them, and ``False`` gives the plain estimate, the mean of the independent
            :math:`\hat\pi_r(h)`.

        Returns
        -------
        Estimate

        Warns
        -----
        InputWarning
            With control variates, as
            :func:`~telescopic.control_variates.control_variate_estimate` keeping them;
            where the target's gradient is not finite at an atom, before taking the plain
            estimate, once for the result.

        Notes
        -----
        Cost: with control variates and a kernel that does not evaluate gradients, one
        log-density and one gradient at each run of repeated atoms, once for the result,
        also where the estimate then turns out plain.

        Examples
        --------
        The probability that the first coordinate is positive is the expectation of an
        indicator, one value per point; ``replicates`` holds each replicate's estimate:

        >>> from telescopic import examples, sample
        >>> example = examples.gaussian(2)
        >>> result = sample(
        ...     example.log_prob, example.initial,
        ...     n_replicates=50, vectorize=True, rng=0,
        ... )
        >>> estimate = result.estimate(lambda x: x[:, 0] > 0)
        >>> estimate.value.shape, estimate.replicates.shape
        ((), (50,))
        """
        level = real("level", level, 0, 1)
        control_variates = flag("control_variates", control_variates)
        self._require_kept(2)
        plain = _estimate(self.measure.per_replicate(h), level)
        z = self._stein[0] if control_variates else None
        if z is None:
            return plain
        # Imported here: telescopic.control_variates imports this module.
        from telescopic.control_variates import _adjusted

        return _adjusted(z, plain, level, self.n_censored)

    @property
    def configuration(self) -> Configuration:
        """What the run used and who chose it: the settings, kernel, gradient and estimates.

        A resumed or merged run keeps the choices of the run that began it. The entry
        ``estimates`` says why the default estimates are plain, where they are, and else how
        much smaller their standard errors are, computed once for the result. Where the
        kernel kept no gradients, reading it evaluates them at the atoms, once for the
        result, as :meth:`estimate` does.

        Returns
        -------
        Configuration
        """
        return self._configured()

    def _configured(self, control_variates: bool = True) -> Configuration:
        reason = self._stein[1] if control_variates else "control_variates=False"
        return _configuration(self, self._replicates.settings, self.n_replicates, reason)

    def mean(self, control_variates: bool = True) -> Estimate:
        r"""The estimate of the mean of each coordinate.

        From all :math:`R` replicates, as :meth:`estimate` of :math:`x`, with its
        control variates; with ``keep``, from their moments, whose ``replicates`` are
        :math:`a_r = c_r + \hat\pi_r(x - c_r)`, without control variates.

        Parameters
        ----------
        control_variates : bool
            As in :meth:`estimate`.

        Returns
        -------
        Estimate
            With ``value`` and ``standard_error`` of shape ``(d,)``.

        Notes
        -----
        Cost: as :meth:`estimate`.
        """
        if self.keep is None:
            return self.estimate(lambda x: x, control_variates=control_variates)
        flag("control_variates", control_variates)
        self._require(2)
        # A copy: the cached means feed cov, and a caller may write to the replicates.
        return _estimate(self._first.copy(), 0.95)

    def cov(self) -> FloatArray:
        r"""Unbiased estimate of the covariance matrix of the target.

        .. math:: \widehat{\mathrm{Cov}}_\pi(x) = R^{-1}\sum_r \hat\pi_r(xx^\top)
                  - \bar a\bar a^\top + S_a/R

        with :math:`a_r = \hat\pi_r(x)`, their mean :math:`\bar a` and sample covariance
        :math:`S_a` over the :math:`R` replicates. With ``keep``, it comes from
        the moments of all of them up to :math:`d = 100`, the second moments taken about
        :math:`\bar a`, and above it from the ``n_kept`` kept replicates, whose
        diagonal can then differ from :meth:`var`.

        Returns
        -------
        ndarray, shape (d, d)
        """
        if self.keep is not None and self.ndim <= engine.FULL_MOMENTS:
            self._require(2)
            # The mean over r of pi_r((x - b)(x - b)^T) = S_r + f_r e^T + e f_r^T + e e^T,
            # with e = c_r - b and f_r = pi_r(x - c_r), about b = a-bar: the mean of the
            # stored S_r, and matrix products over the replicates, in O(R d + d^2) memory.
            f, shift = self._shifted
            i, j = engine._pairs(self.ndim)
            stored = self._replicates.moments[:, self.ndim :]
            second = np.zeros((self.ndim, self.ndim))
            second[i, j] = second[j, i] = stored.mean(axis=0, where=self._used[:, None])
            second += (f.T @ shift + shift.T @ f + shift.T @ shift) / len(f)
            return unbiased_covariance(f + shift, second)
        self._require_kept(2)
        centered, first = self._centered()
        weights = self.measure.weights
        # Summed over blocks of rows, so that the weighted copy is one block, not the atoms.
        second = np.zeros((self.ndim, self.ndim))
        rows = max(1, _BLOCK // self.ndim)
        for start in range(0, len(weights), rows):
            block = centered[start : start + rows]
            second += block.T @ (weights[start : start + rows, None] * block)
        return unbiased_covariance(first, second / self.measure.n_replicates)

    def var(self) -> FloatArray:
        r"""Unbiased estimates of the variances; they can be negative.

        .. math:: \widehat{\mathrm{Var}}_\pi(x_j) = R^{-1}\sum_r \hat\pi_r(x_j^2)
                  - \bar a_j^2 + S_{a,jj}/R

        This is the diagonal of :meth:`cov`, whose docstring defines the notation, from
        all :math:`R` replicates; with ``keep``, from their moments.

        Returns
        -------
        ndarray, shape (d,)
        """
        self._require(2)
        first, second = self._moments if self.keep is None else self._about_mean
        return unbiased_variance(first, second.mean(axis=0))

    def std(self) -> FloatArray:
        r"""Standard deviations :math:`\sqrt{\max(0, \widehat{\mathrm{Var}})}`.

        Consistent as :math:`R` grows, not unbiased.

        Returns
        -------
        ndarray, shape (d,)
        """
        deviations: FloatArray = np.sqrt(np.maximum(0.0, self.var()))
        return deviations

    # Spec section 3.4.
    def quantile(
        self, q: npt.ArrayLike, h: Callable[[FloatArray], npt.ArrayLike] | None = None
    ) -> FloatArray:
        """Quantiles of each coordinate, or of ``h``, under the pooled signed measure.

        Spec section 3.4. From the kept replicates. Consistent as their number
        grows, not unbiased.

        Parameters
        ----------
        q : float or array_like of float in [0, 1]
            The levels of the quantiles.
        h : callable, optional
            As in :meth:`estimate`; its quantiles are taken in place of the coordinates'.

        Returns
        -------
        ndarray, shape ``q.shape + (d,)``, or with ``h``, ``q.shape`` or ``q.shape + (p,)``

        Notes
        -----
        Cost: one sort of the atoms per column, after merging consecutive equal atoms, and
        with ``h``, one call of ``h`` on the merged atoms.
        """
        self._require_kept(1)
        # Rejections repeat atoms; merging consecutive equal rows first shortens every sort
        # and the calls of h.
        atoms = self.measure.atoms
        first = np.concatenate([[True], np.any(atoms[1:] != atoms[:-1], axis=1)]).nonzero()[0]
        weights = np.add.reduceat(self.measure.weights, first) / self.measure.n_replicates
        if h is None:
            # One column gathered at a time: a copy of the merged rows would hold most atoms.
            columns = [weighted_quantile(atoms[first, j], weights, q) for j in range(self.ndim)]
            return np.stack(columns, axis=-1)
        values = values_of(h, atoms[first])
        quantiles: FloatArray = np.apply_along_axis(weighted_quantile, 0, values, weights, q)
        return quantiles

    def credible_interval(
        self, mass: float = 0.68, h: Callable[[FloatArray], npt.ArrayLike] | None = None
    ) -> FloatArray:
        r"""The central credible interval holding ``mass`` of each marginal, or of ``h``.

        The quantiles at :math:`(1 - \mathrm{mass})/2` and :math:`(1 + \mathrm{mass})/2`.

        Parameters
        ----------
        mass : float in (0, 1)
            The probability that the interval holds.
        h : callable, optional
            As in :meth:`quantile`.

        Returns
        -------
        ndarray, shape (2, d), or with ``h``, (2,) or (2, p)
            Lower and upper ends.
        """
        mass = real("mass", mass, 0, 1)
        return self.quantile([(1 - mass) / 2, (1 + mass) / 2], h)

    # Spec section 3.4.
    def histogram(
        self, dims: int | Sequence[int], bins: int = 20, range: npt.ArrayLike | None = None
    ) -> tuple[FloatArray, FloatArray, FloatArray | list[FloatArray]]:
        """Histogram of one coordinate or several, with standard errors.

        The mass of each bin is the average over the kept replicates of its
        signed mass, so a bin can be negative. The bins are half-open, :math:`[a, b)`,
        except the last, which is closed, as in ``numpy.histogram``, so that an atom on
        the upper edge of ``range`` is counted. It is unbiased for a ``range`` fixed before the run; the default
        range, from the atoms, biases every bin, the two outer ones by a term of order
        :math:`1/R`. Memory: a few floats per atom, and per bin.

        Parameters
        ----------
        dims : int or sequence of int
            The coordinate, or the coordinates of a joint histogram.
        bins : int
            The number of bins along each coordinate.
        range : array_like, shape (2,) or (len(dims), 2), optional
            The lower and upper edges, a pair per coordinate; by default the range of the
            atoms.

        Returns
        -------
        masses, standard_errors : ndarray, shape (bins,) or (bins,) * len(dims)
            Entry ``[i, j]`` of a joint histogram is bin ``i`` of the first coordinate and
            bin ``j`` of the second.
        edges : ndarray, shape (bins + 1,), or a list of them for a sequence of coordinates
        """
        columns = coordinates(dims, self.ndim)
        bins = integer("bins", bins, minimum=1)
        expected = (*np.shape(dims), 2)
        if range is not None and np.shape(range) != expected:
            raise ValueError(f"range must have shape {expected}, not {np.shape(range)}")
        self._require_kept(2)
        limits = [None] * len(columns) if range is None else map(tuple, np.reshape(range, (-1, 2)))
        cells, edges = [], []
        for column, limit in zip(columns, limits, strict=True):
            which, edge = self._bins(column, bins, limit)
            cells.append(which)
            edges.append(edge)
        shape = (bins,) * len(columns)
        which = np.stack(cells)
        inside = np.all((which >= 0) & (which < bins), axis=0)
        cell = np.where(inside, np.ravel_multi_index(which, shape, mode="clip"), -1)
        n_cells, n = bins ** len(columns), self.measure.n_replicates
        masses = self.measure.mass(cell, n_cells)
        column, value = masses.indices, masses.data
        mean = np.bincount(column, value, n_cells) / n
        # The squared deviations of the stored masses, and of the other replicates' zeros.
        squares = np.bincount(column, (value - mean[column]) ** 2, n_cells)
        squares += (n - np.bincount(column, minlength=n_cells)) * mean**2
        error = np.sqrt(squares / (n - 1) / n)
        return mean.reshape(shape), error.reshape(shape), edges if np.ndim(dims) else edges[0]

    # Spec section 3.6.
    def tv_bound(self, t: npt.ArrayLike | None = None) -> tuple[FloatArray, FloatArray]:
        """Estimated upper bound on the total variation distance from the law of X_t to the target.

        The bound derived under Distance to stationarity, in :doc:`/theory`, with its
        standard error, as :func:`telescopic.diagnostics.tv_bound` computes them. A
        censored pair counts as meeting just after its cap, the earliest it can, so with
        censored pairs it is at most the estimate without a cap.

        Parameters
        ----------
        t : array_like of int, optional
            Times; by default every time from 0 to the last at which the bound is
            positive, so that entry ``t`` is the bound at ``t``.

        Returns
        -------
        bound, standard_error : ndarray, shape of ``t``
            Both 0 past the largest meeting time, where the pairs exclude only a probability
            of meeting later above about :math:`3/R`, at 95% confidence.
        """
        average, error = self._tv_average(t)
        bound: FloatArray = np.minimum(1.0, average)
        return bound, error

    def _tv_average(self, t: npt.ArrayLike | None = None) -> tuple[FloatArray, FloatArray]:
        # tv_bound before its cap at 1, with the standard error.
        if t is None:
            t = self._times(int(np.max(self._earliest_meeting)))
        return diagnostics._tv_average(self._earliest_meeting, self.lag, t)

    # Spec section 3.6.
    def w1_bound(self, t: npt.ArrayLike | None = None) -> tuple[FloatArray, FloatArray]:
        """Estimated upper bound on the 1-Wasserstein distance from the law of X_t to the target.

        The bound derived under Distance to stationarity, in :doc:`/theory`, with its
        standard error, as :func:`telescopic.diagnostics.w1_bound` computes them. It
        depends on the parameterization of the target. A censored
        pair's distances stop at its cap, so with censored pairs it is at most the
        estimate without a cap. With ``keep``, it averages over the kept replicates.

        Parameters
        ----------
        t : array_like of int, optional
            Times; by default every time from 0 to the last at which the bound is positive.

        Returns
        -------
        bound, standard_error : ndarray, shape of ``t``
        """
        replicates = self._replicates
        if not self._n_stored:
            raise ValueError("this needs at least 1 kept replicate, not 0; run with a larger keep")
        if t is None:
            t = self._times(int(np.max(replicates.distance_time, initial=0)) + 1)
        return diagnostics.w1_bound(
            replicates.distance_owner,
            replicates.distance_time,
            replicates.distance,
            self._n_stored,
            self.lag,
            t,
        )

    # Spec section 3.6 and R-TUNE-4.
    def diagnostics(self) -> dict[str, Any]:
        """Diagnostics of the run: meeting times, censoring, bias corrections, cost.

        Returns
        -------
        dict
            ``meeting_time`` quantiles (50, 90, 99) and maximum over every pair, ``inf``
            where one falls on a censored pair, which sorts above every meeting time;
            ``tail_index``,
            :func:`~telescopic.diagnostics.hill` of :math:`\\tau - L + 1` over the pairs
            that met, with ``n_tail`` a tenth of their number, rounded down, ``nan`` below
            500 of them;
            ``censored``; ``late_fraction``, the fraction of pairs known to have
            :math:`\\tau - L > k` (the leading term of the TV bound at :math:`k`), where a
            censored pair counts as meeting just after its cap, with
            ``late_fraction_upper``, its one-sided 95% Clopper-Pearson upper bound, which
            counts every censored pair as late and stays informative when the fraction is
            0; ``tv_bound_at_k``; ``variance_share``, the largest share of one
            replicate in the sample variance of the estimate of a coordinate's mean or
            variance, ``variance_share_of``, that estimate, and
            ``variance_share_replicate``, the index of that replicate, ``nan``, ``None``
            and ``None`` below 2 replicates; ``mean_cost``, ``seconds_per_replicate`` and
            ``relative_cost``, the mean cost over :math:`m - k + 1`.
        """
        return dict(self._diagnostics)

    @functools.cached_property
    def _diagnostics(self) -> dict[str, Any]:
        # Computed once: each run's warnings, the summary and check all read it.
        # Imported at first use, which keeps import telescopic free of scipy.stats.
        from scipy import stats

        # Over every pair, censored ones (inf) above the others, as in the pilot of k.
        quantiles = np.quantile(self.meeting_times, [0.5, 0.9, 0.99, 1], method="inverted_cdf")
        tail_index = np.nan
        met = self.meeting_times[np.isfinite(self.meeting_times)]
        if len(met) >= 500:
            tail_index = diagnostics.hill(met - self.lag + 1, len(met) // 10)
        n_late = int(np.sum(self._earliest_meeting - self.lag > self.k))
        n_total = len(self.meeting_times)
        # A pair censored before k + lag might have met by then without the cap. The fraction
        # leaves it out, and its upper bound counts it as late.
        n_maybe = int(np.sum(self.meeting_times - self.lag > self.k))
        upper = stats.binomtest(n_maybe, n_total, alternative="less").proportion_ci(0.95).high
        # The TV bound at k as an average over replicates (section 3.6), in O(R) memory:
        # diagnostics.tv_bound's survival function takes memory up to the largest time.
        excess = np.ceil((self._earliest_meeting - self.lag - self.k) / self.lag)
        tv_at_k = min(1.0, float(np.maximum(0, excess).mean()))
        share, share_of, share_replicate = np.nan, None, None
        if self.n_replicates >= 2:
            # The second moments about the mean estimate, in both modes: about 0, far from
            # it, they would vary with the means and hide their own spread.
            values = np.concatenate(self._about_mean, axis=1)
            shares = diagnostics.variance_share(values)
            worst = int(np.argmax(shares))
            moment = "mean" if worst < self.ndim else "variance"
            share = float(shares[worst])
            share_of = f"the {moment} of {self.names[worst % self.ndim]}"
            # The row of the largest squared deviation, which holds the share.
            column = values[:, worst]
            row = int(np.argmax(np.abs(column - column.mean())))
            share_replicate = int(self.index[self._used][row])
        mean_cost = float(self.costs.mean())
        return {
            "meeting_time_50": float(quantiles[0]),
            "meeting_time_90": float(quantiles[1]),
            "meeting_time_99": float(quantiles[2]),
            "meeting_time_max": float(quantiles[3]),
            "tail_index": tail_index,
            "censored": self.n_censored,
            "late_fraction": n_late / n_total,
            "late_fraction_upper": float(upper),
            "tv_bound_at_k": tv_at_k,
            "variance_share": share,
            "variance_share_of": share_of,
            "variance_share_replicate": share_replicate,
            "mean_cost": mean_cost,
            "seconds_per_replicate": self.wall_time / len(self.index),
            "relative_cost": mean_cost / (self.m - self.k + 1),
        }

    # Spec R-OUT-3.
    def summary(self, control_variates: bool = True) -> Summary:
        """Estimates per parameter and the diagnostics of the run.

        Parameters
        ----------
        control_variates : bool
            Whether the mean and its standard error take control variates, as in
            :meth:`mean`.

        Returns
        -------
        Summary

        Notes
        -----
        Cost: as :meth:`mean`.

        Examples
        --------
        The summary has a row per parameter and a column per estimate; ``print(summary)``
        shows them as a table, with the diagnostics of the run below it:

        >>> from telescopic import examples, sample
        >>> example = examples.gaussian(2)
        >>> result = sample(
        ...     example.log_prob, example.initial,
        ...     n_replicates=50, vectorize=True, rng=0,
        ... )
        >>> summary = result.summary()
        >>> summary.names, list(summary.table)
        (['x0', 'x1'], ['mean', 'standard_error', 'std', 'q16', 'q50', 'q84'])
        """
        mean = self.mean(control_variates)
        quantiles = (
            self.quantile([0.16, 0.5, 0.84]) if self.n_kept else np.full((3, self.ndim), np.nan)
        )
        table = {
            "mean": mean.value,
            "standard_error": mean.standard_error,
            "std": self.std(),
            "q16": quantiles[0],
            "q50": quantiles[1],
            "q84": quantiles[2],
        }
        found = diagnostics.issues(self)
        footer: dict[str, Any] = {
            "n_replicates": self.n_replicates,
            "keep": self.keep,
            "n_kept": self.n_kept,
            "k": self.k,
            "m": self.m,
            "lag": self.lag,
            "thin": self.thin,
            "max_iter": self.max_iter,
            "kernel": str(self.kernel),
            "strategy": None if self.tuning is None else self.tuning.strategy,
            "auto_notes": [] if self.tuning is None else list(self.tuning.notes),
            "configuration": self._configured(control_variates),
            **self.diagnostics(),
            "interrupted": self.interrupted,
            "abandoned": len(self.abandoned),
            "warnings": [issue.message for issue in found if not issue.is_note],
            "notes": [issue.message for issue in found if issue.is_note],
        }
        return Summary(self.names, table, footer)

    # Spec R-OUT-1.
    def merge(self, *others: Result) -> Result:
        """Join with runs of the same seed and configuration and disjoint replicates.

        :func:`telescopic.engine.merge` checks the seeds, the settings, the
        dimensions and the replicates, and joins every result at once. Log-densities that
        differ by more than a constant raise as in :meth:`CoupledSampler.resume
        <telescopic.CoupledSampler.resume>`, where the results hold their values at the
        same points, as those of samplers with one start do. That the runs share the
        target otherwise, the kernel and the initial distribution is the caller's to
        ensure: their descriptions omit parameters. The merged result takes this result's names,
        and its kernel, initial distribution, tuning report, pilot meeting times and
        target, from which the control variates of :meth:`estimate` take gradients, each
        from the first of ``others`` that has one where this result has none. It keeps
        the Stein terms of its replicates only where every result holds them, and takes
        control variates only where the ``line_check`` of every result passed. When one of
        the results leaves out its censored pairs, as one loaded from a file of version
        0.5.0 or earlier does, the merged result leaves out those of all. Its
        replicates, run on one machine, are bitwise those of one run of all of them for
        a target evaluated point by point, and can differ from them by rounding for a
        vectorized one (:func:`telescopic.engine.run`).

        Parameters
        ----------
        *others : Result
            The results to join with this one, at least one.

        Returns
        -------
        Result
            The union of the replicates and of the requested indices; interrupted if a
            requested replicate ran in none.
        """
        if not others:
            raise TypeError("merge needs at least one other Result")
        for other in others:
            if not isinstance(other, Result):
                raise TypeError(
                    f"others must be telescopic.Result objects, not {type(other).__name__}"
                )
        results = (self, *others)

        def first(name: str) -> Any:
            return next((value for r in results if (value := getattr(r, name)) is not None), None)

        joined = engine.merge([result._replicates for result in results])
        # The values are of the same points where the runs share the seed and the start.
        groups: dict[bytes, list[TargetCheck]] = {}
        for each in results:
            if each._check is not None and len(each._check.points):
                groups.setdefault(each._check.points.tobytes(), []).append(each._check)
        for same in groups.values():
            # The largest rounding that is known, so that the order does not matter.
            rounding = max((c.rounding for c in same if c.rounding is not None), default=None)
            same[0] = same[0]._replace(rounding=rounding)
            for mine in same:
                changed = compare(mine.log_prob, same[0], "another of the results")
                if changed:
                    raise ValueError(changed)
        check = next(iter(groups.values()))[0] if groups else first("_check")
        merged = type(self)(
            joined,
            names=self.names,
            kernel=first("kernel"),
            initial=first("initial"),
            tuning=first("tuning"),
            pilot=first("pilot"),
        )
        # The largest of the rules' k that are known: the merged runs share k, and a wide
        # start stays listed when any part's pilot would have chosen at least that k.
        rules = [result._k_rule for result in results if result._k_rule is not None]
        merged._k_rule = max(rules, default=None)
        merged._target, merged._check = first("_target"), check
        merged._choices = first("_choices")
        merged.line_check = join_checks([result.line_check for result in results])
        return merged

    # Spec R-OUT-1.
    def save(self, path: str | os.PathLike[str] | IO[bytes]) -> None:
        """Save as a versioned ``.npz`` file, without pickle.

        The kernel and the initial distribution are saved as their descriptions,
        ``str(kernel)`` and ``str(initial)``; the engine's paths are not saved.

        Parameters
        ----------
        path : str, path-like or binary file
            ``.npz`` is appended to a name that lacks it.
        """
        # Imported here: telescopic._io imports this module.
        from telescopic import _io

        _io.save(self, path)

    @classmethod
    def load(cls, path: str | os.PathLike[str] | IO[bytes]) -> Result:
        """Load a result saved by :meth:`save`, with descriptions of its kernel and initial distribution.

        A directory is read as the checkpoint of
        :meth:`CoupledSampler.run <telescopic.CoupledSampler.run>`: the result of every
        replicate its files hold, with the plan's tuning report and pilot, interrupted
        while an index that a run there requested has not finished. Its files do not show
        whether such an index was in progress when its process stopped, so it counts as
        ``abandoned``, which warns.

        Parameters
        ----------
        path : str, path-like or binary file
            A file, to whose name ``.npz`` is appended when it lacks it, or a checkpoint
            directory.

        Returns
        -------
        Result
        """
        from telescopic import _io

        return _io.load(path, cls)

    def chains(self) -> FloatArray:
        r"""The averaged states of the kept replicates, as chains of equal length.

        Replicate :math:`r`'s chain is :math:`X_t` for :math:`t \in S = \{k, k + s, \dots\}
        \cap [k, m]`, ``s`` = ``thin``, in time order: the atoms of the time average,
        without the bias correction. Shaped as ArviZ takes chains, ``(chain, draw,
        dim)``; :meth:`to_datatree` passes them to ArviZ.

        Returns
        -------
        ndarray, shape (n_kept, len(S), d)
        """
        time, owner = self._replicates.time, self._replicates.owner
        if np.any(time < 0):
            raise ValueError("these replicates were made without the times of their atoms")
        averaged = averaging_times(self.k, self.m, self.thin)
        # At a time of S, the averaged atom is its replicate's first row at that time.
        first = np.ones(len(time), dtype=bool)
        first[1:] = (time[1:] != time[:-1]) | (owner[1:] != owner[:-1])
        rows = first & np.isin(time, averaged)
        states: FloatArray = self.measure.atoms[rows].reshape(
            self.n_kept, len(averaged), self.ndim
        )
        return states

    def to_datatree(self) -> Any:
        r"""The chains of :meth:`chains` as ArviZ data, without the bias correction (needs arviz).

        The ``posterior`` group holds one variable per coordinate, named by ``names``, of
        dimensions ``(chain, draw)``: a chain for each kept replicate, whose
        coordinate is the replicate's index, and a draw for each time :math:`t \in S`, whose
        coordinate is :math:`t`. There is no ``sample_stats`` group, since a result stores
        no log-density values.

        ArviZ's :math:`\hat R` and effective sample sizes of these chains describe the
        uncorrected chains, not the estimates of this result (What replaces a judgment of
        convergence, in :doc:`/concepts/error-bars`).

        Returns
        -------
        xarray.DataTree
            Each variable of ``posterior`` has shape ``(n_kept, len(S))``.
        """
        reserved = [name for name in self.names if name in ("chain", "draw") or "/" in name]
        if reserved:
            raise ValueError(
                f"names {reserved} cannot name ArviZ variables: a name must not be "
                "'chain' or 'draw' or contain '/'"
            )
        needs = (
            "to_datatree needs ArviZ 1.0 or later, which needs Python 3.12 and NumPy 2: "
            "pip install 'telescopic[arviz]'"
        )
        try:
            # The typed package of ArviZ 1.0 that holds from_dict; arviz installs it.
            import arviz_base
        except ImportError as error:
            raise ImportError(needs) from error
        # arviz-base 0.x was a standalone package with another from_dict.
        if int(arviz_base.__version__.split(".")[0]) < 1:
            raise ImportError(needs)
        chains = self.chains()
        posterior = {name: chains[..., i] for i, name in enumerate(self.names)}
        coords = {"chain": self._kept_index, "draw": averaging_times(self.k, self.m, self.thin)}
        # The conventions checked include more chains than draws, the usual shape here.
        return arviz_base.from_dict(
            {"posterior": posterior}, coords=coords, check_conventions=False
        )

    def plot_meeting_times(self, axes: Sequence[Any] | None = None) -> Any:
        """Plot the meeting times and their survival function (needs matplotlib).

        Parameters
        ----------
        axes : sequence of two Axes, optional
            By default, those of a new figure.

        Returns
        -------
        list of two Axes
        """
        # Imported here: matplotlib is optional, and telescopic.plotting imports this module.
        from telescopic import plotting

        return plotting.meeting_times(self, axes)

    def plot_tv_bound(self, ax: Any = None) -> Any:
        """Plot the TV bound against t, with k marked (needs matplotlib).

        Parameters
        ----------
        ax : Axes, optional
            By default, that of a new figure.

        Returns
        -------
        Axes
        """
        from telescopic import plotting

        return plotting.tv_bound(self, ax)

    def plot_marginals(
        self,
        dims: int | Sequence[int] | None = None,
        bins: int = 20,
        axes: Sequence[Any] | None = None,
    ) -> Any:
        """Plot signed histograms of the marginals with their errors (needs matplotlib).

        Parameters
        ----------
        dims : int or sequence of int, optional
            Coordinates; all by default.
        bins : int
            The number of bins along each coordinate.
        axes : sequence of Axes, optional
            One per coordinate; by default, those of a new figure.

        Returns
        -------
        list of Axes
        """
        from telescopic import plotting

        return plotting.marginals(self, dims, bins, axes)

    def plot_corner(self, dims: int | Sequence[int] | None = None, bins: int = 20) -> Any:
        """Plot a corner plot of signed histograms (needs matplotlib).

        Parameters
        ----------
        dims : int or sequence of int, optional
            Coordinates; all by default.
        bins : int
            The number of bins along each coordinate.

        Returns
        -------
        ndarray of Axes
        """
        from telescopic import plotting

        return plotting.corner(self, dims, bins)

    # Spec section 7.4.
    def check(self, strict: bool = False) -> None:
        """Warn about the conditions that apply to this run.

        They are listed under Warnings, in :doc:`/reference/warnings`.

        Parameters
        ----------
        strict : bool
            Raise ``RuntimeError`` instead of warning.
        """
        strict = flag("strict", strict)
        messages = [issue.message for issue in diagnostics.issues(self) if not issue.is_note]
        if strict and messages:
            raise RuntimeError("; ".join(messages))
        for message in messages:
            warn(message, ConvergenceWarning)

    def _bins(
        self, column: int, bins: int, limit: tuple[float, float] | None = None
    ) -> tuple[npt.NDArray[np.intp], FloatArray]:
        # The bin of each atom along a coordinate, below 0 or from bins outside the edges,
        # and the edges; the last bin is closed, as in numpy.histogram.
        values = self.measure.atoms[:, column]
        edges = np.histogram_bin_edges(values, bins, limit)
        which = np.searchsorted(edges, values, side="right") - 1
        which[values == edges[-1]] = bins - 1
        return which, edges

    @functools.cached_property
    def _moments(self) -> tuple[FloatArray, FloatArray]:
        # Each replicate's first and second moments of the atoms about their mean, (R, d)
        # each, which var and the diagnostics share: 2 R d floats, not the N x d atoms.
        centered, first = self._centered()
        # Squared in place: the centered atoms are not read again.
        second = self.measure.per_replicate(lambda _: np.square(centered, out=centered))
        return first, second

    def _centered(self) -> tuple[FloatArray, FloatArray]:
        # The atoms about their mean, and each replicate's mean of them. Each replicate's
        # weights sum to 1, so the covariance estimator is the same about any point; about
        # 0, a mean far from 0 next to the spread would cancel catastrophically.
        atoms = self.measure.atoms
        centered = atoms - np.ones(len(atoms)) @ atoms / len(atoms)  # faster than mean(axis=0)
        return centered, self.measure.per_replicate(lambda _: centered)

    @functools.cached_property
    def _stein(self) -> tuple[FloatArray | None, str]:
        # The Stein terms of the kept replicates, for the control variates of
        # estimate, or None and why where it takes the plain estimate; computed once.
        from telescopic.control_variates import _default_terms

        return _default_terms(self)

    @functools.cached_property
    def _cut(self) -> tuple[float, float]:
        # The least and the largest factor by which the control variates divide the plain
        # standard errors of the means.
        from telescopic.control_variates import _with_errors

        plain = self.estimate(lambda x: x, control_variates=False)
        _, error, _ = _with_errors(cast(FloatArray, self._stein[0]), plain.replicates)
        with np.errstate(divide="ignore", invalid="ignore"):
            cut = plain.standard_error / error
        cut = np.where(np.isnan(cut), 1.0, cut)  # 0 / 0, a coordinate that never moves
        return float(cut.min()), float(cut.max())

    @functools.cached_property
    def _first(self) -> FloatArray:
        # With keep: a_r = c_r + pi_r(x - c_r), each replicate's mean.
        replicates = self._replicates
        first: FloatArray = (
            replicates.center[self._used] + replicates.moments[self._used, : self.ndim]
        )
        return first

    @functools.cached_property
    def _shifted(self) -> tuple[FloatArray, FloatArray]:
        # With keep: f_r = pi_r(x - c_r) and e = c_r - a-bar, (R, d) each.
        replicates = self._replicates
        center = replicates.center[self._used]
        return replicates.moments[self._used, : self.ndim], center - self._first.mean(axis=0)

    @functools.cached_property
    def _about_mean(self) -> tuple[FloatArray, FloatArray]:
        # Each replicate's first and second moments of each coordinate about the mean
        # estimate a-bar, (R, d) each, from those about a center c: with e = c - a-bar,
        # pi_r(x - a-bar) = pi_r(x - c) + e and pi_r((x - a-bar)^2) = pi_r((x - c)^2) +
        # 2 e pi_r(x - c) + e^2. Without keep, c is the atoms' unweighted mean; with it,
        # c_r, whose squares alone are read from the moments.
        if self.keep is None:
            first, second = self._moments
            shift = -first.mean(axis=0)
        else:
            first, shift = self._shifted
            i, j = engine._pairs(self.ndim)
            columns = self.ndim + np.flatnonzero(i == j)
            second = self._replicates.moments[np.ix_(self._used.nonzero()[0], columns)]
        return first + shift, second + 2 * shift * first + shift**2

    def _require(self, n: int) -> None:
        if self.n_replicates < n:
            raise ValueError(f"this needs at least {n} replicates, not {self.n_replicates}")

    def _require_kept(self, n: int) -> None:
        # The methods of the kept subset; without keep, those of every replicate.
        if self.keep is None:
            self._require(n)
        elif self.n_kept < n:
            raise ValueError(
                f"this needs at least {n} kept replicates, not {self.n_kept}; run with a "
                "larger keep"
            )

    def _times(self, end: int) -> npt.NDArray[np.int64]:
        # The times t from 0 at which a bound of section 3.6 can be positive when no time
        # from end on enters it: t + L < end.
        return np.arange(max(1, end - self.lag))


def _estimate(values: FloatArray, level: float, error: FloatArray | None = None) -> Estimate:
    # The estimate of the mean of the replicates' values, (R,) or (R, p), with Student's t
    # interval at the confidence level, on their standard error unless one is given.
    # Imported at first use, which keeps import telescopic, and so a pool worker's start,
    # free of scipy.stats.
    from scipy import stats

    value = values.mean(axis=0)
    if error is None:
        error = np.asarray(stats.sem(values, axis=0))
    # Student's t, not the normal quantile, whose intervals undercover at small R.
    t = stats.t.ppf((1 + level) / 2, len(values) - 1)
    interval = np.stack([value - t * error, value + t * error])
    return Estimate(value, error, interval, level, values)


@dataclass(eq=False)
class Summary:
    """Estimates per parameter and the diagnostics of a run, printable as a table.

    ``repr`` gives the table, then the configuration of the run
    (:class:`~telescopic.Configuration`), then its diagnostics, warnings and notes, as
    lines of at most 80 characters (a word longer than that keeps its line). A notebook
    shows the summary as an HTML table and the other lines as a list, one warning per item.

    Attributes
    ----------
    names : list of str
    table : dict of str to ndarray
        The columns ``mean``, ``standard_error``, ``std``, ``q16``, ``q50`` and ``q84``,
        each with one entry per parameter.
    footer : dict
        The settings and diagnostics of the run, and the ``warnings`` and ``notes`` that apply;
        ``configuration`` holds the configuration in words, and
        ``strategy`` and ``auto_notes`` the automatic mode's strategy and notes,
        ``None`` and empty for a kernel it did not choose.
    """

    names: list[str]
    table: dict[str, FloatArray]
    footer: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """The summary as nested dictionaries of Python numbers.

        Returns
        -------
        dict
            ``"parameters"``, a dictionary of each parameter's columns, and the entries of
            the footer.
        """
        parameters = {
            name: {column: float(values[i]) for column, values in self.table.items()}
            for i, name in enumerate(self.names)
        }
        return {"parameters": parameters, **self.footer}

    def to_pandas(self) -> Any:
        """The table as a data frame indexed by parameter name (needs pandas).

        Returns
        -------
        pandas.DataFrame
        """
        try:
            import pandas as pd
        except ImportError as error:
            raise ImportError(
                "to_pandas needs pandas: pip install 'telescopic[pandas]'"
            ) from error

        return pd.DataFrame(self.table, index=self.names)

    def __repr__(self) -> str:
        rows = self._rows()
        widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
        table = [
            "  ".join([row[0].ljust(widths[0]), *map(str.rjust, row[1:], widths[1:])])
            for row in rows
        ]
        run = [wrapped for line in self._run_lines() for wrapped in _WRAP.wrap(line)]
        return "\n".join([*table, "", repr(self.footer["configuration"]), "", *run])

    def _repr_html_(self) -> str:
        (_, *columns), *rows = [[html.escape(cell) for cell in row] for row in self._rows()]
        head = "".join(f"<th>{column}</th>" for column in columns)
        body = "".join(
            f"<tr><th>{name}</th>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>"
            for name, *cells in rows
        )
        items = "".join(f"<li>{html.escape(line)}</li>" for line in self._footer_lines())
        return (
            f'<div class="telescopic-summary"><table><thead><tr><th></th>{head}</tr></thead>'
            f"<tbody>{body}</tbody></table><ul>{items}</ul></div>"
        )

    def _rows(self) -> list[list[str]]:
        # The table's cells as text: the header, then a row per parameter.
        # The digits of the mean follow its standard error, those of the quantiles the
        # standard deviation, and the others are 6.
        scales = {"mean": "standard_error", "q16": "std", "q50": "std", "q84": "std"}
        return [["", *self.table]] + [
            [
                name,
                *(
                    _to_error(float(values[i]), float(self.table[scales[column]][i]))
                    if column in scales
                    else f"{float(values[i]):.6g}"
                    for column, values in self.table.items()
                ),
            ]
            for i, name in enumerate(self.names)
        ]

    def _footer_lines(self) -> list[str]:
        return [*self.footer["configuration"]._lines(), *self._run_lines()]

    def _run_lines(self) -> list[str]:
        # What the run did: its diagnostics and warnings.
        footer = self.footer
        # A quantile that falls on a censored pair is inf: beyond the cap.
        times = [
            f"> {footer['max_iter']}" if value == np.inf else f"{value:.0f}"
            for value in (footer[f"meeting_time_{q}"] for q in ("50", "90", "99", "max"))
        ]
        lines = []
        if footer["keep"] is not None:
            kept = (
                f"quantiles from the R = {footer['n_kept']} kept replicates (indices below "
                f"{footer['keep']})"
                if footer["n_kept"]
                else "no kept replicate"
            )
            lines.append(
                f"mean, standard error and std from all R = {footer['n_replicates']}; {kept}"
            )
        lines.append(
            f"meeting times: median {times[0]}, 90% {times[1]}, 99% {times[2]}, max "
            f"{times[3]}; censored {footer['censored']}"
        )
        # The tail index needs 500 replicates.
        if not np.isnan(footer["tail_index"]):
            lines.append(f"tail index of the meeting times: {footer['tail_index']:.3g}")
        lines += [
            (
                f"cost per replicate: {footer['mean_cost']:.4g} kernel applications, "
                f"{footer['seconds_per_replicate']:.3g} s; relative cost "
                f"{footer['relative_cost']:.3g}"
            ),
            (
                f"pairs meeting after k + lag: {footer['late_fraction']:.1%} (at most "
                f"{footer['late_fraction_upper']:.1%} at 95%)"
            ),
            (
                "largest share of one replicate in a variance: "
                f"{footer['variance_share']:.0%}, for {footer['variance_share_of']}"
            ),
        ]
        if footer["abandoned"]:
            lines.append(
                f"{footer['abandoned']} replicates stopped, or may have stopped, while they "
                "ran: the estimates may leave out replicates selected for long meeting times; "
                "run the missing replicates"
            )
        elif footer["interrupted"]:
            lines.append(
                "interrupted: the estimates are consistent but not exactly unbiased; run "
                "the remaining replicates to restore unbiasedness"
            )
        return [
            *lines,
            *(f"warning: {message}" for message in footer["warnings"]),
            *(f"note: {message}" for message in footer["notes"]),
        ]
