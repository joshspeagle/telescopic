"""A target with its starts and known expectations, and the comparison of a run with them."""

from __future__ import annotations

import functools
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from scipy.special import stdtrit

from telescopic._types import Distribution, FloatArray
from telescopic.initial import Normal, Uniform

if TYPE_CHECKING:
    from telescopic.results import Result

# The kinds of expectations, in the order in which a problem lists them.
KINDS = ("means", "second moments", "probabilities")
# A run is wrong when a mean is this many combined standard errors from its reference, or
# more where it has many means (wrong_limit).
WRONG = 4.0
# The most a run of right estimates is wrong with probability, whatever its number of means.
FAMILY = 0.003
# Rows whose functions are computed at once, which bounds the memory they take.
BLOCK = 10_000
# An exact value is known to this fraction of its function's standard deviation: quadrature
# and rounding move it by less. Control variates can leave a run an error of 1e-16.
EXACT = 1e-6


def wrong_limit(n_means: int) -> float:
    # With n right means, each off by Student's t on the 99 degrees of freedom of 100
    # replicates, P(any |t| > c) <= n P(|t| > c), which is FAMILY at the quantile
    # 1 - FAMILY / (2 n). That passes 4 at 25 means: P(|t| > 4) = 1.2e-4. A set of 20 runs
    # fails with two wrong ones, so with an exact reference a right sampler fails it with
    # probability at most 190 FAMILY^2 = 0.0017, where a fixed limit of 4 gives 0.7 at 1,000
    # independent means.
    return max(WRONG, float(stdtrit(99, 1 - FAMILY / (2 * max(n_means, 1)))))


@dataclass(frozen=True, eq=False)
class Reference:
    """Known expectations of functions of one kind.

    Attributes
    ----------
    names : list of str
        One name for each of the ``m`` functions.
    function : callable
        Maps parameters of shape ``(n, p)`` to the functions' values, shape ``(n, m)``.
    value : ndarray, shape (m,)
        The expectations.
    standard_error : ndarray, shape (m,)
        Their standard errors, zero where they are exact.
    variance : ndarray, shape (m,), optional
        The variances of the functions under the target, where known.
    overlap : float
        The mean squared correlation between two of the functions under the target: 1 when
        all move together, ``1 / m`` when they are independent. The runner allows for the
        misses that correlated functions share; the default 1 allows the most.
    """

    names: Sequence[str]
    function: Callable[[FloatArray], FloatArray]
    value: FloatArray
    standard_error: FloatArray = None  # type: ignore[assignment]
    variance: FloatArray | None = None
    overlap: float = 1.0

    def __post_init__(self) -> None:
        if self.standard_error is None:
            object.__setattr__(self, "standard_error", np.zeros(len(self.value)))


@dataclass(frozen=True, eq=False)
class Comparison:
    """Estimates beside a problem's reference values, from :meth:`~telescopic.testsuite.Problem.check`.

    Attributes
    ----------
    names, kinds : list of str
        The functions and their kinds.
    value, standard_error : ndarray, shape (q,)
        The estimates.
    reference, reference_error : ndarray, shape (q,)
        The problem's values. An exact value counts as known to a millionth of its
        function's standard deviation, or of the value where the problem gives no
        variance, which leaves room for rounding.
    """

    names: list[str]
    kinds: list[str]
    value: FloatArray
    standard_error: FloatArray
    reference: FloatArray
    reference_error: FloatArray

    @property
    def z(self) -> FloatArray:
        """The differences from the reference in combined standard errors.

        Returns
        -------
        ndarray, shape (q,)
        """
        # The least float gives 0 where value and errors are all equal to the reference's.
        error = np.hypot(self.standard_error, self.reference_error)
        z: FloatArray = (self.value - self.reference) / np.maximum(error, np.finfo(float).tiny)
        return z

    @property
    def ok(self) -> bool:
        """Whether every mean is finite and within 4 combined standard errors of its reference.

        With more than 24 means the limit is the quantile of Student's t, with the 99
        degrees of freedom of 100 replicates, that a run of right estimates exceeds
        somewhere with probability at most 0.003: 4.6 at 200 means and 5.0 at 1,000.

        Returns
        -------
        bool
        """
        means = np.array(self.kinds) == "means"
        finite = np.isfinite(self.value) & np.isfinite(self.standard_error)
        return bool((finite & (np.abs(self.z) <= wrong_limit(means.sum())))[means].all())

    def __str__(self) -> str:
        width = max(map(len, [*self.names, *KINDS]))
        lines = [f"{'':{width}}  {'estimate':>11} {'error':>9} {'reference':>11} {'z':>6}"]
        kind = ""
        for i, name in enumerate(self.names):
            if self.kinds[i] != kind:
                kind = self.kinds[i]
                lines.append(kind)
            lines.append(
                f"{name:{width}}  {self.value[i]:11.4g} {self.standard_error[i]:9.2g} "
                f"{self.reference[i]:11.4g} {self.z[i]:6.2g}"
            )
        return "\n".join(lines)


@dataclass(frozen=True, eq=False)
class Problem:
    """A target with known expectations.

    Attributes
    ----------
    name : str
    log_prob, grad : callable
        The log-density, up to a constant, and its gradient, for a point of shape
        ``(d,)`` or a batch of shape ``(n, d)``; pass ``vectorize=True`` with batches.
        The Stan models take batches alone.
    initial : object with ``rvs(random_state=...)``
        A default initial distribution.
    mean, cov : ndarray, shapes (d,) and (d, d)
        The mean and covariance of the point. ``cov`` is None where it is not known.
    ndim : int
        The dimension ``d``.
    conditional : callable, optional
        For :class:`~telescopic.kernels.Gibbs`, ``conditional(x, b)``: the full
        conditional of block ``b`` given the other coordinates of ``x``.
    blocks : list of ndarray, optional
        The blocks of ``conditional``.
    starts : dict
        Named initial distributions. ``"default"`` is ``initial``. ``"wide"`` and
        ``"matched"`` are normal distributions built from the reference: ``"matched"``
        has the target's own mean and variance, and ``"wide"`` 10 times its standard
        deviation (3 times for the Stan models). ``"stan"`` is Stan's default.
    reference : dict
        The known expectations as a :class:`Reference` for each kind: ``"means"``,
        ``"second moments"`` (about the reference means) and ``"probabilities"``.
    constrain : callable, optional
        Maps points of shape ``(n, d)`` to the parameters, shape ``(n, p)``, that the
        reference's functions take. Without it these are the points.
    draws : callable, optional
        ``draws(n, rng)`` returns ``n`` exact draws of the target, shape ``(n, d)``.
    log_prob_and_grad : callable, optional
        Both at once for a batch, where that costs less than one after the other.
    prepare : callable, optional
        Called without arguments by :func:`run` before the first run, as to compile a
        model. An error there stops the set.
    source : str
        Where the reference values come from.
    budget : int
        The most evaluations that :func:`run` gives one run.
    parameters : dict
        The parameters given to :func:`load`.
    label : str
        The name with the parameters.
    """

    name: str
    log_prob: Callable[[FloatArray], Any]
    grad: Callable[[FloatArray], FloatArray]
    initial: Distribution
    mean: FloatArray
    cov: FloatArray | None = None
    conditional: Callable[[FloatArray, int], Any] | None = None
    blocks: list[npt.NDArray[np.int64]] | None = None
    starts: Mapping[str, Distribution] = field(default_factory=dict)
    reference: Mapping[str, Reference] = field(default_factory=dict)
    constrain: Callable[[FloatArray], FloatArray] | None = None
    draws: Callable[[int, np.random.Generator], FloatArray] | None = None
    log_prob_and_grad: Callable[[FloatArray], tuple[FloatArray, FloatArray]] | None = None
    prepare: Callable[[], Any] | None = None
    source: str = "exact"
    budget: int = 5_000_000
    parameters: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Set here too where dataclasses.replace gives another initial distribution.
        if not self.starts or "default" in self.starts:
            object.__setattr__(self, "starts", {**self.starts, "default": self.initial})
        if not self.reference and self.cov is not None:
            object.__setattr__(self, "reference", moments(self.mean, np.diag(self.cov)))
        unknown = set(self.reference) - set(KINDS)
        if unknown:
            raise ValueError(f"the kinds of a reference are {KINDS}, not {sorted(unknown)}")

    @property
    def ndim(self) -> int:
        """The dimension ``d``.

        Returns
        -------
        int
        """
        return len(self.mean)

    @property
    def label(self) -> str:
        """The name with the parameters that :func:`load` was given.

        Returns
        -------
        str
        """
        return _label(self.name, self.parameters)

    def _columns(self) -> dict[str, slice]:
        # The columns of quantities that hold each kind.
        kinds, start = {}, 0
        for kind in KINDS:
            if kind in self.reference:
                stop = start + len(self.reference[kind].value)
                kinds[kind], start = slice(start, stop), stop
        return kinds

    def quantities(self, x: FloatArray) -> FloatArray:
        """The functions whose expectations the reference holds.

        Parameters
        ----------
        x : ndarray, shape (n, d)
            Points of the target.

        Returns
        -------
        ndarray, shape (n, q)
            One column for each value of the reference, kind after kind.

        Examples
        --------
        >>> from telescopic import sample, testsuite
        >>> problem = testsuite.load("gaussian", d=2)
        >>> result = sample(problem.log_prob, problem.initial, vectorize=True, rng=1)
        >>> estimate = result.estimate(problem.quantities)
        """
        x = np.asarray(x)
        kinds = self._columns()
        values = np.empty((len(x), sum(len(self.reference[kind].value) for kind in kinds)))
        for i in range(0, len(x), BLOCK):
            block = x[i : i + BLOCK]
            parameters = block if self.constrain is None else self.constrain(block)
            for kind, columns in kinds.items():
                values[i : i + BLOCK, columns] = self.reference[kind].function(parameters)
        return values

    def check(
        self,
        result: Result | npt.ArrayLike,
        standard_error: npt.ArrayLike | None = None,
    ) -> Comparison:
        """Compare a run, or estimates from any other sampler, with the reference.

        Parameters
        ----------
        result : Result or array_like, shape (q,)
            A result of :func:`telescopic.sample`, or estimates of the expectations of
            :meth:`quantities`.
        standard_error : array_like, shape (q,), optional
            The standard errors of those estimates.

        Returns
        -------
        Comparison
            Print it for a table, or read its ``ok`` and ``z``.

        Examples
        --------
        >>> from telescopic import sample, testsuite
        >>> problem = testsuite.load("gaussian", d=2)
        >>> result = sample(problem.log_prob, problem.initial, vectorize=True, rng=1)
        >>> problem.check(result).ok
        True

        Exact draws stand in here for those of another sampler:

        >>> import numpy as np
        >>> problem = testsuite.load("banana")
        >>> draws = problem.quantities(problem.draws(10_000, np.random.default_rng(1)))
        >>> problem.check(draws.mean(axis=0), draws.std(axis=0) / 100).ok
        True
        """
        if not self.reference:
            raise ValueError(f"{self.label} has no reference values")
        if hasattr(result, "estimate"):
            estimate = result.estimate(self.quantities)
            value, error = estimate.value, estimate.standard_error
        elif standard_error is None:
            raise ValueError("estimates from elsewhere need their standard_error")
        else:
            value, error = np.asarray(result, float), np.asarray(standard_error, float)
        reference, reference_error = self._expected()
        if not value.shape == error.shape == reference.shape:
            raise ValueError(f"estimates and errors must have shape {reference.shape}")
        kinds = self._columns()
        return Comparison(
            [name for kind in kinds for name in self.reference[kind].names],
            [kind for kind in kinds for _ in self.reference[kind].names],
            value,
            error,
            reference,
            reference_error,
        )

    def _expected(self) -> tuple[FloatArray, FloatArray]:
        # All values of the reference and their standard errors, in the order of quantities.
        parts = [self.reference[kind] for kind in self._columns()]
        errors = []
        for part in parts:
            scale = np.abs(part.value) if part.variance is None else np.sqrt(part.variance)
            errors.append(np.where(part.standard_error > 0, part.standard_error, EXACT * scale))
        return np.concatenate([part.value for part in parts]), np.concatenate(errors)


def _label(name: str, parameters: Mapping[str, Any]) -> str:
    """A name with the parameters that a problem was built with."""
    given = ", ".join(f"{key}={value}" for key, value in parameters.items())
    return f"{name}({given})" if given else name


def write_whole(path: Path, content: bytes) -> None:
    """Write a file at once, so that a stopped or a second process leaves no broken one."""
    handle, unfinished = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(handle, "wb") as file:
        file.write(content)
    try:
        os.replace(unfinished, path)
    except PermissionError:  # Windows, where another process holds the same file open
        os.unlink(unfinished)
        if not path.exists():
            raise


def coordinate_names(d: int) -> list[str]:
    """The names ``x[0]`` to ``x[d-1]``."""
    return [f"x[{i}]" for i in range(d)]


def moments(
    mean: FloatArray, variance: FloatArray, names: Sequence[str] | None = None
) -> dict[str, Reference]:
    """The mean of each parameter and its second moment about it, all exact."""
    names = coordinate_names(len(mean)) if names is None else names
    return {
        "means": Reference(names, _identity, mean, variance=variance),
        "second moments": Reference(names, functools.partial(_squares, mean=mean), variance),
    }


def _identity(x: FloatArray) -> FloatArray:
    return x


def _squares(x: FloatArray, mean: FloatArray) -> FloatArray:
    squares: FloatArray = (x - mean) ** 2
    return squares


def stan_default(d: int) -> Uniform:
    """Stan's default start, uniform on (-2, 2) in every coordinate."""
    return Uniform(np.full(d, -2.0), np.full(d, 2.0))


def gaussian_starts(
    initial: Distribution, mean: FloatArray, cov: FloatArray
) -> dict[str, Distribution]:
    """The default start with the two built from the target's own mean and covariance."""
    return {
        "default": initial,
        "matched": Normal(mean, cov),
        "wide": Normal(mean, 100.0 * cov),
    }
