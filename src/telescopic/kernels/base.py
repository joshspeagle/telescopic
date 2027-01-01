"""States, the kernel contract, and helpers shared by Metropolis-type kernels."""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from telescopic._linalg import covariance
from telescopic._random import Draws
from telescopic._types import BoolArray, FloatArray, Seed, instance, real
from telescopic.target import Target
from telescopic.tuning import PilotRun, TuningReport, _dual_averaging, adaptive_metropolis


@dataclass
class State:
    """The states of ``n`` chains, batch first: positions, log-densities, gradients, fields.

    A kernel returns states with the fields of its input states, valid at the returned
    positions: a state that carries gradients gets them evaluated at every new position.
    ``extra`` maps names to arrays of one kernel, such as a momentum or a cached value,
    with the chains along their first axis. The kernel names in
    :attr:`~telescopic.kernels.Kernel.markov_fields` those that are part of its Markov
    state, and the others are caches that it checks before use. A kernel carries
    unchanged the fields it does not know, and :meth:`take` and :meth:`put` do so for it.
    A state therefore carries its kernel's caches: before handing a state to another
    kernel by hand, drop its ``extra``.

    Attributes
    ----------
    x : ndarray, shape (n, d)
    log_prob : ndarray, shape (n,)
    grad : ndarray, shape (n, d), or None
    extra : dict of str to ndarray, each of shape (n, ...)
    """

    x: FloatArray
    log_prob: FloatArray
    grad: FloatArray | None = None
    extra: dict[str, npt.NDArray[Any]] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.log_prob)

    def take(self, rows: Any) -> State:
        """A copy of the chains in ``rows``.

        Parameters
        ----------
        rows : array_like of int or bool, or slice
            An index array, a mask of shape ``(n,)`` or a slice.

        Returns
        -------
        State
            The selected chains, with arrays of their own, every field of ``extra``
            included.
        """
        rows = np.arange(len(self))[rows]
        return State(
            self.x[rows],
            self.log_prob[rows],
            None if self.grad is None else self.grad[rows],
            {name: value[rows] for name, value in self.extra.items()},
        )

    def _with_extra(self, extra: dict[str, npt.NDArray[Any]]) -> State:
        # This state's arrays with other fields of extra.
        return State(self.x, self.log_prob, self.grad, extra)

    def put(self, rows: Any, other: State) -> None:
        """Overwrite the chains in ``rows`` with ``other``, in place.

        A field of ``extra`` that ``other`` lacks keeps its values in ``rows``, and a field
        that only ``other`` has is not added.

        Parameters
        ----------
        rows : array_like of int or bool, or slice
            An index array, a mask of shape ``(n,)`` or a slice.
        other : State
            One chain per selected row, with the fields of this state.
        """
        self.x[rows] = other.x
        self.log_prob[rows] = other.log_prob
        if self.grad is not None:
            if other.grad is None:
                # NumPy would write None as NaN.
                raise ValueError(
                    "a kernel returned states without gradients for states that carry "
                    "them; it must return the fields of its input states"
                )
            self.grad[rows] = other.grad
        for name, value in other.extra.items():
            if name in self.extra:
                self.extra[name][rows] = value


# Spec section 5.1, R-KER-1 to R-KER-6.
class Kernel(ABC):
    """A Markov kernel with its coupling.

    Subclasses implement :meth:`step` and :meth:`coupled_step` on batches of chains.
    :meth:`step` must leave the target invariant and be able to reach all of it from every
    start used. Each marginal of :meth:`coupled_step` must have exactly the law of :meth:`step`. The
    engine declares a meeting when a pair's returned Markov states are equal under ``==``:
    the positions and the fields that :attr:`markov_fields` names. So a
    coupling that makes the two proposals identical must give the second chain a copy of
    the first chain's proposal, never a recomputation. For a target evaluated point by
    point, a row's arithmetic must not depend on the other rows of the batch; for a
    vectorized one it may, as BLAS products do, if a coupled step computes each chain's
    products in a call of its own, of the same shape, so that equal chains stay equal.
    """

    @property
    def needs_grad(self) -> bool:
        """Whether the kernel evaluates the gradient of the log-density.

        Returns
        -------
        bool
        """
        return False

    @property
    def needs_log_prob(self) -> bool:
        """Whether the kernel evaluates the log-density; Gibbs kernels do not.

        Returns
        -------
        bool
        """
        return True

    @property
    def markov_fields(self) -> tuple[str, ...]:
        """The fields of a :class:`State`'s ``extra`` that are part of the kernel's Markov state.

        A pair meets when its positions and these fields are equal; every other field of
        the kernel is a cache. None for every kernel of the package.

        Returns
        -------
        tuple of str
        """
        return ()

    def init_extra(self, state: State) -> dict[str, npt.NDArray[Any]]:
        """The initial values of the kernel's own fields at the chains of ``state``.

        :meth:`~telescopic.kernels.Kernel.init_state` attaches them; none by default.

        Parameters
        ----------
        state : State
            The chains, ``n`` of them, without fields of their own.

        Returns
        -------
        dict of str to ndarray, each of shape (n, ...)
        """
        return {}

    @property
    def is_tuned(self) -> bool:
        """Whether every parameter is set, so the kernel can run.

        Returns
        -------
        bool
        """
        return True

    @property
    def ndim(self) -> int | None:
        """The dimension that the kernel's parameters fix, or ``None``.

        Returns
        -------
        int or None
        """
        return None

    def check_target(self, target: Target) -> None:
        """Raise ``ValueError`` if ``target`` lacks a function that the kernel evaluates.

        A ``target`` that is not a :class:`~telescopic.Target` raises ``TypeError``.

        Parameters
        ----------
        target : Target
            The target to check.
        """
        instance("target", target, Target)
        if self.needs_log_prob and not target.has_log_prob:
            raise ValueError(f"{self!r} needs a log-density; log_prob=None is for Gibbs kernels")
        if self.needs_grad and not target.has_grad:
            raise ValueError(
                f"{self!r} needs the gradient of log_prob: pass grad= or log_prob_and_grad=, "
                "or write log_prob in JAX or torch"
            )

    def check_ndim(self, ndim: int) -> None:
        """Raise ``ValueError`` if the kernel works in another dimension than ``ndim``.

        Parameters
        ----------
        ndim : int
            The dimension of the initial points.
        """
        if self.ndim is not None and ndim != self.ndim:
            raise ValueError(
                f"the kernel works in {self.ndim} dimensions, but the initial points have {ndim}"
            )

    # Spec R-TUNE-1; the namespace of rng is that of spec section 6.1.
    def tune(
        self,
        target: Target,
        initial: Any,
        rng: Seed = None,
        *,
        pilot: PilotRun | None = None,
    ) -> tuple[Kernel, TuningReport | None]:
        """A copy with the unset parameters tuned on pilot chains.

        Each kernel's documentation says which parameters it tunes and how.

        Parameters
        ----------
        target : Target
            Checked with :meth:`check_target` before the pilot runs.
        initial
            An object with ``rvs(random_state=generator)``, a callable ``initial(rng)`` or
            an array of points of shape ``(n, d)``, as for
            :func:`telescopic.initial.as_initial`.
        rng : None, int, numpy.random.SeedSequence or numpy.random.Generator
            Seed of the tuning, in the tuning namespace: the pilot
            chains, unless ``pilot`` is given, and dual averaging.
        pilot : PilotRun, optional
            Adaptive Metropolis chains already run, from
            :func:`telescopic.tuning.adaptive_metropolis`, so that several kernels can be
            tuned on one pilot.

        Returns
        -------
        kernel : Kernel
        report : TuningReport or None
            ``None``, with the kernel itself, when there is nothing to tune.
        """
        if self.is_tuned:
            return self, None
        self.check_target(target)
        pilot = adaptive_metropolis(target, initial, rng) if pilot is None else pilot
        return self._tuned(target, initial, pilot, rng)

    def _tuned(
        self, target: Target, initial: Any, pilot: PilotRun, rng: Seed
    ) -> tuple[Kernel, TuningReport]:
        raise NotImplementedError(
            f"{type(self).__name__} has unset parameters but cannot tune them"
        )

    # Spec R-INPUT-1.
    def init_state(self, target: Target, x: FloatArray) -> State:
        """The states at the rows of ``x``: the target's values, and the kernel's fields.

        Gradients are evaluated if the kernel needs them, and :meth:`~telescopic.kernels.Kernel.init_extra` gives the
        fields, which must include every Markov field.

        A gradient that is not finite where the log-density is raises ``ValueError``
        here, as chains cannot start there; elsewhere it is taken as 0.

        Parameters
        ----------
        target : Target
            The target to evaluate.
        x : ndarray, shape (n, d)
            Initial points, whose dimension must be the kernel's.

        Returns
        -------
        State
            With the fields of :meth:`~telescopic.kernels.Kernel.init_extra`.
        """
        self.check_ndim(x.shape[1])
        self.check_target(target)
        state = evaluate(target, x, self.needs_grad, start=True)
        state.extra = self.init_extra(state)
        missing = [name for name in self.markov_fields if name not in state.extra]
        if missing:
            raise ValueError(
                f"{self!r} gives no initial value for its Markov fields {missing}: "
                "init_extra must return every name in markov_fields"
            )
        return state

    @abstractmethod
    def step(self, target: Target, state: State, draws: Draws) -> tuple[State, FloatArray]:
        """One transition of each chain.

        Parameters
        ----------
        target : Target
            The target that the chains sample.
        state : State
            The chains, ``n`` of them.
        draws : Draws
            Random numbers for the ``n`` chains.

        Returns
        -------
        state : State
        acceptance : ndarray, shape (n,)
            Each chain's probability of accepting its proposal, 1 for a kernel that always
            moves; dual averaging adapts step sizes to its mean.
        """

    @abstractmethod
    def coupled_step(
        self, target: Target, state_x: State, state_y: State, draws: Draws
    ) -> tuple[State, State]:
        """One coupled transition of each pair.

        Parameters
        ----------
        target : Target
            The target that the chains sample.
        state_x, state_y : State
            The first and the second chains of the ``n`` pairs.
        draws : Draws
            Random numbers for the ``n`` pairs.

        Returns
        -------
        state_x, state_y : State
        """


# Spec sections 5.4 and 5.5.
class GradientKernel(Kernel):
    r"""A kernel with a step size and a covariance, driven by the gradient: MALA, HMC.

    :meth:`~telescopic.kernels.Kernel.tune` takes the covariance of the pilot chains unless ``cov`` was given, then
    the step size by dual averaging toward ``target_acceptance`` from the pilot's last
    states unless ``step_size`` was given.

    Parameters
    ----------
    step_size : float, optional
        :math:`\epsilon`; ``None`` leaves it to :meth:`~telescopic.kernels.Kernel.tune`.
    cov : array_like, shape (d, d), optional
        :math:`\Sigma`; ``None`` leaves it to :meth:`~telescopic.kernels.Kernel.tune`.
    """

    target_acceptance: float

    def __init__(self, step_size: float | None, cov: npt.ArrayLike | None) -> None:
        self.step_size = None if step_size is None else real("step_size", step_size, 0, np.inf)
        self.cov: FloatArray | None = None
        self._chol: FloatArray | None = None
        if cov is not None:
            self.cov, self._chol = covariance("cov", cov)

    @property
    def needs_grad(self) -> bool:
        return True

    @property
    def is_tuned(self) -> bool:
        return self.step_size is not None and self.cov is not None

    @property
    def ndim(self) -> int | None:
        return None if self.cov is None else len(self.cov)

    def with_step_size(self, step_size: float) -> GradientKernel:
        """A copy with another step size, without validating the covariance again.

        Parameters
        ----------
        step_size : float
            Positive and finite.

        Returns
        -------
        GradientKernel
        """
        kernel = copy.copy(self)
        kernel.step_size = real("step_size", step_size, 0, np.inf)
        return kernel

    @abstractmethod
    def _with_cov(self, cov: FloatArray) -> GradientKernel: ...

    @abstractmethod
    def _first_step_size(self, d: int) -> float: ...

    def _tuned(
        self, target: Target, initial: Any, pilot: PilotRun, rng: Seed
    ) -> tuple[Kernel, TuningReport]:
        kernel = self if self.cov is not None else self._with_cov(pilot.cov)
        if kernel.step_size is None:
            kernel = kernel._with_tuned_step_size(target, pilot.samples[:, -1], rng)
        return kernel, pilot.report()

    def _with_tuned_step_size(
        self,
        target: Target,
        starts: FloatArray,
        rng: Seed,
        *,
        strict: bool = False,
        acceptance: float | None = None,
        least: float = 0.0,
    ) -> GradientKernel:
        # A copy whose step size dual averaging tuned from the rows of starts, toward the
        # kernel's target_acceptance unless another is given.
        first = self._first_step_size(starts.shape[1])
        step_size = _dual_averaging(
            self.with_step_size,
            target,
            starts,
            rng,
            self.target_acceptance if acceptance is None else acceptance,
            first,
            strict=strict,
            least=least,
        )
        return self.with_step_size(step_size)


# Spec R-EST-2 and R-KER-3.
def meets(markov_fields: tuple[str, ...], state_x: State, state_y: State, rows: Any) -> BoolArray:
    """Whether the pairs in ``rows`` have met: equal positions and Markov fields under ``==``.

    Parameters
    ----------
    markov_fields : tuple of str
        The kernel's :attr:`Kernel.markov_fields`.
    state_x, state_y : State
        The first and the second chains of the pairs, with these fields.
    rows : array_like of int, or slice
        The pairs to compare.

    Returns
    -------
    ndarray of bool, shape (m,)
        One value per pair compared.
    """
    met: BoolArray = np.all(state_x.x[rows] == state_y.x[rows], axis=1)
    for name in markov_fields:
        a, b = state_x.extra[name][rows], state_y.extra[name][rows]
        met &= np.all((a == b).reshape(len(met), -1), axis=1)
    return met


def check_markov_fields(kernel: Kernel, state: State) -> None:
    """Raise ``ValueError`` if a state that ``kernel`` returned lacks one of its Markov fields.

    A run would keep the field's old values and compare them.

    Parameters
    ----------
    kernel : Kernel
        The kernel that returned the state.
    state : State
        The returned state.
    """
    missing = [name for name in kernel.markov_fields if name not in state.extra]
    if missing:
        raise ValueError(
            f"{kernel!r} returned states without its Markov fields {missing}; a kernel must "
            "return the fields of its input states"
        )


def evaluate(target: Target, x: FloatArray, need_grad: bool, *, start: bool = False) -> State:
    """The state at the rows of ``x``: log-densities, and gradients if needed.

    Where the log-density is ``-inf`` the target gives a gradient of 0, so a gradient
    kernel proposes from there without drift, and accepts any proposal of finite density,
    as random-walk Metropolis does.

    Parameters
    ----------
    target : Target
        The target to evaluate.
    x : ndarray, shape (n, d)
        The points, one per row.
    need_grad : bool
        Whether to evaluate the gradient too.
    start : bool
        Whether chains start at ``x``, where a gradient that is not finite raises
        (:meth:`telescopic.Target.log_prob_and_grad`).

    Returns
    -------
    State
    """
    if not need_grad:
        return State(x, target.log_prob(x))
    return State(x, *target.log_prob_and_grad(x, start=start))


def evaluate_proposal(target: Target, x: FloatArray, live: BoolArray | None = None) -> State:
    """The states of a gradient kernel's proposals at the rows of ``x``.

    Non-finite positions, such as those of a diverging trajectory, and rows that ``live``
    excludes are not evaluated: they get a log-density of ``-inf``, which every Metropolis
    test rejects, and a zero gradient.

    Parameters
    ----------
    target : Target
        The target to evaluate.
    x : ndarray, shape (n, d)
        The proposals, one per row.
    live : ndarray of bool, shape (n,), optional
        Rows to evaluate, such as the HMC trajectories that have not stopped.

    Returns
    -------
    State
    """
    # Whole-array tests first: row-wise ones cost several times more.
    if np.isfinite(x).all() and (live is None or live.all()):
        return evaluate(target, x, True)
    usable = np.isfinite(x).all(axis=1)
    if live is not None:
        usable &= live
    log_prob, grad = np.full(len(x), -np.inf), np.zeros_like(x)
    rows = usable.nonzero()[0]
    if len(rows):
        log_prob[rows], grad[rows] = target.log_prob_and_grad(x[rows])
    return State(x, log_prob, grad)


# Spec R-KER-3.
def evaluate_pair(
    evaluate_rows: Callable[[FloatArray], State],
    x: FloatArray,
    y: FloatArray,
    identical: BoolArray,
) -> tuple[State, State]:
    """States at the coupled proposals ``x`` and ``y`` from one call of ``evaluate_rows``.

    Identical proposals are evaluated once and their state is shared.

    Parameters
    ----------
    evaluate_rows : callable
        Maps points of shape ``(m, d)`` to their states, such as :func:`evaluate` with its
        target and ``need_grad`` bound.
    x, y : ndarray, shape (n, d)
        The proposals of the first and the second chains.
    identical : ndarray of bool, shape (n,)
        Rows where ``y`` is a copy of ``x``.

    Returns
    -------
    state_x, state_y : State
    """
    distinct = (~identical).nonzero()[0]
    n = len(x)
    both = evaluate_rows(np.concatenate([x, y[distinct]]))
    source = np.arange(n)
    source[distinct] = np.arange(n, len(both))
    # A view, not a copy as take makes: evaluate and evaluate_proposal return arrays of
    # their own, so the first n rows of both belong to no other state, and the second
    # state's rows are copies.
    first = State(
        both.x[:n],
        both.log_prob[:n],
        None if both.grad is None else both.grad[:n],
        {name: value[:n] for name, value in both.extra.items()},
    )
    return first, both.take(source)


def carried(extra: dict[str, npt.NDArray[Any]]) -> dict[str, npt.NDArray[Any]]:
    """Copies of the fields of ``extra``, for a kernel that carries them unchanged.

    A returned state shares no array with an input state, so that writing into it, as
    :meth:`State.put` does, never changes the input.

    Parameters
    ----------
    extra : dict of str to ndarray
        The fields of an input state.

    Returns
    -------
    dict of str to ndarray
    """
    return {name: value.copy() for name, value in extra.items()}


def acceptance(log_alpha: FloatArray) -> FloatArray:
    r"""Metropolis acceptance probabilities :math:`\min(1, e^{\log\alpha})`, 0 for NaN.

    Parameters
    ----------
    log_alpha : ndarray, shape (n,)
        Log acceptance ratios; NaN, from ``-inf - -inf``, is a rejection.

    Returns
    -------
    ndarray, shape (n,)
    """
    # fmax ignores NaN, so a NaN ratio gives exp(-inf) = 0.
    probability: FloatArray = np.exp(np.fmax(np.minimum(log_alpha, 0.0), -np.inf))
    return probability


def log_ratio(new: FloatArray, old: FloatArray) -> FloatArray:
    """The difference ``new - old`` of log-densities, without a warning for ``-inf - -inf``.

    That difference is NaN, which every Metropolis test ``log u < ratio`` rejects.

    Parameters
    ----------
    new, old : ndarray, shape (n,)
        The log-densities at the proposals and at the current states.

    Returns
    -------
    ndarray, shape (n,)
    """
    with np.errstate(invalid="ignore"):
        return new - old


def select(accepted: BoolArray, proposal: State, current: State) -> State:
    """Row by row, ``proposal`` where ``accepted`` and ``current`` elsewhere.

    The result has the fields of ``current``: a field of ``extra`` takes the proposal's
    values in accepted rows if the proposal has it, and keeps the current values
    otherwise.

    Parameters
    ----------
    accepted : ndarray of bool, shape (n,)
        Whether each chain accepts its proposal.
    proposal, current : State
        The proposed and the current states of the chains.

    Returns
    -------
    State
    """
    extra = {}
    for name, value in current.extra.items():
        proposed = proposal.extra.get(name)
        if proposed is None:
            extra[name] = value.copy()  # an array of its own, as np.where gives
        else:
            rows = (
                accepted[:, None]
                if value.ndim == 2
                else accepted.reshape(-1, *[1] * (value.ndim - 1))
            )
            extra[name] = np.where(rows, proposed, value)
    return State(
        np.where(accepted[:, None], proposal.x, current.x),
        np.where(accepted, proposal.log_prob, current.log_prob),
        None
        if current.grad is None
        else np.where(accepted[:, None], cast(FloatArray, proposal.grad), current.grad),
        extra,
    )
