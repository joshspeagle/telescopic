"""The coupled kernel that runs another through a warp, and the target it runs on."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from telescopic._random import Draws
from telescopic._types import FloatArray, Seed, instance
from telescopic.initial import as_initial, draw
from telescopic.kernels.base import Kernel, State, evaluate
from telescopic.kernels.mixture import Mixture
from telescopic.target import Target
from telescopic.tuning import PilotRun, TuningReport
from telescopic.warps._base import Warp, _Pull
from telescopic.warps.coordinates import BoxWarp


class Pullback(Kernel):
    r"""A coupled Markov kernel lifted through a diffeomorphic :class:`~telescopic.warps.Warp`.

    Given a coupled kernel :math:`\tilde{P}` on unwarped coordinates :math:`u` and a
    diffeomorphism :math:`x = T(u)`, ``Pullback(kernel, warp)`` runs :math:`\tilde{P}`
    against the pulled-back target

    .. math::

        \log \tilde{\pi}(u) = \log \pi(T(u)) + \log \lvert \det J_T(u) \rvert,

    and maps states back to :math:`x`-space. Rejected chains keep their exact original
    target coordinates, and a chain that moves onto the :math:`u` of a chain that stayed
    takes that chain's target coordinates, so chains that meet in :math:`u` meet in
    :math:`x` bit for bit.

    Parameters
    ----------
    kernel : Kernel
        Any coupled kernel that evaluates the log-density (such as
        :class:`~telescopic.kernels.MALA`, :class:`~telescopic.kernels.RandomWalk`,
        :class:`~telescopic.kernels.Independence`, or
        :class:`~telescopic.kernels.Mixture`). If untuned,
        :meth:`~telescopic.warps.Pullback.tune` tunes it in unwarped :math:`u`-space.
    warp : Warp
        Diffeomorphism :math:`x = T(u)` matching ``kernel.ndim`` when fixed.

    Examples
    --------
    Wrapping MALA with a shear warp straightens the two-dimensional banana so coupled
    chains meet quickly without censoring:

    >>> import numpy as np
    >>> from telescopic import examples, kernels, sample
    >>> from telescopic.warps import PolynomialShearWarp, Pullback
    >>> example = examples.banana()
    >>> warp = PolynomialShearWarp({1: {0: (1.0, 2.0)}}, shifts=[1.0, 1.0])
    >>> kernel = Pullback(kernels.MALA(0.8, cov=np.diag([0.5, 0.05])), warp)
    >>> result = sample(
    ...     example.log_prob, example.initial, grad=example.grad,
    ...     kernel=kernel, n_replicates=30, vectorize=True, rng=0,
    ... )
    >>> result.n_censored == 0
    True
    """

    def __init__(self, kernel: Kernel, warp: Warp) -> None:
        instance("kernel", kernel, Kernel)
        instance("warp", warp, Warp)
        if not _pulls_back(kernel):
            raise ValueError(
                "Pullback requires a kernel all of whose components evaluate log_prob; Gibbs "
                "kernels cannot be pulled back through a coordinate warp"
            )
        if kernel.ndim is not None and kernel.ndim != warp.ndim:
            raise ValueError(
                f"kernel works in {kernel.ndim} dimensions, but warp works in {warp.ndim}"
            )
        self.kernel = kernel
        self.warp = warp

    @property
    def needs_grad(self) -> bool:
        return self.kernel.needs_grad

    @property
    def needs_log_prob(self) -> bool:
        return self.kernel.needs_log_prob

    @property
    def markov_fields(self) -> tuple[str, ...]:
        """Markov fields of the wrapped kernel in a :class:`~telescopic.kernels.State`'s ``extra``.

        Returns
        -------
        tuple of str
        """
        return self.kernel.markov_fields

    @property
    def is_tuned(self) -> bool:
        return self.kernel.is_tuned

    @property
    def ndim(self) -> int:
        return self.warp.ndim

    def check_ndim(self, ndim: int) -> None:
        super().check_ndim(ndim)
        self.kernel.check_ndim(ndim)

    def init_extra(self, state: State) -> dict[str, npt.NDArray[Any]]:
        return self.kernel.init_extra(self._to_u_state(state))

    def tune(
        self,
        target: Target,
        initial: Any,
        rng: Seed = None,
        *,
        pilot: PilotRun | None = None,
    ) -> tuple[Kernel, TuningReport | None]:
        """Return a copy whose wrapped kernel is tuned in unwarped coordinates.

        Parameters
        ----------
        target : Target
            Checked with :meth:`~telescopic.kernels.Kernel.check_target` before tuning.
        initial
            An object with ``rvs(random_state=generator)``, a callable ``initial(rng)`` or
            an array of points of shape ``(n, d)``, as for
            :func:`telescopic.initial.as_initial`.
        rng : None, int, numpy.random.SeedSequence or numpy.random.Generator
            Seed of the tuning, in the tuning namespace.
        pilot : PilotRun, optional
            Adaptive Metropolis pilot chains from
            :func:`telescopic.tuning.adaptive_metropolis`, mapped into unwarped
            coordinates before tuning the wrapped kernel.

        Returns
        -------
        kernel : Kernel
            A :class:`~telescopic.warps.Pullback` wrapping the tuned inner kernel, or
            ``self`` when already tuned.
        report : TuningReport or None
            The wrapped kernel's report, in unwarped coordinates, except its ``initial``:
            an initial distribution fitted in :math:`u`, as by a
            :class:`~telescopic.auto.Auto`, becomes the distribution of
            :math:`T(u)`; and its ``marginal``, of a coordinate of :math:`u`, is mapped to
            that of :math:`x` by a :class:`~telescopic.warps.BoxWarp` and becomes ``None``
            through another warp. ``None`` when there is nothing to tune.
        """
        if self.is_tuned:
            return self, None
        self.check_target(target)
        u_target = _PullbackTarget(target, self.warp, cache=False)
        dist_x = as_initial(initial)
        d = self.warp.ndim

        def initial_u(generator: np.random.Generator) -> FloatArray:
            point = draw(dist_x, generator, d)
            warped: FloatArray = self.warp.x_to_u(point[None, :])[0]
            return warped

        u_pilot = None if pilot is None else self._warp_pilot(pilot)
        tuned_inner, report = self.kernel.tune(u_target, initial_u, rng, pilot=u_pilot)
        if report is not None:
            # A start fitted in u, as Auto's, is drawn there and mapped to x, and so are the
            # quantiles of a reference marginal where the warp takes each coordinate by
            # itself; through another warp they have none in x.
            initial = None if report.initial is None else _Pushforward(report.initial, self.warp)
            marginal = None
            if report.marginal is not None and isinstance(self.warp, BoxWarp):
                driver, quantiles, probabilities = report.marginal
                points = np.tile(quantiles[:, None], d)
                # Below an upper bound alone, x falls as u grows.
                if self.warp.lower[driver] == -np.inf < self.warp.upper[driver] < np.inf:
                    probabilities = 1 - probabilities
                marginal = (driver, self.warp.u_to_x(points)[:, driver], probabilities)
            report = replace(report, initial=initial, marginal=marginal)
        if isinstance(tuned_inner, Pullback):
            # A warp that Auto found within this one: one Pullback through their composition,
            # whose scale the control variates take.
            return Pullback(tuned_inner.kernel, _ComposedWarp(self.warp, tuned_inner.warp)), report
        return Pullback(tuned_inner, self.warp), report

    def step(self, target: Target, state: State, draws: Draws) -> tuple[State, FloatArray]:
        u_target = _PullbackTarget(target, self.warp, cache=True)
        state_u = self._to_u_state(state)
        new_u, accept = self.kernel.step(u_target, state_u, draws)
        return self._from_u_state(new_u, state_u, state, target, u_target), accept

    def coupled_step(
        self, target: Target, state_x: State, state_y: State, draws: Draws
    ) -> tuple[State, State]:
        u_target = _PullbackTarget(target, self.warp, cache=True)
        state_ux = self._to_u_state(state_x)
        state_uy = self._to_u_state(state_y)
        new_ux, new_uy = self.kernel.coupled_step(u_target, state_ux, state_uy, draws)
        new_x = self._from_u_state(new_ux, state_ux, state_x, target, u_target)
        new_y = self._from_u_state(new_uy, state_uy, state_y, target, u_target)
        # A chain that moves onto the u of a chain that stayed gets T(u), which can differ
        # from the stayed chain's x by rounding; it takes that x, so the pair meets in x.
        # Chains that both stayed keep their own x, even where x_to_u maps them to one u.
        met_u = np.all(new_ux.x == new_uy.x, axis=1) & np.any(new_x.x != new_y.x, axis=1)
        if np.any(met_u):
            stayed_x = np.all(new_ux.x == state_ux.x, axis=1)
            stayed_y = np.all(new_uy.x == state_uy.x, axis=1)
            _copy_rows(new_x, new_y, met_u & stayed_y & ~stayed_x)
            _copy_rows(new_y, new_x, met_u & stayed_x & ~stayed_y)
        return new_x, new_y

    def _to_u_state(self, state_x: State) -> State:
        u, log_det, grad_u = self.warp._inverse(state_x.x, state_x.grad)
        inside = state_x.log_prob > -np.inf
        with np.errstate(over="ignore", invalid="ignore"):
            log_prob_u: FloatArray = np.where(inside, state_x.log_prob + log_det, -np.inf)
        if grad_u is not None:
            grad_u[~(inside & np.isfinite(grad_u).all(axis=1))] = 0.0
        return State(u, log_prob_u, grad_u, state_x.extra)

    def _from_u_state(
        self,
        new_u: State,
        old_u: State,
        old_x: State,
        target: Target,
        u_target: _PullbackTarget,
    ) -> State:
        need_grad = old_x.grad is not None
        stayed = np.all(new_u.x == old_u.x, axis=1)

        out_x = old_x.x.copy()
        out_lp = old_x.log_prob.copy()
        out_grad = None if old_x.grad is None else old_x.grad.copy()

        cache = u_target._cache
        moved_rows = (~stayed).nonzero()[0]
        uncached: list[int] = []

        for row in moved_rows:
            entry = None if cache is None else cache.get(new_u.x[row].tobytes())
            if entry is not None and (not need_grad or entry[2] is not None):
                out_x[row] = entry[0]
                out_lp[row] = entry[1]
                if out_grad is not None and entry[2] is not None:
                    out_grad[row] = entry[2]
            else:
                uncached.append(int(row))

        if uncached:
            idx = np.asarray(uncached, dtype=np.intp)
            x_miss = self.warp.u_to_x(new_u.x[idx])
            evaluated = evaluate(target, x_miss, need_grad)
            out_x[idx] = evaluated.x
            out_lp[idx] = evaluated.log_prob
            if out_grad is not None and evaluated.grad is not None:
                out_grad[idx] = evaluated.grad

        return State(out_x, out_lp, out_grad, new_u.extra)

    def _warp_pilot(self, pilot: PilotRun) -> PilotRun:
        shape = pilot.samples.shape
        flat_x = pilot.samples.reshape(-1, shape[2])
        flat_u, flat_log_det, _ = self.warp._inverse(flat_x)
        log_det = flat_log_det.reshape(pilot.log_prob.shape)
        u_samples = flat_u.reshape(shape)
        u_log_prob = np.where(pilot.log_prob > -np.inf, pilot.log_prob + log_det, -np.inf)
        u_var = np.maximum(np.var(flat_u, axis=0), 1e-12)
        return PilotRun(u_samples, u_log_prob, pilot.acceptance, pilot.n_steps, u_var)

    def __repr__(self) -> str:
        return f"Pullback({self.kernel!r}, {self.warp!r})"


class _Pushforward:
    # The distribution of x = T(u) for u drawn from initial, in unwarped coordinates.
    def __init__(self, initial: Any, warp: Warp) -> None:
        self.initial, self.warp = initial, warp

    def rvs(self, *, random_state: np.random.Generator) -> FloatArray:
        u = draw(self.initial, random_state, self.warp.ndim)
        point: FloatArray = self.warp.u_to_x(u[None, :])[0]
        return point

    def __repr__(self) -> str:
        return f"Pushforward({self.initial!r}, {self.warp!r})"


class _ComposedWarp(Warp):
    # x = outer(inner(u)).
    def __init__(self, outer: Warp, inner: Warp) -> None:
        self.outer, self.inner = outer, inner

    @property
    def ndim(self) -> int:
        return self.outer.ndim

    def u_to_x(self, u: npt.ArrayLike) -> FloatArray:
        return self._forward(np.asarray(u))[0]

    def x_to_u(self, x: npt.ArrayLike) -> FloatArray:
        return self._inverse(np.asarray(x))[0]

    def log_det_jacobian(self, u: npt.ArrayLike) -> FloatArray:
        return self._forward(np.asarray(u))[1]

    def grad_x_to_grad_u(self, x: npt.ArrayLike, grad_x: npt.ArrayLike) -> FloatArray:
        return cast(FloatArray, self._inverse(np.asarray(x), np.asarray(grad_x))[2])

    # What Pullback calls: each warp's values computed together, as the Gaussian block's are.
    def _forward(self, u: FloatArray) -> tuple[FloatArray, FloatArray, _Pull]:
        v, inner_det, inner_pull = self.inner._forward(u)
        x, outer_det, outer_pull = self.outer._forward(v)

        def pull(grad_x: FloatArray, rows: Any = slice(None)) -> FloatArray:
            return inner_pull(outer_pull(grad_x, rows), rows)

        return x, inner_det + outer_det, pull

    def _inverse(
        self, x: FloatArray, grad_x: FloatArray | None = None
    ) -> tuple[FloatArray, FloatArray, FloatArray | None]:
        v, outer_det, grad_v = self.outer._inverse(x, grad_x)
        u, inner_det, grad_u = self.inner._inverse(v, grad_v)
        return u, inner_det + outer_det, grad_u

    def __repr__(self) -> str:
        return f"ComposedWarp({self.outer!r}, {self.inner!r})"


class _PullbackTarget(Target):
    # Lightweight Target in unwarped u-space that delegates directly to the base x-space
    # Target (keeping evaluation counts exact) and caches per-step (x, log_prob, grad).
    def __init__(self, target: Target, warp: Warp, *, cache: bool) -> None:
        self._base = target
        self._warp = warp
        self._cache: dict[bytes, tuple[FloatArray, float, FloatArray | None]] | None = (
            {} if cache else None
        )
        self.args = ()
        self.kwargs = {}
        self.vectorize = target.vectorize
        self._log_prob = target._log_prob
        self._grad = target._grad
        self._log_prob_and_grad = target._log_prob_and_grad
        self._gradient = target._gradient
        self.n_log_prob = target.n_log_prob
        self.n_grad = target.n_grad
        self.n_grad_zeroed = target.n_grad_zeroed

    @property
    def _is_narrow(self) -> bool:
        return self._base._is_narrow

    @contextmanager
    def _nan_outside(self, outside: bool = True) -> Iterator[None]:
        with self._base._nan_outside(outside):
            yield

    def log_prob(self, x: FloatArray) -> FloatArray:
        u = x
        if not len(u):
            return np.zeros(0, dtype=np.float64)
        x_pts, log_det, _ = self._warp._forward(u)
        finite = np.isfinite(x_pts).all(axis=1) & np.isfinite(log_det)
        lp_x = np.full(len(u), -np.inf, dtype=np.float64)
        if finite.all():
            lp_x = self._base.log_prob(x_pts)
        elif finite.any():
            lp_x[finite] = self._base.log_prob(x_pts[finite])
        self.n_log_prob = self._base.n_log_prob
        with np.errstate(over="ignore", invalid="ignore"):
            lp_u: FloatArray = np.where(lp_x > -np.inf, lp_x + log_det, -np.inf)
        if self._cache is not None:
            # One copy of the batch, whose rows the cache keeps: a warp may return its input.
            x_pts = x_pts.copy()
            for row in range(len(u)):
                self._cache.setdefault(u[row].tobytes(), (x_pts[row], float(lp_x[row]), None))
        return lp_u

    def log_prob_and_grad(
        self, x: FloatArray, *, start: bool = False
    ) -> tuple[FloatArray, FloatArray]:
        u = x
        if not len(u):
            return np.zeros(0, dtype=np.float64), np.zeros((0, self._warp.ndim), dtype=np.float64)
        x_pts, log_det, pull = self._warp._forward(u)
        finite = np.isfinite(x_pts).all(axis=1) & np.isfinite(log_det)
        lp_x = np.full(len(u), -np.inf, dtype=np.float64)
        grad_x = np.zeros_like(x_pts)
        if finite.all():
            lp_x, grad_x = self._base.log_prob_and_grad(x_pts, start=start)
        elif finite.any():
            lp_x[finite], grad_x[finite] = self._base.log_prob_and_grad(x_pts[finite], start=start)
        self.n_log_prob = self._base.n_log_prob
        self.n_grad = self._base.n_grad
        self.n_grad_zeroed = self._base.n_grad_zeroed
        inside = lp_x > -np.inf
        with np.errstate(over="ignore", invalid="ignore"):
            lp_u: FloatArray = np.where(inside, lp_x + log_det, -np.inf)
        grad_u = np.zeros_like(u)
        if inside.all():
            grad_u = pull(grad_x)
        elif inside.any():
            grad_u[inside] = pull(grad_x[inside], inside)
        finite_g = np.isfinite(grad_u)
        if not finite_g.all():
            bad = ~finite_g.all(axis=1)
            if start:
                row = int(np.argmax(bad))
                raise ValueError(
                    f"pulled-back gradient is {grad_u[row].tolist()} at u = {u[row].tolist()}, "
                    "where the log-density is finite: chains cannot start there"
                )
            grad_u[bad] = 0.0
            # Through a warp within a warp, down to the target itself.
            below: Target = self
            while isinstance(below, _PullbackTarget):
                below = below._base
                below.n_grad_zeroed += int(bad.sum())
            self.n_grad_zeroed = self._base.n_grad_zeroed
        if self._cache is not None:
            x_pts, grad_x = x_pts.copy(), grad_x.copy()
            for row in range(len(u)):
                self._cache[u[row].tobytes()] = (x_pts[row], float(lp_x[row]), grad_x[row])
        return lp_u, grad_u


def _copy_rows(dst: State, src: State, mask: npt.NDArray[np.bool_]) -> None:
    dst.x[mask] = src.x[mask]
    dst.log_prob[mask] = src.log_prob[mask]
    if dst.grad is not None and src.grad is not None:
        dst.grad[mask] = src.grad[mask]


def _stein_features(kernel: Any, x: FloatArray, grad: FloatArray) -> FloatArray:
    # The Stein terms of the constant and linear fields at points x with gradients grad
    # of log pi, on the scale of the kernel: (G, u G + 1) with G the gradient of the
    # log-density in u, u = T^{-1}(x) through the kernel's warp and x without one (spec
    # R-OUT-CV). Not finite where the gradient on that scale is not.
    u, warp = x, _scale(kernel)
    if warp is not None:
        u, _, pulled = warp._inverse(x, grad)
        grad = cast(FloatArray, pulled)
    return np.hstack([grad, u * grad + 1.0])


def _scale(kernel: Any) -> Warp | None:
    # The warp from the scale that the kernel runs on to x, or None on x itself: that of a
    # mixture is its first component's. Stein terms have mean 0 on any scale.
    if isinstance(kernel, Mixture):
        return _scale(kernel.kernels[0])
    if not isinstance(kernel, Pullback):
        return None
    inner = _scale(kernel.kernel)
    return kernel.warp if inner is None else _ComposedWarp(kernel.warp, inner)


def _pulls_back(kernel: Kernel) -> bool:
    # Whether every component of kernel evaluates the log-density: a Gibbs component, even
    # in a mixture, would draw u from the conditionals of x.
    if isinstance(kernel, Mixture):
        return all(map(_pulls_back, kernel.kernels))
    if isinstance(kernel, Pullback):
        return _pulls_back(kernel.kernel)
    return kernel.needs_log_prob
