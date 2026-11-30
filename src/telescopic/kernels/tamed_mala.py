"""Coordinate-wise tamed Metropolis-adjusted Langevin algorithm with reflection-maximal coupling."""

from __future__ import annotations

from functools import partial
from typing import cast

import numpy as np
import numpy.typing as npt

from telescopic._linalg import inverse_lower, matvec
from telescopic._random import Draws
from telescopic._types import FloatArray, real
from telescopic.couplings import _reflection
from telescopic.kernels.base import (
    GradientKernel,
    State,
    acceptance,
    evaluate_pair,
    evaluate_proposal,
    select,
)
from telescopic.target import Target


class TamedMALA(GradientKernel):
    r"""Metropolis-adjusted Langevin algorithm with coordinate-wise drift taming.

    In whitened coordinates with :math:`B = \epsilon C`, :math:`CC^\top = \Sigma`
    (``cov``) and raw whitened drift :math:`h = B^\top\nabla\log\pi(x)`, each coordinate
    of the drift is damped by

    .. math::
        d_i(x) = \frac{h_i}{1 + \alpha \lvert h_i \rvert},

    with :math:`\alpha > 0` (``alpha``), so every coordinate of the whitened drift stays
    bounded in magnitude by :math:`1/\alpha`. The proposal is
    :math:`x' = x + B(d(x)/2 + z)` with :math:`z \sim \mathcal N(0, I)`, a draw from
    :math:`q(\cdot \mid x) = \mathcal N(x + B d(x)/2, \epsilon^2 \Sigma)`. It is accepted
    when :math:`\log u < \log\pi(x') - \log\pi(x) + \log q(x \mid x') - \log q(x' \mid x)`;
    a proposal with a log-density of ``-inf`` or a non-finite position is rejected.

    Because the proposal covariance :math:`\epsilon^2 \Sigma` does not depend on the
    state, coupled chains draw their proposals from the reflection-maximal coupling of
    their proposal distributions and share the acceptance uniform, preserving each
    chain's exact marginal transition and keeping equal chains equal. Compared with
    :class:`~telescopic.kernels.MALA`, coordinate-wise taming prevents large gradients
    from throwing proposals far into the tails while leaving small-gradient moves nearly
    unchanged.

    Parameters
    ----------
    step_size : float, optional
        :math:`\epsilon`, positive and finite. ``None`` leaves it to
        :meth:`~telescopic.kernels.Kernel.tune`: dual averaging toward an acceptance rate
        of 0.574 from :math:`\epsilon_0 = 1.65\,d^{-1/6}` (Roberts & Rosenthal 1998).
    cov : array_like, shape (d, d), optional
        :math:`\Sigma`, usually an estimate of the target covariance. ``None`` leaves it
        to :meth:`~telescopic.kernels.Kernel.tune`, which takes the covariance of
        adaptive Metropolis pilot chains.
    alpha : float
        Coordinate-wise taming strength :math:`\alpha > 0`, finite. Each coordinate of
        the whitened drift is bounded in magnitude by :math:`1/\alpha`; smaller values
        approach untamed :class:`~telescopic.kernels.MALA`.

    Notes
    -----
    A step uses ``d`` normals and 1 uniform, and a coupled step ``d`` normals and 2
    uniforms. Each evaluates the log-density once per chain, once per pair when the
    proposals coincide, and the gradient where the log-density is finite.

    Both compute in whitened coordinates. With :math:`B = \epsilon C` and the tamed
    whitened drift :math:`d = d(x)`, the proposal is :math:`x' = x + B(d/2 + z)` and the
    log ratio of the proposal densities is
    :math:`(\lVert z\rVert^2 - \lVert z + (d + d')/2\rVert^2)/2`, so a step costs 3
    products of a row with a :math:`d \times d` factor and a coupled step 7.

    Examples
    --------
    TamedMALA needs the gradient, as ``grad`` or ``log_prob_and_grad``, and preserves its
    taming strength ``alpha`` when tuned by the sampler:

    >>> from telescopic import examples, kernels, sample
    >>> example = examples.gaussian(2)
    >>> result = sample(
    ...     example.log_prob, example.initial, grad=example.grad,
    ...     kernel=kernels.TamedMALA(alpha=0.5), n_replicates=50, vectorize=True, rng=0,
    ... )
    >>> result.n_grad == result.n_log_prob, result.kernel.alpha
    (True, 0.5)
    """

    target_acceptance = 0.574
    _untuned = "TamedMALA needs step_size and cov; give them, or tune the kernel on a pilot run"

    def __init__(
        self,
        step_size: float | None = None,
        *,
        cov: npt.ArrayLike | None = None,
        alpha: float = 0.5,
    ) -> None:
        self.alpha = real("alpha", alpha, 0, np.inf)
        super().__init__(step_size, cov)
        self._inverse = None if self._chol is None else inverse_lower(self._chol)
        self._factor, self._inv_factor = self._scaled_factors()

    def with_step_size(self, step_size: float) -> TamedMALA:
        kernel = cast(TamedMALA, super().with_step_size(step_size))
        kernel._factor, kernel._inv_factor = kernel._scaled_factors()
        return kernel

    def _with_cov(self, cov: FloatArray) -> TamedMALA:
        return TamedMALA(self.step_size, cov=cov, alpha=self.alpha)

    def _first_step_size(self, d: int) -> float:
        return float(1.65 * d ** (-1 / 6))

    def _scaled_factors(self) -> tuple[FloatArray | None, FloatArray | None]:
        if self._chol is None or self._inverse is None or self.step_size is None:
            return None, None
        return self.step_size * self._chol, self._inverse / self.step_size

    def _ready(self) -> tuple[FloatArray, FloatArray]:
        if self._factor is None or self._inv_factor is None:
            raise ValueError(self._untuned)
        return self._factor, self._inv_factor

    def _drift(self, state: State, factor: FloatArray, blas: bool) -> FloatArray:
        # Coordinate-wise tamed whitened drift d_i = h_i / (1 + alpha |h_i|), with
        # h = B^T grad log pi(x). Where 1 + alpha |h_i| overflows to inf (infinite raw
        # drift or extreme alpha), the limit is sign(h_i) / alpha; NaN stays NaN.
        raw = matvec(factor.T, cast(FloatArray, state.grad), blas=blas)
        with np.errstate(over="ignore", invalid="ignore"):
            denom = 1.0 + self.alpha * np.abs(raw)
            tamed: FloatArray = np.where(
                np.isinf(denom), np.copysign(1.0 / self.alpha, raw), raw / denom
            )
        return tamed

    def _log_alpha(
        self,
        current: State,
        proposal: State,
        residual: FloatArray,
        drift: FloatArray,
        factor: FloatArray,
        blas: bool,
    ) -> FloatArray:
        # log pi(x') - log pi(x) + log q(x | x') - log q(x' | x): x' = x + B(d / 2 + r)
        # gives B^{-1}(x' - mu(x)) = r and B^{-1}(x - mu(x')) = -(r + (d + d') / 2); the
        # Gaussian normalizing constants cancel.
        prop_drift = self._drift(proposal, factor, blas)
        with np.errstate(over="ignore", invalid="ignore"):
            back = residual + 0.5 * (drift + prop_drift)
            log_q = 0.5 * (
                np.einsum("ij,ij->i", residual, residual) - np.einsum("ij,ij->i", back, back)
            )
            log_alpha: FloatArray = proposal.log_prob - current.log_prob + log_q
        return log_alpha

    def step(self, target: Target, state: State, draws: Draws) -> tuple[State, FloatArray]:
        factor, _ = self._ready()
        blas = target.vectorize
        drift = self._drift(state, factor, blas)
        z = draws.normal(len(factor))
        with np.errstate(over="ignore", invalid="ignore"):
            x = state.x + matvec(factor, 0.5 * drift + z, blas=blas)
        proposed = evaluate_proposal(target, x)
        log_alpha = self._log_alpha(state, proposed, z, drift, factor, blas)
        accepted = draws.log_uniform() < log_alpha
        return select(accepted, proposed, state), acceptance(log_alpha)

    def coupled_step(
        self, target: Target, state_x: State, state_y: State, draws: Draws
    ) -> tuple[State, State]:
        factor, inv_factor = self._ready()
        blas = target.vectorize
        drift_x = self._drift(state_x, factor, blas)
        drift_y = self._drift(state_y, factor, blas)
        # Whitened mean difference B^{-1}(mu_x - mu_y), which is also the reflection
        # direction in whitened coordinates.
        with np.errstate(over="ignore", invalid="ignore"):
            delta = matvec(inv_factor, state_x.x - state_y.x, blas=blas) + 0.5 * (
                drift_x - drift_y
            )
        z, identical, shift = _reflection(delta, draws, delta)
        with np.errstate(over="ignore", invalid="ignore"):
            residual_y = np.where(identical[:, None], z + delta, z - shift)
            x = state_x.x + matvec(factor, 0.5 * drift_x + z, blas=blas)
            y = np.where(
                identical[:, None],
                x,
                state_y.x + matvec(factor, 0.5 * drift_y + residual_y, blas=blas),
            )
        proposed_x, proposed_y = evaluate_pair(partial(evaluate_proposal, target), x, y, identical)
        log_u = draws.log_uniform()
        alpha_x = self._log_alpha(state_x, proposed_x, z, drift_x, factor, blas)
        alpha_y = self._log_alpha(state_y, proposed_y, residual_y, drift_y, factor, blas)
        return select(log_u < alpha_x, proposed_x, state_x), select(
            log_u < alpha_y, proposed_y, state_y
        )

    def __repr__(self) -> str:
        cov = "None" if self.cov is None else f"<{len(self.cov)}x{len(self.cov)}>"
        return f"TamedMALA(step_size={self.step_size}, cov={cov}, alpha={self.alpha})"
