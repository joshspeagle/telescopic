"""MALA with a coordinate-wise tamed drift."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from telescopic._types import FloatArray, real
from telescopic.kernels.base import State
from telescopic.kernels.mala import MALA
from telescopic.kernels.metropolis import LangevinProposal


# Spec R-KER-TMALA.
class TamedMALA(MALA):
    r"""MALA whose whitened drift is tamed coordinate by coordinate.

    With :math:`B = \epsilon C`, :math:`CC^\top = \Sigma` (``cov``) and the whitened drift
    :math:`h = B^\top\nabla\log\pi(x)`, each coordinate is replaced by

    .. math::
        \tilde h_i(x) = \frac{h_i}{1 + \alpha\lvert h_i\rvert},

    which is bounded by :math:`1/\alpha`, and the proposal is
    :math:`x' = x + B(\tilde h(x)/2 + z)`, a draw from
    :math:`q(\cdot \mid x) = \mathcal N(x + B\tilde h(x)/2, \epsilon^2\Sigma)`. The map
    :math:`\tilde h` is a deterministic function of the state, so the Metropolis-Hastings ratio
    with :math:`\log q(x \mid x') - \log q(x' \mid x)` keeps :math:`\pi` invariant, and
    the covariance does not depend on the state, so the reflection-maximal coupling with
    a shared uniform leaves each chain's transition that of this kernel and keeps met
    chains equal, as for :class:`~telescopic.kernels.MALA`. The taming follows the
    truncated drift of MALTA (Roberts & Tweedie 1996) and the coordinate-wise tamed
    Langevin schemes of Brosse et al. (2019), here with a Metropolis-Hastings
    correction.

    The taming stops a large gradient from throwing a proposal far into the tails, as
    near the neck of a funnel. It also shortens the drift where no gradient is large,
    so at a given step size its acceptance rate in high dimension is far below MALA's
    and tuning picks a smaller step. On a smooth target, MALA is the better choice. The
    taming acts on the coordinates of :math:`B^\top\nabla\log\pi`, so it depends on the
    order of the variables through the Cholesky factor :math:`C`.

    No proof of geometric ergodicity is known for this taming. On Neal's funnel
    (:func:`telescopic.examples.funnel`) neither this kernel nor MALA is geometrically
    ergodic, whatever the step size, ``alpha`` or ``cov``: their chains stick in the
    neck, the meeting times have heavy tails, and one replicate can hold most of the
    variance, so the error bars are not reliable at a practical number of replicates.
    There, sample the non-centered form through
    :class:`~telescopic.warps.ExponentialScaleWarp`.

    Parameters
    ----------
    step_size : float, optional
        :math:`\epsilon`. ``None`` leaves it to :meth:`~telescopic.kernels.Kernel.tune`,
        as for :class:`~telescopic.kernels.MALA`.
    cov : array_like, shape (d, d), optional
        :math:`\Sigma`. ``None`` leaves it to :meth:`~telescopic.kernels.Kernel.tune`, as
        for :class:`~telescopic.kernels.MALA`.
    alpha : float, default 0.5
        :math:`\alpha`, positive and finite. Smaller values approach MALA.

    Notes
    -----
    The draws, evaluations and cost of a step are those of
    :class:`~telescopic.kernels.MALA`, with :math:`O(d)` more work for the taming.

    Examples
    --------
    Tuning keeps ``alpha``:

    >>> from telescopic import examples, kernels, sample
    >>> example = examples.gaussian(2)
    >>> result = sample(
    ...     example.log_prob, example.initial, grad=example.grad,
    ...     kernel=kernels.TamedMALA(alpha=0.5), n_replicates=50, vectorize=True, rng=0,
    ... )
    >>> result.kernel.alpha
    0.5
    """

    _untuned = "TamedMALA needs step_size and cov; give them, or tune the kernel on a pilot run"

    def __init__(
        self,
        step_size: float | None = None,
        *,
        cov: npt.ArrayLike | None = None,
        alpha: float = 0.5,
    ) -> None:
        self.alpha = real("alpha", alpha, 0, np.inf)
        super().__init__(step_size, cov=cov)

    def _with_cov(self, cov: FloatArray) -> TamedMALA:
        return TamedMALA(self.step_size, cov=cov, alpha=self.alpha)

    def _langevin(self) -> LangevinProposal | None:
        if self._chol is None or self._inverse is None or self.step_size is None:
            return None
        proposal = _TamedLangevinProposal._trusted(
            self.step_size * self._chol, self._inverse / self.step_size
        )
        proposal.alpha = self.alpha
        return proposal

    def __repr__(self) -> str:
        cov = "None" if self.cov is None else f"<{len(self.cov)}x{len(self.cov)}>"
        return f"TamedMALA(step_size={self.step_size}, cov={cov}, alpha={self.alpha})"


class _TamedLangevinProposal(LangevinProposal):
    # Its own type, so that a coupling lists it by name (Coupling.supports).
    alpha: float

    def _drift(self, state: State, blas: bool) -> FloatArray:
        # h~_i = h_i / (1 + alpha |h_i|), whose limit where the denominator overflows is
        # sign(h_i) / alpha; a NaN stays NaN and fails the step.
        # In place: the temporaries of the plain expression cost more than the product
        # that gives h, for hundreds of rows.
        drift = super()._drift(state, blas)
        denominator = np.abs(drift)
        with np.errstate(over="ignore", invalid="ignore"):
            denominator *= self.alpha
            denominator += 1.0
            tamed: FloatArray = drift / denominator
        np.copysign(1.0 / self.alpha, drift, out=tamed, where=np.isinf(denominator))
        return tamed
