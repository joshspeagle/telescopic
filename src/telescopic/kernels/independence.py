"""Independence Metropolis-Hastings and its proposal distributions."""

from __future__ import annotations

import math
from typing import Any, Self, cast

import numpy as np
import numpy.typing as npt
from scipy.special import gammaln, logsumexp

from telescopic._linalg import covariance, inverse_lower, matvec
from telescopic._random import Draws
from telescopic._types import (
    FloatArray,
    ProposalDistribution,
    Seed,
    instance,
    integer,
    real,
    real_array,
    vector,
)
from telescopic.couplings import Shared
from telescopic.kernels.base import Kernel
from telescopic.kernels.metropolis import IndependenceProposal, MetropolisHastings
from telescopic.target import Target
from telescopic.tuning import PilotRun, TuningReport, laplace_covariance


class MultivariateT:
    r"""Multivariate Student-:math:`t` proposal with location ``mean``, scale ``cov``, ``df``.

    Draws use only normals: :math:`x = \mu + Cz/\sqrt{w/\nu}` with :math:`w` the sum of
    :math:`\nu` squared normals, so ``df`` is a positive integer. ``df=None`` gives the
    Gaussian :math:`\mathcal N(\mu, \Sigma)`.

    Parameters
    ----------
    mean : array_like, shape (d,)
        The location :math:`\mu`.
    cov : array_like, shape (d, d)
        Scale matrix; the covariance is ``cov * df / (df - 2)`` for ``df > 2``.
    df : int or None
        The degrees of freedom :math:`\nu`, a positive integer, or ``None``.
    """

    def __init__(self, mean: npt.ArrayLike, cov: npt.ArrayLike, df: int | None = 5) -> None:
        self.mean = vector("mean", mean)
        self.cov, self._chol = covariance("cov", cov, len(self.mean))
        expected = "a positive integer, or None for the Gaussian"
        self.df = None if df is None else integer("df", df, expected, minimum=1)
        self._inverse = inverse_lower(self._chol)
        self._log_det = 2.0 * np.log(np.diag(self._chol)).sum()
        if self.df is not None:
            # The Student-t normalizing constant, grouped as log_density adds it.
            d, nu = len(self.mean), self.df
            self._log_constant: float = (
                gammaln((nu + d) / 2)
                - gammaln(nu / 2)
                - 0.5 * (d * math.log(nu * math.pi) + self._log_det)
            )

    def sample(self, draws: Draws) -> FloatArray:
        """One draw per row of ``draws``; uses ``d + df`` normals per row.

        Parameters
        ----------
        draws : Draws
            The random numbers of ``n`` chains.

        Returns
        -------
        ndarray, shape (n, d)
        """
        z = draws.normal(len(self.mean))
        if self.df is not None:
            z = z / np.sqrt((draws.normal(self.df) ** 2).sum(axis=1) / self.df)[:, None]
        return self.mean + matvec(self._chol, z, blas=False)

    def rvs(self, *, random_state: np.random.Generator) -> FloatArray:
        """One draw, so that the proposal can serve as an initial distribution.

        Parameters
        ----------
        random_state : numpy.random.Generator
            The source of randomness.

        Returns
        -------
        ndarray, shape (d,)
        """
        z = random_state.standard_normal(len(self.mean))
        if self.df is not None:
            z = z / math.sqrt((random_state.standard_normal(self.df) ** 2).sum() / self.df)
        point: FloatArray = self.mean + self._chol @ z
        return point

    def log_density(self, x: FloatArray) -> FloatArray:
        """Normalized log-density at the rows of ``x``.

        Parameters
        ----------
        x : ndarray, shape (n, d)
            The points.

        Returns
        -------
        ndarray, shape (n,)
        """
        d = len(self.mean)
        centered = x - self.mean
        z = matvec(self._inverse, centered, blas=False)
        log_density: FloatArray
        if self.df is None:
            log_density = -0.5 * ((z**2).sum(axis=1) + self._log_det + d * math.log(2 * math.pi))
            return log_density
        nu = self.df
        # A squared distance beyond the float64 range is inf, or NaN where whitening
        # overflows to inf - inf, but the log-density is finite there. The sum of the
        # squared distances is finite only if each is.
        with np.errstate(over="ignore"):
            squared = (z**2).sum(axis=1)
            near = math.isfinite(squared.sum())
        log_kernel = np.log1p(squared / nu)
        if not near:
            # log1p(s / nu) = log s - log nu to within nu / s < 1e-307, and log s is
            # computed from the rows scaled by their largest coordinate. A row that is
            # not finite keeps its value.
            far = ~np.isfinite(squared) & np.isfinite(centered).all(axis=1)
            scale = np.abs(centered[far]).max(axis=1)
            whitened = matvec(self._inverse, centered[far] / scale[:, None], blas=False)
            log_kernel[far] = 2 * np.log(scale) + np.log((whitened**2).sum(axis=1)) - math.log(nu)
        log_density = self._log_constant - 0.5 * (nu + d) * log_kernel
        return log_density

    def __repr__(self) -> str:
        return f"MultivariateT(mean={self.mean.tolist()}, df={self.df})"


class MixtureStudentT:
    r"""Multimodal Student-:math:`t` (or Gaussian) mixture proposal for the independence kernel.

    The proposal density is the weighted sum of :math:`K`
    :class:`~telescopic.kernels.MultivariateT` components,

    .. math::

       q(x) = \sum_{j=1}^{K} w_j \, q_j(x),

    where :math:`w_j \ge 0`, :math:`\sum_j w_j = 1`, and each :math:`q_j` is a
    multivariate Student-:math:`t` distribution with location :math:`\mu_j`, scale matrix
    :math:`\Sigma_j`, and :math:`\nu` degrees of freedom (or a Gaussian when
    ``df=None``). Draws select a component with one uniform and sample from it using
    standard normals only, so every row uses 1 uniform and ``d + df`` normals (or ``d``
    normals when ``df=None``).

    Parameters
    ----------
    means : array_like, shape (k, d)
        Component locations :math:`\mu_1, \dots, \mu_K`, finite, with ``k >= 1`` and
        ``d >= 1``.
    covs : array_like, shape (k, d, d)
        Symmetric positive-definite scale matrices :math:`\Sigma_1, \dots, \Sigma_K`.
    weights : array_like, shape (k,), optional
        Non-negative mixture weights with a finite positive sum, normalized internally.
        Uniform weights are used when omitted.
    df : int or None
        The degrees of freedom :math:`\nu`, a positive integer, or ``None`` for a
        Gaussian mixture.

    Examples
    --------
    Build a two-component proposal covering two separated modes and pass it directly to
    :class:`~telescopic.kernels.Independence`:

    >>> from telescopic import examples, kernels, sample
    >>> example = examples.mixture()
    >>> proposal = kernels.MixtureStudentT(
    ...     means=[[-4.0], [4.0]],
    ...     covs=[[[1.5]], [[1.5]]],
    ...     weights=[0.5, 0.5],
    ...     df=5,
    ... )
    >>> result = sample(
    ...     example.log_prob, example.initial, kernel=kernels.Independence(proposal),
    ...     n_replicates=50, vectorize=True, rng=0,
    ... )
    >>> len(proposal.components), result.tuning is None
    (2, True)
    """

    def __init__(
        self,
        means: npt.ArrayLike,
        covs: npt.ArrayLike,
        weights: npt.ArrayLike | None = None,
        df: int | None = 5,
    ) -> None:
        means_array = _locations("means", means)
        k, d = means_array.shape
        covs_array = real_array("covs", covs, "real numbers of shape (k, d, d)")
        if covs_array.ndim != 3 or covs_array.shape != (k, d, d):
            raise ValueError(f"covs must have shape {(k, d, d)}, not {covs_array.shape}")
        expected = "a positive integer, or None for the Gaussian"
        self.df = None if df is None else integer("df", df, expected, minimum=1)
        components: list[MultivariateT] = []
        for i in range(k):
            try:
                component = MultivariateT(means_array[i], covs_array[i], df=self.df)
            except ValueError as error:
                raise ValueError(f"covs[{i}]: {error}") from None
            components.append(component)
        self.components = tuple(components)
        self.means = np.stack([component.mean for component in self.components])
        self.covs = np.stack([component.cov for component in self.components])
        self._set_weights(np.full(k, 1.0 / k) if weights is None else weights)

    def _set_weights(self, weights: npt.ArrayLike) -> None:
        raw = real_array("weights", weights, "real numbers, one per component")
        with np.errstate(over="ignore", invalid="ignore"):
            total = raw.sum()
        if raw.shape != (len(self.components),) or not (np.all(raw >= 0) and 0 < total < np.inf):
            raise ValueError(
                "weights must be one finite, non-negative number per component, not all "
                "zero, with a finite sum"
            )
        self.weights: FloatArray = raw / total
        self.mean: FloatArray = np.einsum("k,kd->d", self.weights, self.means)
        # Rounding can leave the last cumulative weight below 1, so sample clamps to the
        # last component of positive weight.
        self._last = int(np.nonzero(self.weights)[0][-1])
        self._cumulative: FloatArray = np.cumsum(self.weights)
        self._active = tuple(
            (i, math.log(float(weight)), component)
            for i, (weight, component) in enumerate(
                zip(self.weights, self.components, strict=True)
            )
            if weight > 0.0
        )

    @classmethod
    def from_modes(
        cls,
        target: Target,
        modes: npt.ArrayLike,
        *,
        covs: npt.ArrayLike | None = None,
        df: int | None = 5,
        scale: float = 1.25,
        weight_floor: float = 0.1,
    ) -> Self:
        r"""Build a Laplace-weighted mixture proposal from known modes of ``target``.

        Each mode :math:`m_j` with local covariance :math:`\Sigma_j` gets the Laplace
        approximation of its mass, up to a factor :math:`(2\pi)^{d/2}` common to all
        modes,

        .. math::

           \log Z_j = \log\pi(m_j) + \frac{1}{2}\log\det\Sigma_j + \text{const},

        and the weights blend the normalized Laplace weights of the :math:`K` modes with a
        uniform floor :math:`\varphi` (``weight_floor``) so that every mode stays
        reachable:

        .. math::

           w_j = (1 - \varphi)\,\frac{Z_j}{\sum_{l=1}^{K} Z_l} + \frac{\varphi}{K}.

        Component :math:`j` is a Student-:math:`t` (or Gaussian) located at :math:`m_j`
        with scale matrix ``scale * covs[j]``. When ``covs`` is ``None``,
        :math:`\Sigma_j` is the inverse of the negative Hessian of :math:`\log\pi` at
        :math:`m_j`, from central differences of ``target``'s gradient with the step
        :math:`\varepsilon_\mathrm{mach}^{1/3}\max(1, |m_{ji}|)` along coordinate :math:`i`
        (:math:`\varepsilon_\mathrm{mach}` the float64 machine epsilon), exact for a
        Gaussian mode.
        This costs :math:`2d` gradient evaluations per mode.

        The modes must be local maxima of :math:`\pi` in the interior of its support,
        such as an optimizer's results, and must be fixed before the run from
        information independent of its random numbers: the estimates are then unbiased
        for any proposal, and the approximation affects only how fast pairs meet. A mode
        the list misses gets only the tails of the other components.

        Parameters
        ----------
        target : Target
            The target distribution, which must provide ``log_prob``, and a gradient
            when ``covs`` is ``None``.
        modes : array_like, shape (k, d)
            Locations of the modes, finite, with ``k >= 1`` and ``d >= 1``; each must
            have finite target log-density.
        covs : array_like, shape (k, d, d), optional
            Local covariance matrix of each mode. Estimated from the gradient when
            ``None``; pass it when the target has no gradient, or when a mode's width
            along a coordinate is far from :math:`\max(1, |m_{ji}|)`, the scale of the
            difference step.
        df : int or None
            Degrees of freedom for each component, or ``None`` for a Gaussian mixture.
        scale : float
            Positive multiplier applied to each local covariance to form the proposal's
            scale matrix.
        weight_floor : float
            Uniform weight floor :math:`\varphi` in ``[0, 1]``. ``0`` gives pure Laplace
            weights and ``1`` gives uniform weights.

        Returns
        -------
        MixtureStudentT

        Raises
        ------
        ValueError
            If the negative Hessian at a mode is not finite or not positive definite,
            as at a saddle point or a mode on the edge of the support (pass ``covs``);
            if ``covs`` is ``None`` and the target has no gradient; if the target's
            log-density is ``-inf`` at a mode; or if an argument is out of range.
        TypeError
            If ``target`` is not a :class:`~telescopic.Target`, or an argument has the
            wrong type.

        Examples
        --------
        Construct a Laplace-weighted proposal from the two modes of the bimodal example
        target:

        >>> from telescopic import Target, examples, kernels
        >>> example = examples.mixture()
        >>> target = Target(example.log_prob, grad=example.grad, vectorize=True)
        >>> proposal = kernels.MixtureStudentT.from_modes(target, [[-4.0], [4.0]])
        >>> proposal.weights.shape, proposal.df
        ((2,), 5)
        """
        instance("target", target, Target)
        if not target.has_log_prob:
            raise ValueError("target must have a log_prob to build a proposal from modes")
        modes_array = _locations("modes", modes)
        scale = real("scale", scale, 0.0, np.inf)
        weight_floor = real(
            "weight_floor", weight_floor, 0.0, 1.0, closed_low=True, closed_high=True
        )
        if df is not None:
            integer("df", df, "a positive integer, or None for the Gaussian", minimum=1)
        if covs is None and not target.has_grad:
            raise ValueError("covs is required when target has no gradient")
        mode_log_probs = target.log_prob(modes_array)
        finite = np.isfinite(mode_log_probs)
        if not finite.all():
            row = int(np.argmin(finite))
            raise ValueError(
                f"target log_prob is -inf at modes[{row}] = {modes_array[row].tolist()}"
            )
        if covs is None:
            local_covs = np.empty((len(modes_array), modes_array.shape[1], modes_array.shape[1]))
            for j, mode in enumerate(modes_array):
                try:
                    local_covs[j] = laplace_covariance(target, mode)
                except ValueError as error:
                    raise ValueError(f"modes[{j}]: {error}; pass covs") from None
        else:
            local_covs = real_array("covs", covs, "real numbers of shape (k, d, d)")
        with np.errstate(over="ignore"):
            proposal = cls(modes_array, scale * local_covs, df=df)
        # log det(scale * Sigma_j) differs from log det(Sigma_j) by d log(scale), the same
        # for every mode, so it cancels in the normalized weights.
        log_evidence = mode_log_probs + 0.5 * np.array(
            [component._log_det for component in proposal.components]
        )
        laplace = np.exp(log_evidence - logsumexp(log_evidence))
        proposal._set_weights((1.0 - weight_floor) * laplace + weight_floor / len(laplace))
        return proposal

    def sample(self, draws: Draws) -> FloatArray:
        """One draw per row of ``draws``; uses 1 uniform and ``d + df`` normals per row.

        Parameters
        ----------
        draws : Draws
            The random numbers of ``n`` chains.

        Returns
        -------
        ndarray, shape (n, d)
        """
        d = len(self.mean)
        u = draws.uniform()
        index = np.minimum(np.searchsorted(self._cumulative, u, side="right"), self._last)
        z = draws.normal(d)
        if self.df is not None:
            z = z / np.sqrt((draws.normal(self.df) ** 2).sum(axis=1) / self.df)[:, None]
        out = np.empty((len(u), d), dtype=np.float64)
        for k, _, component in self._active:
            rows = index == k
            if rows.any():
                out[rows] = component.mean + matvec(component._chol, z[rows], blas=False)
        return out

    def rvs(self, *, random_state: np.random.Generator) -> FloatArray:
        """One draw, so that the proposal can serve as an initial distribution.

        Parameters
        ----------
        random_state : numpy.random.Generator
            The source of randomness.

        Returns
        -------
        ndarray, shape (d,)
        """
        index = int(np.searchsorted(self._cumulative, random_state.random(), side="right"))
        return self.components[min(index, self._last)].rvs(random_state=random_state)

    def log_density(self, x: FloatArray) -> FloatArray:
        """Normalized log-density at the rows of ``x``.

        Parameters
        ----------
        x : ndarray, shape (n, d)
            The points.

        Returns
        -------
        ndarray, shape (n,)
        """
        if len(x) == 0:
            return np.empty(0, dtype=np.float64)
        if not np.isfinite(x).all():
            out = np.full(len(x), -np.inf, dtype=np.float64)
            out[np.isnan(x).any(axis=1)] = np.nan
            finite = np.isfinite(x).all(axis=1)
            if finite.any():
                out[finite] = self._finite_log_density(x[finite])
            return out
        return self._finite_log_density(x)

    def _finite_log_density(self, x: FloatArray) -> FloatArray:
        log_terms = np.column_stack(
            [log_weight + component.log_density(x) for _, log_weight, component in self._active]
        )
        result: FloatArray = np.asarray(logsumexp(log_terms, axis=1), dtype=np.float64)
        return result

    def __repr__(self) -> str:
        return (
            f"MixtureStudentT(n_components={len(self.components)}, "
            f"ndim={len(self.mean)}, df={self.df})"
        )


def _locations(name: str, values: npt.ArrayLike) -> FloatArray:
    array = real_array(name, values, "real numbers of shape (k, d)")
    if array.ndim != 2 or array.size == 0:
        raise ValueError(
            f"{name} must have shape (k, d) with k >= 1 and d >= 1, not {array.shape}"
        )
    finite = np.isfinite(array).all(axis=1)
    if not finite.all():
        row = int(np.argmin(finite))
        raise ValueError(f"{name} must be finite, but row {row} is {array[row].tolist()}")
    return array


# Spec R-KER-IMH; the tuned proposal is that of spec section 5.6 and D-25.
class Independence(MetropolisHastings):
    r"""Independence Metropolis-Hastings.

    A proposal :math:`x' \sim q` is accepted when
    :math:`\log u < [\log\pi(x') - \log q(x')] - [\log\pi(x) - \log q(x)]`. The weight
    :math:`\pi/q` is 0 wherever :math:`\pi` is 0, even where :math:`q` is 0 too, so a chain
    at zero density accepts any proposal of finite density, as random-walk Metropolis
    does. A proposal where :math:`q` is 0 is rejected, even where :math:`\pi` is not:
    ``sample`` drew a point that ``log_density`` gives no mass, such as a draw clipped onto
    the edge of an open support. The coupled step shares the proposal and :math:`u`
    between the chains, which is a maximal kernel coupling (O'Leary, Wang & Jacob 2021):
    a pair meets when both chains accept. It is a
    :class:`~telescopic.kernels.MetropolisHastings` with an
    :class:`~telescopic.kernels.IndependenceProposal` and
    :class:`~telescopic.couplings.Shared`.

    Parameters
    ----------
    proposal : object, optional
        Any object with ``sample(draws)`` and ``log_density(x)``, the normalized density of
        what ``sample`` draws, positive wherever ``sample`` can land. A NaN or ``+inf``
        log-density raises ``ValueError`` with the point. Its ``mean``, if it has one that
        is not a method, fixes the dimension. ``None`` leaves the kernel untuned:
        :meth:`~telescopic.kernels.Kernel.tune` fits a Student-:math:`t_5` located at the
        mean of adaptive Metropolis pilot chains, with their covariance as its scale
        matrix. Its report gives the largest weight
        :math:`\pi/q` of the pilot's draws relative to their median.

    Notes
    -----
    A step and a coupled step use what the proposal's ``sample`` uses (``d + df``
    normals for :class:`MultivariateT`, ``d`` with ``df=None``) and 1 uniform. Each
    evaluates the proposal's ``log_density`` once, at the proposals and at the chains
    whose cached value of :math:`\log q` is missing or was computed at another point
    (:class:`~telescopic.kernels.IndependenceProposal`): ``n`` rows when the kernel
    alone moves the chains.

    The proposal must be positive wherever the target is. The kernel never moves a chain
    to where :math:`q` is 0, so, used alone, a proposal that misses part of the target's
    support never reaches that part, and the estimates are biased from any start, without
    a warning. A chain at a point where the target is positive and the proposal is 0
    rejects every proposal.

    Meeting times are geometric only when the weights :math:`\pi/q` are bounded; a
    proposal with lighter tails than the target gives heavy-tailed meeting times. A run
    then usually gives too little mass to the region where :math:`\pi/q` is large, with
    error bars that are too small and often without a warning.

    A tuned proposal covers only the modes that the pilot chains reached. On a target with
    well-separated modes, the chains can settle in one mode, and pairs then meet quickly
    in it: the estimates can be confidently wrong, and the pilot's agreeing chains raise
    no warning. Give ``proposal`` explicitly to cover modes that are known.

    Examples
    --------
    A proposal given explicitly, here a Student-:math:`t` whose scale matrix is twice the
    target's covariance, leaves nothing to tune, so the run has no tuning report:

    >>> from telescopic import examples, kernels, sample
    >>> example = examples.gaussian(2)
    >>> proposal = kernels.MultivariateT(example.mean, 2 * example.cov)
    >>> kernel = kernels.Independence(proposal)
    >>> result = sample(
    ...     example.log_prob, example.initial, kernel=kernel,
    ...     n_replicates=50, vectorize=True, rng=0,
    ... )
    >>> result.tuning is None
    True
    """

    _untuned = "Independence needs a proposal; give one, or tune the kernel"

    def __init__(self, proposal: ProposalDistribution | None = None) -> None:
        super().__init__(None if proposal is None else IndependenceProposal(proposal), Shared())

    @property
    def proposal(self) -> ProposalDistribution | None:
        """The proposal distribution :math:`q` as it was given, or ``None`` while untuned.

        It is read-only: tuning builds a new kernel.

        Returns
        -------
        object or None
        """
        if self._proposal is None:
            return None
        return cast(IndependenceProposal, self._proposal).distribution

    def _tuned(
        self, target: Target, initial: Any, pilot: PilotRun, rng: Seed
    ) -> tuple[Kernel, TuningReport]:
        proposal = MultivariateT(pilot.mean, pilot.cov, df=5)  # D-25's t_5, whatever the default
        draws = pilot.samples.reshape(-1, pilot.samples.shape[2])
        log_weights = pilot.log_prob.ravel() - proposal.log_density(draws)
        ratio = float(np.exp(np.max(log_weights) - np.median(log_weights)))
        return Independence(proposal), pilot.report(max_weight_ratio=ratio)

    def __repr__(self) -> str:
        return f"Independence(proposal={self.proposal!r})"
