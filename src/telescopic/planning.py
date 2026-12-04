"""Geometry-aware automatic sampling planner for coupled MCMC."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from telescopic import engine
from telescopic._random import (
    PILOT,
    TUNING,
    Streams,
    namespace_seed,
    replicate_generator,
    root_seed,
)
from telescopic._types import (
    Distribution,
    FloatArray,
    Seed,
    flag,
    instance,
    integer,
)
from telescopic.control_variates import (
    apply_control_variates,
    make_stein_field,
    pushforward_stein_field,
    stein_basis,
)
from telescopic.initial import Empirical, Normal, StudentT, as_initial, draw
from telescopic.kernels import (
    MALA,
    Independence,
    Kernel,
    Mixture,
    MixtureStudentT,
    MultivariateT,
    RandomWalk,
    TamedMALA,
)
from telescopic.results import Estimate, Result
from telescopic.target import Target
from telescopic.tuning import find_modes, laplace_covariance, scan_step_size
from telescopic.warps import (
    ExponentialScaleWarp,
    PolynomialShearWarp,
    Pullback,
    Warp,
    _PullbackTarget,
    detect_exponential_warp,
    detect_polynomial_shear,
)

__all__ = [
    "SamplingPlan",
    "plan_sampler",
    "pushforward_warp_stein_field",
]

SteinField = Callable[[FloatArray], tuple[FloatArray, FloatArray]]


@dataclass(frozen=True)
class SamplingPlan:
    r"""A frozen, geometry-aware sampling plan for coupled MCMC.

    Returned by :func:`~telescopic.planning.plan_sampler`, a plan holds a tuned coupled
    kernel, an initial distribution, calibrated averaging window settings ``(k, m, lag)``,
    any detected diffeomorphism or modes, and a matching Stein vector field for unbiased
    cross-fitted control variates. All fields are fixed before the main sampling run so
    that replicates executed from the plan remain unbiased.

    Attributes
    ----------
    kernel : Kernel
        Tuned coupled kernel ready for :func:`telescopic.engine.run` or
        :func:`telescopic.sample`.
    initial : object
        Initial distribution with ``rvs(random_state=generator)``.
    k : int
        Start of the telescoping averaging window, non-negative.
    m : int
        End of the telescoping averaging window, at least ``k``.
    lag : int
        Coupling lag :math:`L`, positive.
    strategy : str
        Selected geometry branch: one of ``"warped_exponential"``, ``"warped_shear"``,
        ``"multimodal"``, ``"unimodal"``, ``"tamed"``, or ``"random_walk"``.
    warp : Warp or None
        Detected diffeomorphic coordinate map, or ``None`` when unwarped.
    modes : ndarray of shape (K, d) or None
        Confirmed target modes in descending order of Laplace evidence, or ``None`` when
        mode optimization was skipped.
    stein_field : callable or None
        Stein vector field ``phi_and_div(points)`` in target coordinates for
        :func:`telescopic.control_variates.stein_basis`, or ``None`` when ``target`` has
        no gradient.
    allow_unbounded_poly : bool
        Whether unbounded quadratic and cubic polynomial basis functions were enabled in
        ``stein_field``.
    notes : tuple of str
        Short diagnostic notes summarizing the planner's decisions.
    """

    kernel: Kernel
    initial: Distribution
    k: int
    m: int
    lag: int
    strategy: str
    warp: Warp | None = None
    modes: FloatArray | None = None
    stein_field: SteinField | None = None
    allow_unbounded_poly: bool = True
    notes: tuple[str, ...] = ()

    def run(
        self,
        target: Target,
        n_replicates: int,
        *,
        rng: Seed = None,
        max_iter: int | None = None,
        thin: int = 1,
        keep: int | None = None,
        lanes: int = 256,
    ) -> Result:
        """Run coupled replicates under this frozen plan and return a result.

        Parameters
        ----------
        target : Target
            Target distribution to sample.
        n_replicates : int
            Number of independent coupled replicates, at least 2.
        rng : None, int, numpy.random.SeedSequence or numpy.random.Generator
            Root seed for the sampling replicates; must be independent of the seed passed
            to :func:`~telescopic.planning.plan_sampler` to preserve exact unbiasedness.
        max_iter : int, optional
            Optional iteration ceiling per replicate; ``None`` runs until every pair meets.
        thin : int
            Averaging stride within ``[k, m]``, at least 1.
        keep : int, optional
            Number of replicates whose signed measures are stored; ``None`` stores all.
        lanes : int
            Maximum number of replicates advanced together in lockstep, at least 1.

        Returns
        -------
        Result
            Sampling result carrying the signed measures and meeting times.
        """
        instance("target", target, Target)
        n_rep = integer("n_replicates", n_replicates, minimum=2)
        replicates = engine.run(
            target,
            self.kernel,
            self.initial,
            range(n_rep),
            k=self.k,
            m=self.m,
            lag=self.lag,
            thin=thin,
            max_iter=max_iter,
            rng=rng,
            keep=keep,
            lanes=lanes,
        )
        return Result(replicates, kernel=self.kernel, initial=self.initial)

    def estimate(
        self,
        target: Target,
        result: Result,
        h: Callable[[FloatArray], npt.ArrayLike],
        *,
        n_folds: int = 4,
        level: float = 0.95,
    ) -> Estimate:
        """Estimate an expectation from ``result`` using this plan's Stein control variates.

        Falls back to :meth:`telescopic.Result.estimate` without control variates when
        ``stein_field`` is ``None`` or ``target`` has no gradient.

        Parameters
        ----------
        target : Target
            Target distribution matching ``result``.
        result : Result
            Completed sampling result with stored signed measures.
        h : callable
            Test function mapping points of shape ``(n, d)`` to values of shape ``(n,)``
            or ``(n, p)``.
        n_folds : int
            Number of cross-fitting folds, with ``2 <= n_folds <= result.n_kept``.
        level : float
            Confidence level of the returned interval, in ``(0, 1)``.

        Returns
        -------
        Estimate
            Unbiased estimate with cross-fitted Stein control variates applied when
            available.
        """
        instance("target", target, Target)
        instance("result", result, Result)
        base = result.estimate(h, level=level)
        if self.stein_field is None or not target.has_grad:
            return base
        z = stein_basis(target, result.measure, self.stein_field)
        return apply_control_variates(base.replicates, z, n_folds=n_folds, level=level)

    def __repr__(self) -> str:
        warp_part = "" if self.warp is None else f", warp={self.warp!r}"
        return (
            f"SamplingPlan(strategy={self.strategy!r}, k={self.k}, m={self.m}, "
            f"lag={self.lag}, kernel={self.kernel!r}{warp_part})"
        )


def pushforward_warp_stein_field(
    warp: Warp,
    field_u: SteinField,
) -> SteinField:
    r"""Push a Stein vector field in unwarped coordinates forward through a built-in warp.

    Bridges :class:`~telescopic.warps.ExponentialScaleWarp` and
    :class:`~telescopic.warps.PolynomialShearWarp` to
    :func:`telescopic.control_variates.pushforward_stein_field` using their exact
    Jacobians :math:`J_T(u)` and Liouville divergence terms:

    .. math::

        \phi(x) = J_T(u)\,\psi(u), \qquad
        \nabla_x \cdot \phi(x)
        = \nabla_u \cdot \psi(u) + \psi(u) \cdot \nabla_u \log \lvert \det J_T(u) \rvert,

    where :math:`u = T^{-1}(x)`. For :class:`~telescopic.warps.PolynomialShearWarp`, the
    Jacobian is unit triangular so :math:`\nabla_u \log \lvert \det J_T(u) \rvert = 0`;
    for :class:`~telescopic.warps.ExponentialScaleWarp`, the Liouville term adds
    :math:`\psi_c(u)\sum_{j \neq c} \gamma_j`.

    Parameters
    ----------
    warp : Warp
        An :class:`~telescopic.warps.ExponentialScaleWarp` or
        :class:`~telescopic.warps.PolynomialShearWarp` diffeomorphism :math:`x = T(u)`.
    field_u : callable
        Stein vector field in :math:`u`-space mapping ``u`` of shape ``(n, d)`` to
        ``(psi, div_psi)`` of shapes ``(n, q, d)`` and ``(n, q)``, such as the output of
        :func:`telescopic.control_variates.make_stein_field`.

    Returns
    -------
    callable
        A Stein vector field ``phi_and_div(points)`` in target coordinates :math:`x`,
        returning ``(phi, div_phi)`` of shapes ``(n, q, d)`` and ``(n, q)``.

    Raises
    ------
    TypeError
        If ``warp`` is not a supported :class:`~telescopic.warps.Warp` subclass or
        ``field_u`` is not callable.

    Examples
    --------
    Push a two-dimensional Stein field forward through a quadratic banana shear:

    >>> import numpy as np
    >>> from telescopic.control_variates import make_stein_field
    >>> from telescopic.planning import pushforward_warp_stein_field
    >>> from telescopic.warps import PolynomialShearWarp
    >>> warp = PolynomialShearWarp({1: {0: (1.0, 2.0)}}, shifts=[1.0, 1.0])
    >>> field_u = make_stein_field([0.0, 0.0], np.eye(2), max_features=4)
    >>> field_x = pushforward_warp_stein_field(warp, field_u)
    >>> phi, div_phi = field_x(np.array([[1.0, 1.0], [1.5, 2.25]]))
    >>> phi.shape, div_phi.shape
    ((2, 4, 2), (2, 4))
    """
    instance("warp", warp, Warp)
    if not callable(field_u):
        raise TypeError(f"field_u must be callable, not {type(field_u).__name__}")

    if isinstance(warp, ExponentialScaleWarp):
        driver = warp.driver
        gamma = warp.gamma.copy()
        shifts = warp.shifts.copy()
        sum_gamma = float(np.sum(gamma))

        def _push_exponential(
            u: FloatArray,
            psi: FloatArray,
            div_psi: FloatArray,
        ) -> tuple[FloatArray, FloatArray]:
            u_drv = u[:, driver] - shifts[driver]
            with np.errstate(over="ignore", invalid="ignore"):
                scale = np.exp(u_drv[:, None] * gamma[None, :])
                # (u - s) * scale equals x - s on every non-driver axis, and gamma[driver] == 0.
                shifted_scaled = gamma[None, :] * (u - shifts[None, :]) * scale
                phi: FloatArray = (
                    psi * scale[:, None, :]
                    + psi[:, :, driver : driver + 1] * shifted_scaled[:, None, :]
                )
                div_phi: FloatArray = div_psi + psi[:, :, driver] * sum_gamma
            return phi, div_phi

        return pushforward_stein_field(field_u, warp.x_to_u, _push_exponential)

    if isinstance(warp, PolynomialShearWarp):
        edges = tuple(
            (child, parent, a, b)
            for child, parents in warp.coeffs.items()
            for parent, (a, b) in parents.items()
        )

        def _push_shear(
            u: FloatArray,
            psi: FloatArray,
            div_psi: FloatArray,
        ) -> tuple[FloatArray, FloatArray]:
            phi: FloatArray = psi.copy()
            with np.errstate(over="ignore", invalid="ignore"):
                for child, parent, a, b in edges:
                    deriv = 2.0 * a * u[:, parent] + b
                    phi[:, :, child] += deriv[:, None] * psi[:, :, parent]
            return phi, div_psi.copy()

        return pushforward_stein_field(field_u, warp.x_to_u, _push_shear)

    raise TypeError(
        "pushforward_warp_stein_field supports ExponentialScaleWarp and PolynomialShearWarp, "
        f"not {type(warp).__name__}; use telescopic.control_variates.pushforward_stein_field "
        "for custom warps"
    )


def plan_sampler(
    target: Target,
    initial: Any,
    rng: Seed = None,
    *,
    max_modes: int = 6,
    pilot_replicates: int = 16,
    pilot_max_iter: int = 500,
    detect_warps: bool = True,
) -> SamplingPlan:
    r"""Build a geometry-aware coupled MCMC sampling plan for ``target``.

    Inspects the local and global geometry of ``target`` from draws of ``initial`` using
    independent planning streams derived from ``rng`` and selects one of four gradient
    branches (or an automatically tuned random walk when ``target`` has no gradient):

    1. **Exponential-scale warp** (``"warped_exponential"``): probes initial draws with
       :func:`telescopic.warps.detect_exponential_warp` before any mode optimization so
       funnel necks cannot trap L-BFGS-B. Builds a pullback mixture of
       :class:`~telescopic.kernels.TamedMALA` and
       :class:`~telescopic.kernels.Independence` with a
       :class:`~telescopic.kernels.MultivariateT` proposal in unwarped coordinates, an
       :class:`~telescopic.initial.Empirical` initial distribution from short warmup
       chains, and a pushforward Stein vector field.
    2. **Polynomial-shear warp** (``"warped_shear"``): runs
       :func:`telescopic.tuning.find_modes` and
       :func:`telescopic.tuning.laplace_covariance`, probes curved ridges with
       :func:`telescopic.warps.detect_polynomial_shear`, refines the shear coefficients
       on short warmup draws, and builds the same pullback mixture and pushforward Stein
       field.
    3. **Multimodal** (``"multimodal"``): when multiple valley-separated modes carry
       non-negligible Laplace evidence, builds a ``0.55 / 0.45`` mixture of
       contraction-scanned :class:`~telescopic.kernels.MALA` and
       :class:`~telescopic.kernels.Independence` with a Laplace-weighted
       :class:`~telescopic.kernels.MixtureStudentT` proposal, a matching
       :class:`~telescopic.initial.StudentT` mixture initial distribution, and a bounded
       Stein vector field (``allow_unbounded_poly=False``).
    4. **Unimodal smooth** (``"unimodal"``): builds a Laplace-preconditioned,
       contraction-scanned :class:`~telescopic.kernels.MALA` kernel (mixed with a small
       :class:`~telescopic.kernels.Independence` Student-:math:`t` component for
       :math:`d \le 8`), a heavy-tailed :class:`~telescopic.initial.StudentT` initial
       distribution, and a multi-scale Stein vector field anchored at warmup quantiles.
    5. **Stiff or singular typical-set** (``"tamed"``): when mode optimization lands on a
       non-stationary, indefinite, or extreme-curvature neck (such as a hierarchical
       funnel singularity), avoids centering at the singular point, runs a short
       :class:`~telescopic.kernels.TamedMALA` warmup from ``initial`` to locate the
       typical set, scans :class:`~telescopic.kernels.TamedMALA` step sizes there, and
       builds a bounded Stein field.

    In every branch, a short lag-1 pilot run calibrates ``k`` and ``m``. Use a separate
    seed when running the returned :class:`~telescopic.planning.SamplingPlan` so that the
    plan is independent of the main replicates and estimates stay unbiased.

    Parameters
    ----------
    target : Target
        Target distribution with a log-density (``target.has_log_prob`` must be true).
    initial
        Initial distribution: an object with ``rvs(random_state=generator)``, a callable
        ``initial(rng)``, or an array of points of shape ``(n, d)``, as for
        :func:`telescopic.initial.as_initial`.
    rng : None, int, numpy.random.SeedSequence or numpy.random.Generator
        Root seed for all planning randomness (initial probes, mode optimization, warmup,
        step-size scan, and lag-1 pilot).
    max_modes : int
        Maximum number of modes sought by :func:`telescopic.tuning.find_modes`, at least
        1.
    pilot_replicates : int
        Number of lag-1 pilot pairs used to calibrate ``k`` and ``m``, at least 2.
    pilot_max_iter : int
        Iteration cap per lag-1 pilot pair, at least 2.
    detect_warps : bool
        Whether to probe for exponential-scale and polynomial-shear warps.

    Returns
    -------
    SamplingPlan
        Frozen plan carrying the selected kernel, initial distribution, ``k``, ``m``,
        ``lag``, strategy label, optional warp and modes, Stein field, and diagnostic
        notes.

    Raises
    ------
    TypeError
        If ``target`` is not a :class:`~telescopic.Target` or an argument has the wrong
        type.
    ValueError
        If ``target`` has no log-density, all initial draws have ``-inf`` log-density, or
        a numeric parameter is out of range.

    Examples
    --------
    Plan and run a coupled sampler on the two-dimensional banana target:

    >>> from telescopic import Target, examples
    >>> from telescopic.planning import plan_sampler
    >>> example = examples.banana()
    >>> target = Target(example.log_prob, grad=example.grad, vectorize=True)
    >>> plan = plan_sampler(target, example.initial, rng=0)
    >>> plan.strategy, plan.warp is not None
    ('warped_shear', True)
    >>> result = plan.run(target, 16, rng=1)
    >>> result.n_censored == 0
    True
    """
    instance("target", target, Target)
    if not target.has_log_prob:
        raise ValueError("plan_sampler requires a target with a log-density")
    max_modes = integer("max_modes", max_modes, minimum=1)
    pilot_replicates = integer("pilot_replicates", pilot_replicates, minimum=2)
    pilot_max_iter = integer("pilot_max_iter", pilot_max_iter, minimum=2)
    detect_warps = flag("detect_warps", detect_warps)

    root = root_seed(rng)
    dist = as_initial(initial)
    probe_rng = replicate_generator(root, TUNING, 0)
    first = draw(dist, probe_rng)
    d = len(first)
    n_starts = min(16, max(8, 2 * d))
    start_pts = np.asarray(
        [first, *(draw(dist, probe_rng, d) for _ in range(n_starts - 1))],
        dtype=np.float64,
    )
    init_lp = target.log_prob(start_pts)
    finite_mask = np.isfinite(init_lp)
    if not np.any(finite_mask):
        raise ValueError(
            "all initial draws had -inf log-density: start inside the support of the target"
        )
    finite_starts = start_pts[finite_mask]

    if not target.has_grad:
        tuned_rw, _ = RandomWalk().tune(target, dist, rng=namespace_seed(root, TUNING))
        k_val, m_val, pilot_note = _calibrate_window(
            target,
            tuned_rw,
            dist,
            d,
            pilot_replicates=pilot_replicates,
            pilot_max_iter=pilot_max_iter,
            rng=namespace_seed(root, PILOT),
            warped=False,
        )
        return SamplingPlan(
            kernel=tuned_rw,
            initial=dist,
            k=k_val,
            m=m_val,
            lag=1,
            strategy="random_walk",
            warp=None,
            modes=None,
            stein_field=None,
            allow_unbounded_poly=False,
            notes=("target has no gradient; using tuned RandomWalk", pilot_note),
        )

    # Probe exponential scaling before mode optimization so funnel necks never trap L-BFGS-B.
    if detect_warps and d >= 2:
        exp_warp = detect_exponential_warp(target, finite_starts)
        if exp_warp is not None:
            return _build_warped_plan(
                target,
                exp_warp,
                finite_starts,
                u_center=exp_warp.shifts.copy(),
                modes=None,
                strategy="warped_exponential",
                root=root,
                pilot_replicates=pilot_replicates,
                pilot_max_iter=pilot_max_iter,
            )

    var_init = np.var(finite_starts, axis=0) if len(finite_starts) > 1 else np.ones(d)
    max_safe_var = float(max(float(np.max(var_init)) * 4.0, 1e4))
    fallback_var = float(np.clip(float(np.median(var_init)), 0.5, max_safe_var))

    mode_seed = replicate_generator(root, TUNING, 1)
    raw_modes, raw_lps = find_modes(
        target,
        dist,
        rng=mode_seed,
        n_starts=n_starts,
        max_modes=max_modes,
        max_log_prob_drop=np.inf,
    )
    cov0, hess0 = laplace_covariance(
        target,
        raw_modes[0],
        max_var=max_safe_var,
        fallback_var=fallback_var,
    )

    # Check whether L-BFGS-B landed on a non-stationary, indefinite, or singular neck.
    neck_reason = _check_mode_singularity(target, raw_modes[0], cov0, hess0, var_init)
    if neck_reason is not None:
        return _build_tamed_plan(
            target,
            dist,
            finite_starts,
            reason=neck_reason,
            root=root,
            pilot_replicates=pilot_replicates,
            pilot_max_iter=pilot_max_iter,
        )

    # Probe quadratic ridges only for unimodal targets with positive diagonal curvature.
    if detect_warps and d >= 2 and len(raw_modes) == 1 and bool(np.all(np.diag(hess0) > 0.0)):
        shear_warp = detect_polynomial_shear(target, raw_modes[0], hess0, cov0)
        if shear_warp is not None:
            return _build_warped_plan(
                target,
                shear_warp,
                finite_starts,
                u_center=np.zeros(d, dtype=np.float64),
                modes=raw_modes,
                strategy="warped_shear",
                root=root,
                pilot_replicates=pilot_replicates,
                pilot_max_iter=pilot_max_iter,
            )

    return _build_unwarped_plan(
        target,
        raw_modes,
        raw_lps,
        cov0,
        max_safe_var=max_safe_var,
        fallback_var=fallback_var,
        root=root,
        pilot_replicates=pilot_replicates,
        pilot_max_iter=pilot_max_iter,
    )


def _check_mode_singularity(
    target: Target,
    mode: FloatArray,
    cov: FloatArray,
    hessian: FloatArray,
    var_init: FloatArray,
) -> str | None:
    d = len(mode)
    eigvals = np.linalg.eigvalsh(hessian)
    if float(eigvals[0]) <= 0.0:
        return f"indefinite Hessian at optimizer point (min eig={float(eigvals[0]):.2e})"
    scale_ref = float(np.median(np.maximum(var_init, 1e-6)))
    if float(eigvals[-1]) * scale_ref > 1e7:
        return f"extreme local curvature at optimizer point (max eig={float(eigvals[-1]):.2e})"
    lp, grad = target.log_prob_and_grad(mode[None, :])
    if not (np.isfinite(lp[0]) and np.all(np.isfinite(grad[0]))):
        return "non-finite log-density or gradient at optimizer point"
    with np.errstate(over="ignore", invalid="ignore"):
        w_sq = float(grad[0] @ cov @ grad[0])
    if not np.isfinite(w_sq) or math.sqrt(max(0.0, w_sq)) > 5.0 * math.sqrt(d):
        return f"non-stationary optimizer point (whitened |grad|={math.sqrt(max(0.0, w_sq)):.2g})"
    return None


def _build_tamed_plan(
    target: Target,
    initial: Distribution,
    finite_starts: FloatArray,
    *,
    reason: str,
    root: Any,
    pilot_replicates: int,
    pilot_max_iter: int,
) -> SamplingPlan:
    d = finite_starts.shape[1]
    notes: list[str] = [f"skipped Laplace centering ({reason}); using typical-set TamedMALA"]
    init_var = np.var(finite_starts, axis=0) if len(finite_starts) > 1 else np.ones(d)
    init_cov = _ensure_spd(np.diag(np.maximum(init_var, 1e-4)), min_var=1e-4, max_var=1e4)

    warm_rng = replicate_generator(root, TUNING, 10)
    n_warm = 32
    warm_pts = np.asarray([draw(initial, warm_rng, d) for _ in range(n_warm)], dtype=np.float64)
    warm_lp = target.log_prob(warm_pts)
    bad = ~np.isfinite(warm_lp)
    if bad.any():
        pick = warm_rng.integers(0, len(finite_starts), size=int(bad.sum()))
        warm_pts[bad] = finite_starts[pick]

    alpha_val = 0.5
    warm_eps = float(1.15 * (d ** (-1.0 / 6.0)))
    warm_kernel = TamedMALA(warm_eps, cov=init_cov, alpha=alpha_val)
    state_w = warm_kernel.init_state(target, warm_pts)
    warm_draws = _make_streams(root, 20, n_warm)
    x_samples: list[FloatArray] = []
    for step_idx in range(25):
        state_w, _ = warm_kernel.step(target, state_w, warm_draws)
        if step_idx >= 5 and np.all(np.isfinite(state_w.x)):
            x_samples.append(state_w.x.copy())

    all_x_warm = np.vstack(x_samples) if x_samples else warm_pts
    mean_warm = np.mean(all_x_warm, axis=0)
    if d <= 16 and len(all_x_warm) >= 2 * d:
        emp_cov = np.atleast_2d(np.cov(all_x_warm, rowvar=False))
        cov_warm = _ensure_spd(0.85 * emp_cov + 0.15 * init_cov, min_var=1e-4, max_var=1e4)
    else:
        emp_diag = np.diag(np.maximum(np.var(all_x_warm, axis=0), 1e-4))
        cov_warm = _ensure_spd(0.85 * emp_diag + 0.15 * init_cov, min_var=1e-4, max_var=1e4)

    final_init = Empirical(all_x_warm)
    scan_seed = replicate_generator(root, TUNING, 60)
    best_eps = scan_step_size(
        lambda eps: TamedMALA(eps, cov=cov_warm, alpha=alpha_val),
        target,
        final_init,
        cov_warm,
        rng=scan_seed,
        n_pairs=8,
        n_steps=8,
    )
    notes.append(f"selected typical-set TamedMALA step_size={best_eps:.4g}, alpha={alpha_val:g}")

    tamed_k = TamedMALA(best_eps, cov=cov_warm, alpha=alpha_val)
    final_kernel: Kernel
    if d <= 16:
        indep_k = Independence(MultivariateT(mean_warm, 1.3 * cov_warm, df=5))
        final_kernel = Mixture([tamed_k, indep_k], [0.85, 0.15])
    else:
        final_kernel = tamed_k

    k_val, m_val, pilot_note = _calibrate_window(
        target,
        final_kernel,
        final_init,
        d,
        pilot_replicates=pilot_replicates,
        pilot_max_iter=pilot_max_iter,
        rng=namespace_seed(root, PILOT),
        warped=False,
    )
    notes.append(pilot_note)

    q50 = np.quantile(all_x_warm, 0.50, axis=0)
    q90 = np.quantile(all_x_warm, 0.90, axis=0)
    stein_field = make_stein_field(
        mean_warm,
        cov_warm,
        quantiles=(q50, q90),
        allow_unbounded_poly=False,
    )

    return SamplingPlan(
        kernel=final_kernel,
        initial=final_init,
        k=k_val,
        m=m_val,
        lag=1,
        strategy="tamed",
        warp=None,
        modes=None,
        stein_field=stein_field,
        allow_unbounded_poly=False,
        notes=tuple(notes),
    )


def _ensure_spd(matrix: FloatArray, *, min_var: float = 1e-6, max_var: float = 1e6) -> FloatArray:
    sym = 0.5 * (matrix + matrix.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    clipped = np.clip(eigvals, min_var, max_var)
    spd: FloatArray = (eigvecs * clipped) @ eigvecs.T
    spd = 0.5 * (spd + spd.T)
    try:
        np.linalg.cholesky(spd)
    except np.linalg.LinAlgError:
        spd = spd + min_var * np.eye(len(spd), dtype=np.float64)
    return spd


def _make_streams(root: Any, base_index: int, n_lanes: int) -> Any:
    streams = Streams(n_lanes)
    for lane in range(n_lanes):
        streams.assign(lane, replicate_generator(root, TUNING, base_index + lane))
    return streams.view(np.arange(n_lanes))


def _refine_shear_warp(
    warp: PolynomialShearWarp,
    mode: FloatArray,
    all_x_warm: FloatArray,
) -> tuple[PolynomialShearWarp, bool]:
    # Fit each child jointly against its parents in topological order using ridge regression.
    d = warp.ndim
    u_ref = all_x_warm - mode[None, :]
    refined_coeffs: dict[int, dict[int, tuple[float, float]]] = {}
    refined_shifts = mode.copy()
    any_refined = False

    for child in warp.topo_order:
        parents = warp.coeffs.get(child)
        if not parents:
            continue
        parent_ids = list(parents.keys())
        cols: list[FloatArray] = []
        for pid in parent_ids:
            u_p = u_ref[:, pid]
            cols.append(u_p**2)
            cols.append(u_p)
        cols.append(np.ones(len(all_x_warm), dtype=np.float64))
        mat_x = np.column_stack(cols)
        y_j = all_x_warm[:, child] - mode[child]
        with np.errstate(over="ignore", invalid="ignore"):
            xtx = mat_x.T @ mat_x
            reg = 1e-4 * float(np.trace(xtx)) + 1e-8
            if not (np.all(np.isfinite(xtx)) and np.isfinite(reg)):
                refined_coeffs[child] = dict(parents)
                continue
            try:
                sol = np.linalg.solve(
                    xtx + reg * np.eye(len(cols), dtype=np.float64), mat_x.T @ y_j
                )
            except np.linalg.LinAlgError:
                refined_coeffs[child] = dict(parents)
                continue
            if not np.all(np.isfinite(sol)):
                refined_coeffs[child] = dict(parents)
                continue
            y_hat = mat_x @ sol
            denom = max(float(np.sum((y_j - np.mean(y_j)) ** 2)), 1e-8)
            r2 = 1.0 - float(np.sum((y_j - y_hat) ** 2)) / denom

        child_map: dict[int, tuple[float, float]] = {}
        valid_quad = all(abs(float(sol[2 * k])) > 1e-5 for k in range(len(parent_ids)))
        if np.isfinite(r2) and r2 > 0.30 and valid_quad:
            for k, pid in enumerate(parent_ids):
                child_map[pid] = (float(sol[2 * k]), float(sol[2 * k + 1]))
            refined_shifts[child] = float(mode[child] + sol[-1])
            any_refined = True
        else:
            child_map = dict(parents)
        refined_coeffs[child] = child_map

        # Propagate refined unwarped values to any downstream children in the DAG.
        u_child = all_x_warm[:, child] - refined_shifts[child]
        for pid, (a_val, b_val) in child_map.items():
            u_p = u_ref[:, pid]
            u_child = u_child - (a_val * (u_p**2) + b_val * u_p)
        u_ref[:, child] = u_child

    if not any_refined or not refined_coeffs:
        return warp, False
    candidate = PolynomialShearWarp(coeffs=refined_coeffs, shifts=refined_shifts, ndim=d)
    u_check = candidate.x_to_u(all_x_warm)
    if not np.all(np.isfinite(u_check)):
        return warp, False
    return candidate, True


def _build_warped_plan(
    target: Target,
    warp: Warp,
    finite_starts: FloatArray,
    *,
    u_center: FloatArray,
    modes: FloatArray | None,
    strategy: str,
    root: Any,
    pilot_replicates: int,
    pilot_max_iter: int,
) -> SamplingPlan:
    d = warp.ndim
    notes: list[str] = [f"detected {warp!r}"]
    u_target = _PullbackTarget(target, warp, cache=False)
    if not np.isfinite(u_target.log_prob(u_center[None, :])[0]):
        u_starts = warp.x_to_u(finite_starts)
        valid_u = u_starts[np.all(np.isfinite(u_starts), axis=1)]
        if len(valid_u) > 0:
            u_center = np.median(valid_u, axis=0)

    cov_u, _ = laplace_covariance(u_target, u_center, min_var=1e-4, max_var=1e4)
    cov_u = _ensure_spd(cov_u, min_var=1e-4, max_var=1e4)
    cov_u_chol = np.linalg.cholesky(cov_u)

    warm_rng = replicate_generator(root, TUNING, 10)
    n_warm_u = 32
    warm_u = u_center[None, :] + warm_rng.standard_normal((n_warm_u, d)) @ cov_u_chol.T
    warm_x = warp.u_to_x(warm_u)
    bad_rows = ~np.all(np.isfinite(warm_x), axis=1)
    if not bad_rows.all():
        lp_warm = target.log_prob(warm_x[~bad_rows])
        bad_idx = np.flatnonzero(~bad_rows)[~np.isfinite(lp_warm)]
        bad_rows[bad_idx] = True
    if bad_rows.any():
        pick = warm_rng.integers(0, len(finite_starts), size=int(bad_rows.sum()))
        warm_x[bad_rows] = finite_starts[pick]

    alpha_val = 0.20 if isinstance(warp, PolynomialShearWarp) else 0.25
    warm_eps = float(1.15 * (d ** (-1.0 / 6.0)))
    warm_kernel = Pullback(TamedMALA(warm_eps, cov=cov_u, alpha=alpha_val), warp)
    state_w = warm_kernel.init_state(target, warm_x)
    warm_draws = _make_streams(root, 20, n_warm_u)

    x_samples: list[FloatArray] = []
    u_samples: list[FloatArray] = []
    for step_idx in range(25):
        state_w, _ = warm_kernel.step(target, state_w, warm_draws)
        if step_idx >= 5 and np.all(np.isfinite(state_w.x)):
            u_step = warp.x_to_u(state_w.x)
            if np.all(np.isfinite(u_step)):
                x_samples.append(state_w.x.copy())
                u_samples.append(u_step)

    all_x_warm = np.vstack(x_samples) if x_samples else warm_x
    all_u_warm = np.vstack(u_samples) if u_samples else warp.x_to_u(all_x_warm)
    if not np.all(np.isfinite(all_u_warm)):
        all_u_warm = np.where(np.isfinite(all_u_warm), all_u_warm, u_center[None, :])

    if isinstance(warp, PolynomialShearWarp) and modes is not None and len(all_x_warm) >= 8:
        warp, refined = _refine_shear_warp(warp, modes[0], all_x_warm)
        if refined:
            notes.append("refined PolynomialShearWarp coefficients on warmup draws")
            all_u_warm = warp.x_to_u(all_x_warm)
            u_target = _PullbackTarget(target, warp, cache=False)

    mean_u = np.mean(all_u_warm, axis=0)
    if not np.all(np.isfinite(mean_u)):
        mean_u = u_center.copy()

    if d <= 16 and len(all_u_warm) >= 2 * d:
        emp_cov_u = np.atleast_2d(np.cov(all_u_warm, rowvar=False))
        safe_cov_u = _ensure_spd(0.75 * emp_cov_u + 0.25 * cov_u, min_var=1e-4, max_var=1e4)
    else:
        emp_diag = np.diag(np.maximum(np.var(all_u_warm, axis=0), 1e-4))
        safe_cov_u = _ensure_spd(0.85 * emp_diag + 0.15 * cov_u, min_var=1e-4, max_var=1e4)

    base_eps = float(1.25 * (d ** (-1.0 / 6.0)))
    step_candidates = base_eps * np.array([0.65, 0.85, 1.05, 1.30, 1.60], dtype=np.float64)
    scan_seed = replicate_generator(root, TUNING, 60)
    best_eps = scan_step_size(
        lambda eps: TamedMALA(eps, cov=safe_cov_u, alpha=alpha_val),
        u_target,
        Normal(mean_u, safe_cov_u),
        safe_cov_u,
        rng=scan_seed,
        candidates=step_candidates,
        n_pairs=6,
        n_steps=6,
    )
    notes.append(f"selected unwarped TamedMALA step_size={best_eps:.4g}, alpha={alpha_val:g}")

    mala_k = Pullback(TamedMALA(best_eps, cov=safe_cov_u, alpha=alpha_val), warp)
    indep_k = Pullback(Independence(MultivariateT(mean_u, safe_cov_u, df=5)), warp)
    final_kernel = Mixture([mala_k, indep_k], [0.85, 0.15])
    final_init = Empirical(all_x_warm)

    k_val, m_val, pilot_note = _calibrate_window(
        target,
        final_kernel,
        final_init,
        d,
        pilot_replicates=pilot_replicates,
        pilot_max_iter=pilot_max_iter,
        rng=namespace_seed(root, PILOT),
        warped=True,
    )
    notes.append(pilot_note)

    q50_u = np.quantile(all_u_warm, 0.50, axis=0)
    q90_u = np.quantile(all_u_warm, 0.90, axis=0)
    field_u = make_stein_field(
        mean_u,
        safe_cov_u,
        quantiles=(q50_u, q90_u),
        allow_unbounded_poly=True,
    )
    stein_field = pushforward_warp_stein_field(warp, field_u)

    return SamplingPlan(
        kernel=final_kernel,
        initial=final_init,
        k=k_val,
        m=m_val,
        lag=1,
        strategy=strategy,
        warp=warp,
        modes=None if modes is None else modes.copy(),
        stein_field=stein_field,
        allow_unbounded_poly=True,
        notes=tuple(notes),
    )


def _build_unwarped_plan(
    target: Target,
    raw_modes: FloatArray,
    raw_lps: FloatArray,
    cov0: FloatArray,
    *,
    max_safe_var: float,
    fallback_var: float,
    root: Any,
    pilot_replicates: int,
    pilot_max_iter: int,
) -> SamplingPlan:
    d = raw_modes.shape[1]
    notes: list[str] = []

    mode_covs_raw: list[FloatArray] = [_ensure_spd(cov0, min_var=1e-4, max_var=max_safe_var)]
    for idx in range(1, len(raw_modes)):
        cov_k, _ = laplace_covariance(
            target,
            raw_modes[idx],
            max_var=max_safe_var,
            fallback_var=fallback_var,
        )
        mode_covs_raw.append(_ensure_spd(cov_k, min_var=1e-4, max_var=max_safe_var))

    # Filter modes by Laplace evidence (volume-adjusted mass) rather than peak height alone.
    log_ev = np.array(
        [
            float(lp_k) + 0.5 * float(np.linalg.slogdet(c_k)[1])
            for lp_k, c_k in zip(raw_lps, mode_covs_raw, strict=True)
        ],
        dtype=np.float64,
    )
    order = np.argsort(-log_ev)
    max_ev = float(log_ev[order[0]])
    keep = [int(i) for i in order if float(log_ev[i]) >= max_ev - 10.0]
    modes = raw_modes[keep]
    mode_covs = [mode_covs_raw[i] for i in keep]
    primary_mode = modes[0]
    primary_cov = mode_covs[0]

    scan_seed = replicate_generator(root, TUNING, 60)
    best_eps = scan_step_size(
        lambda eps: MALA(eps, cov=primary_cov),
        target,
        Normal(primary_mode, 0.64 * primary_cov),
        primary_cov,
        rng=scan_seed,
        n_pairs=8,
        n_steps=8,
    )
    mala_kernel = MALA(best_eps, cov=primary_cov)

    is_multimodal = len(modes) > 1
    final_kernel: Kernel
    final_init: Distribution
    if is_multimodal:
        strategy = "multimodal"
        prop = MixtureStudentT.from_modes(
            target,
            modes,
            covs=np.asarray(mode_covs, dtype=np.float64),
            df=5,
            scale=1.25,
            weight_floor=0.10,
        )
        final_kernel = Mixture([mala_kernel, Independence(prop)], [0.55, 0.45])
        # df=8 retains heavy polynomial tails while keeping finite moments through order 7
        # so linear/quadratic Stein control variates have finite variance.
        final_init = StudentT(
            modes,
            1.25 * np.asarray(mode_covs, dtype=np.float64),
            df=8,
            weights=prop.weights,
        )
        stein_loc = np.einsum("k,kd->d", prop.weights, modes)
        diffs = modes - stein_loc[None, :]
        stein_cov = sum(
            (
                float(w_k) * (c_k + np.outer(diff_k, diff_k))
                for w_k, c_k, diff_k in zip(prop.weights, mode_covs, diffs, strict=True)
            ),
            np.zeros((d, d), dtype=np.float64),
        )
        stein_cov = _ensure_spd(stein_cov, min_var=1e-6, max_var=max_safe_var * 10.0)
        allow_unbounded_poly = False
        notes.append(
            f"found {len(modes)} modes; using MALA (step_size={best_eps:.4g}) + "
            "MixtureStudentT independence (0.55/0.45) with bounded Stein basis"
        )
    else:
        strategy = "unimodal"
        if d <= 4:
            indep = Independence(MultivariateT(primary_mode, 1.4 * primary_cov, df=4))
            final_kernel = Mixture([mala_kernel, indep], [0.90, 0.10])
        elif d <= 8:
            indep = Independence(MultivariateT(primary_mode, 1.4 * primary_cov, df=4))
            final_kernel = Mixture([mala_kernel, indep], [0.95, 0.05])
        else:
            final_kernel = mala_kernel
        final_init = StudentT(primary_mode, 1.3 * primary_cov, df=8)
        stein_loc = primary_mode
        stein_cov = primary_cov
        allow_unbounded_poly = True
        notes.append(
            f"unimodal smooth geometry; using Laplace-preconditioned MALA (step_size={best_eps:.4g})"
        )

    # Short uncoupled warmup to anchor the Stein nonlinear basis at empirical quantiles.
    warm_rng = replicate_generator(root, TUNING, 70)
    n_warm = 8
    warm_pts = np.asarray([draw(final_init, warm_rng, d) for _ in range(n_warm)], dtype=np.float64)
    warm_lp = target.log_prob(warm_pts)
    bad = ~np.isfinite(warm_lp)
    if bad.any():
        warm_pts[bad] = primary_mode
    state_w = final_kernel.init_state(target, warm_pts)
    warm_draws = _make_streams(root, 80, n_warm)
    warm_samples: list[FloatArray] = [state_w.x.copy()]
    for _ in range(20):
        state_w, _ = final_kernel.step(target, state_w, warm_draws)
        warm_samples.append(state_w.x.copy())
    all_warm = np.vstack(warm_samples)
    quantiles: tuple[FloatArray, FloatArray] | None = None
    if np.all(np.isfinite(all_warm)):
        quantiles = (np.quantile(all_warm, 0.50, axis=0), np.quantile(all_warm, 0.90, axis=0))

    stein_field = make_stein_field(
        stein_loc,
        stein_cov,
        quantiles=quantiles,
        allow_unbounded_poly=allow_unbounded_poly,
    )

    k_val, m_val, pilot_note = _calibrate_window(
        target,
        final_kernel,
        final_init,
        d,
        pilot_replicates=pilot_replicates,
        pilot_max_iter=pilot_max_iter,
        rng=namespace_seed(root, PILOT),
        warped=False,
    )
    notes.append(pilot_note)

    return SamplingPlan(
        kernel=final_kernel,
        initial=final_init,
        k=k_val,
        m=m_val,
        lag=1,
        strategy=strategy,
        warp=None,
        modes=modes.copy(),
        stein_field=stein_field,
        allow_unbounded_poly=allow_unbounded_poly,
        notes=tuple(notes),
    )


def _calibrate_window(
    target: Target,
    kernel: Kernel,
    initial: Distribution,
    ndim: int,
    *,
    pilot_replicates: int,
    pilot_max_iter: int,
    rng: Seed,
    warped: bool,
) -> tuple[int, int, str]:
    pilot_reps = engine.run(
        target,
        kernel,
        initial,
        range(pilot_replicates),
        k=0,
        m=0,
        lag=1,
        max_iter=pilot_max_iter,
        rng=rng,
        store=False,
    )
    finite_tau = pilot_reps.meeting_time[np.isfinite(pilot_reps.meeting_time)]
    n_met = len(finite_tau)
    if n_met < max(2, min(4, pilot_replicates)):
        k_val = 2 if warped else 6
        m_val = 32 if warped else 36
        note = (
            f"pilot met {n_met}/{pilot_replicates} within max_iter={pilot_max_iter}; "
            f"using fallback window (k={k_val}, m={m_val})"
        )
        return k_val, m_val, note

    tau_med = float(np.median(finite_tau))
    tau_85 = float(np.quantile(finite_tau, 0.85))
    tau_95 = float(np.quantile(finite_tau, 0.95))
    if warped:
        if tau_95 <= 3.5:
            k_val = max(1, math.ceil(tau_85))
            m_add = 24
        elif tau_95 <= 6.0:
            k_val = max(1, math.ceil(tau_85))
            m_add = 30
        else:
            k_val = max(2, math.ceil(tau_85))
            m_add = 40
        m_val = max(k_val + m_add, math.ceil(tau_95 + m_add))
    else:
        if tau_med <= 2.5:
            m_add = 30 if ndim <= 12 else (28 if ndim <= 30 else 24)
            k_val = max(1, math.ceil(tau_85))
        else:
            m_add = 34 if ndim <= 12 else (30 if ndim <= 30 else 26)
            k_val = max(2, math.ceil(tau_85))
        m_val = max(k_val + m_add, math.ceil(tau_95 + m_add))

    note = (
        f"pilot met {n_met}/{pilot_replicates} "
        f"(median={tau_med:.1f}, q85={tau_85:.1f}, q95={tau_95:.1f}); "
        f"selected k={k_val}, m={m_val}"
    )
    return k_val, m_val, note
