"""Unbiased cross-fitted Stein control variates for coupled MCMC estimators."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.special import erf, expit

from telescopic._linalg import covariance
from telescopic._types import (
    FloatArray,
    flag,
    instance,
    integer,
    read_only,
    real,
    real_array,
    vector,
)
from telescopic.measure import SignedMeasure
from telescopic.results import Estimate, _estimate
from telescopic.target import Target

__all__ = [
    "apply_control_variates",
    "fit_control_weights",
    "make_stein_field",
    "pushforward_stein_field",
    "stein_basis",
]

# Standard normal 90% quantile, used when quantile anchors are not supplied.
_Z90 = 1.2815515655446004
_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_UNBOUNDED_KINDS = frozenset({"quadratic", "cubic"})
# Target entries per chunk in stein_basis so intermediate (chunk, q, d) buffers stay small.
_STEIN_BLOCK = 2**19

# Multi-scale smooth basis templates: (basis_kind, anchor_name, scale).
_BASIS_TEMPLATES: tuple[tuple[str, str, float], ...] = (
    ("erf", "q50", 1.0),
    ("erf", "q90", 1.0),
    ("tanh", "q50", 1.0),
    ("tanh", "q90", 1.0),
    ("sigmoid", "q50", 1.2),
    ("sigmoid", "q90", 1.2),
    ("inv_sqrt", "q50", 1.0),
    ("inv_sqrt", "q90", 1.0),
    ("cubic", "loc", 1.0),
    ("quadratic", "loc", 1.0),
    ("arctan", "q50", 1.0),
    ("arctan", "q90", 1.0),
    ("alg_sigmoid", "q50", 1.0),
    ("alg_sigmoid", "q90", 1.0),
    ("gaussian", "q50", 1.0),
    ("gaussian", "q90", 1.0),
    ("cauchy", "q50", 1.2),
    ("cauchy", "q90", 1.2),
    ("tanh", "q50", 0.6),
    ("tanh", "q90", 0.6),
    ("tanh", "q50", 2.0),
    ("tanh", "q90", 2.0),
    ("quadratic", "q50", 1.0),
)


def _points(name: str, points: npt.ArrayLike, ndim: int | None = None) -> FloatArray:
    array = real_array(name, points, "real numbers of shape (n, d)")
    if array.ndim != 2 or array.shape[1] == 0:
        raise ValueError(f"{name} must have shape (n, d) with d >= 1, not {array.shape}")
    if ndim is not None and array.shape[1] != ndim:
        raise ValueError(f"{name} must have shape (n, {ndim}), not {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


def _eval_scalar_basis(kind: str, u: FloatArray) -> tuple[FloatArray, FloatArray]:
    # Scalar function f(u) and its exact derivative f'(u) for each basis kind.
    if kind == "inv_sqrt":
        denom = np.sqrt(1.0 + u**2)
        return 1.0 / denom, -u / (denom**3)
    if kind == "alg_sigmoid":
        denom = np.sqrt(1.0 + u**2)
        return u / denom, 1.0 / (denom**3)
    if kind == "cauchy":
        denom = 1.0 + u**2
        return 1.0 / denom, -2.0 * u / (denom**2)
    if kind == "arctan":
        return np.arctan(u), 1.0 / (1.0 + u**2)
    if kind == "gaussian":
        gauss = np.exp(-0.5 * u**2)
        return gauss, -u * gauss
    if kind == "quadratic":
        return u**2, 2.0 * u
    if kind == "tanh":
        th = np.tanh(u)
        return th, 1.0 - th**2
    if kind == "sigmoid":
        sig = np.asarray(expit(u), dtype=np.float64)
        return sig - 0.5, sig * (1.0 - sig)
    if kind == "erf":
        return np.asarray(erf(u * _INV_SQRT2), dtype=np.float64), _SQRT_2_OVER_PI * np.exp(
            -0.5 * u**2
        )
    # kind == "cubic"
    return u**3, 3.0 * (u**2)


def make_stein_field(
    loc: npt.ArrayLike,
    cov: npt.ArrayLike,
    *,
    quantiles: Sequence[npt.ArrayLike] | None = None,
    allow_unbounded_poly: bool = True,
    max_features: int | None = None,
) -> Callable[[FloatArray], tuple[FloatArray, FloatArray]]:
    r"""Build a multi-scale preconditioned Stein vector field with exact divergence.

    Each basis field :math:`\phi_k : \mathbb{R}^d \to \mathbb{R}^d` is aligned with a
    column of the preconditioning covariance :math:`\Sigma`:

    .. math:: \phi_k(x) = f_k(u_c(x))\,\Sigma_{:, c}, \qquad
              \nabla \cdot \phi_k(x) = s_k\,\sigma_c\,f_k'(u_c(x)),

    where :math:`u_c(x) = s_k (x_c - a_c) / \sigma_c` and
    :math:`\sigma_c = \sqrt{\Sigma_{cc}}`. The first :math:`d` basis fields are constant
    preconditioned score directions (:math:`f \equiv 1`), the next :math:`d` are linear
    (:math:`f(x_c) = x_c - \mu_c`), and the remaining fields are smooth multi-scale
    nonlinear bases (error function, hyperbolic tangent, logistic sigmoid, inverse square
    root, arctangent, Gaussian, Cauchy, and optionally quadratic and cubic polynomials)
    anchored at the supplied quantiles.

    Parameters
    ----------
    loc : array_like, shape (d,)
        Center :math:`\mu` of the linear and polynomial bases.
    cov : array_like, shape (d, d)
        Symmetric positive-definite preconditioning covariance :math:`\Sigma`.
    quantiles : sequence of two array_like, optional
        Pair ``(q50, q90)``, each of shape ``(d,)``, giving median and 90th-percentile
        anchors for the nonlinear bases. By default, ``q50 = loc`` and
        ``q90 = loc + 1.2816 * sqrt(diag(cov))``.
    allow_unbounded_poly : bool
        Whether to include unbounded quadratic and cubic polynomial basis functions.
        Setting this to ``False`` keeps every nonlinear basis bounded, preventing high
        leverage across well-separated modes on multimodal targets.
    max_features : int, optional
        Maximum number of basis vector fields :math:`q`, at least 1. By default,
        ``max(32, 2 * d)``.

    Returns
    -------
    callable
        A function ``phi_and_div(points)`` mapping ``points`` of shape ``(n, d)`` to
        ``(phi, div_phi)`` with shapes ``(n, q, d)`` and ``(n, q)``.

    Examples
    --------
    Construct a Stein field for a two-dimensional target and check the output shapes:

    >>> import numpy as np
    >>> from telescopic.control_variates import make_stein_field
    >>> field = make_stein_field([0.0, 0.0], np.eye(2), max_features=8)
    >>> phi, div_phi = field(np.zeros((5, 2)))
    >>> phi.shape, div_phi.shape
    ((5, 8, 2), (5, 8))
    """
    mu = vector("loc", loc)
    ndim = len(mu)
    sigma, _ = covariance("cov", cov, ndim=ndim)
    sigma_diag = np.sqrt(np.diag(sigma))
    inv_sigma_diag = 1.0 / sigma_diag

    if quantiles is None:
        q50 = mu.copy()
        q90 = mu + _Z90 * sigma_diag
    else:
        if isinstance(quantiles, str) or not isinstance(quantiles, Sequence | np.ndarray):
            raise TypeError(
                f"quantiles must be a pair (q50, q90) of length-{ndim} vectors, not "
                f"{type(quantiles).__name__}"
            )
        if len(quantiles) != 2:
            raise ValueError(f"quantiles must hold 2 vectors (q50, q90), not {len(quantiles)}")
        q50 = vector("quantiles[0]", quantiles[0], ndim=ndim)
        q90 = vector("quantiles[1]", quantiles[1], ndim=ndim)

    allow_poly = flag("allow_unbounded_poly", allow_unbounded_poly)
    q_max = (
        max(32, 2 * ndim)
        if max_features is None
        else integer("max_features", max_features, minimum=1)
    )

    n_score = min(ndim, q_max)
    n_linear = min(ndim, max(0, q_max - ndim))
    q_extra = max(0, q_max - 2 * ndim)

    anchors = {"loc": mu, "q50": q50, "q90": q90}
    candidate_specs: list[tuple[str, int, float, float]] = []
    for kind, anchor_name, scale in _BASIS_TEMPLATES:
        if not allow_poly and kind in _UNBOUNDED_KINDS:
            continue
        anchor_vec = anchors[anchor_name]
        for coord in range(ndim):
            candidate_specs.append((kind, coord, float(anchor_vec[coord]), scale))

    active_specs = tuple(candidate_specs[:q_extra])
    q_total = n_score + n_linear + len(active_specs)

    def phi_and_div(points: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
        pts = _points("points", points, ndim=ndim)
        n = len(pts)
        phi = np.zeros((n, q_total, ndim), dtype=np.float64)
        div_phi = np.zeros((n, q_total), dtype=np.float64)

        phi[:, :n_score, :] = sigma[:, :n_score].T

        if n_linear > 0:
            centered = pts - mu
            phi[:, n_score : n_score + n_linear, :] = (
                centered[:, :n_linear, None] * sigma[:, :n_linear].T[None, :, :]
            )
            div_phi[:, n_score : n_score + n_linear] = np.diag(sigma)[:n_linear]

        offset = n_score + n_linear
        for idx_nl, (kind, coord, center, scale) in enumerate(active_specs):
            u_coord = scale * (pts[:, coord] - center) * inv_sigma_diag[coord]
            vals, derivs = _eval_scalar_basis(kind, u_coord)
            col = offset + idx_nl
            phi[:, col, :] = vals[:, None] * sigma[:, coord]
            div_phi[:, col] = scale * sigma_diag[coord] * derivs

        return phi, div_phi

    return phi_and_div


def pushforward_stein_field(
    field_u: Callable[[FloatArray], tuple[FloatArray, FloatArray]],
    x_to_u: Callable[[FloatArray], FloatArray],
    pushforward_fn: Callable[[FloatArray, FloatArray, FloatArray], tuple[FloatArray, FloatArray]],
) -> Callable[[FloatArray], tuple[FloatArray, FloatArray]]:
    r"""Push a Stein vector field forward through a diffeomorphism :math:`x = T(u)`.

    Given a vector field :math:`\psi(u)` and its divergence :math:`\nabla_u \cdot \psi(u)`
    in transformed coordinates :math:`u = T^{-1}(x)`, the pushforward field in original
    coordinates is

    .. math:: \phi(x) = J_T(u)\,\psi(u), \qquad
              \nabla_x \cdot \phi(x) = \nabla_u \cdot \psi(u)
              + \psi(u) \cdot \nabla_u \log|\det J_T(u)|,

    which satisfies the exact Stein identity
    :math:`\mathcal{A}_\pi \phi(x) = \mathcal{A}_{\tilde\pi} \psi(u)` for the pulled-back
    density :math:`\tilde\pi(u) = \pi(T(u))|\det J_T(u)|`.

    Parameters
    ----------
    field_u : callable
        Stein vector field in :math:`u`-space, mapping ``u`` of shape ``(n, d)`` to
        ``(psi, div_psi)`` of shapes ``(n, q, d)`` and ``(n, q)``.
    x_to_u : callable
        Inverse diffeomorphism :math:`T^{-1}`, mapping ``x`` of shape ``(n, d)`` to ``u``
        of shape ``(n, d)``.
    pushforward_fn : callable
        Maps ``(u, psi, div_psi)`` to ``(phi, div_phi)`` of shapes ``(n, q, d)`` and
        ``(n, q)``, applying :math:`J_T(u)` and the Liouville divergence term.

    Returns
    -------
    callable
        A Stein vector field ``phi_and_div(points)`` in :math:`x`-space returning
        ``(phi, div_phi)`` of shapes ``(n, q, d)`` and ``(n, q)``.

    Examples
    --------
    Push a Stein field forward through an affine scaling :math:`x = 2u`:

    >>> import numpy as np
    >>> from telescopic.control_variates import make_stein_field, pushforward_stein_field
    >>> field_u = make_stein_field([0.0, 0.0], np.eye(2), max_features=4)
    >>> field_x = pushforward_stein_field(
    ...     field_u,
    ...     lambda x: 0.5 * x,
    ...     lambda u, psi, div_psi: (2.0 * psi, div_psi),
    ... )
    >>> phi, div_phi = field_x(np.ones((3, 2)))
    >>> phi.shape, div_phi.shape
    ((3, 4, 2), (3, 4))
    """
    for name, fn in (
        ("field_u", field_u),
        ("x_to_u", x_to_u),
        ("pushforward_fn", pushforward_fn),
    ):
        if not callable(fn):
            raise TypeError(f"{name} must be callable, not {type(fn).__name__}")

    def phi_and_div(points: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
        pts = _points("points", points)
        n, ndim = pts.shape
        u = real_array(
            "x_to_u(points)", x_to_u(read_only(pts)), f"real numbers of shape ({n}, {ndim})"
        )
        if u.shape != (n, ndim) or not np.all(np.isfinite(u)):
            raise ValueError(
                f"x_to_u must return finite values of shape {(n, ndim)}, not {u.shape}"
            )
        psi_raw, div_psi_raw = field_u(read_only(u))
        psi, div_psi = _check_field_output("field_u", psi_raw, div_psi_raw, n, ndim)
        phi_raw, div_phi_raw = pushforward_fn(read_only(u), read_only(psi), read_only(div_psi))
        return _check_field_output("pushforward_fn", phi_raw, div_phi_raw, n, ndim)

    return phi_and_div


def _check_field_output(
    name: str,
    phi_raw: Any,
    div_raw: Any,
    n: int,
    ndim: int,
) -> tuple[FloatArray, FloatArray]:
    phi = real_array(f"{name} phi", phi_raw, "real numbers of shape (n, q, d)")
    div_phi = real_array(f"{name} div_phi", div_raw, "real numbers of shape (n, q)")
    if phi.ndim != 3 or phi.shape[0] != n or phi.shape[2] != ndim:
        raise ValueError(f"{name} must return phi of shape ({n}, q, {ndim}), not {phi.shape}")
    q = phi.shape[1]
    if div_phi.shape != (n, q):
        raise ValueError(f"{name} must return div_phi of shape ({n}, {q}), not {div_phi.shape}")
    if not (np.all(np.isfinite(phi)) and np.all(np.isfinite(div_phi))):
        raise ValueError(f"{name} returned non-finite values")
    return phi, div_phi


def stein_basis(
    target: Target,
    measures: SignedMeasure,
    field: Callable[[FloatArray], tuple[FloatArray, FloatArray]],
) -> FloatArray:
    r"""Evaluate per-replicate zero-mean Stein control-variate expectations.

    For each basis vector field :math:`\phi_k` returned by ``field``, the Stein operator
    acting on :math:`\phi_k` is

    .. math:: (\mathcal{A}_\pi \phi_k)(x) = \nabla\log\pi(x) \cdot \phi_k(x)
              + \nabla \cdot \phi_k(x),

    which has exact expectation :math:`\pi(\mathcal{A}_\pi \phi_k) = 0` under mild boundary
    conditions. Integrating against each replicate's signed measure :math:`\hat\pi_r`
    produces zero-mean control variates :math:`Z_{r,k} = \hat\pi_r(\mathcal{A}_\pi \phi_k)`.
    Atoms are deduplicated before calling ``target.log_prob_and_grad`` and ``field``.

    Parameters
    ----------
    target : Target
        Target distribution with a gradient (``target.has_grad`` must be true).
    measures : SignedMeasure
        Signed measures of :math:`R` replicates, such as ``result.measure``.
    field : callable
        Maps points of shape ``(n, d)`` to ``(phi, div_phi)`` with shapes ``(n, q, d)``
        and ``(n, q)``.

    Returns
    -------
    ndarray, shape (R, q)
        Per-replicate Stein expectations :math:`Z_{r,k}`.

    Examples
    --------
    Evaluate the Stein basis on the signed measure of a coupled run:

    >>> import numpy as np
    >>> from telescopic import Target, examples, sample
    >>> from telescopic.control_variates import make_stein_field, stein_basis
    >>> example = examples.gaussian(2, rho=0.5)
    >>> result = sample(
    ...     example.log_prob, example.initial,
    ...     grad=example.grad, n_replicates=20, vectorize=True, rng=0,
    ... )
    >>> target = Target(example.log_prob, example.grad, vectorize=True)
    >>> field = make_stein_field(example.mean, example.cov, max_features=6)
    >>> z = stein_basis(target, result.measure, field)
    >>> z.shape
    (20, 6)
    """
    instance("target", target, Target)
    if not target.has_grad:
        raise ValueError("target must have a gradient; pass grad= or log_prob_and_grad= to Target")
    instance("measures", measures, SignedMeasure)
    if not callable(field):
        raise TypeError(f"field must be callable, not {type(field).__name__}")

    atoms = measures.atoms
    n_atoms, ndim = atoms.shape
    if n_atoms == 0:
        phi_empty, div_empty = field(read_only(atoms))
        phi_arr, _ = _check_field_output("field", phi_empty, div_empty, 0, ndim)
        return np.zeros((measures.n_replicates, phi_arr.shape[1]), dtype=np.float64)

    unique_atoms, inverse = np.unique(atoms, axis=0, return_inverse=True)
    inverse_flat = np.asarray(inverse).ravel()
    _, grads_unique = target.log_prob_and_grad(unique_atoms)

    # Evaluate the field in bounded row blocks so (block, q, d) stays small at high d.
    n_unique = len(unique_atoms)
    block = max(1, _STEIN_BLOCK // max(1, ndim * ndim))
    stein_parts: list[FloatArray] = []
    for start in range(0, n_unique, block):
        stop = min(n_unique, start + block)
        phi_raw, div_raw = field(read_only(unique_atoms[start:stop]))
        phi_u, div_u = _check_field_output("field", phi_raw, div_raw, stop - start, ndim)
        stein_parts.append(np.einsum("nqd,nd->nq", phi_u, grads_unique[start:stop]) + div_u)
    stein_u = stein_parts[0] if len(stein_parts) == 1 else np.vstack(stein_parts)
    stein_atoms = stein_u[inverse_flat]
    return measures.per_replicate(lambda _: stein_atoms)


def fit_control_weights(
    z_train: npt.ArrayLike,
    h_train: npt.ArrayLike,
    *,
    ndim: int | None = None,
) -> FloatArray:
    r"""Fit regularized control-variate weights via LOOCV ridge regression and shrinkage.

    For each observable column :math:`y`, candidate feature subsets (coordinate-aligned
    blocks and top-correlated Stein features) are scored across a logarithmic grid of ridge
    penalties using exact SVD leave-one-out cross-validation with a complexity penalty
    :math:`1 + 1.2\,\mathrm{df}/n`. The winning subset is shrunk toward zero by an
    empirical-Bayes factor and discarded unless its penalized LOOCV improves on the base
    variance by at least 0.5%.

    Parameters
    ----------
    z_train : array_like, shape (n, q)
        Training-fold Stein expectations :math:`Z_r`.
    h_train : array_like, shape (n,) or (n, p)
        Training-fold replicate estimates :math:`\hat\pi_r(h)`.
    ndim : int, optional
        Target dimension :math:`d` used to group Stein features by coordinate when ``p``
        is a multiple of ``d`` (for example, stacked moments). When omitted and
        ``q >= 2 * p``, each observable column is paired with coordinate ``j``.

    Returns
    -------
    ndarray, shape (q,) or (q, p)
        Fitted control-variate weight vector or matrix :math:`\hat\beta`, matching the
        observable shape of ``h_train``.

    Examples
    --------
    Recover the exact unit weight on a noiseless linear control variate:

    >>> import numpy as np
    >>> from telescopic.control_variates import fit_control_weights
    >>> rng = np.random.default_rng(0)
    >>> z = rng.standard_normal((30, 3))
    >>> h = 2.0 * z[:, 0] + 1.0
    >>> beta = fit_control_weights(z, h)
    >>> beta.shape, bool(np.isclose(beta[0], 2.0, atol=1e-2))
    ((3,), True)
    """
    z_arr = real_array("z_train", z_train, "real numbers of shape (n, q)")
    if z_arr.ndim != 2:
        raise ValueError(f"z_train must have shape (n, q), not {z_arr.shape}")
    if not np.all(np.isfinite(z_arr)):
        raise ValueError("z_train must be finite")

    h_arr = real_array("h_train", h_train, "real numbers of shape (n,) or (n, p)")
    if h_arr.ndim not in (1, 2):
        raise ValueError(f"h_train must have shape (n,) or (n, p), not {h_arr.shape}")
    if len(h_arr) != len(z_arr):
        raise ValueError(
            f"z_train and h_train must have the same number of rows, not {len(z_arr)} and "
            f"{len(h_arr)}"
        )
    if not np.all(np.isfinite(h_arr)):
        raise ValueError("h_train must be finite")

    if ndim is not None:
        ndim = integer("ndim", ndim, minimum=1)

    is_1d = h_arr.ndim == 1
    h_mat = h_arr[:, None] if is_1d else h_arr
    n_tr, q = z_arr.shape
    p = h_mat.shape[1]
    weights = np.zeros((q, p), dtype=np.float64)
    if n_tr < 4 or q == 0 or p == 0:
        return weights[:, 0] if is_1d else weights

    h_mean = np.mean(h_mat, axis=0, keepdims=True)
    y_mat = h_mat - h_mean
    var_base = np.mean(y_mat**2, axis=0)

    z_mean = np.mean(z_arr, axis=0, keepdims=True)
    z_centered = z_arr - z_mean
    z_std = np.std(z_centered, axis=0)
    scale_floor = 1e-12 * np.maximum(1.0, np.abs(z_mean[0]))
    valid_indices = np.flatnonzero(np.isfinite(z_std) & (z_std > scale_floor))
    n_valid = len(valid_indices)
    if n_valid == 0:
        return weights[:, 0] if is_1d else weights

    z_scale = z_std[valid_indices]
    z_s = z_centered[:, valid_indices] / z_scale[None, :]

    orig_to_valid = {int(orig_idx): v_idx for v_idx, orig_idx in enumerate(valid_indices)}
    d_block: int | None = ndim if ndim is not None else (p if p > 1 and q >= 2 * p else None)
    coord_blocks: dict[int, list[int]] = {}
    if d_block is not None:
        for coord in range(d_block):
            block: list[int] = []
            if coord in orig_to_valid:
                block.append(orig_to_valid[coord])
            if (d_block + coord) in orig_to_valid:
                block.append(orig_to_valid[d_block + coord])
            coord_blocks[coord] = block
        q_extra = max(0, q - 2 * d_block)
        for idx in range(q_extra):
            orig_feat = 2 * d_block + idx
            if orig_feat in orig_to_valid:
                coord_blocks[idx % d_block].append(orig_to_valid[orig_feat])

    z_norms = np.linalg.norm(z_s, axis=0)
    y_norms = np.linalg.norm(y_mat, axis=0)
    lam_grid = np.logspace(-6, 3, 25, dtype=np.float64)
    svd_cache: dict[tuple[int, ...], tuple[FloatArray, FloatArray, FloatArray, float]] = {}

    def get_svd(
        feat_tuple: tuple[int, ...],
    ) -> tuple[FloatArray, FloatArray, FloatArray, float]:
        if feat_tuple not in svd_cache:
            u_sub, s_sub, vt_sub = np.linalg.svd(z_s[:, list(feat_tuple)], full_matrices=False)
            svd_cache[feat_tuple] = (u_sub, s_sub, vt_sub, float(s_sub[0] ** 2))
        return svd_cache[feat_tuple]

    def solve_ridge_loocv(
        feat_tuple: tuple[int, ...], y_vec: FloatArray
    ) -> tuple[float, float, FloatArray, float]:
        u_sub, s_sub, vt_sub, s0_sq = get_svd(feat_tuple)
        s_sq = s_sub**2
        u_sq = u_sub**2
        c_sub = u_sub.T @ y_vec

        lams = lam_grid * s0_sq
        f_k = s_sq[None, :] / (s_sq[None, :] + lams[:, None])
        h_diag = u_sq @ f_k.T
        denom = np.maximum(1.0 - h_diag, 0.02)

        y_hat = u_sub @ (f_k * c_sub[None, :]).T
        res = y_vec[:, None] - y_hat

        fit_mse = np.mean(res**2, axis=0)
        loo_val = np.mean((res / denom) ** 2, axis=0)
        df = np.sum(f_k, axis=1)
        pen_loo = loo_val * (1.0 + 1.20 * (df / n_tr))

        best_idx = int(np.argmin(pen_loo))
        best_lam = float(lams[best_idx])
        filt = s_sub / (s_sq + best_lam)
        best_w_sub: FloatArray = vt_sub.T @ (filt * c_sub)
        return (
            float(pen_loo[best_idx]),
            float(fit_mse[best_idx]),
            best_w_sub,
            float(df[best_idx]),
        )

    for j in range(p):
        y_j = y_mat[:, j]
        var_floor = 1e-24 * max(1.0, float(h_mean[0, j] ** 2))
        if y_norms[j] <= 0.0 or var_base[j] <= var_floor:
            continue

        block_c = coord_blocks[j % d_block] if d_block is not None else []
        corr_vec = np.abs(z_s.T @ y_j) / np.maximum(z_norms * y_norms[j], 1e-12)
        top_corr = [int(i) for i in np.argsort(-corr_vec)[:6]]
        cand_tuples = _candidate_subsets(block_c, top_corr)

        best_pen_j = float(var_base[j])
        best_w_full = np.zeros(n_valid, dtype=np.float64)

        for sub_tuple in cand_tuples:
            pen_loo, fit_mse, w_sub, df_val = solve_ridge_loocv(sub_tuple, y_j)
            if pen_loo < best_pen_j:
                best_pen_j = pen_loo
                r2 = max(0.0, 1.0 - fit_mse / float(var_base[j]))
                df_res = max(1.0, n_tr - df_val - 1.0)
                if r2 >= 0.998:
                    shrink_factor = 1.0
                else:
                    shrink_factor = max(
                        0.0, 1.0 - (df_val / df_res) * ((1.0 - r2) / max(r2, 1e-6))
                    )
                sub_indices = list(sub_tuple)
                w_orig = (w_sub * shrink_factor) / z_scale[sub_indices]
                best_w_full[:] = 0.0
                best_w_full[sub_indices] = w_orig

        if best_pen_j < 0.995 * var_base[j] and np.all(np.isfinite(best_w_full)):
            weights[valid_indices, j] = best_w_full

    return weights[:, 0] if is_1d else weights


def _candidate_subsets(block_c: list[int], top_corr: list[int]) -> list[tuple[int, ...]]:
    # Deduplicated candidate feature subsets combining coordinate blocks and top correlations.
    raw: list[Sequence[int]] = []
    if block_c:
        raw.extend((block_c[:4], block_c[:2]))
    raw.extend((top_corr[:1], top_corr[:2], top_corr[:4], top_corr[:6]))
    if block_c:
        raw.extend((block_c[:2] + top_corr[:2], block_c[:3] + top_corr[:3]))
    subsets: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    for indices in raw:
        tup = tuple(dict.fromkeys(indices))
        if tup and tup not in seen:
            seen.add(tup)
            subsets.append(tup)
    return subsets


def apply_control_variates(
    h_replicates: npt.ArrayLike,
    z_replicates: npt.ArrayLike,
    *,
    n_folds: int = 4,
    fitter: Callable[[FloatArray, FloatArray], npt.ArrayLike] | None = None,
    level: float = 0.95,
) -> Estimate:
    r"""Apply K-fold cross-fitted control variates while preserving exact unbiasedness.

    The :math:`R` replicates are partitioned deterministically into ``n_folds`` folds
    :math:`I_0, \dots, I_{K-1}`. For each fold :math:`k`, the control-variate weights
    :math:`\hat\beta^{(-k)}` are fitted using only the other folds :math:`I_{-k}` and
    applied to the held-out replicates:

    .. math:: H_r^{\mathrm{cv}} = H_r - Z_r \hat\beta^{(-k)}, \qquad r \in I_k.

    Because :math:`\hat\beta^{(-k)}` is independent of :math:`(H_r, Z_r)` for every
    :math:`r \in I_k`, :math:`\mathbb{E}[H_r^{\mathrm{cv}}] = \mathbb{E}[H_r]` holds
    exactly whenever :math:`\mathbb{E}[Z_r] = 0`, for any choice of ``fitter``.

    Parameters
    ----------
    h_replicates : array_like, shape (R,) or (R, p)
        Unadjusted per-replicate estimates :math:`\hat\pi_r(h)`, such as
        ``result.mean().replicates`` or ``result.estimate(h).replicates``.
    z_replicates : array_like, shape (R, q)
        Per-replicate zero-mean control variates :math:`Z_r`, such as the output of
        :func:`stein_basis`.
    n_folds : int
        Number of cross-fitting folds :math:`K`, with :math:`2 \le K \le R`.
    fitter : callable, optional
        Function mapping ``(z_train, h_train)`` to control-variate weights of shape
        ``(q,)`` (for 1D ``h_replicates``) or ``(q, p)`` (for 2D ``h_replicates``). By
        default, :func:`fit_control_weights`.
    level : float
        Confidence level of ``Estimate.interval``, in ``(0, 1)``.

    Returns
    -------
    Estimate
        Estimate computed from the cross-fitted replicates ``H_cv`` (stored in
        ``Estimate.replicates``). Its ``value`` is exactly unbiased; its standard error
        and Student-t interval treat the cross-fitted replicates as approximately
        independent, which is asymptotically valid as :math:`R \to \infty`.

    Examples
    --------
    Combine :func:`make_stein_field`, :func:`stein_basis`, and
    :func:`apply_control_variates` on a correlated Gaussian target:

    >>> from telescopic import Target, examples, sample
    >>> from telescopic.control_variates import (
    ...     apply_control_variates,
    ...     make_stein_field,
    ...     stein_basis,
    ... )
    >>> example = examples.gaussian(2, rho=0.7)
    >>> result = sample(
    ...     example.log_prob, example.initial,
    ...     grad=example.grad, n_replicates=24, vectorize=True, rng=0,
    ... )
    >>> target = Target(example.log_prob, example.grad, vectorize=True)
    >>> field = make_stein_field(example.mean, example.cov, max_features=6)
    >>> z = stein_basis(target, result.measure, field)
    >>> est = apply_control_variates(result.mean().replicates, z)
    >>> est.value.shape, est.replicates.shape
    ((2,), (24, 2))
    """
    h_arr = real_array("h_replicates", h_replicates, "real numbers of shape (R,) or (R, p)")
    if h_arr.ndim not in (1, 2):
        raise ValueError(f"h_replicates must have shape (R,) or (R, p), not {h_arr.shape}")
    if not np.all(np.isfinite(h_arr)):
        raise ValueError("h_replicates must be finite")

    z_arr = real_array("z_replicates", z_replicates, "real numbers of shape (R, q)")
    if z_arr.ndim != 2:
        raise ValueError(f"z_replicates must have shape (R, q), not {z_arr.shape}")
    if len(z_arr) != len(h_arr):
        raise ValueError(
            f"h_replicates and z_replicates must have the same number of replicates, not "
            f"{len(h_arr)} and {len(z_arr)}"
        )
    if not np.all(np.isfinite(z_arr)):
        raise ValueError("z_replicates must be finite")

    n_folds = integer("n_folds", n_folds, minimum=2)
    n_replicates = len(h_arr)
    if n_replicates < n_folds:
        raise ValueError(
            f"h_replicates must have at least n_folds = {n_folds} replicates, not {n_replicates}"
        )
    level = real("level", level, 0, 1)

    if fitter is not None and not callable(fitter):
        raise TypeError(f"fitter must be callable or None, not {type(fitter).__name__}")
    weight_fitter: Callable[[FloatArray, FloatArray], npt.ArrayLike] = (
        fit_control_weights if fitter is None else fitter
    )

    q = z_arr.shape[1]
    expected_beta_shape = (q,) if h_arr.ndim == 1 else (q, h_arr.shape[1])
    folds = np.arange(n_replicates) % n_folds
    h_cv = np.empty_like(h_arr)

    for fold_id in range(n_folds):
        train_mask = folds != fold_id
        test_mask = folds == fold_id
        beta_raw = weight_fitter(read_only(z_arr[train_mask]), read_only(h_arr[train_mask]))
        beta = real_array(
            "fitter output", beta_raw, f"real numbers of shape {expected_beta_shape}"
        )
        if beta.shape != expected_beta_shape:
            raise ValueError(
                f"fitter must return weights of shape {expected_beta_shape}, not {beta.shape}"
            )
        if not np.all(np.isfinite(beta)):
            raise ValueError("fitter returned non-finite weights")
        h_cv[test_mask] = h_arr[test_mask] - z_arr[test_mask] @ beta

    return _estimate(h_cv, level)
