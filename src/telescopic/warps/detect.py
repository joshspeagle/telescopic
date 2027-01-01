"""Detectors of exponential scales and polynomial shears."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from telescopic._types import FloatArray, instance, real, real_array, vector
from telescopic.target import Target
from telescopic.warps.coordinates import ExponentialScaleWarp, PolynomialShearWarp

# Grid multipliers in coordinate standard deviations used to probe quadratic curvature, the
# step along a child that differences its own curvature there, and the largest ratio of that
# curvature between two probes of one driver.
_SHEAR_GRID = np.array([-1.8, -1.0, -0.4, 0.4, 1.0, 1.8], dtype=np.float64)
_SHEAR_STEP = 1e-4
_SHEAR_VARIATION = 1.25
# The parents of each child, the strongest, whose curvature is tested; two can enter.
_SHEAR_PARENTS = 8


def detect_exponential_warp(
    target: Target,
    points: npt.ArrayLike,
    *,
    delta: float = 1e-4,
    min_gamma: float = 0.15,
    max_gamma: float = 10.0,
    min_fraction: float = 0.4,
) -> ExponentialScaleWarp | None:
    r"""Detect an exponential-scale funnel geometry from batched gradient probes.

    An exponential scale coupling to a driver :math:`x_c` makes the conditional precision
    :math:`H_{jj} = -\partial^2 \log \pi / \partial x_j^2` at the conditional mode of
    :math:`x_j` satisfy :math:`\log H_{jj}(x_c) = \text{const} - 2 \gamma_j x_c`. The function
    looks for one in every coordinate :math:`c`, in coordinates standardized by the mean
    and the standard deviations of ``points``, so that its result does not depend on the
    units of the target's coordinates:

    1. From the mean of ``points``, 12 rounds of Newton steps, one coordinate at a time
       from the diagonal of the Hessian, lead to a point where the gradient vanishes, as
       at the conditional modes of the coordinates that a funnel scales. A step is at most
       one standard deviation long, half of that after each change of sign of its
       gradient, and stays within 8 standard deviations of the mean. For each candidate
       :math:`c`, the center is that point with :math:`x_c` back at its mean.
    2. A candidate is probed further when, at the point found,
       :math:`\lvert \gamma_j \rvert = \lvert \partial_c \log H_{jj} \rvert / 2`, from the
       second differences of the gradient along each :math:`x_j`, which give it for
       every :math:`c` at once, is at least half of ``min_gamma`` for a fraction
       ``min_fraction`` of the coordinates.
    3. :math:`H_{jj}` is computed at three slices :math:`x_c - \Delta_c`, :math:`x_c`
       and :math:`x_c + \Delta_c` through the center, with :math:`\Delta_c` 1.5 times the
       conditional standard deviation :math:`\sigma_c = H_{cc}^{-1/2}`, at most 8
       standard deviations of the points, and halved up to 4 times while a slice lies
       outside the support. The coupling to :math:`x_j` counts when the
       estimates of :math:`\gamma_j` from the two halves agree to 35% and their mean
       has :math:`\lvert \gamma_j \rvert \sigma_c` between ``min_gamma`` and ``max_gamma``.

    The candidate with the most couplings, and on a tie the strongest, is the driver. No warp
    is given where some coordinate that it would leave out is scaled too, by step 2 with
    ``min_gamma`` in full, as by the driver of a second funnel: a kernel through the warp
    would rarely reach the second funnel's neck. The
    detected warp changes how fast a :class:`Pullback` kernel mixes, never the law that it
    leaves invariant. Mass that it makes hard to reach can still be missing from a run whose
    pairs meet fast. The warp must be fixed before the run: ``points`` come from initial or
    pilot draws whose random numbers are independent of the run's.

    Parameters
    ----------
    target : Target
        Target with a gradient (``target.has_grad`` must be true).
    points : array_like, shape (n, d)
        Representative points (for example, initial or pilot draws) used to set the
        probe center and the scale of each coordinate; a coordinate in which they do not
        vary has scale 1.
    delta : float
        Finite-difference step used to probe conditional precision, in standard deviations
        of ``points``, in ``(0, inf)``; the second differences of step 2 use 10 times it.
    min_gamma : float
        Minimum of :math:`\lvert \gamma_j \rvert \sigma_c`, the change of the log scale of
        :math:`x_j` over one conditional standard deviation of the driver, counted as an
        active exponential scale coupling, in ``(0, max_gamma)``.
    max_gamma : float
        Maximum of :math:`\lvert \gamma_j \rvert \sigma_c` accepted, in
        ``(min_gamma, inf)``.
    min_fraction : float
        Minimum fraction of the :math:`d - 1` non-driver coordinates that must show
        consistent exponential scaling, in ``(0, 1]``; at least one must.

    Returns
    -------
    ExponentialScaleWarp or None
        The detected warp, or ``None`` if no consistent exponential scaling is found or it
        leaves out a coordinate that is scaled too.

    Notes
    -----
    Cost: :math:`12 (d + 1) + 2d + 2d + 1` gradient evaluations for steps 1 and 2, in 14
    calls of the target, and :math:`3d` in one call for each candidate that step 2 keeps,
    again for each halving of :math:`\Delta_c`: none on a Gaussian and one on a funnel.

    Examples
    --------
    Detecting Neal's funnel recovers driver coordinate 0 and exponent 0.5 on the remaining
    coordinates:

    >>> import numpy as np
    >>> from telescopic import Target, examples
    >>> from telescopic.warps import detect_exponential_warp
    >>> example = examples.funnel(6)
    >>> target = Target(example.log_prob, grad=example.grad, vectorize=True)
    >>> rng = np.random.default_rng(0)
    >>> pts = np.array([example.initial.rvs(random_state=rng) for _ in range(32)])
    >>> warp = detect_exponential_warp(target, pts)
    >>> warp is not None and warp.driver == 0
    True
    >>> bool(np.allclose(warp.gamma[1:], 0.5, atol=1e-2))
    True
    """
    instance("target", target, Target)
    if not target.has_grad:
        raise ValueError("detect_exponential_warp requires a target with a gradient")
    pts = real_array("points", points, "real numbers of shape (n, d)")
    if pts.ndim != 2 or len(pts) == 0 or pts.shape[1] == 0:
        raise ValueError(f"points must have shape (n, d) with n, d >= 1, not {pts.shape}")
    if not np.all(np.isfinite(pts)):
        raise ValueError("points must be finite")
    delta = real("delta", delta, 0, np.inf)
    min_gamma = real("min_gamma", min_gamma, 0, np.inf)
    max_gamma = real("max_gamma", max_gamma, min_gamma, np.inf)
    min_fraction = real("min_fraction", min_fraction, 0, 1, closed_high=True)
    warp, whole = _find_exponential_warp(
        target,
        pts,
        delta=delta,
        min_gamma=min_gamma,
        max_gamma=max_gamma,
        min_fraction=min_fraction,
    )
    return warp if whole else None


def _find_exponential_warp(
    target: Target,
    pts: FloatArray,
    *,
    delta: float = 1e-4,
    min_gamma: float = 0.15,
    max_gamma: float = 10.0,
    min_fraction: float = 0.4,
) -> tuple[ExponentialScaleWarp | None, bool]:
    # The strongest warp that detect_exponential_warp finds, and whether no coordinate that it
    # leaves out is scaled too.
    d = pts.shape[1]
    if d < 2:
        return None, True

    mean, scale = pts.mean(axis=0), pts.std(axis=0)
    scale[scale == 0] = 1.0
    unit, diagonal = np.eye(d), np.arange(d)
    least = min_fraction * (d - 1)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        mode = _conditional_mode(target, mean, scale, delta)
        if mode is None:
            return None, True
        # Row c is the center of the candidate c, in standard deviations from the mean.
        centers = np.where(unit, 0.0, mode)
        lp, g = _scaled_gradients(target, mean, scale, np.stack([centers, centers + delta * unit]))
        curvature = (g[0] - g[1])[diagonal, diagonal] / delta
        spread = np.where(curvature > 0, 1 / np.sqrt(np.abs(curvature)), 1.0)
        spread = np.minimum(spread, _REACH / _SLICE)
        # d H_jj / d x_c is minus the second derivative of g_c along x_j.
        h = 10 * delta
        around = mode + h * np.concatenate([np.zeros((1, d)), unit, -unit])
        lp_j, g_j = _scaled_gradients(target, mean, scale, around)
        up, down = g_j[1:].reshape(2, d, d)
        curvature = (np.diag(down) - np.diag(up)) / (2 * h)
        gamma = (up - 2 * g_j[0] + down) / (2 * h**2 * curvature[:, None])
        gamma[(lp_j[1:].reshape(2, d) == -np.inf).any(axis=0)] = 0.0
        gamma[diagonal, diagonal] = 0.0
        strong = np.abs(gamma) * spread >= 0.5 * min_gamma
        candidates = np.flatnonzero((lp > -np.inf).all(axis=0) & (strong.sum(axis=0) >= least))

        best: ExponentialScaleWarp | None = None
        best_score = (0, 0.0)
        for c in candidates:
            others = np.delete(diagonal, c)
            # The slices (+, 0, -) along x_c, then each slice moved by delta along each
            # other x_j; closer together where one lies outside the support.
            moves = delta * np.concatenate([np.zeros((1, d)), unit[others]])
            step = _SLICE * spread[c]
            for _ in range(_SLICE_TRIES):
                slices = np.tile(centers[c], (3, 1))
                slices[:, c] = step * np.array([1.0, 0.0, -1.0])
                lp, g = _scaled_gradients(target, mean, scale, slices[:, None] + moves)
                if np.all(lp > -np.inf):
                    break
                step *= 0.5
            else:
                continue
            precisions = (g[:, 0, others] - g[:, 1 + np.arange(d - 1), others]) / delta
            halves = 0.5 * np.diff(np.log(precisions), axis=0) * spread[c] / step
            estimate = halves.mean(axis=0)
            size = np.abs(estimate)
            # Genuine exponential scaling has a constant log-precision slope across both
            # halves; a precision that is not positive gives NaN, which fails.
            found = (min_gamma <= size) & (size <= max_gamma)
            found &= np.abs(halves[0] - halves[1]) <= 0.35 * size
            score = (int(found.sum()), float(size[found].sum()))
            if score[0] < least or score <= best_score:
                continue
            active = others[found]
            gammas, shifts = np.zeros(d), np.zeros(d)
            gammas[active] = estimate[found] / (spread[c] * scale[c])
            # For a Gaussian conditional, x_j + g_j / H_jj is the conditional mean.
            center = centers[c, active] + g[1, 0, active] / precisions[1, found]
            shifts[active] = mean[active] + scale[active] * center
            shifts[c] = mean[c]
            best, best_score = ExponentialScaleWarp(int(c), gammas, shifts), score
        if best is None:
            return None, True
        left = best.gamma == 0
        left[best.driver] = False
        return best, not np.any(np.abs(gamma[left]) * spread >= min_gamma)


# detect_exponential_warp: the rounds of its search for the conditional modes, how far its
# probes go from the mean of the points, in their standard deviations, the slices' distance
# in conditional standard deviations of the driver, and how often it is tried, halved each
# time. At 1.5, a precision linear in x_c, as along a banana, fails the agreement of the
# halves at any exponent of 0.15 or more.
_CENTER_ROUNDS = 12
_REACH = 8.0
_SLICE = 1.5
_SLICE_TRIES = 5


def _scaled_gradients(
    target: Target, center: FloatArray, scale: FloatArray, z: FloatArray
) -> tuple[FloatArray, FloatArray]:
    # The log density and its gradient in z at x = center + scale z, for z of shape (..., d).
    log_prob, grad = target.log_prob_and_grad(center + scale * z.reshape(-1, len(center)))
    return log_prob.reshape(z.shape[:-1]), (grad * scale).reshape(z.shape)


def _conditional_mode(
    target: Target, mean: FloatArray, scale: FloatArray, delta: float
) -> FloatArray | None:
    # Step 1 of detect_exponential_warp, in standard deviations from mean; None when mean is
    # outside the support. In a funnel the gradient of each scaled coordinate vanishes at one
    # value whatever the driver, so that the driver may move in the search. A step that
    # leaves the support is halved.
    d = len(mean)
    moves = delta * np.concatenate([np.zeros((1, d)), np.eye(d)])
    z, step = np.zeros(d), np.zeros(d)
    radius, last = np.ones(d), np.zeros(d)
    for _ in range(_CENTER_ROUNDS):
        lp, g = _scaled_gradients(target, mean, scale, z + step + moves)
        if not np.all(lp > -np.inf):
            if not step.any():
                return None
            step *= 0.5
            continue
        z = z + step
        curvature = (g[0] - np.diag(g[1:])) / delta
        radius[g[0] * last < 0] *= 0.5
        last = g[0]
        newton = np.where(curvature > 0, g[0] / curvature, np.sign(g[0]) * radius)
        step = np.clip(z + np.clip(newton, -radius, radius), -_REACH, _REACH) - z
    return z


def detect_polynomial_shear(
    target: Target,
    mode: npt.ArrayLike,
    hessian: npt.ArrayLike,
    cov: npt.ArrayLike,
) -> PolynomialShearWarp | None:
    r"""Detect curved quadratic ridges and build a volume-preserving shear DAG.

    Along each coordinate :math:`c`, the function probes the target gradient on a 6-point
    grid around ``mode``, up to 1.8 standard deviations :math:`\sigma_c` from it, and fits
    the scaled score response :math:`(g_j(x) - g_j(x^*)) / H_{jj}^* \approx a_{jc} u_c^2 +
    b_{jc} u_c + c_{jc}` in units of the standard deviations, so that the result does not
    depend on the units of the target's coordinates. An edge :math:`c \to j` is kept when

    - the fit explains more than 45% of the variance of the response;
    - its normalized curvature strength :math:`s_{jc} = |a_{jc}|\,\sigma_c^2 / \sigma_j`
      lies in :math:`(0.15, 10^4]`: a strength above :math:`10^4` comes from the
      exponential growth of the gradient near a funnel's neck, not from a quadratic ridge;
    - it is one of the 8 strongest into :math:`j` that pass both, and the curvature
      :math:`-\partial^2 \log \pi / \partial x_j^2`, differenced at the same points, varies by a factor of at most 1.25 over them. Along a ridge
      :math:`x_j \approx a x_c^2` it is constant; near a funnel's neck, whose scale
      coordinate also responds quadratically to the coordinates it scales, it is not.

    The edges are assembled greedily in descending order of strength into an acyclic
    graph, with at most two parents for each :math:`j`.

    Parameters
    ----------
    target : Target
        Target with a gradient (``target.has_grad`` must be true).
    mode : array_like, shape (d,)
        Expansion point (typically the target mode) around which ridges are probed.
    hessian : array_like, shape (d, d)
        Negative Hessian :math:`-\nabla^2 \log \pi` at ``mode``; only its diagonal, which
        must be positive, is used to normalize score responses.
    cov : array_like, shape (d, d)
        Local covariance matrix; its diagonal, which must be positive, sets the coordinate
        standard deviations for the probe grid and normalized curvature strengths.

    Returns
    -------
    PolynomialShearWarp or None
        The detected volume-preserving shear warp, or ``None`` if no significant quadratic
        ridge is found, ``mode`` is outside the support, or the target zeroed a gradient
        that was not finite at one of the probes of the fit.

    Notes
    -----
    Cost: :math:`6d + 1` gradient evaluations, and at most :math:`48d` more, 6 for each edge
    whose curvature is differenced.

    Examples
    --------
    Probing the two-dimensional banana around its mode recovers the exact quadratic shear
    from coordinate 0 to coordinate 1:

    >>> import numpy as np
    >>> from telescopic import Target, examples
    >>> from telescopic.warps import detect_polynomial_shear
    >>> example = examples.banana()
    >>> target = Target(example.log_prob, grad=example.grad, vectorize=True)
    >>> mode = np.array([1.0, 1.0])
    >>> hessian = np.array([[82.0, -40.0], [-40.0, 20.0]])
    >>> warp = detect_polynomial_shear(target, mode, hessian, np.linalg.inv(hessian))
    >>> warp is not None and 1 in warp.coeffs and 0 in warp.coeffs[1]
    True
    >>> bool(np.allclose(warp.coeffs[1][0], (1.0, 2.0), atol=1e-6))
    True
    """
    instance("target", target, Target)
    if not target.has_grad:
        raise ValueError("detect_polynomial_shear requires a target with a gradient")
    mode_arr = vector("mode", mode).copy()
    d = len(mode_arr)
    hess_arr = _square_matrix("hessian", hessian, d)
    cov_arr = _square_matrix("cov", cov, d)
    for name, matrix in (("hessian", hess_arr), ("cov", cov_arr)):
        diagonal = np.diag(matrix)
        if not np.all(diagonal > 0):
            row = int(np.argmin(diagonal > 0))
            raise ValueError(
                f"{name} must have a positive diagonal, as the negative Hessian of log pi "
                f"and a covariance do, but {name}[{row}, {row}] = {diagonal[row]}"
            )
    if d < 2:
        return None

    # In standard deviations from the mode, where the grid is the same for every driver.
    sigma = np.sqrt(np.diag(cov_arr))
    probes = _SHEAR_GRID[:, None] * np.eye(d)[:, None]
    zeroed = target.n_grad_zeroed
    lp_mode, g_mode = _scaled_gradients(target, mode_arr, sigma, np.zeros((1, d)))
    lp, g = _scaled_gradients(target, mode_arr, sigma, probes)
    # A gradient the target zeroed reads as a flat probe; the fit cannot tell which.
    if not lp_mode[0] > -np.inf or target.n_grad_zeroed > zeroed:
        return None
    response = (g - g_mode[0]) / (np.diag(hess_arr) * sigma**2)

    design = np.vander(_SHEAR_GRID, 3)
    fits, strength = np.zeros((d, 3, d)), np.zeros((d, d))
    for c in range(d):
        valid = lp[c] > -np.inf
        if int(np.sum(valid)) < 4:
            continue
        rows = design[valid]
        # Near a funnel's neck the probe gradients are large enough for their variance to
        # overflow; a variance that is not finite rejects the edge, and so does its fit.
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            y = response[c][valid]
            fits[c] = np.linalg.solve(rows.T @ rows, rows.T @ y)
            left_over = np.mean((y - rows @ fits[c]) ** 2, axis=0) / np.var(y, axis=0)
            size = np.abs(fits[c, 0])
            kept = (size > 0.15) & (size <= 1e4) & (left_over < 0.55)
        strength[c, kept] = size[kept]
    np.fill_diagonal(strength, 0.0)
    # Each test of the curvature costs 6 gradients, so only a few parents are tested.
    np.put_along_axis(strength, np.argsort(-strength, axis=0)[_SHEAR_PARENTS:], 0.0, axis=0)
    cand_edges: list[tuple[float, int, int, float, float]] = []
    for c in range(d):
        children = np.flatnonzero(strength[c])
        if not len(children):
            continue
        valid = lp[c] > -np.inf
        moved = probes[c][valid][:, None] + _SHEAR_STEP * np.eye(d)[children]
        lp_moved, g_moved = _scaled_gradients(target, mode_arr, sigma, moved)
        curvature = g[c][valid][:, children] - g_moved[:, np.arange(len(children)), children]
        ridge = (lp_moved > -np.inf).all(axis=0)
        ridge &= curvature.max(axis=0) <= _SHEAR_VARIATION * curvature.min(axis=0)
        for j in children[ridge]:
            a_j = float(fits[c, 0, j] * sigma[j] / sigma[c] ** 2)
            b_j = float(fits[c, 1, j] * sigma[j] / sigma[c])
            cand_edges.append((float(strength[c, j]), c, int(j), a_j, b_j))

    cand_edges.sort(key=lambda edge: -edge[0])
    struct_coeffs: dict[int, dict[int, tuple[float, float]]] = {}
    # ancestors[v] holds all nodes that can reach v (including v); adding c -> j creates a
    # cycle if and only if j already reaches c.
    ancestors: dict[int, set[int]] = {i: {i} for i in range(d)}
    total_strength = 0.0

    for s_j, c, j, a_j, b_j in cand_edges:
        if j in ancestors[c] or len(struct_coeffs.get(j, {})) >= 2:
            continue
        struct_coeffs.setdefault(j, {})[c] = (a_j, b_j)
        total_strength += s_j
        for dst in range(d):
            if j in ancestors[dst]:
                ancestors[dst].update(ancestors[c])

    # The strongest edge comes first, and always enters the graph.
    if cand_edges and (cand_edges[0][0] > 0.20 or total_strength > 0.25):
        return PolynomialShearWarp(coeffs=struct_coeffs, shifts=mode_arr, ndim=d)
    return None


def _square_matrix(name: str, values: npt.ArrayLike, ndim: int) -> FloatArray:
    array = real_array(name, values, f"real numbers of shape ({ndim}, {ndim})")
    if array.shape != (ndim, ndim):
        raise ValueError(f"{name} must have shape ({ndim}, {ndim}), not {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array
