import numpy as np
import pytest
from scipy.special import logsumexp

import telescopic
from telescopic import Target, examples, initial, kernels, planning
from telescopic.control_variates import make_stein_field
from telescopic.planning import SamplingPlan, plan_sampler, pushforward_warp_stein_field
from telescopic.warps import ExponentialScaleWarp, PolynomialShearWarp, Pullback, Warp


class _IdentityWarp(Warp):
    def __init__(self, ndim: int) -> None:
        self._ndim = ndim

    @property
    def ndim(self) -> int:
        return self._ndim

    def u_to_x(self, u):
        return np.asarray(u, dtype=np.float64).copy()

    def x_to_u(self, x):
        return np.asarray(x, dtype=np.float64).copy()

    def log_det_jacobian(self, u):
        return np.zeros(len(np.asarray(u)), dtype=np.float64)

    def grad_x_to_grad_u(self, x, grad_x):
        return np.asarray(grad_x, dtype=np.float64).copy()


def _bimodal_2d_target(
    *,
    separation: float = 6.0,
    narrow_scale: float = 1.0,
    weights: tuple[float, float] = (0.7, 0.3),
):
    centers = np.array([[-0.5 * separation, 0.0], [0.5 * separation, 0.0]], dtype=np.float64)
    scales = np.array([1.0, narrow_scale], dtype=np.float64)
    w = np.array(weights, dtype=np.float64)
    norms = np.log(w) - 2.0 * np.log(scales)

    def log_components(x):
        std = (x[..., None, :] - centers) / scales[:, None]
        return norms - 0.5 * np.sum(std**2, axis=-1)

    def log_prob(x):
        return logsumexp(log_components(x), axis=-1)

    def grad(x):
        terms = log_components(x)
        resp = np.exp(terms - logsumexp(terms, axis=-1, keepdims=True))
        scores = (centers - x[..., None, :]) / (scales[:, None] ** 2)
        return np.sum(resp[..., None] * scores, axis=-2)

    mean = w @ centers
    residual = centers - mean
    cov = (w @ (scales**2)) * np.eye(2) + (residual.T * w) @ residual
    return Target(log_prob, grad=grad, vectorize=True), initial.Normal(mean, cov), mean


def test_planning_module_is_exported_in_top_level_namespace():
    assert "planning" in telescopic.__all__
    assert telescopic.planning is planning
    assert set(planning.__all__) == {
        "SamplingPlan",
        "plan_sampler",
        "pushforward_warp_stein_field",
    }


def test_pushforward_warp_stein_field_matches_exact_divergence_and_stein_identity_exponential():
    warp = ExponentialScaleWarp(
        driver=1,
        gamma=[0.4, 0.0, -0.3, 0.6],
        shifts=[0.5, -0.2, 0.3, -0.4],
    )
    cov_u = np.array(
        [
            [1.2, 0.2, -0.1, 0.0],
            [0.2, 0.9, 0.1, 0.05],
            [-0.1, 0.1, 1.1, -0.2],
            [0.0, 0.05, -0.2, 0.8],
        ],
        dtype=np.float64,
    )
    field_u = make_stein_field([0.1, -0.2, 0.3, -0.1], cov_u, max_features=14)
    field_x = pushforward_warp_stein_field(warp, field_u)

    rng = np.random.default_rng(7)
    x = rng.normal(scale=0.6, size=(5, 4))
    x_copy = x.copy()
    phi, div_phi = field_x(x)
    assert np.array_equal(x, x_copy)
    assert phi.shape == (5, 14, 4)
    assert div_phi.shape == (5, 14)

    # Central finite-difference check of div_x phi(x) = sum_j d phi_j / d x_j.
    eps = 1e-6
    fd_div = np.zeros_like(div_phi)
    for j in range(4):
        step = np.zeros(4, dtype=np.float64)
        step[j] = eps
        phi_plus, _ = field_x(x + step)
        phi_minus, _ = field_x(x - step)
        fd_div += (phi_plus[:, :, j] - phi_minus[:, :, j]) / (2.0 * eps)
    assert np.allclose(div_phi, fd_div, rtol=1e-6, atol=1e-6)

    # Exact Stein identity: A_pi phi(x) == A_{pi_tilde} psi(u).
    grad_x = rng.standard_normal((5, 4))
    u = warp.x_to_u(x)
    grad_u = warp.grad_x_to_grad_u(x, grad_x)
    psi, div_psi = field_u(u)
    stein_x = np.einsum("nqd,nd->nq", phi, grad_x) + div_phi
    stein_u = np.einsum("nqd,nd->nq", psi, grad_u) + div_psi
    assert np.allclose(stein_x, stein_u, rtol=1e-11, atol=1e-11)


def test_pushforward_warp_stein_field_matches_exact_divergence_and_stein_identity_multihop_shear():
    # Multi-hop DAG: 0 -> 1 -> 2 and 0 -> 2.
    warp = PolynomialShearWarp(
        coeffs={1: {0: (0.6, -0.3)}, 2: {1: (-0.4, 0.5), 0: (0.2, 0.1)}},
        shifts=[0.5, -0.25, 1.0],
    )
    field_u = make_stein_field([0.0, 0.1, -0.1], np.diag([1.0, 0.7, 1.3]), max_features=12)
    field_x = pushforward_warp_stein_field(warp, field_u)

    rng = np.random.default_rng(11)
    x = rng.normal(scale=0.5, size=(6, 3))
    phi, div_phi = field_x(x)
    assert phi.shape == (6, 12, 3)
    assert div_phi.shape == (6, 12)

    eps = 1e-6
    fd_div = np.zeros_like(div_phi)
    for j in range(3):
        step = np.zeros(3, dtype=np.float64)
        step[j] = eps
        phi_plus, _ = field_x(x + step)
        phi_minus, _ = field_x(x - step)
        fd_div += (phi_plus[:, :, j] - phi_minus[:, :, j]) / (2.0 * eps)
    assert np.allclose(div_phi, fd_div, rtol=1e-6, atol=1e-6)

    grad_x = rng.standard_normal((6, 3))
    u = warp.x_to_u(x)
    grad_u = warp.grad_x_to_grad_u(x, grad_x)
    psi, div_psi = field_u(u)
    stein_x = np.einsum("nqd,nd->nq", phi, grad_x) + div_phi
    stein_u = np.einsum("nqd,nd->nq", psi, grad_u) + div_psi
    assert np.allclose(stein_x, stein_u, rtol=1e-11, atol=1e-11)


def test_pushforward_warp_stein_field_validates_inputs():
    warp = PolynomialShearWarp({1: {0: (1.0, 0.0)}}, shifts=[0.0, 0.0])
    field_u = make_stein_field([0.0, 0.0], np.eye(2), max_features=4)

    with pytest.raises(TypeError, match="warp"):
        pushforward_warp_stein_field("not_a_warp", field_u)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="field_u"):
        pushforward_warp_stein_field(warp, 123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="ExponentialScaleWarp and PolynomialShearWarp"):
        pushforward_warp_stein_field(_IdentityWarp(2), field_u)


def test_plan_sampler_detects_exponential_warp_on_funnel():
    example = examples.funnel(5)
    target = Target(example.log_prob, grad=example.grad, vectorize=True)
    plan = plan_sampler(target, example.initial, rng=0)

    assert isinstance(plan, SamplingPlan)
    assert plan.strategy == "warped_exponential"
    assert isinstance(plan.warp, ExponentialScaleWarp)
    assert plan.warp.driver == 0
    assert plan.modes is None
    assert isinstance(plan.kernel, kernels.Mixture)
    assert all(isinstance(k, Pullback) for k in plan.kernel.kernels)
    assert isinstance(plan.kernel.kernels[0].kernel, kernels.TamedMALA)
    assert isinstance(plan.kernel.kernels[1].kernel, kernels.Independence)
    assert isinstance(plan.initial, initial.Empirical)
    assert plan.stein_field is not None
    assert plan.allow_unbounded_poly is True
    assert 0 <= plan.k <= plan.m
    assert plan.lag == 1
    assert "warped_exponential" in repr(plan)

    result = plan.run(target, 12, rng=1, max_iter=500)
    assert result.n_censored == 0
    est = plan.estimate(target, result, lambda x: x[:, 0])
    assert np.isfinite(est.value)
    assert est.standard_error > 0.0


def test_plan_sampler_detects_and_refines_polynomial_shear_on_banana():
    example = examples.banana()
    target = Target(example.log_prob, grad=example.grad, vectorize=True)
    plan = plan_sampler(target, example.initial, rng=0)

    assert plan.strategy == "warped_shear"
    assert isinstance(plan.warp, PolynomialShearWarp)
    assert plan.modes is not None
    assert plan.modes.shape == (1, 2)
    assert isinstance(plan.kernel, kernels.Mixture)
    assert all(isinstance(k, Pullback) for k in plan.kernel.kernels)
    assert any("refined PolynomialShearWarp" in note for note in plan.notes)

    result = plan.run(target, 16, rng=2, max_iter=500)
    assert result.n_censored == 0
    base = result.estimate(lambda x: x[:, 0])
    cv = plan.estimate(target, result, lambda x: x[:, 0])
    assert np.isfinite(cv.value)
    assert cv.standard_error < base.standard_error


def test_plan_sampler_selects_multimodal_mixture_and_bounded_stein():
    target, init, _ = _bimodal_2d_target(separation=6.0, narrow_scale=1.0)
    plan = plan_sampler(target, init, rng=0)

    assert plan.strategy == "multimodal"
    assert plan.warp is None
    assert plan.modes is not None
    assert plan.modes.shape == (2, 2)
    assert isinstance(plan.kernel, kernels.Mixture)
    assert isinstance(plan.kernel.kernels[0], kernels.MALA)
    assert isinstance(plan.kernel.kernels[1], kernels.Independence)
    assert isinstance(plan.kernel.kernels[1].proposal, kernels.MixtureStudentT)
    assert isinstance(plan.initial, initial.StudentT)
    assert plan.allow_unbounded_poly is False
    assert plan.stein_field is not None

    result = plan.run(target, 16, rng=3, max_iter=500)
    assert result.n_censored == 0
    est = plan.estimate(target, result, lambda x: x[:, 0])
    assert np.isfinite(est.value)


def test_plan_sampler_keeps_unequal_width_modes_by_laplace_evidence():
    # Narrow mode peak is ~5.1 nats taller than wide mode in 2D (above find_modes's
    # default max_log_prob_drop=4.0), yet both modes hold 70%/30% Laplace mass.
    target, _, _ = _bimodal_2d_target(separation=6.0, narrow_scale=0.05)
    init = initial.StudentT(
        [[-3.0, 0.0], [3.0, 0.0]],
        [np.eye(2), 0.05**2 * np.eye(2)],
        df=5,
        weights=[0.5, 0.5],
    )
    plan = plan_sampler(target, init, rng=0)

    assert plan.strategy == "multimodal"
    assert plan.modes is not None
    assert len(plan.modes) == 2
    assert isinstance(plan.kernel, kernels.Mixture)
    proposal = plan.kernel.kernels[1].proposal
    assert isinstance(proposal, kernels.MixtureStudentT)
    assert len(proposal.weights) == 2
    assert np.all(proposal.weights > 0.2)


@pytest.mark.parametrize(
    ("ndim", "expect_mixture"),
    [(1, True), (3, True), (6, True), (10, False)],
)
def test_plan_sampler_unimodal_dimension_branches(ndim, expect_mixture):
    example = examples.gaussian(ndim, rho=0.4 if ndim > 1 else 0.0)
    target = Target(example.log_prob, grad=example.grad, vectorize=True)
    plan = plan_sampler(target, example.initial, rng=0)

    assert plan.strategy == "unimodal"
    assert plan.warp is None
    assert plan.modes is not None
    assert plan.modes.shape == (1, ndim)
    assert isinstance(plan.initial, initial.StudentT)
    assert plan.allow_unbounded_poly is True
    if expect_mixture:
        assert isinstance(plan.kernel, kernels.Mixture)
        assert isinstance(plan.kernel.kernels[0], kernels.MALA)
        assert isinstance(plan.kernel.kernels[1], kernels.Independence)
    else:
        assert isinstance(plan.kernel, kernels.MALA)


def test_plan_sampler_guards_singular_funnel_neck_when_warps_disabled():
    example = examples.funnel(4)
    target = Target(example.log_prob, grad=example.grad, vectorize=True)
    plan = plan_sampler(target, example.initial, rng=0, detect_warps=False)

    assert plan.strategy == "tamed"
    assert plan.warp is None
    assert plan.modes is None
    assert plan.allow_unbounded_poly is False
    assert isinstance(plan.initial, initial.Empirical)
    assert isinstance(plan.kernel, kernels.Mixture)
    assert isinstance(plan.kernel.kernels[0], kernels.TamedMALA)

    result = plan.run(target, 12, rng=5, max_iter=1000)
    assert result.n_censored == 0


def test_plan_sampler_handles_gradient_free_and_non_vectorized_targets():
    example = examples.gaussian(2, rho=0.3)
    target_nograd = Target(example.log_prob, vectorize=True)
    plan = plan_sampler(target_nograd, example.initial, rng=0)

    assert plan.strategy == "random_walk"
    assert plan.warp is None
    assert plan.stein_field is None
    assert isinstance(plan.kernel, kernels.RandomWalk)

    res = plan.run(target_nograd, 12, rng=1, max_iter=500)
    est = plan.estimate(target_nograd, res, lambda x: x[:, 0])
    base = res.estimate(lambda x: x[:, 0])
    assert np.isclose(est.value, base.value)

    # Scalar (non-vectorized) target with gradient.
    def scalar_lp(x):
        return float(example.log_prob(x[None, :])[0])

    def scalar_grad(x):
        return example.grad(x[None, :])[0]

    target_scalar = Target(scalar_lp, grad=scalar_grad, vectorize=False)
    plan_s = plan_sampler(target_scalar, example.initial, rng=0, pilot_replicates=6)
    assert plan_s.strategy == "unimodal"


def test_plan_sampler_is_deterministic_and_falls_back_on_uncapped_pilot_misses():
    example = examples.gaussian(2, rho=0.5)
    target_a = Target(example.log_prob, grad=example.grad, vectorize=True)
    target_b = Target(example.log_prob, grad=example.grad, vectorize=True)
    plan_a = plan_sampler(target_a, example.initial, rng=42)
    plan_b = plan_sampler(target_b, example.initial, rng=42)

    assert plan_a.strategy == plan_b.strategy
    assert (plan_a.k, plan_a.m, plan_a.lag) == (plan_b.k, plan_b.m, plan_b.lag)
    assert plan_a.notes == plan_b.notes
    assert plan_a.modes is not None
    assert plan_b.modes is not None
    assert np.array_equal(plan_a.modes, plan_b.modes)

    # With pilot_max_iter=2 on a 12D Gaussian, pairs do not meet -> fallback window triggers.
    gauss_hi = examples.gaussian(12, rho=0.8)
    target_hi = Target(gauss_hi.log_prob, grad=gauss_hi.grad, vectorize=True)
    plan_fb = plan_sampler(
        target_hi, gauss_hi.initial, rng=42, pilot_replicates=4, pilot_max_iter=2
    )
    assert any("fallback window" in note for note in plan_fb.notes)
    assert (plan_fb.k, plan_fb.m) == (6, 36)


def test_plan_sampler_and_plan_methods_validate_inputs():
    example = examples.gaussian(2)
    target = Target(example.log_prob, grad=example.grad, vectorize=True)

    with pytest.raises(TypeError, match="target"):
        plan_sampler(example.log_prob, example.initial)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="log-density"):
        plan_sampler(Target(None), example.initial)
    with pytest.raises(ValueError, match="max_modes"):
        plan_sampler(target, example.initial, max_modes=0)
    with pytest.raises(ValueError, match="pilot_replicates"):
        plan_sampler(target, example.initial, pilot_replicates=1)
    with pytest.raises(ValueError, match="pilot_max_iter"):
        plan_sampler(target, example.initial, pilot_max_iter=1)
    with pytest.raises(TypeError, match="detect_warps"):
        plan_sampler(target, example.initial, detect_warps="yes")  # type: ignore[arg-type]

    empty_target = Target(lambda x: np.full(len(x), -np.inf), vectorize=True)
    with pytest.raises(ValueError, match="-inf log-density"):
        plan_sampler(empty_target, example.initial, rng=0)

    plan = plan_sampler(target, example.initial, rng=0, pilot_replicates=6)
    with pytest.raises(TypeError, match="target"):
        plan.run("not_target", 8)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_replicates"):
        plan.run(target, 1)

    res = plan.run(target, 8, rng=1)
    with pytest.raises(TypeError, match="result"):
        plan.estimate(target, "not_result", lambda x: x[:, 0])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="target"):
        plan.estimate("not_target", res, lambda x: x[:, 0])  # type: ignore[arg-type]


@pytest.mark.slow
def test_plan_sampler_unbiased_across_all_four_geometry_branches():
    # Seeded statistical unbiasedness checks across warped shear, warped exponential,
    # multimodal, and unimodal smooth targets, with independent planning and run seeds.
    # 1. Banana (warped_shear)
    banana = examples.banana()
    t_banana = Target(banana.log_prob, grad=banana.grad, vectorize=True)
    p_banana = plan_sampler(t_banana, banana.initial, rng=100)
    assert p_banana.strategy == "warped_shear"
    r_banana = p_banana.run(t_banana, 80, rng=101, max_iter=2000)
    assert r_banana.n_censored == 0
    est_b_base = r_banana.estimate(lambda x: x[:, 0])
    est_b_cv = p_banana.estimate(t_banana, r_banana, lambda x: x[:, 0])
    assert abs(est_b_base.value - banana.mean[0]) <= 3.5 * est_b_base.standard_error
    assert abs(est_b_cv.value - banana.mean[0]) <= 3.5 * est_b_cv.standard_error
    assert est_b_cv.standard_error < 0.5 * est_b_base.standard_error

    # 2. Funnel (warped_exponential)
    funnel = examples.funnel(4)
    t_funnel = Target(funnel.log_prob, grad=funnel.grad, vectorize=True)
    p_funnel = plan_sampler(t_funnel, funnel.initial, rng=200)
    assert p_funnel.strategy == "warped_exponential"
    r_funnel = p_funnel.run(t_funnel, 80, rng=201, max_iter=2000)
    assert r_funnel.n_censored == 0
    est_f_base = r_funnel.estimate(lambda x: x[:, 0])
    est_f_cv = p_funnel.estimate(t_funnel, r_funnel, lambda x: x[:, 0])
    assert abs(est_f_base.value - 0.0) <= 3.5 * est_f_base.standard_error
    assert abs(est_f_cv.value - 0.0) <= 3.5 * est_f_cv.standard_error

    # 3. Bimodal mixture (multimodal)
    t_mix, init_mix, mean_mix = _bimodal_2d_target(separation=6.0, narrow_scale=1.0)
    p_mix = plan_sampler(t_mix, init_mix, rng=300)
    assert p_mix.strategy == "multimodal"
    r_mix = p_mix.run(t_mix, 80, rng=301, max_iter=2000)
    assert r_mix.n_censored == 0
    est_m = p_mix.estimate(t_mix, r_mix, lambda x: x[:, 0])
    assert abs(est_m.value - mean_mix[0]) <= 3.5 * est_m.standard_error

    # 4. Correlated Gaussian (unimodal)
    gauss = examples.gaussian(4, rho=0.7)
    t_gauss = Target(gauss.log_prob, grad=gauss.grad, vectorize=True)
    p_gauss = plan_sampler(t_gauss, gauss.initial, rng=400)
    assert p_gauss.strategy == "unimodal"
    r_gauss = p_gauss.run(t_gauss, 80, rng=401, max_iter=2000)
    assert r_gauss.n_censored == 0
    est_g_base = r_gauss.estimate(lambda x: x[:, 0])
    est_g_cv = p_gauss.estimate(t_gauss, r_gauss, lambda x: x[:, 0])
    assert abs(est_g_cv.value - gauss.mean[0]) <= 3.5 * est_g_cv.standard_error
    assert est_g_cv.standard_error < 0.5 * est_g_base.standard_error
