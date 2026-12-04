import pickle

import numpy as np
import pytest
from scipy import integrate, stats

from references import P_MIN, assert_z_scores, dense, gaussian_log_prob, reflection
from telescopic import engine, examples, initial, sample
from telescopic.kernels import MALA, State, TamedMALA
from telescopic.results import Result
from telescopic.target import Target
from telescopic.testing import check_coupling, fixed_draws, random_draws

TARGET = Target(gaussian_log_prob, grad=lambda x: -x, vectorize=True)


def state(points):
    points = np.array(points, dtype=np.float64, ndmin=2)
    return State(points, gaussian_log_prob(points), -points)


def banana_log_prob(x):
    return -0.5 * (x[..., 0] ** 2 + (x[..., 1] - x[..., 0] ** 2) ** 2)


def banana_grad(x):
    shift = x[..., 1] - x[..., 0] ** 2
    return np.stack([-x[..., 0] + 2 * x[..., 0] * shift, -shift], axis=-1)


BANANA = Target(banana_log_prob, grad=banana_grad, vectorize=True)
CHOL = np.linalg.cholesky(np.array([[1.0, 0.3], [0.3, 0.5]]))
COV = CHOL @ CHOL.T


def banana_state(points):
    points = np.array(points, dtype=np.float64, ndmin=2)
    return State(points, banana_log_prob(points), banana_grad(points))


def tamed_mean(point, epsilon, alpha):
    factor = epsilon * CHOL
    raw = factor.T @ banana_grad(point)
    d = raw / (1.0 + alpha * np.abs(raw))
    return point + 0.5 * factor @ d


def tamed_mala_reference(x, proposal, u, epsilon, alpha):
    # Independent Metropolis-Hastings reference with exact asymmetric Gaussian densities.
    factor = epsilon * CHOL

    def log_q(to, start):
        residual = np.linalg.solve(factor, to - tamed_mean(start, epsilon, alpha))
        return -0.5 * float(residual @ residual)

    log_alpha = float(banana_log_prob(proposal) - banana_log_prob(x))
    log_alpha += log_q(x, proposal) - log_q(proposal, x)
    return (proposal if np.log(u) < log_alpha else x), min(1.0, float(np.exp(log_alpha)))


# Oracle tests: draw for draw against an independent reference.


@pytest.mark.parametrize("alpha", [0.5, 2.0])
@pytest.mark.parametrize("u", [0.3, 0.85])
def test_tamed_mala_step_matches_the_reference_with_both_proposal_densities(alpha, u):
    x, z, epsilon = np.array([0.8, -0.4]), np.array([-1.0, 1.5]), 0.9
    proposal = tamed_mean(x, epsilon, alpha) + epsilon * CHOL @ z
    expected, prob = tamed_mala_reference(x, proposal, u, epsilon, alpha)
    kernel = TamedMALA(epsilon, cov=COV, alpha=alpha)
    new, acceptance = kernel.step(BANANA, banana_state(x), fixed_draws([z], [[u]]))
    np.testing.assert_allclose(new.x[0], expected, atol=1e-12)
    np.testing.assert_allclose(new.log_prob[0], banana_log_prob(expected), atol=1e-12)
    np.testing.assert_allclose(new.grad[0], banana_grad(expected), atol=1e-12)
    np.testing.assert_allclose(acceptance[0], prob, atol=1e-12)


@pytest.mark.parametrize("gap", [2.0, 0.05, 0.0])
@pytest.mark.parametrize("u_accept", [0.05, 0.6])
def test_tamed_mala_reflection_coupling_matches_the_reference(gap, u_accept):
    x, z, u_meet, epsilon, alpha = np.array([0.5, 0.2]), np.array([0.3, -0.7]), 0.4, 0.8, 0.5
    y = x + gap
    px, py, _ = reflection(
        tamed_mean(x, epsilon, alpha),
        tamed_mean(y, epsilon, alpha),
        epsilon * CHOL,
        z,
        u_meet,
    )
    kernel = TamedMALA(epsilon, cov=COV, alpha=alpha)
    new_x, new_y = kernel.coupled_step(
        BANANA, banana_state(x), banana_state(y), fixed_draws([z], [[u_meet, u_accept]])
    )
    for start, proposal, new in ((x, px, new_x), (y, py, new_y)):
        expected, _ = tamed_mala_reference(start, proposal, u_accept, epsilon, alpha)
        np.testing.assert_allclose(new.x[0], expected, atol=1e-12)
        np.testing.assert_allclose(new.grad[0], banana_grad(expected), atol=1e-12)


def test_tamed_mala_approaches_mala_as_alpha_becomes_tiny():
    x, y = np.array([0.5, -0.2]), np.array([-0.3, 0.4])
    z = np.array([0.4, -0.6])
    tamed = TamedMALA(0.7, cov=COV, alpha=1e-12)
    untamed = MALA(0.7, cov=COV)
    moved_t, acc_t = tamed.step(BANANA, banana_state(x), fixed_draws([z], [[0.4]]))
    moved_m, acc_m = untamed.step(BANANA, banana_state(x), fixed_draws([z], [[0.4]]))
    np.testing.assert_allclose(moved_t.x, moved_m.x, atol=1e-10)
    np.testing.assert_allclose(acc_t, acc_m, atol=1e-10)
    tx, ty = tamed.coupled_step(
        BANANA, banana_state(x), banana_state(y), fixed_draws([z], [[0.3, 0.4]])
    )
    mx, my = untamed.coupled_step(
        BANANA, banana_state(x), banana_state(y), fixed_draws([z], [[0.3, 0.4]])
    )
    np.testing.assert_allclose(tx.x, mx.x, atol=1e-10)
    np.testing.assert_allclose(ty.x, my.x, atol=1e-10)


# Exact one-step marginal law and faithfulness.


def one_step_law_1d(step_size, alpha, x):
    # Exact 1-D moved density on N(0, 1): q(. | y) = N(mu(y), e^2) with
    # mu(y) = y + (e / 2) * (-e y) / (1 + alpha * e * |y|).
    def mean(y):
        h = -step_size * y
        return y + 0.5 * step_size * h / (1.0 + alpha * np.abs(h))

    log_q = stats.norm(0.0, step_size).logpdf
    grid = np.linspace(x - 15.0, x + 15.0, 60_001)
    log_alpha = -0.5 * (grid**2 - x**2) + log_q(x - mean(grid)) - log_q(grid - mean(x))
    moved_density = np.exp(log_q(grid - mean(x)) + np.minimum(0.0, log_alpha))
    cdf = integrate.cumulative_trapezoid(moved_density, grid, initial=0.0)
    return max(0.0, 1.0 - float(cdf[-1])), lambda t: np.interp(t, grid, cdf / cdf[-1])


@pytest.mark.parametrize("alpha", [0.5, 2.0])
@pytest.mark.parametrize("gap", [0.0, 0.1, 3.0])
def test_each_chain_of_a_tamed_mala_coupled_step_has_the_exact_one_step_law(alpha, gap):
    kernel = TamedMALA(0.9, cov=np.eye(1), alpha=alpha)
    n = 20_000
    x0, y0 = 0.4, 0.4 + gap
    start_x = state(np.full((n, 1), x0))
    start_y = state(np.full((n, 1), y0))
    new_x, new_y = kernel.coupled_step(TARGET, start_x, start_y, random_draws(n, 4))
    for start, new in ((x0, new_x.x[:, 0]), (y0, new_y.x[:, 0])):
        stay, cdf = one_step_law_1d(0.9, alpha, start)
        stayed = new == start
        assert stats.binomtest(int(stayed.sum()), n, stay).pvalue > P_MIN
        assert stats.kstest(new[~stayed], cdf).pvalue > P_MIN


def test_tamed_mala_coupling_passes_check_coupling_in_three_dimensions():
    kernel = TamedMALA(0.8, cov=dense(3), alpha=0.5)
    x0, y0 = np.random.default_rng(5).standard_normal((2, 3))
    report = check_coupling(kernel, TARGET, x0, y0, n=20_000, rng=6)
    assert report.passed(P_MIN), report
    assert report.stale == 0
    assert report.near_misses == 0
    assert report.met > 0


# Absorbing diagonal, evaluation sharing, batch invariance, and state handling.


@pytest.mark.parametrize("vectorize", [False, True])
def test_tamed_mala_equal_states_stay_equal(vectorize):
    target = Target(gaussian_log_prob, grad=lambda x: -x, vectorize=vectorize)
    kernel = TamedMALA(0.8, cov=dense(3), alpha=0.5)
    points = np.random.default_rng(9).standard_normal((50, 3))
    state_x, state_y = state(points), state(points.copy())
    for step in range(100):
        state_x, state_y = kernel.coupled_step(target, state_x, state_y, random_draws(50, step))
        np.testing.assert_array_equal(state_x.x, state_y.x)
        np.testing.assert_array_equal(state_x.log_prob, state_y.log_prob)
        np.testing.assert_array_equal(state_x.grad, state_y.grad)


def test_tamed_mala_identical_proposals_cost_one_evaluation():
    target = Target(gaussian_log_prob, grad=lambda x: -x, vectorize=True)
    x = state(np.zeros((50, 2)))
    TamedMALA(0.8, cov=np.eye(2)).coupled_step(target, x, x, random_draws(50, 2))
    assert target.n_log_prob == 50
    assert target.n_grad == 50


def test_tamed_mala_row_transition_does_not_depend_on_the_rest_of_the_batch():
    d, n = 6, 16
    target = Target(gaussian_log_prob, grad=lambda x: -x, vectorize=False)
    kernel = TamedMALA(0.7, cov=0.25 * dense(d), alpha=0.5)
    rng = np.random.default_rng(15)
    x, y = rng.standard_normal((n, d)), rng.standard_normal((n, d))
    normals, uniforms = rng.standard_normal((n, 2 * d)), rng.random((n, 4))

    def transition(rows):
        draws = fixed_draws(normals[rows], uniforms[rows])
        moved, _ = kernel.step(target, state(x[rows]), draws)
        new_x, new_y = kernel.coupled_step(target, state(x[rows]), state(y[rows]), draws)
        return np.stack([moved.x, new_x.x, new_y.x], axis=1)

    alone = np.concatenate([transition(np.array([row])) for row in range(n)])
    batch = transition(np.arange(n))
    np.testing.assert_array_equal(alone, batch)


def test_tamed_mala_consumes_documented_draws():
    kernel = TamedMALA(0.5, cov=np.eye(2), alpha=0.5)
    start = state([0.1, -0.2])
    for (normals, uniforms), call in (((2, 1), "step"), ((2, 2), "coupled_step")):
        args = (start,) if call == "step" else (start, state([0.3, 0.4]))
        exact = fixed_draws([np.full(normals, 0.1)], [np.full(uniforms, 0.1)])
        getattr(kernel, call)(TARGET, *args, exact)
        short = fixed_draws([np.full(normals, 0.1)], [np.full(uniforms - 1, 0.1)])
        with pytest.raises(IndexError, match="exhausted"):
            getattr(kernel, call)(TARGET, *args, short)


def test_tamed_mala_leaves_inputs_unchanged_and_carries_unknown_extra_fields():
    kernel = TamedMALA(0.8, cov=np.eye(2), alpha=0.5)
    rng = np.random.default_rng(17)
    n = 16
    x, y = state(rng.standard_normal((n, 2))), state(rng.standard_normal((n, 2)))
    extra_x = {"tag": rng.standard_normal((n, 3))}
    extra_y = {"tag": rng.standard_normal((n, 3))}
    x.extra, y.extra = extra_x, extra_y
    before = [a.copy() for a in (x.x, x.log_prob, x.grad, y.x, y.log_prob, y.grad)]
    expected_extra = (extra_x["tag"].copy(), extra_y["tag"].copy())

    moved, _ = kernel.step(TARGET, x, random_draws(n, 18))
    new_x, new_y = kernel.coupled_step(TARGET, x, y, random_draws(n, 19))

    for arr, orig in zip((x.x, x.log_prob, x.grad, y.x, y.log_prob, y.grad), before, strict=True):
        np.testing.assert_array_equal(arr, orig)
    for res, expected in zip(
        (moved, new_x, new_y), (expected_extra[0], *expected_extra), strict=True
    ):
        np.testing.assert_array_equal(res.extra["tag"], expected)
        assert not np.shares_memory(res.extra["tag"], extra_x["tag"])
        assert not np.shares_memory(res.extra["tag"], extra_y["tag"])


def test_tamed_mala_survives_pickling_and_formats_repr():
    untamed_repr = repr(TamedMALA(alpha=0.25))
    assert untamed_repr == "TamedMALA(step_size=None, cov=None, alpha=0.25)"

    kernel = TamedMALA(0.6, cov=COV, alpha=0.75)
    assert repr(kernel) == "TamedMALA(step_size=0.6, cov=<2x2>, alpha=0.75)"
    restored = pickle.loads(pickle.dumps(kernel))
    assert repr(restored) == repr(kernel)

    rng = np.random.default_rng(21)
    sx, sy = banana_state(rng.standard_normal((20, 2))), banana_state(rng.standard_normal((20, 2)))
    ax, ay = kernel.coupled_step(BANANA, sx, sy, random_draws(20, 22))
    bx, by = restored.coupled_step(BANANA, sx, sy, random_draws(20, 22))
    np.testing.assert_array_equal(ax.x, bx.x)
    np.testing.assert_array_equal(ay.x, by.x)


# Numerical safety: overflowing drift and starts outside support.


def test_tamed_mala_with_overflowing_drift_or_proposal_emits_no_warning():
    # Overflowing raw whitened drift (step_size * grad -> +-inf) is tamed to +-1/alpha
    # without warnings and yields finite proposals.
    laplace = Target(
        lambda x: -np.sum(np.abs(x), axis=-1),
        grad=lambda x: -np.sign(x) * 1e308,
        vectorize=True,
    )
    kernel = TamedMALA(10.0, cov=[[1.0]], alpha=0.5)
    sx = kernel.init_state(laplace, np.array([[1.0], [-1.0]]))
    sy = kernel.init_state(laplace, np.array([[-1.0], [1.5]]))
    factor, _ = kernel._ready()
    np.testing.assert_array_equal(kernel._drift(sx, factor, blas=True), [[-2.0], [2.0]])
    moved, _ = kernel.step(laplace, sx, fixed_draws([[0.3], [-0.4]], [[0.5], [0.5]]))
    new_x, new_y = kernel.coupled_step(
        laplace, sx, sy, fixed_draws([[0.3], [-0.4]], [[0.5, 0.5], [0.5, 0.5]])
    )
    assert np.all(np.isfinite(moved.x))
    assert np.all(np.isfinite(new_x.x))
    assert np.all(np.isfinite(new_y.x))

    # Overflowing proposal positions (x' -> +-inf) are rejected without warnings.
    huge = TamedMALA(1e308, cov=[[1.0]], alpha=0.5)
    x, y = state([[1.0], [1.0]]), state([[-1.0], [1.5]])
    draws = fixed_draws(np.array([[4.0], [-4.0]]), np.full((2, 2), 0.5))
    kept_x, kept_y = huge.coupled_step(TARGET, x, y, draws)
    np.testing.assert_array_equal(kept_x.x, x.x)
    np.testing.assert_array_equal(kept_y.x, y.x)


def test_tamed_mala_enters_support_from_a_start_outside_it():
    half_normal = Target(
        lambda x: np.where(x[:, 0] > 0, -0.5 * x[:, 0] ** 2, -np.inf),
        grad=lambda x: np.where(x > 0, -x, np.nan),
        vectorize=True,
    )
    kernel = TamedMALA(1.0, cov=np.eye(1), alpha=0.5)
    start = kernel.init_state(half_normal, np.array([[-0.5], [-0.5]]))
    np.testing.assert_array_equal(start.grad, 0.0)
    moved, _ = kernel.step(half_normal, start, fixed_draws([[1.0], [-1.0]], [[0.5], [0.5]]))
    np.testing.assert_array_equal(moved.x, [[0.5], [-0.5]])


# Tuning and with_step_size.


def test_tamed_mala_tune_sets_cov_and_step_size_and_preserves_alpha():
    example = examples.gaussian(3, 0.5)
    target = Target(example.log_prob, grad=example.grad, vectorize=True)

    untuned = TamedMALA(alpha=0.75)
    assert not untuned.is_tuned
    tuned, report = untuned.tune(target, example.initial, rng=0)
    assert isinstance(tuned, TamedMALA)
    assert tuned.is_tuned
    assert not untuned.is_tuned
    assert tuned.alpha == 0.75
    assert tuned.step_size is not None
    assert tuned.step_size > 0
    assert tuned.cov is not None
    assert tuned.cov.shape == (3, 3)
    assert report is not None

    # Already tuned returns self and None report.
    same, no_report = tuned.tune(target, example.initial, rng=0)
    assert same is tuned
    assert no_report is None

    # with_step_size preserves cov and alpha without mutating the original.
    resized = tuned.with_step_size(0.4)
    assert isinstance(resized, TamedMALA)
    assert resized.step_size == 0.4
    assert resized.alpha == 0.75
    np.testing.assert_array_equal(resized.cov, tuned.cov)
    assert tuned.step_size != 0.4

    # Partial tuning keeps the provided parameter and tunes only the missing one.
    fixed_step, _ = TamedMALA(0.6, alpha=0.3).tune(target, example.initial, rng=1)
    assert isinstance(fixed_step, TamedMALA)
    assert fixed_step.step_size == 0.6
    assert fixed_step.alpha == 0.3
    assert fixed_step.cov is not None

    fixed_cov, _ = TamedMALA(cov=example.cov, alpha=0.3).tune(target, example.initial, rng=1)
    assert isinstance(fixed_cov, TamedMALA)
    assert fixed_cov.alpha == 0.3
    np.testing.assert_array_equal(fixed_cov.cov, example.cov)
    assert fixed_cov.step_size is not None
    assert fixed_cov.step_size > 0


# Stiff-gradient / Neal's funnel stability.


def neals_funnel_target(d=6, sigma_v=3.0):
    def log_prob(x):
        v = x[..., 0]
        rest = x[..., 1:]
        return (
            -0.5 * (v / sigma_v) ** 2
            - 0.5 * (d - 1) * v
            - 0.5 * np.exp(-v) * np.sum(rest**2, axis=-1)
        )

    def grad(x):
        v = x[..., 0]
        rest = x[..., 1:]
        inv_var = np.exp(-v)
        dv = -v / (sigma_v**2) - 0.5 * (d - 1) + 0.5 * inv_var * np.sum(rest**2, axis=-1)
        drest = -inv_var[..., None] * rest
        return np.concatenate([dv[..., None], drest], axis=-1)

    return Target(log_prob, grad=grad, vectorize=True)


def test_tamed_mala_bounds_drift_and_stays_stable_in_neals_funnel_neck():
    d = 6
    funnel = neals_funnel_target(d=d, sigma_v=3.0)
    # Deep in the funnel neck (v = -8, exp(-v) ~ 2981): raw gradient norm exceeds 2e3.
    neck = np.zeros((200, d))
    neck[:, 0] = -8.0
    neck[:, 1:] = 0.25
    start = TamedMALA(0.5, cov=np.eye(d), alpha=0.5).init_state(funnel, neck)
    assert np.linalg.norm(start.grad[0]) > 1e3

    tamed = TamedMALA(0.5, cov=np.eye(d), alpha=0.5)
    untamed = MALA(0.5, cov=np.eye(d))

    # Tamed whitened drift is bounded coordinate-wise by 1 / alpha = 2.0.
    factor, _ = tamed._ready()
    drift = tamed._drift(start, factor, blas=True)
    assert np.all(np.isfinite(drift))
    assert np.max(np.abs(drift)) < 1.0 / tamed.alpha

    # From the neck, untamed MALA shoots far out and rejects nearly every proposal, while
    # TamedMALA keeps proposals local and moves reliably without non-finite states.
    tamed_state, tamed_acc = tamed.step(funnel, start, random_draws(200, 10))
    _, mala_acc = untamed.step(funnel, start, random_draws(200, 10))
    assert np.all(np.isfinite(tamed_state.x))
    assert np.all(np.isfinite(tamed_state.log_prob))
    assert float(np.mean(mala_acc)) < 1e-3
    assert float(np.mean(tamed_acc)) > 0.1

    # Multi-step coupled run from the neck stays finite and contracts toward the bulk.
    sx = start.take(slice(0, 32))
    sy = tamed.init_state(funnel, neck[:32] + 0.05)
    for t in range(25):
        sx, sy = tamed.coupled_step(funnel, sx, sy, random_draws(32, 100 + t))
    assert np.all(np.isfinite(sx.x))
    assert np.all(np.isfinite(sy.x))


# Input validation.


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"alpha": 0.0}, ValueError, r"alpha must be in \(0, inf\)"),
        ({"alpha": -0.5}, ValueError, r"alpha must be in \(0, inf\)"),
        ({"alpha": np.inf}, ValueError, r"alpha must be in \(0, inf\)"),
        ({"alpha": -np.inf}, ValueError, r"alpha must be in \(0, inf\)"),
        ({"alpha": np.nan}, ValueError, r"alpha must be in \(0, inf\)"),
        ({"alpha": "0.5"}, TypeError, "alpha must be a real number"),
        ({"alpha": True}, TypeError, "alpha must be a real number"),
        ({"alpha": None}, TypeError, "alpha must be a real number"),
        ({"step_size": 0.0}, ValueError, r"step_size must be in \(0, inf\)"),
        ({"step_size": -1.0}, ValueError, r"step_size must be in \(0, inf\)"),
        ({"step_size": np.inf}, ValueError, r"step_size must be in \(0, inf\)"),
        ({"step_size": np.nan}, ValueError, r"step_size must be in \(0, inf\)"),
        ({"step_size": "0.5"}, TypeError, "step_size must be a real number"),
        ({"cov": [[1.0, 2.0], [2.0, 1.0]]}, ValueError, "positive definite"),
        ({"cov": [[1.0, 0.5], [0.0, 1.0]]}, ValueError, "symmetric"),
        ({"cov": np.ones((2, 3))}, ValueError, "square"),
        ({"cov": [["a"]]}, TypeError, "cov must be real numbers"),
    ],
)
def test_tamed_mala_rejects_invalid_parameters(kwargs, error, message):
    with pytest.raises(error, match=message):
        TamedMALA(**kwargs)


def test_tamed_mala_with_step_size_validates_and_untuned_refuses_to_step():
    kernel = TamedMALA(0.5, cov=np.eye(2))
    with pytest.raises(ValueError, match=r"step_size must be in \(0, inf\)"):
        kernel.with_step_size(0.0)
    with pytest.raises(TypeError, match="step_size must be a real number"):
        kernel.with_step_size("0.5")

    untuned = TamedMALA()
    with pytest.raises(ValueError, match="TamedMALA needs step_size and cov"):
        untuned.step(TARGET, state([0.0]), fixed_draws([[0.0]], [[0.5]]))
    with pytest.raises(ValueError, match="TamedMALA needs step_size and cov"):
        untuned.coupled_step(
            TARGET, state([0.0]), state([1.0]), fixed_draws([[0.0]], [[0.5, 0.5]])
        )

    with pytest.raises(ValueError, match="needs the gradient"):
        kernel.check_target(Target(gaussian_log_prob, vectorize=True))
    with pytest.raises(ValueError, match="works in 2 dimensions"):
        kernel.check_ndim(3)


# Slow end-to-end unbiasedness check.


@pytest.mark.slow
def test_tamed_mala_produces_unbiased_estimates_on_correlated_gaussian_and_banana():
    example = examples.gaussian(3, 0.7)

    def gaussian_z(n, rng):
        result = sample(
            example.log_prob,
            example.initial,
            n_replicates=n,
            grad=example.grad,
            kernel=TamedMALA(alpha=0.5),
            vectorize=True,
            rng=rng,
        )
        mean_est = result.mean()
        second_est = result.estimate(lambda x: x**2)
        expected_second = example.mean**2 + np.diag(example.cov)
        return np.concatenate(
            [
                (mean_est.value - example.mean) / mean_est.standard_error,
                (second_est.value - expected_second) / second_est.standard_error,
            ]
        )

    assert_z_scores(gaussian_z, 200, seed=101)

    # Non-Gaussian banana: x_0 ~ N(0, 1), x_1 | x_0 ~ N(x_0^2, 1), so E[x] = [0, 1].
    # Start off-center with small k so the telescoping bias correction is active.
    banana_mean = np.array([0.0, 1.0])
    banana_kernel = TamedMALA(0.5, cov=np.diag([1.0, 3.0]), alpha=0.5)
    banana_init = initial.Normal([1.5, 2.5], [0.5, 0.5])

    def banana_z(n, rng):
        replicates = engine.run(
            BANANA, banana_kernel, banana_init, range(n), k=5, m=30, lag=5, rng=rng
        )
        est = Result(replicates).mean()
        return (est.value - banana_mean) / est.standard_error

    assert_z_scores(banana_z, 400, seed=102)
