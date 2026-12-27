import _frozen_kernels
import numpy as np
import pytest
from scipy import integrate, special, stats

from references import P_MIN, Normal, dense, gaussian_log_prob, metropolis, reflection
from telescopic import couplings, engine, initial, tuning
from telescopic._linalg import matvec
from telescopic.kernels import (
    HMC,
    MALA,
    Gibbs,
    Independence,
    Kernel,
    Mixture,
    MultivariateT,
    RandomWalk,
    State,
    TamedMALA,
    hmc,
    independence,
)
from telescopic.kernels import metropolis as metropolis_hastings
from telescopic.kernels.base import acceptance
from telescopic.target import Target
from telescopic.testing import check_coupling, fixed_draws, random_draws

# N(0, I); gradient-free kernels evaluate the gradient only for states that carry one.
TARGET = Target(gaussian_log_prob, grad=lambda x: -x, vectorize=True)
NAMES = [
    "reflection",
    "maximal",
    "independence",
    "mixture",
    "mala",
    "tamed-mala",
    "hmc",
    "gibbs",
    "gibbs-crn",
    "gibbs-crn-uniform",
]


def state(points, grad=False):
    points = np.array(points, dtype=np.float64, ndmin=2)
    return State(points, gaussian_log_prob(points), -points if grad else None)


def shifted(point, block):
    # Depends on the other coordinates, so that coupled chains draw from different laws;
    # in one dimension it is N(0, 1), the target.
    return Normal(0.5 * (point.sum() - point[block]), 1.0)


BOX_COV = {size: np.eye(size) / 3 for size in (1, 2)}


class Box:
    """Independent uniforms on [center - 1, center + 1], without ppf. Its mean and cov
    made the normal map of common random numbers take it for a normal."""

    def __init__(self, center, size):
        self.mean, self.cov = np.full(size, center), BOX_COV[size]

    def rvs(self, *, random_state):
        return self.mean + random_state.uniform(-1.0, 1.0, len(self.mean))


def shifted_box(point, block):
    return Box(0.5 * (point.sum() - point[block]), 1)


def kernels(cov):
    d = len(cov)
    return {
        "reflection": RandomWalk(cov, scale=1.0),
        "maximal": RandomWalk(cov, scale=1.0, coupling="maximal"),
        "independence": Independence(MultivariateT(np.zeros(d), 1.5 * cov, df=None)),
        "mixture": Mixture([RandomWalk(cov, scale=0.5), RandomWalk(cov, scale=2.0)], [0.3, 0.7]),
        "mala": MALA(0.9, cov=cov),
        "tamed-mala": TamedMALA(0.9, cov=cov, alpha=0.5),
        "hmc": HMC(0.3, 4, cov=cov, meeting_weight=0.3, meeting_scale=0.5),
        "gibbs": Gibbs(shifted, [[i] for i in range(d)], eta=0.5),
        "gibbs-crn": Gibbs(shifted, [[i] for i in range(d)], coupling="crn"),
        "gibbs-crn-uniform": Gibbs(shifted_box, [[i] for i in range(d)], coupling="crn"),
    }


# Oracle tests: draw for draw against independent references.


@pytest.mark.parametrize("accept", [True, False])
def test_random_walk_step_matches_the_reference(accept):
    rng = np.random.default_rng(1)
    cov = np.array([[2.0, 0.5, 0.0], [0.5, 1.0, 0.2], [0.0, 0.2, 0.5]])
    chol = 2.38 / np.sqrt(3) * np.linalg.cholesky(cov)  # the default scale, 2.38 / sqrt(d)
    x, z = rng.standard_normal(3), rng.standard_normal(3)
    ratio = np.exp(gaussian_log_prob(x + chol @ z) - gaussian_log_prob(x))
    u = min(0.999, ratio * (0.5 if accept else 1.5))
    new, acceptance = RandomWalk(cov).step(TARGET, state(x), fixed_draws([z], [[u]]))
    expected = metropolis(x, x + chol @ z, gaussian_log_prob, u)
    np.testing.assert_allclose(acceptance[0], min(1.0, ratio), atol=1e-12)
    np.testing.assert_allclose(new.x[0], expected, atol=1e-12)
    np.testing.assert_allclose(new.log_prob[0], gaussian_log_prob(expected), atol=1e-12)


def test_a_uniform_of_zero_rejects_a_proposal_of_zero_density():
    # random() can draw 0, whose log is -inf: the test log u < log ratio must be strict.
    half_line = Target(lambda x: np.where(x[:, 0] > 0, 0.0, -np.inf), vectorize=True)
    start = State(np.array([[1.0]]), np.array([0.0]))
    draws = fixed_draws([[-5.0]], [[0.0]])
    moved, _ = RandomWalk(np.eye(1), scale=1.0).step(half_line, start, draws)
    assert moved.x[0, 0] == 1.0


def test_a_nan_log_ratio_has_acceptance_probability_zero():
    # -inf - -inf, a move between points of zero density; dual averaging needs a number.
    probabilities = acceptance(np.array([np.nan, -np.inf, 0.5, 0.0]))
    np.testing.assert_array_equal(probabilities, [0.0, 0.0, 1.0, 1.0])


@pytest.mark.parametrize("gap", [3.0, 0.05, 0.0])
@pytest.mark.parametrize("u_accept", [0.01, 0.6, 0.999])
def test_random_walk_reflection_coupling_matches_the_reference(gap, u_accept):
    rng = np.random.default_rng(2)
    x, z, u_meet = rng.standard_normal(2), rng.standard_normal(2), 0.3
    y = x + gap
    px, py, _ = reflection(x, y, 0.8 * np.eye(2), z, u_meet)
    kernel = RandomWalk(np.eye(2), scale=0.8)
    new_x, new_y = kernel.coupled_step(
        TARGET, state(x), state(y), fixed_draws([z], [[u_meet, u_accept]])
    )
    np.testing.assert_allclose(
        new_x.x[0], metropolis(x, px, gaussian_log_prob, u_accept), atol=1e-12
    )
    np.testing.assert_allclose(
        new_y.x[0], metropolis(y, py, gaussian_log_prob, u_accept), atol=1e-12
    )


def test_identical_proposals_cost_one_evaluation():
    # From equal states the reflection coupling proposes one point for both chains.
    target = Target(gaussian_log_prob, vectorize=True)
    x = state(np.zeros((50, 2)))
    RandomWalk(np.eye(2)).coupled_step(target, x, x, random_draws(50, 2))
    assert target.n_log_prob == 50


def test_independence_kernels_share_the_proposal_and_meet_when_both_accept():
    # With a N(0, I) proposal on a N(0, I) target the weights are constant, so both chains
    # accept the shared proposal x' = z whatever u < 1 is.
    proposal = MultivariateT(np.zeros(2), np.eye(2), df=None)
    z = np.array([0.3, -0.4])
    new_x, new_y = Independence(proposal).coupled_step(
        TARGET, state([0.1, 0.2]), state([2.5, -1.0]), fixed_draws([z], [[0.5]])
    )
    np.testing.assert_array_equal(new_x.x[0], z)
    np.testing.assert_array_equal(new_y.x[0], z)


class Shift(Kernel):
    """A deterministic test kernel that moves every chain by a fixed amount."""

    def __init__(self, amount):
        self.amount = amount

    def step(self, target, state, draws):
        return State(state.x + self.amount, state.log_prob), np.full(len(state), self.amount)

    def coupled_step(self, target, state_x, state_y, draws):
        return self.step(target, state_x, draws)[0], self.step(target, state_y, draws)[0]


@pytest.mark.parametrize("weights", [[0.25, 0.75], [1.0, 3.0]], ids=["normalized", "unnormalized"])
def test_mixture_gives_both_chains_the_component_its_uniform_selects(weights):
    n = 4000
    uniforms = np.random.default_rng(3).random((n, 1))
    kernel = Mixture([Shift(1.0), Shift(100.0)], weights)
    zeros = State(np.zeros((n, 1)), np.zeros(n))
    ones = State(np.ones((n, 1)), np.zeros(n))
    new_x, new_y = kernel.coupled_step(TARGET, zeros, ones, fixed_draws(uniforms=uniforms))
    np.testing.assert_array_equal(new_y.x - new_x.x, 1.0)
    np.testing.assert_array_equal(new_x.x[:, 0] == 100.0, uniforms[:, 0] >= 0.25)
    single, acceptance = kernel.step(TARGET, zeros, fixed_draws(uniforms=uniforms))
    np.testing.assert_array_equal(single.x, new_x.x)
    np.testing.assert_array_equal(acceptance, single.x[:, 0])  # each component's own


# Marginals: each chain of a coupled step has exactly the law of one step.


def one_step_law(kernel, x):
    """For a 1-D kernel on N(0, 1): the probability of staying at x, and the CDF of moves."""

    def leapfrog_density(e, n, t):
        # A leapfrog trajectory of n steps of size e is linear on N(0, 1):
        # (x', v') = P (x, v), P = M^n; the density of an accepted move from x to t.
        one = np.array([[1 - e * e / 2, e], [-e * (1 - e * e / 4), 1 - e * e / 2]])
        (a, b), (c, d) = np.linalg.matrix_power(one, n)
        v = (t - a * x) / b
        energy = 0.5 * (x * x + v * v) - 0.5 * (t * t + (c * x + d * v) ** 2)
        return stats.norm.pdf(v) / abs(b) * np.minimum(1.0, np.exp(energy))

    def moved(k, t):
        if isinstance(k, Mixture):  # HMC included: a leapfrog and a random-walk component
            return sum(w * moved(c, t) for w, c in zip(k.weights, k.kernels, strict=True))
        if isinstance(k, RandomWalk):
            return stats.norm.pdf(t, x, k.scale) * np.minimum(1.0, np.exp(-0.5 * (t * t - x * x)))
        if isinstance(k, Independence):
            # q = N(0, 1.5): log pi - log q = -t^2 / 6 + constant.
            return stats.norm.pdf(t, 0, np.sqrt(1.5)) * np.minimum(
                1.0, np.exp((x * x - t * t) / 6)
            )
        if isinstance(k, MALA):
            # q(. | y) = N(y + e d(y) / 2, e^2), with d(y) = h / (1 + alpha |h|) and
            # h = -e y; MALA's alpha is 0.
            e, alpha = k.step_size, getattr(k, "alpha", 0.0)

            def mean(y):
                return y - 0.5 * e * e * y / (1 + alpha * e * np.abs(y))

            log_q = stats.norm(0, e).logpdf
            log_alpha = -0.5 * (t * t - x * x) + log_q(x - mean(t)) - log_q(t - mean(x))
            return np.exp(log_q(t - mean(x)) + np.minimum(0.0, log_alpha))
        if isinstance(k, Gibbs):
            return stats.norm.pdf(t)
        # The jittered trajectory: the mean over u of trajectories at the step e_u, by the
        # midpoint rule on 50 values of u; with the grid below, the reference CDF is
        # within about 2e-5 of a fine one, far below the Monte Carlo error of the tests.
        u = (np.arange(50) + 0.5) / 50
        steps = k.step_size * (1 + k.jitter * (2 * u - 1)) if k.jitter else [k.step_size]
        return np.mean([leapfrog_density(e, k.n_steps, t) for e in steps], axis=0)

    # The moved density is negligible beyond 15 units; on 6,001 points the trapezoid
    # error (at most about 2e-5) is far below the Monte Carlo error of the tests.
    grid = np.linspace(x - 15, x + 15, 6_001)
    cdf = integrate.cumulative_trapezoid(moved(kernel, grid), grid, initial=0)
    return max(0.0, 1 - cdf[-1]), lambda t: np.interp(t, grid, cdf / cdf[-1])


# In one dimension a Gibbs conditional does not depend on the state, and both chains get
# the same draw, so one gap and one coupling cover Gibbs.
@pytest.mark.parametrize(
    ("name", "gap"),
    [(name, gap) for name in NAMES if "gibbs" not in name for gap in (0.0, 0.1, 3.0)]
    + [("gibbs", 0.0)],
)
def test_each_chain_of_a_coupled_step_has_the_exact_one_step_law(name, gap):
    kernel = kernels(np.eye(1))[name]
    n = 20_000
    x0, y0 = 0.4, 0.4 + gap
    start_x = state(np.full((n, 1), x0), kernel.needs_grad)
    start_y = state(np.full((n, 1), y0), kernel.needs_grad)
    new_x, new_y = kernel.coupled_step(TARGET, start_x, start_y, random_draws(n, 4))
    for start, new in ((x0, new_x.x[:, 0]), (y0, new_y.x[:, 0])):
        stay, cdf = one_step_law(kernel, start)
        stayed = new == start
        assert stats.binomtest(int(stayed.sum()), n, stay).pvalue > P_MIN
        assert stats.kstest(new[~stayed], cdf).pvalue > P_MIN


@pytest.mark.parametrize("name", NAMES)
def test_couplings_keep_the_one_step_laws_and_fresh_caches_in_three_dimensions(name):
    kernel = kernels(dense(3))[name]
    x0, y0 = np.random.default_rng(5).standard_normal((2, 3))
    report = check_coupling(kernel, TARGET, x0, y0, n=20_000, rng=6)
    # Not report.passed(): common random numbers alone never make Gibbs chains meet.
    assert min(*report.stay, *report.moves) > P_MIN, report
    assert report.stale == 0, report
    assert report.near_misses == 0, report


# Faithfulness and batch invariance.


@pytest.mark.parametrize("name", NAMES)
def test_equal_states_stay_equal(name):
    kernel = kernels(np.eye(2))[name]
    points = np.random.default_rng(9).standard_normal((50, 2))
    state_x, state_y = state(points, kernel.needs_grad), state(points.copy(), kernel.needs_grad)
    for step in range(100):
        state_x, state_y = kernel.coupled_step(TARGET, state_x, state_y, random_draws(50, step))
        np.testing.assert_array_equal(state_x.x, state_y.x)
        np.testing.assert_array_equal(state_x.log_prob, state_y.log_prob)
        if kernel.needs_grad:
            np.testing.assert_array_equal(state_x.grad, state_y.grad)


def positional(matrix, vectors, *, blas):
    # A product whose bits depend on the row's position in the call, as some BLAS kernels'
    # do: the odd rows of each call one unit in the last place larger.
    product = matvec(matrix, vectors, blas=blas)
    return product * (1 + (np.arange(product.shape[-2]) % 2)[:, None] * 2.0**-52)


@pytest.mark.parametrize("product", ["positional", "blas"])
def test_equal_hmc_chains_stay_equal_where_a_product_gives_equal_rows_other_bits(
    product, monkeypatch
):
    # HMC's coupled trajectory holds both chains in one batch, so each chain's products
    # must be a call of their own, of the same shape. With 3 pairs, rows i and 3 + i of
    # one call of 6 rows have positions of different parity, which the stand-in rounds
    # differently. The case on the real BLAS at d = 33 bites only where BLAS gives equal
    # rows of one call other bits, as OpenBLAS 0.3.34 did with its SkylakeX or Nehalem
    # kernels, and not with its Haswell (also used for Zen) or Sandybridge kernels.
    if product == "positional":
        monkeypatch.setattr(hmc, "matvec", positional)
    kernel = kernels(dense(33))["hmc"]
    points = np.random.default_rng(23).standard_normal((3, 33))
    state_x, state_y = state(points, grad=True), state(points.copy(), grad=True)
    for step in range(5):
        state_x, state_y = kernel.coupled_step(TARGET, state_x, state_y, random_draws(3, step))
        np.testing.assert_array_equal(state_x.x, state_y.x)
        np.testing.assert_array_equal(state_x.log_prob, state_y.log_prob)
        np.testing.assert_array_equal(state_x.grad, state_y.grad)


@pytest.mark.parametrize("vectorize", [False, True])
@pytest.mark.parametrize(
    "name", ["reflection", "maximal", "independence", "mixture", "mala", "hmc", "pilot"]
)
def test_products_use_blas_exactly_for_a_vectorized_target(name, vectorize, monkeypatch):
    # MultivariateT, and so Independence, receives no target and never uses BLAS. The
    # spy records the flag of each product that goes through `matvec`, and each use of
    # `@`, BLAS's product, there; a product computed outside `matvec` escapes it.
    flags, matmuls = [], []

    class Recorded(np.ndarray):
        def __matmul__(self, other):
            matmuls.append(other)
            return super().__matmul__(other)

    def spy(matrix, vectors, *, blas):
        flags.append(blas)
        return np.asarray(matvec(matrix, vectors.view(Recorded), blas=blas))

    for module in (metropolis_hastings, hmc, couplings, independence, tuning):
        monkeypatch.setattr(module, "matvec", spy)
    target = Target(gaussian_log_prob, grad=lambda x: -x, vectorize=vectorize)
    if name == "pilot":
        tuning.adaptive_metropolis(target, initial.Normal(np.zeros(2), np.ones(2)), 0, n_steps=200)
    else:
        kernel = kernels(np.eye(2))[name]
        x, y = (state(np.full((3, 2), value), grad=True) for value in (0.0, 1.0))
        kernel.step(target, x, random_draws(3, 0))
        kernel.coupled_step(target, x, y, random_draws(3, 1))
    assert flags
    assert set(flags) == {vectorize and name != "independence"}
    assert len(matmuls) == flags.count(True)


@pytest.mark.parametrize("name", NAMES)
def test_kernels_leave_their_input_states_unchanged(name):
    kernel = kernels(np.eye(2))[name]
    rng = np.random.default_rng(17)
    x, y = (state(rng.standard_normal((30, 2)), kernel.needs_grad) for _ in range(2))
    before = [a.copy() for a in (x.x, x.log_prob, y.x, y.log_prob)]
    kernel.step(TARGET, x, random_draws(30, 18))
    kernel.coupled_step(TARGET, x, y, random_draws(30, 19))
    for array, copy in zip((x.x, x.log_prob, y.x, y.log_prob), before, strict=True):
        np.testing.assert_array_equal(array, copy)


@pytest.mark.parametrize("name", NAMES)
def test_states_that_carry_gradients_get_them_at_every_new_position(name):
    # A gradient kernel mixed with this one must find valid gradients in the states.
    kernel = kernels(np.eye(2))[name]
    rng = np.random.default_rng(20)
    x, y = (state(rng.standard_normal((40, 2)), grad=True) for _ in range(2))
    moved, _ = kernel.step(TARGET, x, random_draws(40, 21))
    new_x, new_y = kernel.coupled_step(TARGET, x, y, random_draws(40, 22))
    for result in (moved, new_x, new_y):
        np.testing.assert_array_equal(result.grad, -result.x)


def batch_transitions(name, target):
    # Each row's step and coupled step from fixed random numbers, in one batch of 16 rows
    # and in batches of one row, as rows of shape (3, d): the moved state, x and y; and
    # the setup: d, the factor C of the covariance, the largest magnitude V of the states
    # and normals, and the smallest Euclidean distance between the two states of a row.
    d, n = 10, 16
    cov = 0.25 * dense(d)
    kernel = kernels(cov)[name]
    rng = np.random.default_rng(15)
    x, y = rng.standard_normal((n, d)), rng.standard_normal((n, d))
    normals, uniforms = rng.standard_normal((n, 2 * d + 5)), rng.random((n, d + 3))

    def draws(rows):
        generators = [np.random.default_rng([16, row]) for row in rows]
        return fixed_draws(normals[rows], uniforms[rows], generators)

    def transition(rows):
        grad = kernel.needs_grad
        moved, _ = kernel.step(target, state(x[rows], grad), draws(rows))
        new_x, new_y = kernel.coupled_step(
            target, state(x[rows], grad), state(y[rows], grad), draws(rows)
        )
        return np.stack([moved.x, new_x.x, new_y.x], axis=1)

    alone = np.concatenate([transition(np.array([row])) for row in range(n)])
    setup = {
        "d": d,
        "chol": np.linalg.cholesky(cov),
        "largest": max(np.abs(x).max(), np.abs(y).max(), np.abs(normals).max()),
        "gap": np.linalg.norm(x - y, axis=1).min(),
    }
    return transition(np.arange(n)), alone, setup


@pytest.mark.parametrize("name", NAMES)
def test_a_rows_transition_does_not_depend_on_the_rest_of_the_batch(name):
    # Spec R-KER-6: for a point-by-point target, a BLAS product would give most rows other
    # bits in a batch of one.
    batch, alone, _ = batch_transitions(name, Target(gaussian_log_prob, grad=lambda x: -x))
    np.testing.assert_array_equal(alone, batch)


def chains(name, setup):
    # The norms l of the stages that each kernel chains to reach the moved state, x and y
    # (see the next test), one list of chains per output.
    d, chol, largest = setup["d"], setup["chol"], setup["largest"]
    a, a_t = np.linalg.norm(chol, np.inf), np.linalg.norm(chol.T, np.inf)
    b, a_2 = np.linalg.norm(np.linalg.inv(chol), np.inf), np.linalg.norm(chol, 2)

    def reflect(scale, gap):
        # delta = (s C)^-1 (mu_x - mu_y), the reflection, then mu_y + s C z'; the
        # reflection's two dot products count as two stages, the second with l = 0.
        reflection = 4 * d * largest * scale * a_2 / gap + 3 * np.sqrt(d)
        return [2 * b / scale, reflection, 0.0, scale * a]

    gap = setup["gap"]
    # MALA: mean = x + (epsilon C)((epsilon C)^T g) / 2 with g = -x, which puts the means
    # of two states at least 1 - epsilon^2 ||C||_2^2 / 2 times as far apart (a bound
    # while epsilon^2 ||C||_2^2 / 2 <= 1, as here), then the proposal. HMC: the
    # leapfrog's half kick, then 4 drifts and kicks; its last kick moves only the
    # momentum. TamedMALA's taming is 1-Lipschitz, which keeps MALA's bound on the
    # distance of the means, and is counted as one more stage with l = 1.
    mean, mala = [0.9 * a_t, 0.45 * a], [0.9 * a_t, 0.45 * a, 0.9 * a]
    tamed_mean, tamed = [0.9 * a_t, 1.0, 0.45 * a], [0.9 * a_t, 1.0, 0.45 * a, 0.9 * a]
    leapfrog = [0.15 * a_t, *[0.3 * a, 0.3 * a_t] * 3, 0.3 * a]
    return {
        "reflection": ([[a]], [[a]], [reflect(1.0, gap)]),
        "maximal": ([[a]], [], []),
        "mixture": ([[2 * a]], [[2 * a]], [reflect(0.5, gap), reflect(2.0, gap)]),
        "mala": ([mala], [mala], [mean + reflect(0.9, (1 - (0.9 * a_2) ** 2 / 2) * gap)]),
        "tamed-mala": (
            [tamed],
            [tamed],
            [tamed_mean + reflect(0.9, (1 - (0.9 * a_2) ** 2 / 2) * gap)],
        ),
        "hmc": ([leapfrog, [0.5 * a]], [leapfrog, [0.5 * a]], [leapfrog, reflect(0.5, gap)]),
    }.get(name, ([], [], []))


@pytest.mark.parametrize("name", NAMES)
def test_a_vectorized_targets_rows_depend_on_their_batch_only_by_rounding(name):
    # Spec R-KER-6: for a vectorized target the products are BLAS's, whose bits depend on
    # the batch. To first order in the unit roundoff u, a stage w = a + s M w' with |a|
    # and |w'| at most W, computed in any order of addition, is within
    # gamma (|a| + |s| |M| |w'|) <= gamma (1 + l) W of exact, with gamma = gamma_(d+3) =
    # (d+3) u / (1 - (d+3) u) for the d terms, the scaling and the addition (Higham 2002,
    # eq. 3.5), and l = |s| ||M||_inf; it carries an error E of its inputs to (1 + l) E.
    # Through a chain of K stages from inputs of magnitude at most V, the two layouts then
    # differ by at most 2 K gamma V prod(1 + l). In each kernel's chains (see `chains`),
    # l is ||C||_inf or ||C^T||_inf times the step's scale, and 2 ||C^-1||_inf / s for
    # the whitened difference of two means; the reflection z - 2 (e . z) e, with
    # e = delta / |delta|, carries an error of delta to at most 4 d V / |delta|_2 times
    # it, and grows a vector by at most 3 sqrt(d), with |delta|_2 at least the distance
    # of the means over s ||C||_2. A row whose acceptance or meeting turned on these
    # differences would differ by O(1); none does here.
    batch, alone, setup = batch_transitions(name, TARGET)
    d, largest = setup["d"], setup["largest"]
    u = np.finfo(float).eps / 2
    gamma = (d + 3) * u / (1 - (d + 3) * u)
    for column, output_chains in enumerate(chains(name, setup)):
        bound = max(
            (
                2 * len(norms) * gamma * largest * np.prod(1 + np.array(norms))
                for norms in output_chains
            ),
            default=0.0,
        )
        np.testing.assert_allclose(alone[:, column], batch[:, column], rtol=0, atol=bound)


# Validation and the proposal distribution.


def test_an_untuned_random_walk_refuses_to_step():
    with pytest.raises(ValueError, match="needs cov"):
        RandomWalk().step(TARGET, state([0.0]), fixed_draws([[0.0]], [[0.5]]))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"cov": [[1.0, 2.0], [2.0, 1.0]]}, "positive definite"),
        ({"cov": [[1.0, 0.5], [0.0, 1.0]]}, "symmetric"),
        ({"cov": np.ones((2, 3))}, "square"),
        ({"cov": np.eye(2), "scale": 0.0}, r"scale must be in \(0, inf\)"),
        ({"cov": np.eye(2), "scale": np.inf}, r"scale must be in \(0, inf\)"),
        ({"cov": np.eye(2), "coupling": "independent"}, "coupling must be"),
    ],
)
def test_random_walk_rejects_invalid_parameters(kwargs, message):
    with pytest.raises(ValueError, match=message):
        RandomWalk(**kwargs)


@pytest.mark.parametrize(
    ("weights", "message"),
    [
        ([np.nan, 1.0], "finite, non-negative"),
        ([0.0, 0.0], "not all zero"),
        ([1.0], "per kernel"),
        # Their sums overflow, which normalized them to zeros, or are NaN, which warned.
        ([1e308, 1e308], "with a finite sum"),
        ([np.inf, -np.inf], "finite, non-negative"),
    ],
)
def test_mixture_rejects_invalid_weights(weights, message):
    with pytest.raises(ValueError, match=message):
        Mixture([RandomWalk(np.eye(1)), RandomWalk(np.eye(1))], weights)


def test_mixture_refuses_components_of_different_dimensions():
    with pytest.raises(ValueError, match="different dimensions"):
        Mixture([RandomWalk(np.eye(1)), RandomWalk(np.eye(2))], [0.5, 0.5])


def test_a_tuned_mixture_with_components_of_different_dimensions_raises():
    # Tuning sets the random walk's dimension, which the constructor could not compare.
    mixture = Mixture(
        [RandomWalk(), Independence(MultivariateT(np.zeros(1), np.eye(1)))], [0.5, 0.5]
    )
    tuned, _ = mixture.tune(TARGET, np.random.default_rng(0).standard_normal((100, 2)), rng=0)
    message = "component 1 of the mixture: the kernel works in 1 dimensions, but the initial"
    with pytest.raises(ValueError, match=message):
        tuned.init_state(TARGET, np.zeros((3, 2)))


class StandardNormal:
    """A proposal in two dimensions with only the methods that Independence documents."""

    def sample(self, draws):
        return draws.normal(2)

    def log_density(self, x):
        return -0.5 * np.sum(x**2, axis=1) - np.log(2 * np.pi)


def test_independence_takes_any_proposal_with_sample_and_log_density():
    # The dimension was read from a mean that the documentation never asks for.
    kernel = Independence(StandardNormal())
    assert kernel.ndim is None
    assert Mixture([RandomWalk(np.eye(2)), kernel], [0.5, 0.5]).ndim == 2
    # The weights pi / q are constant, so the proposal is accepted.
    new, _ = kernel.step(TARGET, state([0.1, 0.2]), fixed_draws([[0.3, -0.4]], [[0.5]]))
    np.testing.assert_array_equal(new.x[0], [0.3, -0.4])


def test_independence_reads_a_scalar_mean_as_one_dimension():
    # len() of a float raised TypeError.
    proposal = StandardNormal()
    proposal.mean = 0.0
    assert Independence(proposal).ndim == 1


def test_independence_takes_a_proposal_whose_mean_is_a_method():
    # The size of a method is 1, so the kernel refused points of two dimensions.
    proposal = StandardNormal()
    proposal.mean = lambda: np.zeros(2)
    assert Independence(proposal).ndim is None


def test_independence_refuses_a_proposal_without_sample_and_log_density():
    with pytest.raises(TypeError, match="proposal distribution must have sample"):
        Independence(stats.multivariate_normal(np.zeros(2)))


class NaNAboveOne(MultivariateT):
    """A proposal whose log-density is NaN where the first coordinate exceeds 1."""

    def log_density(self, x):
        return np.where(x[:, 0] > 1, np.nan, super().log_density(x))


@pytest.mark.parametrize("coupled", [False, True])
def test_independence_raises_on_a_nan_proposal_log_density(coupled):
    # Every move to such a point was rejected, which sampled the target restricted to
    # the rest of the space. Of 20 draws from N(0, 4), none is above 1 with probability
    # 0.69^20 < 0.001.
    kernel = Independence(NaNAboveOne([0.0], [[4.0]], df=None))
    start = kernel.init_state(TARGET, np.zeros((20, 1)))
    states = (start, start.take(slice(None))) if coupled else (start,)
    step = kernel.coupled_step if coupled else kernel.step
    with pytest.raises(ValueError, match=r"proposal log_density returned nan at x = \["):
        step(TARGET, *states, random_draws(20, 0))


class UniformProposal:
    """The uniform on (-1, 1) by the normal CDF, so a normal of 40 lands on 1, outside."""

    def sample(self, draws):
        return 2 * special.ndtr(draws.normal(1)) - 1

    def log_density(self, x):
        return np.where(np.abs(x[:, 0]) < 1, np.log(0.5), -np.inf)


# N(0, 1) restricted to (-2, 2): beyond 2, the target and the proposal both have density 0.
TRUNCATED = Target(
    lambda x: np.where(np.abs(x[:, 0]) < 2, -0.5 * x[:, 0] ** 2, -np.inf), vectorize=True
)
OUTSIDE = 5.0


@pytest.mark.parametrize("coupled", [False, True])
def test_an_independence_chain_outside_both_supports_accepts_a_proposal_of_finite_density(
    coupled,
):
    # pi/q is 0 at 5, so the proposal 2 Phi(0.5) - 1 = 0.38 is accepted; a NaN weight
    # rejected every proposal, with a warning. The second chain starts at 0, where the
    # ratio is exp(-0.38^2 / 2) = 0.93 > u = 0.5, so the pair meets.
    kernel = Independence(UniformProposal())
    start = kernel.init_state(TRUNCATED, np.array([[OUTSIDE], [0.0]]))
    draws = fixed_draws([[0.5]], [[0.5]])
    expected = 2 * special.ndtr(0.5) - 1
    if coupled:
        new_x, new_y = kernel.coupled_step(TRUNCATED, start.take([0]), start.take([1]), draws)
        np.testing.assert_array_equal(new_y.x, [[expected]])
    else:
        new_x, accepted = kernel.step(TRUNCATED, start.take([0]), draws)
        np.testing.assert_array_equal(accepted, [1.0])
    np.testing.assert_array_equal(new_x.x, [[expected]])


@pytest.mark.parametrize("coupled", [False, True])
def test_an_independence_proposal_outside_both_supports_is_rejected(coupled):
    # A normal of 40 rounds the CDF to 1, so the proposal is 1, where q is 0 in floating
    # point; the target is 0 beyond 0.5. From inside or from 5 the move is rejected,
    # without the warning of -inf - -inf.
    target = Target(lambda x: np.where(np.abs(x[:, 0]) < 0.5, 0.0, -np.inf), vectorize=True)
    kernel = Independence(UniformProposal())
    start = kernel.init_state(target, np.array([[0.0], [OUTSIDE]]))
    draws = fixed_draws([[40.0]] * 2, [[0.5]] * 2)
    if coupled:
        new_x, new_y = kernel.coupled_step(target, start, start.take([1, 0]), draws)
        np.testing.assert_array_equal(new_y.x, [[OUTSIDE], [0.0]])
    else:
        new_x, accepted = kernel.step(target, start, draws)
        np.testing.assert_array_equal(accepted, [0.0, 0.0])
    np.testing.assert_array_equal(new_x.x, [[0.0], [OUTSIDE]])


def test_independence_keeps_the_one_step_laws_from_outside_both_supports():
    # One chain at 5, where pi and q are both 0; the other inside (-1, 1).
    kernel = Independence(UniformProposal())
    report = check_coupling(kernel, TRUNCATED, [OUTSIDE], [0.3], n=20_000, rng=16)
    assert report.passed(alpha=P_MIN), report


def test_independence_chains_outside_both_supports_stay_equal():
    kernel = Independence(UniformProposal())
    points = np.array([[OUTSIDE], [-OUTSIDE], [0.0], [0.9]])
    state_x = kernel.init_state(TRUNCATED, points)
    state_y = kernel.init_state(TRUNCATED, points.copy())
    for step in range(20):
        state_x, state_y = kernel.coupled_step(TRUNCATED, state_x, state_y, random_draws(4, step))
        np.testing.assert_array_equal(state_x.x, state_y.x)
        np.testing.assert_array_equal(state_x.log_prob, state_y.log_prob)
    assert np.all(np.abs(state_x.x) < 1)


class ClippedNormal:
    """N(0.3, 0.3^2) clipped onto [0, 1], with the density of its continuous part on (0, 1).

    The draws clipped onto 0 and 1, about 17% of them, are atoms where log_density is -inf.
    """

    def sample(self, draws):
        return np.clip(0.3 + 0.3 * draws.normal(1), 0.0, 1.0)

    def log_density(self, x):
        inside = (x[:, 0] > 0) & (x[:, 0] < 1)
        return np.where(inside, stats.norm.logpdf(x[:, 0], 0.3, 0.3), -np.inf)


# U[0, 1], positive at 0 and 1, where the clipped proposal's log-density is -inf.
UNIT = Target(lambda x: np.where((x[:, 0] >= 0) & (x[:, 0] <= 1), 0.0, -np.inf), vectorize=True)


@pytest.mark.parametrize("coupled", [False, True])
def test_independence_rejects_a_proposal_where_its_log_density_is_minus_infinity(coupled):
    # A normal of -2 is clipped onto 0, where pi > 0 and log q = -inf: the weight was +inf,
    # so the move was accepted, and every later proposal rejected.
    kernel = Independence(ClippedNormal())
    start = kernel.init_state(UNIT, np.array([[0.6]]))
    draws = fixed_draws([[-2.0]], [[0.5]])
    if coupled:
        new_x, new_y = kernel.coupled_step(UNIT, start, start.take([0]), draws)
        np.testing.assert_array_equal(new_y.x, [[0.6]])
    else:
        new_x, accepted = kernel.step(UNIT, start, draws)
        np.testing.assert_array_equal(accepted, [0.0])
    np.testing.assert_array_equal(new_x.x, [[0.6]])


def test_an_independence_step_with_a_clipped_proposal_follows_the_exact_law():
    # From 0.6, a proposal y in (0, 1) is accepted with probability min(1, phi(0.6)/phi(y))
    # for phi the N(0.3, 0.3^2) density, so the moves have density min(phi(y), phi(0.6)),
    # which is phi(0.6) on (0, 0.6] and phi(y) on (0.6, 1); the atoms are rejected.
    n, normal = 20_000, stats.norm(0.3, 0.3)
    kernel = Independence(ClippedNormal())
    start = kernel.init_state(UNIT, np.full((n, 1), 0.6))
    new, _ = kernel.step(UNIT, start, random_draws(n, 18))
    moved = new.x[new.x[:, 0] != 0.6, 0]
    level = normal.pdf(0.6)

    def mass(y):
        return level * np.minimum(y, 0.6) + normal.cdf(np.maximum(y, 0.6)) - normal.cdf(0.6)

    assert stats.binomtest(len(moved), n, mass(1.0)).pvalue > P_MIN
    assert stats.kstest(moved, lambda y: mass(y) / mass(1.0)).pvalue > P_MIN


def test_independence_keeps_the_one_step_laws_with_a_clipped_proposal():
    # One chain at 0.6; the other at the atom 0, where pi > 0 and q = 0. That the chain
    # at 0 never moves, and so never meets, is the present rule for a start where
    # pi > 0 = q, which waits for a ruling.
    kernel = Independence(ClippedNormal())
    report = check_coupling(kernel, UNIT, [0.6], [0.0], n=20_000, rng=20)
    assert min(*report.stay, *report.moves) >= P_MIN, report
    assert report.stale == report.near_misses == report.met == 0, report


def test_independence_chains_with_a_clipped_proposal_stay_equal():
    # The chains at 0 and 1, where pi > 0 and q = 0, stay there, by the present rule for
    # a start where pi > 0 = q, which waits for a ruling; the one at 2, where pi = 0,
    # moves inside.
    kernel = Independence(ClippedNormal())
    points = np.array([[0.0], [1.0], [0.6], [2.0]])
    state_x = kernel.init_state(UNIT, points)
    state_y = kernel.init_state(UNIT, points.copy())
    for step in range(20):
        state_x, state_y = kernel.coupled_step(UNIT, state_x, state_y, random_draws(4, step))
        np.testing.assert_array_equal(state_x.x, state_y.x)
        np.testing.assert_array_equal(state_x.log_prob, state_y.log_prob)
    np.testing.assert_array_equal(state_x.x[:2], [[0.0], [1.0]])
    assert 0 < state_x.x[3, 0] < 1


def test_state_put_raises_when_the_new_states_lack_gradients():
    # NumPy wrote None as NaN gradients, and a mixture's MALA component then stuck.
    states = state([[0.0], [1.0]], grad=True)
    with pytest.raises(ValueError, match="without gradients for states that carry them"):
        states.put([1], state([[2.0]]))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"mean": [np.nan, 0.0]}, "mean must be finite"),
        ({"mean": [[0.0, 0.0]]}, "mean must have shape"),
        ({"df": 0}, "df must be at least 1, not 0"),
    ],
)
def test_multivariate_t_rejects_invalid_parameters(kwargs, message):
    with pytest.raises(ValueError, match=message):
        MultivariateT(**({"mean": np.zeros(2), "cov": np.eye(2)} | kwargs))


@pytest.mark.parametrize("df", [None, 1, 5])
def test_multivariate_t_log_density_is_normalized(df):
    mean, cov = np.array([0.5, -1.0]), np.array([[2.0, 0.3], [0.3, 0.5]])
    x = np.random.default_rng(12).standard_normal((5, 2))
    reference = (
        stats.multivariate_normal(mean, cov)
        if df is None
        else stats.multivariate_t(mean, cov, df=df)
    )
    np.testing.assert_allclose(
        MultivariateT(mean, cov, df).log_density(x), reference.logpdf(x), rtol=1e-12
    )


@pytest.mark.parametrize(
    ("scale", "distance"), [(1.0, 1e155), (1.0, 1e300), (1e-300, 1e5), (1e-300, 1e160)]
)
def test_multivariate_t_log_density_is_finite_where_the_squared_distance_overflows(
    scale, distance
):
    # The squared distance overflowed: at the two far points the log-density was -inf
    # with an overflow warning in the first three cases, and NaN and -inf without one in
    # the last, where whitening overflowed to inf - inf. SciPy overflows too, so the
    # reference is its value at the point moved in by a factor c, to a squared distance s
    # of about 1e40, minus (df + d) log c: the log-density's slope in log distance, exact
    # to within df / s. The third point is near the mean.
    df, cov = 5, scale * np.array([[2.0, 0.3], [0.3, 0.5]])
    points = np.array([[1.0, 0.5], [-0.3, 1.0], [0.0, 0.0]]) * distance
    points[2] = np.sqrt(scale) * np.array([0.3, 0.2])
    c = np.array([distance * 1e-20 / np.sqrt(scale)] * 2 + [1.0])
    reference = stats.multivariate_t(np.zeros(2), cov, df=df)
    expected = reference.logpdf(points / c[:, None]) - (df + 2) * np.log(c)
    log_density = MultivariateT(np.zeros(2), cov, df).log_density(points)
    np.testing.assert_allclose(log_density, expected, rtol=1e-12)


def test_multivariate_t_log_density_is_minus_infinity_at_an_infinite_coordinate():
    # The far path scaled such a row by its largest coordinate, inf / inf, and gave NaN
    # with a warning, which an independence step raised as an invalid log-density.
    q = MultivariateT(np.zeros(2), np.array([[2.0, 0.3], [0.3, 0.5]]), 5)
    log_density = q.log_density(np.array([[np.inf, 0.0], [1e155, 0.0], [0.0, 0.0]]))
    assert log_density[0] == -np.inf
    assert np.all(np.isfinite(log_density[1:]))


def test_multivariate_t_draws_have_the_right_covariance():
    mean, cov, df = np.array([1.0, 0.0]), np.array([[1.0, 0.4], [0.4, 2.0]]), 7
    rng = np.random.default_rng(13)
    n = 50_000
    draws = MultivariateT(mean, cov, df).sample(fixed_draws(rng.standard_normal((n, 2 + df))))
    np.testing.assert_allclose(draws.mean(axis=0), mean, atol=0.03)
    np.testing.assert_allclose(np.cov(draws.T), cov * df / (df - 2), atol=0.08)


# MALA: oracle tests on a non-Gaussian target, where the proposal densities matter.


def banana_log_prob(x):
    return -0.5 * (x[..., 0] ** 2 + (x[..., 1] - x[..., 0] ** 2) ** 2)


def banana_grad(x):
    shift = x[..., 1] - x[..., 0] ** 2
    return np.stack([-x[..., 0] + 2 * x[..., 0] * shift, -shift], axis=-1)


BANANA = Target(banana_log_prob, grad=banana_grad, vectorize=True)
CHOL = np.linalg.cholesky(np.array([[1.0, 0.3], [0.3, 0.5]]))


def banana_state(points):
    points = np.array(points, dtype=np.float64, ndmin=2)
    return State(points, banana_log_prob(points), banana_grad(points))


def langevin(point, epsilon):
    return point + 0.5 * epsilon**2 * CHOL @ CHOL.T @ banana_grad(point)


def mala_reference(x, proposal, u, epsilon):
    # Metropolis-Hastings with both Langevin proposal densities; the constants cancel.
    def log_q(to, start):
        r = np.linalg.solve(epsilon * CHOL, to - langevin(start, epsilon))
        return -0.5 * r @ r

    log_alpha = banana_log_prob(proposal) - banana_log_prob(x)
    log_alpha += log_q(x, proposal) - log_q(proposal, x)
    return (proposal if np.log(u) < log_alpha else x), min(1.0, np.exp(log_alpha))


@pytest.mark.parametrize("u", [0.4, 0.7])
def test_mala_step_matches_the_reference_with_both_proposal_densities(u):
    # The acceptance probability is 0.52 here, and 1 without the proposal densities, so
    # u = 0.7 rejects only when they are included.
    x, z, epsilon = np.array([0.8, -0.4]), np.array([-1.0, 1.5]), 0.9
    proposal = langevin(x, epsilon) + epsilon * CHOL @ z
    expected, alpha = mala_reference(x, proposal, u, epsilon)
    kernel = MALA(epsilon, cov=CHOL @ CHOL.T)
    new, acceptance = kernel.step(BANANA, banana_state(x), fixed_draws([z], [[u]]))
    np.testing.assert_allclose(new.x[0], expected, atol=1e-12)
    np.testing.assert_allclose(new.grad[0], banana_grad(expected), atol=1e-12)
    np.testing.assert_allclose(acceptance[0], alpha, atol=1e-12)


@pytest.mark.parametrize("step_size", [1e300, 1e308])
def test_mala_coupled_step_with_an_overflowing_drift_emits_no_warning_and_keeps_the_states(
    step_size,
):
    # A step size of 1e300 makes the drift infinite; the warning was an error under
    # the filter of the test suite, and reached users of sample(). This test relies on
    # that filter (filterwarnings = error in pyproject.toml) to catch it. At 1e308 the
    # whitened drifts stay finite, and z.delta can overflow in the reflection's test.
    kernel = MALA(step_size, cov=[[1.0]])
    x, y = state([[1.0], [1.0]], grad=True), state([[-1.0], [1.5]], grad=True)
    draws = fixed_draws(np.array([[0.3], [-4.0]]), np.full((2, 2), 0.5))
    new_x, new_y = kernel.coupled_step(TARGET, x, y, draws)
    np.testing.assert_array_equal(new_x.x, x.x)
    np.testing.assert_array_equal(new_y.x, y.x)


@pytest.mark.parametrize("gap", [2.0, 0.05, 0.0])
@pytest.mark.parametrize("u_accept", [0.05, 0.6])
def test_mala_reflection_coupling_matches_the_reference(gap, u_accept):
    x, z, u_meet, epsilon = np.array([0.5, 0.2]), np.array([0.3, -0.7]), 0.4, 0.8
    y = x + gap
    px, py, _ = reflection(langevin(x, epsilon), langevin(y, epsilon), epsilon * CHOL, z, u_meet)
    kernel = MALA(epsilon, cov=CHOL @ CHOL.T)
    new_x, new_y = kernel.coupled_step(
        BANANA, banana_state(x), banana_state(y), fixed_draws([z], [[u_meet, u_accept]])
    )
    for start, proposal, new in ((x, px, new_x), (y, py, new_y)):
        expected, _ = mala_reference(start, proposal, u_accept, epsilon)
        np.testing.assert_allclose(new.x[0], expected, atol=1e-12)


# HMC.


def leapfrog_reference(x, momentum, epsilon, n_steps):
    momentum = momentum + 0.5 * epsilon * CHOL.T @ banana_grad(x)
    for step in range(n_steps):
        x = x + epsilon * CHOL @ momentum
        kick = epsilon if step < n_steps - 1 else 0.5 * epsilon
        momentum = momentum + kick * CHOL.T @ banana_grad(x)
    return x, momentum


@pytest.mark.parametrize("u", [0.2, 0.9])
@pytest.mark.parametrize(
    ("jitter", "jitter_draws", "epsilon"), [(0.0, [], 0.25), (0.5, [0.3], 0.2)]
)
def test_hmc_trajectories_match_the_reference_and_share_their_momentum(
    u, jitter, jitter_draws, epsilon
):
    # With jitter 0.5, the uniform 0.3 gives the step 0.25 (1 + 0.5 (0.6 - 1)) = 0.2, and
    # the count of leapfrog steps stays the given 5.
    x, y, momentum = np.array([0.5, 0.1]), np.array([-0.3, 0.6]), np.array([0.7, -0.4])
    kernel = HMC(0.25, 5, cov=CHOL @ CHOL.T, jitter=jitter)
    # A component uniform of 0.1 < 1 - meeting_weight chooses the trajectory.
    uniforms = [[0.1, *jitter_draws, u]]
    draws = fixed_draws([momentum], uniforms)
    new_x, new_y = kernel.coupled_step(BANANA, banana_state(x), banana_state(y), draws)
    for start, new in ((x, new_x), (y, new_y)):
        end, end_momentum = leapfrog_reference(start, momentum, epsilon, 5)
        log_alpha = banana_log_prob(end) - 0.5 * end_momentum @ end_momentum
        log_alpha -= banana_log_prob(start) - 0.5 * momentum @ momentum
        expected = end if np.log(u) < log_alpha else start
        np.testing.assert_allclose(new.x[0], expected, atol=1e-12)
    single, _ = kernel.step(BANANA, banana_state(x), fixed_draws([momentum], uniforms))
    np.testing.assert_array_equal(single.x, new_x.x)


@pytest.mark.parametrize("vectorize", [False, True])
def test_hmc_without_jitter_reproduces_the_fixed_step_kernel_bitwise(vectorize):
    # jitter=0 reads no uniform for the step: the states, the acceptance probabilities and
    # the numbers left to read are those of the leapfrog before the jitter.
    n, d = 300, 3
    target = Target(gaussian_log_prob, grad=lambda x: -x, vectorize=vectorize)
    cov = dense(d)
    shipped = HMC(0.3, 4, cov=cov, jitter=0, meeting_weight=0.3, meeting_scale=0.5)
    frozen = Mixture([_frozen_kernels.Leapfrog(0.3, 4, cov), shipped.kernels[1]], [0.7, 0.3])
    rng = np.random.default_rng(41)
    points = rng.standard_normal((2, n, d))
    points[1, : n // 10] = points[0, : n // 10]  # a tenth of the pairs equal
    x, y = state(points[0], True), state(points[1], True)
    old_x, old_y = x, y
    draws, reference = random_draws(n, 42), random_draws(n, 42)
    for _ in range(3):
        moved, probability = shipped.step(target, x, draws)
        expected, expected_probability = frozen.step(target, x, reference)
        np.testing.assert_array_equal(moved.x, expected.x)
        np.testing.assert_array_equal(probability, expected_probability)
        x, y = shipped.coupled_step(target, x, y, draws)
        old_x, old_y = frozen.coupled_step(target, old_x, old_y, reference)
        for new, old in ((x, old_x), (y, old_y)):
            np.testing.assert_array_equal(new.x, old.x)
            np.testing.assert_array_equal(new.log_prob, old.log_prob)
            np.testing.assert_array_equal(new.grad, old.grad)
    np.testing.assert_array_equal(draws.normal(1), reference.normal(1))
    np.testing.assert_array_equal(draws.uniform(), reference.uniform())


def test_hmc_by_default_is_the_registered_jitter_arm_bitwise():
    # The default is the arm J5 of issue #91's pre-registered test, as the experiment's
    # own kernel computes it: the same states, acceptance probabilities and draws.
    n, d = 200, 3
    shipped = HMC(0.3, 4, cov=dense(d), meeting_weight=0.3, meeting_scale=0.5)
    arm = _frozen_kernels.JitterHMC(0.3, 4, cov=dense(d), meeting_weight=0.3, meeting_scale=0.5)
    points = np.random.default_rng(43).standard_normal((2, n, d))
    points[1, : n // 10] = points[0, : n // 10]
    x, y = state(points[0], True), state(points[1], True)
    old_x, old_y = x, y
    draws, reference = random_draws(n, 44), random_draws(n, 44)
    for _ in range(3):
        moved, probability = shipped.step(TARGET, x, draws)
        expected, expected_probability = arm.step(TARGET, x, reference)
        np.testing.assert_array_equal(moved.x, expected.x)
        np.testing.assert_array_equal(probability, expected_probability)
        x, y = shipped.coupled_step(TARGET, x, y, draws)
        old_x, old_y = arm.coupled_step(TARGET, old_x, old_y, reference)
        np.testing.assert_array_equal(x.x, old_x.x)
        np.testing.assert_array_equal(y.x, old_y.x)
    np.testing.assert_array_equal(draws.uniform(), reference.uniform())


def test_shared_momenta_contract_hmc_chains():
    n = 200
    rng = np.random.default_rng(31)
    kernel = HMC(0.3, 4, cov=np.eye(3), meeting_weight=1e-9)
    x, y = state(rng.standard_normal((n, 3)), True), state(rng.standard_normal((n, 3)), True)
    start = np.linalg.norm(x.x - y.x, axis=1)
    for step in range(20):
        x, y = kernel.coupled_step(TARGET, x, y, random_draws(n, 40 + step))
    assert np.median(np.linalg.norm(x.x - y.x, axis=1)) < 1e-3 * np.median(start)


def test_the_hmc_meeting_step_meets_with_the_reflection_probability():
    # Steps of 1e-4 near the mode are accepted almost surely, so a pair 0.5 apart in units
    # of the step meets in a meeting step with probability 2 Phi(-0.25).
    n, scale = 20_000, 1e-4
    kernel = HMC(0.3, 4, cov=np.eye(2), meeting_weight=0.5, meeting_scale=scale)
    x = state(np.zeros((n, 2)), True)
    y = state(np.tile([0.5 * scale, 0.0], (n, 1)), True)
    new_x, new_y = kernel.coupled_step(TARGET, x, y, random_draws(n, 32))
    met = np.all(new_x.x == new_y.x, axis=1).sum()
    assert stats.binomtest(int(met), n, 0.5 * 2 * stats.norm.cdf(-0.25)).pvalue > P_MIN


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n_steps": 0}, "n_steps must be at least 1"),
        ({"meeting_weight": 0.0}, "meeting_weight must be in"),
        ({"meeting_scale": -1.0}, r"meeting_scale must be in \(0, inf\)"),
        ({"meeting_scale": np.inf}, r"meeting_scale must be in \(0, inf\)"),
        ({"jitter": -0.1}, r"jitter must be in \[0, 1\), not -0.1"),
        ({"jitter": 1.0}, r"jitter must be in \[0, 1\), not 1.0"),
        ({"jitter": np.nan}, r"jitter must be in \[0, 1\), not nan"),
    ],
)
def test_hmc_rejects_invalid_parameters(kwargs, message):
    with pytest.raises(ValueError, match=message):
        HMC(cov=np.eye(2), **kwargs)


def test_gradient_kernels_enter_the_support_from_a_start_outside_it():
    # A half-normal whose gradient is NaN outside the support: a start there gets a zero
    # gradient, so its proposal has no drift, and a proposal inside the support is
    # accepted.
    target = Target(
        lambda x: np.where(x[:, 0] > 0, -0.5 * x[:, 0] ** 2, -np.inf),
        grad=lambda x: np.where(x > 0, -x, np.nan),
        vectorize=True,
    )
    kernels = (
        MALA(1.0, cov=np.eye(1)),
        TamedMALA(1.0, cov=np.eye(1)),
        HMC(1.0, 1, cov=np.eye(1), jitter=0),
    )
    for kernel in kernels:
        start = kernel.init_state(target, np.array([[-0.5], [-0.5]]))
        np.testing.assert_array_equal(start.grad, 0.0)
        # Momenta or normals of 1 and -1 propose 0.5 and -1.5; HMC's first uniform
        # chooses its trajectory.
        draws = fixed_draws([[1.0], [-1.0]], [[0.1, 0.5], [0.1, 0.5]])
        moved, _ = kernel.step(target, start, draws)
        np.testing.assert_array_equal(moved.x, [[0.5], [-0.5]])


def test_an_hmc_trajectory_that_enters_a_zero_density_gap_stops_and_is_rejected():
    # A flat density on (-5, 5) without (0.2, 0.8). From 0 with momentum 1 and step size
    # 0.5, the first leap lands at 0.5, in the gap, and the second at 1.0, back in the
    # support; with a zero gradient the momentum stays 1. The trajectory stops at the
    # gap: the target is not evaluated at 1.0, and the step is rejected.
    def log_prob(x):
        inside = (np.abs(x[:, 0]) < 5) & ~((x[:, 0] > 0.2) & (x[:, 0] < 0.8))
        return np.where(inside, 0.0, -np.inf)

    target = Target(log_prob, grad=lambda x: np.zeros_like(x), vectorize=True)
    kernel = HMC(0.5, 2, cov=np.eye(1), jitter=0)
    start = kernel.init_state(target, np.array([[0.0]]))
    evaluated = target.n_log_prob
    # The first uniform, 0.1, chooses the trajectory component.
    moved, _ = kernel.step(target, start, fixed_draws([[1.0]], [[0.1, 0.5]]))
    np.testing.assert_array_equal(moved.x, [[0.0]])
    assert target.n_log_prob - evaluated == 1


@pytest.mark.parametrize("step_size", [0.0, -1.0, np.inf, np.nan])
def test_gradient_kernels_refuse_step_sizes_that_are_not_positive_and_finite(step_size):
    makers = (
        lambda: MALA(step_size, cov=np.eye(1)),
        lambda: HMC(step_size, cov=np.eye(1)),
        lambda: MALA(0.5, cov=np.eye(1)).with_step_size(step_size),
    )
    for make in makers:
        with pytest.raises(ValueError, match=r"step_size must be in \(0, inf\)"):
            make()


def test_hmc_trajectories_take_at_most_1000_steps_unless_told_otherwise():
    # Dual averaging can drive the step size toward 0; the default length then stops
    # growing (DECISIONS #17).
    assert HMC(0.3, cov=np.eye(1)).n_steps == 4
    assert HMC(1e-4, cov=np.eye(1)).n_steps == 1000
    assert HMC(1e-4, 5000, cov=np.eye(1)).n_steps == 5000


# Gibbs, on a bivariate Gaussian with correlation 0.8.

RHO = 0.8


def conditional(point, block):
    return Normal(RHO * point[1 - block], np.sqrt(1 - RHO**2))


def gibbs_state(points):
    # Chains of a target without a log-density.
    points = np.array(points, dtype=np.float64, ndmin=2)
    return State(points, np.zeros(len(points)))


class StandardNormals:
    # A block's conditional of independent standard normals, whatever the point.
    def __init__(self, size):
        self.size = size

    def rvs(self, random_state):
        return random_state.standard_normal(self.size)

    def logpdf(self, value):
        return -0.5 * np.sum(np.square(value))


@pytest.mark.parametrize(
    ("blocks", "expected"),
    [([[0], [1], [2]], [20, 10, 10]), ([[0, 1], [2]], [10, 10])],
)
def test_gibbs_pairs_that_agree_outside_a_block_draw_it_once(blocks, expected):
    # The pairs differ in coordinates 0 and 1. With one-coordinate blocks they meet in
    # block 0, whose conditional is the same for both chains, and the later blocks see
    # chains that agree outside them; with blocks [0, 1] and [2] they agree outside the
    # first block from the start. Agreeing pairs build one conditional per row, and the
    # pairs that met are evaluated once.
    calls = np.zeros(len(blocks), dtype=int)
    evaluated = []

    def conditional(point, b):
        calls[b] += 1
        return StandardNormals(len(blocks[b]))

    def log_prob(x):
        evaluated.append(len(x))
        return np.zeros(len(x))

    x = np.zeros((10, 3))
    y = x + np.array([1.0, 1.0, 0.0])
    new_x, new_y = Gibbs(conditional, blocks).coupled_step(
        Target(log_prob, vectorize=True), gibbs_state(x), gibbs_state(y), random_draws(10, 54)
    )
    np.testing.assert_array_equal(calls, expected)
    np.testing.assert_array_equal(new_x.x, new_y.x)
    assert sum(evaluated) == 10


def test_maximal_gibbs_couplings_draw_each_chain_from_its_conditionals():
    n = 4000
    kernel = Gibbs(conditional, [[0], [1]], eta=0.7)
    x, y = gibbs_state(np.tile([0.5, -1.0], (n, 1))), gibbs_state(np.tile([-0.5, 1.5], (n, 1)))
    new_x, new_y = kernel.coupled_step(Target(None), x, y, random_draws(n, 34))
    sd = np.sqrt(1 - RHO**2)
    for start, new in ((x, new_x), (y, new_y)):
        first = (new.x[:, 0] - RHO * start.x[0, 1]) / sd
        second = (new.x[:, 1] - RHO * new.x[:, 0]) / sd
        for residual in (first, second):
            assert stats.kstest(residual, "norm").pvalue > P_MIN


MEAN, BUFFER = np.zeros(1), np.zeros(1)


def reusing(point, block):
    # The conditionals of the bivariate Gaussian as new objects that share one parameter
    # array, which each call sets, and whose draws fill one array.
    class Shared:
        def rvs(self, *, random_state):
            BUFFER[0] = Normal(MEAN[0], 0.6).rvs(random_state=random_state)
            return BUFFER

        def ppf(self, u):
            BUFFER[0] = Normal(MEAN[0], 0.6).ppf(u)
            return BUFFER

        def logpdf(self, value):
            return Normal(MEAN[0], 0.6).logpdf(value[0])

    MEAN[0] = 0.8 * point[1 - block]
    return Shared()


@pytest.mark.parametrize(
    "options",
    [{}, {"eta": 0.7}, {"coupling": "crn"}, {"coupling": "two-scale", "threshold": 1.5}],
    ids=["maximal", "eta", "crn", "two-scale"],
)
def test_a_gibbs_conditional_may_reuse_its_objects_and_arrays(options):
    # Chain X was drawn from chain Y's conditional, and every row got the last row's draw.
    n = 200
    x, y = np.random.default_rng(55).normal(size=(2, n, 2)) * 1.5
    steps = []
    for given in (lambda point, block: Normal(0.8 * point[1 - block], 0.6), reusing):
        kernel = Gibbs(given, [[0], [1]], **options)
        generators = [np.random.default_rng([56, row]) for row in range(n)]
        uniforms = np.random.default_rng(57).random((n, 2))
        draws = fixed_draws(uniforms=uniforms, generators=generators)
        new_x, new_y = kernel.coupled_step(Target(None), gibbs_state(x), gibbs_state(y), draws)
        alone, _ = kernel.step(Target(None), gibbs_state(x), draws)
        steps.append([new_x.x, new_y.x, alone.x])
    np.testing.assert_array_equal(steps[1], steps[0])


class Categorical:
    def __init__(self, p):
        self.p = p

    def rvs(self, *, random_state):
        return float(random_state.choice(3, p=self.p))

    def logpmf(self, value):
        return float(np.log(self.p[int(value)]))


def test_a_discrete_gibbs_conditional_may_share_its_probabilities():
    # Chain X's conditional becomes chain Y's when that is made, and both give the value 0
    # the same probability, so the value that X drew does not show the change.
    rows, shared = np.array([[0.6, 0.35, 0.05], [0.6, 0.05, 0.35]]), np.zeros(3)

    def conditional(point, block):
        shared[:] = rows[int(point[1 - block] > 0)]
        return Categorical(shared)

    n = 4_000
    x, y = gibbs_state(np.zeros((n, 2))), gibbs_state(np.tile([0.0, 1.0], (n, 1)))
    kernel = Gibbs(conditional, [[0], [1]], eta=0.5)
    _, new_y = kernel.coupled_step(Target(None), x, y, random_draws(n, 59))
    counts = np.bincount(new_y.x[:, 0].astype(int), minlength=3)
    assert stats.chisquare(counts, n * rows[1]).pvalue > P_MIN


def test_maximal_gibbs_couplings_meet_at_the_rate_eta_allows():
    # Block 0's conditionals are p = N(-0.8, 0.6^2) for X and q = N(-0.4, 0.6^2) for Y;
    # once block 0 meets, block 1's conditionals are equal and its draw is shared. So the
    # pair meets with probability int min(eta p, q), 0.599 at eta = 0.7 and 0.739 at
    # eta = 1, 9 standard errors apart at n = 1000.
    n, eta, sd = 1000, 0.7, np.sqrt(1 - RHO**2)
    kernel = Gibbs(conditional, [[0], [1]], eta=eta)
    x, y = gibbs_state(np.tile([0.0, -1.0], (n, 1))), gibbs_state(np.tile([0.0, -0.5], (n, 1)))
    new_x, new_y = kernel.coupled_step(Target(None), x, y, random_draws(n, 35))
    met = np.all(new_x.x == new_y.x, axis=1).sum()
    p, q = stats.norm(-0.8, sd).pdf, stats.norm(-0.4, sd).pdf
    rate = integrate.quad(lambda t: min(eta * p(t), q(t)), -10, 10, points=[-0.6])[0]
    assert stats.binomtest(int(met), n, rate).pvalue > P_MIN


def test_crn_gibbs_couplings_push_one_uniform_through_both_quantile_functions():
    x, y, u = np.array([0.5, -1.0]), np.array([-0.5, 1.5]), [0.3, 0.8]
    kernel = Gibbs(conditional, [[0], [1]], coupling="crn")
    new_x, new_y = kernel.coupled_step(
        Target(None), gibbs_state(x), gibbs_state(y), fixed_draws(uniforms=[u])
    )
    sd = np.sqrt(1 - RHO**2)
    for start, new in ((x, new_x), (y, new_y)):
        first = stats.norm(RHO * start[1], sd).ppf(u[0])
        np.testing.assert_allclose(new.x[0], [first, stats.norm(RHO * first, sd).ppf(u[1])])


def test_crn_gibbs_couplings_draw_blocks_without_ppf_from_generators_in_the_same_state():
    # Each chain draws from its own conditional, with a generator built from a child of
    # the row's generator and set to the same state for both; the row's generator itself
    # does not move.
    def given(point, block):
        if block == 0:
            return stats.multivariate_t([0.5 * point[2], 0.0], (1 + point[2] ** 2) * np.eye(2))
        return Normal(0.2 * (point[0] + point[1]), 1.0)

    kernel = Gibbs(given, [[0, 1], [2]], coupling="crn")
    x, y, u = [0.1, 0.2, 1.0], [0.1, 0.2, -2.0], 0.6
    row = np.random.default_rng(7)
    new_x, new_y = kernel.coupled_step(
        Target(None), gibbs_state(x), gibbs_state(y), fixed_draws(uniforms=[[u]], generators=[row])
    )
    for start, new in ((x, new_x), (y, new_y)):
        child = np.random.default_rng(7).bit_generator.spawn(1)[0]
        first = given(start, 0).rvs(random_state=np.random.Generator(child))
        np.testing.assert_array_equal(new.x[0, :2], first)
        np.testing.assert_allclose(new.x[0, 2], 0.2 * first.sum() + stats.norm.ppf(u))
    assert row.random() == np.random.default_rng(7).random()


def test_crn_gibbs_couplings_draw_a_block_of_several_with_ppf_from_its_own_sampler():
    # One uniform through the ppf of array parameters would give each coordinate of the
    # block the same quantile.
    def given(point, block):
        if block == 0:
            return stats.gamma([2.0, 0.5], scale=1.0 + point[2] ** 2)
        return Normal(0.0, 1.0)

    kernel = Gibbs(given, [[0, 1], [2]], coupling="crn")
    x, y = [1.0, 1.0, 0.5], [1.0, 1.0, -1.5]
    draws = fixed_draws(uniforms=[[0.3, 0.6]], generators=[np.random.default_rng(8)])
    new_x, new_y = kernel.coupled_step(Target(None), gibbs_state(x), gibbs_state(y), draws)
    for start, new in ((x, new_x), (y, new_y)):
        child = np.random.default_rng(8).spawn(1)[0]
        np.testing.assert_array_equal(new.x[0, :2], given(start, 0).rvs(random_state=child))


def test_crn_gibbs_couplings_draw_a_row_alike_alone_and_beside_rows_of_another_kind():
    # A row's coupling of a block depends on its own two conditionals: beside a row whose
    # conditionals lack ppf, a row whose conditionals have it drew from generators in the
    # same state, and alone from a common uniform.
    def given(point, block):
        other = point[1 - block]
        return Normal(0.5 * other, 1.0) if other > 0 else Box(0.5 * other, 1)

    kernel = Gibbs(given, [[0], [1]], coupling="crn")
    x, y = np.array([[0.0, 1.0], [0.0, -1.0]]), np.array([[0.0, 2.0], [0.0, -2.0]])

    def step(n):
        draws = fixed_draws(
            uniforms=[[0.7, 0.4], [0.6, 0.1]][:n],
            generators=[np.random.default_rng(seed) for seed in (5, 6)][:n],
        )
        return kernel.coupled_step(Target(None), gibbs_state(x[:n]), gibbs_state(y[:n]), draws)

    for alone, beside in zip(step(1), step(2), strict=True):
        np.testing.assert_array_equal(alone.x[0], beside.x[0])


def test_crn_gibbs_couplings_draw_a_block_from_its_own_conditional_whatever_its_type():
    # Common normals through the cov of a conditional that is not normal gave both chains
    # a normal draw in the coupled step only.
    def given(point, block):
        return Normal(0.5 * point[1], 1.0) if block == 0 else Box(0.5 * point[0], 2)

    kernel = Gibbs(given, [[0], [1, 2]], coupling="crn")
    n = 2000
    starts = ([0.0, 1.0, 1.0], [2.0, -1.0, -1.0])
    x, y = (gibbs_state(np.tile(start, (n, 1))) for start in starts)
    for new in kernel.coupled_step(Target(None), x, y, random_draws(n, 42)):
        offsets = new.x[:, 1:] - 0.5 * new.x[:, [0]]
        assert stats.kstest(offsets.ravel(), stats.uniform(-1.0, 2.0).cdf).pvalue > P_MIN


# Conditionals of a block of several coordinates given v, the square of the last
# coordinate.
FAMILIES = {
    "normal": lambda v: stats.multivariate_normal([v, -v], [[1.0 + v, 0.3], [0.3, 1.0]]),
    "t": lambda v: stats.multivariate_t([v, 0.0], [[1.0, 0.5], [0.5, 2.0 + v]], df=3),
    "dirichlet": lambda v: stats.dirichlet([1.0 + v, 2.0, 0.5]),
    "wishart": lambda v: stats.wishart(4, [[1.0 + v, 0.2], [0.2, 1.0]]),
    "gamma": lambda v: stats.gamma([2.0, 0.5], scale=1.0 + v),
}


def family_kernel(family):
    law = FAMILIES[family]

    def given(point, block):
        return law(point[-1] ** 2) if block == 0 else Normal(0.1 * np.sum(point[:-1]), 1.0)

    block = np.ravel(law(0.0).rvs(random_state=np.random.default_rng(51)))
    return Gibbs(given, [np.arange(len(block)), [len(block)]], coupling="crn"), block


# Slow: the check builds 20,000 frozen SciPy distributions, which takes seconds.
@pytest.mark.slow
@pytest.mark.parametrize("family", FAMILIES)
def test_crn_gibbs_couplings_keep_the_one_step_law_of_blocks_of_any_family(family):
    kernel, block = family_kernel(family)
    x0, y0 = np.append(block, 0.5), np.append(block, 1.5)
    report = check_coupling(kernel, Target(None), x0, y0, n=5000, rng=52)
    assert min(*report.stay, *report.moves) > P_MIN, report
    assert report.near_misses == 0, report


@pytest.mark.parametrize("family", FAMILIES)
def test_crn_gibbs_couplings_give_equal_conditionals_one_draw_where_other_coordinates_differ(
    family,
):
    # Chains whose conditionals of a block are equal, though the coordinates outside it
    # differ, draw the same point from generators in the same state.
    kernel, block = family_kernel(family)
    x, y = np.append(block, 0.5), np.append(block, -0.5)
    new_x, new_y = kernel.coupled_step(
        Target(None),
        gibbs_state(np.tile(x, (20, 1))),
        gibbs_state(np.tile(y, (20, 1))),
        random_draws(20, 53),
    )
    np.testing.assert_array_equal(new_x.x, new_y.x)


def test_crn_gibbs_couplings_use_common_numbers_for_pairs_closer_than_underflow():
    # The distance between the rows, 1e-170, squares to 0.
    class NoDensity(Normal):
        def logpdf(self, value):
            raise AssertionError("the maximal coupling was used")

    kernel = Gibbs(lambda x, b: NoDensity(0.5 * x[1 - b], 1.0), [[0], [1]], coupling="crn")
    x, y, u = [0.3, 1e-170], [0.3, 0.0], 0.7
    new_x, new_y = kernel.coupled_step(
        Target(None),
        gibbs_state(x),
        gibbs_state(y),
        fixed_draws(uniforms=[[u]], generators=[np.random.default_rng(0)]),
    )
    # The first coordinates agree after the first block, so the second takes one draw.
    for start, new in ((x, new_x), (y, new_y)):
        assert new.x[0, 0] == Normal(0.5 * start[1], 1.0).ppf(u)
    np.testing.assert_array_equal(new_x.x, new_y.x)


def test_crn_gibbs_couplings_map_a_uniform_of_zero_to_a_finite_point():
    kernel = Gibbs(conditional, [[0], [1]], coupling="crn")
    new_x, new_y = kernel.coupled_step(
        Target(None),
        gibbs_state([0.5, -1.0]),
        gibbs_state([-0.5, 1.5]),
        fixed_draws(uniforms=[[0.0, 0.5]]),
    )
    assert np.isfinite(new_x.x).all()
    assert np.isfinite(new_y.x).all()


@pytest.mark.parametrize("coupling", ["maximal", "crn"])
def test_gibbs_couples_conditionals_with_array_parameters_as_scalar_ones(coupling):
    # A frozen SciPy normal located at x[[1 - b]] draws arrays of shape (1,), which both
    # couplings refused for two rows or more. Row 2 has identical conditionals in block 0.
    def scalar(point, block):
        return stats.norm(RHO * point[1 - block], np.sqrt(1 - RHO**2))

    def array(point, block):
        return stats.norm(RHO * point[np.array([1 - block])], np.sqrt(1 - RHO**2))

    x = gibbs_state([[0.5, -1.0], [0.2, 0.7], [0.1, 0.3]])
    y = gibbs_state([[-0.5, 1.5], [1.0, -0.4], [2.0, 0.3]])
    expected, moved = (
        Gibbs(conditional, [[0], [1]], coupling=coupling).coupled_step(
            Target(None), x, y, random_draws(3, 44)
        )
        for conditional in (scalar, array)
    )
    for first, second in zip(expected, moved, strict=True):
        np.testing.assert_array_equal(first.x, second.x)


class Fixed:
    """A conditional law that always draws ``value``."""

    def __init__(self, value):
        self.value = value

    def rvs(self, *, random_state):
        return self.value

    def logpdf(self, x):
        return 0.0


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_a_gibbs_conditional_that_draws_a_non_finite_value_raises(value):
    # A NaN never meets, so a run without log_prob hung or returned NaN. The chains agree
    # after block 0, so block 1 draws once for both.
    kernel = Gibbs(lambda point, block: Fixed(value if block else 0.5), [[0], [1]])
    x, y = gibbs_state([0.0, 1.0]), gibbs_state([0.0, 2.0])
    message = rf"conditional of block 1 given x = \[0.5, 1.0\] drew \[{value}\]"
    with pytest.raises(ValueError, match=message):
        kernel.step(Target(None), x, random_draws(1, 45))
    with pytest.raises(ValueError, match=message):
        kernel.coupled_step(Target(None), x, y, random_draws(1, 46))


def test_a_gibbs_conditional_must_draw_a_point_of_its_blocks_size():
    # One value for a block of two was broadcast to both coordinates.
    kernel = Gibbs(lambda point, block: Fixed(0.5), [[0, 1]])
    x, y = gibbs_state([0.0, 1.0]), gibbs_state([0.0, 2.0])
    message = r"drew \[0.5\], not a finite point of shape \(2,\)"
    with pytest.raises(ValueError, match=message):
        kernel.step(Target(None), x, random_draws(1, 47))
    with pytest.raises(ValueError, match=message):
        kernel.coupled_step(Target(None), x, y, random_draws(1, 48))


def test_two_scale_gibbs_couplings_switch_at_the_threshold():
    kernel = Gibbs(conditional, [[0], [1]], coupling="two-scale", threshold=1.0)
    far, near = (np.array([[0.5, -1.0], [0.6, -1.1]]), np.array([[-0.5, 1.5], [0.6, -1.0]]))
    generators = [np.random.default_rng(35), np.random.default_rng(36)]
    draws = fixed_draws(uniforms=[[0.3, 0.8], [0.3, 0.8]], generators=generators)
    new_x, _ = kernel.coupled_step(Target(None), gibbs_state(far), gibbs_state(near), draws)
    assert new_x.x[0, 0] == conditional(far[0], 0).ppf(0.3)  # far apart: common numbers
    assert new_x.x[1, 0] != conditional(far[1], 0).ppf(0.3)  # close: the maximal coupling
    with pytest.raises(ValueError, match="threshold is required"):
        Gibbs(conditional, [[0], [1]], coupling="two-scale")


def test_identical_conditionals_give_both_chains_the_same_draw():
    # The chains agree outside block 0, so its conditionals are identical: both chains get
    # one draw, then agree outside block 1 too, and meet whatever eta is.
    kernel = Gibbs(conditional, [[0], [1]], eta=0.3)
    x, y = gibbs_state(np.tile([0.5, -1.0], (50, 1))), gibbs_state(np.tile([2.0, -1.0], (50, 1)))
    new_x, new_y = kernel.coupled_step(Target(None), x, y, random_draws(50, 37))
    np.testing.assert_array_equal(new_x.x, new_y.x)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"blocks": [[0], [0, 1]]}, "partition"),
        ({"blocks": [[0], [2]]}, "partition"),
        ({"blocks": [[0.0], [1.0]]}, "partition"),
        ({"coupling": "independent"}, "coupling must be one of"),
        ({"threshold": 1.0}, "threshold is required"),
        ({"eta": 0.0}, "eta must be in"),
        ({"coupling": "crn", "eta": 0.5}, "eta applies to the maximal coupling"),
    ],
)
def test_gibbs_rejects_invalid_parameters(kwargs, message):
    with pytest.raises(ValueError, match=message):
        Gibbs(conditional, **({"blocks": [[0], [1]]} | kwargs))


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: RandomWalk(np.eye(2), scale="1"), "scale must be a real number, not '1'"),
        (lambda: MALA("0.1", cov=np.eye(1)), "step_size must be a real number"),
        (lambda: MALA(0.5, cov=np.eye(1)).with_step_size(np.eye(2)), "step_size must be a real"),
        (lambda: HMC(0.1, 2.0, cov=np.eye(1)), "n_steps must be an integer or None, not 2.0"),
        (lambda: HMC(0.1, cov=np.eye(1), jitter="0.5"), "jitter must be a real number"),
        (lambda: Gibbs(conditional, [[0], [1]], eta="1"), "eta must be a real number"),
        (lambda: Gibbs(conditional, [[0], [1]], eta=True), "eta must be a real number"),
        (lambda: MultivariateT(np.zeros(2), np.eye(2), df=2.5), "df must be a positive integer"),
    ],
)
def test_kernel_parameters_of_the_wrong_type_raise_type_errors_naming_them(make, message):
    with pytest.raises(TypeError, match=message):
        make()


# Draws per step (spec R-KER-5): exactly what each kernel documents, checked by running
# with that many numbers and failing with one fewer.


@pytest.mark.parametrize(
    ("kernel", "step", "coupled"),
    [
        (MALA(0.5, cov=np.eye(2)), (2, 1), (2, 2)),
        (TamedMALA(0.5, cov=np.eye(2)), (2, 1), (2, 2)),
        (HMC(0.5, 2, cov=np.eye(2), meeting_weight=0.5), (2, 3), (2, 3)),
        (HMC(0.5, 2, cov=np.eye(2), jitter=0, meeting_weight=0.5), (2, 2), (2, 2)),
    ],
    ids=["mala", "tamed-mala", "hmc trajectory", "hmc trajectory without jitter"],
)
def test_kernels_consume_the_draws_they_document(kernel, step, coupled):
    # The first uniform 0.1 chooses HMC's trajectory component.
    start = state([0.1, -0.2], True)
    for (normals, uniforms), call in ((step, "step"), (coupled, "coupled_step")):
        args = (start,) if call == "step" else (start, state([0.3, 0.4], True))
        exact = fixed_draws([np.full(normals, 0.1)], [np.full(uniforms, 0.1)])
        getattr(kernel, call)(TARGET, *args, exact)
        short = fixed_draws([np.full(normals, 0.1)], [np.full(uniforms - 1, 0.1)])
        with pytest.raises(IndexError, match="exhausted"):
            getattr(kernel, call)(TARGET, *args, short)


def test_a_mixture_never_applies_a_trailing_component_of_weight_zero():
    # The cumulative weights of ten weights of 0.1 end at 1 - 2^-53, the largest uniform,
    # which selected the eleventh component, of weight 0.
    kernel = Mixture([Shift(float(i)) for i in range(11)], [0.1] * 10 + [0.0])
    largest = np.nextafter(1.0, 0.0)
    new, _ = kernel.step(
        TARGET, State(np.zeros((1, 1)), np.zeros(1)), fixed_draws(uniforms=[[largest]])
    )
    assert new.x[0, 0] == 9.0


# Fields of one kernel in State.extra.


class Tagged(RandomWalk):
    """A random walk with a field of its own, its chain's start, which it reads at every
    step, so that a path that does not hand it the field raises KeyError."""

    def init_extra(self, state):
        return {"origin": state.x.copy()}

    def step(self, target, state, draws):
        assert state.extra["origin"].shape == state.x.shape
        return super().step(target, state, draws)

    def coupled_step(self, target, state_x, state_y, draws):
        assert state_x.extra["origin"].shape == state_y.extra["origin"].shape == state_x.x.shape
        return super().coupled_step(target, state_x, state_y, draws)


def tagged_mixture():
    gibbs = Gibbs(shifted, [[0], [1]], eta=0.5)
    return Mixture([Tagged(np.eye(2)), HMC(0.3, 4, cov=np.eye(2)), gibbs], [0.4, 0.3, 0.3])


@pytest.mark.parametrize("n", [1, 16])
def test_state_extra_fields_survive_take_select_mixture_and_the_engine(n):
    # A component's own field, through permuted rows, both paths of the mixture and the
    # engine's lanes; carrying the fields a kernel does not know is the next test's.
    kernel = tagged_mixture()
    rng = np.random.default_rng(3)
    pair = [kernel.init_state(TARGET, rng.standard_normal((n, 2))) for _ in "xy"]
    origins = [state.x.copy() for state in pair]
    for t in range(10):
        order = rng.permutation(n)
        pair = [state.take(order) for state in pair]
        origins = [origin[order] for origin in origins]
        pair = list(kernel.coupled_step(TARGET, *pair, random_draws(n, t)))
        pair[0] = kernel.step(TARGET, pair[0], random_draws(n, 100 + t))[0]
        for state, origin in zip(pair, origins, strict=True):
            assert set(state.extra) == {"0/origin"}
            np.testing.assert_array_equal(state.extra["0/origin"], origin)
    starts = rng.standard_normal((50, 2))
    replicates = engine.run(TARGET, kernel, starts, range(8), k=2, m=6, lag=1, lanes=n, rng=4)
    assert len(replicates.index) == 8


@pytest.mark.parametrize("name", NAMES)
def test_a_kernel_carries_unchanged_the_fields_it_does_not_know(name):
    kernel = kernels(np.eye(2))[name]
    rng = np.random.default_rng(8)
    n = 16  # rows on several components of a mixture
    fields = [
        {"other": rng.standard_normal((n, 3)), "count": rng.integers(0, 9, (n, 2, 2))}
        for _ in "xy"
    ]
    given = [{key: value.copy() for key, value in extra.items()} for extra in fields]
    start = [state(rng.standard_normal((n, 2)), kernel.needs_grad) for _ in "xy"]
    for chain, extra in zip(start, fields, strict=True):
        chain.extra = extra
    moved, _ = kernel.step(TARGET, start[0], random_draws(n, 1))
    pair = kernel.coupled_step(TARGET, *start, random_draws(n, 2))
    assert not np.array_equal(moved.x, start[0].x)
    for new, extra in zip((moved, *pair), (given[0], *given), strict=True):
        assert set(new.extra) == set(extra)
        for key, value in extra.items():
            np.testing.assert_array_equal(new.extra[key], value)
            assert new.extra[key].dtype == value.dtype
            # Arrays of their own: a write into a returned state never reaches the input.
            assert not any(np.shares_memory(new.extra[key], chain.extra[key]) for chain in start)


class WithMomentum(RandomWalk):
    @property
    def markov_fields(self):
        return ("momentum",)


def test_mixture_refuses_a_component_with_markov_fields():
    with pytest.raises(ValueError, match=r"kernels\[1\] has the Markov fields \('momentum',\)"):
        Mixture([RandomWalk(np.eye(1)), WithMomentum(np.eye(1))], [0.5, 0.5])


def test_mixture_refuses_a_component_that_tuning_gives_markov_fields():
    class GainsMomentum(RandomWalk):
        def tune(self, target, initial, rng=None, *, pilot=None):
            return WithMomentum(pilot.cov), None

    target, start = Target(gaussian_log_prob, vectorize=True), initial.Normal([0.0], [[1.0]])
    mixture = Mixture([RandomWalk(), GainsMomentum()], [0.5, 0.5])
    with pytest.raises(ValueError, match=r"kernels\[1\] has the Markov fields"):
        mixture.tune(target, start, rng=0)


def test_common_random_numbers_use_the_first_conditional_again_after_the_second_is_made():
    # Only the first chain's conditional has a ppf, so both draw from their samplers.
    def alone(point, block):
        normal = Normal(0.8 * point[1 - block], 0.6)
        return normal if point[1 - block] > 0 else SamplerOnly(normal)

    def shared(point, block):
        made = reusing(point, block)
        return made if point[1 - block] > 0 else SamplerOnly(made)

    class SamplerOnly:
        def __init__(self, normal):
            self.rvs, self.logpdf = normal.rvs, normal.logpdf

    n = 50
    x, y = gibbs_state(np.ones((n, 2))), gibbs_state(-np.ones((n, 2)))
    steps = []
    for given in (alone, shared):
        kernel = Gibbs(given, [[0], [1]], coupling="crn")
        generators = [np.random.default_rng([58, row]) for row in range(n)]
        draws = fixed_draws(uniforms=np.full((n, 2), 0.3), generators=generators)
        steps.append([state.x for state in kernel.coupled_step(Target(None), x, y, draws)])
    np.testing.assert_array_equal(steps[1], steps[0])
