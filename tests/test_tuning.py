import itertools
from fractions import Fraction

import numpy as np
import pytest
from scipy import linalg

import references
from telescopic import CoupledSampler, examples, tuning
from telescopic._random import (
    NORMAL,
    TUNING,
    UNIFORM,
    Streams,
    replicate_generator,
    replicate_sources,
    root_seed,
)
from telescopic.diagnostics import wide_start
from telescopic.initial import Normal, Uniform, draw
from telescopic.kernels import HMC, MALA, Independence, Kernel, Mixture, RandomWalk
from telescopic.target import Target
from telescopic.testing import random_draws
from telescopic.tuning import (
    N_CHAINS,
    TARGET_ACCEPTANCE,
    PilotRun,
    adaptive_metropolis,
    choose_k,
    dual_averaging,
)
from telescopic.warnings import ConvergenceWarning

# A correlated Gaussian with condition number 100.
_q, _ = np.linalg.qr(np.random.default_rng(3).standard_normal((5, 5)))
COV = _q @ np.diag(np.logspace(0, 2, 5)) @ _q.T
PRECISION = np.linalg.inv(COV)
TARGET = Target(
    lambda x: -0.5 * np.einsum("ij,jk,ik->i", x, PRECISION, x),
    grad=lambda x: -x @ PRECISION,
    vectorize=True,
)
START = Normal(np.zeros(5), 4 * np.eye(5))


def whitened_condition_number(cov, pilot):
    # The condition number of a target of covariance cov whitened by the pilot's.
    eigenvalues = linalg.eigh(cov, pilot.cov, eigvals_only=True)
    return eigenvalues.max() / eigenvalues.min()


def test_adaptive_metropolis_learns_the_shape_and_the_acceptance_rate():
    pilot = adaptive_metropolis(TARGET, START, 1)
    # Whitened by the pilot's covariance, the target's condition number falls from 100.
    assert whitened_condition_number(COV, pilot) < 4
    np.testing.assert_allclose(pilot.acceptance, TARGET_ACCEPTANCE, atol=0.05)
    assert pilot.rhat.max() < 1.1


def test_the_tuning_chains_agree_and_find_the_covariance_in_ten_dimensions():
    # Chains adapting alone at the rate t^-0.6 gave R-hat 2 to 3 and a smallest
    # eigenvalue of 0.25 here; over 20 seeds the pooled chains gave at most 1.09 and at
    # least 0.58.
    target = Target(references.gaussian_log_prob, vectorize=True)
    pilot = adaptive_metropolis(target, Normal(np.full(10, 3.0), np.eye(10)), 4)
    assert pilot.rhat.max() < 1.15
    assert np.linalg.eigvalsh(pilot.cov).min() > 0.4


def test_the_default_pilot_learns_a_correlated_covariance_in_fifty_dimensions():
    # With 200 d steps the whitened target's condition number stayed at 76 to 106 over 3
    # seeds, and k came out 12 to 19 times too large; the default gives 3.2 to 3.3
    # (notes/experiments/m9_pilot_length_2.out and m9_pilot_length_3.out at 46da27f).
    example = examples.gaussian(50)
    pilot = adaptive_metropolis(Target(example.log_prob, vectorize=True), example.initial, 0)
    assert whitened_condition_number(example.cov, pilot) < 10


def test_a_start_far_narrower_than_the_target_tunes_on_until_its_covariance_settles():
    # The ball of an emcee start, 1e-4 wide: the covariance after one round had an
    # eigenvalue of 1e-4 in 30 dimensions, with an R-hat of 1.04.
    target = Target(references.gaussian_log_prob, vectorize=True)
    pilot = adaptive_metropolis(target, Normal(np.zeros(20), np.full(20, 1e-12)), 0)
    assert np.linalg.eigvalsh(pilot.cov).min() > 0.4
    assert pilot.initial_width < 1e-5  # still that of the initial distribution given
    assert target.n_log_prob == 4 * (2 * pilot.n_steps + 1)


def test_beyond_twenty_dimensions_the_acceptance_rate_counts_every_step():
    # At d = 21 the pilot keeps every other state of its second halves.
    pilot = adaptive_metropolis(
        Target(references.gaussian_log_prob, vectorize=True),
        Normal(np.zeros(21), np.eye(21)),
        7,
        n_steps=4000,
    )
    assert pilot.samples.shape[1] == 1000
    np.testing.assert_allclose(pilot.acceptance, TARGET_ACCEPTANCE, atol=0.05)


def test_a_short_pilot_beyond_twenty_dimensions_keeps_two_states_per_chain():
    # A target ten times wider than the start accepts almost every step.
    pilot = adaptive_metropolis(
        Target(lambda x: -0.005 * np.sum(x**2, axis=1), vectorize=True),
        Normal(np.zeros(21), np.eye(21)),
        8,
        n_steps=3,
    )
    assert pilot.samples.shape[1] == 2
    assert np.all(np.isfinite(pilot.rhat))


def test_the_pilot_does_not_depend_on_the_scales_of_the_coordinates():
    # Standard deviations 1e-5 and 1e5: ridges proportional to the mean variance swamped
    # the narrow coordinate, so that sample() failed.
    def pilot(scales):
        target = Target(lambda x: -0.5 * np.sum((x / scales) ** 2, axis=1), vectorize=True)
        return adaptive_metropolis(target, Normal(np.zeros(2), 4 * scales**2), 1, n_steps=200)

    scales = np.array([1e-5, 1e5])
    unit, scaled = pilot(np.ones(2)), pilot(scales)
    # Equal up to rounding, about 1e-14 here.
    np.testing.assert_allclose(scaled.cov / np.outer(scales, scales), unit.cov, rtol=1e-9)
    np.testing.assert_array_equal(scaled.acceptance, unit.acceptance)


class Lane:
    # One kind of numbers of a run's Streams lane, behind the generator method that the
    # pilot calls for it, read one step at a time.
    def __init__(self, draws, kind):
        self.draws, self.kind = draws, kind

    def standard_normal(self, shape):
        assert self.kind == NORMAL
        return np.concatenate([self.draws.normal(shape[1]) for _ in range(shape[0])])

    def random(self, size):
        assert self.kind == UNIFORM
        return np.concatenate([self.draws.uniform() for _ in range(size)])


def lanes(generator):
    streams = Streams(1)
    streams.assign(0, generator)
    return [Lane(streams.view([0]), kind) for kind in (NORMAL, UNIFORM)]


def test_the_pilot_reads_each_chains_numbers_as_a_run_reads_a_replicates(monkeypatch):
    # 600 steps cross two blocks of draws and end inside a third.
    blocks = adaptive_metropolis(TARGET, START, rng=8, n_steps=600)
    monkeypatch.setattr(tuning, "replicate_sources", lanes)
    steps = adaptive_metropolis(TARGET, START, rng=8, n_steps=600)
    np.testing.assert_array_equal(blocks.samples, steps.samples)
    np.testing.assert_array_equal(blocks.log_prob, steps.log_prob)
    np.testing.assert_array_equal(blocks.acceptance, steps.acceptance)


def test_each_pilot_chain_steps_with_the_normals_of_its_own_replicate():
    # At the first step the proposal's factor is diagonal and every chain has the same
    # scale, so each chain's move divided by the first normals of replicate c of the
    # tuning namespace is one vector for every chain only if chain c reads replicate c.
    points = []

    def log_prob(x):
        points.append(x.copy())
        return -0.5 * np.sum(x**2, axis=1)

    adaptive_metropolis(Target(log_prob, vectorize=True), START, rng=8, n_steps=200)
    root = root_seed(8)
    normals = np.array(
        [
            replicate_sources(replicate_generator(root, TUNING, c))[NORMAL].standard_normal(5)
            for c in range(N_CHAINS)
        ]
    )
    ratios = (points[1] - points[0]) / normals
    np.testing.assert_allclose(ratios, np.broadcast_to(ratios[0], ratios.shape), rtol=1e-12)


def test_each_pilot_chain_accepts_with_the_uniforms_of_its_own_replicate(monkeypatch):
    # A log-density that ignores its points and returns fresh values at each call makes
    # each chain's acceptances a function of its values and its uniforms alone: the
    # pilot's log-densities are those of chains that read replicate c's uniforms in
    # order, over 600 steps that cross two blocks of draws. The chains widen for ever on
    # such a target, so they stop after one round.
    monkeypatch.setattr(tuning, "MAX_ROUNDS", 1)
    n_steps, values = 600, np.random.default_rng(1).normal(size=(601, N_CHAINS))
    calls = iter(values)
    with pytest.warns(ConvergenceWarning, match="still widened .* is far narrower than"):
        pilot = adaptive_metropolis(
            Target(lambda x: next(calls), vectorize=True), START, rng=8, n_steps=n_steps
        )
    root = root_seed(8)
    uniforms = np.array(
        [
            replicate_sources(replicate_generator(root, TUNING, c))[UNIFORM].random(n_steps)
            for c in range(N_CHAINS)
        ]
    )
    log_p, kept = values[0], []
    for step in range(n_steps):
        accept = np.log(uniforms[:, step]) < np.minimum(0.0, values[step + 1] - log_p)
        log_p = np.where(accept, values[step + 1], log_p)
        kept.append(log_p)
    np.testing.assert_array_equal(pilot.log_prob, np.transpose(kept[n_steps // 2 :]))


def test_the_pilot_refuses_draws_whose_dimension_changes():
    lengths = itertools.cycle([2, 3])
    with pytest.raises(ValueError, match=r"drew shape \(3,\), not \(2,\)"):
        adaptive_metropolis(TARGET, lambda rng: rng.normal(size=next(lengths)), 1)


def test_the_pilot_draws_from_an_array_of_points_as_sample_does():
    # So that Kernel.tune takes every initial form that sample takes.
    pilot = adaptive_metropolis(
        TARGET, np.random.default_rng(3).normal(size=(10, 5)), 1, n_steps=100
    )
    assert pilot.samples.shape[2] == 5


def test_tuning_checks_the_target_before_running_the_pilot():
    drawn = []

    def initial(rng):
        drawn.append(rng)
        return rng.normal(size=5)

    # The message shows the kernel as given, not with a tuned step size.
    without_grad = Target(references.gaussian_log_prob, vectorize=True)
    with pytest.raises(ValueError, match=r"MALA\(step_size=None, cov=None\).* needs the grad"):
        MALA().tune(without_grad, initial, 1)
    assert drawn == []


def test_n_steps_is_checked_before_drawing_from_the_initial_distribution():
    calls = []

    def initial(rng):
        calls.append(rng)
        return rng.normal(size=5)

    with pytest.raises(ValueError, match="n_steps must be at least 3"):
        adaptive_metropolis(TARGET, initial, n_steps=2)
    assert calls == []


def test_chains_that_never_move_raise():
    nowhere = Target(lambda x: np.full(len(x), -np.inf), vectorize=True)
    with pytest.raises(ValueError, match="accepted no proposal"):
        adaptive_metropolis(nowhere, START, 1, n_steps=10)


def test_rhat_is_that_of_gelman_et_al():
    # BDA3, section 11.4, on 4 chains of 50, one of them shifted.
    samples = np.random.default_rng(1).standard_normal((4, 50, 1))
    samples[3] += 1.0
    means = samples[:, :, 0].mean(axis=1)
    between = 50 * np.var(means, ddof=1)
    within = np.mean(np.var(samples[:, :, 0], axis=1, ddof=1))
    expected = np.sqrt((49 / 50 * within + between / 50) / within)
    pilot = PilotRun(samples, np.zeros((4, 50)), np.ones(4), 100, np.ones(1))
    assert pilot.rhat[0] == pytest.approx(expected, rel=1e-12)


def test_the_initial_width_is_the_geometric_mean_of_the_ratios_of_standard_deviations():
    pilot = adaptive_metropolis(TARGET, START, 1, n_steps=200)
    root = root_seed(1)
    generators = [replicate_generator(root, TUNING, i) for i in range(N_CHAINS)]
    draws = np.array([draw(START, g) for g in generators for _ in range(tuning.STARTS_PER_CHAIN)])
    ratios = draws.std(axis=0, ddof=1) / pilot.samples.reshape(-1, 5).std(axis=0, ddof=1)
    assert pilot.initial_width == pytest.approx(np.exp(np.log(ratios).mean()), rel=1e-12)
    assert pilot.report().initial_width == pilot.initial_width
    # A pilot passed to tune carries its width into the report.
    _, report = RandomWalk().tune(TARGET, START, 1, pilot=pilot)
    assert report.initial_width == pilot.initial_width


def test_the_initial_width_of_a_start_at_one_point_is_none():
    # Without a coordinate in which the draws spread, the logarithm of a ratio of 0 is
    # -inf; the width is undefined.
    pilot = adaptive_metropolis(TARGET, np.zeros((1, 5)), 1, n_steps=200)
    assert pilot.initial_width is None


@pytest.mark.parametrize(
    "example",
    [
        examples.gaussian(1),
        examples.gaussian(2),
        examples.gaussian(),
        examples.banana(),
        examples.mixture(),
        examples.funnel(),
        examples.pumps(),
    ],
    ids=lambda example: f"{example.name}-{example.ndim}",
)
def test_no_example_shows_a_wide_start_from_its_default_start(example):
    # Over 200 tuning seeds each, these starts reached an initial width of 14.1 (pumps),
    # against the threshold of 30, and fired in none of 1,800 (DECISIONS #259).
    target = Target(example.log_prob, vectorize=True)
    _, report = RandomWalk().tune(target, example.initial, 0)
    assert wide_start(report) is None


@pytest.mark.parametrize("d", [1, 10])
def test_a_start_a_hundred_times_wider_than_the_target_warns_when_tuned(d):
    # The 100-fold wide starts of issue #98, N(mean, 100^2 cov), gave initial widths of
    # 81 to 126 over 200 seeds of each of these Gaussians (DECISIONS #259).
    example = examples.gaussian(d)
    start = Normal(example.mean, 100**2 * example.cov)
    sampler = CoupledSampler(example.log_prob, start, vectorize=True, rng=0)
    with pytest.warns(ConvergenceWarning, match=r"about \d+ times wider than the target"):
        sampler.tune()


def test_reports_of_different_pilots_compare_without_error():
    first, second = (adaptive_metropolis(TARGET, START, seed, n_steps=200) for seed in (5, 6))
    assert first.report() != second.report()


def test_tuning_freezes_kernels_with_the_pilots_mean_and_covariance():
    pilot = adaptive_metropolis(TARGET, START, 2, n_steps=500)
    walk, _ = RandomWalk().tune(TARGET, START, pilot=pilot)
    np.testing.assert_array_equal(walk.cov, pilot.cov)
    assert RandomWalk(scale=0.1).tune(TARGET, START, pilot=pilot)[0].scale == 0.1
    assert RandomWalk(coupling="maximal").tune(TARGET, START, pilot=pilot)[0].coupling == "maximal"
    independence, report = Independence().tune(TARGET, START, pilot=pilot)
    assert independence.proposal.df == 5
    np.testing.assert_array_equal(independence.proposal.mean, pilot.mean)
    np.testing.assert_array_equal(independence.proposal.cov, pilot.cov)
    # The largest importance weight pi / q over the pilot's states, relative to the median.
    log_weights = pilot.log_prob.ravel() - independence.proposal.log_density(
        pilot.samples.reshape(-1, 5)
    )
    expected = np.exp(np.max(log_weights) - np.median(log_weights))
    assert report.max_weight_ratio == pytest.approx(expected, rel=1e-12)
    mixture, mixed = Mixture([RandomWalk(), Independence()], [0.5, 0.5]).tune(
        TARGET, START, pilot=pilot
    )
    np.testing.assert_array_equal(mixture.kernels[0].cov, pilot.cov)
    np.testing.assert_array_equal(mixture.kernels[1].proposal.mean, pilot.mean)
    assert mixed.max_weight_ratio == report.max_weight_ratio


def test_a_mixture_reports_the_largest_weight_ratio_of_its_components():
    class HeavyWeights(Independence):
        def tune(self, target, initial, rng=None, *, pilot=None):
            return super().tune(target, initial, rng, pilot=pilot)[0], pilot.report(1e6)

    for kernels in ([Independence(), HeavyWeights()], [HeavyWeights(), Independence()]):
        report = Mixture(kernels, [0.5, 0.5]).tune(TARGET, START, 2)[1]
        assert report.max_weight_ratio == 1e6


def test_a_mixture_tunes_a_kernel_that_overrides_tune():
    # The guide's interface for kernels of one's own: override tune, using the initial
    # distribution and the pilot that a mixture passes.
    class Scaled(Exact):
        @property
        def is_tuned(self):
            return self.step_size is not None

        def tune(self, target, initial, rng=None, *, pilot=None):
            return Scaled(float(pilot.cov[0, 0] / initial.cov[0, 0])), None

    pilot = adaptive_metropolis(TARGET, START, 2, n_steps=500)
    mixture, _ = Mixture([Scaled(None), RandomWalk()], [0.5, 0.5]).tune(TARGET, START, pilot=pilot)
    assert mixture.kernels[0].step_size == pilot.cov[0, 0] / 4


def test_a_tuned_kernel_returns_itself():
    kernel = RandomWalk(np.eye(5))
    assert kernel.tune(TARGET, START) == (kernel, None)


# A pilot of four chains, each one state at the origin, for the dual-averaging tests.
PILOT = PilotRun(np.zeros((4, 1, 5)), np.zeros((4, 1)), np.ones(4), 1, np.ones(5))


class Exact(Kernel):
    # Accepts with probability exp(-step_size), so that dual averaging is deterministic.
    def __init__(self, step_size):
        self.step_size = step_size

    def step(self, target, state, draws):
        return state, np.full(len(state), np.exp(-self.step_size))

    def coupled_step(self, target, state_x, state_y, draws):
        return state_x, state_y


def test_dual_averaging_matches_hoffman_and_gelman():
    step_size = dual_averaging(Exact, TARGET, PILOT, 7, 0.574, 0.9)
    expected = references.dual_averaging(lambda epsilon: np.exp(-epsilon), 0.9, 0.574)
    np.testing.assert_allclose(step_size, expected, rtol=1e-12)


@pytest.mark.parametrize(
    ("target_acceptance", "step_size", "error", "message"),
    [
        # 1.5 gave a step size of 3e-124.
        (1.5, 0.9, ValueError, r"target_acceptance must be in \(0, 1\)"),
        ("0.5", 0.9, TypeError, "target_acceptance must be a real number"),
        (0.574, np.nan, ValueError, r"step_size must be in \(0, inf\)"),
    ],
)
def test_dual_averaging_refuses_invalid_arguments(target_acceptance, step_size, error, message):
    with pytest.raises(error, match=message):
        dual_averaging(Exact, TARGET, PILOT, 7, target_acceptance, step_size)


def test_a_step_size_that_collapses_at_an_undeclared_edge_warns_and_names_the_bounds(monkeypatch):
    # HMC on an exponential density that is -inf below 0: its step fell to 4e-4, of 1,000
    # leapfrog steps, without a warning. The first steps of the tuning show it.
    monkeypatch.setattr(tuning, "DUAL_AVERAGING_STEPS", 20)
    sampler = CoupledSampler(
        lambda x: np.where(x[:, 0] > 0, -x[:, 0], -np.inf),
        Uniform([0.0], [3.0]),
        grad=lambda x: -np.ones_like(x),
        kernel="hmc",
        vectorize=True,
        rng=0,
    )
    with pytest.warns(ConvergenceWarning, match="step size fell .* declare it with lower and"):
        sampler.tune()


def test_dual_averaging_raises_when_a_chain_accepts_no_proposal():
    # A chain started far outside a half-space support never proposes inside it, and its
    # acceptance of 0 drove the step size toward 0 without an error.
    half_space = Target(
        lambda x: np.where(x[:, 0] > 0, -0.5 * np.sum(x**2, axis=1), -np.inf),
        grad=lambda x: -x,
        vectorize=True,
    )
    states = np.ones((4, 1, 5))
    states[2, 0, 0] = -1000.0
    pilot = PilotRun(states, np.zeros((4, 1)), np.ones(4), 1, np.ones(5))
    kernel = MALA(cov=np.eye(5))
    with pytest.raises(ValueError, match="tuning chain 2 accepted no proposal"):
        dual_averaging(kernel.with_step_size, half_space, pilot, 7, 0.574, 1.0)


@pytest.mark.parametrize(("kernel", "goal"), [(MALA(), 0.574), (HMC(), 0.8)])
def test_dual_averaging_reaches_the_target_acceptance(kernel, goal):
    # The bound is dual averaging's spread over seeds, up to 0.034 above the goal for
    # MALA (DECISIONS #13), plus 3 standard errors of this mean of 4,000 probabilities
    # (0.0055 for MALA, 0.0036 for HMC). The reference test above pins its arithmetic.
    tuned, _ = kernel.tune(TARGET, START, 7)
    trajectory = tuned.kernels[0] if isinstance(tuned, HMC) else tuned
    points = np.random.default_rng(8).multivariate_normal(np.zeros(5), COV, size=4000)
    start = trajectory.init_state(TARGET, points)
    _, acceptance = trajectory.step(TARGET, start, random_draws(4000, 9))
    assert abs(acceptance.mean() - goal) < 0.05


def test_hmc_keeps_its_jitter_through_tuning():
    # Tuning rebuilds the leapfrog with the pilot's covariance, then copies it at each
    # step size; each copy must keep the jitter.
    tuned, _ = HMC(jitter=0.2).tune(TARGET, START, 7)
    assert tuned.kernels[0].jitter == 0.2


@pytest.mark.parametrize("lowest", [1, 4])
def test_choose_k_takes_the_inverted_cdf_quantile_of_tau_minus_one(lowest):
    # Of 100 pilot pairs, the 99% quantile is the 99th smallest meeting time, 30.
    assert choose_k(np.concatenate([np.full(98, lowest), [30, 50]])) == 29
    assert choose_k(np.full(100, lowest), quantile=0.5) == max(1, lowest - 1)


@pytest.mark.parametrize("seed", [0, 5, 7])
def test_the_jittered_hmc_chooses_a_small_k_where_a_given_n_steps_resonates(seed):
    # On examples.gaussian(10) with n_steps=3, dual averaging puts a fixed step near
    # 3 theta = pi, where shared-momentum trajectories do not contract (issue #137). At
    # the default cap, jitter=0 gave k = 22,932 at seed 0 and could not choose k at seeds
    # 5 and 7 (93 and 38 pilot pairs unmet); the jitter gives k near 100.
    example = examples.gaussian(10)
    sampler = CoupledSampler(
        example.log_prob,
        example.initial,
        grad=example.grad,
        vectorize=True,
        kernel=HMC(n_steps=3),
        rng=seed,
    )
    assert choose_k(sampler.meeting_times()) < 1000


def test_choose_k_takes_the_inverted_cdf_quantile_of_any_pilot_size():
    # Of 150, the 149th smallest tau - 1; interpolation and the lower neighbor give 147.
    assert choose_k(np.arange(1.0, 151.0)) == 148


def test_choose_k_takes_a_quantile_of_any_real_type():
    # A Fraction passed the check and failed in np.quantile.
    assert choose_k(np.arange(1.0, 101.0), quantile=Fraction(1, 2)) == 49


def test_choose_k_refuses_no_meeting_times():
    with pytest.raises(ValueError, match="non-empty"):
        choose_k([])


@pytest.mark.parametrize("bad", [1.5, 0.0, np.nan])
def test_choose_k_refuses_meeting_times_that_are_not_positive_integers_or_inf(bad):
    with pytest.raises(ValueError, match="positive integers or inf"):
        choose_k(np.concatenate([np.arange(1.0, 100.0), [bad]]))


def test_choose_k_refuses_a_quantile_beyond_the_pilot():
    with pytest.raises(ValueError, match="run more pilot pairs"):
        choose_k(np.arange(1, 101), quantile=0.995)


def test_choose_k_refuses_a_quantile_on_a_censored_pair():
    tau = np.concatenate([np.arange(1, 99), [np.inf, np.inf]])
    with pytest.raises(ValueError, match="never met within their cap"):
        choose_k(tau)


def test_a_flat_target_raises_that_the_tuning_chains_diverged():
    # The covariance overflowed with six RuntimeWarnings, which filterwarnings = error
    # turns into errors, and RandomWalk then raised "cov must be finite".
    with pytest.raises(ValueError, match="the tuning chains diverged"):
        RandomWalk().tune(Target(lambda x: 0.0), Normal(np.zeros(2), 4 * np.eye(2)), 1)


def test_a_target_with_scales_near_the_float64_limit_raises_naming_that_cause():
    # The running sum of squares overflows on a proper target too, and the message named
    # only an improper one.
    scale = 1e153
    target = Target(lambda x: -0.5 * np.sum((x / scale) ** 2, axis=-1), vectorize=True)
    with pytest.raises(ValueError, match="or its scales near the float64 limit"):
        RandomWalk().tune(target, Normal(np.zeros(2), scale**2 * np.eye(2)), 1)


@pytest.mark.parametrize("kernel", [MALA(), HMC()])
def test_tuning_does_not_raise_at_a_pilot_state_with_a_nan_gradient(kernel):
    # Dual averaging started its chains with init_state at the pilot's last states, so a
    # NaN gradient there raised "chains cannot start there": on N(0, 1) with a NaN
    # gradient beyond 1, from N(-1, 0.01), tune() failed in 9 of 20 seeds (issue #82).
    target = Target(lambda x: -0.5 * x @ x, grad=lambda x: np.where(x > 1, np.nan, -x))
    samples = np.random.default_rng(0).standard_normal((4, 50, 1))
    samples[:, -1, 0] = [1.5, -0.5, 0.2, -1.0]
    pilot = PilotRun(samples, -0.5 * samples[..., 0] ** 2, np.full(4, 0.3), 100, np.ones(1))
    tuned, _ = kernel.tune(target, Normal([-1.0], [0.01]), 0, pilot=pilot)
    step_size = (tuned.kernels[0] if isinstance(tuned, HMC) else tuned).step_size
    assert 0 < step_size < np.inf


@pytest.mark.parametrize(
    ("marginal", "match"),
    [
        ((2, [0.0], [0.5]), r"D must be a coordinate index in \[0, 2\), got 2"),
        ((0.0, [0.0], [0.5]), "D must be a coordinate index"),
        ((True, [0.0], [0.5]), "D must be a coordinate index"),
        ((0, [0.0, 1.0], [0.5]), r"one length at least 1, got shapes \(2,\) and \(1,\)"),
        ((0, [], []), "one length at least 1"),
        ((0, [np.nan], [0.5]), "q must be finite"),
        ((0, [0.0], [1.0]), "p strictly between 0 and 1"),
    ],
)
def test_a_tuning_report_refuses_a_malformed_reference_marginal(marginal, match):
    with pytest.raises(ValueError, match=f"^marginal: .*{match}"):
        tuning.TuningReport(np.zeros(2), np.eye(2), marginal=marginal)


def test_dual_averaging_may_take_steps_far_larger_than_its_first():
    # A covariance given too small by 1e4 needs a step 100 times the first.
    example = examples.gaussian(2)
    target = Target(example.log_prob, grad=example.grad, vectorize=True)
    states = np.random.default_rng(0).normal(size=(4, 1, 2))
    pilot = PilotRun(states, np.zeros((4, 1)), np.ones(4), 1, np.ones(2))
    steps = [
        dual_averaging(MALA(cov=scale * example.cov).with_step_size, target, pilot, 7, 0.574, 1.0)
        for scale in (1.0, 1e-4)
    ]
    assert steps[1] == pytest.approx(100 * steps[0], rel=0.1)
