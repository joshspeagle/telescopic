import io
import math
import warnings

import numpy as np
import pytest
from scipy import special

from references import GERMINATED, SOWN, assert_z_scores, synthetic
from telescopic import (
    CoupledSampler,
    Result,
    _strategies,
    auto,
    examples,
    sample,
    testsuite,
    tuning,
)
from telescopic import sampler as sampler_module
from telescopic._random import TUNING, replicate_generator, root_seed, tuning_draws
from telescopic.auto import Auto
from telescopic.diagnostics import issues
from telescopic.engine import Settings
from telescopic.initial import Empirical, Normal, Uniform, draw
from telescopic.kernels import (
    MALA,
    Independence,
    Mixture,
    MixtureStudentT,
    MultivariateT,
    RandomWalk,
)
from telescopic.kernels import base as kernels_base
from telescopic.target import Target, outside_support
from telescopic.warnings import ConvergenceWarning, InputWarning
from telescopic.warps import (
    BoxWarp,
    ExponentialScaleWarp,
    GaussianBlockWarp,
    PolynomialShearWarp,
    Pullback,
    _find_exponential_warp,
    _Fit,
    detect_exponential_warp,
)


def auto_sampler(example, *, init=None, rng=0, **options):
    # A sampler of an example whose automatic mode has chosen and tuned its kernel.
    sampler = CoupledSampler(
        example.log_prob,
        example.initial if init is None else init,
        grad=example.grad,
        vectorize=True,
        rng=rng,
        **options,
    )
    sampler.tune()
    return sampler


def test_auto_chooses_unimodal_mala_at_the_laplace_fit_on_a_gaussian():
    example = examples.gaussian(3)
    sampler = auto_sampler(example)
    assert sampler.tuning.strategy == "unimodal"
    # MALA with the Laplace covariance and a t_4 proposal at the mode.
    mala, independence = sampler.kernel.kernels
    np.testing.assert_allclose(mala.cov, example.cov, rtol=1e-6)
    assert isinstance(independence.proposal, MultivariateT)
    np.testing.assert_allclose(independence.proposal.cov, 1.4 * mala.cov)
    np.testing.assert_allclose(sampler.kernel.weights, [0.9, 0.1])
    # The start is a Gaussian at 1.3 times the Laplace fit, and replaces the given one.
    assert isinstance(sampler.initial, Normal)
    assert sampler.tuning.initial is sampler.initial
    np.testing.assert_allclose(sampler.initial.mean, 0, atol=1e-6)
    np.testing.assert_allclose(sampler.initial.cov, 1.3 * example.cov, rtol=1e-6)


def test_the_unimodal_kernel_leaves_a_light_tail_where_mala_alone_is_held():
    # The density falls as exp(-x^4 / 40). Far out, a step of MALA jumps across the mode to where
    # the density is smaller still, and is never accepted (#294).
    d = 30
    sampler = CoupledSampler(
        lambda x: -(0.5 * x**2 + 0.025 * x**4).sum(axis=-1),
        Normal(np.zeros(d), np.eye(d)),
        grad=lambda x: -x - 0.1 * x**3,
        vectorize=True,
        rng=0,
    )
    sampler.tune()
    assert sampler.tuning.strategy == "unimodal"
    np.testing.assert_allclose(sampler.kernel.weights, [0.9, 0.1])
    mala = sampler.kernel.kernels[0]
    far = np.full((8, d), 10.0)
    moved = []
    for kernel in (mala, sampler.kernel):
        draws = tuning_draws(root_seed(0), len(far), 0)
        state = kernel.init_state(sampler.target, far)
        for _ in range(300):
            state, _ = kernel.step(sampler.target, state, draws)
        moved.append((state.x != far).any(axis=1))
    np.testing.assert_array_equal(moved, [[False] * 8, [True] * 8])


def test_a_laplace_fit_stands_where_its_proposal_frees_the_chains_that_mala_holds(monkeypatch):
    # In 2 dimensions the t_4 proposal fits these walls well, so chains that MALA alone holds
    # need no warm-up (#294).
    held = []
    warmup = _strategies._Choice.warmup

    def spy(self, tuned, x):
        states, stuck = warmup(self, tuned, x)
        held.append((type(tuned), stuck.any()))
        return states, stuck

    monkeypatch.setattr(_strategies._Choice, "warmup", spy)
    sampler = CoupledSampler(
        lambda x: -(0.5 * x**2 + 0.25 * x**4).sum(axis=-1),
        Normal(np.zeros(2), np.eye(2)),
        grad=lambda x: -x - x**3,
        vectorize=True,
        rng=0,
    )
    sampler.tune()
    assert held == [(MALA, True)]
    assert sampler.tuning.strategy == "unimodal"
    np.testing.assert_allclose(sampler.initial.mean, 0, atol=1e-6)


@pytest.mark.parametrize("strategy", ["unimodal", "multimodal"])
def test_the_laplace_strategies_tune_the_step_size_without_pilot_chains(monkeypatch, strategy):
    def no_pilot(*args, **kwargs):
        raise AssertionError("the adaptive Metropolis pilot ran")

    calls = []

    def recorded(kernel_at, target, starts, rng, target_acceptance, step_size, **options):
        result = dual_averaging(
            kernel_at, target, starts, rng, target_acceptance, step_size, **options
        )
        calls.append((starts.copy(), target_acceptance, result))
        return result

    dual_averaging = kernels_base._dual_averaging
    monkeypatch.setattr(kernels_base, "adaptive_metropolis", no_pilot)
    monkeypatch.setattr(kernels_base, "_dual_averaging", recorded)
    if strategy == "unimodal":
        sampler, mode = auto_sampler(examples.gaussian(2)), [0.0, 0.0]
    else:
        sampler = auto_sampler(
            examples.mixture(), init=Normal([10.0], [[1.0]]), kernel=Auto(modes=[[-4.0]])
        )
        mode = [-4.0]
    report = sampler.tuning
    assert report.strategy == strategy
    # Only the pilot chains give these; the report keeps the Laplace fit of MALA.
    unset = ("acceptance", "rhat", "n_steps", "initial_width")
    assert all(getattr(report, name) is None for name in unset)
    mala = sampler.kernel.kernels[0]
    np.testing.assert_allclose(report.mean, mode, atol=1e-6)
    np.testing.assert_array_equal(report.cov, mala.cov)
    # Dual averaging starts from the first draw of the fitted start on each of the 4
    # tuning streams that start the pilot chains, toward MALA's acceptance rate.
    [(starts, target_acceptance, step_size)] = calls
    streams = [replicate_generator(root_seed(0), TUNING, i) for i in range(4)]
    np.testing.assert_array_equal(starts, [draw(sampler.initial, s) for s in streams])
    assert target_acceptance == MALA.target_acceptance
    assert mala.step_size == step_size


def gamma_product_density(x):
    # The product of independent Gamma(3, 1) densities, given without its bounds.
    with np.errstate(divide="ignore", invalid="ignore"):
        value = np.sum(2 * np.log(np.where(x > 0, x, 1.0)) - x, axis=-1)
    return np.where((x > 0).all(axis=-1), value, -np.inf)


def gamma_product_gradient(x):
    return 2 / np.where(x > 0, x, 1.0) - 1


def test_a_warm_up_replaces_a_laplace_fit_whose_chains_do_not_move():
    # The start N(2, 2.6 I) of the Laplace fit reaches past the edges of the support, where
    # chains of MALA sit: 88 of 100 pilot pairs of MALA alone never met. The independence component
    # of the kernel would move some of them in time for the check.
    d = 10
    sampler = CoupledSampler(
        gamma_product_density,
        Normal(np.full(d, 3.0), np.eye(d)),
        grad=gamma_product_gradient,
        vectorize=True,
        rng=0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)  # chains at an edge
        sampler.tune()
    assert sampler.tuning.strategy == "pilot"
    assert "the Gaussian at the mode is not the target's shape" in sampler.tuning.notes
    assert np.isfinite(sampler.meeting_times(100, max_iter=2000)).all()


def test_tuning_takes_no_step_so_large_that_the_log_density_is_undefined():
    # At this seed the second step of dual averaging proposed v = -1601, where the funnel's
    # x^2 e^-v is 0 * inf.
    sampler = auto_sampler(examples.funnel(10), rng=6065)
    assert sampler.tuning.strategy == "warped_block"


def test_a_kernel_the_user_chooses_still_tunes_on_pilot_chains():
    example = examples.gaussian(2)
    sampler = auto_sampler(example, kernel=MALA(cov=example.cov))
    report = sampler.tuning
    assert (report.n_steps, report.acceptance.shape, report.rhat.shape) == (2000, (4,), (2,))


def test_auto_chooses_multimodal_with_a_start_over_the_modes():
    example = examples.mixture()
    # From N(10, 1) every start climbs to the mode at 4, so the one at -4 is given.
    sampler = auto_sampler(example, init=Normal([10.0], [[1.0]]), kernel=Auto(modes=[[-4.0]]))
    assert sampler.tuning.strategy == "multimodal"
    independence = sampler.kernel.kernels[1]
    np.testing.assert_allclose(sampler.kernel.weights, [0.55, 0.45])
    np.testing.assert_allclose(np.sort(independence.proposal.means[:, 0]), [-4, 4], atol=1e-4)
    assert isinstance(sampler.initial, MixtureStudentT)
    assert sampler.initial.df is None
    np.testing.assert_allclose(sampler.initial.weights, independence.proposal.weights)


def lopsided_parts(x):
    # The log-densities of the two parts of 0.75 N(-4, 1) + 0.25 N(4, 0.5^2), and their
    # gradients.
    means, sds, weights = np.array([-4.0, 4.0]), np.array([1.0, 0.5]), np.array([0.75, 0.25])
    z = (x - means) / sds
    return np.log(weights / sds) - 0.5 * z**2, -z / sds


def lopsided_density(x):
    return np.logaddexp(*np.moveaxis(lopsided_parts(x)[0], -1, 0))


def lopsided_gradient(x):
    parts, slopes = lopsided_parts(x)
    share = np.exp(parts - lopsided_density(x)[..., None])
    return np.sum(share * slopes, axis=-1, keepdims=True)


def test_auto_orders_the_modes_by_mass_and_weights_the_start_by_it():
    sampler = CoupledSampler(
        lopsided_density,
        Normal([0.0], [[25.0]]),
        grad=lopsided_gradient,
        vectorize=True,
        rng=0,
    )
    sampler.tune()
    assert sampler.tuning.strategy == "multimodal"
    mala, independence = sampler.kernel.kernels
    # MALA takes the covariance of the heavier mode, and the start puts more weight there.
    np.testing.assert_allclose(independence.proposal.means[:, 0], [-4, 4], atol=1e-4)
    np.testing.assert_allclose(mala.cov, [[1.0]], rtol=1e-4)
    assert sampler.initial.weights[0] > sampler.initial.weights[1]


def test_auto_gives_each_mode_its_own_covariance_when_a_found_mode_outweighs_a_given_one():
    # The mode given, at 4, has a third of the mass of the one that the search finds.
    sampler = CoupledSampler(
        lopsided_density,
        Normal([0.0], [[25.0]]),
        grad=lopsided_gradient,
        kernel=Auto(modes=[[4.0]]),
        vectorize=True,
        rng=0,
    )
    sampler.tune()
    mala, independence = sampler.kernel.kernels
    np.testing.assert_allclose(independence.proposal.means[:, 0], [-4, 4], atol=1e-4)
    np.testing.assert_allclose(mala.cov, [[1.0]], rtol=1e-4)
    start = sampler.initial
    np.testing.assert_allclose(start.covs[:, 0, 0] / start.covs[0, 0, 0], [1, 0.25], rtol=1e-4)


def test_auto_misses_a_mode_whose_basin_holds_no_start_and_says_so():
    sampler = auto_sampler(examples.mixture(), init=Normal([10.0], [[1.0]]))
    assert sampler.tuning.strategy == "unimodal"
    assert any("missed, often without a warning" in note for note in sampler.tuning.notes)


def test_auto_merges_a_given_mode_with_the_one_the_search_finds():
    sampler = auto_sampler(examples.mixture(), init=Normal([10.0], [[1.0]]), kernel=Auto([[4.01]]))
    assert sampler.tuning.strategy == "unimodal"
    assert "1 mode: 1 given and 0 found" in sampler.tuning.notes[0]


def test_auto_keeps_a_narrow_mode_inside_the_spread_of_a_given_one():
    # 0.8 N(0, 3^2) + 0.2 N(1, 0.05^2), given the mode at 0: the other is a third of a
    # standard deviation of the wide part away, and 20 of its own.
    means, sds, weights = np.array([0.0, 1.0]), np.array([3.0, 0.05]), np.array([0.8, 0.2])

    def parts(x):
        z = (x - means) / sds
        return np.log(weights / sds) - 0.5 * z**2, -z / sds

    def log_prob(x):
        return special.logsumexp(parts(x)[0], axis=-1)

    def grad(x):
        logs, slopes = parts(x)
        return np.sum(special.softmax(logs, axis=-1) * slopes, axis=-1, keepdims=True)

    sampler = CoupledSampler(
        log_prob,
        Normal([1.0], [[0.01]]),
        grad=grad,
        kernel=Auto(modes=[[0.0]]),
        vectorize=True,
        rng=0,
    )
    sampler.tune()
    assert sampler.tuning.strategy == "multimodal"
    np.testing.assert_allclose(np.sort(sampler.initial.means[:, 0]), [0, 1], atol=1e-3)


def test_auto_keeps_a_found_mode_whose_laplace_mass_is_far_below_its_mass():
    # 0.5 N(-10 e_1, I) + 0.5 t_5(10 e_1, I) in 30 dimensions: the Laplace mass of the second
    # mode is e^-11 of the first's.
    d, df = 30, 5
    center = 10 * np.eye(d)[0]
    normal, heavy = MultivariateT(-center, np.eye(d), df=None), MultivariateT(center, np.eye(d))

    def log_prob(x):
        return np.logaddexp(normal.log_density(x), heavy.log_density(x))

    def grad(x):
        share = np.exp(normal.log_density(x) - log_prob(x))[:, None]
        pull = (df + d) / (df + ((x - center) ** 2).sum(axis=1, keepdims=True))
        return -share * (x + center) - (1 - share) * pull * (x - center)

    start = Normal(np.zeros(d), np.r_[100.0, np.full(d - 1, 2.0)])
    sampler = CoupledSampler(log_prob, start, grad=grad, vectorize=True, rng=5)
    sampler.tune()
    assert sampler.tuning.strategy == "multimodal"
    proposal = sampler.kernel.kernels[1].proposal
    np.testing.assert_allclose(proposal.means[:, 0], [-10, 10], atol=1e-3)
    assert proposal.weights[1] >= 0.05
    # The mode of small mass keeps the warps from being looked for, which a note says.
    note = "with several modes no shear and no Laplace block warp is looked for"
    assert sum(text.startswith(note) for text in sampler.tuning.notes) == 1


def test_auto_names_the_modes_beyond_max_modes():
    sampler = CoupledSampler(
        lopsided_density,
        Normal([0.0], [[25.0]]),
        grad=lopsided_gradient,
        kernel=Auto(max_modes=1),
        vectorize=True,
        rng=0,
    )
    with pytest.warns(ConvergenceWarning, match="find_modes found 2 modes and drops 1"):
        sampler.tune()
    assert sampler.tuning.strategy == "unimodal"
    assert "left out 1 found mode at [4.], beyond max_modes = 1" in sampler.tuning.notes


def test_auto_leaves_out_a_found_mode_of_almost_no_mass_and_says_where_it_is():
    # N(0, I) + e^-20 N(10 e_1, I) in 2 dimensions, where the cut is at e^-12.
    far = np.array([10.0, 0.0])

    def log_prob(x):
        return np.logaddexp(-0.5 * (x**2).sum(1), -20 - 0.5 * ((x - far) ** 2).sum(1))

    def grad(x):
        share = np.exp(-20 - 0.5 * ((x - far) ** 2).sum(1) - log_prob(x))
        return -x + share[:, None] * far

    start = Normal(np.zeros(2), np.diag([100.0, 1.0]))
    sampler = CoupledSampler(log_prob, start, grad=grad, vectorize=True, rng=0)
    sampler.tune()
    assert sampler.tuning.strategy == "unimodal"
    left_out = [note for note in sampler.tuning.notes if note.startswith("left out 1 found mode")]
    assert "a Laplace mass below e^-12 of the largest" in left_out[0]


def test_auto_gives_a_mode_left_out_in_the_coordinates_of_the_target():
    sampler = CoupledSampler(
        lopsided_density,
        Normal([0.0], [[25.0]]),
        grad=lopsided_gradient,
        kernel=Auto(max_modes=1),
        vectorize=True,
        lower=-20.0,
        rng=0,
    )
    with pytest.warns(ConvergenceWarning, match="find_modes found 2 modes and drops 1"):
        sampler.tune()
    note = next(note for note in sampler.tuning.notes if note.startswith("left out"))
    assert abs(float(note.split("[")[1].split("]")[0]) - 4) < 0.1


@pytest.mark.filterwarnings("ignore:the step size fell:telescopic.warnings.ConvergenceWarning")
def test_auto_keeps_a_mode_beside_one_whose_laplace_mass_is_far_too_large():
    # Equal masses of exp(-sum(x^4 + 1e-5 x^2)) and N(20, I) in 3 dimensions: the Laplace mass
    # of the first is e^17 times its mass.
    shift = math.log(2 * math.gamma(1.25)) - 0.5 * math.log(2 * math.pi)

    def parts(x):
        flat = -np.sum(x**4 + 1e-5 * x**2, axis=1)
        return flat, 3 * shift - 0.5 * np.sum((x - 20) ** 2, axis=1)

    def log_prob(x):
        return np.logaddexp(*parts(x))

    def grad(x):
        share = np.exp(parts(x)[0] - log_prob(x))[:, None]
        return -share * (4 * x**3 + 2e-5 * x) - (1 - share) * (x - 20)

    start = Normal(np.full(3, 10.0), 100 * np.eye(3))
    sampler = CoupledSampler(log_prob, start, grad=grad, vectorize=True, rng=0)
    with pytest.warns(ConvergenceWarning, match="far wider than the density around 1 found mode"):
        sampler.tune()
    means = np.sort(sampler.kernel.kernels[1].proposal.means[:, 0])
    np.testing.assert_allclose(means, [0, 20], atol=0.01)


def test_auto_keeps_a_given_mode_of_almost_no_mass():
    target = Target(
        lambda x: np.logaddexp(-0.5 * x[:, 0] ** 2, -30 - 0.5 * (x[:, 0] - 10) ** 2),
        grad=lambda x: np.where(x > 10 - 2, 10 - x, -x),
        vectorize=True,
    )
    kernel, report = Auto(modes=[[10.0]]).tune(target, Normal([0.0], [[1.0]]), rng=0)
    assert report.strategy == "multimodal"
    np.testing.assert_allclose(np.sort(kernel.kernels[1].proposal.means[:, 0]), [0, 10], atol=1e-3)


def no_laplace_block(monkeypatch):
    # The Laplace block detector finding nothing, which leaves the strategies after it.
    none = (None, "switched off", _Fit(0.0, 0.0, -np.inf))
    monkeypatch.setattr(_strategies, "_detect_laplace_block", lambda *args: none)


def test_auto_finds_the_shear_of_the_banana(monkeypatch):
    no_laplace_block(monkeypatch)
    sampler = auto_sampler(examples.banana())
    assert sampler.tuning.strategy == "warped_shear"
    assert isinstance(sampler.kernel, Pullback)
    assert isinstance(sampler.kernel.warp, PolynomialShearWarp)
    mala, independence = sampler.kernel.kernel.kernels
    assert isinstance(mala, MALA)
    assert isinstance(independence, Independence)
    np.testing.assert_allclose(sampler.kernel.kernel.weights, [0.85, 0.15])
    # The start is 20 warmup states of 32 chains, which have moved from the 32 states
    # they started at.
    assert isinstance(sampler.initial, Empirical)
    points = sampler.initial.points
    assert points.shape == (640, 2)
    assert len(np.unique(points, axis=0)) > 32


def no_block(monkeypatch):
    # The Gaussian block detector finding nothing, which leaves the exponential warp.
    monkeypatch.setattr(auto, "_detect_gaussian_block", lambda *args: (None, "switched off", None))


def test_auto_finds_the_gaussian_block_warp_of_the_funnel():
    sampler = auto_sampler(examples.funnel(4))
    assert sampler.tuning.strategy == "warped_block"
    assert isinstance(sampler.kernel.warp, GaussianBlockWarp)
    assert sampler.kernel.warp.driver == 0
    assert isinstance(sampler.initial, Empirical)
    assert sampler.tuning.notes[0].startswith("found GaussianBlockWarp(driver=0, ndim=4")
    # The run's reference: the warp's marginal of v ~ N(0, 9) at three quantiles, exact
    # on the funnel's grid to rounding (#281).
    driver, q, p = sampler.tuning.marginal
    assert driver == 0
    np.testing.assert_array_equal(p, [0.05, 0.25, 0.5])
    np.testing.assert_allclose(q, 3 * special.ndtri(p), rtol=0, atol=1e-10)


def test_a_run_is_checked_against_the_block_drivers_marginal_where_the_warp_is_refused():
    # #274's target: a scale prior of tau^-0.9 puts 8% of log tau where the block warp is
    # refused, and the kernels without it hardly reach the fitted grid's lower quartile. Whether
    # the pairs of a run meet, and which warnings its tuning gives, depends on rounding, so the
    # draws that miss it are made here.
    case = testsuite.load("normal_means", d=10)

    def grad(x):
        g = case.grad(x)
        g[..., 1] -= 0.9
        return g

    sampler = CoupledSampler(
        lambda x: case.log_prob(x) - 0.9 * x[..., 1],
        case.starts["matched"],
        grad=grad,
        vectorize=True,
        rng=0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InputWarning)
        warnings.simplefilter("ignore", ConvergenceWarning)
        sampler.tune()
    assert sampler.tuning.strategy not in ("warped_block", "warped_laplace")
    driver, q, _ = sampler.tuning.marginal
    assert driver == 1
    draws = np.random.default_rng(0).standard_normal((50, case.ndim))
    draws[:, 1] = q[0] + np.abs(draws[:, 1])
    result = synthetic([2] * 50, draws, k=5, tuning=sampler.tuning)
    (issue,) = [issue for issue in issues(result) if issue.kind == "marginal"]
    assert "reference marginal of coordinate 1" in issue.message


@pytest.mark.parametrize(("lower", "upper"), [(-50.0, None), (None, 50.0), (-50.0, 50.0)])
def test_auto_maps_its_reference_marginal_through_bounds(lower, upper):
    # A Pullback tunes Auto in u, whose driver's quantiles there, near 48 for v ~ N(0, 9)
    # under a lower bound of -50, are not those of x: checked in x, every run warned. Under
    # an upper bound alone v falls as u grows.
    funnel = examples.funnel(4)
    free = [np.inf] * 3
    warp = BoxWarp(
        lower=None if lower is None else [lower, *(-np.array(free))],
        upper=None if upper is None else [upper, *free],
    )
    sampler = CoupledSampler(
        funnel.log_prob,
        funnel.initial,
        grad=funnel.grad,
        kernel=Pullback(Auto(), warp),
        vectorize=True,
        rng=0,
    )
    sampler.tune()
    driver, q, p = sampler.tuning.marginal
    assert driver == 0
    np.testing.assert_allclose(q, 3 * special.ndtri(p), atol=1e-3)


def test_the_block_strategy_runs_no_laplace_fit_and_no_pilot_chains(monkeypatch):
    # The pullback is N(0, I), so the covariances are known. A Laplace fit at u = 0 can fail,
    # since the driver's spline is only C1 (#274).
    def refuse(*args, **kwargs):
        raise AssertionError("a Laplace fit or the adaptive Metropolis pilot ran")

    monkeypatch.setattr(auto, "laplace_covariance", refuse)
    monkeypatch.setattr(_strategies, "laplace_covariance", refuse)
    monkeypatch.setattr(kernels_base, "adaptive_metropolis", refuse)
    sampler = auto_sampler(examples.funnel(4))
    assert sampler.tuning.strategy == "warped_block"
    mala, independence = sampler.kernel.kernel.kernels
    np.testing.assert_array_equal(mala.cov, np.eye(4))
    np.testing.assert_array_equal(independence.proposal.cov, np.eye(4))
    np.testing.assert_array_equal(sampler.tuning.cov, np.eye(4))
    assert sampler.tuning.rhat is None


def test_auto_leaves_a_laplace_fit_that_reaches_too_far_for_a_warm_up(monkeypatch):
    # A non-centered logistic model with plate effects. Its Laplace fit reaches scales of
    # the effects far beyond their posterior, where the tuned step is never accepted: 17 of
    # the 32 warmup chains stayed there, and with them 69 of 100 pilot pairs unmet.
    no_laplace_block(monkeypatch)
    y, n = np.array(GERMINATED), np.array(SOWN)
    kind, extract = np.arange(21) >= 11, np.isin(np.arange(21), [*range(5, 11), *range(16, 21)])
    design = np.column_stack([np.ones(21), kind, kind * extract, extract])

    def log_prob_and_grad(x):
        beta, effects, log_scale = x[:, :4], x[:, 4:25], x[:, 25:]
        scale = np.exp(log_scale)
        logit = beta @ design.T + scale * effects
        residual = y - n * special.expit(logit)
        value = np.sum(y * logit - n * np.logaddexp(0, logit), axis=1)
        value += (
            log_scale[:, 0] - np.log1p(scale[:, 0] ** 2) - 0.5 * np.sum(x[:, :25] ** 2, axis=1)
        )
        slope = np.sum(scale * effects * residual, axis=1, keepdims=True)
        slope += 1 - 2 * scale**2 / (1 + scale**2)
        return value, np.hstack([residual @ design - beta, scale * residual - effects, slope])

    sampler = CoupledSampler(
        lambda x: log_prob_and_grad(x)[0],
        Uniform(np.full(26, -2.0), np.full(26, 2.0)),
        log_prob_and_grad=log_prob_and_grad,
        vectorize=True,
        rng=0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InputWarning)  # a scale warp it finds and drops
        sampler.tune()
    assert sampler.tuning.strategy in ("pilot", "warped_laplace")
    assert "the Gaussian at the mode is not the target's shape" in sampler.tuning.notes
    assert np.isinf(sampler.meeting_times(40, max_iter=500)).sum() <= 6


def test_auto_notes_why_it_finds_no_gaussian_block_warp():
    sampler = auto_sampler(examples.banana())
    assert sampler.tuning.notes[0].startswith("no Gaussian block warp: ")


def test_auto_finds_the_exponential_warp_of_the_funnel_without_a_block(monkeypatch):
    no_block(monkeypatch)
    no_laplace_block(monkeypatch)
    sampler = auto_sampler(examples.funnel(4))
    assert sampler.tuning.strategy == "warped_exponential"
    assert isinstance(sampler.kernel.warp, ExponentialScaleWarp)
    assert sampler.kernel.warp.driver == 0
    assert isinstance(sampler.initial, Empirical)
    assert sampler.tuning.notes[0] == "no Gaussian block warp: switched off"


def funnel_beside_a_blob(d, sd, at, share=0.5):
    # A share of the mass in a Gaussian about (0, at, ..., at), and the rest in a funnel,
    # x_0 ~ N(0, sd^2) and the others N(0, e^x_0) given it.
    def parts(x):
        v, y = x[:, 0], x[:, 1:]
        neck = -0.5 * (v / sd) ** 2 - math.log(sd) - 0.5 * np.exp(-v) * np.sum(y**2, axis=1)
        neck -= 0.5 * (d - 1) * v
        blob = -0.5 * v**2 - 0.5 * np.sum((y - at) ** 2, axis=1) + np.log(share / (1 - share))
        return np.stack([neck, blob])

    def log_prob(x):
        return special.logsumexp(parts(x), axis=0)

    def grad(x):
        neck, blob = special.softmax(parts(x), axis=0)[:, :, None]
        v, y = x[:, :1], x[:, 1:]
        d_v = -v / sd**2 + 0.5 * np.exp(-v) * np.sum(y**2, axis=1, keepdims=True) - 0.5 * (d - 1)
        of_neck = np.hstack([d_v, -np.exp(-v) * y])
        return neck * of_neck + blob * np.hstack([-v, at - y])

    return log_prob, grad, Normal(np.zeros(d), [1.0] + [49.0] * (d - 1))


@pytest.mark.parametrize(
    ("d", "sd", "at", "share", "seed"),
    [
        (3, 1.0, 14.0, 0.5, 1),
        (3, 1.0, 14.0, 0.5, 2),
        (3, 1.0, 14.0, 0.5, 3),
        (4, 2.0, 15.0, 0.01, 0),
    ],
)
def test_auto_visits_a_funnel_and_another_mode(monkeypatch, d, sd, at, share, seed):
    # Through the funnel's warp alone, 7 of 10 runs gave half of the mass at most 0.11. With the
    # Gaussians at the modes alone, a run missed the funnel for the 1% of the mass beside it.
    no_block(monkeypatch)  # which can take the funnel alone for the target
    log_prob, grad, init = funnel_beside_a_blob(d, sd, at, share)
    with np.errstate(over="ignore", invalid="ignore"):
        result = sample(log_prob, init, 100, grad=grad, vectorize=True, rng=seed)
    assert result.tuning.strategy == "multimodal"
    assert any(note.startswith("found ExponentialScaleWarp") for note in result.tuning.notes)
    low = special.ndtri(0.05) * sd
    probabilities = result.estimate(
        lambda x: np.column_stack([(x[:, 1:] > at / 2).all(axis=1), x[:, 0] < low]),
        control_variates=False,
    )
    truth = [share, 0.05 * (1 - share) + share * special.ndtr(low)]
    assert np.all(np.abs(probabilities.value - truth) < 4 * probabilities.standard_error)
    assert probabilities.standard_error[1] < 0.02


def test_an_error_through_a_funnels_warp_leaves_the_modes():
    # The warp's chains go far out, where this density is NaN; the chains at the modes do not.
    log_prob, grad, init = funnel_beside_a_blob(3, 2.0, 14.0, 0.5)

    def bounded(x):
        return np.where(np.abs(x).max(axis=1) > 1000, np.nan, log_prob(x))

    message = "through which ValueError: log_prob returned nan"
    with np.errstate(all="ignore"), pytest.warns(InputWarning, match=message):
        report = CoupledSampler(bounded, init, grad=grad, vectorize=True, rng=0).tune()
    assert report.strategy == "multimodal"


def test_auto_straightens_a_funnel_with_two_modes_in_one_coordinate():
    # Given x_0, x_1 / e^(x_0 / 2) is 0.7 N(0, 1) + 0.3 N(3.5, 1): two modes in the neck.
    def parts(x):
        scale = np.exp(-x[:, 0] / 2)
        z = x[:, 1:] * scale[:, None]
        two = np.stack([np.log(0.7) - z[:, 0] ** 2 / 2, np.log(0.3) - (z[:, 0] - 3.5) ** 2 / 2])
        return scale, z, two

    def log_prob(x):
        _, z, two = parts(x)
        d = x.shape[1]
        return (
            -(x[:, 0] ** 2) / 8
            - (d - 1) * x[:, 0] / 2
            + special.logsumexp(two, axis=0)
            - np.sum(z[:, 1:] ** 2, axis=1) / 2
        )

    def grad(x):
        scale, z, two = parts(x)
        by_z = -z
        by_z[:, 0] += 3.5 * special.softmax(two, axis=0)[1]
        by_v = -x[:, 0] / 4 - (x.shape[1] - 1) / 2 - np.sum(by_z * z, axis=1) / 2
        return np.column_stack([by_v, by_z * scale[:, None]])

    with warnings.catch_warnings():
        # By the rounding, one replicate far up the funnel holds much of a variance.
        warnings.filterwarnings("ignore", "replicate .* holds", ConvergenceWarning)
        result = sample(
            log_prob, Normal(np.zeros(3), [4.0] * 3), 100, grad=grad, vectorize=True, rng=0
        )
    low = result.estimate(lambda x: x[:, 0] < 2 * special.ndtri(0.05), control_variates=False)
    assert abs(low.value - 0.05) < 4 * low.standard_error < 0.03


def two_funnels(x):
    v, y = x[:, :2], x[:, 2:].reshape(-1, 2, 3)
    return np.sum(-0.5 * (v / 3) ** 2 - 1.5 * v - 0.5 * np.exp(-v) * np.sum(y**2, axis=2), axis=1)


def two_funnels_grad(x):
    v, y = x[:, :2], x[:, 2:].reshape(-1, 2, 3)
    pull = -np.exp(-v)[:, :, None] * y
    return np.hstack([-v / 9 - 1.5 - 0.5 * np.sum(pull * y, axis=2), pull.reshape(-1, 6)])


def test_the_exponential_detector_refuses_one_of_two_funnels():
    # Through the warp of one, no replicate reached the lowest 5% of the other's scale.
    target = Target(two_funnels, grad=two_funnels_grad, vectorize=True)
    points = np.random.default_rng(0).standard_normal((16, 8))
    assert _find_exponential_warp(target, points)[0] is not None
    assert detect_exponential_warp(target, points) is None


@pytest.mark.parametrize(
    ("example", "share"),
    [(examples.gaussian(2), 0.5), (examples.banana(), 1.0)],
    ids=["half of them", "a strategy without the modes"],
)
def test_auto_only_notes_missed_optimizations_that_matter_less(monkeypatch, example, share):
    monkeypatch.setattr(tuning._Optima, "n_far", lambda self: int(share * self.n_starts))
    sampler = auto_sampler(example)  # a warning fails the test
    assert any("optimizations ended at a point" in note for note in sampler.tuning.notes)


def test_auto_looks_for_a_laplace_block_before_the_exponential_warp(monkeypatch):
    no_block(monkeypatch)
    assert auto_sampler(examples.funnel(4)).tuning.strategy == "warped_laplace"


def test_auto_warns_where_the_mode_search_raises(monkeypatch):
    # As where the density is NaN at one point: it ends the search, which then says nothing of
    # the modes.
    def climb(*args):
        raise ValueError("log_prob returned nan")

    monkeypatch.setattr(auto, "_climb_from", climb)
    message = "found no mode, since the search raised: log_prob returned nan; it uses the "
    with pytest.warns(InputWarning, match=message):
        auto_sampler(examples.gaussian(2))


@pytest.mark.parametrize(
    "example", [examples.mixture(), examples.banana()], ids=["mixture", "banana"]
)
def test_auto_warns_where_three_in_five_optimizations_end_at_no_mode(monkeypatch, example):
    monkeypatch.setattr(tuning._Optima, "n_far", lambda self: int(0.6 * self.n_starts))
    no_laplace_block(monkeypatch)
    d = len(example.initial.rvs(random_state=np.random.default_rng(0)))
    with pytest.warns(ConvergenceWarning, match="strategy: 19 of 32 optimizations ended"):
        auto_sampler(example, init=Normal(np.zeros(d), [100.0] * d))


def test_auto_warns_where_most_optimizations_end_at_no_mode_and_it_uses_one():
    # The neck of this funnel is so narrow that the optimizations stop short of its maximum.
    # The blob is then the one mode found, and the run would miss the funnel.
    log_prob, grad, init = funnel_beside_a_blob(10, 3.0, 14.0)
    sampler = CoupledSampler(log_prob, init, grad=grad, vectorize=True, rng=1)
    message = (
        "the unimodal strategy: [0-9]+ of 25 optimizations ended at a point that is not a mode"
    )
    with (
        np.errstate(over="ignore", invalid="ignore"),
        pytest.warns(ConvergenceWarning, match=message),
    ):
        sampler.tune()


def test_a_warm_up_starts_at_a_mode_given(monkeypatch):
    # Where the Gaussian at the one mode given does not fit, the draws may lie far from it.
    given = []

    def warm_up(target, starts, generator):
        given.extend(starts)
        raise ValueError("stopped here")

    monkeypatch.setattr(_strategies, "warm_up", warm_up)
    monkeypatch.setattr(tuning, "COLLAPSED", 1e6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        auto_sampler(examples.gaussian(2), kernel=Auto(modes=[[0.0, 0.0]]))
    assert [not start.any() for start in given] == 8 * [True] + 8 * [False]


def warmup_starts(monkeypatch, log_prob, grad, init):
    # The points from which a sampler, whose kernel runs through a warp other than the
    # block's, starts the chains that tune the kernel and give the run's start.
    no_block(monkeypatch)
    no_laplace_block(monkeypatch)
    given = []

    class Recorded(Pullback):
        def tune(self, target, initial, rng=None, *, pilot=None):
            given.append(initial.points)
            return super().tune(target, initial, rng, pilot=pilot)

    monkeypatch.setattr(_strategies, "Pullback", Recorded)
    sampler = CoupledSampler(log_prob, init, grad=grad, vectorize=True, rng=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        sampler.tune()
    assert sampler.tuning.strategy.startswith("warped")
    return given[0]


def test_auto_replaces_a_warped_start_outside_the_support(monkeypatch):
    # The funnel cut at v = -1.5, half a standard deviation below the center of the start.
    funnel = examples.funnel(4)

    def log_prob(x):
        return np.where(x[..., 0] > -1.5, funnel.log_prob(x), -np.inf)

    points = warmup_starts(monkeypatch, log_prob, funnel.grad, Normal([2.0, 0, 0, 0], np.eye(4)))
    assert np.all(log_prob(points) > -np.inf)


def test_auto_starts_a_warped_kernel_with_the_covariance_of_its_laplace_fit(monkeypatch):
    # Neal's funnel whose x_1 and x_2, given v, have the covariance e^v S, S of
    # correlation 0.99. The squared Mahalanobis lengths of the 32 starts in u, of mean 3,
    # exceed 40 with probability 32 * 1e-8; with the transposed factor they reach 1000s.
    cov = np.array([[1.0, 9.9], [9.9, 100.0]])
    precision = np.linalg.inv(cov)

    def parts(x):
        return x[..., 1:] * np.exp(-0.5 * x[..., :1])  # x_1 and x_2 without their scale

    def log_prob(x):
        w = parts(x)
        return -0.5 * (x[..., 0] / 3) ** 2 - x[..., 0] - 0.5 * np.sum(w @ precision * w, axis=-1)

    def grad(x):
        w = parts(x)
        pulled = w @ precision
        d_v = -x[..., :1] / 9 - 1 + 0.5 * np.sum(pulled * w, axis=-1, keepdims=True)
        return np.concatenate([d_v, -pulled * np.exp(-0.5 * x[..., :1])], axis=-1)

    warp = ExponentialScaleWarp(0, [0.0, 0.5, 0.5])
    monkeypatch.setattr(_strategies, "_find_exponential_warp", lambda *args: (warp, True))
    init = Normal(np.zeros(3), [9.0, 4.0, 400.0])
    # In the search for modes it overflows and returns NaN.
    with (
        np.errstate(over="ignore", invalid="ignore"),
        pytest.warns(InputWarning, match="the search raised: log_prob returned nan"),
    ):
        points = warmup_starts(monkeypatch, log_prob, grad, init)
    w = parts(points)
    length = (points[:, 0] / 3) ** 2 + np.sum(w @ precision * w, axis=1)
    assert length.max() < 40


def test_auto_centers_the_start_of_a_shear_at_the_mode(monkeypatch):
    # The banana moved to a mode at x_0 = 11: the mean of 32 starts of standard deviation
    # sqrt(1/2) is within 5 standard errors of it.
    banana = examples.banana()

    def log_prob(x):
        return banana.log_prob(x - 10.0)

    def grad(x):
        return banana.grad(x - 10.0)

    points = warmup_starts(monkeypatch, log_prob, grad, Normal([11.0, 11.5], [0.5, 2.5]))
    assert abs(points[:, 0].mean() - 11.0) < 5 * np.sqrt(0.5 / 32)


def test_auto_says_why_it_dropped_a_warp_without_a_laplace_fit(monkeypatch):
    def refuse(*args):
        raise ValueError("the fit was refused")

    no_laplace_block(monkeypatch)
    monkeypatch.setattr(_strategies, "GOOD_FIT", 2.0)  # so that a warp is looked for
    warp = ExponentialScaleWarp(0, [0.0, 0.5])
    monkeypatch.setattr(_strategies, "_find_exponential_warp", lambda *args: (warp, True))
    monkeypatch.setattr(_strategies, "laplace_covariance", refuse)
    message = "ExponentialScaleWarp.* in its unwarped coordinates the fit was refused; it uses"
    with pytest.warns(InputWarning, match=message):
        sampler = auto_sampler(examples.gaussian(2))
    assert sampler.tuning.strategy == "unimodal"


@pytest.mark.parametrize("rng", [0, 1])
def test_auto_looks_for_no_warp_when_told_not_to(monkeypatch, rng):
    def refuse(*args):
        raise AssertionError("the automatic mode looked for a warp")

    searches = ("_find_exponential_warp", "_detect_laplace_block", "_laplace_block_from_draws")
    for search in searches:
        monkeypatch.setattr(_strategies, search, refuse)
    sampler = auto_sampler(examples.banana(), rng=rng, kernel=Auto(detect_warps=False))
    # The banana is near the limit of the fit of the Gaussian at its mode, so the warm-up
    # follows with some draws and on some platforms.
    assert sampler.tuning.strategy in ("unimodal", "pilot")
    kernels = [sampler.kernel, *getattr(sampler.kernel, "kernels", ())]
    assert not any(isinstance(kernel, Pullback) for kernel in kernels)


def test_auto_uses_a_random_walk_from_the_given_start_without_a_gradient():
    example = examples.gaussian(2)
    sampler = CoupledSampler(example.log_prob, example.initial, rng=0)
    sampler.tune()
    assert sampler.tuning.strategy == "random_walk"
    assert isinstance(sampler.kernel, RandomWalk)
    assert sampler.initial is example.initial
    assert sampler.tuning.initial is None


def exponential_density(x):
    return np.where(np.all(x > 0, axis=-1), -np.sum(x, axis=-1), -np.inf)


def exponential_gradient(x):
    return -np.ones_like(x)


def test_auto_notes_that_it_finds_no_mode_and_fits_mala_from_a_warm_up():
    # The maximum of the exponential density is on the edge of its support, where no
    # optimum has a positive-definite Hessian.
    sampler = CoupledSampler(
        exponential_density,
        Uniform([0.1, 0.1], [2.0, 2.0]),
        grad=exponential_gradient,
        vectorize=True,
        rng=0,
    )
    sampler.tune()  # a warning fails the test
    assert sampler.tuning.strategy == "pilot"
    assert any(note.startswith("the search found no mode: ") for note in sampler.tuning.notes)
    # Trajectories that end at the edge are rejected, so no short ones can be tuned.
    assert any(
        note.startswith("no warp is used, and Hamiltonian trajectories could not be tuned")
        for note in sampler.tuning.notes
    )
    # It is given up early: all 1,000 tuning steps took 384,000 gradients with the rest.
    assert sampler.target.n_grad < 300_000
    assert [type(k) for k in sampler.kernel.kernels] == [MALA, Independence]
    assert isinstance(sampler.tuning.initial, Empirical)


def test_auto_warns_and_falls_back_to_the_modes_when_a_warp_cannot_be_used(monkeypatch):
    # A detected warp that sends the starts beyond the float64 range cannot be used.
    warp = ExponentialScaleWarp(0, [0.0, 1.5])
    monkeypatch.setattr(_strategies, "_find_exponential_warp", lambda *args: (warp, True))
    no_laplace_block(monkeypatch)
    monkeypatch.setattr(_strategies, "GOOD_FIT", 2.0)  # so that a warp is looked for
    with pytest.warns(InputWarning, match="not finite; it uses the unimodal strategy"):
        sampler = auto_sampler(examples.gaussian(2), init=Normal([-1000.0, 0.0], [1.0, 1.0]))
    assert sampler.tuning.strategy == "unimodal"


def test_auto_drops_a_funnels_neck_and_fits_mala_from_a_warm_up():
    # The neck of the funnel is a true local maximum of extreme curvature; without a warp the
    # automatic mode would center MALA there, whose chains move and never leave it: a run of
    # 100 replicates gave x_0 a mean of -5.6 +- 0.2 in place of 0.
    # Without a warp MALA does poorly on a funnel. Rounding decides which warnings that gives,
    # and in about 1 run of 60 whether it can be fitted.
    example = examples.funnel(4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", InputWarning)
        with pytest.warns(ConvergenceWarning, match="without a warp: dropped 1 .* funnel's neck"):
            sampler = auto_sampler(example, kernel=Auto(detect_warps=False))
    assert sampler.tuning.strategy in ("pilot", "random_walk")
    assert sampler.kernel.needs_grad == (sampler.tuning.strategy == "pilot")


def test_auto_leaves_a_mode_of_near_zero_curvature_for_a_warm_up(monkeypatch):
    # At the mode of exp(-|x|^4) the Laplace covariance is about 1e10 times the target's
    # variance; its fitted start gave a mean of 1739 +- 1900 where the true one is 0.
    # The second coordinate has another unit.
    no_laplace_block(monkeypatch)
    units = np.array([1.0, 1e-3])
    sampler = CoupledSampler(
        lambda x: -np.sum((x / units) ** 4, axis=-1),
        Normal([0.0, 0.0], units**2),
        grad=lambda x: -4 * x**3 / units**4,
        vectorize=True,
        rng=0,
    )
    sampler.tune()
    assert sampler.tuning.strategy == "pilot"
    assert "the Gaussian at the mode is not the target's shape" in sampler.tuning.notes


@pytest.mark.parametrize(
    ("sds", "width"),
    [
        ([1.0, 1.0, 1e4], 2.0),
        ([1e-4, 1e-4, 1.0], 2.0),
        ([1.0, 1.0], 1e-4),
        ([1.0, 1.0], 0.0),
        ([1.0, 1.0, 1e-4], [1.0, 1.0, 1e4]),  # the curvature of a funnel's neck
    ],
)
def test_auto_keeps_the_mode_of_a_gaussian_whatever_its_units_or_the_width_of_its_start(
    sds, width
):
    # It dropped the correct mode, as one of near-zero curvature, where the coordinates'
    # units differ or the start is a tight ball, or a point, for which it divided by 0.
    sds = np.array(sds)
    points = np.array(width) * sds * np.random.default_rng(0).standard_normal((32, len(sds)))
    sampler = CoupledSampler(
        lambda x: -0.5 * np.sum((x / sds) ** 2, axis=-1),
        points[:1] if width == 0 else points,
        grad=lambda x: -x / sds**2,
        vectorize=True,
        rng=0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sampler.tune()
    assert sampler.tuning.strategy == "unimodal"
    np.testing.assert_allclose(sampler.tuning.cov, np.diag(sds**2), rtol=1e-6, atol=0)


def test_auto_raises_an_error_in_tuning_the_warped_kernel(monkeypatch):
    # A NaN log-density raises with the offending point, whatever the kernel.
    def nan(*args, **kwargs):
        raise ValueError("log_prob returned nan at x = [839.9]")

    no_block(monkeypatch)
    no_laplace_block(monkeypatch)
    monkeypatch.setattr(_strategies.Pullback, "tune", nan)
    with pytest.raises(ValueError, match="returned nan"):
        auto_sampler(examples.funnel(4))


def test_an_automatic_run_whose_pilot_pairs_cannot_meet_raises(monkeypatch):
    # Auto has no pilot of its own: the pipeline's raises.
    monkeypatch.setattr(
        sampler_module, "PILOT_SETTINGS", Settings(0, 0, 1, max_iter=2, store=False)
    )
    example = examples.gaussian(2)
    with pytest.raises(ValueError, match="never met within their cap"):
        sample(example.log_prob, example.initial, 10, grad=example.grad, rng=0)


def test_the_automatic_default_estimate_covers_the_mean_of_an_exponential():
    # Exp(1) declared positive; |z| < 4 fails with probability 6e-5.
    result = sample(
        lambda x: np.where(x[..., 0] > 0, -x[..., 0], -np.inf),
        Uniform([0.1], [3.0]),
        400,
        grad=lambda x: -np.ones_like(x),
        lower=0.0,
        vectorize=True,
        rng=0,
    )
    estimate = result.mean()
    assert abs(estimate.value[0] - 1.0) < 4 * estimate.standard_error[0]


def test_auto_chooses_the_same_kernel_and_start_from_the_same_seed():
    first, second = (auto_sampler(examples.banana(), rng=7) for _ in range(2))
    assert repr(first.kernel) == repr(second.kernel)
    np.testing.assert_array_equal(first.initial.points, second.initial.points)
    assert repr(first.kernel) != repr(auto_sampler(examples.banana(), rng=8).kernel)


def test_resume_chooses_again_and_continues_a_loaded_run():
    # Point by point, so that the resumed replicates are bitwise those of one run.
    example = examples.gaussian(2)

    def run(n, result=None):
        sampler = CoupledSampler(example.log_prob, example.initial, grad=example.grad, rng=3)
        if result is not None:
            sampler.resume(result)
        return sampler, sampler.run(n)

    _, whole = run(15)
    _, first = run(10)
    buffer = io.BytesIO()
    first.save(buffer)
    buffer.seek(0)
    sampler, more = run(5, Result.load(buffer))
    assert repr(sampler.kernel) == repr(first.kernel)
    assert repr(sampler.initial) == repr(first.initial)
    np.testing.assert_array_equal(more.measure.atoms, whole.measure.atoms)


def test_resume_warns_when_auto_chooses_another_kernel():
    example = examples.gaussian(2)
    first = sample(example.log_prob, example.initial, 5, grad=example.grad, rng=3)
    sampler = CoupledSampler(
        # The same target but for rounding, as on another type of CPU.
        lambda x: example.log_prob(x) * (1 + 1e-9),
        example.initial,
        grad=lambda x: example.grad(x) * (1 + 1e-9),
    )
    with pytest.warns(InputWarning, match="the sampler's kernel differs from that of the result"):
        sampler.resume(first)


def test_resume_raises_when_auto_chooses_another_kind_of_kernel():
    example = examples.gaussian(2)
    first = sample(example.log_prob, example.initial, 20, grad=example.grad, kernel="mala", rng=0)
    sampler = CoupledSampler(example.log_prob, example.initial, grad=example.grad)
    with pytest.raises(
        ValueError, match=r"was run with MALA.*but the automatic mode chose Mixture"
    ):
        sampler.resume(first)


def test_resume_with_an_automatic_kernel_warns_when_the_start_is_not_the_fitted_one():
    example = examples.gaussian(2)
    first = sample(example.log_prob, example.initial, 5, grad=example.grad, rng=3)
    sampler = CoupledSampler(
        example.log_prob, example.initial, grad=example.grad, kernel=first.kernel
    )
    with pytest.warns(InputWarning, match="the sampler's kernel differs"):
        sampler.resume(first)


def gamma_density(x):
    return np.where(x[..., 0] > 0, 3 * np.log(np.maximum(x[..., 0], 1e-300)) - x[..., 0], -np.inf)


def gamma_gradient(x):
    return 3 / np.maximum(x, 1e-300) - 1


def test_auto_with_bounds_chooses_on_the_unbounded_scale():
    sampler = CoupledSampler(
        gamma_density,
        Uniform([0.1], [10.0]),
        grad=gamma_gradient,
        kernel=Auto([[3.0]]),
        lower=0.0,
        vectorize=True,
        rng=0,
    )
    warp = sampler.kernel.warp
    chosen = sampler.kernel.kernel
    assert isinstance(warp, BoxWarp)
    np.testing.assert_allclose(warp.u_to_x(chosen.modes), [[3.0]])
    sampler.tune()
    assert sampler.tuning.strategy == "unimodal"
    assert isinstance(sampler.kernel.warp, BoxWarp)
    rng = np.random.default_rng(0)
    draws = np.array([sampler.initial.rvs(random_state=rng) for _ in range(100)])
    assert np.all(draws > 0)


def scale_model(d):
    # The normal means model of the benchmarks with the scale tau of its effects in place of
    # log tau: a density that is -inf at tau <= 0 and a funnel's in tau.
    case = testsuite.load("normal_means", d=d)

    def to_log(x):
        return np.column_stack([x[:, 0], np.log(np.where(x[:, 1] > 0, x[:, 1], 1.0)), x[:, 2:]])

    def log_prob(x):
        y = to_log(x)
        return np.where(x[:, 1] > 0, case.log_prob(y) - y[:, 1], -np.inf)

    def grad(x):
        out = case.grad(to_log(x))
        out[:, 1] = (out[:, 1] - 1) / x[:, 1]
        return out

    def initial(rng):
        x = case.starts["matched"].rvs(random_state=rng)
        x[1] = np.exp(x[1])
        return x

    return case, log_prob, grad, initial


def test_auto_finds_a_warp_on_the_unbounded_scale_of_bounds():
    # With lower=0 on the scale of a hierarchical model the automatic mode looked for no
    # warp, found no mode and fell back to a random walk, whose intervals missed the small
    # scales in every run.
    case, log_prob, grad, initial = scale_model(6)
    lower = np.array([-np.inf, 0.0, *4 * [-np.inf]])
    options = {"grad": grad, "lower": lower, "vectorize": True}
    result = sample(log_prob, initial, 100, rng=0, **options)
    assert result.tuning.strategy == "warped_block"
    # One Pullback, whose scale the control variates take.
    warp = result.kernel.warp
    assert isinstance(result.kernel.kernel, Mixture)
    assert (type(warp.outer), type(warp.inner)) == (BoxWarp, GaussianBlockWarp)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        adjusted = result.mean(control_variates=True)
    assert np.all(adjusted.standard_error < result.mean(control_variates=False).standard_error)
    # The reference holds the means of log tau and of the first effect.
    estimate = result.estimate(lambda x: np.column_stack([np.log(x[:, 1]), x[:, 2]]))
    exact = case.mean[1:3]
    assert np.max(np.abs(estimate.value - exact) / estimate.standard_error) < 4
    # The result's kernel is not wrapped again.
    again = CoupledSampler(log_prob, result.initial, kernel=result.kernel, rng=0, **options)
    assert again.kernel is result.kernel


def test_auto_modes_outside_the_bounds_raise():
    with pytest.raises(ValueError, match="the modes of Auto must lie inside the bounds"):
        CoupledSampler(
            gamma_density,
            Uniform([0.1], [10.0]),
            grad=gamma_gradient,
            kernel=Auto([[-1.0]]),
            lower=0.0,
        )


def test_the_default_kernel_is_the_automatic_mode_and_rwmh_a_random_walk():
    example = examples.gaussian(2)
    default = CoupledSampler(example.log_prob, example.initial, grad=example.grad, rng=0)
    default.tune()
    assert default.tuning.strategy == "unimodal"
    assert default.initial is not example.initial
    result = sample(example.log_prob, example.initial, 2, grad=example.grad, rng=0)
    assert result.tuning.strategy == "unimodal"
    walk = CoupledSampler(
        example.log_prob, example.initial, grad=example.grad, kernel="rwmh", rng=0
    )
    walk.tune()
    assert isinstance(walk.kernel, RandomWalk)
    assert walk.initial is example.initial
    assert walk.tuning.strategy is None


def test_summary_shows_the_automatic_strategy_and_notes():
    example = examples.gaussian(2)
    result = sample(example.log_prob, example.initial, 20, grad=example.grad, rng=0)
    lines = result.summary()._footer_lines()
    assert "auto: the unimodal strategy" in lines
    assert any(line.startswith("auto: choosing and tuning cost") for line in lines)


@pytest.mark.parametrize(
    ("arguments", "error", "message"),
    [
        ({"modes": [1.0, 2.0]}, ValueError, r"modes must have shape \(k, d\)"),
        ({"modes": [[np.nan]]}, ValueError, "modes must be finite, but row 0"),
        ({"modes": "a"}, TypeError, "modes must be real numbers"),
        ({"max_modes": 0}, ValueError, "max_modes must be at least 1"),
        ({"detect_warps": "yes"}, TypeError, "detect_warps must be True or False"),
    ],
)
def test_auto_validates_its_arguments(arguments, error, message):
    with pytest.raises(error, match=message):
        Auto(**arguments)


def test_auto_modes_need_the_gradient_and_the_dimension():
    example = examples.gaussian(2)
    with pytest.raises(ValueError, match="fits a covariance at each mode from the gradient"):
        CoupledSampler(example.log_prob, example.initial, kernel=Auto([[0.0, 0.0]]))
    with pytest.raises(ValueError, match="the kernel works in 3 dimensions"):
        CoupledSampler(
            example.log_prob, example.initial, grad=example.grad, kernel=Auto([[0.0] * 3])
        )
    with pytest.raises(ValueError, match="the kernel works in 3 dimensions"):
        Auto([[0.0] * 3]).tune(
            Target(example.log_prob, grad=example.grad, vectorize=True), example.initial, 0
        )


def test_auto_cannot_step_or_share_a_mixtures_pilot():
    example = examples.gaussian(2)
    sampler = CoupledSampler(
        example.log_prob,
        example.initial,
        grad=example.grad,
        kernel=Mixture([Auto(), RandomWalk()], [0.5, 0.5]),
    )
    with pytest.raises(ValueError, match="cannot be tuned on a shared pilot"):
        sampler.tune()
    with pytest.raises(ValueError, match="Auto chooses a kernel when tuned"):
        Auto().step(sampler.target, None, None)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("name", "make", "init", "kernel"),
    [
        ("unimodal", lambda: examples.gaussian(4), None, "auto"),
        ("multimodal", examples.mixture, Normal([10.0], [[1.0]]), Auto([[-4.0], [4.0]])),
        ("warped_shear", examples.banana, None, "auto"),
        ("warped_block", lambda: examples.funnel(4), None, "auto"),
        ("warped_laplace", lambda: examples.funnel(4), None, "auto"),
        ("warped_exponential", lambda: examples.funnel(4), None, "auto"),
    ],
)
def test_automatic_estimates_are_unbiased(name, make, init, kernel, monkeypatch):
    # The mean of the first coordinate, whose exact value the example gives; seeded z-scores
    # under the test plan's tolerance rule, the choice made again for each run.
    if name in ("warped_laplace", "warped_exponential"):
        no_block(monkeypatch)
    if name in ("warped_exponential", "warped_shear"):
        no_laplace_block(monkeypatch)
    example = make()

    def z_scores(n, rng):
        seeds = rng.integers(2**32, size=4)
        z = []
        for seed in seeds:
            result = sample(
                example.log_prob,
                example.initial if init is None else init,
                n,
                grad=example.grad,
                kernel=kernel,
                vectorize=True,
                rng=int(seed),
            )
            assert result.tuning.strategy == name
            # The plain estimator, the planner's; the control variates have tests of their
            # own.
            estimate = result.mean(control_variates=False)
            z.append((estimate.value[0] - example.mean[0]) / estimate.standard_error[0])
        return np.array(z)

    # The run's own diagnostics may warn of heavy tails; the automatic mode must not fall back.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert_z_scores(z_scores, 400, 21)
    assert not [w for w in caught if issubclass(w.category, InputWarning)]


@pytest.mark.slow
def test_automatic_estimates_on_a_hierarchical_model_are_unbiased():
    # The block warp on a model whose effects are Gaussian given log tau: the means of
    # log tau and of the first effect, exact by quadrature, under the tolerance rule.
    case = testsuite.load("normal_means", d=10)

    def z_scores(n, rng):
        z = []
        for seed in rng.integers(2**32, size=4):
            result = sample(
                case.log_prob,
                case.starts["matched"],
                n,
                grad=case.grad,
                vectorize=True,
                rng=int(seed),
            )
            assert result.tuning.strategy == "warped_block"
            estimate = result.mean(control_variates=False)
            z.extend((estimate.value[1:3] - case.mean[1:3]) / estimate.standard_error[1:3])
        return np.array(z)

    assert_z_scores(z_scores, 200, 22)


@pytest.mark.slow
def test_auto_with_the_two_modes_given_covers_the_ten_dimensional_mixture():
    # The acceptance of the ruling on missed modes: with both modes given, the plan is
    # multimodal on every one of 20 planning seeds, and its estimates of the first mean
    # and the left probability cover.
    case = testsuite.load("mixture_narrow", d=10)
    modes = np.zeros((2, 10))
    modes[:, 0] = [-6.0, 6.0]
    exact = [
        (lambda x: x[:, 0], case.mean[0]),
        (lambda x: (x[:, 0] < 0).astype(float), case.reference["probabilities"].value[0]),
    ]
    covered = []
    for seed in range(20):
        sampler = CoupledSampler(
            case.log_prob,
            case.starts["matched"],
            grad=case.grad,
            kernel=Auto(modes),
            vectorize=True,
            rng=seed,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = sampler.run(100)
        assert not [w for w in caught if issubclass(w.category, InputWarning)]
        assert result.tuning.strategy == "multimodal"
        for function, mean in exact:
            # The plain estimator, the planner's, as in test_planned_estimates_are_unbiased.
            estimate = result.estimate(function, control_variates=False)
            low, high = estimate.interval
            covered.append(bool(low <= mean <= high))
    # 40 intervals at 95%, two from each run: fewer than 33 covering has probability
    # 7e-4 if they are independent, and 0.016 if each run's two cover together.
    assert sum(covered) >= 33, sum(covered)


def _stuck_choice(log_prob, stuck):
    # 32 chains of which those of index below stuck sat, each chain i at x = i.
    states = np.tile(np.arange(32.0)[:, None], (20, 1, 1))
    states[:, stuck:] += 1e-3 * np.arange(20)[:, None, None]
    choice = _strategies._Choice(Target(log_prob, vectorize=True), None, None)
    return choice, states, np.arange(32) < stuck


def test_chains_stuck_below_the_density_of_the_others_are_left_out_with_a_note_alone():
    choice, states, stuck = _stuck_choice(lambda x: x[:, 0], 3)
    start = choice.start(states, stuck)
    assert len(start.points) == 29 * 20
    assert start.points.min() >= 3
    assert "3 of the 32 warmup chains" in choice.notes[0]


def test_chains_stuck_as_high_as_the_others_warn():
    choice, states, stuck = _stuck_choice(lambda x: -x[:, 0], 3)
    with pytest.warns(
        ConvergenceWarning, match="3 of the 32 .* last 19 steps, and .* leaves them"
    ):
        start = choice.start(states, stuck)
    assert len(start.points) == 29 * 20


def test_a_start_of_which_every_chain_is_stuck_warns_and_keeps_them():
    choice, states, stuck = _stuck_choice(lambda x: x[:, 0], 32)
    with pytest.warns(ConvergenceWarning, match="32 of the 32 .* the kernel does not fit"):
        start = choice.start(states, stuck)
    assert len(start.points) == 32 * 20


def test_a_step_size_that_collapses_on_a_laplace_fit_hands_it_to_a_warm_up(monkeypatch):
    # A warning, which fails the test, would blame a MALA that the kernel after the warm-up
    # then replaces. Here every step size counts as collapsed.
    monkeypatch.setattr(tuning, "COLLAPSED", 1e6)
    sampler = auto_sampler(examples.gaussian(2), kernel=Auto(detect_warps=False))
    assert sampler.tuning.strategy == "pilot"
    assert "the Gaussian at the mode is not the target's shape" in sampler.tuning.notes
    assert sampler.tuning.initial_width is None
    assert sampler.tuning.rhat is not None


def test_the_multimodal_start_leaves_out_the_chains_that_stick(monkeypatch):
    warmup = _strategies._Choice.warmup

    def two_stuck(self, tuned, x):
        states, stuck = warmup(self, tuned, x)
        return states, stuck | (np.arange(len(x)) < 2)

    monkeypatch.setattr(_strategies._Choice, "warmup", two_stuck)
    with pytest.warns(ConvergenceWarning, match="2 of the 32 warmup chains"):
        sampler = auto_sampler(
            examples.mixture(), init=Normal([10.0], [[1.0]]), kernel=Auto(modes=[[-4.0]])
        )
    assert sampler.tuning.strategy == "multimodal"
    assert len(sampler.initial.points) == 30 * 20


@pytest.mark.parametrize("outside", [-np.inf, -1e10])
def test_a_finite_penalty_outside_the_support_does_not_send_the_pilot_there(outside):
    # The Laplace start reaches past x = 0. Draws at a penalty of -1e10 were kept, and a pilot
    # from them wandered over the flat region until it diverged.
    def log_prob(x):
        inside = 2 * np.log(np.where(x > 0, x, 1.0)) - x
        return np.where((x > 0).all(axis=1), inside.sum(axis=1), outside)

    sampler = CoupledSampler(
        log_prob,
        lambda rng: rng.gamma(3, 1, 5),
        grad=lambda x: 2 / x - 1,
        vectorize=True,
        rng=0,
    )
    sampler.tune()
    assert np.isfinite(sampler.meeting_times(40, max_iter=2000)).all()
    assert (sampler.initial.rvs(random_state=np.random.default_rng(0)) > 0).all()


def test_a_narrow_curved_ridge_keeps_the_draws_of_its_laplace_start():
    # Far from the ridge the log-density falls by millions, as its gradient there says: these
    # draws show that the Laplace fit is wrong, which a start moved to the mode would hide.
    def log_prob(x):
        return -0.5 * x[:, 0] ** 2 - 0.5e6 * (x[:, 1] - np.exp(x[:, 0])) ** 2

    def grad(x):
        off = 1e6 * (x[:, 1] - np.exp(x[:, 0]))
        return np.column_stack([-x[:, 0] + off * np.exp(x[:, 0]), -off])

    target = Target(log_prob, grad, vectorize=True)
    mode, points = np.array([0.0, 1.0]), np.array([[2.0, 1.0], [-3.0, 1.0], [0.0, 1.0]])
    assert log_prob(points)[0] < -1e6
    assert not outside_support(target, points, mode).any()
