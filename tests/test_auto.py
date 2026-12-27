import io
import warnings

import numpy as np
import pytest
from scipy import special

from benchmarks import hierarchical, targets
from references import assert_z_scores
from telescopic import CoupledSampler, Result, auto, examples, sample
from telescopic import sampler as sampler_module
from telescopic._random import TUNING, replicate_generator, root_seed
from telescopic.auto import Auto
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
from telescopic.target import Target
from telescopic.warnings import ConvergenceWarning, InputWarning
from telescopic.warps import (
    BoxWarp,
    ExponentialScaleWarp,
    GaussianBlockWarp,
    PolynomialShearWarp,
    Pullback,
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
    # Up to 4 dimensions, MALA with the Laplace covariance and a t_4 proposal at the mode.
    mala, independence = sampler.kernel.kernels
    np.testing.assert_allclose(mala.cov, example.cov, rtol=1e-6)
    assert isinstance(independence.proposal, MultivariateT)
    np.testing.assert_allclose(sampler.kernel.weights, [0.9, 0.1])
    # The start is a Gaussian at 1.3 times the Laplace fit, and replaces the given one.
    assert isinstance(sampler.initial, Normal)
    assert sampler.tuning.initial is sampler.initial
    np.testing.assert_allclose(sampler.initial.mean, 0, atol=1e-6)
    np.testing.assert_allclose(sampler.initial.cov, 1.3 * example.cov, rtol=1e-6)


def test_auto_gives_the_independence_kernel_less_weight_above_4_dimensions():
    sampler = auto_sampler(examples.gaussian(5))
    np.testing.assert_allclose(sampler.kernel.weights, [0.95, 0.05])
    np.testing.assert_allclose(
        sampler.kernel.kernels[1].proposal.cov, 1.4 * sampler.kernel.kernels[0].cov
    )


def test_auto_uses_mala_alone_above_8_dimensions():
    sampler = auto_sampler(examples.gaussian(9))
    assert sampler.tuning.strategy == "unimodal"
    assert isinstance(sampler.kernel, MALA)


@pytest.mark.parametrize("strategy", ["unimodal", "multimodal"])
def test_the_laplace_strategies_tune_the_step_size_without_pilot_chains(monkeypatch, strategy):
    def no_pilot(*args, **kwargs):
        raise AssertionError("the adaptive Metropolis pilot ran")

    calls = []

    def recorded(kernel_at, target, starts, rng, target_acceptance, step_size):
        result = dual_averaging(kernel_at, target, starts, rng, target_acceptance, step_size)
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


def test_the_laplace_strategies_tune_from_inside_a_support_their_start_leaves():
    # The start N(2, 2.6 I) puts 3 of the 4 tuning starts outside the support at this
    # seed, where dual averaging drove the step size to about 1e-80.
    d = 10
    sampler = CoupledSampler(
        gamma_product_density,
        Normal(np.full(d, 3.0), np.eye(d)),
        grad=gamma_product_gradient,
        vectorize=True,
        rng=0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)  # find_modes at the boundary
        sampler.tune()
    assert sampler.tuning.strategy == "unimodal"
    assert sampler.kernel.step_size > 0.1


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


def test_auto_misses_a_mode_whose_basin_holds_no_start_and_says_so():
    sampler = auto_sampler(examples.mixture(), init=Normal([10.0], [[1.0]]))
    assert sampler.tuning.strategy == "unimodal"
    assert any("missed, often without a warning" in note for note in sampler.tuning.notes)


def test_auto_merges_a_given_mode_with_the_one_the_search_finds():
    sampler = auto_sampler(examples.mixture(), init=Normal([10.0], [[1.0]]), kernel=Auto([[4.01]]))
    assert sampler.tuning.strategy == "unimodal"
    assert "1 mode: 1 given and 0 found" in sampler.tuning.notes[0]


def test_auto_finds_the_shear_of_the_banana():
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


def test_auto_warns_after_a_run_that_misses_the_block_drivers_fitted_marginal():
    # #274's target: a scale prior of tau^-0.9 puts 8% of log tau where the block warp is
    # refused, and the random walk it falls back to never reaches the fitted grid's lower
    # quartile, whose estimate is 0 in every replicate.
    case = hierarchical.normal_means(10)

    def grad(x):
        g = case.grad(x)
        g[..., 1] -= 0.9
        return g

    sampler = CoupledSampler(
        lambda x: case.log_prob(x) - 0.9 * x[..., 1],
        case.matched,
        grad=grad,
        vectorize=True,
        rng=0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InputWarning)
        warnings.filterwarnings("ignore", "find_modes|no Gaussian block warp", ConvergenceWarning)
        with pytest.warns(ConvergenceWarning, match="reference marginal of coordinate 1"):
            sampler.run(50)
    assert sampler.tuning.strategy == "random_walk"


def test_auto_reports_no_reference_marginal_through_a_pullback():
    # A Pullback tunes Auto in u, whose driver's quantiles there, near 48 for v ~ N(0, 9)
    # under a lower bound of -50, are not those of x: checked in x, every run warned.
    funnel = examples.funnel(4)
    warp = BoxWarp(lower=[-50.0, -np.inf, -np.inf, -np.inf])
    sampler = CoupledSampler(
        funnel.log_prob,
        funnel.initial,
        grad=funnel.grad,
        kernel=Pullback(Auto(), warp),
        vectorize=True,
        rng=0,
    )
    sampler.tune()
    assert sampler.tuning.strategy == "warped_block"
    assert sampler.tuning.marginal is None


def test_auto_starts_the_block_warp_without_a_laplace_fit(monkeypatch):
    # The driver's spline is only C1, so a Laplace fit of the pullback at u = 0 can fail
    # (#274); the block warp starts from covariance I instead and never asks for one.
    def refuse(*args):
        raise ValueError("refused")

    monkeypatch.setattr(auto, "laplace_covariance", refuse)
    assert auto_sampler(examples.funnel(4)).tuning.strategy == "warped_block"


def test_auto_notes_why_it_finds_no_gaussian_block_warp():
    sampler = auto_sampler(examples.banana())
    assert sampler.tuning.notes[0].startswith("no Gaussian block warp: ")


def test_auto_finds_the_exponential_warp_of_the_funnel_without_a_block(monkeypatch):
    no_block(monkeypatch)
    sampler = auto_sampler(examples.funnel(4))
    assert sampler.tuning.strategy == "warped_exponential"
    assert isinstance(sampler.kernel.warp, ExponentialScaleWarp)
    assert sampler.kernel.warp.driver == 0
    assert isinstance(sampler.initial, Empirical)
    assert sampler.tuning.notes[0] == "no Gaussian block warp: switched off"


def test_auto_looks_for_no_warp_when_told_not_to():
    sampler = auto_sampler(examples.banana(), kernel=Auto(detect_warps=False))
    assert sampler.tuning.strategy == "unimodal"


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


def test_auto_warns_and_falls_back_to_a_random_walk_when_it_finds_no_mode():
    # The maximum of the exponential density is on the edge of its support, where no
    # optimum has a positive-definite Hessian.
    sampler = CoupledSampler(
        exponential_density,
        Uniform([0.1, 0.1], [2.0, 2.0]),
        grad=exponential_gradient,
        vectorize=True,
        rng=0,
    )
    with (
        pytest.warns(InputWarning, match="found no mode .*; it uses the random_walk strategy"),
        pytest.warns(ConvergenceWarning, match="not a mode"),
    ):
        sampler.tune()
    assert sampler.tuning.strategy == "random_walk"
    assert isinstance(sampler.kernel, RandomWalk)
    assert sampler.tuning.initial is None


def test_auto_warns_and_falls_back_to_the_modes_when_a_warp_cannot_be_used(monkeypatch):
    # A detected warp that sends the starts beyond the float64 range cannot be used.
    monkeypatch.setattr(
        auto,
        "detect_exponential_warp",
        lambda target, points: ExponentialScaleWarp(0, [0.0, 1.5]),
    )
    with pytest.warns(InputWarning, match="not finite; it uses the unimodal strategy"):
        sampler = auto_sampler(examples.gaussian(2), init=Normal([-1000.0, 0.0], [1.0, 1.0]))
    assert sampler.tuning.strategy == "unimodal"


def test_auto_drops_a_funnels_neck_and_falls_back_to_a_random_walk():
    # The neck of the funnel is a true local maximum of extreme curvature; without the
    # exponential warp the automatic mode would center MALA there.
    example = examples.funnel(4)
    with pytest.warns(InputWarning, match="a funnel's neck; it uses the random_walk strategy"):
        sampler = auto_sampler(example, kernel=Auto(detect_warps=False))
    assert isinstance(sampler.kernel, RandomWalk)


def test_auto_drops_a_mode_of_near_zero_curvature_and_falls_back_to_a_random_walk():
    # At the mode of exp(-|x|^4) the Laplace covariance is about 1e10 times the draws'
    # variance; its fitted start gave a mean of 1739 +- 1900 where the random walk gave 0.
    sampler = CoupledSampler(
        lambda x: -np.sum(x**4, axis=-1),
        Normal([0.0, 0.0], np.eye(2)),
        grad=lambda x: -4 * x**3,
        vectorize=True,
        rng=0,
    )
    with pytest.warns(InputWarning, match="dropped 1 found mode of near-zero curvature"):
        sampler.tune()
    assert sampler.tuning.strategy == "random_walk"


def test_auto_keeps_a_narrow_gaussian_mode_where_there_is_no_funnel():
    # A coordinate 1e4 times narrower than the start has the curvature of a funnel's
    # neck, but the gradient probes find no funnel.
    sds = np.array([1.0, 1.0, 1e-4])
    sampler = CoupledSampler(
        lambda x: -0.5 * np.sum((x / sds) ** 2, axis=-1),
        Normal(np.zeros(3), np.eye(3)),
        grad=lambda x: -x / sds**2,
        vectorize=True,
        rng=0,
    )
    sampler.tune()
    assert sampler.tuning.strategy == "unimodal"
    np.testing.assert_allclose(sampler.kernel.kernels[0].cov, np.diag(sds**2), rtol=1e-4)


def test_auto_raises_an_error_in_tuning_the_warped_kernel(monkeypatch):
    # A NaN log-density raises with the offending point, whatever the kernel.
    def nan(*args, **kwargs):
        raise ValueError("log_prob returned nan at x = [839.9]")

    monkeypatch.setattr(auto.Pullback, "tune", nan)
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


def test_auto_with_bounds_chooses_on_the_unbounded_scale_without_warps():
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
    assert (chosen.detect_warps, isinstance(warp, BoxWarp)) == (False, True)
    np.testing.assert_allclose(warp.u_to_x(chosen.modes), [[3.0]])
    sampler.tune()
    assert sampler.tuning.strategy == "unimodal"
    assert isinstance(sampler.kernel.warp, BoxWarp)
    rng = np.random.default_rng(0)
    draws = np.array([sampler.initial.rvs(random_state=rng) for _ in range(100)])
    assert np.all(draws > 0)


def test_bounds_turn_off_the_warps_of_auto_already_through_them():
    kernel = Pullback(Auto(), BoxWarp(np.array([0.0]), None))
    sampler = CoupledSampler(
        gamma_density, Uniform([0.1], [10.0]), grad=gamma_gradient, kernel=kernel, lower=0.0
    )
    assert sampler.kernel.kernel.detect_warps is False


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
        ("warped_exponential", lambda: examples.funnel(4), None, "auto"),
    ],
)
def test_automatic_estimates_are_unbiased(name, make, init, kernel, monkeypatch):
    # The mean of the first coordinate, whose exact value the example gives; seeded z-scores
    # under the test plan's tolerance rule, the choice made again for each run.
    if name == "warped_exponential":
        no_block(monkeypatch)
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
    case = hierarchical.normal_means(10)

    def z_scores(n, rng):
        z = []
        for seed in rng.integers(2**32, size=4):
            result = sample(
                case.log_prob, case.matched, n, grad=case.grad, vectorize=True, rng=int(seed)
            )
            assert result.tuning.strategy == "warped_block"
            estimate = result.mean(control_variates=False)
            exact = [estimand.mean for estimand in case.estimands]
            z.extend((estimate.value[1:3] - exact) / estimate.standard_error[1:3])
        return np.array(z)

    assert_z_scores(z_scores, 200, 22)


@pytest.mark.slow
def test_auto_with_the_two_modes_given_covers_the_ten_dimensional_mixture():
    # The acceptance of the ruling on missed modes: with both modes given, the plan is
    # multimodal on every one of 20 planning seeds, and its estimates of the first mean
    # and the left probability cover.
    case = targets.mixture(10)
    modes = np.zeros((2, 10))
    modes[:, 0] = [-6.0, 6.0]
    first, left = case.estimands
    covered = []
    for seed in range(20):
        sampler = CoupledSampler(
            case.log_prob,
            case.matched,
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
        for estimand in (first, left):
            # The plain estimator, the planner's, as in test_planned_estimates_are_unbiased.
            estimate = result.estimate(estimand.function, control_variates=False)
            low, high = estimate.interval
            covered.append(bool(low <= estimand.mean <= high))
    # 40 intervals at 95%, two from each run: fewer than 33 covering has probability
    # 7e-4 if they are independent, and 0.016 if each run's two cover together.
    assert sum(covered) >= 33, sum(covered)
