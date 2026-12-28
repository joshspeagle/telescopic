import pickle
from dataclasses import replace

import numpy as np
import pytest

from references import assert_z_scores
from telescopic import CoupledSampler, Result, Target, engine, sample
from telescopic.control_variates import (
    _adjusted,
    _cross_fit,
    _guarded_least_squares,
    _stein_terms,
    _stored_terms,
    control_variate_estimate,
)
from telescopic.kernels import MALA, Mixture, RandomWalk
from telescopic.results import _estimate
from telescopic.warnings import InputWarning
from telescopic.warps import Pullback, Warp


class LogWarp(Warp):
    # x = e^u in every coordinate, onto (0, inf)^d.
    def __init__(self, ndim):
        self._ndim = ndim

    @property
    def ndim(self):
        return self._ndim

    def u_to_x(self, u):
        return np.exp(np.asarray(u, dtype=float))

    def x_to_u(self, x):
        return np.log(np.asarray(x, dtype=float))

    def log_det_jacobian(self, u):
        return np.asarray(u, dtype=float).sum(axis=1)

    def grad_x_to_grad_u(self, x, grad_x):
        return np.asarray(x) * np.asarray(grad_x) + 1.0


def gamma_log_prob(x, a=1.5):
    with np.errstate(divide="ignore", invalid="ignore"):
        lp = np.sum((a - 1) * np.log(x) - x, axis=1)
    return np.where(np.all(x > 0, axis=1), lp, -np.inf)


def gamma_grad(x, a=1.5):
    return (a - 1) / x - 1.0


def gaussian_log_prob(x):
    return -0.5 * np.sum((x - 1.0) ** 2, axis=1)


def gaussian_grad(x):
    return -(x - 1.0)


def gaussian_run(n_replicates=40, rng=0, kernel=None):
    # Random-walk Metropolis by default, which keeps no gradients.
    result = sample(
        gaussian_log_prob,
        lambda g: g.normal(size=2),
        grad=gaussian_grad,
        kernel=RandomWalk() if kernel is None else kernel,
        n_replicates=n_replicates,
        vectorize=True,
        rng=rng,
    )
    return result, Target(gaussian_log_prob, gaussian_grad, vectorize=True)


def gamma_run(n_replicates=24, rng=0):
    result = sample(
        gamma_log_prob,
        lambda g: np.exp(g.normal(size=1)),
        grad=gamma_grad,
        kernel=Pullback(RandomWalk(), LogWarp(1)),
        n_replicates=n_replicates,
        vectorize=True,
        rng=rng,
    )
    return result, Target(gamma_log_prob, gamma_grad, vectorize=True)


def test_constant_fields_make_the_mean_exact_on_a_gaussian():
    # On N(1, I), x = 1 - G with G = grad log pi, a constant field's Stein term.
    result, target = gaussian_run()
    estimate = control_variate_estimate(result, lambda x: x, target)
    np.testing.assert_allclose(estimate.replicates, 1.0, atol=1e-9)


def test_linear_fields_make_the_second_moment_exact_on_a_gaussian():
    # On N(1, I), x^2 = 2 - G - L with L = x G + 1, a linear field's Stein term.
    result, target = gaussian_run()
    estimate = control_variate_estimate(result, lambda x: x**2, target, level=0.5)
    np.testing.assert_allclose(estimate.replicates, 2.0, atol=1e-8)
    assert estimate.level == 0.5


def test_control_variates_use_the_scale_of_a_pullback():
    # Under x = e^u, Gamma(a)'s score in u is G = a - e^u and L = u G + 1, so x = a - G
    # and x log x - a log x = 1 - L, exactly on the u scale and not on the x scale.
    result, target = gamma_run()
    for h, truth in [
        (lambda x: x[:, 0], 1.5),
        (lambda x: x[:, 0] * np.log(x[:, 0]) - 1.5 * np.log(x[:, 0]), 1.0),
    ]:
        estimate = control_variate_estimate(result, h, target)
        np.testing.assert_allclose(estimate.replicates, truth, atol=1e-8)


class ShiftWarp(LogWarp):
    # x = u + 1, onto R^d: not onto Gamma's support.
    def u_to_x(self, u):
        return np.asarray(u, dtype=float) + 1.0

    def x_to_u(self, x):
        return np.asarray(x, dtype=float) - 1.0

    def log_det_jacobian(self, u):
        return np.zeros(len(u))

    def grad_x_to_grad_u(self, x, grad_x):
        return np.asarray(grad_x, dtype=float)


@pytest.mark.parametrize(
    ("kernel", "message"),
    [
        (MALA(1.0, cov=[[1.5]]), "log-densities of -inf"),
        (Pullback(RandomWalk([[1.5]]), ShiftWarp(1)), "log-densities of -inf"),
    ],
)
def test_control_variates_fall_back_to_the_plain_estimate(kernel, message):
    # The kernels are given their parameters, since tuning amplifies the rounding of the
    # platform's BLAS into another run, in which one replicate can dominate (#287).
    result = sample(
        gamma_log_prob,
        lambda g: np.exp(g.normal(size=1)) + 1.0,
        grad=gamma_grad,
        kernel=kernel,
        n_replicates=16,
        vectorize=True,
        rng=1,
    )
    target = Target(gamma_log_prob, gamma_grad, vectorize=True)
    with pytest.warns(InputWarning, match=message):
        estimate = control_variate_estimate(result, lambda x: x**2, target)
    np.testing.assert_array_equal(
        estimate.replicates, result.estimate(lambda x: x**2, control_variates=False).replicates
    )


@pytest.mark.parametrize("grad", [lambda x: -(x**3), None])
def test_a_proposal_that_diverges_on_a_smooth_density_is_not_outside_its_support(grad):
    # exp(-x^4 / 4) at 100 is far below the starts, as a penalty is, but its gradient there
    # says so. Without a gradient nothing is compared.
    target = Target(lambda x: -(x[:, 0] ** 4) / 4, grad, vectorize=True)
    states = np.array([[-1.0], [0.5]])
    target._compare_with(states, target.log_prob(states))
    assert target.log_prob(np.array([[100.0]]))[0] < -1e6
    assert target.n_outside_support == 0


def test_a_start_far_out_in_a_heavy_tail_is_not_outside_the_support():
    # The likelihood of 200,000 Student-t_4 observations at 0 falls by more than its gradient
    # times the distance.
    n = 200_000
    target = Target(
        lambda x: -2.5 * n * np.log1p(x[:, 0] ** 2 / 4),
        lambda x: -5 * n * x / (4 + x**2),
        vectorize=True,
    )
    points = np.array([[0.0], [30.0]])
    target._compare_with(points, target.log_prob(points))
    assert target.log_prob(points)[1] < -1e6
    assert target.n_outside_support == 0


@pytest.mark.parametrize("kernel", [RandomWalk([[1.0]]), MALA(1.0, cov=[[1.0]])])
def test_a_finite_penalty_outside_the_support_counts_as_zero_density(kernel):
    # N(0, 1) above -3, whose gradient misses the edge: with -1e10 in place of -inf the
    # Stein terms fitted x exactly, and the interval had no width around a wrong value.
    results = []
    for outside in (-np.inf, -1e10, -1e30, -1e6):

        def log_prob(x, outside=outside):
            return np.where(x[:, 0] > -3, -(x[:, 0] ** 2) / 2, outside)

        both = {"log_prob_and_grad": lambda x, f=log_prob: (f(x), -x)}
        result = sample(
            log_prob,
            lambda g: g.uniform(-3, 3, size=1),
            **(both if outside == -1e30 else {"grad": lambda x: -x}),
            check_grad=False,
            kernel=kernel,
            n_replicates=100,
            vectorize=True,
            rng=2,
        )
        assert result.n_outside_support > 0
        results.append(result)
        with pytest.warns(InputWarning, match="or more than 100000 below those of its starts"):
            control_variate_estimate(
                result, lambda x: x, Target(gaussian_log_prob, lambda x: -x, vectorize=True)
            )
    for result in results[1:]:
        assert result.n_outside_support == results[0].n_outside_support
        np.testing.assert_array_equal(result.mean().replicates, results[0].mean().replicates)
    assert results[0].mean().standard_error[0] > 0


@pytest.mark.parametrize("vectorize", [True, False])
@pytest.mark.parametrize("outside", ["zero", "nan", "inf", "raises"])
def test_a_gradient_that_is_not_defined_outside_the_support_marks_a_penalty(outside, vectorize):
    def grad(x):
        if outside == "raises" and x.min() < -3:
            raise AssertionError("outside the support")
        return np.where(x > -3, -x, {"zero": 0.0, "inf": np.inf}.get(outside, np.nan))

    def log_prob(x):
        return np.where(x[..., 0] > -3, -(x[..., 0] ** 2) / 2, -1e10)

    target = Target(log_prob, grad, vectorize=vectorize)
    points = np.array([[-1.0], [-4.0], [2.0], [-9.0]])
    target._compare_with(points, target.log_prob(points))
    assert (target.n_outside_support, target.n_log_prob) == (0, 4)
    target.log_prob(points)
    assert (target.n_outside_support, target.n_log_prob, target.n_grad) == (2, 8, 0)


def test_control_variates_fall_back_with_too_few_replicates():
    # Of 9 replicates, three folds train on 7 and one on 6 = 2d + 2: the smallest decides.
    result, target = gaussian_run(n_replicates=9)
    with pytest.warns(InputWarning, match="a fold of the 9 replicates has at most 2d \\+ 2 = 6"):
        estimate = control_variate_estimate(result, lambda x: x, target)
    np.testing.assert_array_equal(
        estimate.replicates, result.estimate(lambda x: x, control_variates=False).replicates
    )


def test_cross_fit_fits_each_fold_on_the_others():
    rng = np.random.default_rng(3)
    z = rng.normal(size=(40, 2))
    values = z @ np.array([[1.0, 0.5], [-2.0, 1.0]]) + rng.normal(size=(40, 2))
    adjusted, _, unfitted = _cross_fit(z, values)
    assert unfitted == 0
    for fold in range(4):
        test = np.arange(40) % 4 == fold
        beta = _guarded_least_squares(z[~test], values[~test])[0]
        np.testing.assert_allclose(adjusted[test], values[test] - z[test] @ beta, atol=1e-12)


def test_cross_fit_leaves_folds_whose_stein_terms_do_not_average_to_zero():
    # A column of mean 3 standard deviations, 15 standard errors from 0 on 30 rows; with
    # no fold fitted, the pseudo-values of the jackknife are the values.
    rng = np.random.default_rng(5)
    z = rng.normal(size=(40, 2))
    z[:, 1] += 3.0
    values = z @ np.ones((2, 1))
    adjusted, pseudo, unfitted = _cross_fit(z, values)
    assert unfitted == 4
    np.testing.assert_array_equal(adjusted, values)
    np.testing.assert_array_equal(pseudo, values)


def test_cross_fit_fits_the_folds_of_valid_runs_with_many_stein_terms():
    # 100 terms of mean 0, as in 50 dimensions. A run leaves a fold unfitted with
    # probability at most 0.001; at that level for each term, 1 in 3 runs would.
    for seed in range(20):
        z = np.random.default_rng(seed).normal(size=(500, 100))
        assert _cross_fit(z, z[:, :1])[2] == 0


def test_cross_fit_gives_the_jackknife_of_refitting_without_each_replicate():
    # Strong fits, which the guard keeps with or without any one replicate: the closed
    # form must equal refitting each fold's least squares on the other folds, less i.
    rng = np.random.default_rng(7)
    z = rng.normal(size=(40, 3))
    values = z @ rng.normal(size=(3, 2)) + 0.5 * rng.normal(size=(40, 2))
    folds = np.arange(40) % 4

    def estimate(keep):
        adjusted = values[keep].copy()
        for fold in range(4):
            train, test = keep & (folds != fold), keep & (folds == fold)
            design = np.column_stack([np.ones(train.sum()), z[train]])
            beta = np.linalg.lstsq(design, values[train], rcond=None)[0][1:]
            adjusted[test[keep]] -= z[test] @ beta
        return adjusted.mean(axis=0)

    left_out = np.array([estimate(np.arange(40) != i) for i in range(40)])
    expected = np.sqrt(39 / 40 * np.sum((left_out - left_out.mean(axis=0)) ** 2, axis=0))
    adjusted, pseudo, unfitted = _cross_fit(z, values)
    assert unfitted == 0
    np.testing.assert_allclose(adjusted.mean(axis=0), estimate(np.ones(40, dtype=bool)))
    error = pseudo.std(axis=0, ddof=1) / np.sqrt(40)
    np.testing.assert_allclose(error, expected, rtol=1e-10)


def brute_force_loo(design, y):
    errors = []
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        coefficients, *_ = np.linalg.lstsq(design[keep], y[keep], rcond=None)
        errors.append(y[i] - design[i] @ coefficients)
    return np.mean(np.square(errors))


@pytest.mark.parametrize("q", [1, 4, 12])
def test_guarded_least_squares_keeps_the_fit_only_where_it_wins_leave_one_out(q):
    rng = np.random.default_rng(q)
    for _ in range(20):
        z, y = rng.normal(size=(20, q)), rng.normal(size=20)
        y += rng.uniform(0, 1) * z[:, 0]
        design = np.column_stack([np.ones(20), z])
        wins = brute_force_loo(design, y) < brute_force_loo(design[:, :1], y)
        coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
        expected = coefficients[1:] if wins else np.zeros(q)
        got = _guarded_least_squares(z, y[:, None])[0][:, 0]
        np.testing.assert_allclose(got, expected, atol=1e-10)


def test_guarded_least_squares_gives_zero_weights_at_a_leverage_of_one():
    rng = np.random.default_rng(6)
    z = rng.normal(size=(4, 3))
    weights, _, scaled = _guarded_least_squares(z, rng.normal(size=(4, 2)))
    np.testing.assert_array_equal(weights, 0.0)
    np.testing.assert_array_equal(scaled, 0.0)


def test_default_estimate_is_plain_below_forty_replicates_on_a_density_with_a_jump():
    # pi proportional to phi(x) (1 + 3 1{x > 0}) with the gradient of phi alone, right
    # everywhere but at the jump, where the Stein terms' mean is not 0. At R = 8 the fold
    # test had no power, and the default returned 0 with an interval of zero width,
    # against the truth 0.479.
    def log_prob(x):
        return -0.5 * x[:, 0] ** 2 + np.log1p(3.0 * (x[:, 0] > 0))

    result = sample(
        log_prob,
        lambda g: g.normal(0, 2, size=1),
        grad=lambda x: -x,
        kernel=MALA(),
        n_replicates=8,
        vectorize=True,
        rng=0,
    )
    plain = result.estimate(lambda x: x, control_variates=False)
    np.testing.assert_array_equal(result.estimate(lambda x: x).replicates, plain.replicates)
    assert plain.standard_error[0] > 0


def test_folds_trained_on_a_dominant_stein_replicate_are_left_unadjusted(monkeypatch):
    # Replicate 0, of fold 0, holds most of a Stein term's variance: the three folds it
    # trains stay plain, and fold 0, trained on the others, is adjusted.
    result, _ = gaussian_run(kernel=MALA())
    z = _stored_terms(result).copy()
    z[0, 0] = 1e3 * np.abs(z[:, 0]).max()
    monkeypatch.setattr("telescopic.control_variates._stored_terms", lambda _: z)

    def h(x):
        return x**2

    plain = result.estimate(h, control_variates=False).replicates
    adjusted = result.estimate(h).replicates
    fold = np.arange(len(plain)) % 4
    np.testing.assert_array_equal(adjusted[fold != 0], plain[fold != 0])
    assert not np.array_equal(adjusted[fold == 0], plain[fold == 0])


def test_control_variates_have_the_plain_error_where_no_weights_are_kept(monkeypatch):
    # With no weights kept the jackknife is the plain error exactly; computed another
    # way it came out 2e-15 above it for x^2 at R = 40.
    def no_fit(z, y):
        q = z.shape[1]
        return np.zeros((q, y.shape[1])), np.zeros((q, len(z))), np.zeros_like(y)

    monkeypatch.setattr("telescopic.control_variates._guarded_least_squares", no_fit)
    result, target = gaussian_run()
    estimate = control_variate_estimate(result, lambda x: x**2, target)
    np.testing.assert_array_equal(
        estimate.standard_error,
        result.estimate(lambda x: x**2, control_variates=False).standard_error,
    )


def test_a_result_of_a_lambda_target_pickles_without_its_target():
    result = sample(
        lambda x: -0.5 * np.sum((x - 1.0) ** 2, axis=1),
        np.random.default_rng(1).normal(size=(64, 2)),
        grad=lambda x: -(x - 1.0),
        kernel=RandomWalk(),
        n_replicates=40,
        vectorize=True,
        rng=0,
    )
    loaded = pickle.loads(pickle.dumps(result))
    assert loaded._target is None
    assert result._target is not None
    np.testing.assert_array_equal(
        loaded.estimate(lambda x: x).replicates, result.measure.per_replicate(lambda x: x)
    )


def test_control_variates_reject_another_target():
    result, _ = gaussian_run()
    other = Target(gamma_log_prob, gamma_grad, vectorize=True)
    with pytest.raises(ValueError, match="is it the run's target"):
        control_variate_estimate(result, lambda x: x, other)


def test_control_variates_reject_a_gradient_that_is_not_finite_at_an_atom():
    result, _ = gaussian_run()
    top = result.measure.atoms[:, 0].max()

    def grad(x):
        g = gaussian_grad(x)
        g[x[:, 0] == top] = np.nan
        return g

    target = Target(gaussian_log_prob, grad, vectorize=True)
    with pytest.raises(ValueError, match="not finite at an atom"):
        control_variate_estimate(result, lambda x: x, target)


def test_control_variates_reject_a_target_without_a_gradient():
    result, _ = gaussian_run()
    with pytest.raises(ValueError, match="target must have a gradient"):
        control_variate_estimate(result, lambda x: x, Target(gaussian_log_prob))


def test_control_variates_take_loaded_results_unless_they_lost_a_warp(tmp_path):
    result, target = gaussian_run()
    result.save(tmp_path / "plain.npz")
    loaded = control_variate_estimate(Result.load(tmp_path / "plain.npz"), lambda x: x**2, target)
    expected = control_variate_estimate(result, lambda x: x**2, target)
    np.testing.assert_array_equal(loaded.replicates, expected.replicates)
    result, target = gamma_run()
    result.save(tmp_path / "warped.npz")
    with pytest.raises(ValueError, match="lost its kernel's warp"):
        control_variate_estimate(Result.load(tmp_path / "warped.npz"), lambda x: x, target)


def sech_log_prob(x):
    # Density proportional to 1 / cosh(x_j - 1) in each coordinate, the hyperbolic secant
    # law, whose bounded score suits MALA.
    return -np.sum(np.logaddexp(x - 1.0, 1.0 - x), axis=1)


def sech_grad(x):
    return -np.tanh(x - 1.0)


def sech_run(n_replicates=40, rng=0):
    # Through x = u + 1, with MALA, which keeps its gradients.
    result = sample(
        sech_log_prob,
        lambda g: g.normal(size=2),
        grad=sech_grad,
        kernel=Pullback(MALA(), ShiftWarp(2)),
        n_replicates=n_replicates,
        vectorize=True,
        rng=rng,
    )
    return result, Target(sech_log_prob, sech_grad, vectorize=True)


def h_sech(x):
    # E (x - 1)^2 = pi^2 / 4 and P(x < 2) = 2 arctan(e) / pi = 0.7739 in each coordinate:
    # neither in the span of the Stein terms.
    return np.column_stack([(x - 1.0) ** 2, x < 2.0])


SECH_MEANS = np.array([np.pi**2 / 4] * 2 + [2 * np.arctan(np.e) / np.pi] * 2)


@pytest.mark.parametrize(
    "run", [lambda: gaussian_run(kernel=MALA()), sech_run], ids=["plain", "pullback"]
)
def test_the_kernels_stein_terms_equal_those_of_the_targets_gradients(run):
    result, target = run()
    np.testing.assert_allclose(_stored_terms(result), _stein_terms(result, target), atol=1e-12)


def test_kept_stein_terms_are_right_where_lanes_are_reused_and_pairs_are_censored():
    # 40 replicates on 8 lanes, so that each lane runs several, from a wide start with a
    # cap that censors some pairs, whose rows are nan and are skipped.
    target = Target(gaussian_log_prob, gaussian_grad, vectorize=True)
    replicates = engine.run(
        target,
        MALA(0.5, cov=np.eye(2)),
        lambda g: g.normal(0, 30, size=2),
        range(40),
        k=2,
        m=10,
        lag=1,
        lanes=8,
        rng=1,
        max_iter=12,
    )
    result = Result(replicates)
    assert result.n_censored
    assert np.isnan(replicates.stein[~np.isfinite(replicates.meeting_time)]).all()
    np.testing.assert_allclose(_stored_terms(result), _stein_terms(result, target), atol=1e-12)


def test_control_variates_evaluate_the_target_after_a_gradient_taken_as_zero():
    # The kept sums could hold a gradient taken as 0 at an atom; the target's are used.
    def grad(x):
        return np.where(x > 2.5, np.nan, gaussian_grad(x))

    with pytest.warns(InputWarning, match="gradients that were not finite"):
        result = sample(
            gaussian_log_prob,
            lambda g: g.uniform(-1.0, 1.0, size=2),
            grad=grad,
            kernel=MALA(),
            check_grad=False,
            n_replicates=40,
            vectorize=True,
            rng=0,
        )
    assert result.n_grad_zeroed
    target = Target(gaussian_log_prob, gaussian_grad, vectorize=True)
    control_variate_estimate(result, lambda x: x, target)
    assert target.n_grad


@pytest.mark.parametrize("nested", [False, True])
def test_control_variates_take_the_scale_of_a_mixtures_first_component(nested):
    # Through one warp, or through one within another, which add their shifts.
    warp, inner = ShiftWarp(2), MALA()
    if nested:
        inner = Mixture([Pullback(MALA(), warp), MALA()], [0.5, 0.5])
    kernel = Mixture([Pullback(inner, warp), MALA()], [0.5, 0.5])
    result, _ = gaussian_run(kernel=kernel)
    x = result.measure.atoms
    grad = gaussian_grad(x)
    u = x - (2.0 if nested else 1.0)
    terms = np.hstack([grad, u * grad + 1])
    z = np.zeros((result.measure.n_replicates, terms.shape[1]))
    np.add.at(z, result.measure.replicate, result.measure.weights[:, None] * terms)
    np.testing.assert_allclose(result._stein, z, rtol=1e-9, atol=1e-9)
    estimate = result.estimate(h_sech)
    assert not np.array_equal(estimate.replicates, result.measure.per_replicate(h_sech))


def test_default_estimates_are_plain_below_ten_replicates_per_dimension():
    # 45 replicates at d = 5: enough to fit, more than 40, fewer than 10d.
    def log_prob(x):
        return -0.5 * np.sum(x**2, axis=1)

    result = sample(
        log_prob,
        lambda g: g.normal(size=5),
        grad=lambda x: -x,
        kernel=MALA(),
        n_replicates=45,
        vectorize=True,
        rng=0,
    )
    plain = result.measure.per_replicate(lambda x: x**2)
    assert not np.array_equal(control_variate_estimate(result, lambda x: x**2).replicates, plain)
    np.testing.assert_array_equal(result.estimate(lambda x: x**2).replicates, plain)


def test_a_merged_result_keeps_the_target_for_its_control_variates():
    def part(n, start=None):
        sampler = CoupledSampler(
            gaussian_log_prob,
            lambda g: g.normal(size=2),
            grad=gaussian_grad,
            kernel=RandomWalk(),
            vectorize=True,
            rng=0,
        )
        return sampler.run(n, start=start)

    merged = part(20).merge(part(20, start=20))
    assert merged._target is not None
    assert not np.array_equal(
        merged.estimate(lambda x: x).replicates, merged.measure.per_replicate(lambda x: x)
    )


def test_estimates_take_the_kept_gradients_by_default_without_evaluating_any():
    result, _ = sech_run()
    run_target = result._target
    before = run_target.n_log_prob, run_target.n_grad
    estimate = result.estimate(h_sech)
    assert (run_target.n_log_prob, run_target.n_grad) == before
    expected = control_variate_estimate(result, h_sech)
    for name in ("value", "standard_error", "interval", "replicates"):
        np.testing.assert_array_equal(getattr(estimate, name), getattr(expected, name))
    plain = result.estimate(h_sech, control_variates=False)
    np.testing.assert_array_equal(plain.replicates, result.measure.per_replicate(h_sech))
    assert not np.array_equal(estimate.replicates, plain.replicates)


def test_estimates_evaluate_the_targets_gradients_once_for_a_kernel_without_them():
    result, target = gaussian_run()
    assert not result._replicates.stein.shape[1]
    run_target = result._target
    before = run_target.n_grad
    estimate = result.estimate(lambda x: x[:, 0] > 1.0)
    evaluated = run_target.n_grad - before
    assert evaluated > 0
    result.mean()
    assert run_target.n_grad - before == evaluated
    expected = control_variate_estimate(result, lambda x: x[:, 0] > 1.0, target)
    np.testing.assert_array_equal(estimate.replicates, expected.replicates)
    np.testing.assert_allclose(result.mean().replicates, 1.0, atol=1e-9)


def test_estimates_are_plain_without_a_gradient_at_no_cost():
    result = sample(
        gaussian_log_prob,
        lambda g: g.normal(size=2),
        kernel=RandomWalk(),
        n_replicates=40,
        vectorize=True,
        rng=0,
    )
    before = result._target.n_log_prob
    estimate = result.estimate(lambda x: x)
    assert result._target.n_log_prob == before
    np.testing.assert_array_equal(estimate.replicates, result.measure.per_replicate(lambda x: x))


@pytest.mark.parametrize("run", [gaussian_run, sech_run], ids=["evaluated", "kept"])
def test_estimates_are_plain_without_a_warning_below_forty_replicates(run):
    # 39 replicates are enough to fit the control variates at d = 2, but fewer than
    # max(10d, 40), below which the default leaves them out.
    result, _ = run(n_replicates=39)
    before = result._target.n_grad
    estimate = result.estimate(lambda x: x)
    assert result._target.n_grad == before
    np.testing.assert_array_equal(estimate.replicates, result.measure.per_replicate(lambda x: x))


@pytest.mark.filterwarnings(
    "ignore:gradients that were not finite:telescopic.warnings.InputWarning"
)
def test_estimates_are_plain_after_a_gradient_taken_as_zero():
    # The gradient is NaN beyond 2.5, away from the starts, which the run takes as 0 and counts; it could be at
    # an atom, where the kept Stein terms would be wrong.
    def grad(x):
        return np.where(x > 2.5, np.nan, gaussian_grad(x))

    result = sample(
        gaussian_log_prob,
        lambda g: g.uniform(-1.0, 1.0, size=2),
        grad=grad,
        kernel=MALA(),
        check_grad=False,
        n_replicates=40,
        vectorize=True,
        rng=0,
    )
    assert result.n_grad_zeroed
    np.testing.assert_array_equal(
        result.estimate(lambda x: x).replicates, result.measure.per_replicate(lambda x: x)
    )


def test_estimates_warn_and_are_plain_where_the_targets_gradient_is_not_finite_at_an_atom():
    result, _ = gaussian_run()
    top = result.measure.atoms[:, 0].max()

    def grad(x):
        g = gaussian_grad(x)
        g[x[:, 0] == top] = np.nan
        return g

    result._target = Target(gaussian_log_prob, grad, vectorize=True)
    with pytest.warns(InputWarning, match="not finite at an atom"):
        estimate = result.estimate(lambda x: x)
    np.testing.assert_array_equal(estimate.replicates, result.measure.per_replicate(lambda x: x))


def test_the_mean_and_summary_take_control_variates_unless_turned_off():
    result, _ = gaussian_run(kernel=MALA())
    np.testing.assert_allclose(result.mean().replicates, 1.0, atol=1e-9)
    np.testing.assert_allclose(result.summary().table["mean"], 1.0, atol=1e-9)
    plain = result.mean(control_variates=False)
    np.testing.assert_array_equal(plain.replicates, result.measure.per_replicate(lambda x: x))
    np.testing.assert_array_equal(
        result.summary(control_variates=False).table["standard_error"], plain.standard_error
    )


def test_the_mean_with_keep_is_plain():
    result = sample(
        gaussian_log_prob,
        lambda g: g.normal(size=2),
        grad=gaussian_grad,
        kernel=MALA(),
        n_replicates=48,
        keep=40,
        vectorize=True,
        rng=0,
    )
    np.testing.assert_array_equal(
        result.mean().replicates, result.mean(control_variates=False).replicates
    )
    # The kept replicates' Stein terms are the rows of those replicates.
    np.testing.assert_allclose(result.estimate(lambda x: x).replicates, 1.0, atol=1e-9)


def test_loaded_results_keep_their_stein_terms_through_a_warp(tmp_path):
    result, _ = sech_run()
    result.save(tmp_path / "warped.npz")
    loaded = Result.load(tmp_path / "warped.npz")
    assert loaded._target is None
    np.testing.assert_array_equal(
        loaded.estimate(h_sech).replicates, result.estimate(h_sech).replicates
    )
    np.testing.assert_array_equal(
        control_variate_estimate(loaded, h_sech).replicates, result.estimate(h_sech).replicates
    )


def test_loaded_results_without_stein_terms_are_plain(tmp_path):
    result, _ = gaussian_run()
    result.save(tmp_path / "plain.npz")
    loaded = Result.load(tmp_path / "plain.npz")
    np.testing.assert_array_equal(
        loaded.estimate(lambda x: x).replicates, result.measure.per_replicate(lambda x: x)
    )
    with pytest.raises(ValueError, match="pass the run's target"):
        control_variate_estimate(loaded, lambda x: x)


def test_a_file_without_stein_terms_loads_without_them(tmp_path):
    # As one written before they were stored.
    result, _ = sech_run()
    result.save(tmp_path / "warped.npz")
    with np.load(tmp_path / "warped.npz") as data:
        arrays = {name: data[name] for name in data.files if name != "replicates.stein"}
    np.savez(tmp_path / "old.npz", **arrays)
    loaded = Result.load(tmp_path / "old.npz")
    assert loaded._replicates.stein.shape == (40, 0)
    np.testing.assert_array_equal(
        loaded.estimate(h_sech).replicates, result.measure.per_replicate(h_sech)
    )


def test_merged_results_keep_the_stein_terms_only_where_every_part_has_them():
    def part(n, start=None):
        sampler = CoupledSampler(
            sech_log_prob,
            lambda g: g.normal(size=2),
            grad=sech_grad,
            kernel=Pullback(MALA(), ShiftWarp(2)),
            vectorize=True,
            rng=0,
        )
        return sampler.run(n, start=start)

    whole, head, tail = part(24), part(12), part(12, start=12)
    merged = head.merge(tail)
    np.testing.assert_allclose(merged._replicates.stein, whole._replicates.stein, rtol=1e-12)
    bare = Result(replace(tail._replicates, stein=np.zeros((12, 0))), kernel=tail.kernel)
    assert head.merge(bare)._replicates.stein.shape == (24, 0)


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore:the Stein terms:telescopic.warnings.InputWarning")
def test_control_variate_estimates_are_unbiased():
    # Gamma(1.5) through x = e^u: E x^2 = a (a + 1) = 3.75, from runs of R = 16, where the
    # weights fitted on 12 replicates are noisiest. A fold that the zero-mean check leaves
    # unfitted, as it may in about 1 run in 1000, is part of the estimator under test.
    def z_scores(n, rng):
        values = []
        for seed in rng.integers(2**32, size=n):
            result, target = gamma_run(16, rng=int(seed))
            values.append(control_variate_estimate(result, lambda x: x[:, 0] ** 2, target).value)
        values = np.array(values)
        return np.array([(values.mean() - 3.75) / (values.std(ddof=1) / np.sqrt(n))])

    assert_z_scores(z_scores, 200, 20261206)


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore::telescopic.warnings.InputWarning")
def test_control_variate_intervals_cover_at_small_r():
    # Gamma(1.5) through x = e^u, h = x^2 (E = 3.75), 4,000 groups of R = 12 consecutive
    # replicates of one run, where Student's t on the adjusted replicates alone covers
    # 0.917. The jackknife may overcover; it must not undercover by more than 3.5
    # binomial standard errors of 0.95 on 4,000 groups, 0.0034.
    result, target = gamma_run(48_000, rng=20261207)
    z = _stein_terms(result, target)
    values = result.estimate(lambda x: x[:, 0] ** 2, control_variates=False).replicates
    covered = []
    for group in range(4_000):
        rows = slice(12 * group, 12 * group + 12)
        adjusted, pseudo, _ = _cross_fit(z[rows], values[rows, None])
        error = pseudo[:, 0].std(ddof=1) / np.sqrt(12)
        interval = _estimate(adjusted[:, 0], 0.95, error).interval
        covered.append(interval[0] <= 3.75 <= interval[1])
    assert np.mean(covered) >= 0.95 - 3.5 * np.sqrt(0.95 * 0.05 / 4_000)


def default_group_estimates(n_replicates, n_groups, seed):
    # The default estimates of h_sech from groups of n_replicates consecutive replicates
    # of one run, as Result.estimate makes them from each group's kept Stein terms, and
    # whether each interval covers the truth.
    result, _ = sech_run(n_replicates * n_groups, rng=seed)
    z, values = _stored_terms(result), result.measure.per_replicate(h_sech)
    estimates, covered = [], []
    for group in range(n_groups):
        rows = slice(n_replicates * group, n_replicates * (group + 1))
        estimate = _adjusted(z[rows], _estimate(values[rows], 0.95), 0.95)
        estimates.append(estimate.value)
        covered.append((estimate.interval[0] <= SECH_MEANS) & (estimate.interval[1] >= SECH_MEANS))
    return np.array(estimates), np.array(covered)


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore::telescopic.warnings.InputWarning")
@pytest.mark.parametrize(
    ("n_replicates", "n_groups", "seed"), [(64, 2_000, 20261208), (1_024, 200, 20261209)]
)
def test_default_estimates_are_unbiased_and_cover(n_replicates, n_groups, seed):
    # The hyperbolic secant law through x = u + 1 with MALA, at R = 64 and at a large R.
    # Coverage may fall short of 0.95 by at most 3.5 binomial standard errors. At R = 64
    # only for the indicator: the replicates of (x - 1)^2 are skewed (skewness about 1.5
    # after adjustment), where Student's t undercovers, the plain interval too (0.94 and
    # 0.93 on two runs of 2,000 groups, against 0.93 with control variates), which the
    # docstring of control_variate_estimate states.
    covered = []

    def z_scores(n, rng):
        estimates, inside = default_group_estimates(n_replicates, n, int(rng.integers(2**32)))
        covered.append(inside)
        return (estimates.mean(axis=0) - SECH_MEANS) / (estimates.std(axis=0, ddof=1) / np.sqrt(n))

    assert_z_scores(z_scores, n_groups, seed)
    coverage = covered[0].mean(axis=0)
    checked = coverage if n_replicates > 64 else coverage[2:]
    assert np.all(checked >= 0.95 - 3.5 * np.sqrt(0.95 * 0.05 / n_groups)), coverage
