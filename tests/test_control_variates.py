from dataclasses import replace

import numpy as np
import pytest

from references import assert_z_scores
from telescopic import CoupledSampler, Result, Target, sample
from telescopic.control_variates import (
    _adjusted,
    _cross_fit,
    _guarded_least_squares,
    _stein_terms,
    _stored_terms,
    control_variate_estimate,
)
from telescopic.kernels import MALA, RandomWalk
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


def gaussian_run(n_replicates=24, rng=0, kernel=None):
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
        (MALA(), "-inf"),
        (Pullback(RandomWalk(), ShiftWarp(1)), "-inf"),
        (Pullback(Pullback(RandomWalk(), LogWarp(1)), ShiftWarp(1)), "below its top"),
    ],
)
def test_control_variates_fall_back_to_the_plain_estimate(kernel, message):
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


def test_control_variates_warn_where_the_jackknife_is_wider_than_plain():
    # At R = 12 for 4 control variates, the jackknife of an indicator, which the fields
    # barely predict, exceeds the plain error; x is exact and is not counted.
    result, target = gaussian_run(n_replicates=12)

    def h(x):
        return np.column_stack([x[:, 0] > 1.0, x[:, 0]])

    with pytest.warns(InputWarning, match="wider than the plain one for 1 of 2 values"):
        estimate = control_variate_estimate(result, h, target)
    assert (
        estimate.standard_error[0] > result.estimate(h, control_variates=False).standard_error[0]
    )
    # The default estimate is the same, with the same warning.
    with pytest.warns(InputWarning, match="wider than the plain one for 1 of 2 values"):
        default = result.estimate(h)
    np.testing.assert_array_equal(default.standard_error, estimate.standard_error)


def test_control_variates_do_not_warn_where_the_jackknife_equals_plain(monkeypatch):
    # With no weights kept the jackknife is the plain error exactly; computed another
    # way it came out 2e-15 above it for x^2 at R = 40, and warned.
    def no_fit(z, y):
        q = z.shape[1]
        return np.zeros((q, y.shape[1])), np.zeros((q, len(z))), np.zeros_like(y)

    monkeypatch.setattr("telescopic.control_variates._guarded_least_squares", no_fit)
    result, target = gaussian_run(n_replicates=40)
    estimate = control_variate_estimate(result, lambda x: x**2, target)
    np.testing.assert_array_equal(
        estimate.standard_error,
        result.estimate(lambda x: x**2, control_variates=False).standard_error,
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


def sech_run(n_replicates=24, rng=0):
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
        n_replicates=24,
        vectorize=True,
        rng=0,
    )
    before = result._target.n_log_prob
    estimate = result.estimate(lambda x: x)
    assert result._target.n_log_prob == before
    np.testing.assert_array_equal(estimate.replicates, result.measure.per_replicate(lambda x: x))


@pytest.mark.parametrize("run", [gaussian_run, sech_run], ids=["evaluated", "kept"])
def test_estimates_are_plain_without_a_warning_where_a_fold_is_too_small(run):
    # Of 9 replicates, one fold trains on 6 = 2d + 2.
    result, _ = run(n_replicates=9)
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
        n_replicates=24,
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
        n_replicates=24,
        keep=20,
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
    assert loaded._replicates.stein.shape == (24, 0)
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
@pytest.mark.filterwarnings("ignore:the control-variate interval:telescopic.warnings.InputWarning")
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
