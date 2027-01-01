import warnings

import numpy as np
import pytest

from references import assert_same_replicates, gaussian_log_prob
from telescopic import CoupledSampler, Result, _line_check, sample
from telescopic.control_variates import _stein_terms, control_variate_estimate
from telescopic.initial import Normal, Uniform
from telescopic.kernels import MALA, RandomWalk
from telescopic.target import Target
from telescopic.warnings import InputWarning

PLAIN = "plain averages of the replicates, because "
NO_GRADIENT, UNCHECKED = "the run has no gradient", "the run did not check its gradient"


def reason_of(result):
    # Why the default estimates are plain, "" where they are not.
    estimates = result.configuration["estimates"]
    if estimates.startswith("adjusted by control variates, which divide the standard errors"):
        return ""
    assert estimates.startswith(PLAIN)
    return estimates.removeprefix(PLAIN)


def flat(summary):
    return " ".join(repr(summary).split())


def laplace(x):
    return -np.sum(np.abs(x), axis=1)


def step(size):
    # A normal density times 1 + size where x_0 is above 0, whose gradient misses the step.
    return lambda x: gaussian_log_prob(x) + np.log1p(size * (x[:, 0] > 0))


def run(log_prob, grad, ndim=2, kernel="rwmh", n=100, **options):
    init = Normal(np.zeros(ndim), 4 * np.eye(ndim))
    options = {"rng": 0, "vectorize": True} | options
    return sample(log_prob, init, n, grad=grad, kernel=kernel, **options)


@pytest.mark.parametrize("kernel", ["rwmh", MALA(0.7, cov=np.eye(2))], ids=["rwmh", "mala"])
@pytest.mark.parametrize(
    ("log_prob", "grad"),
    [
        (gaussian_log_prob, lambda x: -x),
        (laplace, lambda x: -np.sign(x)),
        (lambda x: -2.5 * np.log1p(x**2 / 4).sum(axis=1), lambda x: -5 * x / (4 + x**2)),
    ],
    ids=["Gaussian", "Laplace", "Student t"],
)
def test_a_right_gradient_keeps_the_control_variates_also_with_kinks(log_prob, grad, kernel):
    result = run(log_prob, grad, kernel=kernel)
    check = result.line_check
    assert (check.n_lines, check.n_failed, check.n_unsettled, check.reason) == (16, 0, 0, "")
    assert np.all((check.gap <= check.tolerance) & (check.tolerance < 0.01))
    assert reason_of(result) == ""
    plain = result.estimate(lambda x: x, control_variates=False)
    assert not np.array_equal(result.mean().replicates, plain.replicates)
    found = "no jump and no error found along 16 lines between draws of the start"
    assert found in flat(result.summary())


@pytest.mark.parametrize(
    ("log_prob", "grad"),
    [
        # The control variates put the interval of the first within 1e-15 of 0.01, and that
        # of the second within 1e-15 of 0, against a mean of 0 and one of 0.0195.
        (gaussian_log_prob, lambda x: -(x - 0.01)),
        (step(0.05), lambda x: -x),
        (gaussian_log_prob, lambda x: -x * 1.01),
    ],
    ids=["offset", "5% step", "relative error of 1%"],
)
@pytest.mark.parametrize("both", [False, True])
def test_a_wrong_gradient_or_a_jump_makes_the_default_estimates_plain(log_prob, grad, both):
    options = {"log_prob_and_grad": lambda x: (log_prob(x), grad(x))} if both else {}
    with pytest.warns(
        InputWarning, match="jump or the gradient is wrong or approximate; the estimates are plain"
    ):
        result = run(log_prob, None if both else grad, **options)
    check = result.line_check
    assert check.n_failed > 3
    assert (check.n_lines, len(check.ends)) == (16, 16)
    assert "the density has a jump or the gradient is wrong" in check.reason
    assert reason_of(result) == check.reason
    plain = result.estimate(lambda x: x, control_variates=False)
    np.testing.assert_array_equal(result.mean().replicates, plain.replicates)
    assert f"a jump or an error found on {check.n_failed} of 16 lines" in flat(result.summary())
    # Each gap is that of its line, the largest of which the reason gives.
    worst = int(np.argmax(check.gap))
    x, y = check.ends[worst]
    path = np.linspace(x, y, 100_001)
    middle = (path[1:] + path[:-1]) / 2
    integral = grad(middle).mean(axis=0) @ (y - x)
    change = np.diff(log_prob(check.ends[worst]))[0]
    np.testing.assert_allclose(abs(change - integral), check.gap[worst], rtol=1e-3)
    assert f"by {check.gap[worst]:.2g} nats on one" in check.reason


def test_control_variate_estimate_warns_after_a_failed_check_and_adjusts():
    with pytest.warns(InputWarning, match="the estimates are plain"):
        result = run(gaussian_log_prob, lambda x: -(x - 0.01), n=40)
    with pytest.warns(InputWarning, match="can bias this estimate: on [0-9]+ of 16 lines"):
        estimate = control_variate_estimate(result, lambda x: x, result._target)
    np.testing.assert_allclose(estimate.replicates, 0.01, atol=1e-9)


def test_the_check_compares_the_log_density_that_the_chains_use():
    # log_prob_and_grad is of another density than log_prob, which the random walk uses.
    both = {"log_prob_and_grad": lambda x: (gaussian_log_prob(x), -x)}
    shifted = lambda x: gaussian_log_prob(x - 0.1)
    with pytest.warns(InputWarning, match="the estimates are plain"):
        assert run(shifted, None, **both).line_check.n_failed
    with pytest.warns(InputWarning, match="are of different densities"):
        result = run(shifted, None, kernel=MALA(0.7, cov=np.eye(2)), **both)
    assert not result.line_check.n_failed


@pytest.mark.parametrize("outside", [-np.inf, -1e10, np.nan])
def test_a_density_of_zero_between_two_draws_turns_control_variates_off(outside):
    # Two intervals, between which a random walk of small steps does not see the density of 0.
    def log_prob(x):
        return np.where(np.abs(x[:, 0]) > 0.5, gaussian_log_prob(x), outside)

    init = Uniform([-2.0], [2.0])
    inside = lambda g: (0.6 + abs(init.rvs(random_state=g))) * g.choice([-1, 1])
    kernel = RandomWalk([[1e-4]])
    sampler = CoupledSampler(
        log_prob, inside, grad=lambda x: -x, kernel=kernel, vectorize=True, rng=1
    )
    sampler.plan(k=5)
    assert sampler.line_check.reason.startswith("the density is 0, or a finite penalty")


def test_a_gradient_that_is_not_finite_between_two_draws_turns_control_variates_off():
    def grad(x):
        return np.where(np.abs(x) < 0.1, np.nan, -x)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check = run(gaussian_log_prob, grad, ndim=1, n=40).line_check
    assert check.reason == "the gradient is not finite on a line between two draws of the start"


def test_lines_too_rough_to_compare_turn_control_variates_off_without_a_warning(monkeypatch):
    monkeypatch.setattr(_line_check, "CAP", 40)
    result = run(laplace, lambda x: -np.sign(x), ndim=5, n=50)
    check = result.line_check
    assert (check.n_failed, check.n_lines, check.n_evaluations <= 16 * 42) == (0, 16, True)
    assert check.reason == "16 of 16 lines are too rough to compare the two within 0.01 nats"
    assert check.n_unsettled == 16
    assert check.reason in result.configuration["estimates"]


@pytest.mark.parametrize("step", [0, 0.05])
def test_many_kinks_pass_and_do_not_hide_a_jump(step):
    # The tolerance of some lines stays above 0.01 nats, and the gap shows the jump.
    target = Target(
        lambda x: laplace(x) + step * (x[:, 0] > 0), grad=lambda x: -np.sign(x), vectorize=True
    )
    ends = np.random.default_rng(0).laplace(size=(128, 2, 50))
    check = _line_check.check_lines(target, ends, True, 0.0)
    assert (check.tolerance > 0.01).sum() > 10
    assert (check.reason == "") == (check.n_failed == 0) == (step == 0)


def test_a_start_at_one_point_gives_no_line():
    sampler = CoupledSampler(
        lambda x: np.where((x == 1).all(axis=1), 0.0, -np.inf),
        np.ones((1, 2)),
        grad=lambda x: -x,
        kernel=RandomWalk(np.eye(2)),
        vectorize=True,
        rng=0,
    )
    sampler.plan(k=5)
    check = sampler.line_check
    assert (check.n_lines, check.n_evaluations) == (0, 0)
    assert "no two draws of the start" in check.reason


@pytest.mark.parametrize("outside", [-np.inf, -1e10])
def test_the_lines_join_draws_of_the_start_inside_the_support(outside):
    # Half of the draws lie where the density is 0, or a finite penalty stands for that.
    options = {"grad": lambda x: -x, "kernel": RandomWalk([[1.0]]), "vectorize": True, "rng": 0}
    half_normal = lambda x: np.where(x[:, 0] > 0, gaussian_log_prob(x), outside)
    sampler = CoupledSampler(half_normal, Normal([0.0], [[1.0]]), **options)
    sampler.plan(k=5)
    check = sampler.line_check
    assert check.reason == ""
    assert 4 <= check.n_lines <= 12
    assert (check.ends > 0).all()
    assert len(np.unique(check.ends)) == 2 * check.n_lines


def test_a_gap_below_a_hundredth_of_a_nat_turns_control_variates_off_without_a_warning():
    # A step of 0.008 nats moved the mean by 0.004 standard deviations with an error bar of 1e-17.
    result = run(step(0.008), lambda x: -x)
    assert result.line_check.n_failed > 0
    assert result.line_check.gap.max() < 0.01
    assert result.configuration["estimates"].startswith("plain")


def test_a_gradient_kernel_warns_of_a_jump_that_the_check_at_draws_does_not_see():
    with pytest.warns(InputWarning, match="the estimates are plain"):
        run(step(0.05), lambda x: -x, kernel=MALA(0.7, cov=np.eye(2)))


def test_no_point_of_a_line_lies_past_its_ends():
    # x + (y - x) rounds to 0 from x = 1 to y = 1e-17, where this density is 0.
    target = Target(
        lambda x: np.where(x[:, 0] > 0, -x[:, 0], -np.inf),
        grad=lambda x: -np.ones_like(x),
        vectorize=True,
    )
    check = _line_check.check_lines(target, np.array([[[1.0], [1e-17]]]), True, 0.0)
    assert (check.reason, check.n_lines) == ("", 1)


def test_a_second_run_follows_a_warning_that_a_filter_raised():
    sampler = CoupledSampler(
        step(0.05),
        Normal([0.0, 0.0], [4.0, 4.0]),
        grad=lambda x: -x,
        kernel="rwmh",
        vectorize=True,
        rng=0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", InputWarning)
        with pytest.raises(InputWarning, match="the estimates are plain"):
            sampler.run(40)
        assert sampler.run(40).line_check.n_failed


def test_a_line_that_fails_is_integrated_again_from_smaller_pieces(monkeypatch):
    monkeypatch.setattr(_line_check, "CAP", 2048)

    # A sawtooth of period 1/37, whose slope is the same at all the points of the first
    # intervals and of their halves, but not at those of sixteenths.
    class Fine:
        positive, rounding = True, np.zeros(1)

        def __call__(self, line, s):
            nodes = np.append(_line_check._NODES, _line_check._HALVES)
            hidden = np.isclose(s[..., None], nodes, atol=1e-12).any(axis=-1)
            return np.where(hidden, 0.0, 0.1 * (2 * np.mod(37 * s, 1) - 1) + 0.05)

        def ends(self, needs_grad):
            return np.zeros(1), np.full(1, 0.05)

    slopes = Fine()
    slopes.x = np.zeros((1, 1))
    line, rounding = np.zeros(1, dtype=int), np.zeros(1)
    total, tolerance = _line_check._integrals(slopes, line, rounding, 1)
    assert abs(total - 0.05) > tolerance + 0.01
    gap, tolerance = _line_check._compare(slopes, False, 0.0)
    assert gap < tolerance < 0.02


def test_bounds_give_no_jump_at_their_edges():
    # N(0, 1) above -1, whose lines stay inside the box.
    result = sample(
        gaussian_log_prob,
        Uniform([-1.0], [3.0]),
        grad=lambda x: -x,
        lower=-1.0,
        kernel=MALA(0.8, cov=np.eye(1)),
        vectorize=True,
        rng=0,
    )
    assert (result.line_check.n_failed, reason_of(result)) == (0, "")


@pytest.mark.parametrize("cap", [_line_check.CAP, 2048])
def test_the_tolerance_covers_the_integral_of_a_gradient_that_jumps(monkeypatch, cap):
    monkeypatch.setattr(_line_check, "CAP", cap)
    # Piecewise constant slopes with 1 to 200 jumps at random places, whose integral is
    # exact: the interval's own error, unlike the polynomial's misfit, can vanish by accident.
    rng = np.random.default_rng(5)
    for n_jumps in (1, 1, 1, 1, 3, 20, 200):
        places, sizes = np.sort(rng.random((32, n_jumps))), rng.normal(size=(32, n_jumps))

        class Steps:
            positive, rounding = True, np.zeros(32)

            def __call__(self, line, s, places=places, sizes=sizes):
                over = s[:, :, None] > places[line, None, :]
                return np.sum(sizes[line, None, :] * over, axis=2)

        exact = np.sum(sizes * (1 - places), axis=1)
        for pieces in (1, _line_check.PIECES):
            total, tolerance = _line_check._integrals(Steps(), np.arange(32), np.zeros(32), pieces)
            assert np.all(np.abs(total - exact) <= tolerance)
            assert cap < 2048 or np.all(tolerance < (0.01 if n_jumps < 200 else 0.2))


@pytest.mark.parametrize(("function", "gradient"), [("f4", "f4"), ("f8", "f4"), ("f4", "f8")])
def test_float32_values_pass_with_a_wider_tolerance(function, gradient):
    with pytest.warns(InputWarning, match="returned float32 values"):
        result = run(
            lambda x: (gaussian_log_prob(x) / 3).astype(function),
            lambda x: (-x / 3).astype(gradient),
            kernel=MALA(1.0, cov=np.eye(2)),
        )
    assert reason_of(result) == ""
    assert np.all((result.line_check.tolerance > 1e-8) & (result.line_check.tolerance < 1e-2))


def test_the_rounding_of_a_large_log_density_does_not_fail_the_check():
    # Near -1e10 the log-density rounds to 2e-6, far above the error of the integral.
    result = run(lambda x: gaussian_log_prob(x) - 1e10, lambda x: -x)
    assert reason_of(result) == ""
    assert 1e-7 < result.line_check.gap.max() < result.line_check.tolerance.min()


def test_without_check_grad_the_estimates_are_plain_and_say_so():
    result = run(gaussian_log_prob, lambda x: -x, n=40, check_grad=False)
    assert (result.line_check, reason_of(result)) == (None, UNCHECKED)
    # The explicit function adjusts them, without a warning.
    estimate = control_variate_estimate(result, lambda x: x, result._target)
    np.testing.assert_allclose(estimate.replicates, 0.0, atol=1e-9)


@pytest.mark.parametrize(
    ("options", "reason"),
    [
        ({"grad": None}, NO_GRADIENT),
        ({"n": 39}, "39 replicates are fewer than max(10 d, 40) = 40"),
    ],
)
def test_the_reason_for_plain_estimates_is_given_in_words(options, reason):
    result = run(gaussian_log_prob, **{"grad": lambda x: -x} | options)
    assert reason_of(result) == reason
    assert f"estimates: {PLAIN}{reason}" in flat(result.summary())
    asked = result.summary(control_variates=False)
    assert f"estimates: {PLAIN}control_variates=False" in flat(asked)


def sampler(grad=lambda x: -x, **options):
    init = Normal(np.zeros(2), 4 * np.eye(2))
    options = {"kernel": "mala", "rng": 3, "vectorize": True} | options
    return CoupledSampler(gaussian_log_prob, init, grad=grad, **options)


def same(a, b):
    return all(np.array_equal(getattr(a, name), value) for name, value in vars(b).items())


@pytest.mark.filterwarnings("ignore:grad disagrees:telescopic.warnings.InputWarning")
@pytest.mark.parametrize("grad", [lambda x: -x, lambda x: -(x - 0.01)], ids=["right", "wrong"])
def test_the_decision_survives_saving_loading_resuming_and_checkpoints(tmp_path, grad):
    first = sampler(grad).run(40, checkpoint=tmp_path / "parts")
    first.save(tmp_path / "result.npz")
    for loaded in (Result.load(tmp_path / "result.npz"), Result.load(tmp_path / "parts")):
        assert same(loaded.line_check, first.line_check)
        assert reason_of(loaded) == reason_of(first)
        np.testing.assert_array_equal(loaded.mean().value, first.mean().value)
        # Resumed with a right gradient, the run keeps the outcome that it began with.
        resumed = sampler(kernel=first.kernel, rng=None)
        resumed.resume(loaded)
        assert same(resumed.run(10).line_check, first.line_check)
    joined = sampler(grad).run(1, start=50, checkpoint=tmp_path / "parts")
    assert same(joined.line_check, first.line_check)


def test_a_run_resumed_without_the_gradient_is_plain():
    first = sampler(kernel="rwmh").run(40)
    assert reason_of(first) == ""
    resumed = sampler(None, kernel=first.kernel, rng=None)
    resumed.resume(first)
    words = resumed.configuration["estimates"]
    assert words == f"{PLAIN}one part of the run had no gradient"
    assert reason_of(resumed.run(10)) == "one part of the run had no gradient"


@pytest.mark.filterwarnings("ignore:on [0-9]+ of 16 lines:telescopic.warnings.InputWarning")
@pytest.mark.parametrize("kernel", ["rwmh", MALA(1.0, cov=np.eye(2))], ids=["rwmh", "mala"])
def test_a_stored_pass_does_not_cover_another_gradient(tmp_path, kernel):
    first = sampler(kernel=kernel).run(40, checkpoint=tmp_path)
    assert reason_of(first) == ""
    wrong = {"grad": lambda x: -(x - 0.01)}
    with warnings.catch_warnings():  # of the gradient check at draws, for MALA
        warnings.simplefilter("ignore", InputWarning)
        resumed = sampler(**wrong, kernel=first.kernel, rng=None)
        joining = sampler(**wrong, kernel=kernel)
    resumed.resume(first)
    assert "the gradient is wrong" in reason_of(resumed.run(10))
    # In a checkpoint, for the result of the run that joins it and of the directory.
    assert "the gradient is wrong" in reason_of(joining.run(10, start=40, checkpoint=tmp_path))
    assert "the gradient is wrong" in reason_of(Result.load(tmp_path))
    # A run that reads these replicates back from the directory.
    again = sampler(kernel=kernel).run(10, start=40, checkpoint=tmp_path)
    assert "the gradient is wrong" in reason_of(again)
    # Without its own check, the resumed run does not vouch for its gradient.
    unchecked = sampler(kernel=first.kernel, rng=None, check_grad=False)
    unchecked.resume(first)
    assert reason_of(unchecked.run(10)) == "one part of the run checked no gradient"


class Failing:
    # The gradient of N(0.01, 1), which raises once armed, at its next call alone.
    armed = False

    def __call__(self, x):
        if self.armed:
            self.armed = False
            raise RuntimeError("busy")
        return -(x - 0.01)


@pytest.mark.filterwarnings("ignore:on [0-9]+ of 16 lines:telescopic.warnings.InputWarning")
@pytest.mark.parametrize("checkpoint", [False, True], ids=["result", "plan"])
def test_a_check_of_an_adopted_run_that_raises_runs_at_the_next_call(tmp_path, checkpoint):
    walk, grad = RandomWalk(np.eye(2)), Failing()
    first = sampler(kernel=walk)
    first.plan(k=20, checkpoint=tmp_path)
    options = {"start": 0, "checkpoint": tmp_path} if checkpoint else {}
    adopting = sampler(grad, kernel=walk, rng=None)
    if not checkpoint:
        adopting.resume(first.run(40))
    grad.armed = True
    with pytest.raises(RuntimeError, match="busy"):
        adopting.run(40, **options)
    assert "the gradient is wrong" in reason_of(adopting.run(40, **options))


@pytest.mark.filterwarnings("ignore:grad disagrees:telescopic.warnings.InputWarning")
def test_stein_terms_whose_renewal_raises_are_renewed_at_the_next_call(monkeypatch):
    # The first run kept the terms of a wrong gradient, which nothing checked along lines.
    kernel = MALA(1.0, cov=np.eye(2))
    first = sampler(lambda x: -(x - 0.5), kernel=kernel).run(30, k=10)
    resumed = sampler(lambda x: -x, kernel=kernel, rng=None)
    resumed.resume(first)
    renew = resumed._renew_stein_terms

    def busy():
        monkeypatch.setattr(resumed, "_renew_stein_terms", renew)
        raise RuntimeError("busy")

    monkeypatch.setattr(resumed, "_renew_stein_terms", busy)
    with pytest.raises(RuntimeError, match="busy"):
        resumed.run(30)
    result = resumed.run(30)
    right = Target(gaussian_log_prob, lambda x: -x, vectorize=True)
    np.testing.assert_allclose(result._replicates.stein, _stein_terms(result, right), atol=1e-10)


@pytest.mark.parametrize("kernel", [RandomWalk(np.eye(2)), MALA(1.0, cov=np.eye(2))])
def test_a_short_run_is_checked_once_it_can_take_control_variates(kernel):
    short = sampler(kernel=kernel)
    first = short.run(20, k=20)
    assert first.line_check is None
    assert reason_of(first) == "20 replicates are fewer than max(10 d, 40) = 40"
    assert first.configuration["gradient"].endswith(
        "not checked along lines, for lack of replicates"
    )
    whole = sampler(kernel=kernel).run(40, k=20)
    second = short.run(20)
    assert reason_of(second) == ""
    assert same(second.line_check, whole.line_check)
    assert_same_replicates(second._replicates, whole._replicates)
    # The kept replicates count, which are never enough here.
    assert sampler(kernel=kernel).run(80, k=20, keep=39).line_check is None
    # The number of the replicates is open with start, in a plan and in a checkpoint.
    assert sampler(kernel=kernel).run(20, k=20, start=20).line_check is not None


@pytest.mark.filterwarnings("ignore:grad disagrees:telescopic.warnings.InputWarning")
@pytest.mark.parametrize("keep", [None, 50])
def test_a_short_run_that_is_resumed_takes_the_gradient_that_was_checked(tmp_path, keep):
    # The Stein terms that the first run kept hold a wrong gradient, which nothing checked.
    kernel = MALA(1.0, cov=np.eye(2))
    first = sampler(lambda x: -(x - 0.5), kernel=kernel).run(30, k=10, keep=keep)
    first.save(tmp_path / "short.npz")
    right = Target(gaussian_log_prob, lambda x: -x, vectorize=True)
    for held in (first, Result.load(tmp_path / "short.npz")):
        resumed = sampler(kernel=kernel, rng=None)
        resumed.resume(held)
        assert resumed.run(5).line_check is None
        result = resumed.run(25)
        assert "adjusted by control variates" in result.configuration["estimates"]
        terms = _stein_terms(result, right)
        kept = result._replicates.stein[result.index < (keep or 60)]
        np.testing.assert_allclose(kept, terms, atol=1e-10)
    # With a wrong gradient of its own, or without a check, the estimates stay plain.
    wrong = sampler(lambda x: -(x - 0.01), kernel=kernel, rng=None)
    wrong.resume(first)
    assert "the gradient is wrong" in wrong.run(30).line_check.reason
    unchecked = sampler(kernel=kernel, rng=None, check_grad=False)
    unchecked.resume(first)
    plain = unchecked.run(30).configuration["estimates"]
    assert plain.endswith("because no part of the run checked its gradient along lines")


def test_a_resumed_run_that_was_not_checked_stays_unchecked():
    first = sampler(check_grad=False).run(40)
    resumed = sampler(kernel=first.kernel, rng=None)
    resumed.resume(first)
    assert reason_of(resumed.run(10)) == UNCHECKED


@pytest.mark.filterwarnings("ignore:grad disagrees:telescopic.warnings.InputWarning")
def test_a_merged_result_takes_control_variates_only_where_every_part_passed():
    right, wrong, unchecked = (
        sampler(kernel=MALA(1.0, cov=np.eye(2)), **options).run(40, k=5, start=40 * i)
        for i, options in enumerate(
            [{}, {"grad": lambda x: -(x - 0.01)}, {"grad": lambda x: -x, "check_grad": False}]
        )
    )
    assert reason_of(right) == ""
    assert right.merge(wrong).line_check is wrong.line_check
    assert reason_of(wrong.merge(right)) == reason_of(wrong) != ""
    for merged in (right.merge(unchecked), unchecked.merge(right)):
        assert reason_of(merged) == "one part of the run checked no gradient"
        assert merged.configuration["gradient"].endswith(
            "; one part of the run checked no gradient"
        )
    assert reason_of(unchecked.merge(wrong)) == reason_of(wrong)


def test_the_check_is_the_same_on_a_pool_and_changes_no_replicate():
    from concurrent.futures import ThreadPoolExecutor

    alone = sampler().run(40)
    with ThreadPoolExecutor(2) as pool:
        assert same(sampler(pool=pool).run(40).line_check, alone.line_check)
    assert_same_replicates(alone._replicates, sampler(check_grad=False).run(40)._replicates)


def test_an_error_on_a_line_says_where_it_was_raised():
    def grad(x):
        raise RuntimeError("no gradient")

    with pytest.raises(RuntimeError) as caught:
        run(gaussian_log_prob, grad)
    assert "check_grad=False turns it off" in caught.value.__notes__[0]


def test_the_fold_warning_names_the_cap_where_it_stopped_pairs():
    # A chain far from convergence, whose Stein terms do not average to 0 at the cap.
    init = Normal(np.full(2, 30.0), np.eye(2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = sample(
            gaussian_log_prob,
            init,
            grad=lambda x: -x,
            kernel=MALA(0.1, cov=np.eye(2)),
            k=1,
            m=2,
            lag=1,
            max_iter=5,
            vectorize=True,
            rng=0,
        )
    assert result.n_censored
    message = f"by the cap: max_iter stopped {result.n_censored} pairs"
    with pytest.warns(InputWarning, match=message):
        result.mean()
