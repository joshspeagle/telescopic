import re

import numpy as np
import pytest

from references import P_MIN, gaussian_log_prob
from telescopic import examples
from telescopic.kernels import MALA, Gibbs, RandomWalk, State
from telescopic.target import Target
from telescopic.testing import check_coupling, check_warp, random_draws
from telescopic.warps import (
    BoxWarp,
    ExponentialScaleWarp,
    GaussianBlockWarp,
    PolynomialShearWarp,
    Warp,
)

GAUSSIAN = examples.gaussian(2, 0.5)
TARGET = Target(GAUSSIAN.log_prob, grad=GAUSSIAN.grad, vectorize=True)
COV = GAUSSIAN.cov
PUMPS = examples.pumps()


# test_kernels runs check_coupling on every built-in coupling, in three dimensions.
def test_check_coupling_passes_the_gibbs_sampler_of_the_pump_model():
    target = Target(PUMPS.log_prob, vectorize=True)
    kernel = Gibbs(PUMPS.conditional, PUMPS.blocks, eta=0.8)
    report = check_coupling(kernel, target, PUMPS.mean, 1.1 * PUMPS.mean, n=500, rng=2)
    assert report.passed(P_MIN), report


class WrongY(RandomWalk):
    # Y moves with twice the kernel's scale.
    def coupled_step(self, target, state_x, state_y, draws):
        wide = RandomWalk(self.cov, scale=2 * self.scale)
        return self.step(target, state_x, draws)[0], wide.step(target, state_y, draws)[0]


class Recomputing(RandomWalk):
    # Where the proposals meet, Y gets X's proposal recomputed, off in the last bits, in
    # every other row; the rest meet.
    def coupled_step(self, target, state_x, state_y, draws):
        new_x, new_y = super().coupled_step(target, state_x, state_y, draws)
        recomputed = np.all(new_x.x == new_y.x, axis=1)
        recomputed[::2] = False
        y = np.where(recomputed[:, None], new_x.x * (1 + 4e-16), new_y.x)
        return new_x, State(y, target.log_prob(y))


class Stale(RandomWalk):
    # Y carries X's log-density.
    def coupled_step(self, target, state_x, state_y, draws):
        new_x, new_y = super().coupled_step(target, state_x, state_y, draws)
        return new_x, State(new_y.x, new_x.log_prob)


class SlightlyStale(RandomWalk):
    # Y's log-density is off by one part in a million, far beyond rounding.
    def coupled_step(self, target, state_x, state_y, draws):
        new_x, new_y = super().coupled_step(target, state_x, state_y, draws)
        return new_x, State(new_y.x, new_y.log_prob * (1 + 1e-6))


class StaleGradient(MALA):
    # Y carries X's gradient.
    def coupled_step(self, target, state_x, state_y, draws):
        new_x, new_y = super().coupled_step(target, state_x, state_y, draws)
        return new_x, State(new_y.x, new_y.log_prob, new_x.grad)


def positive_first(x):
    # A standard normal restricted to x_0 > 0.
    return np.where(x[..., 0] > 0, -0.5 * np.sum(x**2, axis=-1), -np.inf)


class FirstRow(RandomWalk):
    # X's acceptance reads the log-density of the first row's X.
    def coupled_step(self, target, state_x, state_y, draws):
        shared = State(state_x.x, np.full(len(state_x), state_x.log_prob[0]))
        new_x, new_y = super().coupled_step(target, shared, state_y, draws)
        stayed = np.all(new_x.x == state_x.x, axis=1)
        return State(new_x.x, np.where(stayed, state_x.log_prob, new_x.log_prob)), new_y


class Independent(RandomWalk):
    # Each chain steps alone: the marginals are right, but the chains never meet.
    def coupled_step(self, target, state_x, state_y, draws):
        return self.step(target, state_x, draws)[0], self.step(target, state_y, draws)[0]


def test_check_coupling_flags_a_wrong_marginal():
    report = check_coupling(
        WrongY(COV, scale=1.0), TARGET, [0.1, 0.2], [0.3, -0.1], n=4_000, rng=3
    )
    assert report.stay[1] < P_MIN < report.stay[0]
    assert report.moves[1] < P_MIN < report.moves[0]


class StuckCoordinate(RandomWalk):
    # Where the pair does not meet, Y's second coordinate stays where it was.
    def coupled_step(self, target, state_x, state_y, draws):
        new_x, new_y = super().coupled_step(target, state_x, state_y, draws)
        apart = np.any(new_x.x != new_y.x, axis=1)
        y = new_y.x.copy()
        y[apart, 1] = state_y.x[apart, 1]
        return new_x, State(y, target.log_prob(y))


@pytest.mark.parametrize("scale", [1.0, 1e-3, 1e3])
def test_check_coupling_sees_an_error_in_a_coordinate_of_any_scale(scale):
    # The moves were projected unscaled, so an error passed from a scale of 0.01 down.
    scales = np.array([1.0, scale])
    target = Target(lambda x: gaussian_log_prob(x / scales), vectorize=True)
    x, y = scales * [1.0, 1.5], scales * [-1.0, -1.0]
    cov = np.diag(scales**2)
    assert check_coupling(RandomWalk(cov), target, x, y, rng=3).passed(P_MIN)
    report = check_coupling(StuckCoordinate(cov), target, x, y, rng=3)
    assert min(report.moves) < 1e-10, report


def test_check_coupling_flags_a_coupling_that_reads_another_rows_state():
    # From copies of one pair, every row held the same state, and the p-values were those
    # of the right coupling; in a run, such a coupling biased E[x] by 6 standard errors.
    target = Target(gaussian_log_prob, vectorize=True)
    report = check_coupling(FirstRow(np.eye(1)), target, [0.0], [1.0], rng=8)
    assert report.stay[0] < P_MIN
    assert not report.passed()


def test_check_coupling_follows_chains_to_points_where_the_gradient_is_zeroed():
    # Its check of the caches evaluated the chains' new states as starts, which raise.
    target = Target(gaussian_log_prob, grad=lambda x: np.where(x > 1, np.nan, -x), vectorize=True)
    report = check_coupling(MALA(1.0, cov=np.eye(1)), target, [0.8], [0.9], n=2_000, rng=3)
    assert report.stale == 0
    assert target.n_grad_zeroed > 0


def test_check_coupling_flags_a_coupling_that_recomputes_y_where_the_chains_meet():
    report = check_coupling(Recomputing(COV), TARGET, [0.1, 0.2], [0.2, 0.1], n=2_000, rng=4)
    assert report.near_misses > 0
    assert report.met > 0
    assert not report.passed()


@pytest.mark.parametrize(
    ("kernel", "target", "y"),
    [
        (Stale(COV), TARGET, [0.3, -0.1]),
        (SlightlyStale(COV), TARGET, [0.3, -0.1]),
        (StaleGradient(0.8, cov=COV), TARGET, [0.3, -0.1]),
        # Y stays at a point of zero density, with X's finite log-density.
        (Stale(0.01 * np.eye(2)), Target(positive_first, vectorize=True), [-3.0, 0.0]),
    ],
    ids=["log-density", "log-density off by 1e-6", "gradient", "zero-density"],
)
def test_check_coupling_flags_a_stale_cache(kernel, target, y):
    report = check_coupling(kernel, target, [0.1, 0.2], y, n=2_000, rng=5)
    assert report.stale > 0
    assert not report.passed()


def test_check_coupling_accepts_chains_held_at_points_of_zero_density():
    target = Target(positive_first, vectorize=True)
    kernel = RandomWalk(0.01 * np.eye(2))
    report = check_coupling(kernel, target, [-3.0, 0.0], [-3.0, 0.1], n=100, rng=7)
    assert report.stale == 0


def test_check_coupling_leaves_a_seed_sequence_unchanged():
    seed = np.random.SeedSequence(7)
    first, second = (
        check_coupling(RandomWalk(COV), TARGET, [0.1, 0.2], [0.3, -0.1], n=500, rng=seed)
        for _ in range(2)
    )
    assert first == second


def test_check_coupling_flags_a_coupling_that_never_meets():
    report = check_coupling(Independent(COV), TARGET, [0.1, 0.2], [0.3, -0.1], n=2_000, rng=6)
    assert report.met == 0
    assert min(*report.stay, *report.moves) > P_MIN
    assert not report.passed()
    with pytest.raises(TypeError, match="alpha must be a real number"):
        report.passed("0.1")


@pytest.mark.parametrize(
    ("x", "y", "n", "error", "message"),
    [
        ([0.0, 0.0], [0.0], 10, ValueError, "x and y must be points"),
        ([0.0], [0.0], 1, ValueError, "n must be at least 2"),
        ([0.0], [0.0], 1e4, TypeError, "n must be an integer, not 10000.0"),
    ],
)
def test_check_coupling_rejects_invalid_arguments(x, y, n, error, message):
    with pytest.raises(error, match=message):
        check_coupling(RandomWalk(np.eye(len(x))), TARGET, x, y, n=n)


def funnel_block_warp(d):
    # Neal's funnel from its exact mode, factor and log marginal at nodes of v.
    v = np.linspace(-15.0, 15.0, 61)
    factors = np.exp(-v / 2)[:, None, None] * np.eye(d - 1)
    return GaussianBlockWarp(0, v, np.zeros((61, d - 1)), factors, -(v**2) / 18)


class Bent(Warp):
    # x = 1000 u below 0 and 1000 (e^(au) - 1) / a above, with log-determinant
    # log 1000 + a max(u, 0), which has a kink at 0.
    ndim = 1

    def __init__(self, a):
        self.a = a

    def u_to_x(self, u):
        return 1e3 * np.where(u > 0, np.expm1(self.a * np.maximum(u, 0)) / self.a, u)

    def x_to_u(self, x):
        return np.where(x > 0, np.log1p(self.a * np.maximum(x, 0) / 1e3) / self.a, x / 1e3)

    def log_det_jacobian(self, u):
        return np.log(1e3) + self.a * np.maximum(u[:, 0], 0)

    def grad_x_to_grad_u(self, x, grad_x):
        return grad_x * (1e3 + self.a * np.maximum(x, 0)) + self.a * (x > 0)


@pytest.mark.parametrize("width", [1.0, 5.0])
@pytest.mark.parametrize(
    ("warp", "example"),
    [
        (BoxWarp(np.zeros(100), 10.0 ** np.linspace(-8, 8, 100)), None),
        (BoxWarp([0.0, -np.inf, 1e6], [np.inf, 2.0, np.inf]), None),
        (ExponentialScaleWarp(0, np.r_[0.0, np.full(99, 0.5)]), examples.funnel(100)),
        (ExponentialScaleWarp(1, [2.0, 0.0], shifts=[1e6, -3.0]), None),
        (PolynomialShearWarp({1: {0: (1.0, 2.0)}}, shifts=[1.0, 1.0]), examples.banana()),
        (funnel_block_warp(20), examples.funnel(20)),
        (Bent(1.0), None),
    ],
    ids=["box in units from 1e-8 to 1e8", "bounds", "funnel", "shift", "banana", "block", "bent"],
)
def test_check_warp_passes_right_warps(warp, example, width):
    # At draws of N(0, width^2 I) in u, together and one alone.
    x = warp.u_to_x(width * np.random.default_rng(20).standard_normal((8, warp.ndim)))
    target = None
    if example is not None:
        target = Target(example.log_prob, grad=example.grad, vectorize=True)
    for points in (x, x[:1]):
        report = check_warp(warp, points, target=target)
        assert report.passed(), report.message
        assert report.round_trip.shape == report.log_det.shape == report.gradient.shape
        assert len(report.log_det) == len(points)


def test_check_warp_takes_steps_of_order_one_at_a_point_that_rounds_to_zero():
    # x_to_u maps the middle node, 0, to -5.6e-16, which is no scale for a step.
    report = check_warp(funnel_block_warp(5), np.zeros((1, 5)))
    assert report.passed(), report.message


def test_check_warp_differentiates_on_one_side_of_a_kink():
    # The steps start at a quarter of the points' range, 2, and one point is 1e-5 from a
    # kink of 1e-4: the long steps cross it, and agree with each other, to less than the
    # rounding of the short ones, on a wrong derivative, 0.5e-4.
    warp = Bent(1e-4)
    report = check_warp(warp, warp.u_to_x(np.array([[-1.0], [1e-5], [1.0]])))
    assert report.passed(), report.message


def test_check_warp_takes_the_scale_of_its_steps_from_the_points():
    # A driver in units of 1e-7, and coordinates of 1e3 and 1e-3 that it scales.
    warp = ExponentialScaleWarp(1, [5e6, 0.0, -5e6], [1.0, 2e-7, 0.0])
    u = np.random.default_rng(22).standard_normal((8, 3)) * [1e3, 1e-7, 1e-3]
    report = check_warp(warp, warp.u_to_x(u))
    assert report.passed(), report.message
    warp.log_det_jacobian = lambda u: 1e4 * u[:, 1]  # 0 at the exact warp; here about 1e-3
    assert not check_warp(warp, warp.u_to_x(u)).passed()


SCALE_WARP = ExponentialScaleWarp(1, [0.4, 0.0, -0.6, 0.3], [0.5, -1.0, 2.0, 0.0])
WARP_POINTS = SCALE_WARP.u_to_x(np.random.default_rng(21).standard_normal((6, 4)))


def scale_jacobian(x):
    # dx_j / du_k of SCALE_WARP, by hand.
    scale = np.exp((x[:, 1] + 1.0)[:, None] * SCALE_WARP.gamma)
    jacobian = scale[:, :, None] * np.eye(4)
    jacobian[:, :, 1] += SCALE_WARP.gamma * (x - SCALE_WARP.shifts)
    return jacobian


@pytest.mark.parametrize(
    ("changes", "wrong", "message"),
    [
        (
            {"log_det_jacobian": lambda u: -SCALE_WARP.log_det_jacobian(u)},
            "log_det",
            r"log_det_jacobian gives .* for log\|det J\|, not",
        ),
        (
            {"log_det_jacobian": lambda u: SCALE_WARP.log_det_jacobian(u) + 1e-3},
            "log_det",
            "the error is the same at every point, and a constant leaves a sampler exact",
        ),
        (
            {"grad_x_to_grad_u": lambda x, g: np.einsum("ijk,ij->ik", scale_jacobian(x), g)},
            "gradient",
            r"gives 0 for the derivative of log\|det J\| in u\[1\], not 0\.1,",
        ),
        (
            {
                "grad_x_to_grad_u": lambda x, g: (
                    np.einsum("ijk,ik->ij", scale_jacobian(x), g) + 0.1 * (np.arange(4) == 1)
                )
            },
            "gradient",
            r"gives .* for the derivative of x\[1\] in u\[\d\], not 0,",
        ),
        (
            {"x_to_u": lambda x: SCALE_WARP.x_to_u(x + 1e-4 * (np.arange(4) == 2))},
            "round_trip",
            r"x_to_u.* for x\[2\], .* an error of 0.0001",
        ),
        ({"grad_x_to_grad_u": lambda x, g: np.full_like(g, np.nan)}, "gradient", "nan"),
    ],
    ids=["sign", "constant", "no Jacobian term", "transposed", "another inverse", "NaN"],
)
def test_check_warp_names_the_wrong_method(changes, wrong, message):
    warp = ExponentialScaleWarp(1, SCALE_WARP.gamma, SCALE_WARP.shifts)
    for name, method in changes.items():
        setattr(warp, name, method)
    report = check_warp(warp, WARP_POINTS)
    assert not report.passed()
    assert "cannot resolve" not in report.message
    # The first line names the wrong method, and the errors of the checks before it, which
    # do not use it, are of rounding.
    assert re.search(message, report.message.splitlines()[0]), report.message
    errors = [report.round_trip, report.log_det, report.gradient]
    first = ["round_trip", "log_det", "gradient"].index(wrong)
    assert not np.abs(errors[first]).max() < 1e-5  # NaN counts as wrong
    assert all(np.abs(error).max() < 1e-6 for error in errors[:first])


def test_check_warp_reports_the_error_of_the_log_determinant_at_each_point():
    warp = ExponentialScaleWarp(1, SCALE_WARP.gamma, SCALE_WARP.shifts)
    warp.log_det_jacobian = lambda u: np.sin(u[:, 0])
    report = check_warp(warp, WARP_POINTS)
    u = SCALE_WARP.x_to_u(WARP_POINTS)
    expected = np.sin(u[:, 0]) - SCALE_WARP.log_det_jacobian(u)
    np.testing.assert_allclose(report.log_det, expected, rtol=0, atol=1e-6)
    assert f"points[{np.argmax(np.abs(expected))}]" in report.message
    assert "the same at every point" not in report.message


def test_check_warp_does_not_pass_a_point_where_differences_have_no_digits():
    # x keeps no digit of its distance to the bound at 1.
    report = check_warp(BoxWarp([1.0]), [[np.nextafter(1.0, 2.0)], [2.0]])
    assert "points[0]: finite differences cannot resolve" in report.message
    assert not report.passed()


def test_check_warp_compares_the_gradient_of_the_target_through_the_warp():
    example = examples.gaussian(4)
    for factor, passes in ((1.0, True), (1.001, False)):
        target = Target(example.log_prob, lambda x, c=factor: c * example.grad(x), vectorize=True)
        report = check_warp(SCALE_WARP, WARP_POINTS, target=target)
        assert report.passed() is passes, report.message
    assert "for the derivative of the log-density in u" in report.message
    assert "\n" not in report.message


def test_check_warp_refuses_a_method_that_writes_to_its_input():
    warp = ExponentialScaleWarp(1, SCALE_WARP.gamma)
    warp.x_to_u = lambda x: np.subtract(x, 1.0, out=x)
    with pytest.raises(ValueError, match="read-only"):
        check_warp(warp, WARP_POINTS)


def test_check_warp_rejects_invalid_arguments_and_outputs():
    warp = ExponentialScaleWarp(1, SCALE_WARP.gamma)
    with pytest.raises(TypeError, match="warp must be a Warp instance"):
        check_warp(ExponentialScaleWarp, WARP_POINTS)
    for points in (WARP_POINTS[0], WARP_POINTS[:, :3], np.empty((0, 4))):
        with pytest.raises(ValueError, match=r"points must have shape \(n, 4\) with n >= 1"):
            check_warp(warp, points)
    with pytest.raises(ValueError, match="points must be finite"):
        check_warp(warp, np.full((1, 4), np.inf))
    with pytest.raises(ValueError, match="target needs a gradient"):
        check_warp(warp, WARP_POINTS, target=Target(gaussian_log_prob, vectorize=True))
    # A column would broadcast against the log-densities.
    warp.log_det_jacobian = lambda u: u[:, 1:2]
    with pytest.raises(ValueError, match="log_det_jacobian must return shape"):
        check_warp(warp, WARP_POINTS)
    warp.x_to_u = lambda x: np.log(x)
    with pytest.raises(ValueError, match=r"x_to_u gives .* at points\[\d\]"):
        check_warp(warp, WARP_POINTS)


@pytest.mark.parametrize(("n_rows", "error"), [(0, ValueError), (2.5, TypeError)])
def test_random_draws_need_a_positive_integer_number_of_rows(n_rows, error):
    with pytest.raises(error, match="n_rows must be"):
        random_draws(n_rows)


@pytest.mark.parametrize(
    ("rng", "error", "message"),
    [
        ([1, 2], TypeError, "rng must be None, an integer"),
        (True, TypeError, "rng must be None, an integer"),
        (-1, ValueError, "rng must be a non-negative integer"),
    ],
)
def test_random_draws_take_the_seeds_that_a_run_takes(rng, error, message):
    with pytest.raises(error, match=message):
        random_draws(2, rng)


class Cached(RandomWalk):
    """A random walk that keeps log pi(x) + offset in a cache and accepts against it: with
    an offset of 0 the cache is right, with another it does not match its point. The
    returned log-densities are always fresh, so only the moves show the cache."""

    def __init__(self, cov, offset):
        super().__init__(cov, scale=1.0)
        self.offset = offset

    def init_extra(self, state):
        return {"cached": state.log_prob + self.offset}

    def _seen(self, state):
        return State(state.x, state.extra.get("cached", state.log_prob))

    def _returned(self, target, moved, like):
        log_prob = target.log_prob(moved.x)
        extra = {"cached": log_prob + self.offset} if "cached" in like.extra else {}
        return State(moved.x, log_prob, None, extra)

    def step(self, target, state, draws):
        moved, probability = super().step(target, self._seen(state), draws)
        return self._returned(target, moved, state), probability

    def coupled_step(self, target, state_x, state_y, draws):
        moved = super().coupled_step(target, self._seen(state_x), self._seen(state_y), draws)
        return tuple(
            self._returned(target, new, old)
            for new, old in zip(moved, (state_x, state_y), strict=True)
        )


@pytest.mark.parametrize("offset", [0.0, 1.0])
def test_check_coupling_reports_a_cache_whose_value_does_not_match_its_point(offset):
    report = check_coupling(Cached(COV, offset), TARGET, [0.0, 0.0], [0.3, -0.2], n=2000, rng=2)
    assert (report.stale > 0) == (offset != 0), report


def test_check_warp_fails_a_nan_where_the_differences_give_no_value():
    # Around 1e16 float64 does not resolve the steps of the differences.
    class Far(ExponentialScaleWarp):
        def u_to_x(self, u):
            return 1e-3 * u + [1e16, 0.0]

        def x_to_u(self, x):
            return 1e3 * (x - [1e16, 0.0])

        def log_det_jacobian(self, u):
            return np.full(len(u), np.nan)

        def grad_x_to_grad_u(self, x, grad_x):
            return 1e-3 * grad_x

    points = Far(0, [0.0, 0.0]).u_to_x(np.random.default_rng(0).normal(size=(3, 2)))
    report = check_warp(Far(0, [0.0, 0.0]), points)
    assert not report.passed()
    assert "log_det_jacobian gives nan" in report.message
