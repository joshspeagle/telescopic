import numpy as np
import pytest

from telescopic import Target
from telescopic.initial import Normal
from telescopic.kernels import MALA, Kernel, RandomWalk
from telescopic.tuning import scan_step_size
from telescopic.warnings import ConvergenceWarning

_q, _ = np.linalg.qr(np.random.default_rng(11).standard_normal((5, 5)))
COV = _q @ np.diag(np.logspace(0, 2, 5)) @ _q.T
PRECISION = np.linalg.inv(COV)
MEAN = np.array([1.5, -0.5, 0.8, -1.2, 0.3])
START = Normal(MEAN, COV)
# Unit vectors along the directions of variance 1 and 100.
LOW, HIGH = np.linalg.eigh(COV)[1][:, [0, -1]].T


def _log_prob(x):
    centered = x - MEAN
    return -0.5 * np.einsum("ni,ij,nj->n", centered, PRECISION, centered)


def _grad(x):
    return -(x - MEAN) @ PRECISION


GAUSSIAN = Target(_log_prob, grad=_grad, vectorize=True)
NO_GRAD = Target(_log_prob, vectorize=True)
MALA_AT = MALA(cov=COV).with_step_size


class _Scripted(Kernel):
    # Ignores its random numbers, so that each score follows from the formula by hand.
    # X moves by 1e-3 at the steps in `moves` and Y moves with it; Y meets X at step
    # `meet`, or sits at X + offset, or else at a distance from X shrunk by `shrink`.
    needs_grad = False
    ndim = None

    def __init__(self, moves=range(8), meet=None, offset=None, shrink=1.0):
        self.moves, self.meet, self.offset, self.shrink = set(moves), meet, offset, shrink
        self.t = 0

    def step(self, target, state, draws):
        raise NotImplementedError

    def coupled_step(self, target, state_x, state_y, draws):
        t, self.t = self.t, self.t + 1
        x, y = state_x.take(slice(None)), state_y.take(slice(None))
        x.x = state_x.x + (1e-3 if t in self.moves else 0.0)
        if self.meet is not None and t >= self.meet:
            y.x = x.x.copy()
        elif self.offset is not None:
            y.x = x.x + self.offset
        else:
            apart = state_x.x - state_y.x
            y.x = state_y.x + (x.x - state_x.x) + (1 - self.shrink) * apart
        return x, y


def _scan(plans, **kwargs):
    # plans maps each candidate to the arguments of its scripted kernel.
    return scan_step_size(
        lambda eps: _Scripted(**plans[eps]),
        NO_GRAD,
        START,
        COV,
        rng=0,
        candidates=list(plans),
        **kwargs,
    )


def test_scan_step_size_prefers_a_moderate_step_to_extreme_ones():
    step = scan_step_size(MALA_AT, GAUSSIAN, START, COV, rng=0, candidates=[1e-4, 0.5, 1.0, 50.0])
    assert step in (0.5, 1.0)


def test_scan_step_size_returns_a_point_of_its_default_grid_reproducibly():
    first = scan_step_size(MALA_AT, GAUSSIAN, START, COV, rng=7)
    grid = 1.4 * 5 ** (-1 / 6) * np.array([0.2, 0.35, 0.5, 0.7, 0.9, 1.15, 1.4, 1.7, 2.05])
    assert first in grid
    assert scan_step_size(MALA_AT, GAUSSIAN, START, COV, rng=7) == first


def test_scan_step_size_scores_a_kernel_without_gradients():
    step = scan_step_size(
        lambda scale: RandomWalk(COV, scale=scale),
        NO_GRAD,
        START,
        COV,
        rng=3,
        candidates=[0.01, 1.0, 20.0],
        target_acceptance=0.234,
    )
    assert step == 1.0


def test_scan_step_size_evaluates_gradients_for_a_kernel_after_one_without():
    def kernel_at(eps):
        return RandomWalk(COV, scale=eps) if eps < 0.5 else MALA(eps, cov=COV)

    step = scan_step_size(kernel_at, GAUSSIAN, START, COV, rng=0, candidates=[0.1, 1.0])
    assert step in (0.1, 1.0)


def test_scan_step_size_scores_an_earlier_meeting_higher():
    assert _scan({1.0: {"meet": 6}, 2.0: {"meet": 0}}) == 2.0


def test_scan_step_size_counts_a_meeting_at_the_last_step():
    # With 2 steps, pairs that meet at the second step score 50 (1 - 1/4) = 37.5 each, and
    # unmet pairs whose distance shrinks by exp(-2.78) score 18 * 2.78 = 50 each.
    plans = {1.0: {"moves": [0, 1], "meet": 1}, 2.0: {"moves": [0, 1], "shrink": np.exp(-1.39)}}
    assert _scan(plans, n_steps=2) == 2.0


def test_scan_step_size_scores_a_meeting_above_a_smaller_contraction():
    # In 1 step, a meeting scores 50 per pair, a contraction by exp(-2.2) 18 * 2.2 = 39.6.
    plans = {1.0: {"moves": [0], "shrink": np.exp(-2.2)}, 2.0: {"moves": [0], "meet": 0}}
    assert _scan(plans, n_steps=1) == 2.0


def test_scan_step_size_scores_a_contraction_above_none():
    assert _scan({1.0: {}, 2.0: {"offset": 0.3 * LOW}}) == 2.0


def test_scan_step_size_measures_contraction_in_the_metric_of_cov():
    # Candidate 2 ends 5 apart along variance 100 (0.5 whitened), candidate 1 2 apart
    # along variance 1 (2 whitened); in plain distance candidate 1 would be closer.
    assert _scan({1.0: {"offset": 2 * LOW}, 2.0: {"offset": 5 * HIGH}}) == 2.0


def test_scan_step_size_rules_out_a_candidate_accepting_less_than_8_percent():
    # Candidate 1 meets at once but accepts 1 of 16 proposals.
    assert _scan({1.0: {"moves": [], "meet": 0}, 2.0: {}}) == 2.0


def test_scan_step_size_scores_a_candidate_accepting_more_than_8_percent():
    # Candidate 2 meets at once and accepts 3 of 16 proposals.
    assert _scan({1.0: {}, 2.0: {"moves": [3], "meet": 0}}) == 2.0


def test_scan_step_size_penalizes_a_candidate_accepting_less_than_20_percent():
    # One pair for 8 steps, target 0.75. Candidate 1 accepts 6 of 8 proposals and never
    # meets: 25. Candidate 2 accepts 2 of 16 and meets at the last step: 50 (1 - 7/16) +
    # 25 exp(-12 * 0.625^2) = 28.4, less 80 * 0.075 = 6 for its acceptance rate.
    plans = {1.0: {"moves": range(6)}, 2.0: {"moves": [7], "meet": 7}}
    assert _scan(plans, n_pairs=1, target_acceptance=0.75) == 1.0


@pytest.mark.parametrize(("target_acceptance", "expected"), [(0.95, 1.0), (0.234, 2.0)])
def test_scan_step_size_scores_the_acceptance_rate_nearest_its_target(target_acceptance, expected):
    plans = {1.0: {}, 2.0: {"moves": [0, 1]}}
    assert _scan(plans, target_acceptance=target_acceptance) == expected


def test_scan_step_size_runs_every_candidate_on_the_same_starts_and_random_numbers():
    # One kernel for every candidate scores the same, so the tie goes to the smallest.
    for seed in range(3):
        step = scan_step_size(
            lambda eps: MALA(1.0, cov=COV), GAUSSIAN, START, COV, rng=seed, candidates=[3, 2, 1]
        )
        assert step == 1.0


def test_scan_step_size_does_not_depend_on_the_order_of_its_candidates():
    grid = [0.3, 0.6, 0.9, 1.2, 1.5, 1.8]
    first = scan_step_size(MALA_AT, GAUSSIAN, START, COV, rng=5, candidates=grid)
    assert scan_step_size(MALA_AT, GAUSSIAN, START, COV, rng=5, candidates=grid[::-1]) == first
    for other in set(grid) - {first}:
        pair = [other, first]
        assert scan_step_size(MALA_AT, GAUSSIAN, START, COV, rng=5, candidates=pair) == first


class _Diverging(MALA):
    # MALA at a step of at most 1 whose coupled step returns NaN positions above 10.
    def __init__(self, step_size):
        super().__init__(min(step_size, 1.0), cov=COV)
        self.diverges = step_size > 10.0

    def coupled_step(self, target, state_x, state_y, draws):
        if self.diverges:
            diverged = state_x.take(slice(None))
            diverged.x = np.full_like(diverged.x, np.nan)
            return diverged, state_y
        return super().coupled_step(target, state_x, state_y, draws)


def test_scan_step_size_rules_out_a_candidate_whose_chains_diverge():
    step = scan_step_size(_Diverging, GAUSSIAN, START, COV, rng=0, candidates=[50.0, 0.8])
    assert step == 0.8


def test_scan_step_size_falls_back_to_the_finite_candidate_accepting_most():
    # Both are out at this seed: candidate 1 runs MALA at 2.5, which accepts nothing, and
    # candidate 2 at 2.2, which accepts 4 of its 128 proposals.
    kernels = {1.0: MALA(2.5, cov=COV), 2.0: MALA(2.2, cov=COV)}
    with pytest.warns(ConvergenceWarning, match="returning 2, the finite candidate"):
        step = scan_step_size(kernels.get, GAUSSIAN, START, COV, rng=0, candidates=[1.0, 2.0])
    assert step == 2.0


def test_scan_step_size_falls_back_to_the_smaller_of_two_candidates_accepting_nothing():
    kernels = {1.0: MALA(2.5, cov=COV), 2.0: MALA(2.6, cov=COV)}
    with pytest.warns(ConvergenceWarning):
        step = scan_step_size(kernels.get, GAUSSIAN, START, COV, rng=0, candidates=[2.0, 1.0])
    assert step == 1.0


def test_scan_step_size_falls_back_to_the_smallest_candidate_when_none_stays_finite():
    with pytest.warns(ConvergenceWarning):
        step = scan_step_size(_Diverging, GAUSSIAN, START, COV, rng=0, candidates=[40.0, 20.0])
    assert step == 20.0


def test_scan_step_size_raises_when_every_start_has_log_density_minus_inf():
    outside = Target(lambda x: np.where(x[:, 0] > 100, 0.0, -np.inf), vectorize=True)
    with pytest.raises(ValueError, match="every start drawn from initial has log-density -inf"):
        scan_step_size(lambda eps: RandomWalk(COV, scale=eps), outside, START, COV, rng=0)


def test_scan_step_size_raises_at_a_start_whose_gradient_is_not_finite():
    broken = Target(_log_prob, grad=lambda x: np.full_like(x, np.nan), vectorize=True)
    with pytest.raises(ValueError, match="chains cannot start there"):
        scan_step_size(MALA_AT, broken, START, COV, rng=0)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n_pairs": 0}, "n_pairs must be at least 1"),
        ({"n_steps": 0}, "n_steps must be at least 1"),
        ({"target_acceptance": 1.2}, "target_acceptance must be in"),
        ({"candidates": []}, r"candidates must have shape \(d,\)"),
        ({"candidates": [-0.5, 1.0]}, "candidates must be positive"),
        ({"candidates": [np.nan]}, "candidates must be finite"),
        ({"candidates": [[0.5, 1.0]]}, r"candidates must have shape \(d,\)"),
    ],
)
def test_scan_step_size_rejects_invalid_arguments(kwargs, message):
    with pytest.raises(ValueError, match=message):
        scan_step_size(MALA_AT, GAUSSIAN, START, COV, rng=0, **kwargs)


@pytest.mark.parametrize(
    ("kernel_at", "target", "error", "message"),
    [
        ("not callable", GAUSSIAN, TypeError, "kernel_at must be callable"),
        (lambda step: object(), GAUSSIAN, TypeError, "Kernel"),
        (MALA_AT, NO_GRAD, ValueError, "needs the gradient"),
        (lambda step: MALA(step, cov=np.eye(2)), GAUSSIAN, ValueError, "works in 2 dimensions"),
    ],
)
def test_scan_step_size_rejects_bad_kernels_and_targets(kernel_at, target, error, message):
    with pytest.raises(error, match=message):
        scan_step_size(kernel_at, target, START, COV, rng=0)
