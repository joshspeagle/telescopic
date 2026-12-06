import numpy as np
import pytest

from telescopic import Target
from telescopic.initial import Normal
from telescopic.kernels import MALA, Kernel, RandomWalk
from telescopic.tuning import scan_step_size

_q, _ = np.linalg.qr(np.random.default_rng(11).standard_normal((5, 5)))
COV = _q @ np.diag(np.logspace(0, 2, 5)) @ _q.T
PRECISION = np.linalg.inv(COV)
MEAN = np.array([1.5, -0.5, 0.8, -1.2, 0.3])
START = Normal(MEAN, COV)


def _log_prob(x):
    centered = x - MEAN
    return -0.5 * np.einsum("ni,ij,nj->n", centered, PRECISION, centered)


def _grad(x):
    return -(x - MEAN) @ PRECISION


GAUSSIAN = Target(_log_prob, grad=_grad, vectorize=True)
NO_GRAD = Target(_log_prob, vectorize=True)


def _mala(step):
    return MALA(step, cov=COV)


def test_scan_step_size_prefers_a_moderate_step_to_extreme_ones():
    step = scan_step_size(_mala, GAUSSIAN, START, COV, rng=0, candidates=[1e-4, 0.5, 1.0, 50.0])
    assert step in (0.5, 1.0)


def test_scan_step_size_returns_a_point_of_its_default_grid_reproducibly():
    first = scan_step_size(_mala, GAUSSIAN, START, COV, rng=7)
    grid = 1.4 * 5 ** (-1 / 6) * np.array([0.2, 0.35, 0.5, 0.7, 0.9, 1.15, 1.4, 1.7, 2.05])
    assert first in grid
    assert scan_step_size(_mala, GAUSSIAN, START, COV, rng=7) == first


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


class _Diverging(Kernel):
    # MALA whose coupled step returns NaN positions above a step size of 10.
    def __init__(self, step_size):
        self.step_size = step_size
        self._inner = MALA(min(step_size, 1.0), cov=COV)

    needs_grad = True

    @property
    def ndim(self):
        return self._inner.ndim

    def step(self, target, state, draws):
        return self._inner.step(target, state, draws)

    def coupled_step(self, target, state_x, state_y, draws):
        if self.step_size > 10.0:
            diverged = state_x.take(slice(None))
            diverged.x = np.full_like(diverged.x, np.nan)
            return diverged, state_y
        return self._inner.coupled_step(target, state_x, state_y, draws)


def test_scan_step_size_rules_out_a_candidate_whose_chains_diverge():
    step = scan_step_size(_Diverging, GAUSSIAN, START, COV, rng=0, candidates=[50.0, 0.8])
    assert step == 0.8


def test_scan_step_size_falls_back_to_the_finite_candidate_accepting_most():
    # Both are out, below an acceptance rate of 0.08: candidate 1 runs MALA at 2.5, which
    # accepts nothing, and candidate 2 at 2.2, which accepts 3% of its proposals.
    kernels = {1.0: MALA(2.5, cov=COV), 2.0: MALA(2.2, cov=COV)}
    step = scan_step_size(kernels.get, GAUSSIAN, START, COV, rng=0, candidates=[1.0, 2.0])
    assert step == 2.0


def test_scan_step_size_falls_back_to_the_smallest_candidate_when_none_stays_finite():
    step = scan_step_size(_Diverging, GAUSSIAN, START, COV, rng=0, candidates=[40.0, 20.0])
    assert step == 20.0


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"n_pairs": 0}, ValueError, "n_pairs must be at least 1"),
        ({"n_steps": 0}, ValueError, "n_steps must be at least 1"),
        ({"target_acceptance": 1.2}, ValueError, "target_acceptance must be in"),
        ({"candidates": []}, ValueError, "candidates must be"),
        ({"candidates": [-0.5, 1.0]}, ValueError, "candidates must be"),
        ({"candidates": [np.nan]}, ValueError, "candidates must be"),
        ({"candidates": [[0.5, 1.0]]}, ValueError, "candidates must be"),
    ],
)
def test_scan_step_size_rejects_invalid_arguments(kwargs, error, message):
    with pytest.raises(error, match=message):
        scan_step_size(_mala, GAUSSIAN, START, COV, rng=0, **kwargs)


@pytest.mark.parametrize(
    ("kernel_at", "target", "error", "message"),
    [
        ("not callable", GAUSSIAN, TypeError, "kernel_at must be callable"),
        (lambda step: object(), GAUSSIAN, TypeError, "Kernel"),
        (_mala, NO_GRAD, ValueError, "needs the gradient"),
        (lambda step: MALA(step, cov=np.eye(2)), GAUSSIAN, ValueError, "works in 2 dimensions"),
    ],
)
def test_scan_step_size_rejects_bad_kernels_and_targets(kernel_at, target, error, message):
    with pytest.raises(error, match=message):
        scan_step_size(kernel_at, target, START, COV, rng=0)
