"""A warm-up of uncoupled Hamiltonian chains from the starts of a run toward its bulk."""

from __future__ import annotations

import numpy as np

from telescopic._types import FloatArray
from telescopic.kernels.base import evaluate, evaluate_proposal
from telescopic.target import Target

# The chains, their first iterations and the most of all, and the most leapfrog steps of one,
# whose number is uniform.
CHAINS = 16
STEPS = 320
MOST_STEPS = 2560
LEAPFROGS = 32
# The variances are refitted at these iterations, from the later half of the states so far.
_REFITS = (20, 40, 70, 110, 160, 220, 320, 450, 640, 900, 1280, 1800)
# The share of the chains that still climb in the last quarter where the warm-up goes on. Of 16
# that are level, 10 seem to in 23% of cases, which costs steps; a slow climb is easy to miss.
_CLIMBING = 0.6
_FIRST_STEP = 0.01
_ACCEPTANCE = 0.8


def warm_up(
    target: Target, starts: FloatArray, rng: np.random.Generator
) -> tuple[FloatArray, FloatArray]:
    """The states of uncoupled Hamiltonian Monte Carlo chains, of shape (steps, chains, d), and
    their log-densities.

    Each chain adapts its own step size by dual averaging, so one that starts where the
    density is steep does not slow the others; all share the variances, a diagonal metric.
    The number of steps is doubled for as long as most chains still climb at their end, as where
    the scales of a target differ much from its spread at the starts.
    The states are for fitting a kernel: the chains adapt all the way and are short.
    """
    n, d = starts.shape
    spread = starts.std(axis=0)
    scale = np.where(spread > 0, spread, 1.0)
    average = np.full(n, np.log(_FIRST_STEP))
    states, log_probs = np.empty((STEPS, n, d)), np.empty((STEPS, n))
    t = 0
    with target._nan_outside():
        now = evaluate(target, starts, True)
        x, log_prob, grad = now.x, now.log_prob, np.asarray(now.grad)
        while t < len(states) or (len(states) < MOST_STEPS and _climbs(log_probs)):
            if t == len(states):
                states = np.concatenate([states, np.empty_like(states)])
                log_probs = np.concatenate([log_probs, np.empty_like(log_probs)])
            if t in _REFITS:
                spread = states[t // 2 : t].reshape(-1, d).std(axis=0)
                scale = np.where(spread > 0, spread, scale)
            if t == 0 or t in _REFITS:
                log_step = np.full(n, average.mean())
                average, shift = log_step.copy(), log_step + np.log(10)
                error, since = np.zeros(n), 0
            step = (np.exp(log_step) * rng.uniform(0.8, 1.2))[:, None] * scale
            momentum = rng.standard_normal((n, d))
            start = log_prob - 0.5 * (momentum**2).sum(axis=1)
            y, slope, going = x, grad, np.ones(n, dtype=bool)
            for _ in range(int(rng.integers(1, LEAPFROGS + 1))):
                momentum = momentum + 0.5 * step * slope
                y = y + step * momentum
                reached = evaluate_proposal(target, y, going)
                going, slope = np.isfinite(reached.log_prob), np.asarray(reached.grad)
                momentum = momentum + 0.5 * step * slope
            end = reached.log_prob - 0.5 * (momentum**2).sum(axis=1)
            log_alpha = np.nan_to_num(np.where(going, end - start, -np.inf), nan=-np.inf)
            alpha = np.exp(np.minimum(0.0, log_alpha))
            moved = rng.random(n) < alpha
            x = np.where(moved[:, None], y, x)
            log_prob = np.where(moved, reached.log_prob, log_prob)
            grad = np.where(moved[:, None], slope, grad)
            states[t], log_probs[t] = x, log_prob
            since += 1
            error += (_ACCEPTANCE - alpha - error) / (since + 10)
            log_step = shift - np.sqrt(since) / 0.05 * error
            average += since**-0.75 * (log_step - average)
            t += 1
    return states, log_probs


def _climbs(log_probs: FloatArray) -> bool:
    # Whether most chains have a higher median in the last quarter than in the one before it.
    quarter = len(log_probs) // 4
    before = np.median(log_probs[-2 * quarter : -quarter], axis=0)
    rose = np.median(log_probs[-quarter:], axis=0) > before
    return bool(rose.mean() >= _CLIMBING)
