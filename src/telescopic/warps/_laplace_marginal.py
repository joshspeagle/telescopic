"""The mode of a block given its drivers, and the drivers' Laplace marginal."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from typing import NamedTuple

import numpy as np
from scipy.special import logsumexp

from telescopic._linalg import symmetric_eigen
from telescopic._types import BoolArray, FloatArray, IndexArray
from telescopic.kernels.independence import MultivariateT
from telescopic.target import Target
from telescopic.warps.pullback import _PullbackTarget

# Newton's method for the block's conditional mode: forward differences of the gradient at
# this share of each coordinate's conditional standard deviation; until the step is this many
# standard deviations long; at most this many iterations, cuts of a step to a third, and
# one-gradient steps with a neighbor's factor before it; the smallest eigenvalue of the
# negative Hessian, scaled to a unit diagonal, that is told from a singular one.
_DIFFERENCE = 1e-3
_DECREMENT = 1e-2
_NEWTON = 30
_CUTS = 12
_CHORDS = 8
_SINGULAR = 1e-11
# The climb to the maximum of the drivers' marginal gives up at steps this short.
_SHORTEST = 0.02
_BATCH_NUMBERS = 2**22


class _Fit(NamedTuple):
    """How close a proposal is to the target, from independent draws of it."""

    effective: float  # (sum w)^2 / (n sum w^2) of the importance weights
    acceptance: float  # of independence Metropolis-Hastings from it, once the chain has settled
    log_mass: float  # the log of the mean weight: the target's mass where the draws land

    @property
    def log_overlap(self) -> float:
        """The log of the mean of min(w, w') over two draws.

        A settled chain accepts a proposal at the rate E[min(w, w')] / E[w], and E[w], the
        target's mass, is the same for every proposal. So this compares proposals by that rate,
        also where the draws of a poor one show a small part of the mass.
        """
        return math.log(self.acceptance) + self.log_mass if self.acceptance > 0 else -math.inf


_NO_FIT = _Fit(0.0, 0.0, -math.inf)


def _weigh(log_weights: FloatArray) -> _Fit:
    """The fit of a proposal from the log importance weights at draws of it."""
    finite = np.where(np.isnan(log_weights), -np.inf, log_weights)
    if not np.isfinite(finite.max()):
        return _NO_FIT
    n = len(finite)
    w = np.exp(np.sort(finite) - logsumexp(finite))
    # The i-th smallest weight is the smaller one of n - 1 - i pairs.
    acceptance = 2 * float(w @ np.arange(n - 1, -1, -1)) / max(n - 1, 1)
    log_mass = float(logsumexp(finite)) - math.log(n)
    return _Fit(1 / float(w @ w) / n, acceptance, log_mass)


def _measure(target: Target | _PullbackTarget, proposal: MultivariateT, x: FloatArray) -> _Fit:
    """The fit of a proposal to a target from independent draws x of it."""
    return _weigh(target.log_prob(x) - proposal.log_density(x))


class _Modes(NamedTuple):
    # At each value of the drivers: the block's conditional mode, the factor of its precision,
    # the log of the Laplace approximation of the drivers' marginal, and whether it was found.
    mode: FloatArray
    factor: FloatArray
    log_marginal: FloatArray
    found: BoolArray

    @property
    def scale(self) -> FloatArray:
        # Each coordinate's conditional standard deviation given the others.
        out: FloatArray = 1 / np.sqrt(np.maximum((self.factor**2).sum(axis=2), 1e-300))
        return out

    @property
    def covariance(self) -> FloatArray:
        # The block's covariance at the first value of the drivers.
        inverse = np.linalg.inv(self.factor[0])
        out: FloatArray = inverse.T @ inverse
        return out

    def at(self, index: slice | IndexArray) -> _Modes:
        return _Modes(
            self.mode[index], self.factor[index], self.log_marginal[index], self.found[index]
        )


def _concatenated(parts: Iterable[_Modes]) -> _Modes:
    return _Modes(*(np.concatenate(field) for field in zip(*parts, strict=True)))


class _Conditional:
    # The target as a function of the drivers and the block.
    def __init__(self, target: Target, drivers: IndexArray, d: int) -> None:
        self.target, self.drivers = target, drivers
        self.block = np.setdiff1d(np.arange(d), drivers)

    def join(self, theta: FloatArray, block: FloatArray) -> FloatArray:
        shape = np.broadcast_shapes(theta.shape[:-1], block.shape[:-1])
        x = np.empty((*shape, len(self.drivers) + len(self.block)))
        x[..., self.drivers], x[..., self.block] = theta, block
        return x

    def _most_rows(self) -> int:
        # How many values of the drivers are taken at once, for the memory of their probes.
        r = len(self.block)
        return max(1, _BATCH_NUMBERS // ((r + 1) * (r + len(self.drivers))))

    def follow(self, theta: FloatArray, near: _Modes) -> _Modes:
        # The modes at theta from those at nearby values: steps with the nearby factor, of one
        # gradient each, for as long as each is at most half as long as the last; then Newton's.
        limit = self._most_rows()
        if len(theta) > limit:
            return _concatenated(
                self.follow(theta[i : i + limit], near.at(slice(i, i + limit)))
                for i in range(0, len(theta), limit)
            )
        m, best = near.mode.copy(), near.mode.copy()
        last = np.full(len(m), np.inf)
        live = np.arange(len(m))
        for _ in range(_CHORDS):
            log_prob, grad = self.target.log_prob_and_grad(self.join(theta[live], m[live]))
            factor = near.factor[live]
            try:
                white = np.linalg.solve(factor, grad[:, self.block, None])
            except np.linalg.LinAlgError:
                # With rows 1e46 apart in size, as at a scale of e^-131, rounding can leave a pivot
                # of 0 in a factor that is not singular. Newton's steps need no such solution.
                break
            length = np.linalg.norm(white[:, :, 0], axis=1)
            good = (log_prob > -np.inf) & (length <= 0.5 * last[live])
            live, white, length, factor = live[good], white[good], length[good], factor[good]
            best[live], last[live] = m[live], length
            going = length > 0.1 * _DECREMENT
            live = live[going]
            if not len(live):
                break
            step = np.linalg.solve(factor[going].transpose(0, 2, 1), white[going])
            m[live] += step[:, :, 0]
        return self.modes(theta, best, near.scale)

    def modes(self, theta: FloatArray, mode: FloatArray, scale: FloatArray) -> _Modes:
        # Newton's method for the block at every row of theta at once, from the points mode;
        # scale gives the steps of the first differences. r + 1 gradients per row and step.
        r = len(self.block)
        limit = self._most_rows()
        if len(theta) > limit:
            return _concatenated(
                self.modes(theta[i : i + limit], mode[i : i + limit], scale[i : i + limit])
                for i in range(0, len(theta), limit)
            )
        n = len(theta)
        m, s = mode.copy(), scale.copy()
        out = _Modes(m, np.tile(np.eye(r), (n, 1, 1)), np.full(n, -np.inf), np.zeros(n, bool))
        live = np.arange(n)
        for _ in range(_NEWTON):
            if not len(live):
                break
            log_prob, grad, hessian = self._differences(theta[live], m[live], s[live])
            root = np.sqrt(np.maximum(np.abs(np.diagonal(hessian, axis1=1, axis2=2)), 1e-300))
            with np.errstate(over="ignore", invalid="ignore"):
                hessian = hessian / root[:, :, None] / root[:, None]
                slope = grad / root
            # Outside the support, or where the density hardly depends on a coordinate or
            # meets a wall, there is nothing to solve. Far past 1e100, eigh raises.
            usable = (
                (log_prob > -np.inf)
                & (np.abs(hessian) < 1e100).all(axis=(1, 2))
                & np.isfinite(slope).all(axis=1)
            )
            live, log_prob, slope = live[usable], log_prob[usable], slope[usable]
            root, hessian = root[usable], hessian[usable]
            if not len(live):
                break
            values, vectors = symmetric_eigen(hessian)
            # Away from a maximum, the size of the curvature still gives an ascent step. Where the
            # density is concave, the step is Newton's own, however small a curvature: the common
            # mean of a centered block bends 1e-6 times as much as its effects.
            concave = values[:, :1] > _SINGULAR
            size = np.where(concave, values, np.maximum(np.abs(values), 1e-3))
            with np.errstate(over="ignore", invalid="ignore"):
                turned = np.einsum("nji,nj->ni", vectors, slope) / size
                white = np.einsum("nij,nj->ni", vectors, turned)
                step = white / root
                decrement = (slope * white).sum(axis=1)
            done = (values[:, 0] > _SINGULAR) & (decrement < _DECREMENT**2)
            rows = live[done]
            factor = root[done][:, :, None] * np.linalg.cholesky(hessian[done])
            log_det = np.log(np.diagonal(factor, axis1=1, axis2=2)).sum(axis=1)
            m[rows] += step[done]
            out.factor[rows] = factor
            out.log_marginal[rows] = log_prob[done] + 0.5 * decrement[done] - log_det
            out.found[rows] = True
            s[live] = 1 / root
            live, step, log_prob = live[~done], step[~done], log_prob[~done]
            live = live[self._climb(theta, m, live, step, log_prob)]
        return out

    def _differences(
        self, theta: FloatArray, m: FloatArray, s: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        n, r = m.shape
        moves = (_DIFFERENCE * s)[:, :, None] * np.eye(r)
        probes = np.concatenate([m[:, None], m[:, None] + moves], axis=1)
        x = self.join(theta[:, None], probes)
        log_prob, grad = self.target.log_prob_and_grad(x.reshape(-1, x.shape[-1]))
        grad = grad.reshape(x.shape)[:, :, self.block]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            hessian = (grad[:, :1] - grad[:, 1:]) / (_DIFFERENCE * s)[:, :, None]
        hessian = 0.5 * (hessian + hessian.transpose(0, 2, 1))
        inside = (log_prob.reshape(n, -1) > -np.inf).all(axis=1)
        hessian[~inside] = np.nan
        return log_prob.reshape(n, -1)[:, 0], grad[:, 0], hessian

    def _climb(
        self,
        theta: FloatArray,
        m: FloatArray,
        live: IndexArray,
        step: FloatArray,
        log_prob: FloatArray,
    ) -> BoolArray:
        # Takes each step, cut to a third until the density does not fall; whether each moved.
        moved = np.zeros(len(live), bool)
        length = 1.0
        for _ in range(_CUTS):
            rest = np.flatnonzero(~moved)
            if not len(rest):
                break
            rows = live[rest]
            tried = m[rows] + length * step[rest]
            value = self.target.log_prob(self.join(theta[rows], tried))
            good = value >= log_prob[rest] - 1e-9 * np.abs(log_prob[rest])
            m[rows[good]] = tried[good]
            moved[rest[good]] = True
            length /= 3
        return moved

    def fit(self, theta: FloatArray, modes: _Modes, z: FloatArray) -> _Fit:
        # The fit of the block's Gaussian at one value of the drivers, from normals z.
        x = modes.mode[0] + np.linalg.solve(modes.factor[0].T, z.T).T
        return _weigh(self.target.log_prob(self.join(theta, x)) + 0.5 * (z * z).sum(axis=1))


def _regressions(covariance: FloatArray) -> tuple[FloatArray, FloatArray]:
    # The standard deviations, and a row for each coordinate with the move of all by regression
    # on it when it moves by one of them.
    scales = np.sqrt(np.diag(covariance))
    return scales, covariance / scales[:, None]


class _Surface:
    # The Laplace marginal of the drivers, each evaluation started from the best so far;
    # unit is the scale of each driver, in which the climb takes its steps.
    def __init__(
        self,
        conditional: _Conditional,
        theta: FloatArray,
        best: _Modes,
        fit: _Fit,
        unit: FloatArray,
    ) -> None:
        self.conditional, self.theta, self.best, self.fit = conditional, theta, best, fit
        self.unit = unit
        self.curvature = np.diag(1 / unit**2)

    def __call__(self, theta: FloatArray) -> _Modes:
        return self.conditional.follow(theta, self.best.at(np.zeros(len(theta), dtype=np.intp)))

    def held(self, i: int, value: float) -> _Surface:
        # A copy with driver i moved to a value, the others and the block where they are.
        theta = self.theta.copy()
        theta[i] = value
        return _Surface(self.conditional, theta, self(theta[None]), self.fit, self.unit)

    def climb(
        self,
        free: IndexArray | None = None,
        until: Callable[[FloatArray], bool] = lambda theta: False,
    ) -> bool:
        # Newton's method with central differences for the maximum of the marginal over the
        # free drivers, by default all, and its curvature there; whether it got there, or
        # to a place where until holds. A
        # neighbor higher than the center is taken instead, and the differences shrink where
        # the block has no mode.
        free = np.arange(len(self.theta)) if free is None else free
        k, step = len(free), 0.5
        stencil = np.zeros((k * (k + 1) + 1, len(self.theta)))
        stencil[:, free] = _stencil(k) * self.unit[free]
        for _ in range(_NEWTON):
            if until(self.theta):
                return True
            moves = step * stencil
            around = self(self.theta + moves)
            values = np.where(around.found, around.log_marginal, -np.inf)
            top = int(np.argmax(values))
            origin = self.theta
            if top and values[top] > values[0] + 1e-9:
                self.theta, self.best = origin + moves[top], around.at(slice(top, top + 1))
            if not np.isfinite(values).all():
                step /= 2
                if step < _SHORTEST:
                    return False
                continue
            slope, curvature = _quadratic(values, step, k)
            self.curvature[np.ix_(free, free)] = curvature / np.outer(
                self.unit[free], self.unit[free]
            )
            size, vectors = symmetric_eigen(curvature)
            move = vectors @ ((vectors.T @ slope) / np.maximum(np.abs(size), 0.05))
            move *= min(1.0, 3.0 / max(float(np.abs(move).max()), 1e-300))
            if size[0] > 0 and slope @ move < 0.05:
                if step <= 0.75 / math.sqrt(size[-1]):
                    return True
                step = 0.5 / math.sqrt(size[-1])
                continue
            target = origin.copy()
            target[free] += move * self.unit[free]
            ahead = self(target[None])
            if ahead.found[0] and ahead.log_marginal[0] > self.best.log_marginal[0]:
                self.theta, self.best = target, ahead
            elif not top:
                step /= 2
                if step < _SHORTEST:
                    return False
        return False


def _stencil(k: int) -> FloatArray:
    # The center, then +-(e_i + e_j) for each j < i, and +-e_i for j = i.
    i, j = np.tril_indices(k)
    moves = np.maximum(np.eye(k)[i], np.eye(k)[j])
    return np.concatenate([np.zeros((1, k)), np.stack([moves, -moves], axis=1).reshape(-1, k)])


def _quadratic(values: FloatArray, step: float, k: int) -> tuple[FloatArray, FloatArray]:
    # The slope and the negative Hessian at the center from the values on the stencil.
    up, down = values[1::2], values[2::2]
    second = (up + down - 2 * values[0]) / step**2
    i, j = np.tril_indices(k)
    own = np.flatnonzero(i == j)
    mixed = np.where(i == j, second, 0.5 * (second - second[own][i] - second[own][j]))
    curvature = np.empty((k, k))
    curvature[i, j] = curvature[j, i] = -mixed
    return (up - down)[own] / (2 * step), curvature
