# Targets of coverage.py (review of #213, reviewer r3).
import numpy as np

from telescopic import Target, sample
from telescopic.kernels import MALA, RandomWalk
from telescopic.warps import Pullback, Warp


class LogWarp(Warp):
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


def gamma_run(R, rng):
    result = sample(
        gamma_log_prob,
        lambda g: np.exp(g.normal(size=1)),
        grad=gamma_grad,
        kernel=Pullback(RandomWalk(), LogWarp(1)),
        n_replicates=R,
        vectorize=True,
        rng=rng,
        progress=False,
    )
    return result, Target(gamma_log_prob, gamma_grad, vectorize=True)


S = np.array([[1.0, 0.7], [0.7, 1.0]])
P = np.linalg.inv(S)


def gauss_log_prob(x):
    return -0.5 * np.einsum("ni,ij,nj->n", x, P, x)


def gauss_grad(x):
    return -x @ P


def gauss_run(R, rng):
    result = sample(
        gauss_log_prob,
        lambda g: 3 * g.normal(size=2),
        grad=gauss_grad,
        kernel=MALA(),
        n_replicates=R,
        vectorize=True,
        rng=rng,
        progress=False,
    )
    return result, Target(gauss_log_prob, gauss_grad, vectorize=True)
