"""The base class of the warps, and the checks of the points they map."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from telescopic._types import FloatArray, real_array


class Warp(ABC):
    r"""An invertible smooth coordinate map :math:`x = T(u)` with tractable Jacobian.

    A warp maps unwarped coordinates :math:`u \in \mathbb{R}^d` to target coordinates
    :math:`x = T(u) \in \mathbb{R}^d`. Under :math:`T`, a target density :math:`\pi(x)`
    pulls back to

    .. math::

        \log \tilde{\pi}(u) = \log \pi(T(u)) + \log \lvert \det J_T(u) \rvert,

    with score

    .. math::

        \nabla_u \log \tilde{\pi}(u)
        = J_T(u)^\top \nabla_x \log \pi(x) + \nabla_u \log \lvert \det J_T(u) \rvert,

    where :math:`x = T(u)` and :math:`J_T(u)_{jk} = \partial x_j / \partial u_k`.
    Subclasses never mutate their input arrays.
    """

    @property
    @abstractmethod
    def ndim(self) -> int:
        """The dimension ``d`` of the warped and unwarped spaces.

        Returns
        -------
        int
        """

    @abstractmethod
    def u_to_x(self, u: npt.ArrayLike) -> FloatArray:
        """Map unwarped points ``u`` to target coordinates ``x = T(u)``.

        Parameters
        ----------
        u : array_like, shape (n, d)
            Points in unwarped coordinates, one per row.

        Returns
        -------
        ndarray, shape (n, d)
            Points in target coordinates.
        """

    @abstractmethod
    def x_to_u(self, x: npt.ArrayLike) -> FloatArray:
        """Map target points ``x`` to unwarped coordinates ``u = T^{-1}(x)``.

        Parameters
        ----------
        x : array_like, shape (n, d)
            Points in target coordinates, one per row.

        Returns
        -------
        ndarray, shape (n, d)
            Points in unwarped coordinates.
        """

    @abstractmethod
    def log_det_jacobian(self, u: npt.ArrayLike) -> FloatArray:
        r"""Log absolute Jacobian determinant :math:`\log \lvert \det J_T(u) \rvert`.

        Parameters
        ----------
        u : array_like, shape (n, d)
            Points in unwarped coordinates, one per row.

        Returns
        -------
        ndarray, shape (n,)
            Log absolute Jacobian determinant at each row.
        """

    @abstractmethod
    def grad_x_to_grad_u(self, x: npt.ArrayLike, grad_x: npt.ArrayLike) -> FloatArray:
        r"""Transform target scores :math:`\nabla_x \log \pi(x)` to :math:`\nabla_u \log \tilde{\pi}(u)`.

        Parameters
        ----------
        x : array_like, shape (n, d)
            Points in target coordinates, one per row.
        grad_x : array_like, shape (n, d)
            Target gradients :math:`\nabla_x \log \pi(x)` at the rows of ``x``.

        Returns
        -------
        ndarray, shape (n, d)
            Pulled-back gradients :math:`J_T(u)^\top \nabla_x \log \pi(x) + \nabla_u \log \lvert \det J_T(u) \rvert`.
        """

    def _forward(self, u: FloatArray) -> tuple[FloatArray, FloatArray, _Pull]:
        # x = T(u), log|det J_T(u)| and pull(grad_x, rows), the pulled-back gradient at
        # the given rows of x: what Pullback needs at proposals, which a warp may compute
        # together.
        x = self.u_to_x(u)

        def pull(grad_x: FloatArray, rows: Any = slice(None)) -> FloatArray:
            return self.grad_x_to_grad_u(x[rows], grad_x)

        return x, self.log_det_jacobian(u), pull

    def _inverse(
        self, x: FloatArray, grad_x: FloatArray | None = None
    ) -> tuple[FloatArray, FloatArray, FloatArray | None]:
        # u = T^-1(x), log|det J_T(u)| and, given grad_x, the pulled-back gradient: what
        # Pullback needs at states.
        u = self.x_to_u(x)
        grad_u = None if grad_x is None else self.grad_x_to_grad_u(x, grad_x)
        return u, self.log_det_jacobian(u), grad_u


_Pull = Callable[..., FloatArray]


def _points_and_gradients(
    x: npt.ArrayLike, grad_x: npt.ArrayLike, ndim: int
) -> tuple[FloatArray, FloatArray]:
    # Points and their gradients, of shape (n, ndim) each with one n.
    x_arr, g_arr = _points("x", x, ndim), _points("grad_x", grad_x, ndim)
    if len(x_arr) != len(g_arr):
        raise ValueError(
            f"x and grad_x must have the same number of rows, not {len(x_arr)} and {len(g_arr)}"
        )
    return x_arr, g_arr


def _points(name: str, values: npt.ArrayLike, ndim: int) -> FloatArray:
    # Fast path for float64 (n, d) arrays from kernels; full validation otherwise.
    if (
        isinstance(values, np.ndarray)
        and values.dtype == np.float64
        and values.ndim == 2
        and values.shape[1] == ndim
    ):
        return values
    array = real_array(name, values, f"real numbers of shape (n, {ndim})")
    if array.ndim != 2 or array.shape[1] != ndim:
        raise ValueError(f"{name} must have shape (n, {ndim}), not {array.shape}")
    return array


class _FusedWarp(Warp):
    # A warp that computes the map and its log-Jacobian together: _forward gives x, log|J| and
    # the function that pulls a score back, _inverse u, log|J| and the pulled score.
    @abstractmethod
    def _forward(self, u: FloatArray) -> tuple[FloatArray, FloatArray, _Pull]: ...

    @abstractmethod
    def _inverse(
        self, x: FloatArray, grad_x: FloatArray | None = None
    ) -> tuple[FloatArray, FloatArray, FloatArray | None]: ...

    def u_to_x(self, u: npt.ArrayLike) -> FloatArray:
        return self._forward(_points("u", u, self.ndim))[0]

    def x_to_u(self, x: npt.ArrayLike) -> FloatArray:
        return self._inverse(_points("x", x, self.ndim))[0]

    def log_det_jacobian(self, u: npt.ArrayLike) -> FloatArray:
        return self._forward(_points("u", u, self.ndim))[1]

    def grad_x_to_grad_u(self, x: npt.ArrayLike, grad_x: npt.ArrayLike) -> FloatArray:
        grad_u = self._inverse(*_points_and_gradients(x, grad_x, self.ndim))[2]
        return cast(FloatArray, grad_u)
