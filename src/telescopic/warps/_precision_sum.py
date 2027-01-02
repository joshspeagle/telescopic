"""The Gaussian of a block whose precisions add up over groups of drivers."""

from __future__ import annotations

import importlib
from collections.abc import Iterator, Sequence
from typing import NamedTuple

import numpy as np

from telescopic._types import BoolArray, FloatArray, IndexArray

_threadpools = importlib.import_module("threadpoolctl").ThreadpoolController()
_CHUNK_NUMBERS = 2**18
# The most that (sum_i |L^-1_ji| sqrt(s_i))^2 may be for a coordinate j is one over this, with s_i
# the sum of the sizes of the terms of P_ii. Rounding errors of these terms of e, relative to
# their sizes, change L_jj by at most about e times that, relative to it.
_LEAST = 1e-10
# A triangular matrix of at most this size is inverted whole.
_WHOLE = 16


class _Gaussian(NamedTuple):
    # Means (n, r), and lower factors L of the precisions, (n, s, s) with s = r or r + 1, even:
    # the bits of a product by BLAS can depend on whether a row starts at a multiple of 16
    # bytes. A last coordinate of its own, of precision 1, fills them up.
    mean: FloatArray
    factor: FloatArray


class _PrecisionSum:
    # With P_g and m_g the precision and the mean that group g of the drivers gives alone, and
    # P_c and m_c those at the center,
    #     P = P_c + sum_g (P_g - P_c),    P m = P_c m_c + sum_g (P_g m_g - P_c m_c):
    # the product of Gaussian factors that each depend on the drivers of one group. The parts
    # are the columns of each group: m_g, log L_jj and L_ij / L_jj after one that is not used
    # here. rows and cols are the entries of L that the last ones are, and center the columns
    # at the center. Products and factors of matrices take one BLAS thread, whose number would
    # change the last bits.
    def __init__(self, center: FloatArray, rows: IndexArray, cols: IndexArray, r: int) -> None:
        self._r, self._size = r, r + r % 2
        self._at, self._cols = rows * self._size + cols, cols
        self._on_diagonal = 1 + r + np.flatnonzero(rows == cols)
        self._center = self._gaussian(center[None])
        self._precision = self._center.factor[0] @ self._center.factor[0].T

    def chunks(self, n: int) -> Iterator[slice]:
        # At least one, which is empty where there are no rows.
        size = max(1, _CHUNK_NUMBERS // self._size**2)
        return (slice(start, start + size) for start in range(0, max(n, 1), size))

    def sum(self, parts: Sequence[FloatArray]) -> tuple[_Gaussian, BoolArray]:
        # The Gaussian at each row, and where there is one: where P is positive definite, by more
        # than rounding.
        r, n = self._r, len(parts[0])
        with _threadpools.limit(limits=1), np.errstate(all="ignore"):
            precision = np.tile((1 - len(parts)) * self._precision, (n, 1, 1))
            size = np.abs(_diagonal(precision))
            slope = np.zeros((n, self._size, 1))
            for part in parts:
                each = self._gaussian(part)
                upper = each.factor.transpose(0, 2, 1)
                own = each.factor @ upper
                precision += own
                size += _diagonal(own)
                slope += each.factor @ (upper @ self._column(each.mean - self._center.mean))
            factor = _cholesky(precision)
            inverse = _inverse(factor)
            away = inverse.transpose(0, 2, 1) @ (inverse @ slope)
            reach = np.abs(inverse) @ np.sqrt(size)[:, :, None]
            good = (_LEAST * reach**2 < 1).all(axis=(1, 2))
            good &= np.isfinite(away).all(axis=(1, 2))
        return _Gaussian(self._center.mean + away[:, :r, 0], factor), good

    def duals(
        self, parts: Sequence[FloatArray], at: _Gaussian, a: FloatArray, u: FloatArray
    ) -> list[FloatArray]:
        # For each group, the gradient in its columns of g . (m + L^-T u) - sum_i log L_ii, with
        # a = L^-1 g. With c = L^-T a and d_g = m - m_g, the gradient in P_g, of dP_g alone, is
        #     -L^-T (K + I / 2) L^-1 - (c d_g^T + d_g c^T) / 2,
        # K symmetric with a_j u_i / 2 at i >= j, and in m_g it is P_g c.
        out = []
        with _threadpools.limit(limits=1), np.errstate(all="ignore"):
            inverse = _inverse(at.factor)
            upper = inverse.transpose(0, 2, 1)
            a, u = self._column(a), self._column(u)
            # 2 K L^-1 by sums along the columns, since K is a product on either side of its
            # diagonal.
            below = np.cumsum(a * inverse, axis=1) - 0.5 * a * inverse
            above = np.cumsum((u * inverse)[:, ::-1], axis=1)[:, ::-1] - 0.5 * u * inverse
            shared = upper @ (u * below + a * above + inverse)
            c = upper @ a
            for part in parts:
                each = self._gaussian(part)
                outer = c @ self._column(at.mean - each.mean).transpose(0, 2, 1)
                # Twice the gradient in P_g times L_g is that in L_g.
                of_factor = -(shared + outer + outer.transpose(0, 2, 1)) @ each.factor
                of_mean = each.factor @ (each.factor.transpose(0, 2, 1) @ c)
                # That in L_ij at L_ij / L_jj fixed adds to that in log L_jj.
                dual = np.zeros_like(part)
                dual[:, 1 : 1 + self._r] = of_mean[:, : self._r, 0]
                entries = of_factor.reshape(len(part), -1)[:, self._at]
                dual[:, 1 + self._r :] = entries * _diagonal(each.factor)[:, self._cols]
                of_scale = (of_factor * each.factor).sum(axis=1)[:, : self._r]
                dual[:, self._on_diagonal] = of_scale
                out.append(dual)
        return out

    def _gaussian(self, columns: FloatArray) -> _Gaussian:
        r, size = self._r, self._size
        factor = np.zeros((len(columns), size * size))
        factor[:, self._at] = columns[:, 1 + r :]
        every = np.arange(size) * (size + 1)
        scale = np.exp(factor[:, every])
        factor[:, every] = 1.0
        whole = factor.reshape(-1, size, size) * scale[:, None, :]
        return _Gaussian(columns[:, 1 : 1 + r], whole)

    def _column(self, rows: FloatArray) -> FloatArray:
        return np.pad(rows, ((0, 0), (0, self._size - self._r)))[:, :, None]


def _diagonal(matrices: FloatArray) -> FloatArray:
    out: FloatArray = np.diagonal(matrices, axis1=1, axis2=2)
    return out


def _cholesky(matrices: FloatArray) -> FloatArray:
    # The lower factors, NaN for a matrix that is not positive definite.
    try:
        return np.linalg.cholesky(matrices)
    except np.linalg.LinAlgError:
        half = len(matrices) // 2
        if not half:
            return np.full_like(matrices, np.nan)
        return np.concatenate([_cholesky(matrices[:half]), _cholesky(matrices[half:])])


def _inverse(factors: FloatArray) -> FloatArray:
    # The inverses of lower triangular matrices, by halves.
    size = factors.shape[1]
    if size <= _WHOLE:
        out = np.zeros_like(factors)
        for i in range(size):
            out[:, i, i] = 1.0
            out[:, i] -= (factors[:, i, None, :i] @ out[:, :i])[:, 0]
            out[:, i] /= factors[:, i, i, None]
        return out
    half = size // 4 * 2
    first, last = _inverse(factors[:, :half, :half]), _inverse(factors[:, half:, half:])
    out = np.zeros_like(factors)
    out[:, :half, :half], out[:, half:, half:] = first, last
    out[:, half:, :half] = -last @ (factors[:, half:, :half] @ first)
    return out
