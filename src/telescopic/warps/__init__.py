"""Composable diffeomorphic warps, geometry detectors, and pullback coupled kernels."""

# `import _name as _name` re-exports an internal name that other modules or the tests use.
from telescopic.warps._base import Warp
from telescopic.warps._block_detect import _BlockGrid as _BlockGrid
from telescopic.warps._block_detect import _detect_gaussian_block as _detect_gaussian_block
from telescopic.warps._block_detect import _grid_marginal as _grid_marginal
from telescopic.warps._block_detect import _grow as _grow
from telescopic.warps._block_detect import _minimum_degree as _minimum_degree
from telescopic.warps._block_detect import _rounding as _rounding
from telescopic.warps._block_detect import _sparse_order as _sparse_order
from telescopic.warps._block_detect import detect_gaussian_block_warp
from telescopic.warps._laplace_detect import _detect_laplace_block as _detect_laplace_block
from telescopic.warps._laplace_detect import detect_laplace_block_warp
from telescopic.warps._laplace_draws import (
    _laplace_block_from_draws as _laplace_block_from_draws,
)
from telescopic.warps._laplace_marginal import _NO_FIT as _NO_FIT
from telescopic.warps._laplace_marginal import _Fit as _Fit
from telescopic.warps._laplace_marginal import _measure as _measure
from telescopic.warps._laplace_marginal import _weigh as _weigh
from telescopic.warps.block import GaussianBlockWarp
from telescopic.warps.block import _entries as _entries
from telescopic.warps.coordinates import BoxWarp, ExponentialScaleWarp, PolynomialShearWarp
from telescopic.warps.detect import _find_exponential_warp as _find_exponential_warp
from telescopic.warps.detect import detect_exponential_warp, detect_polynomial_shear
from telescopic.warps.laplace import LaplaceBlockWarp
from telescopic.warps.pullback import Pullback
from telescopic.warps.pullback import _ComposedWarp as _ComposedWarp
from telescopic.warps.pullback import _PullbackTarget as _PullbackTarget
from telescopic.warps.pullback import _stein_features as _stein_features

__all__ = [
    "BoxWarp",
    "ExponentialScaleWarp",
    "GaussianBlockWarp",
    "LaplaceBlockWarp",
    "PolynomialShearWarp",
    "Pullback",
    "Warp",
    "detect_exponential_warp",
    "detect_gaussian_block_warp",
    "detect_laplace_block_warp",
    "detect_polynomial_shear",
]
