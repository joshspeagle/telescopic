# Runs from the repository root at 4d72848, the head of #220, with PYTHONPATH=src:.
import numpy as np
from scipy import stats

from telescopic.control_variates import fit_control_weights, make_stein_field

field = make_stein_field([4.0], [[4.0]])


def zrow(x):
    phi, div = field(x[:, None])
    return phi[:, :, 0] * (3.0 / x - 1.0)[:, None] + div


rng = np.random.default_rng(8)
xp = rng.gamma(4.0, 1.0, size=65536)
beta = fit_control_weights(zrow(xp), xp)
print("nonzero weights:", np.flatnonzero(np.abs(beta) > 0), np.round(beta[np.abs(beta) > 0], 4))
x = rng.gamma(4.0, 1.0, size=10**6)
r = x - zrow(x) @ beta
print(
    f"residual mean {r.mean():.5f} sd {r.std():.5f} skew {stats.skew(r):.2f} "
    f"excess kurtosis {stats.kurtosis(r):.1f}"
)
print(
    "residual quantiles 1e-4,.01,.5,.99,1-1e-4:",
    np.round(np.quantile(r, [1e-4, 0.01, 0.5, 0.99, 1 - 1e-4]), 4),
)
z = zrow(x[:5])
print("x - [4 - (Z_lin + 4 Z_const)/4]:", np.round(4 - (z[:, 1] + 4 * z[:, 0]) / 4 - x[:5], 12))
