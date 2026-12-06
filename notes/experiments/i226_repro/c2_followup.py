# Runs from the repository root at 4d72848, the head of #220, with PYTHONPATH=src:.
# Does a well-estimated, fixed weight vector restore coverage? Fit beta once per repeat on a large
# independent pilot, then apply to R fresh i.i.d. Gamma(4,1) draws. Also report residual tail shape.
import numpy as np
from scipy import stats
from telescopic.control_variates import fit_control_weights, make_stein_field

from telescopic.results import _estimate

field = make_stein_field([4.0], [[4.0]])


def zrow(x):
    phi, div = field(x[:, None])
    return phi[:, :, 0] * (3.0 / x - 1.0)[:, None] + div


rng = np.random.default_rng(7)
print("q =", zrow(np.array([1.0])).shape[1], "features")
for npil in [1024, 8192, 65536]:
    M = 1000 if npil < 65536 else 300
    for R in [32, 128, 512]:
        hits = []
        for _ in range(M):
            xp = rng.gamma(4.0, 1.0, size=npil)
            beta = fit_control_weights(zrow(xp), xp)
            x = rng.gamma(4.0, 1.0, size=R)
            e = _estimate(x - zrow(x) @ beta, 0.95)
            hits.append(e.interval[0] <= 4.0 <= e.interval[1])
        c = np.mean(hits)
        print(
            f"pilot n={npil:6d} R={R:4d} M={M}: coverage={c:.3f} (MCSE {np.sqrt(c * (1 - c) / M):.3f})"
        )
# Residual shape with one large-pilot beta
xp = rng.gamma(4.0, 1.0, size=65536)
beta = fit_control_weights(zrow(xp), xp)
x = rng.gamma(4.0, 1.0, size=10**6)
r = x - zrow(x) @ beta
print(
    f"residual mean {r.mean():.5f} sd {r.std():.5f} skew {stats.skew(r):.2f} "
    f"excess kurtosis {stats.kurtosis(r):.1f}"
)
print(
    "residual quantiles 1e-4,0.01,0.5,0.99,1-1e-4:",
    np.round(np.quantile(r, [1e-4, 0.01, 0.5, 0.99, 1 - 1e-4]), 4),
)
# Exact identity: x = 4 - (A phi_lin + 4 A phi_const)/4, so h is in the span of two features
z = zrow(x[:5])
print("exact-span check:", np.round(4 - (z[:, 1] + 4 * z[:, 0]) / 4 - x[:5], 12))
