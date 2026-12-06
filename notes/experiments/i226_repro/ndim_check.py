# Runs from the repository root at 4d72848, the head of #220, with PYTHONPATH=src:.
# Pilot-fitted weights with and without ndim=1, Gamma(4) i.i.d. replicates, h = x.
import numpy as np
from scipy import stats

from telescopic.control_variates import (
    fit_control_weights,
    make_stein_field,
)

field = make_stein_field([4.0], [[4.0]])


def z(x):
    x = x[:, None]
    score = 3.0 / x - 1.0
    phi, div = field(x)
    return div + np.einsum("nqd,nd->nq", phi, score)


rng = np.random.default_rng(2026)
M, R = 1000, 32
t = stats.t.ppf(0.975, R - 1)
for ndim in (None, 1):
    for npil in (1024, 8192):
        cover = []
        res_sd = []
        for _ in range(M):
            xp = rng.gamma(4.0, size=npil)
            beta = fit_control_weights(z(xp), xp, ndim=ndim)
            x = rng.gamma(4.0, size=R)
            a = x - z(x) @ beta
            res_sd.append(a.std(ddof=1))
            cover.append(abs(a.mean() - 4.0) <= t * a.std(ddof=1) / np.sqrt(R))
        c = np.mean(cover)
        print(
            f"ndim={ndim} pilot={npil}: cover {c:.3f} (MCSE {np.sqrt(c * (1 - c) / M):.3f}), median sd of adjusted {np.median(res_sd):.2e}"
        )
