# Runs from the repository root at 4d72848, the head of #220, with PYTHONPATH=src:.
# Claim 2: Gamma(shape 4, scale 1), E[x]=4, i.i.d. exact draws, one draw per replicate.
import sys
import time

import numpy as np

from telescopic.control_variates import (
    apply_control_variates,
    fit_control_weights,
    make_stein_field,
)
from telescopic.results import _estimate

field = make_stein_field([4.0], [[4.0]])  # default basis, true mean and variance


def zrow(x):  # Stein features A phi(x), x shape (n,)
    phi, div = field(x[:, None])
    return phi[:, :, 0] * (3.0 / x - 1.0)[:, None] + div


truth = 4.0
M = int(sys.argv[1])
Rs = [int(r) for r in sys.argv[2:]]
for R in Rs:
    rng = np.random.default_rng(1000 + R)
    cov = {
        k: []
        for k in [
            "plain",
            "crossfit K=4 (default)",
            "crossfit K=2",
            "pilot (n=R, independent)",
            "pilot (n=1024, independent)",
            "split half (fit 1st, est 2nd)",
            "crossfit K=4, OLS fitter",
        ]
    }
    vals = {k: [] for k in cov}
    ols = lambda z, y: np.linalg.lstsq(z, y, rcond=None)[0]
    t0 = time.time()
    for _ in range(M):
        x = rng.gamma(4.0, 1.0, size=R)
        z = zrow(x)
        ests = {
            "plain": _estimate(x, 0.95),
            "crossfit K=4 (default)": apply_control_variates(x, z),
            "crossfit K=2": apply_control_variates(x, z, n_folds=2),
            "crossfit K=4, OLS fitter": apply_control_variates(x, z, fitter=ols),
        }
        for name, npil in [("pilot (n=R, independent)", R), ("pilot (n=1024, independent)", 1024)]:
            xp = rng.gamma(4.0, 1.0, size=npil)
            beta = fit_control_weights(zrow(xp), xp)
            ests[name] = _estimate(x - z @ beta, 0.95)
        hlf = R // 2
        beta = fit_control_weights(z[:hlf], x[:hlf])
        ests["split half (fit 1st, est 2nd)"] = _estimate(x[hlf:] - z[hlf:] @ beta, 0.95)
        for k, e in ests.items():
            lo, hi = np.ravel(e.interval)[0], np.ravel(e.interval)[-1]
            cov[k].append(lo <= truth <= hi)
            vals[k].append([float(np.ravel(e.value)[0]), float(np.ravel(e.standard_error)[0])])
    print(f"R={R}, M={M} repeats, {time.time() - t0:.0f}s; nominal 95%")
    for k, covered in cov.items():
        c = np.mean(covered)
        v = np.array(vals[k])
        print(
            f"  {k:32s} coverage={c:.3f} (MCSE {np.sqrt(c * (1 - c) / M):.3f})  bias={v[:, 0].mean() - truth:+.4f} "
            f"(MCSE {v[:, 0].std(ddof=1) / np.sqrt(M):.4f})  true sd={v[:, 0].std(ddof=1):.4f}  mean reported se={v[:, 1].mean():.4f}"
        )
    sys.stdout.flush()
