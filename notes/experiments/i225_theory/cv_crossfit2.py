# Runs from the repository root at 4d72848, the head of #220, with PYTHONPATH=src:.
"""Split the undercoverage of the cross-fitted interval (B of cv_crossfit.py) into its parts.

Same design as part 2 of cv_crossfit.py (Gamma(4), exact i.i.d. draws as replicates,
h = x, default field q = 25, K = 4). For the cross-fitted estimate, the coverage of
  (a) the package's interval, t_{R-1} s / sqrt(R);
  (b) an oracle interval with the true sd of the estimate (from the M repeats), which
      fails only if the estimate is not normal;
  (c) the package's interval with s^2 inflated by the mean shortfall Var(est)/E[s^2/R],
      which fails only through the randomness of s^2.
Also: the same with the bounded field (allow_unbounded_poly=False), and the fraction of
repeats whose fitted weights include a feature in 1/x (every feature here involves the
gradient (3/x - 1)).
"""

import numpy as np
from scipy import stats

from telescopic.control_variates import apply_control_variates, make_stein_field

rng = np.random.default_rng(2252)
shape = 4.0
for poly in (True, False):
    field = make_stein_field([4.0], [[4.0]], allow_unbounded_poly=poly)

    def zfeat(x, field=field):
        phi, div = field(x[:, None])
        return phi[:, :, 0] * ((shape - 1) / x - 1.0)[:, None] + div

    for r in (32, 128):
        m = 1500
        est = np.empty(m)
        s2 = np.empty(m)
        dev = np.empty(m)
        for i in range(m):
            x = rng.gamma(shape, size=r)
            hcv = apply_control_variates(x, zfeat(x)).replicates
            est[i] = hcv.mean()
            s2[i] = hcv.var(ddof=1) / r
        t = stats.t.ppf(0.975, r - 1)
        v = est.var(ddof=1)
        a = np.mean(np.abs(est - shape) <= t * np.sqrt(s2))
        b = np.mean(np.abs(est - shape) <= 1.959964 * np.sqrt(v))
        c = np.mean(np.abs(est - shape) <= t * np.sqrt(s2 * v / s2.mean()))
        zs = (est - shape) / np.sqrt(v)
        print(
            f"poly={poly} R={r} q={zfeat(np.ones(2)).shape[1]}: E[s2/R]/Var(est) {s2.mean() / v:.3f}; "
            f"coverage (a) package {a:.3f}  (b) oracle sd {b:.3f}  (c) s2 rescaled {c:.3f}; "
            f"estimate excess kurtosis {stats.kurtosis(zs):.1f}; "
            f"median s2/R / Var(est) {np.median(s2) / v:.3f}"
        )
