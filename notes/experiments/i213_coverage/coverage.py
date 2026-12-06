"""Coverage of the control variates' interval at small R (review of #213, reviewer r3).

Question: does the Student-t interval on the cross-fitted replicates cover like the plain
estimate's at R = 8 to 64?

Design: one run of 16,000 replicates per target (Gamma(1.5) through x = e^u with
RandomWalk; a 2-d Gaussian with correlation 0.7 with MALA; seed 12345), cut into
disjoint groups of R. In each group: the plain interval, the interval on the replicates
adjusted with the weights fitted on the whole pool (oracle, no fitting error), and the
package's cross-fit (_cross_fit, called directly, so that R = 8 on the Gaussian,
which the package returns plain, is fitted here). 95% intervals, t with R - 1 degrees of freedom.

Run: PYTHONPATH=src:notes/experiments/i213_coverage python notes/experiments/i213_coverage/coverage.py

Result (coverage.out, at the commit that adds it; Monte Carlo standard error of a
coverage about 0.005 at R = 8 and 0.014 at R = 64): on Gamma(1.5), x^2, the cross-fit
covers 0.89 to 0.91 at every R from 8 to 64, where the plain interval covers 0.94 to
0.96 and the oracle 0.95 to 0.96; on log x, 0.91 to 0.92 up to R = 32 and 0.96 at 64.
On the Gaussian, the cross-fit covers 0.93 to 0.95, near the plain and oracle intervals.
The oracle covers, so the shortfall comes from the fitting error of the weights, which
the t interval does not count.
"""

import numpy as np
from common import gamma_run, gauss_run
from scipy import stats

from telescopic.control_variates import _cross_fit, _stein_terms
from telescopic.warps import Pullback

N = 16_000
cases = {
    "gamma": (
        gamma_run,
        lambda x: np.column_stack([x[:, 0] ** 2, np.log(x[:, 0])]),
        [3.75, stats.gamma(1.5).expect(np.log)],
    ),
    "gauss": (
        gauss_run,
        lambda x: np.column_stack([x[:, 0] ** 2, x[:, 0] * x[:, 1]]),
        [1.0, 0.7],
    ),
}
for name, (run, h, truth) in cases.items():
    result, target = run(N, np.random.default_rng(12345))
    warp = result.kernel.warp if isinstance(result.kernel, Pullback) else None
    z, values = _stein_terms(result, target, warp), result.measure.per_replicate(h)
    design = np.column_stack([np.ones(len(z)), z])
    for j, true in enumerate(truth):
        beta = np.linalg.lstsq(design, values[:, j], rcond=None)[0][1:]
        oracle = values[:, j] - z @ beta
        print(f"{name} h{j}: variance ratio of the oracle {values[:, j].var() / oracle.var():.1f}")
        for R in (8, 16, 32, 64):
            groups = len(values) // R
            covered = {"plain": 0, "oracle": 0, "cross-fit": 0}
            for g in range(groups):
                rows = slice(g * R, (g + 1) * R)
                correction, _ = _cross_fit(z[rows], values[rows, j : j + 1])
                for arm, v in (
                    ("plain", values[rows, j]),
                    ("oracle", oracle[rows]),
                    ("cross-fit", values[rows, j] - correction[:, 0]),
                ):
                    half = stats.t.ppf(0.975, R - 1) * stats.sem(v)
                    covered[arm] += abs(v.mean() - true) <= half
            print(
                f"  R = {R:2d}, {groups:5d} groups: "
                + ", ".join(f"{arm} {c / groups:.3f}" for arm, c in covered.items())
            )
