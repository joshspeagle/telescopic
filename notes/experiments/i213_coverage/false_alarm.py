"""How often the zero-mean check of the control variates fires on valid runs.

Question: the check leaves a training fold unfitted, with a warning, when the mean of a
column of its Stein terms is far from 0. On runs where E[z] = 0 holds, how often does
it fire, with the first threshold (4 standard errors) and with the package's
(the Student-t quantile at a false-alarm rate of 1e-3, split over 4 folds and 2d
columns)?

Design: the pools of coverage.py (16,000 replicates, seed 7 here), cut into disjoint
groups of R; in each group, the largest |mean| / standard error over folds and columns.

Run: PYTHONPATH=src:notes/experiments/i213_coverage python notes/experiments/i213_coverage/false_alarm.py

Result (false_alarm.out, at the commit that adds it): at R = 16 the threshold of 4
standard errors fires on 1.9% of Gamma(1.5) runs and 3.8% of Gaussian runs; the
package's threshold on 0.1% of both. At R = 32 it fires on 1 and 2 of 500 runs (0.2%
and 0.4%, against 0.1% were the Stein terms normal: their tails are heavier), and on
none at R = 64 and 256. A fold that is left unfitted stays unbiased; it only loses its
variance reduction.
"""

import numpy as np
from common import gamma_run, gauss_run
from scipy import stats

from telescopic.control_variates import _FALSE_ALARM, _FOLDS, _stein_terms
from telescopic.warps import Pullback

for name, run in (("gamma", gamma_run), ("gauss", gauss_run)):
    result, target = run(16_000, np.random.default_rng(7))
    warp = result.kernel.warp if isinstance(result.kernel, Pullback) else None
    z = _stein_terms(result, target, warp)
    for R in (16, 32, 64, 256):
        n = R - R // _FOLDS
        limit = stats.t.ppf(1 - _FALSE_ALARM / (2 * _FOLDS * z.shape[1]), n - 1)
        largest = []
        for g in range(len(z) // R):
            group = z[g * R : (g + 1) * R]
            folds = np.arange(R) % _FOLDS
            largest.append(
                max(
                    np.max(np.abs(train.mean(0)) / (train.std(0, ddof=1) / np.sqrt(n)))
                    for train in (group[folds != f] for f in range(_FOLDS))
                )
            )
        largest = np.array(largest)
        print(
            f"{name} R = {R:3d}, {len(largest):4d} groups: fires at 4 standard errors "
            f"{np.mean(largest > 4):.4f}, at the t limit {limit:.2f} {np.mean(largest > limit):.4f}"
        )
