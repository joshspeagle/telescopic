"""Experiment e6: the jackknife interval of the control variates on heavy-tailed replicates (#213).

Question. An adversarial reviewer of DECISIONS #311 found that on Student's t with 5
degrees of freedom, h = x^2, the jackknife interval of control_variate_estimate covers
about 0.84 at a nominal 0.95, below the plain interval on the same replicates. Does that
reproduce, on the package's own cross-fit, and is it the jackknife or the control
variates?

Design (from the review, rerun here, not pre-registered: it reproduces a reported
finding). Target t_5 in d = 1, sampled with the package's automatic kernel from N(0, 1)
starts. Two pools of 128,000 independent replicates, seeds 31 and 4141, each from runs
of 16,000 replicates seeded by SeedSequence(seed).spawn. h = x^2 (truth 5/3) and
1{|x| > 3} (truth 2 P(T > 3)). Groups of R = 12, 24, 64, 128, 256 consecutive
replicates, at most 4,000 groups. Intervals at 0.95, Student's t_{R-1}:
  plain   on the replicates;
  oracle  on the replicates adjusted by weights fitted on the whole pool;
  A       on the cross-fitted adjusted replicates, with their sample standard error;
  J       the package's: the cross-fit with its jackknife standard error.
Each coverage is given with its binomial standard error, and its median width over plain's.

Run: PYTHONPATH=src python notes/experiments/i213_coverage/e6_heavy_tail.py > notes/experiments/i213_coverage/e6_heavy_tail.out

Result (e6_heavy_tail.out). Reproduced. For x^2, J covers 0.819 to 0.866 from R = 12 to
256 on the two pools, against plain 0.890 to 0.924; the oracle weights cover 0.870 to
0.917, and from R = 64 0.870 to 0.888, so the shortfall is not the jackknife's: the Stein
terms of t_5, bounded functions of x, remove the light center of the variance of x^2 and
leave its tail, and Student's t on the adjusted values is too narrow whatever the
standard error. J covers more than A in every cell. The bias z of the cross-fitted
estimate is within 1.5 in pool 31 but -2.40 and -2.85 at R = 12 and 24 in pool 4141,
whose groups share one pool of replicates; the estimator is unbiased in theory, and on
this skewed target the mean of 4,000 estimates divided by their standard error is
itself skewed, so this is reported, not resolved. For the indicator, J covers 0.917 and
0.923 at R = 12 and 0.936 to 0.954 from R = 24. The package's interval needs adjusted
values that are not heavy-tailed, as the plain interval needs replicates that are not.
"""

import warnings

import numpy as np
from scipy import stats

from telescopic import Target, sample
from telescopic.control_variates import _cross_fit, _stein_terms

NU = 5.0
TRUTH = np.array([NU / (NU - 2), 2 * stats.t(NU).sf(3)])


def log_prob(x):
    return -(NU + 1) / 2 * np.log1p(x[:, 0] ** 2 / NU)


def grad(x):
    return (-(NU + 1) * x[:, 0] / (NU + x[:, 0] ** 2))[:, None]


def h(x):
    return np.column_stack([x[:, 0] ** 2, np.abs(x[:, 0]) > 3])


def initial(g):
    return g.normal(size=1)


def pool(seed, n=128_000, chunk=16_000):
    target = Target(log_prob, grad, vectorize=True)
    zs, values = [], []
    for s in np.random.SeedSequence(seed).spawn(n // chunk):
        result = sample(
            log_prob, initial, grad=grad, n_replicates=chunk, vectorize=True, rng=s, progress=False
        )
        zs.append(_stein_terms(result, target, None))
        values.append(result.measure.per_replicate(h))
    return np.vstack(zs), np.vstack(values).astype(float)


def report(z, v, sizes=(12, 24, 64, 128, 256), max_groups=4000):
    design = np.column_stack([np.ones(len(z)), z])
    oracle = v - z @ np.linalg.lstsq(design, v, rcond=None)[0][1:]
    for R in sizes:
        groups = min(max_groups, len(v) // R)
        t = stats.t.ppf(0.975, R - 1)
        hit = {k: np.zeros((groups, 2), bool) for k in ("plain", "oracle", "A", "J")}
        width = {k: np.zeros((groups, 2)) for k in hit}
        estimates = np.zeros((groups, 2))
        for g in range(groups):
            rows = slice(g * R, (g + 1) * R)
            adjusted, pseudo, _ = _cross_fit(z[rows], v[rows])
            error = stats.sem(pseudo)
            estimates[g] = adjusted.mean(0)
            for k, (m, se) in {
                "plain": (v[rows].mean(0), stats.sem(v[rows])),
                "oracle": (oracle[rows].mean(0), stats.sem(oracle[rows])),
                "A": (adjusted.mean(0), stats.sem(adjusted)),
                "J": (adjusted.mean(0), error),
            }.items():
                hit[k][g] = np.abs(m - TRUTH) <= t * se
                width[k][g] = 2 * t * se
        for j in range(2):
            parts = []
            for k in hit:
                c = hit[k][:, j].mean()
                ratio = np.median(width[k][:, j]) / np.median(width["plain"][:, j])
                parts.append(f"{k} {c:.3f}+-{np.sqrt(c * (1 - c) / groups):.3f}/{ratio:.2f}")
            bias = (estimates[:, j].mean() - TRUTH[j]) / (estimates[:, j].std() / np.sqrt(groups))
            print(f"  h{j} R={R:3d} G={groups}: " + "  ".join(parts) + f"  bias z {bias:+.2f}")


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    for seed in (31, 4141):
        z, v = pool(seed)
        print(f"pool {seed}: {len(v)} replicates", flush=True)
        report(z, v)
