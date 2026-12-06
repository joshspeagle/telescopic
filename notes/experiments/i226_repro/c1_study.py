# Runs from the repository root at 4d72848, the head of #220, with PYTHONPATH=src:.
# Claim 1: Exp(1) target, E[x]=1. Repeat (plan, run) and record plain and CV estimates.
import numpy as np
from telescopic.control_variates import apply_control_variates, make_stein_field, stein_basis
from telescopic.planning import plan_sampler

from telescopic import Target


def lp(x):
    x = np.asarray(x)[:, 0]
    return np.where(x > 0, -x, -np.inf)


def gr(x):
    return np.where(np.asarray(x) > 0, -1.0, 0.0)


target = Target(lp, gr, vectorize=True)
init = lambda rng: rng.exponential(size=1)
h = lambda x: x[:, 0]
M, R = 200, 64
rows = []
for i in range(M):
    plan = plan_sampler(target, init, rng=10_000 + i)  # fresh plan each repeat
    res = plan.run(target, R, rng=20_000 + i)  # independent seed
    b = res.estimate(h)
    c = plan.estimate(target, res, h)
    z = stein_basis(target, res.measure, plan.stein_field)
    a = apply_control_variates(res.mean().replicates, z)
    # also a field the user builds by hand from the true moments (mean 1, var 1)
    z2 = stein_basis(target, res.measure, make_stein_field([1.0], [[1.0]]))
    a2 = apply_control_variates(res.mean().replicates, z2)
    rows.append(
        [
            b.value,
            b.interval[0] <= 1 <= b.interval[1],
            c.value,
            c.interval[0] <= 1 <= c.interval[1],
            float(a.value[0]),
            a.interval[0][0] <= 1 <= a.interval[1][0],
            float(a2.value[0]),
            a2.interval[0][0] <= 1 <= a2.interval[1][0],
            plan.strategy == "tamed",
        ]
    )
A = np.array(rows, dtype=float)
names = [
    "plain (Result.estimate)",
    "plan.estimate (CV)",
    "apply_control_variates, plan field",
    "apply_control_variates, make_stein_field([1],[[1]])",
]
print(
    f"M={M} independent (plan, run) pairs, R={R}, truth E[x]=1; tamed strategy in {int(A[:, 8].sum())}/{M}"
)
for j, n in enumerate(names):
    v, cv = A[:, 2 * j], A[:, 2 * j + 1]
    print(
        f"{n:55s} mean={v.mean():.4f} (MCSE {v.std(ddof=1) / np.sqrt(M):.4f})  bias={v.mean() - 1:+.4f}  "
        f"coverage={cv.mean():.3f} (MCSE {np.sqrt(cv.mean() * (1 - cv.mean()) / M):.3f})"
    )
