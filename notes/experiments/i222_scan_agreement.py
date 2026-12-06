"""scan_step_size in the package against pull request #219's function (#222).

Run from the repository's root, with BLAS on one thread:

    OMP_NUM_THREADS=1 PYTHONPATH=src:. \
        python notes/experiments/i222_scan_agreement.py > notes/experiments/i222_scan_agreement.out

The package's function was rewritten after review (start checks through `init_state`,
ties to the smaller step, a warning on the fallback); #219's function is the copy in
`i222_scan_step_size.py`. Both run on rotated Gaussians in 1, 2, 5 and 20 dimensions,
from two starts, at 4 seeds, with MALA, random-walk Metropolis and HMC, at the default
settings and at 3 pairs of 20 steps, and must return the same step size, or the same
error.
"""

import subprocess
import warnings

import numpy as np

from notes.experiments.i222_scan_step_size import scan_step_size as contributed
from telescopic import Target
from telescopic.initial import Normal
from telescopic.kernels import HMC, MALA, RandomWalk
from telescopic.tuning import scan_step_size

warnings.simplefilter("ignore")
commit = subprocess.run(
    ["git", "describe", "--always", "--dirty"], capture_output=True, text=True, check=True
).stdout.strip()
print("commit", commit, "numpy", np.__version__)


def outcome(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except ValueError as error:  # the same error counts as agreement
        return repr(error)


cases, disagree = 0, []
for d in (1, 2, 5, 20):
    rng = np.random.default_rng(d)
    basis, _ = np.linalg.qr(rng.standard_normal((d, d)))
    cov = basis @ np.diag(np.logspace(0, 2, d)) @ basis.T
    precision, mean = np.linalg.inv(cov), rng.standard_normal(d)
    target = Target(
        lambda x, p=precision, m=mean: -0.5 * np.einsum("ni,ij,nj->n", x - m, p, x - m),
        grad=lambda x, p=precision, m=mean: -(x - m) @ p,
        vectorize=True,
    )
    kernels = [
        ("MALA", lambda eps, c=cov: MALA(eps, cov=c), 0.574),
        ("RWMH", lambda eps, c=cov: RandomWalk(c, scale=eps), 0.234),
        ("HMC", lambda eps, c=cov: HMC(eps, 5, cov=c), 0.65),
    ]
    for start in (Normal(mean, cov), Normal(mean, 9 * cov)):
        for seed in range(4):
            for name, kernel_at, acceptance in kernels:
                for settings in ({}, {"n_pairs": 3, "n_steps": 20}):
                    args = (kernel_at, target, start, cov)
                    kwargs = {"rng": seed, "target_acceptance": acceptance, **settings}
                    old = outcome(contributed, *args, **kwargs)
                    new = outcome(scan_step_size, *args, **kwargs)
                    cases += 1
                    if old != new:
                        disagree.append((d, seed, name, settings, old, new))
print(cases, "cases,", len(disagree), "disagree")
for case in disagree:
    print(case)
