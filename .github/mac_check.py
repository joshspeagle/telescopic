"""Print a fingerprint of the test's runs, with fixed and with tuned kernels."""

import hashlib
import sys
import warnings

import numpy as np

sys.path.insert(0, "tests")
from test_control_variates import (  # noqa: E402
    MALA, LogWarp, Pullback, RandomWalk, ShiftWarp, gamma_grad, gamma_log_prob, sample,
)


warnings.simplefilter("ignore")
fixed = {
    "MALA": MALA(1.0, cov=[[1.5]]),
    "Shift": Pullback(RandomWalk([[1.5]]), ShiftWarp(1)),
    "LogShift": Pullback(Pullback(RandomWalk([[1.5]]), LogWarp(1)), ShiftWarp(1)),
}
out = []
for name, kernel in [*fixed.items(), ("tuned MALA", MALA())]:
    r = sample(
        gamma_log_prob, lambda g: np.exp(g.normal(size=1)) + 1.0, grad=gamma_grad,
        kernel=kernel, n_replicates=16, vectorize=True, rng=1,
    )
    e = np.asarray(r.estimate(lambda x: x).replicates, dtype=float).ravel()
    d = (e - e.mean()) ** 2
    digest = hashlib.sha256(e.tobytes()).hexdigest()[:10]
    out.append(f"{name}: {digest} share {d.max() / d.sum():.4f} {getattr(r.kernel, 'step_size', '')!r}")
print(" | ".join(out))
