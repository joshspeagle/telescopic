import os

import pytest
from hypothesis import settings

# Set before any test module imports numpy: the tests use small matrices, where more
# BLAS threads only add overhead and contention on a busy CPU.
for name in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(name, "1")

# deadline=None: a deadline turns a slow CI runner into a failure.
settings.register_profile("telescopic", max_examples=50, derandomize=True, deadline=None)
settings.load_profile("telescopic")


@pytest.fixture(autouse=True)
def no_automatic_gradients(request, monkeypatch):
    # The tests of automatic gradients import JAX and torch, for the rest of the process. A
    # sampler would then evaluate every log_prob once more as it is built, which the tests that
    # count evaluations would see or not by their order.
    if request.module.__name__ != "test_autodiff":
        # Imported here, after the variables above are set.
        from telescopic import _autodiff

        monkeypatch.setattr(_autodiff, "_TYPES", {})
