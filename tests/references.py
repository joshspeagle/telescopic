"""Reference implementations, written independently of the package, and shared test helpers."""

import numpy as np
from scipy import special

from telescopic._random import root_seed
from telescopic.engine import Replicates, Settings
from telescopic.results import Result

# One-sample and frequency tests use this p-value threshold, which keeps each module's
# family-wise false-positive rate below about 1e-3 (CLAUDE.md: tolerances from the Monte
# Carlo error).
P_MIN = 1e-5

# The seeds data of Crowder (1978): germinated of sown on 21 plates, of two seed types and
# two root extracts.
GERMINATED = [10, 23, 23, 26, 17, 5, 53, 55, 32, 46, 10, 8, 10, 8, 23, 0, 3, 22, 15, 32, 3]
SOWN = [39, 62, 81, 51, 39, 6, 74, 72, 51, 79, 13, 16, 30, 28, 45, 4, 12, 41, 30, 51, 7]


def assert_same_replicates(a, b):
    # Every field but the wall time; the seed enters every array.
    for name, value in vars(a).items():
        if name not in ("seed", "seconds"):
            np.testing.assert_array_equal(value, getattr(b, name), err_msg=name)


def assert_z_scores(z_scores, n, seed):
    # The test plan's tolerance rule for z(n, rng), an array of z-scores from n draws: pass
    # if every |z| <= 4; if the largest is in (4, 6], pass if every |z| <= 4 in one rerun
    # with 4n draws and a seed derived from the first.
    z = z_scores(n, np.random.default_rng(seed))
    assert np.all(np.isfinite(z)), z
    largest = np.max(np.abs(z))
    if largest > 4:
        assert largest <= 6, f"|z| = {largest:.2f}"
        derived = np.random.SeedSequence(seed).spawn(1)[0]
        rerun = np.max(np.abs(z_scores(4 * n, np.random.default_rng(derived))))
        assert rerun <= 4, f"|z| = {largest:.2f}, then {rerun:.2f} with 4n draws"


def synthetic(
    meeting_times,
    values,
    *,
    k=0,
    m=None,
    lag=1,
    max_iter=None,
    tuning=None,
    excludes_censored=False,
):
    # One atom of weight 1 per replicate: its estimate is its value. A meeting time of -1
    # marks a censored pair, which has no atom with excludes_censored, as in the files that
    # left such pairs out. m is k unless given.
    tau = np.asarray(meeting_times, dtype=np.float64)
    tau[tau < 0] = np.inf
    owner = np.flatnonzero(np.isfinite(tau)) if excludes_censored else np.arange(len(tau))
    values = np.asarray(values, dtype=np.float64)
    return Result(
        Replicates(
            seed=root_seed(0),
            settings=Settings(k, k if m is None else m, lag, max_iter=max_iter),
            index=np.arange(len(tau)),
            meeting_time=tau,
            atoms=values[owner] if values.ndim == 2 else values[owner, None],
            weights=np.ones(len(owner)),
            owner=owner,
            distance_owner=np.zeros(0, dtype=np.int64),
            distance_time=np.zeros(0, dtype=np.int64),
            distance=np.zeros(0),
            zero_density=np.zeros(0, dtype=np.int64),
            requested=np.arange(len(tau)),
            excludes_censored=excludes_censored,
        ),
        tuning=tuning,
    )


class Normal:
    """A univariate normal with the methods of a frozen SciPy one, and faster to build."""

    def __init__(self, mean, sd):
        self.mean, self.sd = mean, sd

    def rvs(self, *, random_state):
        return self.mean + self.sd * random_state.standard_normal()

    def logpdf(self, value):
        return -0.5 * ((value - self.mean) / self.sd) ** 2 - np.log(self.sd * np.sqrt(2 * np.pi))

    def ppf(self, u):
        return self.mean + self.sd * special.ndtri(u)


class Counted:
    # A vectorized function that counts the points it is evaluated at.
    def __init__(self, function):
        self.function, self.points = function, 0

    def __call__(self, x):
        self.points += len(x)
        return self.function(x)


class Failing:
    # A log-density, the standard normal one by default, that raises `error` once, at its
    # evaluation number `at`.
    def __init__(self, at, error=None, log_prob=None):
        self.at, self.calls = at, 0
        self.error = ValueError(f"failed at evaluation {at}") if error is None else error
        self.log_prob = gaussian_log_prob if log_prob is None else log_prob

    def __call__(self, x):
        self.calls += 1
        if self.calls == self.at:
            raise self.error
        return self.log_prob(x)


def assert_same_outputs(a, b):
    # The replicates' outputs, without the evaluations, the wall time and the abandoned
    # replicates, which depend on how a run was split.
    for name, value in vars(a).items():
        if name not in (
            "seed",
            "seconds",
            "abandoned",
            "n_log_prob",
            "n_grad",
            "n_grad_zeroed",
            "n_outside_support",
        ):
            np.testing.assert_array_equal(value, getattr(b, name), err_msg=name)


def dense(d):
    # A dense covariance near the identity, so that most proposals are accepted.
    a = np.random.default_rng(14).standard_normal((d, d))
    return (a @ a.T + d * np.eye(d)) / (2 * d)


def never_called(x):
    # A log_prob that must not be called, beside a log_prob_and_grad.
    raise AssertionError("log_prob was called")


def gaussian_log_prob(x):
    # The standard normal log-density, up to a constant, of a point or of rows of points.
    return -0.5 * np.sum(np.square(x), axis=-1)


def reflection(mu_x, mu_y, chol, z, u):
    # Jacob, O'Leary & Atchadé (2020), section 4.1.
    delta = np.linalg.solve(chol, mu_x - mu_y)
    x = mu_x + chol @ z
    if np.log(u) < -(z @ delta) - delta @ delta / 2:
        return x, x, True
    e = delta / np.linalg.norm(delta)
    return x, mu_y + chol @ (z - 2 * (e @ z) * e), False


def maximal_table(p, q):
    # P(i = a, j = b) under the maximal coupling of discrete p and q: the overlap on the
    # diagonal, and the normalized residuals, independent, elsewhere.
    overlap = np.minimum(p, q)
    alpha = overlap.sum()
    table = np.diag(overlap)
    if alpha < 1:
        table += np.outer(p - overlap, q - overlap) / (1 - alpha)
    return table


def metropolis(current, proposal, log_prob, u):
    return proposal if np.log(u) < log_prob(proposal) - log_prob(current) else current


def dual_averaging(acceptance, step_size, goal, n_steps=1000):
    # Hoffman & Gelman (2014), algorithm 5, with gamma = 0.05, t0 = 10, kappa = 0.75 and
    # mu = log(10 step_size), for an acceptance probability that is a function of the
    # step size.
    mu, h_bar, log_bar = np.log(10 * step_size), 0.0, 0.0
    for m in range(1, n_steps + 1):
        h_bar = (1 - 1 / (m + 10)) * h_bar + (goal - acceptance(step_size)) / (m + 10)
        log_step = mu - np.sqrt(m) / 0.05 * h_bar
        log_bar = m**-0.75 * log_step + (1 - m**-0.75) * log_bar
        step_size = np.exp(log_step)
    return np.exp(log_bar)
