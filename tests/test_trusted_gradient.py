"""The gradient and the density are trusted, and the run says what that assumes (spec 4.4)."""

import warnings

import numpy as np
import pytest

from references import Counted, gaussian_log_prob
from telescopic import CoupledSampler, Result, sample
from telescopic.initial import Normal
from telescopic.kernels import MALA
from telescopic.warnings import InputWarning

PLAIN = "plain averages of the replicates, because "
ASSUMES = (
    "this assumes a density without a jump and a right gradient, which the run does not check, "
    "and the standard errors can be far too small where one fails"
)


def right(x):
    return -x


def shifted(x):
    # The gradient of N(0.01, 1).
    return -(x - 0.01)


def sampler(grad=right, **options):
    options = {"kernel": "mala", "rng": 3, "vectorize": True} | options
    return CoupledSampler(
        gaussian_log_prob, Normal(np.zeros(2), 4 * np.eye(2)), grad=grad, **options
    )


def estimates_of(result):
    return result.configuration["estimates"]


@pytest.mark.parametrize("kernel", ["rwmh", MALA(1.0, cov=np.eye(2))], ids=["rwmh", "mala"])
def test_a_wrong_gradient_is_trusted_and_the_summary_says_what_it_assumes(kernel):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = sampler(shifted, kernel=kernel).run(100)
        mean = result.mean()
    # The documented consequence: every mean at 0.01, with an error bar at rounding.
    np.testing.assert_allclose(mean.value, 0.01, atol=1e-9)
    assert np.all(mean.standard_error < 1e-9)
    plain = result.mean(control_variates=False)
    assert np.all(np.abs(plain.value) < 4 * plain.standard_error)
    assert estimates_of(result).endswith(ASSUMES)
    assert ASSUMES in " ".join(repr(result.summary()).split())
    assert ASSUMES not in " ".join(repr(result.summary(control_variates=False)).split())


def test_building_a_sampler_evaluates_neither_function():
    log_prob, grad = Counted(gaussian_log_prob), Counted(right)
    init = Normal(np.zeros(2), np.eye(2))
    CoupledSampler(log_prob, init, grad=grad, vectorize=True, kernel="mala", rng=0)
    assert (log_prob.points, grad.points) == (0, 0)


@pytest.mark.parametrize(
    ("options", "reason"),
    [
        ({"grad": None}, "the run has no gradient"),
        ({"n": 39}, "39 replicates are fewer than max(10 d, 40) = 40"),
    ],
)
def test_the_reason_for_plain_estimates_is_given_in_words(options, reason):
    n = options.pop("n", 40)
    result = sampler(**({"kernel": "rwmh"} | options)).run(n)
    assert estimates_of(result) == PLAIN + reason
    asked = " ".join(repr(result.summary(control_variates=False)).split())
    assert f"estimates: {PLAIN}control_variates=False" in asked


def test_control_variates_survive_saving_loading_resuming_and_checkpoints(tmp_path):
    first = sampler().run(40, checkpoint=tmp_path / "parts")
    first.save(tmp_path / "result.npz")
    for loaded in (Result.load(tmp_path / "result.npz"), Result.load(tmp_path / "parts")):
        assert estimates_of(loaded) == estimates_of(first)
        np.testing.assert_array_equal(loaded.mean().value, first.mean().value)
        resumed = sampler(kernel=first.kernel, rng=None)
        resumed.resume(loaded)
        assert estimates_of(resumed.run(10)).endswith(ASSUMES)


def test_a_run_resumed_without_the_gradient_is_plain():
    first = sampler(kernel="rwmh").run(40)
    resumed = sampler(None, kernel=first.kernel, rng=None)
    resumed.resume(first)
    reason = f"{PLAIN}one part of the run had no gradient"
    assert resumed.configuration["estimates"] == reason
    assert estimates_of(resumed.run(10)) == reason


def test_a_merge_with_a_run_resumed_without_the_gradient_is_plain_in_either_order():
    first = sampler(kernel="rwmh").run(40)
    resumed = sampler(None, kernel=first.kernel, rng=None)
    resumed.resume(first)
    parts = [resumed.run(10), sampler(kernel="rwmh").run(40, start=50)]
    for merged in (parts[0].merge(parts[1]), parts[1].merge(parts[0])):
        assert estimates_of(merged) == f"{PLAIN}one part of the run had no gradient"


def test_the_configuration_says_where_heavy_tails_leave_the_means_as_they_are(monkeypatch):
    from telescopic import control_variates

    monkeypatch.setattr(control_variates, "variance_share", lambda z: np.ones(z.shape[1]))
    result = sampler().run(40)
    assert estimates_of(result).startswith(
        "adjusted by control variates, which leave the means as they are; this assumes"
    )
    np.testing.assert_array_equal(result.mean().value, result.mean(control_variates=False).value)


@pytest.mark.parametrize("first", [0, 1], ids=["with", "without"])
def test_a_merge_with_a_part_without_a_gradient_is_plain_in_either_order(first):
    samplers = [sampler(grad, kernel="rwmh") for grad in (right, None)]
    parts = [one.run(40, start=40 * i) for i, one in enumerate(samplers)]
    merged = parts[first].merge(parts[1 - first])
    assert estimates_of(merged) == f"{PLAIN}one part of the run had no gradient"
    plain = merged.mean(control_variates=False)
    np.testing.assert_array_equal(merged.mean().value, plain.value)


def test_a_short_run_takes_control_variates_once_it_has_enough_replicates():
    short = sampler()
    assert estimates_of(short.run(20)).startswith(f"{PLAIN}20 replicates are fewer")
    assert estimates_of(short.run(20)).endswith(ASSUMES)


@pytest.mark.parametrize("kernel", ["rwmh", "mala"])
def test_a_run_resumed_with_another_gradient_keeps_the_terms_its_kernel_summed(kernel):
    first = sampler(kernel=kernel).run(40)
    resumed = sampler(shifted, kernel=first.kernel, rng=None)
    resumed.resume(first)
    mean = resumed.run(40).mean().value
    # The random walk's terms all come from the new gradient, MALA's only for its new replicates.
    low, high = (0.01, 0.01) if kernel == "rwmh" else (0.001, 0.009)
    assert np.all((mean > low - 1e-9) & (mean < high + 1e-9))


def test_a_file_of_an_unreleased_version_with_an_outcome_of_checks_loads(tmp_path):
    result = sampler().run(40)
    result.save(tmp_path / "result.npz")
    with np.load(tmp_path / "result.npz") as file:
        fields = {name: file[name] for name in file.files}
    name = next(name for name in fields if "choices" in name or name == "metadata")
    text = str(fields[name])
    assert '"no_gradient"' in text
    fields[name] = np.array(text.replace('"no_gradient"', '"checked": "", "no_gradient"'))
    np.savez(tmp_path / "older.npz", **fields)
    assert estimates_of(Result.load(tmp_path / "older.npz")) == estimates_of(result)


def test_a_gradient_of_the_wrong_sign_is_named_in_the_summary():
    result = sampler(lambda x: x, kernel="rwmh").run(100)
    with pytest.warns(InputWarning, match="do not average to 0"):
        summary = result.summary()
    reason = (
        "the Stein terms of 4 of the 4 quarters do not average to 0, as with a wrong gradient, a "
        "jump of the density or pairs that max_iter stopped, which leaves these quarters "
        "unadjusted"
    )
    assert estimates_of(result) == PLAIN + reason
    assert reason in summary.footer["warnings"]
    assert reason not in result.summary(control_variates=False).footer["warnings"]


@pytest.mark.parametrize("max_iter", [None, 5])
def test_stein_terms_far_from_0_warn_with_the_causes_and_the_remedies(max_iter):
    # A gradient shifted by 1; and a chain far from convergence, stopped by the cap.
    center, grad = (0.0, lambda x: -(x - 1.0)) if max_iter is None else (30.0, right)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = sample(
            gaussian_log_prob,
            Normal(np.full(2, center), np.eye(2)),
            grad=grad,
            kernel=MALA(0.1 if max_iter else 1.0, cov=np.eye(2)),
            k=1 if max_iter else 20,
            m=2 if max_iter else 40,
            lag=1,
            max_iter=max_iter,
            vectorize=True,
            rng=0,
        )
    with pytest.warns(InputWarning, match="do not average to 0") as caught:
        result.mean()
    message = str(caught[0].message)
    stopped = f"when max_iter stopped {result.n_censored} pairs"
    assert (stopped in message) == (result.n_censored > 0) == (max_iter is not None)
    for words in (
        "a jump",
        "its gradient is wrong",
        "differences of log_prob",
        "control_variates=False",
    ):
        assert words in message
