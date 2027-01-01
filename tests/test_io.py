import dataclasses
import io
import json
import re
import tempfile
import warnings
from functools import cached_property
from pathlib import Path

import numpy as np
import pytest

import telescopic
from references import gaussian_log_prob, synthetic
from telescopic import _io
from telescopic._target_check import TargetCheck
from telescopic.engine import _without_censored, run
from telescopic.initial import Normal
from telescopic.kernels import MALA, RandomWalk
from telescopic.results import Result
from telescopic.target import Target
from telescopic.warnings import ConvergenceWarning

INIT = Normal([2.0, -1.0], [4.0, 4.0])


@pytest.fixture(
    scope="module", params=[3, np.random.default_rng(4), None], ids=["int", "generator", "bare"]
)
def result(request):
    if request.param is None:
        # From the engine alone: no kernel, initial distribution, tuning or pilot.
        replicates = run(
            Target(gaussian_log_prob),
            RandomWalk(np.eye(2)),
            INIT,
            range(5),
            rng=5,
            k=2,
            m=6,
            lag=1,
        )
        return Result(replicates)
    # Tuned, with a pilot and censored pairs; a generator gives a seed of four integers.
    sampler = telescopic.CoupledSampler(gaussian_log_prob, INIT, rng=request.param)
    sampler.meeting_times(20)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)  # the censored pairs
        result = sampler.run(20, k=2, m=10, lag=2, max_iter=12)
    assert result.n_censored
    return result


def reloaded(result):
    buffer = io.BytesIO()
    result.save(buffer)
    buffer.seek(0)
    return Result.load(buffer)


def assert_same(loaded, original, name):
    # Compares seeds by their state, and the fields of the replicates, the measure and the
    # tuning report one by one; cached properties are not fields.
    if isinstance(original, np.random.SeedSequence):
        assert loaded.state == original.state, name
    elif dataclasses.is_dataclass(original):
        for field in dataclasses.fields(original):
            if field.name != "paths":
                value = getattr(original, field.name)
                assert_same(getattr(loaded, field.name), value, f"{name}.{field.name}")
    elif isinstance(original, TargetCheck):
        for field, value in original._asdict().items():
            np.testing.assert_array_equal(getattr(loaded, field), value, err_msg=field)
    else:
        np.testing.assert_array_equal(loaded, original, err_msg=name)


def stored(result):
    # A result's attributes, without the values cached from them.
    cached = {name for name, member in vars(Result).items() if isinstance(member, cached_property)}
    return {name: value for name, value in vars(result).items() if name not in cached}


def test_save_and_load_round_trip_every_field(result):
    loaded = reloaded(result)
    assert stored(loaded).keys() == stored(result).keys()
    for name, value in stored(result).items():
        if name in ("kernel", "initial"):
            assert getattr(loaded, name) == (None if value is None else str(value))
        elif name == "_target":
            assert loaded._target is None
        else:
            assert_same(getattr(loaded, name), value, name)
    assert repr(loaded.summary()) == repr(result.summary())


def test_a_name_without_the_suffix_loads_what_saving_wrote(result):
    # NumPy appends .npz when saving; the directory is inside the repository, and removed.
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
        path = Path(directory) / "run"
        result.save(path)
        np.testing.assert_array_equal(Result.load(path).meeting_times, result.meeting_times)


def test_a_file_from_a_later_schema_raises(result, monkeypatch):
    monkeypatch.setattr(_io, "SCHEMA", _io.SCHEMA + 1)
    buffer = io.BytesIO()
    result.save(buffer)
    monkeypatch.undo()
    buffer.seek(0)
    with pytest.raises(ValueError, match="newer than this telescopic"):
        Result.load(buffer)


def test_a_file_that_is_not_a_saved_result_raises():
    buffer = io.BytesIO()
    np.savez(buffer, x=np.zeros(3))
    buffer.seek(0)
    with pytest.raises(ValueError, match="not a saved telescopic result"):
        Result.load(buffer)


def test_saved_files_hold_no_pickled_objects(result):
    buffer = io.BytesIO()
    result.save(buffer)
    buffer.seek(0)
    with np.load(buffer, allow_pickle=False) as data:
        for name in data.files:
            data[name]  # raises for a pickled array


def reduced_result():
    # A run that keeps replicates 0 to 6, with censored pairs.
    sampler = telescopic.CoupledSampler(
        gaussian_log_prob, INIT, kernel=RandomWalk(np.eye(2)), rng=6
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)  # the censored pairs
        result = sampler.run(20, k=2, m=10, lag=2, max_iter=12, keep=7)
    assert result.n_censored
    assert 0 < result.n_kept < result.n_replicates
    return result


def test_reduced_results_round_trip_bitwise_through_a_file():
    result = reduced_result()
    loaded = reloaded(result)
    for name, value in stored(result).items():
        if name not in ("kernel", "initial", "_target"):
            assert_same(getattr(loaded, name), value, name)
    assert loaded._replicates.moments.shape == (20, 5)
    assert repr(loaded.summary()) == repr(result.summary())


def without_censored(result):
    # The result that left the censored pairs out of the estimates, as before schema 4.
    replicates = result._replicates
    if result.n_censored:
        replicates = dataclasses.replace(_without_censored(replicates), excludes_censored=True)
    old = Result(
        replicates,
        names=result.names,
        kernel=result.kernel,
        initial=result.initial,
        tuning=result.tuning,
        pilot=result.pilot,
    )
    old._k_rule, old._check = result._k_rule, result._check
    return old


def saved(result):
    # The metadata and the arrays of the result's file.
    buffer = io.BytesIO()
    result.save(buffer)
    buffer.seek(0)
    with np.load(buffer) as data:
        metadata = json.loads(str(data["metadata"]))
        return metadata, {name: data[name] for name in data.files if name != "metadata"}


def file_of(metadata, arrays):
    file = io.BytesIO()
    np.savez(file, metadata=np.array(json.dumps(metadata)), **arrays)
    file.seek(0)
    return file


def schema_3_file(result):
    metadata, arrays = saved(without_censored(result))
    del metadata["excludes_censored"]
    return file_of(metadata | {"schema": 3}, arrays)


def schema_1_file(result):
    # The file that schema 1 wrote for a result without keep: no family, no times, no
    # moments and no abandoned replicates, every array under "replicates.".
    metadata, arrays = saved(without_censored(result))
    del metadata["family"], metadata["settings"]["keep"], metadata["excludes_censored"]
    if "covariances" in metadata:  # the record of the target
        del metadata["covariances"], arrays["check.points"], arrays["check.log_prob"]
    metadata["schema"] = 1
    for name in _io.COMMON_ARRAYS:
        array = arrays.pop(f"replicates.{name}")
        if name in _io.SCHEMA_1_ARRAYS:
            arrays[f"replicates.{name}"] = array
    for name in _io.COUPLED_ARRAYS:
        arrays[f"replicates.{name}"] = arrays.pop(f"coupled.{name}")
    return file_of(metadata, arrays)


def test_a_file_from_before_schema_4_leaves_its_censored_pairs_out(result):
    # A file without censored pairs loads as a new one.
    old, met = Result.load(schema_3_file(result)), int(np.isfinite(result.meeting_times).sum())
    assert old._replicates.excludes_censored == bool(result.n_censored)
    assert (old.n_replicates, old.n_censored) == (met, result.n_censored)
    if result.n_censored:
        with pytest.raises(RuntimeError, match="and are excluded, which biases"):
            old.check(strict=True)
    assert repr(reloaded(old).summary()) == repr(old.summary())


@pytest.mark.parametrize("keep", [None, 7])
def test_merging_with_an_older_file_leaves_out_every_censored_pair(keep):
    # One rule for all: a mean over both kinds would have a bias that nobody can state.
    def part(indices):
        return Result(
            run(
                Target(gaussian_log_prob),
                RandomWalk(np.eye(2)),
                INIT,
                indices,
                k=2,
                m=10,
                lag=2,
                max_iter=12,
                keep=keep,
                rng=6,
            )
        )

    first, second, whole = part(range(8)), part(range(8, 20)), part(range(20))
    assert first.n_censored
    assert second.n_censored
    old = Result.load(schema_3_file(first))
    expected = repr(without_censored(whole).summary())
    for merged in (old.merge(second), second.merge(old)):
        assert merged.n_replicates == 20 - whole.n_censored
        assert merged.n_censored == whole.n_censored
        assert drop_seconds(repr(merged.summary())) == drop_seconds(expected)
    assert drop_seconds(repr(first.merge(second).summary())) == drop_seconds(repr(whole.summary()))


def drop_seconds(summary):
    # The summary without the time per replicate, which differs between runs.
    return re.sub(r"[\d.e-]+ s;", "", summary)


def test_schema_1_files_load_with_the_times_a_new_run_records(result):
    loaded, result = Result.load(schema_1_file(result)), without_censored(result)
    np.testing.assert_array_equal(loaded._replicates.time, result._replicates.time)
    assert loaded.keep is None
    assert loaded._replicates.moments.shape == (len(result.index), 0)
    assert not len(loaded.abandoned)
    assert repr(loaded.summary()) == repr(result.summary())


def test_a_file_without_the_newer_tuning_fields_loads_their_defaults(result):
    # Files written before the warning about a wide start, or before the automatic mode's
    # strategy and notes were saved, lack those fields, as every file without a reference
    # marginal lacks that one.
    buffer = io.BytesIO()
    result.save(buffer)
    buffer.seek(0)
    with np.load(buffer) as data:
        arrays = {name: data[name] for name in data.files}
    metadata = json.loads(str(arrays["metadata"]))
    del metadata["k_rule"]
    if metadata["tuning"] is not None:
        for name in ("initial_width", "strategy", "notes"):
            del metadata["tuning"][name]
    arrays["metadata"] = np.array(json.dumps(metadata))
    old = io.BytesIO()
    np.savez(old, **arrays)
    old.seek(0)
    loaded = Result.load(old)
    assert loaded._k_rule is None
    if result.tuning is not None:
        assert loaded.tuning.initial_width is None
        assert loaded.tuning.strategy is None
        assert loaded.tuning.notes == ()
        assert loaded.tuning.marginal is None


def test_a_tuning_report_without_pilot_chains_round_trips_with_those_fields_unset():
    # The automatic mode's unimodal strategy tunes without pilot chains.
    example = telescopic.examples.gaussian(2)
    result = telescopic.sample(
        example.log_prob, example.initial, 5, grad=example.grad, vectorize=True, rng=0
    )
    loaded = reloaded(result).tuning
    assert (loaded.acceptance, loaded.rhat, loaded.n_steps) == (None, None, None)
    np.testing.assert_array_equal(loaded.cov, result.tuning.cov)


def test_the_reference_marginal_round_trips_bitwise():
    q, p = np.array([-1.0, 0.1 + 0.2, 1.0 / 3.0]), np.array([0.1, 0.5, 0.9])
    report = telescopic.tuning.TuningReport(np.zeros(2), np.eye(2), marginal=(np.int64(1), q, p))
    loaded = reloaded(synthetic([2, 3], np.eye(2), tuning=report)).tuning
    column, loaded_q, loaded_p = loaded.marginal
    assert column == 1
    assert loaded_q.dtype == loaded_p.dtype == np.float64
    np.testing.assert_array_equal(loaded_q, q)
    np.testing.assert_array_equal(loaded_p, p)


def test_the_tuning_digest_tells_apart_kernels_of_one_report():
    # The automatic mode's Laplace strategies report only the mode and its covariance,
    # so a step size tuned differently left the digest unchanged.
    report = telescopic.tuning.TuningReport(np.zeros(2), np.eye(2))
    first, second = (MALA(step_size, cov=np.eye(2)) for step_size in (1.0, 1.0 + 1e-15))
    assert _io.digest(report, first) != _io.digest(report, second)


def test_a_file_of_an_unknown_family_raises_naming_it(result):
    buffer = io.BytesIO()
    result.save(buffer)
    buffer.seek(0)
    with np.load(buffer) as data:
        arrays = {name: data[name] for name in data.files}
    metadata = json.loads(str(arrays["metadata"]))
    metadata["family"] = "multilevel"
    arrays["metadata"] = np.array(json.dumps(metadata))
    renamed = io.BytesIO()
    np.savez(renamed, **arrays)
    renamed.seek(0)
    with pytest.raises(ValueError, match="estimator family 'multilevel', which this telescopic"):
        Result.load(renamed)


def test_the_count_outside_the_support_survives_saving():
    def half_normal(x):
        return np.where(x[:, 0] > 0, -0.5 * x[:, 0] ** 2, -np.inf)

    replicates = run(
        Target(half_normal, vectorize=True),
        RandomWalk(np.eye(1)),
        Normal(np.ones(1), np.eye(1)),
        range(4),
        rng=0,
        k=2,
        m=10,
        lag=1,
    )
    result = Result(replicates)
    assert result.n_outside_support > 0
    assert reloaded(result).n_outside_support == result.n_outside_support
