import re
from dataclasses import replace

import numpy as np
import pytest

from references import gaussian_log_prob
from telescopic import CoupledSampler, Result, sample
from telescopic.initial import Normal
from telescopic.kernels import RandomWalk

INIT = Normal(np.zeros(2), 4 * np.eye(2))
WALK = RandomWalk(np.eye(2))


def sampler(**options):
    options = {"grad": lambda x: -x, "vectorize": True, "rng": 7} | options
    return CoupledSampler(gaussian_log_prob, INIT, **options)


def test_the_configuration_says_what_was_chosen_and_by_whom():
    automatic = sampler().run(40).configuration
    assert list(automatic) == [
        "run", "settings", "gradient", "kernel", "auto", "initial", "estimates",
    ]  # fmt: skip
    assert automatic["run"].startswith("40 replicates, dimension 2, seed 7, telescopic ")
    assert re.fullmatch(
        r"averages from step k = (\d+) \(tuned on pilot pairs\); to step m = \1[0], with lag = \1 "
        r"between the chains \(from k\); thin = 1, no max_iter \(default\)",
        automatic["settings"],
    )
    assert automatic["gradient"] == (
        "passed as grad; no error found at 8 draws; no jump and no error found along 128 lines "
        "between states of 64 chains after k steps"
    )
    assert automatic["estimates"] == (
        "adjusted by control variates, which divide the standard errors of the means by over "
        "1,000; this rests on the density having no jump"
    )
    assert automatic["kernel"].endswith(" (chosen and tuned automatically)")
    assert automatic["auto"].splitlines()[0] == "the unimodal strategy"
    assert automatic["initial"] == "Normal (fitted automatically)"

    given = sampler(grad=None, kernel=WALK).run(9, k=20, m=200, max_iter=900, keep=8).configuration
    assert given["settings"] == (
        "averages from step k = 20, to step m = 200 (given); with lag = 20 between the chains "
        "(from k); thin = 1 (default); max_iter = 900, keep = 8 (given)"
    )
    assert given["gradient"] == "none, because log_prob returns no JAX or torch array"
    assert given["initial"] == "Normal (given)"
    assert given["kernel"].endswith("scale=None, coupling='reflection') (given)")
    assert "auto" not in given
    assert given["estimates"] == (
        "the means come from the moments of every replicate, without control variates; "
        "estimate() uses the kept replicates, plain averages of the replicates, because the "
        "run has no gradient"
    )

    tuned = sampler(kernel="rwmh", check_grad=False).run(2, k=20).configuration
    assert tuned["kernel"].endswith(" (given, its unset parameters tuned)")
    assert tuned["gradient"] == "passed as grad, not checked"


def test_the_configuration_survives_saving_loading_resuming_and_merging(tmp_path):
    first = sampler(kernel=WALK).run(40, k=20, checkpoint=tmp_path / "parts")
    first._choices = replace(first._choices, given=("k",), versions="versions of the first run")
    first.save(tmp_path / "result.npz")
    loaded = Result.load(tmp_path / "result.npz")
    for name in ("run", "settings", "gradient", "kernel", "initial"):
        assert loaded.configuration[name] == first.configuration[name]
    parts = Result.load(tmp_path / "parts").configuration
    assert parts["settings"] == sampler(kernel=WALK).run(2, k=20).configuration["settings"]
    # A resumed run was begun by the versions, and with the choices, of the first.
    resumed = sampler(kernel=WALK, rng=None)
    resumed.resume(loaded)
    text = resumed.run(5).configuration["run"]
    assert text == "45 replicates, dimension 2, seed 7, versions of the first run"
    second = sampler(kernel=WALK).run(5, k=20, start=40)
    assert first.merge(second).configuration["run"] == text


def test_a_result_without_recorded_choices_names_no_chooser():
    result = Result(sampler(kernel=WALK).run(2, k=20)._replicates, kernel=WALK, initial=INIT)
    words = result.configuration
    assert "(" not in words["settings"]
    assert (words["gradient"], words["initial"]) == ("not recorded", "Normal")
    assert words["estimates"].endswith("the run had no gradient, or did not check it")


def test_the_sampler_knows_its_configuration_once_the_settings_are_fixed():
    planned = sampler(kernel=WALK)
    assert planned.configuration is None
    planned.plan(k=20)
    before = planned.configuration
    assert before["run"].startswith("dimension 2, seed 7")
    assert before["estimates"] == (
        "adjusted by control variates; this rests on the density having no jump"
    )
    result = planned.run(10)
    assert planned.configuration == result.configuration
    assert result.configuration["estimates"].endswith(
        "10 replicates are fewer than max(10 d, 40) = 40"
    )


@pytest.mark.parametrize("progress", [True, False])
def test_a_run_with_progress_prints_its_configuration_once(capsys, progress):
    shown = sampler(kernel=WALK, progress=progress)
    result = shown.run(5, k=20)
    shown.run(5)
    printed = capsys.readouterr().err
    assert printed.count(repr(result.configuration)) == progress
    assert "estimates:" in printed or not progress


def test_a_run_with_progress_says_when_it_checks_the_gradient(capsys):
    line = "telescopic: checking the gradient along lines\n"
    shown = sampler(kernel=WALK, progress=True)
    shown.run(5, k=20)
    assert line not in capsys.readouterr().err
    result = shown.run(35)
    assert capsys.readouterr().err.count(line) == 1
    resumed = sampler(kernel=WALK, rng=None)
    resumed.resume(result)
    resumed.run(5, progress=True)
    assert capsys.readouterr().err.count(line) == 1


def test_the_summary_shows_the_configuration_before_the_diagnostics():
    result = sample(gaussian_log_prob, INIT, 5, vectorize=True, kernel=WALK, k=20, rng=0)
    summary = result.summary()
    _, configuration, run = repr(summary).split("\n\n")
    assert configuration == repr(result.configuration)
    assert run.startswith("meeting times: median")
    assert summary.to_dict()["configuration"] == result.configuration


@pytest.mark.parametrize("keep", [None, 60])
def test_the_configuration_gives_what_the_control_variates_cut(keep):
    # Two Student t coordinates, whose means are no combinations of the Stein terms.
    nu = np.array([5.0, 20.0])
    heavy = CoupledSampler(
        lambda x: -np.sum((nu + 1) / 2 * np.log1p(x**2 / nu), axis=1),
        INIT,
        grad=lambda x: -(nu + 1) * x / (nu + x**2),
        kernel=WALK,
        vectorize=True,
        rng=0,
    )
    result = heavy.run(100, k=20, keep=keep)
    adjusted = result.estimate(lambda x: x).standard_error
    cut = result.estimate(lambda x: x, control_variates=False).standard_error / adjusted
    words = result.configuration["estimates"]
    assert f"means by {cut.min():.2g} to {cut.max():.2g}; this rests on the density" in words
    assert words.startswith("the means come from the moments") == (keep is not None)


@pytest.mark.filterwarnings("ignore:replicate:telescopic.warnings.ConvergenceWarning")
def test_the_configuration_says_where_the_control_variates_increase_an_error():
    # The first coordinate has 3 degrees of freedom, so that its replicates are heavy-tailed.
    nu = np.array([3.0, 20.0])
    result = CoupledSampler(
        lambda x: -np.sum((nu + 1) / 2 * np.log1p(x**2 / nu), axis=1),
        INIT,
        grad=lambda x: -(nu + 1) * x / (nu + x**2),
        kernel=WALK,
        vectorize=True,
        rng=1,
    ).run(50, k=20)
    adjusted = result.estimate(lambda x: x).standard_error
    larger, smaller = (
        adjusted / result.estimate(lambda x: x, control_variates=False).standard_error
    )
    assert larger > 1.005
    assert smaller < 1
    assert (
        f", which make the standard error of some mean {larger - 1:.0%} larger and that of "
        f"another {1 / smaller:.2g} times smaller; this rests"
    ) in result.configuration["estimates"]
