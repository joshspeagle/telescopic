"""The list of problems: their names, tags and the settings in which a set runs them."""

import dataclasses
import functools
from collections.abc import Callable, Iterable
from typing import Any, NamedTuple

import numpy as np

from telescopic.testsuite._problem import Problem, stan_default


class Entry(NamedTuple):
    """How to build a problem, its tags, the parameters with which a set runs it, and the
    parameters that ``load`` takes: not those that set the accuracy of a reference."""

    build: Callable[..., Problem]
    tags: tuple[str, ...]
    configurations: tuple[dict[str, Any], ...] = ({},)
    parameters: tuple[str, ...] = ("d",)


def _dimensions(*values: int) -> tuple[dict[str, Any], ...]:
    return tuple({"d": d} for d in values)


@functools.cache
def entries() -> dict[str, Entry]:
    """Every problem by name."""
    # Imported at first use: the examples import this package.
    from telescopic import examples
    from telescopic.testsuite import (
        _logistic,
        _mixtures,
        _normal_means,
        _parallax,
        _stan,
        _supernova,
    )

    def funnel(d: int = 10) -> Problem:
        # The example starts from the funnel's own mean and covariance.
        return dataclasses.replace(examples.funnel(d), initial=stan_default(d))

    def two_modes(separation: float, narrow_scale: float) -> Entry:
        build = functools.partial(
            _mixtures.two_modes, separation=separation, narrow_scale=narrow_scale
        )
        return Entry(build, ("synthetic", "multimodal"), _dimensions(2, 10, 32))

    synthetic = {
        "gaussian": Entry(examples.gaussian, ("examples", "gaussian"), parameters=("d", "rho")),
        "banana": Entry(
            examples.banana, ("examples", "synthetic", "curved"), _dimensions(2, 20, 100)
        ),
        "mixture": Entry(examples.mixture, ("examples", "multimodal"), parameters=()),
        "funnel": Entry(
            funnel, ("examples", "synthetic", "curved", "hierarchical"), _dimensions(10, 100)
        ),
        "pumps": Entry(examples.pumps, ("examples", "hierarchical"), parameters=()),
        "rotated_gaussian": Entry(
            _mixtures.rotated_gaussian,
            ("synthetic", "gaussian"),
            _dimensions(100, 1000),
            ("d", "seed"),
        ),
        "mixture_equal_6": two_modes(6.0, 1.0),
        "mixture_equal_12": two_modes(12.0, 1.0),
        "mixture_narrow": two_modes(12.0, 0.1),
        "four_mode": Entry(_mixtures.four_mode, ("synthetic", "multimodal", "curved")),
        "normal_means": Entry(
            _normal_means.normal_means, ("synthetic", "hierarchical"), _dimensions(10, 102)
        ),
        "logistic": Entry(_logistic.logistic, ("synthetic", "regression"), _dimensions(6, 300)),
        "supernova": Entry(_supernova.supernova, ("synthetic", "astronomy", "regression")),
        "parallax": Entry(
            _parallax.parallax, ("synthetic", "astronomy", "hierarchical"), _dimensions(51, 501)
        ),
    }
    stan = {
        name: Entry(functools.partial(_stan.stan_problem, name), _stan.tags(name), parameters=())
        for name in _stan.references()
    }
    return synthetic | stan


def load(name: str, **parameters: Any) -> Problem:
    """Build a problem of the suite.

    Parameters
    ----------
    name : str
        One of :func:`names`.
    **parameters
        The problem's own parameters: the dimension ``d`` of the synthetic targets, the
        correlation ``rho`` of ``"gaussian"`` and the ``seed`` of the rotation of
        ``"rotated_gaussian"``. ``"mixture"``, ``"pumps"`` and the Stan models take none.

    Returns
    -------
    Problem

    Examples
    --------
    >>> from telescopic import testsuite
    >>> problem = testsuite.load("normal_means", d=10)
    >>> problem.ndim, list(problem.starts)
    (10, ['default', 'matched', 'wide'])
    """
    if name not in entries():
        raise ValueError(f"no problem {name!r}; telescopic.testsuite.names() lists them")
    entry = entries()[name]
    if unknown := set(parameters) - set(entry.parameters):
        raise ValueError(f"{name} takes the parameters {entry.parameters}, not {sorted(unknown)}")
    # Python numbers, which the records of a run can hold.
    parameters = {
        key: value.item() if isinstance(value, np.generic) else value
        for key, value in parameters.items()
    }
    return dataclasses.replace(entry.build(**parameters), name=name, parameters=parameters)


def names(tag: str | None = None) -> list[str]:
    """The names of the problems, or of those with a tag.

    Parameters
    ----------
    tag : str, optional
        A set: ``"examples"``, ``"synthetic"`` or ``"stan"``, whose two parts are
        ``"development"`` and ``"held out"``. Or a family: ``"gaussian"``, ``"curved"``,
        ``"multimodal"``, ``"hierarchical"``, ``"regression"``, ``"time series"``,
        ``"smooth function"`` or ``"astronomy"``.

    Returns
    -------
    list of str

    Examples
    --------
    >>> from telescopic import testsuite
    >>> testsuite.names("astronomy")
    ['supernova', 'parallax']
    """
    found = [name for name, entry in entries().items() if tag is None or tag in entry.tags]
    if not found:
        known = sorted({tag for entry in entries().values() for tag in entry.tags})
        raise ValueError(f"no problem has the tag {tag!r}; the tags are {known}")
    return found


def select(problems: str | Problem | Iterable[str | Problem]) -> dict[str, Problem]:
    """The problems of a name, a tag, or several names, tags and problems, by label.

    A name or a tag stands for a problem in each setting that its set runs, once.
    """
    items = [problems] if isinstance(problems, str | Problem) else list(problems)
    chosen: dict[str, Problem] = {}
    loaded: set[tuple[str, int]] = set()
    for item in items:
        if isinstance(item, Problem):
            found = [item]
        else:
            members = [item] if item in entries() else names(item)
            cells = [(name, i) for name in members for i in range(len(entries()[name][2]))]
            found = [
                load(name, **entries()[name].configurations[i])
                for name, i in cells
                if (name, i) not in loaded
            ]
            loaded.update(cells)
        for problem in found:
            if problem.label in chosen:
                raise ValueError(f"two problems are called {problem.label}: give one another name")
            chosen[problem.label] = problem
    return chosen
