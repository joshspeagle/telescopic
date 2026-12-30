"""Published Stan models, compiled with BridgeStan when they are first evaluated."""

import functools
import gzip
import hashlib
import io
import json
import os
import tempfile
import urllib.request
import zipfile
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np

from telescopic._types import FloatArray
from telescopic.initial import Normal
from telescopic.testsuite._problem import Problem, Reference, stan_default, write_whole

DATA = files("telescopic.testsuite") / "data"
POSTERIORDB = "https://raw.githubusercontent.com/stan-dev/posteriordb/{commit}/posterior_database/"

# The families of the models; each also has the tag of its set, development or held out.
FAMILIES = {
    "hierarchical": (
        "eight_schools_c eight_schools_nc seeds surgical radon_c radon_nc rats pilots seeds_bugs "
        "seeds_centered glmm_poisson glmm1 radon_slopes_c radon_hier_nc irt_2pl multi_occupancy "
        "election88"
    ),
    "regression": (
        "diamonds mesquite kilpisjarvi earn_height nes_logit dogs blr dugongs dogs_hierarchical "
        "kidscore logmesquite nes1980"
    ),
    "multimodal": "mix2_collapse normal_2 mix2_ordered",
    "time series": "garch11 arma11 hmm_example hmm_drive_1 lotka_volterra",
    "smooth function": "gp_pois accel_gp accel_splines",
}


@functools.cache
def references() -> dict[str, Any]:
    """Each model's budget, reference values and wide start."""
    models: dict[str, Any] = json.loads(
        gzip.decompress((DATA / "stan-references-v1.json.gz").read_bytes())
    )
    return models


def tags(name: str) -> tuple[str, ...]:
    """The tags of a model."""
    families = [family for family, members in FAMILIES.items() if name in members.split()]
    return ("stan", references()[name]["set"], *families)


def stan_problem(name: str) -> Problem:
    """A model on its unconstrained scale, with the Jacobian of the transformation."""
    known = references()[name]
    model = StanModel(name, known["names"])
    names, overlap = known["names"], known["overlap"]
    mean, cuts = np.array(known["mean"]), np.array(known["quantiles"])
    value, error = np.array(known["value"]), np.array(known["standard_error"])
    below = [f"{name} < {cut:.4g}" for row in cuts for name, cut in zip(names, row, strict=True)]
    reference = {
        "means": Reference(names, lambda y: y, value[0], error[0], overlap=overlap[0]),
        "second moments": Reference(
            names, lambda y: (y - mean) ** 2, value[1], error[1], overlap=overlap[1]
        ),
        "probabilities": Reference(
            below,
            lambda y: (y[:, None] < cuts).reshape(len(y), -1).astype(np.float64),
            value[2:].ravel(),
            error[2:].ravel(),
            overlap=overlap[2],
        ),
    }
    start_mean = np.array(known["start_mean"])
    initial = stan_default(len(start_mean))
    return Problem(
        name,
        model.log_prob,
        model.grad,
        initial,
        start_mean,
        starts={"stan": initial, "wide": Normal(start_mean, np.array(known["start_variance"]))},
        reference=reference,
        constrain=model.constrain,
        log_prob_and_grad=model.log_prob_and_grad,
        prepare=lambda: model.columns,
        source={"posteriordb": "posteriordb's draws", "nutpie": "draws of our own NUTS runs"}[
            known["source"]
        ],
        budget=known["budget"],
    )


class StanModel:
    """A BridgeStan model, evaluated row by row.

    ``log_prob`` returns the value computed with the gradient, since ``telescopic`` needs
    the two to agree exactly. Zero density stands for an error of the model, NaN and +inf.
    """

    def __init__(self, name: str, parameters: list[str]) -> None:
        self.name, self.parameters = name, parameters

    @functools.cached_property
    def model(self) -> Any:
        """The compiled ``bridgestan.StanModel``."""
        return compiled(self.name)

    @functools.cached_property
    def columns(self) -> list[int]:
        """The places of the reference's parameters among the model's."""
        names = [_bracketed(name) for name in self.model.param_names(include_tp=True)]
        return [names.index(name) for name in self.parameters]

    def log_prob_and_grad(self, x: FloatArray) -> tuple[FloatArray, FloatArray]:
        """The log-density and its gradient at the rows of ``x``."""
        # Outside the try: its errors are not the density's.
        model = self.model
        values, gradients = np.full(len(x), -np.inf), np.zeros(x.shape)
        for i, row in enumerate(np.ascontiguousarray(x)):
            try:
                value, gradient = model.log_density_gradient(row, propto=False)
            except RuntimeError:
                continue
            if value < np.inf:  # False for NaN
                values[i], gradients[i] = value, gradient
        return values, gradients

    def log_prob(self, x: FloatArray) -> FloatArray:
        """The log-density at the rows of ``x``."""
        return self.log_prob_and_grad(x)[0]

    def grad(self, x: FloatArray) -> FloatArray:
        """The gradient at the rows of ``x``."""
        return self.log_prob_and_grad(x)[1]

    def constrain(self, x: FloatArray) -> FloatArray:
        """The parameters and transformed parameters of the reference."""
        rows = np.ascontiguousarray(x)
        values = np.array([self.model.param_constrain(row, include_tp=True) for row in rows])
        selected: FloatArray = values[:, self.columns]
        return selected


def _bracketed(name: str) -> str:
    base, *index = name.split(".")
    return f"{base}[{','.join(index)}]" if index else base


def cache_folder() -> Path:
    """Where the models are kept: ``TELESCOPIC_CACHE``, or the user's cache folder."""
    if folder := os.environ.get("TELESCOPIC_CACHE"):
        return Path(folder)
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "telescopic"


def compiled(name: str) -> Any:
    """The BridgeStan model with its data, downloaded and compiled once."""
    try:
        import bridgestan  # type: ignore[import-not-found, unused-ignore]
    except ImportError as error:
        raise ImportError(
            f"the Stan model {name!r} needs BridgeStan and a C++ compiler: "
            "pip install 'telescopic[stan]'"
        ) from error
    folder = cache_folder().absolute() / f"bridgestan-{bridgestan.__version__}" / name
    if " " in str(folder):
        raise ValueError(
            f"Stan's compiler takes no path with a space, as {str(folder)!r}: set "
            "TELESCOPIC_CACHE to another folder"
        )
    folder.mkdir(parents=True, exist_ok=True)
    data, library = folder / "data.json", folder / "model_model.so"
    if not data.exists():
        with zipfile.ZipFile(io.BytesIO(_download(name, "data"))) as archive:
            write_whole(data, archive.read(archive.namelist()[0]))
    if not library.exists():
        # Compiled in a folder of its own, so that two processes do not share one.
        with tempfile.TemporaryDirectory(dir=folder) as scratch:
            source = Path(scratch) / "model.stan"
            source.write_bytes(_download(name, "model"))
            write_whole(library, Path(bridgestan.compile_model(source)).read_bytes())
    return bridgestan.StanModel(str(library), str(data), warn=False)


def _download(name: str, kind: str) -> bytes:
    # A file of posteriordb at a fixed commit, compared with the digest shipped here.
    index = json.loads((DATA / "posteriordb-files.json").read_text(encoding="utf-8"))
    entry = index["models"][name][kind]
    url = POSTERIORDB.format(commit=index["commit"]) + entry["path"]
    with urllib.request.urlopen(url, timeout=60) as response:
        content: bytes = response.read()
    if hashlib.sha256(content).hexdigest() != entry["sha256"]:
        raise RuntimeError(f"{url} is not the file that the reference values belong to")
    return content
