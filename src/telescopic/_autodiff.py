"""Gradients of a log-density written in JAX or torch, by automatic differentiation."""

from __future__ import annotations

import importlib
import sys
import warnings
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, nullcontext, suppress
from typing import Any

import numpy as np

from telescopic._types import FloatArray, read_only
from telescopic.target import Target

# Draws of the initial distribution at which a gradient must exist and be finite.
POINTS = 8
# Why most functions get none.
OTHER = "none passed, and log_prob returns no JAX or torch array"
_TYPES = {"JAX": ("jax", "Array"), "torch": ("torch", "Tensor")}


class Differentiated:
    # The log_prob_and_grad of a log_prob that returns arrays of the library. With vectorize,
    # the gradient is that of the sum of the rows, whose row i is the gradient of row i,
    # since each log-density depends on its own row alone. A log-density that does not
    # depend on x, as a constant branch of torch code gives, has a gradient of 0.
    def __init__(self, library: str, log_prob: Callable[..., Any], vectorize: bool) -> None:
        self.library, self.log_prob, self.vectorize = library, log_prob, vectorize
        self.__name__ = f"differentiated by {library}"  # for errors
        # JAX's 64-bit mode, which a pool's worker does not take from this process.
        self.x64 = library == "JAX" and importlib.import_module("jax").config.jax_enable_x64
        self._compiled: Any = None

    def __getstate__(self) -> dict[str, Any]:
        # A pool's worker compiles the function again.
        return {**self.__dict__, "_compiled": None}

    def __call__(self, x: FloatArray, *args: Any, **kwargs: Any) -> tuple[Any, Any]:
        values, gradients = self.evaluate(x, args, kwargs)
        return values, np.zeros(x.shape) if gradients is None else gradients

    def evaluate(self, x: FloatArray, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> Any:
        # The values and the gradients, None where torch code does not depend on x.
        values, gradients = getattr(self, f"_{self.library.lower()}")(x, args, kwargs)
        # The gradient of float32 code for a float64 x is a float64 array of float32 accuracy.
        return values, None if gradients is None else gradients.astype(values.dtype)

    def _jax(self, x: FloatArray, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> Any:
        jax = importlib.import_module("jax")
        if self._compiled is None:
            # The extra arguments are those of every call, and need not be arrays, so they are
            # part of the compiled function. Their arrays are copied: JAX fails where two
            # compiled functions hold one array and its 64-bit mode was turned on in between.
            args, kwargs = jax.tree.map(
                lambda value: value.copy() if isinstance(value, np.ndarray) else value,
                (args, dict(kwargs)),
            )

            def total(x: Any) -> tuple[Any, Any]:
                values = self.log_prob(x, *args, **kwargs)
                return values.sum(), values

            self._compiled = jax.jit(jax.value_and_grad(total, has_aux=True))
        n = len(x)
        if self.vectorize:
            # JAX compiles for each shape: batches padded to a power of 2 have few of them.
            size = 1 << (n - 1).bit_length()
            x = np.concatenate([x, np.repeat(x[:1], size - n, axis=0)])
        with nullcontext() if jax.config.jax_enable_x64 == self.x64 else _mode(jax, self.x64):
            (_, values), gradients = self._compiled(x)
        values, gradients = np.asarray(values), np.asarray(gradients)
        return (values.reshape(-1)[:n], gradients[:n]) if self.vectorize else (values, gradients)

    def _torch(self, x: FloatArray, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> Any:
        torch = importlib.import_module("torch")
        point = torch.tensor(x, requires_grad=True)
        with torch.enable_grad():
            values = self.log_prob(point, *args, **kwargs)
        gradients = None
        if values.requires_grad:
            (gradients,) = torch.autograd.grad(values.sum(), point, allow_unused=True)
        values = values.detach().cpu().numpy()
        return values, None if gradients is None else gradients.cpu().numpy()


def _mode(jax: Any, x64: bool) -> AbstractContextManager[None]:
    # Older versions of JAX have it in jax.experimental alone.
    if not hasattr(jax, "enable_x64"):
        jax = importlib.import_module("jax.experimental")
    context: AbstractContextManager[None] = jax.enable_x64(x64)
    return context


def differentiated(
    target: Target, start: Callable[[], FloatArray]
) -> tuple[Differentiated | None, str]:
    # The function that adds a gradient to the target's log_prob, or None, and where the
    # gradient comes from or why there is none; start draws from the initial distribution.
    # Only a function that returns an array of JAX or torch, which the user has then imported,
    # is differentiated: JAX would also trace much NumPy code, but evaluate it in float32
    # unless its 64-bit mode is on.
    types = {
        library: getattr(sys.modules[module], name)
        for library, (module, name) in _TYPES.items()
        if hasattr(sys.modules.get(module), name)
    }
    log_prob, args, kwargs = target._log_prob, target.args, target.kwargs
    if log_prob is None:
        return None, "none passed"
    if not types:
        return None, OTHER
    points = np.stack([start() for _ in range(POINTS)])
    function, connected = None, False
    # What log_prob raises or warns of at these points it does in the run too.
    with suppress(Exception), warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        for x in map(read_only, [points] if target.vectorize else points):
            expected = log_prob(x, *args, **kwargs)
            library = next((k for k, kind in types.items() if isinstance(expected, kind)), "")
            if not library:
                return None, OTHER
            function = function or Differentiated(library, log_prob, target.vectorize)
            values, gradients = function.evaluate(x, args, kwargs)
            share = np.sqrt(np.finfo(values.dtype).eps)
            if not np.allclose(values.ravel(), np.ravel(expected), share, share, equal_nan=True):
                return None, f"none passed, and {library} changes the values of log_prob"
            if gradients is None:
                continue
            connected = True
            inside = np.isfinite(values).ravel()
            if not np.isfinite(gradients.reshape(len(inside), -1)[inside]).all():
                return None, f"none passed, and that from {library} is not finite at a draw"
        if connected:
            return function, f"from {library}"
    return None, "none passed, and log_prob could not be differentiated"
