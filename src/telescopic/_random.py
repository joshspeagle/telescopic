"""Random streams: one generator per replicate, buffered for lockstep batches."""

from __future__ import annotations

from numbers import Integral

import numpy as np
import numpy.typing as npt
from numpy.random import PCG64DXSM, Generator, SeedSequence

from telescopic._types import FloatArray, IndexArray, Seed

# Namespaces of replicate streams (spec section 6.1).
MAIN = 0
TUNING = 1
PILOT = 2
GRADIENT_CHECK = 3
TARGET_CHECK = 4
LINE_CHECK = 5

# The two kinds of buffered numbers, each read from its own child generator.
NORMAL = 0
UNIFORM = 1

# Replicate streams live under this element of the root's spawn key, far from the small
# integers that SeedSequence.spawn gives the caller's own children ("tel" in ASCII).
_BRANCH = 0x74656C


def root_seed(rng: Seed) -> SeedSequence:
    # The root seed of a run from a SPEC 7 rng (spec section 6.1). A seed sequence is
    # copied, so that a record of it does not change when its owner spawns from it; a
    # generator gives the seed of four integers drawn from it, so the run depends only on
    # its state.
    if isinstance(rng, SeedSequence):
        return SeedSequence(**rng.state)
    if isinstance(rng, Generator):
        return SeedSequence(rng.integers(2**63, size=4).tolist())
    if rng is None:
        return SeedSequence()
    if isinstance(rng, Integral) and not isinstance(rng, bool):
        if rng < 0:
            raise ValueError(f"rng must be a non-negative integer, not {rng}")
        return SeedSequence(int(rng))
    raise TypeError(
        "rng must be None, an integer, a numpy.random.SeedSequence or a "
        f"numpy.random.Generator, not {type(rng).__name__}"
    )


def namespace_seed(root: SeedSequence, namespace: int) -> SeedSequence:
    # The seed of a pilot's engine runs, whose streams then never meet the main run's.
    return _seed(root, namespace)


def replicate_generator(root: SeedSequence, namespace: int, index: int) -> Generator:
    return Generator(PCG64DXSM(_seed(root, namespace, index)))


def replicate_sources(generator: Generator) -> list[Generator]:
    # The two children of a replicate's generator, indexed by NORMAL and UNIFORM, that
    # serve its normals and its uniforms in order (spec section 6.1).
    return generator.spawn(2)


def _seed(root: SeedSequence, *key: int) -> SeedSequence:
    # The seed below the root under the branch of replicate streams and then key.
    return SeedSequence(
        root.entropy, spawn_key=(*root.spawn_key, _BRANCH, *key), pool_size=root.pool_size
    )


class Streams:
    # Buffered random numbers for the lanes of a lockstep batch (spec section 6.1). The
    # replicate in a lane reads its normals and its uniforms in order from two children
    # of its generator. A request takes the lane's next unread numbers; when too few
    # remain, the buffer keeps them and is topped up, so a replicate's numbers depend
    # only on its generator and its own requests, never on the other lanes, the batch
    # size or the buffer width (width: values of each kind per lane; a request for more
    # than an eighth of a buffer widens it). A buffer is only ever replaced, never resized
    # in place, and after construction only where _start widens it, which clears the
    # cache of views of it.

    def __init__(self, n_lanes: int, width: int = 512) -> None:
        self._buffers = [np.empty((n_lanes, width)) for _ in (NORMAL, UNIFORM)]
        self._cursors = [np.full(n_lanes, width, dtype=np.intp) for _ in (NORMAL, UNIFORM)]
        self._generators: list[Generator | None] = [None] * n_lanes
        self._sources: list[list[Generator]] = [[] for _ in range(n_lanes)]
        self._windows: list[dict[int, FloatArray]] = [{}, {}]

    def assign(self, lane: int, generator: Generator) -> None:
        # A new replicate enters the lane; its buffers read its sources.
        self._generators[lane] = generator
        self._sources[lane] = replicate_sources(generator)
        for buffer, cursor in zip(self._buffers, self._cursors, strict=True):
            cursor[lane] = buffer.shape[1]

    def view(self, lanes: npt.ArrayLike) -> Draws:
        return Draws(self, np.asarray(lanes, dtype=np.intp))

    def _take(self, kind: int, lanes: IndexArray, size: int) -> FloatArray:
        if not len(lanes):
            # A buffer is widened only for lanes that ask, so the windows below could be
            # longer than an unwidened buffer; and _start would take the max of nothing.
            return np.empty((0, size))
        start = self._start(kind, lanes, size)
        # windows[i, j] is buffer[i, j : j + size], so whole windows are gathered without
        # an (n, size) index array; kept per size, since building one costs as much as
        # the gather.
        windows = self._windows[kind].get(size)
        if windows is None:
            buffer = self._buffers[kind]
            windows = self._windows[kind][size] = np.ndarray(
                (len(buffer), buffer.shape[1] - size + 1, size),
                buffer.dtype,
                buffer,
                strides=(buffer.strides[0], buffer.strides[1], buffer.strides[1]),
            )
        taken: FloatArray = windows[lanes, start]
        return taken

    def _take_one(self, kind: int, lanes: IndexArray) -> FloatArray:
        # One number per lane, as a vector.
        if not len(lanes):
            return np.empty(0)  # _start would take the max of nothing
        start = self._start(kind, lanes, 1)  # first: it can replace the buffer
        taken: FloatArray = self._buffers[kind][lanes, start]
        return taken

    def _start(self, kind: int, lanes: IndexArray, size: int) -> IndexArray:
        # The lanes' first positions of their next size numbers, after topping up the
        # lanes with fewer left; the cursors move past them.
        buffer, cursor = self._buffers[kind], self._cursors[kind]
        start = cursor[lanes]
        last = buffer.shape[1] - size
        # The max exceeds last exactly when any start does, and costs less at every request.
        if start.max() > last:
            # Per lane still, since only the short lanes are refilled.
            short = start > last
            if 8 * size > buffer.shape[1]:
                # Widen on the left, so each lane's unread numbers stay at the end; only
                # before a top-up, so that a buffer of given numbers is not copied.
                pad = 8 * size - buffer.shape[1]
                buffer = self._buffers[kind] = np.pad(buffer, ((0, 0), (pad, 0)))
                self._windows[kind].clear()
                cursor += pad
                start += pad
            for lane in lanes[short].tolist():
                unread = buffer.shape[1] - cursor[lane]
                buffer[lane, :unread] = buffer[lane, cursor[lane] :]
                self._fill(kind, lane, buffer[lane, unread:])
            start[short] = 0
        cursor[lanes] = start + size
        return start

    def _fill(self, kind: int, lane: int, out: FloatArray) -> None:
        source = self._sources[lane][kind]
        if kind == NORMAL:
            source.standard_normal(out=out)
        else:
            source.random(out=out)

    def _generator(self, lane: int) -> Generator:
        generator = self._generators[lane]
        if generator is None:
            raise RuntimeError(f"lane {lane} has no generator")
        return generator


# Spec section 6.1.
class Draws:
    """Random numbers for a set of chains: row ``i`` of every request belongs to chain ``i``.

    Kernels receive a :class:`Draws` and call it once per random quantity they need per
    step; every request returns one row per chain. In a run, each row reads the streams
    of its replicate. Draws are made by the engine, or by
    :func:`telescopic.testing.fixed_draws` and :func:`telescopic.testing.random_draws`
    in tests.
    """

    def __init__(self, streams: Streams, lanes: IndexArray) -> None:
        self._streams = streams
        self._lanes = lanes

    def normal(self, size: int) -> FloatArray:
        """Standard normal draws, ``size`` per row.

        Parameters
        ----------
        size : int
            Draws per row.

        Returns
        -------
        ndarray, shape (n, size)
        """
        return self._streams._take(NORMAL, self._lanes, size)

    def uniform(self) -> FloatArray:
        """Uniform draws on [0, 1), one per row.

        Returns
        -------
        ndarray, shape (n,)
        """
        return self._streams._take_one(UNIFORM, self._lanes)

    def log_uniform(self) -> FloatArray:
        """Logarithms of uniform draws on [0, 1), one per row; ``-inf`` for a draw of 0.

        Returns
        -------
        ndarray, shape (n,)
        """
        with np.errstate(divide="ignore"):
            return np.log(self.uniform())

    def generator(self, row: int) -> Generator:
        """The generator of a row's stream, for draws that the buffers do not cover.

        Parameters
        ----------
        row : int
            The row, in ``[0, n)``.

        Returns
        -------
        numpy.random.Generator
        """
        return self._streams._generator(int(self._lanes[row]))

    def child(self, row: int) -> Generator:
        """A new child of the generator of a row's stream, which does not move that stream.

        Each call spawns the next child. In a run, the children of a replicate's generator
        follow the two that serve its normals and uniforms, so they never repeat them.

        Parameters
        ----------
        row : int
            The row, in ``[0, n)``.

        Returns
        -------
        numpy.random.Generator
            ``draws.generator(row).spawn(1)[0]``; NumPy raises ``TypeError`` for a
            generator built without a seed sequence, which cannot spawn.
        """
        return self.generator(row).spawn(1)[0]

    def subset(self, rows: npt.ArrayLike) -> Draws:
        """The draws of some rows of this set; they share the rows' streams.

        Parameters
        ----------
        rows : array_like of int
            The rows, in ``[0, n)``; row ``i`` of the result is row ``rows[i]`` of this set.

        Returns
        -------
        Draws
        """
        return Draws(self._streams, self._lanes[np.asarray(rows)])


def tuning_draws(root: SeedSequence, n: int, offset: int) -> Draws:
    # The draws of n tuning chains, from replicates offset on of the tuning namespace.
    streams = Streams(n)
    for chain in range(n):
        streams.assign(chain, replicate_generator(root, TUNING, offset + chain))
    return streams.view(np.arange(n))
