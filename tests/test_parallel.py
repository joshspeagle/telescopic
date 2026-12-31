import functools
import gc
import multiprocessing
import os
import signal
import sys
import threading
import warnings
import weakref
from concurrent.futures import Executor, Future, ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import replace

import numpy as np
import pytest
import threadpoolctl

import telescopic
from references import assert_same_outputs, assert_same_replicates, gaussian_log_prob
from telescopic import _parallel, _progress, engine
from telescopic._parallel import Interrupt, execute, opened
from telescopic.initial import Normal
from telescopic.kernels import MALA, RandomWalk, State
from telescopic.results import Result
from telescopic.target import Target
from telescopic.warnings import ConvergenceWarning, InputWarning

INIT = Normal([2.0, -1.0], [4.0, 4.0])
# The cap makes a bug that keeps pairs apart fail instead of hanging a worker.
SETTINGS = {"k": 3, "m": 30, "lag": 3, "max_iter": 10_000}


def job(log_prob=gaussian_log_prob, args=()):
    # Point by point, so that a replicate's results are bitwise the same in any batch.
    return functools.partial(
        engine._run,
        Target(log_prob, args=args),
        RandomWalk(np.eye(2)),
        INIT,
        rng=5,
        **SETTINGS,
    )


def executed(*args, **kwargs):
    # execute, raising the error that stopped the run.
    replicates, error, _ = execute(*args, **kwargs)
    if error is not None:
        try:
            raise error
        finally:
            del error  # the traceback keeps this frame
    return replicates


def never(status):
    return False


class Serial:
    # A pool with only map, run in this process; it counts the replicates it runs and
    # the chunks of each wave.
    def __init__(self):
        self.ran, self.waves = 0, []

    def map(self, function, items):
        self.ran += sum(len(item) for item in items)
        self.waves.append(len(items))
        return [function(item) for item in items]


class Sized(Serial):
    # A pool that reports its size as multiprocessing.Pool does.
    _processes = 2


class Counting(ThreadPoolExecutor):
    # An executor that records the size of each chunk submitted to it.
    def __init__(self, workers):
        super().__init__(workers)
        self.chunks = []

    def submit(self, function, piece, **options):
        self.chunks.append(len(piece))
        return super().submit(function, piece, **options)


def test_results_do_not_depend_on_the_pool():
    indices = np.arange(30)
    alone = executed(job(), indices, None, never)
    with ThreadPoolExecutor(3) as threads, opened(2) as workers:
        for pool in (workers, threads, Serial()):
            assert_same_replicates(executed(job(), indices, pool, never), alone)


def test_the_sampler_runs_its_pilot_and_replicates_on_its_pool():
    pool = Serial()
    pooled = telescopic.sample(gaussian_log_prob, INIT, 20, pool=pool, rng=6)
    alone = telescopic.sample(gaussian_log_prob, INIT, 20, rng=6)
    assert pool.ran == 100 + 20
    np.testing.assert_array_equal(pooled.pilot, alone.pilot)
    assert_same_replicates(pooled._replicates, alone._replicates)


class Sampling(Counting):
    # Records each chunk's size and runs only its first replicate, so that a large run
    # costs one replicate per chunk.
    def submit(self, function, piece, **options):
        self.chunks.append(len(piece))
        return ThreadPoolExecutor.submit(self, function, piece[:1], **options)


@pytest.mark.parametrize(
    ("n", "workers", "chunks"), [(3, 4, 3), (200, 4, 4), (2_000, 4, 8), (1_000, 1, 4)]
)
def test_a_pool_gets_chunks_of_full_lanes_and_at_most_four_per_worker(n, workers, chunks):
    # 2,000 replicates fill 256 lanes 8 times; 1,000 on one worker are cut in four.
    with Sampling(workers) as executor:
        executed(job(), np.arange(n), executor, never)
    assert len(executor.chunks) == chunks
    assert max(executor.chunks) - min(executor.chunks) <= 1


@pytest.mark.parametrize(("n", "workers", "chunks"), [(4_096, 1, 4), (4_097, 1, 5)])
def test_pool_chunks_never_exceed_the_replicate_cap(n, workers, chunks):
    # The cap of 1,024 binds above 4,096 replicates per worker, where one replicate more
    # makes a fifth chunk.
    with Sampling(workers) as executor:
        executed(job(), np.arange(n), executor, never)
    assert sum(executor.chunks) == n
    assert len(executor.chunks) == chunks
    assert max(executor.chunks) <= _parallel.MAX_CHUNK == 1_024
    assert max(executor.chunks) - min(executor.chunks) <= 1


def test_results_do_not_depend_on_the_replicate_cap(monkeypatch):
    # 60 replicates on 2 workers make 2 chunks of 30; a cap of 8 makes 8 chunks of 7 or 8.
    alone = executed(job(), np.arange(60), None, never)
    monkeypatch.setattr(_parallel, "MAX_CHUNK", 8)
    with Counting(2) as executor:
        capped = executed(job(), np.arange(60), executor, never)
    assert len(executor.chunks) == 8
    assert_same_replicates(capped, alone)


def test_a_map_pool_that_reports_its_size_gets_waves_of_that_size():
    # 2,000 replicates on 2 workers: 8 chunks, in waves of 2.
    pool = Sized()
    executed(job(), np.arange(2_000), pool, never)
    assert pool.waves == [2, 2, 2, 2]


class Unsized:
    # An executor that does not report its size, as a cluster's may.
    def __init__(self, executor):
        self.submit = executor.submit


def one_cpu(monkeypatch):
    monkeypatch.setattr(_parallel.os, "process_cpu_count", lambda: 1, raising=False)
    monkeypatch.setattr(_parallel.os, "cpu_count", lambda: 1)


@pytest.mark.parametrize(("n_workers", "chunks"), [(None, 1), (4, 4)])
def test_n_workers_sizes_the_pilot_and_the_run_on_a_pool_that_hides_its_size(
    n_workers, chunks, monkeypatch
):
    # 100 pilot pairs, then 100 replicates: one chunk per worker each, the workers counted
    # by the CPUs (1) unless n_workers says otherwise.
    one_cpu(monkeypatch)
    with Counting(4) as threads:
        sampler = telescopic.CoupledSampler(
            gaussian_log_prob,
            INIT,
            kernel=RandomWalk(np.eye(2)),
            pool=Unsized(threads),
            n_workers=n_workers,
            rng=0,
        )
        sampler.meeting_times(100)
        sampler.run(100)
    assert threads.chunks == [100 // chunks] * 2 * chunks


def test_n_workers_sizes_the_waves_of_a_map_pool_that_hides_its_size(monkeypatch):
    # 2,000 replicates on 2 stated workers: 8 chunks of at most a full set of lanes, in
    # waves of 2. Sized by the 1 CPU they would be 4 chunks in waves of 1.
    one_cpu(monkeypatch)
    pool = Serial()
    executed(job(), np.arange(2_000), pool, never, n_workers=2)
    assert pool.waves == [2, 2, 2, 2]


def test_n_workers_wins_over_the_size_a_pool_reports():
    with Counting(2) as executor:
        executed(job(), np.arange(200), executor, never, n_workers=4)
    assert executor.chunks == [50] * 4


def test_results_do_not_depend_on_n_workers():
    runs = [
        telescopic.sample(gaussian_log_prob, INIT, 20, pool=Serial(), n_workers=n, rng=6)
        for n in (None, 1, 5)
    ]
    for other in runs[1:]:
        np.testing.assert_array_equal(other.pilot, runs[0].pilot)
        assert_same_replicates(other._replicates, runs[0]._replicates)


@pytest.mark.parametrize(
    ("pool", "n_workers", "error", "message"),
    [
        (Serial(), 0, ValueError, "n_workers must be at least 1, not 0"),
        (Serial(), 2.0, TypeError, "n_workers must be None or a positive integer, not 2.0"),
        (Serial(), True, TypeError, "n_workers must be None or a positive integer, not True"),
        (None, 2, ValueError, "n_workers is for an executor or a pool.*pool=None runs"),
        (2, 2, ValueError, "n_workers is for an executor or a pool.*pool=2 is already"),
        (np.int64(2), 2, ValueError, "n_workers is for an executor or a pool.*pool=2 is already"),
    ],
)
def test_invalid_n_workers_raise(pool, n_workers, error, message):
    with pytest.raises(error, match=message):
        telescopic.CoupledSampler(gaussian_log_prob, INIT, pool=pool, n_workers=n_workers)


def test_n_workers_as_a_numpy_integer_is_the_integer():
    sampler = telescopic.CoupledSampler(
        gaussian_log_prob, INIT, pool=Serial(), n_workers=np.int64(2)
    )
    assert type(sampler.n_workers) is int


def checked_log_prob(x, threads, ignores_ctrl_c):
    # Raises unless BLAS runs `threads` threads and Ctrl-C is ignored or not, as asked.
    info = threadpoolctl.threadpool_info()
    running = [library["num_threads"] for library in info if library["user_api"] == "blas"]
    ignored = signal.getsignal(signal.SIGINT) == signal.SIG_IGN
    if any(n != threads for n in running) or ignored != ignores_ctrl_c:
        raise RuntimeError(f"BLAS threads {running}, Ctrl-C ignored: {ignored}")
    return gaussian_log_prob(x)


def test_tasks_in_other_processes_pin_blas_and_ignore_ctrl_c(monkeypatch):
    # The workers would start with two BLAS threads; conftest.py sets one for the tests.
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.setenv(name, "2")
    pinned = job(checked_log_prob, (1, True))
    with opened(1) as workers:
        executed(pinned, np.arange(4), workers, never)
    with ProcessPoolExecutor(1, multiprocessing.get_context("spawn")) as executor:
        executed(pinned, np.arange(4), executor, never)


def test_tasks_in_this_process_leave_its_settings_alone():
    with threadpoolctl.threadpool_limits(2), ThreadPoolExecutor(2) as threads:
        executed(job(checked_log_prob, (2, False)), np.arange(4), threads, never)


def test_workers_are_made_while_ctrl_c_is_ignored(monkeypatch):
    # A process made then starts with Ctrl-C ignored, so a press while it imports does
    # not kill it.
    workers = _parallel.Workers(2)
    seen = []
    monkeypatch.setattr(
        workers.executor, "submit", lambda *args: seen.append(signal.getsignal(signal.SIGINT))
    )
    workers.start()
    workers.executor.shutdown()
    assert seen == [signal.SIG_IGN, signal.SIG_IGN]


def test_workers_that_fail_to_start_are_stopped(monkeypatch):
    stopped = []

    def fail(workers):
        raise KeyboardInterrupt

    monkeypatch.setattr(_parallel.Workers, "start", fail)
    monkeypatch.setattr(_parallel.Workers, "terminate", lambda workers: stopped.append(True))
    with pytest.raises(KeyboardInterrupt), opened(1):
        pass
    assert stopped == [True]


def test_invalid_settings_raise_before_workers_start(monkeypatch):
    def refuse(n):
        raise AssertionError("workers started")

    monkeypatch.setattr(_parallel, "Workers", refuse)
    sampler = telescopic.CoupledSampler(gaussian_log_prob, INIT, pool=2)
    with pytest.raises(TypeError, match="k must be an integer or 'auto'"):
        sampler.run(10, k="bad")


def nan_log_prob(x):
    return np.nan


def test_an_error_in_a_worker_reaches_the_caller():
    with pytest.raises(ValueError, match="log_prob returned nan"), opened(1) as workers:
        executed(job(nan_log_prob), np.arange(8), workers, never)


def test_workers_stopped_by_an_error_are_freed_once_the_caller_drops_it():
    # In a cycle with the error, the workers' event would wait for a collection, which
    # warns on Python 3.11 and 3.12 when it runs inside a call of the resource tracker.
    gc.disable()
    try:
        with (
            pytest.raises(ValueError, match="log_prob returned nan") as caught,
            opened(1) as workers,
        ):
            executed(job(nan_log_prob), np.arange(8), workers, never)
        freed = weakref.ref(workers)
        del caught, workers
        assert freed() is None
    finally:
        gc.enable()


def test_a_monitors_stop_reaches_the_replicates_of_telescopics_workers():
    # The first run's monitor stops it and so sets the workers' event, before the second
    # run submits a chunk: the second run's result does not depend on when a stop arrives.
    # Its first chunk starts one set of lanes and refills none, and the others run nothing.
    with opened(1) as workers:
        executed(job(), np.arange(8), workers, lambda status: True)
        stopped = executed(job(), np.arange(2048), workers, never)
    np.testing.assert_array_equal(stopped.index, np.arange(engine.LANES))
    np.testing.assert_array_equal(stopped.requested, np.arange(2048))


def test_a_chunk_that_starts_after_the_stop_runs_nothing_unless_it_is_the_first(
    monkeypatch,
):
    stop = threading.Event()
    stop.set()
    monkeypatch.setattr(_parallel, "_stop", stop)
    payload = _parallel._dumps(job())
    assert _parallel._task(payload, os.getpid(), np.arange(600)) is None
    first = _parallel._task(payload, os.getpid(), np.arange(600), first=True)
    np.testing.assert_array_equal(first.replicates.index, np.arange(engine.LANES))


@pytest.mark.parametrize("pool", ["threads", "map"])
@pytest.mark.parametrize("at_once", [True, False])
def test_a_stop_on_a_pool_keeps_the_finished_chunks(pool, at_once, monkeypatch):
    # A stop before any chunk starts, or once one has finished: chunks not started are
    # dropped, except the first, and the result lacks requested replicates. One worker, so
    # that the 4 chunks run one at a time.
    one_cpu(monkeypatch)
    indices = np.arange(1_000)
    stopping, released = [], threading.Event()
    task = _parallel._task

    def held(payload, parent, piece, first=False):
        # A chunk after the first waits until the parent has canceled those not started,
        # and fails the run if it never does.
        if not first:
            assert released.wait(60)
        return task(payload, parent, piece, first)

    def monitor(status):
        # Released at the call after the stop, once the parent has canceled.
        if stopping:
            released.set()
        if at_once or status.finished:
            stopping.append(True)
        return bool(stopping)

    with ThreadPoolExecutor(1) as thread:
        if pool == "threads":
            monkeypatch.setattr(_parallel, "_task", held)
            if at_once:
                thread.submit(released.wait)  # the first chunk is still queued at the stop
        runner = thread if pool == "threads" else Serial()
        try:
            stopped = executed(job(), indices, runner, monitor)
        finally:
            released.set()  # a failing run fails instead of leaving the thread waiting
    assert 0 < len(stopped.index) < len(indices)
    np.testing.assert_array_equal(stopped.index, np.arange(len(stopped.index)))
    np.testing.assert_array_equal(stopped.requested, indices)


class Broken(Executor):
    # Runs the first chunk, if asked, and fails the others, as a process pool does once
    # Ctrl-C has killed one of its idle workers.
    _max_workers = 2

    def __init__(self, first):
        self.first = first

    def submit(self, function, piece, first):
        future = Future()
        if first and self.first:
            future.set_result(function(piece, first=True))
        else:
            future.set_exception(BrokenProcessPool("a worker died"))
        return future


def test_a_pool_broken_after_a_stop_returns_the_finished_chunks():
    # 200 replicates in 2 chunks: the first ran.
    stopped = executed(job(), np.arange(200), Broken(first=True), lambda status: True)
    np.testing.assert_array_equal(stopped.index, np.arange(100))
    np.testing.assert_array_equal(stopped.requested, np.arange(200))
    # A process pool that breaks ends its running chunks too, the slowest ones.
    np.testing.assert_array_equal(stopped.abandoned, np.arange(100, 200))


@pytest.mark.parametrize(
    ("first", "monitor"), [(True, never), (False, lambda status: True)], ids=["no stop", "no part"]
)
def test_a_broken_pool_raises_without_a_stop_or_a_finished_chunk(first, monitor):
    with pytest.raises(BrokenProcessPool):
        executed(job(), np.arange(200), Broken(first), monitor)


def test_ctrl_c_once_stops_new_replicates_and_twice_raises(capsys):
    previous = signal.getsignal(signal.SIGINT)
    interrupt = Interrupt()
    with interrupt.catching():
        signal.raise_signal(signal.SIGINT)
        assert interrupt.stopping
        assert "press Ctrl-C again" in capsys.readouterr().err
        with pytest.raises(KeyboardInterrupt):
            signal.raise_signal(signal.SIGINT)
    assert signal.getsignal(signal.SIGINT) is previous


def interrupting(after):
    # A log-density that presses Ctrl-C at its evaluation number `after`.
    calls = 0

    def log_prob(x):
        nonlocal calls
        calls += 1
        if calls == after:
            signal.raise_signal(signal.SIGINT)
        return gaussian_log_prob(x)

    return log_prob


def test_an_interrupted_run_is_completed_by_the_next_run(capsys):
    # Ctrl-C after 2,000 evaluations, while the first 256 replicates (one per lane) are
    # in progress: they finish, and the next run starts with the 44 missing ones, so the
    # two runs equal one uninterrupted run. k = 40 keeps the pairs from meeting late.
    kernel = RandomWalk(np.eye(2))
    sampler = telescopic.CoupledSampler(interrupting(2_000), INIT, kernel=kernel, rng=7)
    first = sampler.run(300, k=40, m=40)
    assert first.interrupted
    np.testing.assert_array_equal(first.index, np.arange(engine.LANES))
    second = sampler.run(50)
    assert not second.interrupted
    whole = telescopic.sample(gaussian_log_prob, INIT, 306, kernel=kernel, k=40, m=40, rng=7)
    assert_same_replicates(second._replicates, whole._replicates)
    assert "press Ctrl-C again" in capsys.readouterr().err


def test_ctrl_c_after_the_replicates_keeps_the_run(monkeypatch):
    # While the result was built, Ctrl-C raised KeyboardInterrupt: the caller got no
    # result, and a second run's finished replicates were lost in the merge.
    def interrupted(*args, **kwargs):
        signal.raise_signal(signal.SIGINT)
        return Result(*args, **kwargs)

    sampler = telescopic.CoupledSampler(
        gaussian_log_prob, INIT, kernel=RandomWalk(np.eye(2)), rng=18
    )
    monkeypatch.setattr("telescopic.sampler.Result", interrupted)
    try:
        result = sampler.run(20, k=40, m=40)
    except KeyboardInterrupt:
        pytest.fail("Ctrl-C after the replicates raised KeyboardInterrupt")
    assert result.n_replicates == 20
    assert not result.interrupted


def test_a_process_that_ignores_ctrl_c_keeps_ignoring_it():
    # Workers of a user's pool that ignore Ctrl-C got it back during their runs.
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        with Interrupt().catching():
            assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN
    finally:
        signal.signal(signal.SIGINT, previous)


def test_a_handler_that_python_did_not_install_is_left_alone(monkeypatch):
    # An embedding host's handler reads as None: restoring None raised TypeError, and
    # Python's default handler replaced the host's.
    calls = []
    monkeypatch.setattr(signal, "getsignal", lambda signum: None)
    monkeypatch.setattr(signal, "signal", lambda *args: calls.append(args))
    with Interrupt().catching(), _parallel._sigint(signal.SIG_IGN):
        pass
    assert calls == []


def test_ctrl_c_during_tuning_reaches_the_callers_handler():
    # A handler set for the whole of run raised KeyboardInterrupt during tuning instead.
    # The default kernel's tuning makes the first evaluation.
    calls = []
    previous = signal.signal(signal.SIGINT, lambda signum, frame: calls.append(signum))
    try:
        result = telescopic.sample(interrupting(1), INIT, 5, k=40, rng=7)
    except KeyboardInterrupt:
        pytest.fail("Ctrl-C during tuning raised KeyboardInterrupt")
    finally:
        signal.signal(signal.SIGINT, previous)
    assert calls == [signal.SIGINT]
    assert not result.interrupted


def test_ctrl_c_during_the_pilot_raises():
    kernel = RandomWalk(np.eye(2))
    sampler = telescopic.CoupledSampler(interrupting(50), INIT, kernel=kernel, rng=7)
    with pytest.raises(KeyboardInterrupt):
        sampler.meeting_times(20)


def test_a_run_in_another_thread_leaves_ctrl_c_alone():
    with ThreadPoolExecutor(1) as thread:
        run = thread.submit(telescopic.sample, gaussian_log_prob, INIT, 5, k=40, rng=8)
        assert run.result().n_replicates == 5


class Apart(RandomWalk):
    # X and Y step apart, so that no pair meets.
    def step(self, target, state, draws):
        x = state.x + 1.0
        return State(x, target.log_prob(x)), np.ones(len(x))

    def coupled_step(self, target, state_x, state_y, draws):
        y = state_y.x - 1.0
        return self.step(target, state_x, draws)[0], State(y, target.log_prob(y))


def test_slow_pilot_pairs_on_a_pool_warn_after_the_run(monkeypatch):
    monkeypatch.setattr("telescopic.diagnostics.slow_pair_threshold", lambda lag, m: 100)
    sampler = telescopic.CoupledSampler(
        gaussian_log_prob, INIT, kernel=Apart(np.eye(2)), pool=Serial(), rng=9
    )
    with pytest.warns(ConvergenceWarning, match="pilot pair 0 has not met after 100 "):
        sampler.meeting_times(2, max_iter=101)


def progressing(pool=None):
    kernel = RandomWalk(np.eye(2))
    return telescopic.CoupledSampler(
        gaussian_log_prob, INIT, kernel=kernel, pool=pool, progress=True, rng=8
    )


@pytest.mark.parametrize("pool", [None, Serial()], ids=["here", "pool"])
def test_progress_falls_back_to_lines_on_stderr_without_tqdm(pool, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "tqdm", None)
    monkeypatch.setattr(_progress, "INTERVAL", 0.0)
    sampler = progressing(pool)
    sampler.meeting_times(4)
    sampler.run(5, k=40)
    lines = capsys.readouterr().err.splitlines()
    assert lines[0].startswith("telescopic: pilot pairs: ")
    assert lines[-1].startswith("telescopic: replicates: 5 of 5 replicates finished")


def test_the_progress_argument_of_a_run_covers_its_pilot(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "tqdm", None)
    sampler = telescopic.CoupledSampler(
        gaussian_log_prob, INIT, kernel=RandomWalk(np.eye(2)), rng=19
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)  # a short run may meet late
        sampler.run(5, progress=True)
    assert capsys.readouterr().err.startswith("telescopic: pilot pairs: 100 of 100")


def test_progress_bars_count_the_replicates_as_they_finish(capsys):
    # The pilot pairs meet at different iterations, so the bar moves by increments.
    progressing().meeting_times(4)
    assert "4/4" in capsys.readouterr().err.split("\r")[-1]


def test_pools_ship_functions_with_cloudpickle_and_say_what_to_do_without(monkeypatch):
    nameless = job(lambda x: gaussian_log_prob(x))
    executed(nameless, np.arange(4), Serial(), never)
    monkeypatch.setitem(sys.modules, "cloudpickle", None)
    with pytest.raises(TypeError, match="install cloudpickle"):
        executed(nameless, np.arange(4), Serial(), never)


def locked_log_prob(x, lock):
    return gaussian_log_prob(x)


@pytest.mark.parametrize("cloudpickle", [True, False], ids=["cloudpickle", "pickle"])
def test_a_job_that_cannot_be_pickled_names_the_cause(cloudpickle, monkeypatch):
    # Installing cloudpickle is advised only where it is missing.
    if not cloudpickle:
        monkeypatch.setitem(sys.modules, "cloudpickle", None)
    locked = job(locked_log_prob, (threading.Lock(),))
    with pytest.raises(TypeError, match=r"cannot pickle '_thread\.lock' object") as error:
        executed(locked, np.arange(4), Serial(), never)
    assert ("install cloudpickle" in str(error.value)) is not cloudpickle


def test_a_worker_that_cannot_load_the_job_says_why():
    with pytest.raises(RuntimeError, match="could not load the target"):
        _parallel._load(b"not a pickle")


@pytest.mark.parametrize(
    ("pool", "error", "message"),
    [
        (True, TypeError, "pool must be None, a number of processes"),
        ("four", TypeError, "pool must be None, a number of processes"),
        (object(), TypeError, "pool must be None, a number of processes"),
        (0, ValueError, "pool must be at least 1, not 0"),
        # It failed after tuning, with an error that did not name pool.
        (ThreadPoolExecutor, TypeError, "not the class ThreadPoolExecutor"),
    ],
)
def test_invalid_pools_raise(pool, error, message):
    with pytest.raises(error, match=message):
        telescopic.CoupledSampler(gaussian_log_prob, INIT, pool=pool)


def test_a_number_of_processes_as_a_numpy_array_opens_workers():
    # np.array(1) passed the check, and then served as the pool itself.
    sampler = telescopic.CoupledSampler(gaussian_log_prob, INIT, pool=np.array(1))
    with opened(sampler.pool) as pool:
        assert isinstance(pool, _parallel.Workers)


def test_pools_beyond_the_platforms_limit_raise(monkeypatch):
    # ProcessPoolExecutor takes at most 61 processes on Windows.
    monkeypatch.setattr(_parallel, "MAX_PROCESSES", 61)
    with pytest.raises(ValueError, match="pool must be from 1 to 61 processes"):
        telescopic.CoupledSampler(gaussian_log_prob, INIT, pool=62)


@pytest.mark.parametrize(
    ("kernel", "phases"),
    [(RandomWalk(), ["tuning"]), (MALA(), ["tuning", "tuning the step size"])],
    ids=["rwmh", "mala"],
)
def test_tuning_reports_progress(kernel, phases, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "tqdm", None)
    monkeypatch.setattr(_progress, "INTERVAL", np.inf)  # one line per phase, as it ends
    sampler = telescopic.CoupledSampler(
        gaussian_log_prob, INIT, grad=lambda x: -x, kernel=kernel, progress=True, rng=8
    )
    sampler.tune()
    lines = capsys.readouterr().err.splitlines()
    assert [line.split(": ")[1] for line in lines] == phases
    assert all(" steps finished in " in line for line in lines)


def gaussian_log_prob_and_grad(x):
    return gaussian_log_prob(x), -x


def test_a_target_with_log_prob_and_grad_runs_on_a_pool():
    # The pool's workers get the target pickled, its log_prob_and_grad with it.
    runs = [
        telescopic.sample(
            gaussian_log_prob,
            INIT,
            20,
            log_prob_and_grad=gaussian_log_prob_and_grad,
            kernel=MALA(0.8, cov=np.eye(2)),
            pool=pool,
            k=20,
            m=40,
            lag=20,
            rng=6,
        )
        for pool in (None, Serial())
    ]
    assert_same_replicates(runs[1]._replicates, runs[0]._replicates)


class TwoArguments(Exception):
    # An error that pickles but does not unpickle: its constructor needs two arguments.
    def __init__(self, code, detail):
        super().__init__(f"{code}: {detail}")


calls = 0


def failing_log_prob(x):
    # Raises TwoArguments at the process's evaluation number 40,000, after the first
    # replicates of a chunk of 512 have finished.
    global calls
    calls += 1
    if calls == 40_000:
        raise TwoArguments(7, "the model failed")
    return gaussian_log_prob(x)


def test_an_error_that_does_not_unpickle_keeps_the_finished_chunks():
    # A process pool unpickles a chunk's result in its own thread, and a failure there
    # breaks the pool: every chunk, the finished ones too, was lost.
    with opened(1) as workers:
        replicates, error, _ = execute(job(failing_log_prob), np.arange(2_048), workers, never)
    assert type(error) is RuntimeError
    assert str(error) == "TwoArguments: 7: the model failed"
    assert any("Traceback" in note and "failing_log_prob" in note for note in error.__notes__)
    assert len(replicates.index)
    np.testing.assert_array_equal(replicates.requested, np.arange(2_048))
    alone = executed(job(), replicates.index, None, never)
    assert_same_outputs(replace(replicates, requested=alone.requested), alone)


CACHED = ValueError("cached")
by_thread = threading.local()
started = threading.Barrier(2, timeout=60)
both = threading.Barrier(2, timeout=60)


def cached_log_prob(x):
    # Raises CACHED at the evaluation number 12,000 of each thread, in its second chunk of
    # 263 replicates, once the other thread has reached its own: both raise. Each thread
    # first waits for the other to hold a chunk, or a thread slow to start (as on macOS)
    # leaves both of the first two chunks to the other. The sampler's record of the target
    # is made in the main thread, which holds no chunk.
    if threading.current_thread() is threading.main_thread():
        return gaussian_log_prob(x)
    by_thread.calls = getattr(by_thread, "calls", 0) + 1
    if by_thread.calls == 1:
        started.wait()
    if by_thread.calls == 12_000:
        both.wait()
        raise CACHED
    return gaussian_log_prob(x)


def test_a_cached_exception_raised_by_two_chunks_counts_each_chunk_once():
    # The second chunks of two new threads raise the same object: it carries one note,
    # and the replicates of the first chunks and of both failed ones, each counted once.
    kernel = RandomWalk(np.eye(2))
    with ThreadPoolExecutor(2) as pool:
        sampler = telescopic.CoupledSampler(cached_log_prob, INIT, kernel=kernel, pool=pool, rng=5)
        with pytest.raises(ValueError, match="cached") as caught:
            sampler.run(2_100, **SETTINGS)
    assert caught.value is CACHED
    notes = [note for note in CACHED.__notes__ if note.startswith("telescopic:")]
    assert len(notes) == 1
    assert "Errors stopped 1 other chunks of the run too" in notes[0]
    kept = CACHED.telescopic_result.index
    assert np.isin(np.arange(526), kept).all()
    assert len(kept) > 526


class Outside:
    # An initial distribution whose draws after the first `after` start where
    # supported_log_prob is zero.
    def __init__(self, after):
        self.after, self.draws = after, 0

    def __call__(self, rng):
        self.draws += 1
        point = rng.standard_normal(2)
        return point + np.array([10.0, 0.0]) if self.draws > self.after else point


def supported_log_prob(x):
    return -np.inf if x[0] > 9.0 else gaussian_log_prob(x)


@pytest.mark.parametrize(
    ("pool", "after"), [(None, 600), (Sized(), 300)], ids=["live", "after the run"]
)
def test_a_warning_raised_as_an_error_keeps_the_finished_replicates(pool, after):
    # The warning about zero-density starts, an error under this suite's filter: in this
    # process from the monitor once replicates have finished, and on a pool, which copies
    # the initial distribution into each chunk of 200, from the check after the run.
    kernel = RandomWalk(np.eye(2))
    sampler = telescopic.CoupledSampler(
        supported_log_prob, Outside(after), kernel=kernel, pool=pool, rng=3
    )
    with pytest.raises(InputWarning, match="start where the target density is zero") as caught:
        sampler.run(600, **SETTINGS)
    kept = caught.value.telescopic_result
    assert len(kept.index)
    assert sampler.settings is not None
    assert_same_replicates(sampler._replicates, kept._replicates)


def test_a_monitor_error_on_a_pool_keeps_the_finished_chunks():
    # One thread runs 4 chunks of 250 in turn: the monitor raises once one has finished.
    raised = RuntimeError("the monitor failed")

    def monitor(status):
        if status.finished:
            raise raised
        return False

    with ThreadPoolExecutor(1) as pool:
        replicates, error, _ = execute(job(), np.arange(1_000), pool, monitor)
    assert error is raised
    assert 250 <= len(replicates.index) <= 500
    np.testing.assert_array_equal(replicates.requested, np.arange(1_000))


def test_the_chunks_of_a_broken_pool_count_as_one_error():
    # Broken fails each chunk but the first: 600 replicates in 3 chunks of 200 on its 2
    # workers, two of which raise BrokenProcessPool.
    replicates, error, others = execute(job(), np.arange(600), Broken(first=True), never)
    assert isinstance(error, BrokenProcessPool)
    assert others == 0
    np.testing.assert_array_equal(replicates.index, np.arange(200))
    np.testing.assert_array_equal(replicates.abandoned, np.arange(200, 600))


def test_a_map_that_raises_abandons_its_wave():
    class Failing(Sized):
        def map(self, function, items):
            if self.waves:
                raise RuntimeError("a worker died")
            return super().map(function, items)

    replicates, error, _ = execute(job(), np.arange(1_600), Failing(), never)
    assert str(error) == "a worker died"
    chunk = len(replicates.index) // 2
    np.testing.assert_array_equal(replicates.abandoned, np.arange(2 * chunk, 4 * chunk))


@pytest.mark.parametrize("pool", ["threads", "map"])
def test_a_sink_gets_each_chunk_of_a_pool_as_it_returns(pool):
    handed = []
    indices = np.arange(40)
    with ThreadPoolExecutor(2) as threads:
        given = threads if pool == "threads" else Serial()
        replicates = executed(job(), indices, given, never, 4, sink=handed.append)
    assert len(handed) == 4
    assert_same_outputs(engine.merge(handed), replicates)


def test_an_error_of_the_sink_on_a_pool_stops_the_run_and_keeps_every_chunk():
    full = OSError("disk full")

    def sink(part):
        raise full

    # Three chunks of 200 on two workers: two waves.
    serial = Serial()
    replicates, error, _ = execute(job(), np.arange(600), serial, never, 2, sink=sink)
    # Both chunks of the first wave are kept; the second wave never started.
    assert error is full
    assert serial.waves == [2]
    np.testing.assert_array_equal(replicates.index, np.arange(400))
