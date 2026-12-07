"""Worker processes for the stages that go through cells or bins in parallel.

Workers are started from a forkserver: a clean helper process that has run nothing but this module and numpy. They
are never forked from the main process, which runs polars and so holds many threads; forking a process with threads
can leave a child waiting forever on a lock one of them held.

Workers therefore do not inherit the main process's memory. What they need (the shared state) is handed to them once,
when the pool starts:
  arrays     a NumPy array already in a .npy file (a memory map, or the transpose of one) is passed by its path; any
             other array larger than SMALL is saved once to a temporary folder. Each worker opens these files
             memory-mapped, so the pages are shared between workers as forking shared them
  Writable   a .npy file the workers write into (opened read-write)
  rebuilt    an object with a worker_parts() method (e.g. a Calls reader) is passed as its parts, its arrays as
             files like any other, and rebuilt in each worker from them; so workers share its arrays instead of each
             computing its own copy
  objects    anything else is passed as it is (pickled)
Task functions read the state from the module variable STATE. With one worker everything runs in this process, with
STATE set to the same state, so the task functions are the same either way.

If a worker process dies (killed for lack of memory, or by a failed write to a full disk), the running map raises
BrokenProcessPool rather than waiting forever for the dead worker's results.

Worker processes are limited to one thread each for numerical libraries (OMP, OpenBLAS, MKL), so that many workers
do not oversubscribe the cores: the thread variables are set while the forkserver starts (the workers inherit its
environment), and the main process's own environment is left as it was. A variable already set is kept.
"""
import itertools
import multiprocessing
import multiprocessing.forkserver
import os
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

STATE: dict[str, Any] = {}           # in a worker (or in this process with one worker): the shared state
SMALL = 1 << 20                      # bytes: arrays larger than this go to disk instead of being pickled
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


@dataclass(frozen=True)
class OnDisk:
    """A .npy file a worker opens memory-mapped (transposed if transpose)."""
    path: str
    transpose: bool = False
    mode: Literal["r", "r+"] = "r"

    def open(self) -> np.ndarray:
        a = np.load(self.path, mmap_mode=self.mode)
        return a.T if self.transpose else a


@dataclass(frozen=True)
class Writable:
    """A .npy file the workers write into (it must exist, e.g. made by np.lib.format.open_memmap)."""
    path: str


@dataclass(frozen=True)
class Rebuilt:
    """An object a worker rebuilds as build(**parts)."""
    build: Callable
    parts: dict


def _whole_file(a: np.ndarray) -> OnDisk | None:
    """The file of a memory-mapped array that is a whole .npy file, or the transpose of one; else None."""
    if not isinstance(a, np.memmap) or not a.filename:
        return None
    whole = np.load(a.filename, mmap_mode="r")
    for transpose, view in ((False, a), (True, a.T)):
        if view.shape == whole.shape and view.dtype == whole.dtype and view.flags.c_contiguous \
                and getattr(view, "offset", None) == whole.offset:
            return OnDisk(str(a.filename), transpose)
    return None


def _pack(value: Any, folder: str | None, counter: itertools.count) -> Any:
    """The state as passed to workers; folder None (one worker, this process): only Writable files are converted."""
    if isinstance(value, Writable):
        return OnDisk(value.path, False, "r+")
    if isinstance(value, dict):
        return {k: _pack(v, folder, counter) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_pack(v, folder, counter) for v in value)
    if hasattr(value, "worker_parts") and folder is not None:
        build, parts = value.worker_parts()
        return Rebuilt(build, _pack(parts, folder, counter))
    if isinstance(value, np.ndarray) and folder is not None:
        ref = _whole_file(value)
        if ref is not None:
            return ref
        if value.nbytes > SMALL:
            path = os.path.join(folder, f"array{next(counter)}.npy")
            np.save(path, value)
            return OnDisk(path)
    return value


def _unpack(value: Any) -> Any:
    if isinstance(value, OnDisk):
        return value.open()
    if isinstance(value, Rebuilt):
        return value.build(**_unpack(value.parts))
    if isinstance(value, dict):
        return {k: _unpack(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_unpack(v) for v in value)
    return value


def _init(packed: dict[str, Any]) -> None:
    STATE.clear()
    STATE.update(_unpack(packed))


def _call(fn: Callable, args: tuple) -> Any:
    return fn(*args)


def _start_forkserver(context) -> None:
    """Starts the forkserver (once per main process) with one thread per numerical library: the thread variables
    not already set are set for its start only, and removed again from this process's environment."""
    added = [v for v in THREAD_VARIABLES if v not in os.environ]
    os.environ.update({v: "1" for v in added})
    try:
        context.set_forkserver_preload(["numpy", "template_mc.util.workers"])
        multiprocessing.forkserver.ensure_running()
    finally:
        for v in added:
            del os.environ[v]


def progress(done: int, total: int, t0: float) -> str:
    """"N of M cells (R cells/s, about T min left)": the progress line of a stage that goes through the cells, from
    the cells done since the time t0."""
    per = done / max(time.time() - t0, 1e-9)
    return f"{done:,} of {total:,} cells ({per:.1f} cells/s, about {(total - done) / max(per, 1e-9) / 60:.0f} min left)"


class Workers:
    """A pool of `n` worker processes sharing `state` (module docstring); one worker: this process.

        with Workers(16, {"calls": calls, "table": Writable(path)}) as pool:
            results = pool.map(task, [(k,) for k in range(10)])     # task(k) reads STATE["calls"], ...
    """

    def __init__(self, n: int, state: dict[str, Any]):
        self.folder: str | None = None
        self.pool = None
        if n <= 1:
            _init(_pack(state, None, itertools.count()))
            return
        self.folder = tempfile.mkdtemp(prefix="template-mc-")
        try:
            packed = _pack(state, self.folder, itertools.count())
            context = multiprocessing.get_context("forkserver")
            _start_forkserver(context)
            self.pool = ProcessPoolExecutor(n, mp_context=context, initializer=_init, initargs=(packed,))
        except BaseException:                          # the pool did not start: its temporary folder goes too
            self.close()
            raise

    def map(self, fn: Callable, args: Sequence[tuple]) -> list:
        """fn(*a) for each a of args, in order."""
        if self.pool is None:
            return [fn(*a) for a in args]
        return list(self.pool.map(_call, [fn] * len(args), args))

    def close(self) -> None:
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None
        else:
            STATE.clear()
        if self.folder is not None:
            shutil.rmtree(self.folder, ignore_errors=True)
            self.folder = None

    def __enter__(self) -> "Workers":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def map_chunks(fn: Callable, n: int, size: int, workers: int, state: dict[str, Any], log=None, what: str = "",
               every: int = 40) -> list:
    """fn(a, b) for consecutive chunks [a, b) of `size` items out of n, on `workers` processes sharing `state` (read
    by fn from STATE); the results in order. With log, a progress line after every `every` chunks (what: the name
    the lines start with)."""
    spans = [(a, min(a + size, n)) for a in range(0, n, size)]
    out, t0 = [], time.time()
    with Workers(workers, state) as pool:
        for k in range(0, len(spans), every):
            out += pool.map(fn, spans[k:k + every])
            if log is not None:
                log(f"  {what}: {progress(spans[min(k + every, len(spans)) - 1][1], n, t0)}")
    return out
