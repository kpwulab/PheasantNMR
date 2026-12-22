"""Several CPU cores, little memory: the way long processing steps (3D processing, NUS reconstruction) are run.

The work is cut into independent slabs (a few 13C planes, a block of 1H points, ...). A slab is read from a big array, transformed with
the ordinary ``funcs`` on its own small copy, and written to its place in the next array. Nothing of the size of the whole zero-filled cube
exists at any time, and slabs run on several worker processes at once.

The big arrays live in shared memory (``multiprocessing.shared_memory``), so the workers read and write them in place and no array is
pickled between processes. With one worker the same code runs in this process with ordinary arrays (no processes, no shared memory).

    with Arena(workers) as ar:
        src = ar.put(cube)                                # copy an array in
        dst = ar.empty((n, m), np.float32)                 # a new array
        ar.map(task, [(src, dst, i0, i1, ...), ...])       # task(*args) for every slab; returns the results in order

``task`` must be a function defined at the top of a module (it is sent to the workers by name) and gets the handles ``src`` / ``dst``;
``get(handle)`` gives the numpy array behind a handle, in the worker as well as here.
"""
from __future__ import annotations

import os
import sys
import threading

import numpy as np

from . import userdirs


def physical_cores() -> int:
    """Physical cores of the machine (hyperthreads / SMT siblings not counted): the number of workers beyond it does not make anything faster. Linux: from
    ``/proc/cpuinfo``; macOS: ``sysctl hw.physicalcpu``; else half of the logical processors (at least 1)."""
    logical = os.cpu_count() or 1
    try:
        if sys.platform.startswith("linux"):
            cores, pid = set(), None
            for ln in open("/proc/cpuinfo"):
                if ln.startswith("physical id"):
                    pid = ln.split(":")[1].strip()
                elif ln.startswith("core id"):
                    cores.add((pid, ln.split(":")[1].strip()))
            if cores:
                return max(1, min(logical, len(cores)))
        elif sys.platform == "darwin":
            v = os.popen("sysctl -n hw.physicalcpu 2>/dev/null").read().strip()
            if v.isdigit() and int(v) >= 1:
                return min(logical, int(v))
    except Exception:
        pass
    return max(1, logical // 2) if logical > 4 else logical


def max_workers() -> int:
    """The largest useful number of workers: the physical cores. Measured on a 16-core / 32-thread machine with the NUS reconstruction of an HCCH-TOCSY (job 43, grid
    128 x 256, 1260 planes): 8 workers 32 s, 12 workers 23 s, 16 workers 17 s (346 s with 16 workers before the reconstruction was made cache friendly); in a test of
    the reconstruction alone 24 workers were no faster than 16 and 32 (one per hyperthread) twice as slow."""
    return physical_cores()


def default_workers() -> int:
    """Worker processes to use: the environment variable ``PHEASANT_WORKERS`` if set (``--workers``), else the number saved from the page (``settings.json``), else the physical
    cores (at most 16; the hyperthreads stay free for the browser and the rest of the machine). Any number is kept within 1 ... the physical cores."""
    top = max_workers()
    v = (userdirs.env("PHEASANT_WORKERS") or "").strip()
    if v.isdigit() and int(v) >= 1:
        return min(int(v), top)
    from . import settings                                  # the number the person chose on the page
    if settings.workers():
        return min(settings.workers(), top)
    return max(1, min(16, top))


# ---------------------------------------------------------------- handles (what a task receives instead of an array)
_ATTACHED = {}          # in a worker: shared memory blocks attached so far, name -> (SharedMemory, array)
_LOCAL = {}             # in the process that created a block: name -> array (no need to attach to one's own block)


def get(handle) -> np.ndarray:
    """The numpy array behind a handle made by ``Arena.empty`` / ``Arena.put`` (in the parent, or attached in a worker)."""
    kind = handle[0]
    if kind == "mem":
        return handle[1]
    _, name, shape, dtype = handle
    if name in _LOCAL:
        return _LOCAL[name]
    hit = _ATTACHED.get(name)
    if hit is None:
        from multiprocessing import shared_memory
        shm = shared_memory.SharedMemory(name=name)
        # (the worker shares the parent's resource tracker, which already knows the block; the parent closes and unlinks it)
        hit = _ATTACHED[name] = (shm, np.ndarray(shape, dtype=np.dtype(dtype), buffer=shm.buf))
    return hit[1]


class ProcessingCancelled(Exception):
    pass


class Arena:
    def __init__(self, workers: int | None = None, cancel=None):
        self.cancel = cancel
        self.workers = default_workers() if workers is None else max(1, int(workers))
        self._blocks = []
        self._pool = None

    def check_cancel(self):
        if self.cancel is not None and self.cancel.is_set():
            raise ProcessingCancelled("Stopped by user")

    # ---- arrays
    def empty(self, shape, dtype):
        dtype = np.dtype(dtype)
        if self.workers == 1:
            return ("mem", np.empty(shape, dtype))
        from multiprocessing import shared_memory
        size = max(1, int(np.prod(shape, dtype=np.int64)) * dtype.itemsize)
        shm = shared_memory.SharedMemory(create=True, size=size)
        self._blocks.append(shm)
        _LOCAL[shm.name] = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
        return ("shm", shm.name, tuple(int(n) for n in shape), dtype.str)

    def put(self, arr: np.ndarray):
        h = self.empty(arr.shape, arr.dtype)
        get(h)[...] = arr
        return h

    def free(self, handle):
        """Give the memory of an array back as soon as it is no longer needed (the other arrays stay)."""
        if handle[0] != "shm":
            return
        _LOCAL.pop(handle[1], None)
        for shm in list(self._blocks):
            if shm.name == handle[1]:
                try:
                    shm.close()
                    shm.unlink()
                except Exception:
                    pass
                self._blocks.remove(shm)

    # ---- running slabs
    def _start(self):
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        main = sys.modules.get("__main__")
        hidden = {}
        for attr in ("__file__", "__spec__"):           # a script without ``if __name__ == "__main__"`` must not be run again by the workers
            if main is not None and hasattr(main, attr):
                hidden[attr] = getattr(main, attr)
                setattr(main, attr, None)
        env = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
        for k in env:                                    # one thread per worker: the cores are used by the workers, not by the BLAS library
            os.environ[k] = "1"
        try:
            self._pool = ctx.Pool(self.workers)
        finally:
            for k, v in env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            for attr, v in hidden.items():
                setattr(main, attr, v)

    def map(self, task, arglist, on_done=None):
        """``task(*args)`` for every ``args`` in ``arglist``; the results in the order of ``arglist``. ``on_done(k, n)`` is called in this
        process after each finished slab (k of n)."""
        arglist = list(arglist)
        n = len(arglist)
        if self.workers == 1 or n <= 1:
            out = []
            for k, a in enumerate(arglist):
                self.check_cancel()
                out.append(task(*a))
                self.check_cancel()
                if on_done:
                    on_done(k + 1, n)
            return out
        if self._pool is None:
            self._start()
        results, errors, lock, done = [None] * n, [], threading.Lock(), threading.Event()
        count = [0]

        def finished(k):
            def cb(res):
                with lock:
                    results[k] = res
                    count[0] += 1
                    k_done = count[0]
                if on_done:
                    on_done(k_done, n)
                if k_done == n:
                    done.set()
            return cb

        def failed(exc):
            errors.append(exc)
            done.set()
        for k, a in enumerate(arglist):
            self._pool.apply_async(task, a, callback=finished(k), error_callback=failed)
        while not done.wait(0.1):
            self.check_cancel()
        self.check_cancel()
        if errors:
            self.close()
            raise errors[0]
        return results

    def close(self):
        if self._pool is not None:
            self._pool.terminate()
            self._pool.join()
            self._pool = None
        for shm in self._blocks:
            try:
                shm.close()
                shm.unlink()
            except Exception:
                pass
        for shm in self._blocks:
            _LOCAL.pop(shm.name, None)
        self._blocks = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def slabs(n: int, workers: int, per_worker: int = 4):
    """Cut ``range(n)`` into about ``per_worker`` x ``workers`` slabs (start, stop): enough pieces to keep every worker busy to the end."""
    parts = max(1, min(n, max(8, workers * per_worker)))          # also with one worker: small slabs keep the memory low
    size = -(-n // parts)
    return [(i, min(n, i + size)) for i in range(0, n, size)]
