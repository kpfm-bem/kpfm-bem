# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Runtime: available cores, worker/thread counts and the thread environment of spawned workers."""

import os
import warnings
import multiprocessing as _mp
import contextlib as _contextlib


_SPAWN = _mp.get_context("spawn")


@_contextlib.contextmanager
def worker_thread_env(cfg):
    """Thread-count environment inherited by spawned workers.

    A spawned worker imports NumPy/Numba before its initializer runs, so the
    OpenMP (Numba) and BLAS pools must be sized through the environment of the
    parent; otherwise every worker starts a pool of all hardware threads
    (e.g. 72 on a two-socket server), which oversubscribes the machine when many workers run.
    """
    nb_t = max(1, int(cfg.get("numba_threads_per_worker", 1)))
    bl_t = max(1, int(cfg.get("blas_threads_per_worker", 1)))
    want = {"NUMBA_NUM_THREADS": nb_t, "OMP_NUM_THREADS": max(nb_t, bl_t),
            "OPENBLAS_NUM_THREADS": bl_t, "MKL_NUM_THREADS": bl_t}
    old = {k: os.environ.get(k) for k in want}
    os.environ.update({k: str(v) for k, v in want.items()})
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def watch_parent():
    """In a worker process: exit as soon as the parent process ends.  A parent killed without the
    chance to stop its workers (SIGKILL, closing the console on Windows, a crash) would otherwise
    leave them computing on their own."""
    import threading
    parent = _mp.parent_process()
    if parent is None:
        return

    def watch():
        parent.join()
        os._exit(1)
    threading.Thread(target=watch, daemon=True, name="kpfm-bem-parent-watch").start()


def init_worker(init, initargs):
    """Initializer of the worker pools: watch_parent, then init(*initargs)."""
    watch_parent()
    if init is not None:
        init(*initargs)


def stop_pool(executor):
    """Stop a ProcessPoolExecutor at once (on an interruption or an error): the pending tasks are
    cancelled and the running ones terminated, instead of waiting for all of them to finish."""
    procs = list((getattr(executor, "_processes", None) or {}).values())
    executor.shutdown(wait=False, cancel_futures=True)
    for p in procs:
        if p.is_alive():
            p.terminate()
    for p in procs:
        p.join(timeout=10)


@_contextlib.contextmanager
def sigterm_as_exit():
    """SIGTERM (kill, a job scheduler, the stop button of an IDE) raises SystemExit(143) in the main
    thread, so that the worker pools are stopped on the way out.  A handler installed by the
    caller is left alone."""
    import signal
    import threading
    if threading.current_thread() is not threading.main_thread() or signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL:
        yield
        return

    def handler(signum, frame):
        raise SystemExit(128+signum)
    old = signal.signal(signal.SIGTERM, handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, old)


def check_memory(need_bytes, what, advice=None):
    """Stop with a clear message, before allocating, when need_bytes exceeds 90 % of the memory available
    now (instead of swapping the computer to a halt or being killed by the system)."""
    avail = available_memory_bytes()
    if need_bytes > 0.9*avail:
        raise MemoryError(
            f"{what} need ~{need_bytes/1e9:.1f} GB, more than 90 % of the {avail/1e9:.1f} GB available now. "
            + (advice or "Crop the charge raster around the scan (CHARGE_FILE, CHARGE_FILE_LX_NM / CHARGE_FILE_LY_NM), "
               "free memory, or use SOLUTION_METHOD = \"full_bem\", whose memory does not depend on the raster size "
               "(user manual, section 8)."))


def available_memory_bytes(default=16e9):
    """Memory available to this process (bytes) on Linux, Windows and macOS; default if unknown."""
    try:                                                         # Linux
        return float(os.sysconf("SC_AVPHYS_PAGES")*os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, ValueError, OSError):
        pass
    try:                                                         # Windows
        import ctypes

        class _MemoryStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        st = _MemoryStatus(); st.dwLength = ctypes.sizeof(_MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return float(st.ullAvailPhys)
    except (AttributeError, OSError):
        pass
    try:                                                         # macOS: half of the physical memory
        import subprocess
        return 0.5*float(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True,
                                        check=True).stdout.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return float(default)


def available_cores():
    """Cores this process may run on (affinity mask, cgroup/taskset aware)."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:                       # not Linux
        return max(1, os.cpu_count() or 1)


def fit_workers_to_cores(cfg, warn=True):
    """Never more parallel threads than cores: N_WORKERS x max(NUMBA_THREADS_PER_WORKER,
    BLAS_THREADS_PER_WORKER) is reduced (N_WORKERS first) to the available cores.  The libraries
    of the main process keep their own thread choice (it runs alone when the workers are idle)."""
    cores = available_cores()
    per = max(1, int(cfg.get("numba_threads_per_worker", 1)), int(cfg.get("blas_threads_per_worker", 1)))
    nw = max(1, int(cfg.get("n_workers", 1)))
    if nw*per <= cores:
        return cfg
    per2 = min(per, cores); nw2 = max(1, cores//per2)
    if warn:
        warnings.warn(f"N_WORKERS x threads per worker = {nw} x {per} exceeds the {cores} available cores: "
                      f"using {nw2} workers" + (f" x {per2} threads" if per2 != per else ""), stacklevel=2)
    return dict(cfg, n_workers=nw2, numba_threads_per_worker=min(int(cfg.get("numba_threads_per_worker", 1)), per2),
                blas_threads_per_worker=min(int(cfg.get("blas_threads_per_worker", 1)), per2))
