# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Worker pools: an interrupted run stops its workers; a killed parent leaves no workers behind."""
import os
import signal
import subprocess
import sys
import textwrap
import time

import pytest

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")

HELPER = '''
import os, time
from pathlib import Path

def init(folder):
    globals()["FOLDER"] = Path(folder)

def solve(task):
    (FOLDER/f"{os.getpid()}.pid").write_text("")
    time.sleep(120)
    return {"idx": task[0], "runtime_s": 0.0}
'''

DRIVER = '''
import sys
sys.path.insert(0, {folder!r})
import slow_tasks
from kpfm_bem.run.tasks import _run_tasks
from kpfm_bem.runtime import sigterm_as_exit

if __name__ == "__main__":
    cfg = dict(n_workers=2, progress_every=1)
    with sigterm_as_exit():
        _run_tasks([(i,) for i in range(4)], cfg, slow_tasks.solve, slow_tasks.init, ({folder!r},), "point")
'''


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:                                         # a zombie waiting for its (new) parent is not running
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split(") ")[1][0] != "Z"
    except OSError:
        return True


def _start(tmp_path):
    (tmp_path/"slow_tasks.py").write_text(HELPER)
    (tmp_path/"driver.py").write_text(textwrap.dedent(DRIVER.format(folder=str(tmp_path))))
    p = subprocess.Popen([sys.executable, str(tmp_path/"driver.py")], cwd=tmp_path, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    t0 = time.time()
    while len(list(tmp_path.glob("*.pid"))) < 2:
        assert p.poll() is None and time.time()-t0 < 120, p.stdout.read() if p.poll() is not None else "timeout"
        time.sleep(0.2)
    return p, [int(f.stem) for f in tmp_path.glob("*.pid")]


def _wait_gone(pids, timeout=15.0):
    t0 = time.time()
    while any(_alive(q) for q in pids) and time.time()-t0 < timeout:
        time.sleep(0.2)
    return [q for q in pids if _alive(q)]


def _cleanup(p, workers):
    """After a failure: no process of the test is left running."""
    for q in [p.pid]+workers:
        if _alive(q):
            os.kill(q, signal.SIGKILL)
    p.wait()


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_interrupted_run_stops_its_workers(tmp_path, sig):
    p, workers = _start(tmp_path)
    try:
        p.send_signal(sig)
        out, _ = p.communicate(timeout=30)
        assert p.returncode != 0
        assert "interrupted: 0 of 4 points computed and saved" in out
        assert not _wait_gone(workers)
    finally:
        _cleanup(p, workers)


def test_killed_parent_leaves_no_workers(tmp_path):
    p, workers = _start(tmp_path)
    try:
        p.kill()
        p.wait(timeout=30)
        assert not _wait_gone(workers)
    finally:
        _cleanup(p, workers)


def test_memory_check(monkeypatch):
    from kpfm_bem import runtime
    monkeypatch.setattr(runtime, "available_memory_bytes", lambda: 16e9)
    runtime.check_memory(10e9, "x")
    with pytest.raises(MemoryError, match=r"need ~43.0 GB, more than 90 % of the 16.0 GB"):
        runtime.check_memory(43e9, "the FFT grids")


def test_induced_kernel_memory_estimate():
    """The estimate of the induced-charge kernels against the measured peaks (10 um cone, 510 panels on the
    widest height, 2 and 8 um charge rasters on a 2 nm grid): 3.2 and 31 GB."""
    from kpfm_bem.methods.second_order_fft import InducedOnGrid
    nt = 510
    for side_nm, measured in ((2000.0, 3.2e9), (8000.0, 31e9)):
        d = 2e-9; Kf, lev, _ = InducedOnGrid.levels_for(d, int(side_nm*1e-9/d))
        assert abs(InducedOnGrid.bytes_needed(nt, 3, Kf, lev)/measured-1) < 0.2


def test_cli_reports_memory_errors(monkeypatch, capsys, tmp_path):
    from kpfm_bem.cli import check, main

    def run(C):
        raise MemoryError("the FFT grids need ~43 GB")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(check, "run", run)
    assert main(["check"]) == 3
    assert "not enough memory: the FFT grids" in capsys.readouterr().err
