"""Tests of runtime and memory recording (resources.py; pipeline's resources.tsv)."""
import os
import signal
import sys
import threading
import time

import numpy as np
import polars as pl
import pytest

from template_mc import pipeline

from template_mc.util import resources
from template_mc.util.resources import Monitor, limited_threads_env, run_command
from template_mc.io.settings import load
from template_mc.util.workers import Workers
import fake

# Memory is held for HOLD_S seconds in the tests below: longer than any gap between two samples (at most the
# interval, 0.05 s here, plus the time one sample takes, even on a busy machine)
HOLD_S = 1.5


def _alive(pid: int) -> bool:
    """Whether a process is running (not gone, not a zombie)."""
    try:
        return open(f"/proc/{pid}/stat").read().split(") ")[1][0] != "Z"
    except OSError:
        return False


def test_monitor_sees_memory_and_cpu() -> None:
    with Monitor(interval=0.05) as m:
        a = np.ones(50_000_000)                      # 400 MB
        s = 0.0
        t = time.time()
        while time.time() - t < HOLD_S:
            s += float(np.sqrt(a[:1_000_000]).sum())
    assert m.result["peak_rss_gb"] > 0.35 and m.result["cpu_s"] > 0.5 and m.result["wall_s"] > 0
    del a


def _spin_and_hold(seconds: float) -> tuple[int, float]:
    """A worker task: holds 0.2 GB and spins on the CPU for `seconds` of CPU time; returns the worker's pid and the
    CPU time the worker process has used so far (its start-up, which imports this test module, included)."""
    a = np.ones(25_000_000)                          # 0.2 GB
    t = time.process_time()
    while time.process_time() - t < seconds:
        a[0] += 1
    return os.getpid(), time.process_time()


def test_monitor_counts_a_worker_pool() -> None:
    """A Monitor around in-process work with a worker pool (template-mC's stages): the workers' CPU time and memory are
    counted. Each of 3 tasks spins for 1 s of CPU while holding 0.2 GB. The pool is started and shut down inside the
    block, so the workers exit before the last sample: their CPU time is counted through the forkserver, which waits
    for them (resources.py, CPU time)."""
    with Monitor(interval=0.05) as m:
        with Workers(3, {}) as pool:
            done = pool.map(_spin_and_hold, [(1.0,)] * 3)
    used: dict[int, float] = {}                      # per worker: its CPU time when its last task ended
    for pid, cpu in done:
        used[pid] = max(used.get(pid, 0.0), cpu)
    workers_cpu = sum(used.values())                 # at least 3 s
    assert workers_cpu - 0.1 < m.result["cpu_s"] < workers_cpu + 1.5, (m.result, used)    # nothing lost or doubled
    assert m.result["peak_rss_gb"] > 0.3, m.result
    assert m.result["processes"] >= 3                # this process, the forkserver and the workers


def test_sampling_reads_only_the_watched_tree(monkeypatch) -> None:
    """A Monitor around in-process work never reads the whole machine's process table (it follows the children
    files), and samples as densely as planned in the first second."""
    if not resources.CHILDREN_FILES:
        pytest.skip("kernel without /proc/<pid>/task/<tid>/children")
    calls = []
    monkeypatch.setattr(resources, "_all_pids", lambda: calls.append(1) or [])
    samples = []
    real = Monitor._sample
    monkeypatch.setattr(Monitor, "_sample", lambda self: samples.append(time.time()) or real(self))
    with Monitor(interval=0.5):
        time.sleep(0.6)
    assert not calls
    assert len(samples) >= 6, samples                # planned: every 20 ms (about 25 samples in 0.6 s)


def test_run_command_measures_the_child(tmp_path) -> None:
    code = f"import numpy as np, time; a = np.ones(40_000_000); time.sleep({HOLD_S}); print(a.sum())"
    r = run_command([sys.executable, "-c", code], tmp_path / "log.txt", interval=0.05)
    assert r["exit_code"] == 0 and r["peak_rss_gb"] > 0.3 and r["processes"] >= 1
    assert "40000000" in (tmp_path / "log.txt").read_text()


def test_shared_pages_are_counted_once(tmp_path) -> None:
    # a process touches 0.5 GB and forks 4 children that only sleep: they share its pages copy-on-write. Summed RSS
    # would report about 2.5 GB; PSS splits the shared pages, so the real use (about 0.5 GB) is reported
    code = ("import numpy as np, os, time\n"
            "a = np.ones(62_500_000)\n"
            "for _ in range(4):\n"
            "    if os.fork() == 0:\n"
            f"        time.sleep({HOLD_S})\n"
            "        os._exit(0)\n"
            f"time.sleep({HOLD_S})\n")
    r = run_command([sys.executable, "-c", code], tmp_path / "log.txt", interval=0.05)
    assert r["exit_code"] == 0 and r["memory_measure"] == "PSS"
    assert 0.4 < r["peak_rss_gb"] < 0.9, r


def test_reparented_processes_are_still_watched(tmp_path) -> None:
    # the command starts a grandchild through a middle process that exits at once (a double fork): the grandchild is
    # reparented to init but stays in the command's session, so its memory is still counted
    code = ("import os, time\n"
            "if os.fork() == 0:\n"
            "    if os.fork() == 0:\n"
            f"        import numpy as np; a = np.ones(40_000_000); time.sleep({HOLD_S}); os._exit(0)\n"
            "    os._exit(0)\n"
            f"time.sleep({HOLD_S + 0.5})\n")
    r = run_command([sys.executable, "-c", code], tmp_path / "log.txt", interval=0.05)
    assert r["exit_code"] == 0 and r["peak_rss_gb"] > 0.3, r


def test_limits_stop_the_command(tmp_path) -> None:
    r = run_command([sys.executable, "-c", "import time; time.sleep(30)"], tmp_path / "t.txt", timeout_s=0.5)
    assert r["stopped"] == "time" and r["wall_s"] < 10
    code = "import numpy as np, time; a = np.ones(125_000_000); time.sleep(30)"           # 1 GB
    r = run_command([sys.executable, "-c", code], tmp_path / "m.txt", memory_limit_gb=0.3)
    assert r["stopped"] == "memory" and r["wall_s"] < 20


def test_processes_left_running_are_killed(tmp_path) -> None:
    pid_file = tmp_path / "pid"
    code = ("import subprocess, sys\n"
            f"p = subprocess.Popen(['sleep', '60'])\nopen({str(pid_file)!r}, 'w').write(str(p.pid))\n")
    r = run_command([sys.executable, "-c", code], tmp_path / "log.txt")
    assert r["exit_code"] == 0 and r["stopped"] is None and r["left_running"] == 1
    pid = int(pid_file.read_text())
    time.sleep(0.2)
    assert not _alive(pid)


def test_interrupted_run_command_kills_the_session(tmp_path) -> None:
    """An exception while run_command waits (here Ctrl-C, a KeyboardInterrupt in this thread) kills the command and
    every process it started before the exception goes on."""
    pid_file = tmp_path / "pid"
    code = ("import subprocess, time\n"
            f"p = subprocess.Popen(['sleep', '60'])\nopen({str(pid_file)!r}, 'w').write(str(p.pid))\n"
            "time.sleep(60)\n")

    def interrupt() -> None:                         # Ctrl-C once the command has started its child
        while not pid_file.exists() or not pid_file.read_text():
            time.sleep(0.02)
        os.kill(os.getpid(), signal.SIGINT)

    threading.Thread(target=interrupt, daemon=True).start()
    with pytest.raises(KeyboardInterrupt):
        run_command([sys.executable, "-c", code], tmp_path / "log.txt")
    time.sleep(0.2)
    assert not _alive(int(pid_file.read_text()))


def test_thread_limits_reach_the_command(tmp_path) -> None:
    """limited_threads_env sets the numerical libraries' thread variables for the command only."""
    code = "import os; print(os.environ['OMP_NUM_THREADS'], os.environ['OPENBLAS_NUM_THREADS'], " \
           "os.environ['MKL_NUM_THREADS'])"
    r = run_command([sys.executable, "-c", code], tmp_path / "log.txt", env=limited_threads_env(3))
    assert r["exit_code"] == 0 and (tmp_path / "log.txt").read_text().split() == ["3", "3", "3"]


def test_run_writes_resources_and_reuses_recorded_costs(tmp_path) -> None:
    s = load(fake.make(tmp_path, n_cells=48))
    pipeline.run(pipeline.Context(s, log=lambda _: None))
    t = pl.read_csv(s.run.runs / s.run.name / "resources.tsv", separator="\t")
    assert set(t["made"]) == {"this run"} and (t["wall_s"] >= 0).all() and t["peak_rss_gb"].is_not_null().all()
    assert t["step"].to_list()[:4] == ["breaks", "calls", "region_counts", "region_embedding"]
    pipeline.run(pipeline.Context(s, log=lambda _: None))                # everything reused: costs as recorded
    t2 = pl.read_csv(s.run.runs / s.run.name / "resources.tsv", separator="\t")
    assert set(t2["made"]) == {"earlier"}
    assert t2["wall_s"].to_list() == t["wall_s"].to_list()
