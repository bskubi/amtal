"""Runtime and memory of a block of work: wall time, CPU time and peak memory, over a process and every process it
starts (worker pools, subprocesses), read from /proc (Linux).

    with Monitor() as m:
        ...                     # the work
    m.result   # {"wall_s", "cpu_s", "peak_rss_gb", "memory_measure", "processes"}

    r = run_command(["Rscript", "x.R"], log_path, timeout_s=3600, memory_limit_gb=750,
                    env=limited_threads_env(16))                    # a monitored subprocess

Which processes are counted (the "watched" processes):
  - for run_command, every process in the command's session. The command is started as the leader of a new session,
    and every process it starts stays in that session (unless it calls setsid itself), even when its parent exits
    and it is reparented to init. So shell wrappers and detached R workers are still counted.
  - for a Monitor around in-process work (template-mC's stages), this process and every process below it in the
    parent tree (its worker pools). A process whose parent exits drops out of that tree and is no longer counted.

How the watched processes are found. Each process lists its children in /proc/<pid>/task/<thread>/children (one
file per thread: a child is listed under the thread that started it). A sample starts from the root and follows
these files down, so it reads a few files per watched process, never the whole machine. For run_command this walk
starts from every process of the session already known, and the whole process table (/proc/<pid>/stat of every
process on the machine) is read only now and then (at most once a second, and so that it takes at most a tenth of
the time), to find session processes whose parent exited before they were seen. On a kernel without the children
files, every sample reads the whole process table.

Memory (peak_rss_gb): at each sample, the memory of every watched process is summed; the peak of that sum is
peak_rss_gb, in GB (1e9 bytes). Each process's memory is its PSS (proportional set size, the "Pss:" line of
/proc/<pid>/smaps_rollup): its private resident pages plus, for each page it shares with other processes, its share
(the page's size divided by how many processes map it). So a page that 16 forked workers share is counted once in
the sum, not 16 times, which is what the plain resident size (RSS) would do. PSS also counts the resident pages of
files the process has memory-mapped (the calls cache, profile tables); that memory is page cache the kernel can
reclaim, so for stages that map large files the figure is above the memory the stage strictly needs. Where
smaps_rollup cannot be read (an old kernel, or a process of another user), that process's RSS is used instead, and
memory_measure says "RSS" (an upper bound when processes share pages); otherwise it says "PSS". The key keeps the name
peak_rss_gb because the pipeline's and the harness's resources.tsv files use it: the value is resident memory, shared
pages split. A peak shorter than the gap between two samples is not seen.

Sampling: the planned wait between samples is 20 ms in the first second, 100 ms until 10 s, then `interval` seconds
(never more than `interval`). Reading smaps_rollup takes longer for large processes (the kernel walks their page
tables), so the wait is raised to 9 times the time a sample takes (the shortest of the last three samples, so that
one slow sample does not set it): the monitor then uses at most about a tenth of one core. The wait never exceeds
`interval`, whatever a sample costs.

CPU time (cpu_s): user + system CPU time of every watched process during the block. /proc/<pid>/stat gives each
process's own CPU time (utime + stime) and the CPU time of its children that have exited and been waited for by it
(cutime + cstime, which include those children's own waited-for children). A process's "total" is the sum of the
two. cpu_s is:
  - for this process, when it is the monitored root: its own CPU time from the clock of the process (less the CPU
    time of the monitor's sampling thread), plus its exited children's from os.times();
  - plus, for every other watched process still running at the last sample: its total at that sample, less its total
    before the block started (0 for a process started during the block);
  - plus, for every watched process that exited: its total at its last sample, when its parent at that sample was
    not a watched process (it was reparented to init, so no watched process waited for it). A process whose parent
    is watched is not added: its CPU time reaches its parent's total when the parent waits for it.
So worker processes that exit between two samples are still counted, through the process that waits for them (for
template-mC's pools, the forkserver). What a process used after its last sample is lost only when it is waited for by
a process that is not watched (or by a watched process that itself exits before the next sample).

Nested Monitors (a Monitor inside another) each run a sampling thread; the outer one counts the inner one's thread
as CPU time of this process.

Used by template-mC for each stage (pipeline: <run>/resources.tsv) and by the comparison harness (embedcompare) for
each method step. Without /proc (not Linux) the result has wall time and own CPU time only.
"""
import os
import signal
import subprocess
import threading
import time
from collections.abc import Set
from pathlib import Path
from typing import NamedTuple

from template_mc.util.workers import THREAD_VARIABLES

PAGE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
TICK = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
PROC = Path("/proc")
CHILDREN_FILES = (PROC / str(os.getpid()) / "task" / str(os.getpid()) / "children").exists()
RESCAN_S = 1.0           # session mode: the shortest time between two reads of the whole process table


class ProcStat(NamedTuple):
    """What a sample reads from /proc/<pid>/stat."""
    ppid: int            # the parent's pid
    session: int         # the session id
    own_s: float         # CPU seconds of the process itself (utime + stime)
    reaped_s: float      # CPU seconds of its exited children it has waited for (cutime + cstime)
    rss_bytes: int       # resident memory (RSS)


def _stat(pid: int) -> ProcStat | None:
    """A process's ProcStat from /proc/<pid>/stat, or None if it is gone. The fields after the command name (which
    may contain spaces) are, counting from 0: 1 ppid, 3 session, 11 utime, 12 stime, 13 cutime, 14 cstime (in clock
    ticks), 21 rss (in pages). An exited process that has not yet been waited for (a zombie) still has its CPU
    times."""
    try:
        text = (PROC / str(pid) / "stat").read_text()
        rest = text[text.rindex(")") + 2:].split()
        return ProcStat(int(rest[1]), int(rest[3]), (int(rest[11]) + int(rest[12])) / TICK,
                        (int(rest[13]) + int(rest[14])) / TICK, int(rest[21]) * PAGE)
    except (OSError, ValueError, IndexError):
        return None


def _all_pids() -> list[int]:
    """Every process on the machine."""
    return [int(d.name) for d in PROC.iterdir() if d.name.isdigit()]


def _children(pid: int) -> list[int]:
    """A process's children, from its threads' children files (module docstring); [] if it is gone."""
    out = []
    try:
        for task in (PROC / str(pid) / "task").iterdir():
            try:
                out += [int(c) for c in (task / "children").read_text().split()]
            except OSError:                            # the thread ended meanwhile
                pass
    except OSError:                                    # the process ended meanwhile
        pass
    return out


def _descendants(starts: set[int]) -> set[int]:
    """The given processes and every process below them in the parent tree (through the children files)."""
    out, todo = set(), list(starts)
    while todo:
        p = todo.pop()
        if p not in out:
            out.add(p)
            todo += _children(p)
    return out


def watched(root: int, by_session: bool, known: Set[int] = frozenset(), full_scan: bool = False
            ) -> dict[int, ProcStat]:
    """{pid: ProcStat} of the watched processes (module docstring).

    by_session: every process of root's session (root is the session leader; root itself may be gone). They are
    found below root and below the processes in `known` (found by earlier samples), and, when full_scan, in the
    whole process table. Otherwise: root and every process below it in the parent tree."""
    if not CHILDREN_FILES:                             # no children files: the whole table, every time
        full_scan = True
    if by_session:
        candidates = set(_all_pids()) if full_scan else _descendants({root, *known})
        stats = {pid: _stat(pid) for pid in candidates}
        return {pid: s for pid, s in stats.items() if s is not None and s.session == root}
    if full_scan:                                      # the parent tree from the whole table
        table = {pid: s for pid in _all_pids() if (s := _stat(pid)) is not None}
        below: dict[int, list[int]] = {}
        for pid, s in table.items():
            below.setdefault(s.ppid, []).append(pid)
        tree, todo = set(), [root]
        while todo:
            p = todo.pop()
            if p in table and p not in tree:
                tree.add(p)
                todo += below.get(p, [])
        return {pid: table[pid] for pid in tree}
    stats = {pid: _stat(pid) for pid in _descendants({root})}
    return {pid: s for pid, s in stats.items() if s is not None}


def _pss(pid: int) -> int | None:
    """A process's PSS in bytes (the "Pss:" line of /proc/<pid>/smaps_rollup, in kB); 0 if the process has exited
    meanwhile (its file is gone or empty); None if the file cannot be read for a running process (no permission, or
    a kernel without smaps_rollup), when the caller falls back to RSS."""
    path = PROC / str(pid) / "smaps_rollup"
    try:
        text = path.read_text()
    except PermissionError:
        return None
    except FileNotFoundError:                          # an old kernel, or the process has gone
        return None if (PROC / str(pid)).exists() and not _is_zombie(pid) else 0
    except OSError:                                    # e.g. ESRCH: the process is exiting
        return 0
    for line in text.splitlines():
        if line.startswith("Pss:"):
            return int(line.split()[1]) * 1024
    return 0 if not text.strip() else None


def _is_zombie(pid: int) -> bool:
    """Whether a process has exited and only waits to be reaped (state Z in /proc/<pid>/stat), or is gone."""
    try:
        text = (PROC / str(pid) / "stat").read_text()
        return text[text.rindex(")") + 2] == "Z"
    except (OSError, ValueError, IndexError):
        return True


def _is_session_leader(pid: int) -> bool:
    s = _stat(pid)
    return s is not None and s.session == pid


def _planned_wait(age: float, interval: float) -> float:
    """The planned wait before the next sample, `age` seconds into the block (module docstring, Sampling)."""
    return min(0.02 if age < 1 else 0.1 if age < 10 else interval, interval)


class Monitor:
    """Measures a block of work (module docstring). root: the process to watch (default: this one); interval: the
    longest wait between samples, in seconds."""

    def __init__(self, interval: float = 0.5, root: int | None = None):
        self.interval, self.root = interval, root or os.getpid()
        self.result: dict = {}
        self.current_bytes = 0          # the memory sum at the latest sample (run_command checks it against a limit)

    def __enter__(self) -> "Monitor":
        self._me = os.getpid()
        self._own_root = self.root == self._me          # whether the root is this process
        self._stop = threading.Event()
        self._peak, self._only_pss = 0, True
        self._first: dict[int, float] = {}              # pid -> its total CPU before the block (not counted)
        self._last: dict[int, ProcStat] = {}            # pid -> its stat at its last sample
        self._alive: set[int] = set()                   # the watched processes at the latest sample
        self._durations = [0.0]                         # the last few samples' durations, in seconds
        self._last_scan, self._scan_s = 0.0, 0.0        # session mode: when the whole table was last read, and how long
        self._sampler_cpu = 0.0                          # CPU seconds the sampling took in this process
        self._linux = PROC.exists()
        if self._linux:
            self._by_session = not self._own_root and _is_session_leader(self.root)
            for pid, s in self._watched(full_scan=self._by_session).items():
                self._first[pid] = s.own_s + s.reaped_s
        self._t0, self._own0 = time.time(), time.process_time()
        self._children0 = sum(os.times()[2:4])          # CPU of this process's exited children so far
        if self._linux:
            self._thread = threading.Thread(target=self._sample_loop, daemon=True)
            self._thread.start()
        return self

    def _watched(self, full_scan: bool = False) -> dict[int, ProcStat]:
        """The watched processes now; in session mode the whole table is read when asked, or when RESCAN_S has
        passed and the last full read took at most a tenth of that time."""
        if self._by_session and not full_scan:
            since = time.time() - self._last_scan
            full_scan = since >= max(RESCAN_S, 10 * self._scan_s)
        start = time.time()
        procs = watched(self.root, self._by_session, self._alive, full_scan)
        if full_scan:
            self._last_scan, self._scan_s = time.time(), time.time() - start
        return procs

    def _sample(self) -> None:
        start = time.time()
        procs = self._watched()
        total = 0
        for pid, s in procs.items():
            pss = _pss(pid)
            if pss is None:                           # smaps_rollup unreadable: fall back to this process's RSS
                self._only_pss = False
            total += s.rss_bytes if pss is None else pss
            if pid != self._me:                       # this process's own CPU comes from process_time and os.times
                self._last[pid] = s
        self._alive = set(procs) - {self._me}
        self.current_bytes = total
        self._peak = max(self._peak, total)
        self._durations = [*self._durations[-2:], time.time() - start]

    def _sample_loop(self) -> None:
        try:
            while True:
                planned = _planned_wait(time.time() - self._t0, self.interval)
                wait = min(max(planned, 9 * min(self._durations)), self.interval)
                if self._stop.wait(wait):
                    return
                self._sample()
        finally:
            self._sampler_cpu += time.thread_time()      # this thread's CPU time, from its start

    def _children_cpu(self) -> float:
        """The CPU time of the watched processes other than this one (module docstring, CPU time)."""
        ever = set(self._last) | {self.root}
        out = 0.0
        for pid, s in self._last.items():
            if pid in self._alive or s.ppid not in ever:
                out += s.own_s + s.reaped_s - self._first.get(pid, 0.0)
        return out

    def __exit__(self, *exc) -> None:
        if self._linux:
            self._stop.set()
            self._thread.join()
            t = time.thread_time()
            self._sample()
            self._sampler_cpu += time.thread_time() - t
        own = 0.0
        if self._own_root:
            own = (time.process_time() - self._own0 - self._sampler_cpu) + (sum(os.times()[2:4]) - self._children0)
        children = self._children_cpu() if self._linux else 0.0
        self.result = {"wall_s": round(time.time() - self._t0, 2),
                       "cpu_s": round(max(own, 0.0) + children, 2),
                       "peak_rss_gb": round(self._peak / 1e9, 3) if self._linux else None,
                       "memory_measure": ("PSS" if self._only_pss else "RSS") if self._linux else None,
                       "processes": len(self._last) + (1 if self._own_root else 0)}


def limited_threads_env(threads: int, base: dict | None = None) -> dict[str, str]:
    """An environment for run_command in which numerical libraries use at most `threads` threads: base (default this
    process's environment) with OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS set to `threads`. Without
    them, BLAS and OpenMP (R's irlba, numpy, torch) start one thread per core in every process, whatever the method's
    own thread setting, and wall and CPU times then depend on the machine."""
    return {**(os.environ if base is None else base), **{v: str(threads) for v in THREAD_VARIABLES}}


def _kill_session(session: int) -> int:
    """Kills (SIGKILL) every process of a session; returns how many were still running."""
    pids = [pid for pid in watched(session, by_session=True, full_scan=True)
            if pid != os.getpid() and not _is_zombie(pid)] if PROC.exists() else []
    try:
        os.killpg(session, signal.SIGKILL)            # the session's first process group
    except ProcessLookupError:
        pass
    for pid in pids:                                  # and any process that moved to another group of the session
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    return len(pids)


def run_command(cmd: list[str], log_path: Path | None = None, cwd: Path | None = None, env: dict | None = None,
                interval: float = 0.5, timeout_s: float | None = None,
                memory_limit_gb: float | None = None) -> dict:
    """Runs a command as the leader of a new session, monitoring it and everything it starts (Monitor, by session).
    Its output (stdout and stderr) goes to log_path. env: the command's environment (default: this process's); to
    limit the threads of numerical libraries, pass limited_threads_env(threads).

    Limits: when the command runs longer than timeout_s, or the sampled memory sum goes over memory_limit_gb, every
    process of its session is killed and `stopped` says why ("time" or "memory"; None when it ended by itself).
    When the command exits, processes it started that are still running are killed too (the step is over), and
    `left_running` says how many there were. If this function is interrupted (Ctrl-C, or any other exception while
    it waits), the whole session is killed before the exception goes on, so no step keeps running unwatched.

    Returns the Monitor result plus exit_code, stopped and left_running. CPU time is the larger of the sampled sum and
    the kernel's accounting of the command (wait4: its CPU time including the descendants it waited for). The
    kernel's peak memory of the command is not used: a forked child starts with its parent's high-water mark, which
    survives exec, so it would report the caller's own memory."""
    out = open(log_path, "w") if log_path else subprocess.DEVNULL
    stopped, start = None, time.time()
    try:
        proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, cwd=cwd, env=env,
                                start_new_session=True)
        try:
            with Monitor(interval, root=proc.pid) as m:
                while True:
                    pid, status, usage = os.wait4(proc.pid, os.WNOHANG)
                    if pid:
                        break
                    if stopped is None:
                        if timeout_s is not None and time.time() - start > timeout_s:
                            stopped = "time"
                        elif memory_limit_gb is not None and m.current_bytes > memory_limit_gb * 1e9:
                            stopped = "memory"
                        if stopped:
                            _kill_session(proc.pid)
                    time.sleep(0.02)
                left_running = _kill_session(proc.pid)
        except BaseException:                         # interrupted: nothing of the step may keep running
            _kill_session(proc.pid)
            proc.wait()                               # the killed command, waited for so it is not left a zombie
            raise
        proc.returncode = code = os.waitstatus_to_exitcode(status)
    finally:
        if not isinstance(out, int):                  # a log file was opened (not DEVNULL)
            out.close()
    r = dict(m.result)
    r["cpu_s"] = round(max(r["cpu_s"], usage.ru_utime + usage.ru_stime), 2)
    return {**r, "exit_code": code, "stopped": stopped, "left_running": left_running}
