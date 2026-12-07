"""Runtime and memory of a block of work: wall time, CPU time and peak memory, over this process and every process
it starts (its worker pools), read with psutil.

    with Monitor() as m:
        ...                     # the work
    m.result   # {"wall_s", "cpu_s", "peak_rss_gb", "memory_measure", "processes"}

Which processes are counted (the "watched" processes): this process and every process below it in the parent tree
(psutil's children(recursive=True)). A process whose parent exits drops out of that tree and is no longer counted.

Memory (peak_rss_gb): at each sample, the memory of every watched process is summed; the peak of that sum is
peak_rss_gb, in GB (1e9 bytes). Each process's memory is its PSS (proportional set size): its private resident pages
plus, for each page it shares with other processes, its share (the page's size divided by how many processes map
it). So a page that 16 workers share is counted once in the sum, not 16 times, which is what the plain resident size
(RSS) would do. PSS also counts the resident pages of files the process has memory-mapped (the calls cache, profile
tables); that memory is page cache the kernel can reclaim, so for stages that map large files the figure is above
the memory the stage strictly needs. Where the PSS cannot be read (not Linux, or a process of another user), that
process's RSS is used instead, and memory_measure says "RSS" (an upper bound when processes share pages); otherwise
it says "PSS". The key keeps the name peak_rss_gb because the resources.tsv files use it. A peak shorter than the gap
between two samples is not seen.

Sampling: the planned wait between samples is 20 ms in the first second, 100 ms until 10 s, then `interval` seconds
(never more than `interval`). A sample takes longer with large processes (the kernel walks their page tables for the
PSS) and on a busy machine (finding the children reads every process's parent), so the wait is raised to 9 times the
time a sample takes (the shortest of the last three samples, so that one slow sample does not set it): the monitor
then uses at most about a tenth of one core.

CPU time (cpu_s): user + system CPU time of every watched process during the block. A process's "total" is its own
CPU time plus that of its children that have exited and been waited for by it (psutil's children_user and
children_system). cpu_s is:
  - for this process: its own CPU time from the clock of the process (less the CPU time of the monitor's sampling
    thread), plus its exited children's from os.times();
  - plus, for every other watched process still running at the last sample: its total at that sample, less its total
    before the block started (0 for a process started during the block);
  - plus, for every watched process that exited: its total at its last sample, when its parent at that sample was
    not a watched process (it was reparented, so no watched process waited for it). A process whose parent is watched
    is not added: its CPU time reaches its parent's total when the parent waits for it.
So worker processes that exit between two samples are still counted, through the process that waits for them (for
template-mC's pools, the forkserver). What a process used after its last sample is lost only when it is waited for by
a process that is not watched (or by a watched process that itself exits before the next sample).

Nested Monitors (a Monitor inside another) each run a sampling thread; the outer one counts the inner one's thread
as CPU time of this process.
"""
import os
import threading
import time

import psutil


def _planned_wait(age: float, interval: float) -> float:
    """The planned wait before the next sample, `age` seconds into the block (module docstring, Sampling)."""
    return min(0.02 if age < 1 else 0.1 if age < 10 else interval, interval)


def _total_cpu(p: psutil.Process) -> float:
    """A process's total CPU seconds: its own and its waited-for children's."""
    t = p.cpu_times()
    return t.user + t.system + t.children_user + t.children_system


class Monitor:
    """Measures a block of work (module docstring). interval: the longest wait between samples, in seconds."""

    def __init__(self, interval: float = 0.5):
        self.interval = interval
        self.result: dict = {}

    def __enter__(self) -> "Monitor":
        self._me = psutil.Process()
        self._stop = threading.Event()
        self._peak, self._only_pss = 0, True
        self._first: dict[int, float] = {}              # pid -> its total CPU before the block (not counted)
        self._last: dict[int, tuple[int, float]] = {}   # pid -> (its parent, its total CPU) at its last sample
        self._alive: set[int] = set()                   # the other watched processes at the latest sample
        self._durations = [0.0]                         # the last few samples' durations, in seconds
        self._sampler_cpu = 0.0                         # CPU seconds the sampling took in this process
        for p in self._others():
            try:
                self._first[p.pid] = _total_cpu(p)
            except psutil.Error:                        # it exited meanwhile
                pass
        self._t0, self._own0 = time.time(), time.process_time()
        self._children0 = sum(os.times()[2:4])          # CPU of this process's exited children so far
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()
        return self

    def _others(self) -> list[psutil.Process]:
        """Every process below this one in the parent tree."""
        try:
            return self._me.children(recursive=True)
        except psutil.Error:
            return []

    def _memory(self, p: psutil.Process) -> int:
        """A process's PSS in bytes; its RSS where the PSS cannot be read; 0 if it has exited."""
        try:
            pss = getattr(p.memory_full_info(), "pss", None)
            if pss is not None:
                return pss
        except psutil.AccessDenied:
            pass
        except psutil.Error:                            # exited (or a zombie)
            return 0
        self._only_pss = False
        try:
            return p.memory_info().rss
        except psutil.Error:
            return 0

    def _sample(self) -> None:
        start = time.time()
        total, alive = self._memory(self._me), set()
        for p in self._others():
            try:
                self._last[p.pid] = (p.ppid(), _total_cpu(p))
            except psutil.Error:                        # exited since it was listed
                continue
            alive.add(p.pid)
            total += self._memory(p)
        self._alive = alive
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

    def _others_cpu(self) -> float:
        """The CPU time of the watched processes other than this one (module docstring, CPU time)."""
        watched = set(self._last) | {self._me.pid}
        return sum(total - self._first.get(pid, 0.0) for pid, (parent, total) in self._last.items()
                   if pid in self._alive or parent not in watched)

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
        t = time.thread_time()
        self._sample()
        self._sampler_cpu += time.thread_time() - t
        own = (time.process_time() - self._own0 - self._sampler_cpu) + (sum(os.times()[2:4]) - self._children0)
        self.result = {"wall_s": round(time.time() - self._t0, 2),
                       "cpu_s": round(max(own, 0.0) + self._others_cpu(), 2),
                       "peak_rss_gb": round(self._peak / 1e9, 3),
                       "memory_measure": "PSS" if self._only_pss else "RSS",
                       "processes": len(self._last) + 1}
