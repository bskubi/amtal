"""Cells' calls from h5 files: per cell a table (its dataset, e.g. amethyst's /CG/<name>/1) with columns chr, pos
(0-based unless [data] position_base = 1), c (methylated reads) and t (unmethylated reads), read by column name.

Amethyst tables carry no strand; the reference CGs decide it. A row at position s is the + strand C of the CG at s,
or the - strand C of the CG at s - 1 (the C of the other strand sits one base later). A row on neither (a SNP in the
cell's genome, another build, 1-based positions) is not a call. A CG's rows on both strands become one binary call:
methylated if every read is, unmethylated if none is; a CG whose reads disagree is dropped. Each cell also reports
its rows and how many landed on a reference CG, so a wrong reference shows (cache.py checks the share).
"""
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import h5py
import numpy as np
from numpy.typing import NDArray

from template_mc.io.reference import PerCG
from template_mc.util.workers import STATE, Workers


@dataclass
class CellCalls:
    """One cell's binary calls on the reference CGs, and its h5 row counts for the reference check."""
    chrom: NDArray[np.int64]     # each call's chromosome, as its index in the reference's chromosome order
    cg: NDArray[np.int64]        # the call's CG: its index among that chromosome's reference CGs
    m: NDArray[np.int64]         # 1 methylated, 0 not
    rows: int                    # the cell's h5 rows on the chromosomes used
    matched: int                 # of them, those on a reference CG


def binary(cg: NDArray[np.int64], m: NDArray[np.int64], n: NDArray[np.int64]
           ) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Reads per row (cg: the row's CG; m methylated reads of n) -> (the CGs with reads that all agree, 1 if
    methylated else 0), in CG order. A CG with no reads (rows of c = t = 0) is not a call."""
    cgs, which = np.unique(cg, return_inverse=True)
    m_cg, n_cg = np.bincount(which, weights=m), np.bincount(which, weights=n)
    agree = (n_cg > 0) & ((m_cg == 0) | (m_cg == n_cg))
    return cgs[agree], (m_cg[agree] > 0).astype(np.int64)


def cell_calls(h5: h5py.File, dataset: str, cgs: PerCG, base: int = 0) -> CellCalls:
    """One cell's binary calls on the reference CGs; base: 1 if the table's positions count from 1."""
    table = h5[dataset]
    assert isinstance(table, h5py.Dataset), f"{h5.filename}: {dataset} is not a table of calls (an h5 dataset)"
    d = table[()]
    chrom, pos = d["chr"].astype("U"), d["pos"].astype(np.int64) - base
    c, t = d["c"].astype(np.int64), d["t"].astype(np.int64)
    parts, rows, matched = [], 0, 0
    for k, (name, ref) in enumerate(cgs.items()):
        at = np.flatnonzero(chrom == name)
        if not len(at):
            continue
        i = np.searchsorted(ref, pos[at], side="right") - 1        # the last CG at or before each row
        ok = (i >= 0) & (pos[at] - ref[np.maximum(i, 0)] <= 1)     # on it (+ strand) or one after (- strand)
        rows += len(at)
        matched += int(ok.sum())
        cg, m = binary(i[ok], c[at][ok], c[at][ok] + t[at][ok])
        parts.append((np.full(len(cg), k, np.int64), cg, m))
    if not parts:
        empty = np.zeros(0, np.int64)
        return CellCalls(empty, empty, empty, rows, matched)
    chrom_index, cg, m = (np.concatenate(p) for p in zip(*parts))
    return CellCalls(chrom_index, cg, m, rows, matched)


JOB_CELLS = 32                      # cells per job: one h5 file's cells are split into jobs of this size, so the
                                    # cells of one big file are spread over every worker
JOBS_PER_WORKER = 4                 # jobs per worker in each chunk of an h5 pass (chunk_cells)


def chunk_cells(workers: int, least: int) -> int:
    """How many cells an h5 pass (cache.py, pooled) reads at a time: at least `least`, and enough for
    JOBS_PER_WORKER jobs of JOB_CELLS cells per worker. A pass waits for the whole chunk before starting the next, and
    a chunk's cells usually come from one or two h5 files (the cells table lists one file's cells together); a chunk
    of `least` cells would then make only a few jobs, and the other workers would wait. Memory holds one chunk's
    results, so it grows with the number of workers."""
    return max(least, JOBS_PER_WORKER * JOB_CELLS * workers)


def run_job(fn: Callable, job: tuple[str, list[tuple[int, str]]]) -> list[tuple[int, Any]]:
    """One job: up to JOB_CELLS cells of one h5 file, each read and passed to fn(STATE["fn_state"], row, calls).
    Runs in a worker (workers.py) whose state holds cgs (the reference CGs), base and fn_state."""
    path, cells = job
    state, cgs, base = STATE["fn_state"], STATE["cgs"], STATE["base"]
    out = []
    with h5py.File(path) as h5:
        for row, dataset in cells:
            out.append((row, fn(state, row, cell_calls(h5, dataset, cgs, base))))
    return out


def map_cells[S, R](pool: Workers, fn: Callable[[S, int, CellCalls], R], rows: Sequence[int], h5: Sequence[str],
                    datasets: Sequence[str]) -> list[R]:
    """fn(state, row, calls) for each of `rows` (rows of the cells table) on the pool's workers, whose state holds
    fn_state, cgs and base (see run_job). Jobs are up to JOB_CELLS cells of one h5 file; results in the order of
    `rows`."""
    files: dict[str, list[tuple[int, str]]] = {}
    for r in rows:
        files.setdefault(h5[r], []).append((int(r), datasets[r]))
    jobs = [(path, cells[a:a + JOB_CELLS]) for path, cells in files.items() for a in range(0, len(cells), JOB_CELLS)]
    result = dict(pair for part in pool.map(run_job, [(fn, j) for j in jobs]) for pair in part)
    return [result[int(r)] for r in rows]


# ---- pooled calls over many cells (stage breaks) ---------------------------------------------------------------------
POOL_CHUNK = 128         # the fewest cells read at a time for the pooled levels (chunk_cells: more with many
#                          workers); memory is about the chunk x calls per cell x 5 bytes


def _cell_cgs(state: NDArray[np.int64], row: int, calls: CellCalls) -> tuple[NDArray[np.int32], NDArray[np.uint8]]:
    """A cell's calls (in a worker) as (CG index among all chromosomes' CGs, methylated), compact: 5 bytes a call.
    state: each chromosome's offset, its first CG's index among all CGs."""
    return (state[calls.chrom] + calls.cg).astype(np.int32), calls.m.astype(np.uint8)


def pooled(cells_rows: NDArray[np.int64], h5: list[str], datasets: list[str], cgs: PerCG, base: int, workers: int,
           log=print) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Methylated calls and calls per CG (the chromosomes of cgs one after another) over the given rows of the cells
    table (h5, datasets: every row's h5 file and dataset)."""
    sizes = np.array([len(p) for p in cgs.values()], np.int64)
    offsets = np.r_[0, np.cumsum(sizes)[:-1]]
    total = int(sizes.sum())
    m, n = np.zeros(total, np.int64), np.zeros(total, np.int64)
    chunk = chunk_cells(workers, POOL_CHUNK)
    with Workers(workers, {"fn_state": offsets, "cgs": cgs, "base": base}) as pool:
        for a in range(0, len(cells_rows), chunk):
            part = map_cells(pool, _cell_cgs, list(cells_rows[a:a + chunk]), h5, datasets)
            idx = np.concatenate([p[0] for p in part])
            methylated = np.concatenate([p[1] for p in part]) > 0
            n += np.bincount(idx, minlength=total)
            m += np.bincount(idx[methylated], minlength=total)
            done = min(a + chunk, len(cells_rows))
            if done == len(cells_rows) or (a // chunk) % 20 == 0:
                log(f"  pooled level: {done:,} of {len(cells_rows):,} cells")
    return m, n
