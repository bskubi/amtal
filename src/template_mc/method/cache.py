"""The calls cache (stage calls): every cell's calls, read from the h5 files once and counted per adaptive window, in
the form the later stages read.

The cache holds every cell of the cells table on every chromosome used, whatever part of the genome or share of the
cells a run uses, so runs with other settings never read the h5 files again. Its files:
  bins/indptr.npy, index.npy, m.npy, n.npy   a cells x windows matrix in compressed rows: cell i (row i of the cells
                     table) has calls in the windows index[indptr[i]:indptr[i + 1]] (increasing), with m methylated
                     calls of n calls in each. m and n are uint8 when no window holds more than 255 reference CGs
                     (a cell has at most one call per CG, so no count can exceed it), else wider (count_dtype)
  bins/meta.npz      per window: chrom (its chromosome, an index into chromosomes), start (the position of its first
                     CG) and w (its reference CGs); and chromosomes, the chromosome names in order
  cells.npz          per cell: rows (its h5 rows on the chromosomes used) and matched (those on a reference CG)
  reference_match.tsv   per h5 file: rows, matched and their share. The stage stops with an error if the share over
                     all files is below [data] min_reference_match (a wrong reference genome, or positions counted from
                     1 without [data] position_base = 1)
The windows are the cache's bins (windows.py). The model's bins are the windows themselves, or with [method] bin_bp
coarser bins that pool windows by their start (Calls).

The cells are read a chunk at a time (amethyst.chunk_cells: at least CHUNK cells, more with many workers so that
every worker has jobs), and each chunk's entries are written to a temporary file in parts/ as soon as it is read, so
memory holds one chunk; the parts are joined into the files above at the end. The share of h5 rows on a reference CG
is checked after the first chunk as well as at the end, so a wrong reference stops the stage early.
"""
import shutil
import time
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from template_mc.method import amethyst
from template_mc.method.amethyst import CellCalls
from template_mc.io.reference import PerCG
from template_mc.method.windows import WindowBins
from template_mc.util.workers import Workers, progress

CHUNK = 256              # the fewest cells per part: each part's entries are held in memory once, then written


def count_dtype(window_cgs: NDArray[np.int64]) -> type:
    """The integer type of the cache's m and n: the smallest that holds the most reference CGs of any window
    (window_cgs: each window's), which bounds one cell's calls in one window."""
    largest = int(window_cgs.max(initial=0))
    return next(t for t in (np.uint8, np.uint16, np.uint32) if largest <= np.iinfo(t).max)


def _cell(state: tuple[PerCG, list[str], type], row: int, calls: CellCalls) -> tuple:
    """One cell's entry (in a worker): (the windows it has calls in, m and n in each, its h5 rows, matched rows)."""
    window_of, names, dtype = state
    window = np.empty(len(calls.cg), np.int64)
    for k, c in enumerate(names):
        on = calls.chrom == k
        window[on] = window_of[c][calls.cg[on]]
    covered, which = np.unique(window, return_inverse=True)
    m = np.bincount(which, weights=calls.m, minlength=len(covered))
    n = np.bincount(which, minlength=len(covered))
    assert n.max(initial=0) <= np.iinfo(dtype).max, "more calls of one cell in one window than reference CGs"
    return covered.astype(np.uint32), m.astype(dtype), n.astype(dtype), calls.rows, calls.matched


def build(h5: list[str], datasets: list[str], cgs: PerCG, windows: WindowBins, out: Path, *, min_match: float,
          workers: int, base: int, log=print) -> None:
    """Stage calls into the folder out: every cell's calls (h5: each cell's h5 file; datasets: its dataset in it)
    counted per window. base: 1 if the h5 positions count from 1."""
    names = list(cgs)
    parts = out / "parts"
    parts.mkdir()
    dtype = count_dtype(windows.cgs)
    state = {"fn_state": (windows.of_cg, names, dtype), "cgs": cgs, "base": base}
    with Workers(workers, state) as pool:
        n_parts = _read_parts(pool, h5, datasets, parts, amethyst.chunk_cells(workers, CHUNK), min_match, log)
    _join(out, n_parts, names, windows, h5, min_match, dtype, log)


def _part(parts: Path, k: int) -> Path:
    return parts / f"chunk{k:05d}.npz"


def _read_parts(pool: Workers, h5: list[str], datasets: list[str], parts: Path, chunk: int, min_match: float,
                log) -> int:
    """Reads the cells `chunk` at a time, writing each chunk's entries to a part; returns the number of parts. After
    the first chunk, the share of its h5 rows on a reference CG is checked (check_reference_match)."""
    n_cells, t0 = len(h5), time.time()
    starts = range(0, n_cells, chunk)
    for k, a in enumerate(starts):
        rows = list(range(a, min(a + chunk, n_cells)))
        e = amethyst.map_cells(pool, _cell, rows, h5, datasets)
        np.savez(_part(parts, k), lengths=np.array([len(x[0]) for x in e], np.int64),
                 index=np.concatenate([x[0] for x in e]), m=np.concatenate([x[1] for x in e]),
                 n=np.concatenate([x[2] for x in e]), rows=np.array([x[3] for x in e], np.int64),
                 matched=np.array([x[4] for x in e], np.int64))
        if k == 0:                                     # a wrong reference shows in the first chunk already
            check_reference_match(sum(x[4] for x in e), sum(x[3] for x in e), min_match,
                                  f"the first {len(rows):,} cells")
        log(f"  calls: {progress(rows[-1] + 1, n_cells, t0)}")
    return len(starts)


def check_reference_match(matched: int, rows: int, min_match: float, where: str) -> float:
    """Stops when the share of h5 rows on a reference CG (matched of rows) is below min_match; returns the share."""
    share = matched / max(rows, 1)
    assert share >= min_match, (f"only {share:.1%} of the h5 rows of {where} land on a reference CG (minimum "
                                f"{min_match:.0%}); wrong reference genome, or positions not 0-based?")
    return share


def _join(out: Path, n_parts: int, names: list[str], windows: WindowBins, h5: list[str], min_match: float,
          dtype: type, log) -> None:
    """Joins the parts into the cache's files, checks the share of h5 rows on a reference CG, and removes parts/."""
    parts = [_part(out / "parts", k) for k in range(n_parts)]
    lengths = np.concatenate([np.load(p)["lengths"] for p in parts])
    indptr = np.r_[0, np.cumsum(lengths)].astype(np.int64)
    (out / "bins").mkdir()
    np.save(out / "bins" / "indptr.npy", indptr)
    # the entries go straight into memory-mapped files: the whole matrix need not fit in memory
    arrays = {k: np.lib.format.open_memmap(out / "bins" / f"{k}.npy", "w+", t, (int(indptr[-1]),))
              for k, t in (("index", np.uint32), ("m", dtype), ("n", dtype))}
    rows, matched, at = [], [], 0
    for p in parts:
        z = np.load(p)
        size = len(z["index"])
        for k, array in arrays.items():
            array[at:at + size] = z[k]
        at += size
        rows.append(z["rows"])
        matched.append(z["matched"])
    for array in arrays.values():
        array.flush()
    np.savez(out / "bins" / "meta.npz", chrom=windows.chrom, start=windows.start, w=windows.cgs,
             chromosomes=np.array(names))
    rows, matched = np.concatenate(rows), np.concatenate(matched)
    np.savez(out / "cells.npz", rows=rows, matched=matched)
    # the reference check, per h5 file and over all
    per_file = (pl.DataFrame({"h5": h5, "rows": rows, "matched": matched})
                .group_by("h5", maintain_order=True).sum()
                .with_columns(share=pl.col("matched") / pl.col("rows").clip(lower_bound=1)))
    per_file.write_csv(out / "reference_match.tsv", separator="\t")
    share = check_reference_match(int(matched.sum()), int(rows.sum()), min_match,
                                  f"all cells (per file: {out}/reference_match.tsv)")
    log(f"calls: {len(lengths):,} cells, {indptr[-1]:,} (cell, window) entries, {len(windows.cgs):,} windows; "
        f"{share:.2%} of h5 rows on a reference CG")
    shutil.rmtree(out / "parts")


def entries(folder: Path) -> tuple[NDArray[np.int64], NDArray[np.uint32], NDArray[np.unsignedinteger],
                                   NDArray[np.unsignedinteger]]:
    """A calls cache's compressed rows: (indptr, index, m, n), the last three memory-mapped (see the top)."""
    folder = Path(folder)
    index, m, n = (np.load(folder / "bins" / f"{k}.npy", mmap_mode="r") for k in ("index", "m", "n"))
    return np.load(folder / "bins" / "indptr.npy"), index, m, n


class Calls:
    """Reads a calls cache (memory-mapped) as the model's bins.

    keep: the cache windows the run sees (None: all of them; a run on one half of a partition: pipeline.kept_windows).
    bin_bp: None, the model's bins are the kept windows, one to one; or a number, the model's bins are bin_bp tiles
    and each is the sum of the kept windows that start in it. Model bins are numbered along the chromosomes.
    Attributes: model_bin (each cache window's model bin, -1 not kept), w (each model bin's reference CGs),
    bin_chrom and bin_start (each model bin's chromosome index and start), pooled (the most windows one model bin
    sums), n_cells."""

    def __init__(self, folder: Path, keep: NDArray[np.bool_] | None = None, bin_bp: int | None = None):
        f = Path(folder)
        assert (f / "done").exists(), f"{f}: the calls cache is not built"
        self.folder, self.bin_bp = f, bin_bp
        self.indptr, self.index, self.m, self.n = entries(f)
        meta = np.load(f / "bins" / "meta.npz")
        self.chromosomes = [str(c) for c in meta["chromosomes"]]
        chrom, start, w = meta["chrom"], meta["start"], meta["w"]
        self.keep = np.ones(len(w), bool) if keep is None else np.asarray(keep, bool)
        assert len(self.keep) == len(w), f"{f}: keep has {len(self.keep)} windows, the cache {len(w)}"
        self.n_cells = len(self.indptr) - 1
        if bin_bp is None:
            model_bin = np.arange(int(self.keep.sum()))
            self.bin_chrom, self.bin_start = chrom[self.keep].astype(np.int64), start[self.keep].astype(np.int64)
        else:
            # one key per (chromosome, tile): the chromosome in the high bits, so keys sort along the genome
            key = chrom[self.keep].astype(np.int64) * (1 << 40) + start[self.keep] // bin_bp
            uniq, model_bin = np.unique(key, return_inverse=True)
            self.bin_chrom = (uniq >> 40).astype(np.int64)
            self.bin_start = (uniq & ((1 << 40) - 1)) * bin_bp
        self.model_bin = np.full(len(w), -1, np.int64)
        self.model_bin[self.keep] = model_bin
        self.w = np.bincount(model_bin, weights=w[self.keep]).astype(np.int64)
        self.pooled = int(np.bincount(model_bin).max(initial=1))

    PARTS = ("indptr", "keep", "model_bin", "w", "bin_chrom", "bin_start", "pooled")

    def worker_parts(self) -> tuple:
        """How worker processes get this reader (workers.py): its computed arrays, which they share as files, and a
        function that rebuilds it from them."""
        return Calls._from_parts, {"folder": str(self.folder), "bin_bp": self.bin_bp,
                                   "chromosomes": self.chromosomes, **{k: getattr(self, k) for k in self.PARTS}}

    @classmethod
    def _from_parts(cls, folder: str, bin_bp: int | None, chromosomes: list[str], **parts) -> "Calls":
        self = cls.__new__(cls)
        self.folder, self.bin_bp, self.chromosomes = Path(folder), bin_bp, chromosomes
        for k, v in parts.items():
            setattr(self, k, v)
        _, self.index, self.m, self.n = entries(self.folder)
        self.n_cells = len(self.indptr) - 1
        return self

    def row(self, cell: int) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
        """One cell's (model bins it has calls in, increasing; m and n in each), on the kept windows only."""
        a, b = self.indptr[cell], self.indptr[cell + 1]
        idx = self.model_bin[np.asarray(self.index[a:b], np.int64)]
        on = idx >= 0
        idx, m, n = idx[on], np.asarray(self.m[a:b][on], np.float64), np.asarray(self.n[a:b][on], np.float64)
        if self.pooled > 1:                            # several of the cell's windows can fall in one model bin
            idx, which = np.unique(idx, return_inverse=True)
            m, n = np.bincount(which, weights=m), np.bincount(which, weights=n)
        return idx, m, n
