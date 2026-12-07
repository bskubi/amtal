"""Adaptive windows (stage breaks) and region sets snapped to them (stage region_counts).

The calls cache counts each cell's calls per window. Windows are the bp tiling (default 200 bp) restarted at breaks,
places where methylation changes sharply, so that no window mixes CGs on either side of such a change. Region sets
are then snapped to whole windows, so a region set's counts are sums over cache windows, and a new region-set table
costs no pass over the h5 files. Why windows rather than plain tiles: README, "Adaptive windows".

Terms (the settings are [windows] ones)
  pooled level   per CG, the methylated calls over the calls of up to `cells` train cells (drawn with a fixed seed,
                 so every run of the same cells table has the same windows)
  dense run      the CGs on one side of a gap between adjacent CGs, within dense_bp of the CG next to the gap, if
                 there are at least `dense` of them with at least min_calls pooled calls together
  break          a gap whose two dense runs differ in pooled level by at least `delta`; where breaks are closer than
                 dense_bp (by their midpoints), only the strongest is kept
  window         per chromosome, bp tiles counted from the first CG of each segment between breaks (from the
                 chromosome's first CG, and from the CG after each break): a window never crosses a break and spans
                 less than bp. Windows are numbered along the chromosomes; they are the calls cache's bins. The breaks
                 do not depend on bp, so runs differing only in bp share stage breaks
  region-set order   the region sets are numbered in the order of their first interval in the region-set table
                 sorted by chromosome name (as text, so chr10 comes before chr2) and then by start
                 (reference.labels_of_cgs); names.tsv and the run's region_sets.tsv list them in this order
  snapping       each window goes to the region set holding most of its CGs if region-set CGs are at least half of
                 the window's CGs (ties: the set that comes first in the region-set order), otherwise to none; a
                 region set's snapped CGs are the CGs of its windows
"""
import bisect
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from template_mc.io.reference import PerCG

# ---- breaks and windows (one chromosome) ----------------------------------------------------------------------------
def break_scores(pos: NDArray[np.int64], m: NDArray, n: NDArray, dense: int, dense_bp: int,
                 min_calls: int) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """For each gap between CG i and i + 1: (|left level - right level| where both sides are dense runs, else 0;
    left level; right level). Left: the CGs at or before i within dense_bp of CG i; right: the CGs at or after
    i + 1 within dense_bp of CG i + 1."""
    k = len(pos)
    if k < 2:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    cm, cn = np.r_[0, np.cumsum(m)], np.r_[0, np.cumsum(n)]               # cumulative sums: a run's sum is a difference
    gap = np.arange(k - 1)
    lo = np.searchsorted(pos, pos[gap] - dense_bp, side="right")           # first CG of the left run
    hi = np.searchsorted(pos, pos[gap + 1] + dense_bp, side="left")        # one past the last CG of the right run
    left_cgs, right_cgs = gap + 1 - lo, hi - (gap + 1)
    lm, ln = cm[gap + 1] - cm[lo], cn[gap + 1] - cn[lo]
    rm, rn = cm[hi] - cm[gap + 1], cn[hi] - cn[gap + 1]
    left, right = lm / np.maximum(ln, 1), rm / np.maximum(rn, 1)
    ok = (left_cgs >= dense) & (right_cgs >= dense) & (ln >= min_calls) & (rn >= min_calls)
    return np.where(ok, np.abs(left - right), 0.0), left, right


def pick_breaks(pos: NDArray[np.int64], score: NDArray[np.float64], delta: float, dense_bp: int) -> NDArray[np.int64]:
    """Gaps (i: between CG i and i + 1) with score >= delta, strongest first, none within dense_bp of a stronger one
    (by the gaps' midpoints); sorted."""
    candidates = np.flatnonzero(score >= delta)
    if not len(candidates):
        return candidates.astype(np.int64)
    mid = (pos[candidates] + pos[candidates + 1]) / 2
    taken: list[float] = []                            # the midpoints of the gaps chosen so far, sorted
    chosen = []
    for j in np.argsort(-score[candidates], kind="stable"):
        x = float(mid[j])
        t = bisect.bisect_left(taken, x)
        if (t < len(taken) and taken[t] - x < dense_bp) or (t > 0 and x - taken[t - 1] < dense_bp):
            continue
        taken.insert(t, x)
        chosen.append(candidates[j])
    return np.sort(np.array(chosen, np.int64))


def adaptive_windows(pos: NDArray[np.int64], breaks: NDArray[np.int64], bp: int) -> NDArray[np.int64]:
    """Each CG's window, numbered from 0 along one chromosome (see the top). pos: the chromosome's CG positions;
    breaks: the gaps (i: between CG i and i + 1) that are breaks."""
    if len(pos) == 0:                                  # a chromosome without CGs has no windows
        return np.zeros(0, np.int64)
    segment = np.zeros(len(pos), np.int64)
    segment[breaks + 1] = 1
    segment = np.cumsum(segment)                       # each CG's segment between breaks
    first = np.r_[0, breaks + 1]                       # the first CG of each segment
    tile = (pos - pos[first][segment]) // bp
    # one key per (segment, tile), segment in the high bits: sorted keys follow the CG order
    _, window = np.unique(segment * (1 << 32) + tile, return_inverse=True)
    return window.astype(np.int64)


def find_breaks(cgs: PerCG, m: NDArray[np.int64], n: NDArray[np.int64], delta: float, dense: int, dense_bp: int,
                min_calls: int) -> dict[str, tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]]:
    """{chromosome: (break gaps, left levels, right levels)} from pooled counts (the chromosomes of cgs one after
    another)."""
    out = {}
    at = 0
    for c, pos in cgs.items():
        mc, nc = m[at:at + len(pos)], n[at:at + len(pos)]
        at += len(pos)
        score, left, right = break_scores(pos, mc, nc, dense, dense_bp, min_calls)
        br = pick_breaks(pos, score, delta, dense_bp)
        out[c] = (br, left[br], right[br])
    return out


class WindowBins(NamedTuple):
    """The windows of every chromosome, numbered along the chromosomes in the order of the reference CGs."""
    of_cg: PerCG                 # {chromosome: each CG's window}
    chrom: NDArray[np.int64]     # each window's chromosome, as its index in that order
    start: NDArray[np.int64]     # each window's start: the position of its first CG
    cgs: NDArray[np.int64]       # each window's reference CGs


def window_bins(cgs: PerCG, breaks: dict[str, NDArray[np.int64]], bp: int) -> WindowBins:
    """Every chromosome's windows (adaptive_windows) from its CGs and its breaks."""
    of_cg: PerCG = {}
    chrom, start, size = [], [], []
    first = 0                                          # the number of the chromosome's first window
    for i, (c, pos) in enumerate(cgs.items()):
        window = adaptive_windows(pos, breaks.get(c, np.zeros(0, np.int64)), bp)
        counts = np.bincount(window)
        of_cg[c] = first + window
        chrom.append(np.full(len(counts), i, np.int64))
        start.append(pos[np.cumsum(counts) - counts])  # each window's first CG
        size.append(counts)
        first += len(counts)
    return WindowBins(of_cg, np.concatenate(chrom), np.concatenate(start), np.concatenate(size))


# ---- snapping -------------------------------------------------------------------------------------------------------
def snap_windows(window: NDArray[np.int64], label: NDArray[np.int64], n_windows: int) -> NDArray[np.int64]:
    """Each window's region set (-1 none) from every CG's window and region set (-1 none) (see the top)."""
    size = np.bincount(window, minlength=n_windows)
    in_set = label >= 0
    set_cgs = np.bincount(window[in_set], minlength=n_windows)
    out = np.full(n_windows, -1, np.int64)
    if in_set.any():
        k = int(label.max()) + 1
        # the CGs of each (window, region set) pair
        pairs, count = np.unique(window[in_set] * k + label[in_set], return_counts=True)
        w, lab = pairs // k, pairs % k
        order = np.lexsort((lab, -count, w))           # per window: the most CGs first, then the lower set number
        w, lab = w[order], lab[order]
        first = np.r_[True, w[1:] != w[:-1]]
        out[w[first]] = lab[first]
    out[2 * set_cgs < size] = -1
    return out


def snap(of_cg_window: PerCG, of_cg_label: PerCG, n_windows: int) -> tuple[NDArray[np.int64], dict[str, int]]:
    """(each window's region set, -1 none; counts of region-set CGs kept in their set, moved to another, dropped, and
    of CGs in no region set added to one)."""
    window = np.concatenate([of_cg_window[c] for c in of_cg_window])
    label = np.concatenate([of_cg_label[c] for c in of_cg_window])
    window_set = snap_windows(window, label, n_windows)
    s = window_set[window]
    stats = {"region-set CGs": int((label >= 0).sum()), "kept": int(((label >= 0) & (s == label)).sum()),
             "moved": int(((label >= 0) & (s >= 0) & (s != label)).sum()),
             "dropped": int(((label >= 0) & (s < 0)).sum()), "added": int(((label < 0) & (s >= 0)).sum())}
    return window_set, stats


def count_snapped(indptr: NDArray[np.int64], index: NDArray, m: NDArray, n: NDArray, window_set: NDArray[np.int64],
                  n_sets: int, log=print, chunk: int = 4096) -> tuple[NDArray[np.uint32], NDArray[np.uint32]]:
    """Per cell and region set, the methylated calls and the calls (each cells x region sets, uint32): the sums of the
    cell's cache entries (indptr, index, m, n: cache.entries) over the windows of each set. window_set: each window's
    region set, -1 for none (a window counted in no set). Cells go `chunk` at a time."""
    n_cells = len(indptr) - 1
    out_m, out_n = np.zeros((n_cells, n_sets), np.uint32), np.zeros((n_cells, n_sets), np.uint32)
    for a in range(0, n_cells, chunk):
        b = min(a + chunk, n_cells)
        lo, hi = indptr[a], indptr[b]
        label = window_set[np.asarray(index[lo:hi], np.int64)]
        cell = np.repeat(np.arange(b - a), np.diff(indptr[a:b + 1]))     # each entry's cell within the chunk
        on = label >= 0
        key = cell[on] * n_sets + label[on]                               # each entry's (cell, set) pair
        for out, values in ((out_m, m), (out_n, n)):
            out[a:b] = np.bincount(key, weights=np.asarray(values[lo:hi], np.float64)[on],
                                   minlength=(b - a) * n_sets).reshape(b - a, n_sets).astype(np.uint32)
        if b == n_cells or (a // chunk) % 25 == 0:
            log(f"  region counts: {b:,} of {n_cells:,} cells")
    return out_m, out_n


# ---- the model's bins ------------------------------------------------------------------------------------------------
class ModelBins(NamedTuple):
    """The model's bins, made from the cache's windows (model_bins)."""
    of_window: NDArray[np.int64]     # each window's model bin, -1 for a window not kept
    cgs: NDArray[np.int64]           # each bin's reference CGs (w_j)
    chrom: NDArray[np.int64]         # each bin's chromosome, as its index in the reference's chromosome order
    start: NDArray[np.int64]         # each bin's start
    pooled: int                      # the most windows one bin sums


def model_bins(chrom: NDArray, start: NDArray, cgs: NDArray, keep: NDArray[np.bool_] | None = None,
               bin_bp: int | None = None) -> ModelBins:
    """The model's bins from the windows (each one's chromosome index, start and reference CGs). keep: the windows a
    run sees (None: all; a run on one half of a genome partition keeps that half's). bin_bp None: the bins are the
    kept windows, one to one; a number: the bins are bin_bp tiles, each the sum of the kept windows that start in
    it. Bins are numbered along the chromosomes."""
    keep = np.ones(len(cgs), bool) if keep is None else np.asarray(keep, bool)
    assert len(keep) == len(cgs), f"keep has {len(keep)} windows, there are {len(cgs)}"
    if bin_bp is None:
        of_kept = np.arange(int(keep.sum()))
        bin_chrom, bin_start = chrom[keep].astype(np.int64), start[keep].astype(np.int64)
    else:
        # one key per (chromosome, tile): the chromosome in the high bits, so keys sort along the genome
        key = chrom[keep].astype(np.int64) * (1 << 40) + start[keep] // bin_bp
        uniq, of_kept = np.unique(key, return_inverse=True)
        bin_chrom, bin_start = (uniq >> 40).astype(np.int64), (uniq & ((1 << 40) - 1)) * bin_bp
    of_window = np.full(len(cgs), -1, np.int64)
    of_window[keep] = of_kept
    return ModelBins(of_window, np.bincount(of_kept, weights=cgs[keep]).astype(np.int64), bin_chrom, bin_start,
                     int(np.bincount(of_kept).max(initial=1)))


def sample_rows(rows: NDArray[np.int64], k: int) -> NDArray[np.int64]:
    """Up to k of the rows, drawn with a fixed seed and returned in order: the train cells whose calls are pooled
    for the breaks. The seed is fixed (not [run] seed), so every run of the same cells table has the same windows."""
    return np.sort(np.random.default_rng(0).choice(rows, min(k, len(rows)), replace=False))
