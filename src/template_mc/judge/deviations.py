"""Label deviations: how far each cell's methylation under each labelled set of regions departs from what its level
predicts. They are per-cell columns that the metric engine compares among neighbours (metrics.builtin, group
"deviations"): do a cell's neighbours share its deviation under each label, and the label it is most hypomethylated
and most hypermethylated under?

    [benchmark] deviations = ["markers.bed", "gene_bodies.bed"]   BED files; the fourth column is the label
                deviations_min_calls = 20                          fewer calls under a label: no value there
                deviation_shuffles = 3                             shuffled copies of each file (0: none)

Shuffled labels. A metric under a label says how much neighbours share the cell's departure there, but some of that
can come from what any set of regions of that kind would show (gene bodies as a whole vary with stage and lineage).
So each file F also gets deviation_shuffles shuffled copies, F__shuffled<k> (k = 1 ...): the same regions with the
label column permuted over them (seed k, the same for every run, so runs and methods share the same copies). A label
keeps its number of regions but gets other regions of the file. The shuffled copies' columns are made like F's (no
"all": it would equal F's), and the metric engine compares F's metrics with theirs (metrics.shuffle_contrasts).

Which bins are under a label. A model bin is under label L of file F when one of the bin's reference CGs lies in a
region of F labelled L (run_reader.py). A bin can be under several labels; F's regions as a whole form one more label,
"all". All of the bin's calls count, including calls at its CGs just outside the region (a bin spans at most
[windows] bp, 200 by default).

For a file F, each label L of F and each scored cell, over the bins under L that the cell covers:
  n     the cell's calls under L
  O     its methylated calls there
  E     the sum over those calls of q_j(c) = sigma(b_j + c), sigma the logistic function, b_j the intercept of bin j in
        the model the cell was scored on (that of the other fold, as for its coefficients; templates.py) and c the
        cell's level. E is what an average cell at this cell's level would give, so a label methylated in every
        cell (e.g. gene bodies) has no deviation
  dev   = (O - E) / n, the effect size: the methylated share above (hyper, > 0) or below (hypo, < 0) what the
        intercepts and the cell's level predict
  z     = (O - E) / sqrt(sum q_j(1 - q_j)) over the calls: the same in binomial standard errors
  nbin  = floor(log2 n): the cell's depth under L
dev, z and nbin are empty when n < deviations_min_calls (z also when the sum under its root is 0).
Per file: top_hypo and top_hyper, the label (not "all") with the lowest and highest z among those with a z. They are
empty when the cell has a z under fewer than 2 labels. z, not dev, chooses them: when no label truly differs, every
label's z is about N(0, 1) whatever its size, so noise does not favour small labels, whereas dev's noise grows as the
calls shrink, so dev would favour them.

Depth. A shallow cell's dev is noisier. If the metrics compared every covered cell, an embedding that grouped cells
by depth would look as if it shared biology (shallow cells near shallow, deep near deep, deep cells' devs close
together). So the built-in metrics' stratum is nbin: a cell's neighbours are its nearest cells covered under L at a
similar depth (cells without a value are in no stratum).

Names. Labels and file names are made safe for column names (safe: any character other than letters, digits, _ - .
becomes _). Two labels of one file that become the same name, two files with the same name and a label named "all"
stop the run (bed.read refuses a file without regions).

Columns:
  dev.<F>.<L>, z.<F>.<L>, n.<F>.<L>, nbin.<F>.<L>   per label, and the same with L = all
  top_hypo.<F>, top_hyper.<F>
Written to <runs>/<name>/deviations/deviations.tsv (id columns, then these), with labels.tsv: per label its regions,
region_cgs (reference CGs in its regions), bins (the bins under it), bin_cgs (the reference CGs of those bins; above
region_cgs by the CGs of the bins that stick out of the regions, below it by CGs the run does not see), cells_covered
(cells with n >= deviations_min_calls) and median_calls (the median of n over the scored cells, cells with no
call under the label included).
"""
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from template_mc.io import bed

from template_mc import run_reader

from template_mc.judge import metrics
from template_mc.util import workers as W
from template_mc.run_reader import ModelBins
from template_mc.util.numerics import ranges, sigmoid
from template_mc.io.settings import Settings

ALL = "all"
CELLS_PER_TASK = 100
CELLS_PER_LOG = 4000


def safe(name: str) -> str:
    """A name usable in a column name and a metric relation."""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(name))


def file_name(path: str | Path) -> str:
    """A BED file's name in the columns: its name as a region file (bed.file_name: without .gz and .bed), made safe."""
    return safe(bed.file_name(path))


def labels_of(path: str | Path, intervals: pl.DataFrame | None = None) -> list[str]:
    """A file's labels (made safe), in order of first appearance; checked (module docstring, Names). intervals: the
    file's intervals when already read (bed.read), else the file is read here."""
    if intervals is None:
        intervals = bed.read(Path(path)).intervals
    raw = intervals["label"].cast(pl.String).unique(maintain_order=True).to_list()
    made = [safe(x) for x in raw]
    clash = sorted({m for m in made if made.count(m) > 1})
    assert not clash, (f"{path}: labels {[x for x in raw if safe(x) in clash]} all become {clash} in column names; "
                       "rename them")
    assert ALL not in made, f"{path}: the label {ALL!r} is reserved (the file's regions as a whole)"
    return made


def declared_labels(files: list[str]) -> dict[str, list[str]]:
    """{file name: its labels} for the [benchmark] deviations files."""
    bed.file_names(files, "[benchmark] deviations")         # stops on two files with the same name
    out = {file_name(f): labels_of(f) for f in files}
    assert len(out) == len(files), "[benchmark] deviations: two files whose names become the same column name"
    taken = [f for f in out if metrics.SHUFFLED in f]
    assert not taken, f"[benchmark] deviations: {taken}: {metrics.SHUFFLED!r} in a file name is kept for shuffled copies"
    return out


@dataclass(frozen=True)
class Source:
    """One set of label columns: a file's name, its intervals (bed.read) and whether it gets an "all" column (not a
    shuffled copy's)."""
    name: str
    intervals: pl.DataFrame
    with_all: bool = True


def shuffled(intervals: pl.DataFrame, k: int) -> pl.DataFrame:
    """The intervals with their label column permuted over them, seed k (module docstring, Shuffled labels)."""
    order = np.random.default_rng(k).permutation(intervals.height)
    return intervals.with_columns(pl.Series("label", intervals["label"].to_numpy()[order], dtype=intervals["label"].dtype))


def sources(files: list[str], shuffles: int = 0) -> list[Source]:
    """Each file, then its shuffled copies F__shuffled1 ... (metrics.shuffled_name)."""
    out = []
    for f in files:
        t = bed.read(Path(f)).intervals
        out.append(Source(file_name(f), t))
        out += [Source(metrics.shuffled_name(file_name(f), k), shuffled(t, k), with_all=False)
                for k in range(1, shuffles + 1)]
    return out


def membership(files: list[str] | list[Source], bins: ModelBins) -> tuple[list[tuple[str, str]], NDArray[np.int64],
                                                                          NDArray[np.int64], pl.DataFrame]:
    """The labels' bins: ((file, label) of each label column, CSR indptr, indices: bin j's label columns are
    indices[indptr[j]:indptr[j + 1]]), and a table of each label's regions, region_cgs, bins and bin_cgs (module
    docstring). Each file's labels come first, then its "all". files: paths, or Sources (sources())."""
    srcs = [x if isinstance(x, Source) else Source(file_name(x), bed.read(Path(x)).intervals) for x in files]
    columns: list[tuple[str, str]] = []
    pair_bin, pair_column = [], []                       # (bin, label column) pairs, repeats allowed
    regions, region_cgs = [], []                         # per label column, file by file
    for src in srcs:
        t = src.intervals
        labels = labels_of(src.name, t)
        first = len(columns)                             # this file's first label column; "all" is first + len(labels)
        columns += [(src.name, lab) for lab in labels] + ([(src.name, ALL)] if src.with_all else [])
        index_of = {lab: k for k, lab in enumerate(labels)}
        label_of_region = np.array([index_of[safe(x)] for x in t["label"].cast(pl.String).to_list()], np.int64)
        region, cg = bins.region_cgs(t)                  # every (region, reference CG in it) pair
        label = label_of_region[region]
        bin_ = bins.cg_bin[cg]
        seen = bin_ >= 0                                 # CGs in the run's bins
        pair_bin.append(bin_[seen])
        pair_column.append(first + label[seen])
        label_cgs = np.unique(np.stack([label, cg], 1).reshape(-1, 2), axis=0)          # each label's CGs once
        regions.append(np.bincount(label_of_region, minlength=len(labels)))
        region_cgs.append(np.bincount(label_cgs[:, 0], minlength=len(labels)))
        if src.with_all:
            pair_bin.append(bin_[seen])
            pair_column.append(np.full(int(seen.sum()), first + len(labels)))
            regions.append(np.array([t.height]))
            region_cgs.append(np.array([len(np.unique(cg))]))
    # each (bin, label column) once, sorted by bin, then as CSR rows
    pairs = np.unique(np.stack([np.concatenate(pair_bin), np.concatenate(pair_column)], 1).reshape(-1, 2), axis=0)
    indptr = np.r_[0, np.cumsum(np.bincount(pairs[:, 0], minlength=len(bins.start)))].astype(np.int64)
    indices = pairs[:, 1].astype(np.int64)
    w = np.bincount(bins.cg_bin[bins.cg_bin >= 0], minlength=len(bins.start))      # each bin's reference CGs
    table = pl.DataFrame({"file": [c[0] for c in columns], "label": [c[1] for c in columns],
                          "regions": np.concatenate(regions), "region_cgs": np.concatenate(region_cgs),
                          "bins": np.bincount(indices, minlength=len(columns)),
                          "bin_cgs": np.bincount(indices, weights=w[pairs[:, 0]], minlength=len(columns)).astype(
                              np.int64)})
    return columns, indptr, indices, table


# ---- per cell (workers) ---------------------------------------------------------------------------------------------
def _cell_sums(a: int, b: int) -> None:
    """Cells rows[a:b]: per label column the sums n, O, E and sum q (1 - q), written into the output file (in a
    worker: workers.STATE holds calls, fold, models, levels, rows, indptr, indices, n_cols and out)."""
    st = W.STATE
    calls, indptr, indices, n_cols = st["calls"], st["indptr"], st["indices"], st["n_cols"]
    for j in range(a, b):
        i = int(st["rows"][j])
        idx, m, n = calls.row(i)
        lo, count = indptr[idx], indptr[idx + 1] - indptr[idx]     # each covered bin's label columns in indices
        if count.sum() == 0:
            continue
        column = indices[ranges(lo, count)]                 # the label column of each (covered bin, label) pair
        pair_bin = np.repeat(np.arange(len(idx)), count)    # and its covered bin
        b_j = np.asarray(st["models"][1 - st["fold"][i]].intercepts[idx], np.float64)
        q = sigmoid(b_j + st["levels"][i])[pair_bin]
        nb, mb = n[pair_bin], m[pair_bin]
        st["out"][j, :, 0] = np.bincount(column, weights=nb, minlength=n_cols)
        st["out"][j, :, 1] = np.bincount(column, weights=mb, minlength=n_cols)
        st["out"][j, :, 2] = np.bincount(column, weights=nb * q, minlength=n_cols)
        st["out"][j, :, 3] = np.bincount(column, weights=nb * q * (1 - q), minlength=n_cols)


def cell_sums(run: run_reader.FinishedRun, rows: NDArray[np.int64], indptr, indices, n_cols: int, out: Path,
              log=print) -> NDArray[np.float64]:
    """Scored cells x label columns x (n, O, E, sum q (1 - q))."""
    sums = np.lib.format.open_memmap(out / "sums.npy", "w+", np.float64, (len(rows), n_cols, 4))
    sums[:] = 0
    sums.flush()
    state = {"calls": run.calls, "fold": run.fold, "models": run.models, "levels": run.levels, "rows": rows,
             "indptr": indptr, "indices": indices, "n_cols": n_cols, "out": W.Writable(str(out / "sums.npy"))}
    t0 = time.time()
    with W.Workers(run.s.run.workers, state) as pool:
        for a in range(0, len(rows), CELLS_PER_LOG):
            b = min(a + CELLS_PER_LOG, len(rows))
            pool.map(_cell_sums, [(x, min(x + CELLS_PER_TASK, b)) for x in range(a, b, CELLS_PER_TASK)])
            log(f"  deviations: {W.progress(b, len(rows), t0)}")
    sums = np.load(out / "sums.npy")
    (out / "sums.npy").unlink()
    return sums


def top_labels(z: NDArray[np.float64], names: list[str]) -> tuple[NDArray, NDArray]:
    """Per cell (row of z: cells x labels), the label with the lowest and with the highest z, None for cells with a z
    under fewer than 2 labels."""
    names_ = np.array(names, dtype=object)
    finite = np.isfinite(z)
    ok = finite.sum(1) >= 2
    lowest = np.argmin(np.where(finite, z, np.inf), 1)
    highest = np.argmax(np.where(finite, z, -np.inf), 1)
    # (the ignores: numpy's stubs refuse None as a value, which at run time makes an object array)
    low = np.where(ok, names_[lowest], None)  # pyright: ignore[reportCallIssue, reportArgumentType]
    high = np.where(ok, names_[highest], None)  # pyright: ignore[reportCallIssue, reportArgumentType]
    return low, high


def run(s: Settings, files: list[str], min_calls: int = 20, log=print, shuffles: int = 0) -> Path:
    """The deviations of a finished run's cells (module docstring), with shuffles shuffled copies of each file;
    returns deviations.tsv."""
    declared_labels(list(files))                         # checks the files and their labels
    run_ = run_reader.load(s, ("calls", "profiles", "model", "coefficients"), "deviations", log)
    out = s.run.runs / s.run.name / "deviations"
    out.mkdir(parents=True, exist_ok=True)
    columns, indptr, indices, labels = membership(sources(list(files), shuffles), run_.bins)
    empty = labels.filter(pl.col("bins") == 0)
    if empty.height:
        shown = ", ".join(f"{f}.{lab}" for f, lab in empty.select("file", "label").rows()[:10])
        log(f"deviations: {empty.height} labels have no bins (no reference CG of their regions in the run's bins; "
            f"check the chromosome names): {shown}")
    rows = np.flatnonzero(run_.scored)
    real = sum(1 for f, lab in columns if metrics.SHUFFLED not in f and lab != ALL)
    log(f"deviations: {len(rows):,} cells, {real} labels in {len(files)} files"
        + (f" and their {shuffles} shuffled copies each" if shuffles else ""))
    sums = cell_sums(run_, rows, indptr, indices, len(columns), out, log)
    n, o, e, v = (sums[:, :, k] for k in range(4))
    covered = n >= min_calls
    with np.errstate(invalid="ignore", divide="ignore"):
        dev = np.where(covered, (o - e) / n, np.nan)
        z = np.where(covered & (v > 0), (o - e) / np.sqrt(v), np.nan)
        nbin = np.where(covered, np.floor(np.log2(np.maximum(n, 1))), np.nan)
    names = [f"{f}.{lab}" for f, lab in columns]
    clash = sorted({x for x in names if names.count(x) > 1})
    assert not clash, (f"deviations: {clash} name two labels (file and label names joined by a dot); rename the files "
                       "or labels so that no file.label pair repeats")
    cols: dict[str, pl.Series] = {}
    for k, (f, lab) in enumerate(columns):
        cols[f"dev.{f}.{lab}"] = pl.Series(dev[:, k]).fill_nan(None)
        cols[f"z.{f}.{lab}"] = pl.Series(z[:, k]).fill_nan(None)
        cols[f"n.{f}.{lab}"] = pl.Series(n[:, k].astype(np.int64))
        cols[f"nbin.{f}.{lab}"] = pl.Series(nbin[:, k]).fill_nan(None).cast(pl.Int64)
    for f in dict.fromkeys(c[0] for c in columns):
        ks = [k for k, (g, lab) in enumerate(columns) if g == f and lab != ALL]
        hypo, hyper = top_labels(z[:, ks], [columns[k][1] for k in ks])
        cols[f"top_hypo.{f}"] = pl.Series(hypo, dtype=pl.String)
        cols[f"top_hyper.{f}"] = pl.Series(hyper, dtype=pl.String)
    table = run_.cells[rows].select(s.data.h5, s.data.dataset).hstack(pl.DataFrame(cols))
    path = out / "deviations.tsv"
    table.write_csv(path, separator="\t", float_precision=6)
    labels.with_columns(cells_covered=pl.Series(covered.sum(0)), median_calls=pl.Series(np.median(n, 0))).write_csv(
        out / "labels.tsv", separator="\t")
    log(f"deviations: wrote {path}")
    return path
