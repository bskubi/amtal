"""The method's stages, in order: each one declared once, with what it reads and which settings change its output.

Read this file top to bottom for the method as it runs. Every stage is a short function that calls the module doing
the work (method/ for the maths, calls/ for reading the h5 files) and returns its outputs as a Record:

  tree              the feature tree's region sets, from the [tree] sources (only with a [tree] section)
  breaks            pooled levels over sampled train cells, and the breaks of the adaptive windows
  calls             every cell's calls read from its h5 file once, counted per adaptive window: the calls cache
  region_counts     the region sets snapped to the windows; every cell's calls per region set
  region_embedding  region-set values, prepared, and their principal components
  pseudogroups      k-means of the train cells in the region-set embedding
  profiles          per fold, each pseudogroup's train cells' calls summed per bin
  model             the templates learned from the two folds' profiles; their fold agreement
  coefficients      every cell's coefficients on the other fold's templates (cross-fitted)
  embedding         the coefficients prepared: the final embedding
  clusters          k-means of the final embedding

A declaration (store.stage) says, above the function:
  reads      the earlier stages whose Records the function gets, by name
  settings   the settings that change its output. They enter its key and are all the function sees of the settings
             file (as p: p.seed, p.design, ...), so a stage cannot read a setting its key does not hold
  data       the fingerprints of the files and cells-table columns it reads: they enter its key too
  options    settings it needs that do not change its output (a threshold that only stops a wrong run)
A stage function is called as fn(env, p, out, **inputs) (store.Stage). pipeline.py plans the stages' keys and makes
them; run_folder.py writes a run's folder from them.

The calls cache therefore depends only on the cells' h5 files and datasets, the reference, [data] position_base and
the windows: other settings never re-read the h5 files.
"""
import functools
import hashlib
import json
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
from numpy.typing import NDArray

from template_mc.calls import amethyst, cache
from template_mc.io import bed, cells, partition
from template_mc.io.reference import PerCG, labels_of_cgs, load_cgs, read_intervals
from template_mc.io.settings import Settings, Tree
from template_mc.io.store import Record, Stage, Store, file_fingerprint, stage
from template_mc import method
from template_mc.util import workers

STAGES: dict[str, Stage] = {}                                           # filled by the declarations below, in order
SCORED, NO_CALLS, NOT_SAMPLED = "scored", "no calls", "not sampled"     # a cell's status in stage coefficients
BATCH = 256              # stage coefficients: cells per batch, with a progress line after each batch
SPAN = 16                # cells per task within a batch: few enough that tasks spread over the workers, enough that
#                          each task's overhead (sending its results back) is small


# ---- what the stages share -------------------------------------------------------------------------------------------
class Env:
    """What every stage shares, and all a stage function sees besides its own settings (p) and inputs: the cells
    table as cells.read gives it (an Env for the tree alone, read_cells=False, has none), columns of it, the
    reference CGs (read when first used), the number of workers and the log."""

    def __init__(self, settings: Settings, log=print, read_cells: bool = True):
        self._settings = settings
        self.log = log
        self.workers = settings.run.workers
        self._cells = cells.read(settings) if read_cells else None

    @property
    def cells(self) -> pl.DataFrame:
        assert self._cells is not None, "this run reads no cells table (read_cells=False: the tree alone)"
        return self._cells

    @functools.cached_property
    def cgs(self) -> PerCG:
        """The reference CGs on the chromosomes used."""
        return load_cgs(self._settings.data.reference, self._settings.data.chromosomes)

    @functools.cached_property
    def learns(self) -> NDArray[np.bool_]:
        """Which cells are train cells the method learns from."""
        return cells.learns(self.cells)

    @functools.cached_property
    def used(self) -> NDArray[np.bool_]:
        """Which cells are embedded at all (all of them unless a sweep's fraction is below 1)."""
        return cells.used(self.cells)

    @property
    def h5(self) -> list[str]:
        """Each cell's h5 file."""
        return self.cells[self._settings.data.h5].to_list()

    @property
    def datasets(self) -> list[str]:
        """Each cell's dataset in its h5 file."""
        return self.cells[self._settings.data.dataset].to_list()

    @property
    def split(self) -> NDArray:
        """Each cell's split: train, test or holdout."""
        return self.cells[self._settings.design.split].cast(pl.String).to_numpy()

    @property
    def fold(self) -> NDArray[np.int64]:
        """Each cell's fold, 0 or 1."""
        return self.cells[self._settings.design.fold].to_numpy()


class Context(Env):
    """A run as pipeline.py and the tools see it: an Env, with the settings (s) and the store."""

    def __init__(self, settings: Settings, log=print, read_cells: bool = True):
        super().__init__(settings, log, read_cells)
        self.s = settings
        self.store = Store(settings.run.store)


# ---- fingerprints of what the stages read (the data part of their keys) ----------------------------------------------
def _hash(obj) -> str:
    """A short hash of a JSON-able object, for long lists in stage keys."""
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def reference_data(s: Settings) -> dict:
    """The reference CGs: the reference file's fingerprint and the chromosomes used."""
    return {"reference": file_fingerprint(s.data.reference),
            "chromosomes": list(s.data.chromosomes) if s.data.chromosomes else None}


def genome_data(s: Settings) -> dict | None:
    """The part of the genome a run sees: None for the whole genome, else the partition's fingerprint and the half."""
    return None if s.run.partition is None else {"partition": file_fingerprint(s.run.partition), "half": s.run.half}


def h5_data(s: Settings, table: pl.DataFrame) -> dict:
    """The cells' calls: the cells' h5 files and datasets, and those files' paths, sizes and modification times."""
    d = s.data
    return {"cells": cells.fingerprint(table.select(d.h5, d.dataset)),
            "h5_files": _hash([file_fingerprint(Path(f)) for f in sorted(set(table[d.h5]))])}


def design_data(s: Settings, table: pl.DataFrame) -> dict:
    """The design columns of the cells table (cells.design_columns), and which cells are train cells."""
    return {"cells": cells.design_fingerprint(table, s)}


def breaks_sample(s: Settings, table: pl.DataFrame) -> NDArray[np.int64]:
    """The rows of the train cells whose calls are pooled for the breaks (method.windows.sample_rows): up to [windows] cells
    of all train cells, whatever a sweep's fractions, so runs on fractions share the windows and the calls cache."""
    train = np.flatnonzero((table[s.design.split].cast(pl.String) == "train").to_numpy())
    return method.windows.sample_rows(train, s.windows.cells)


# ---- tree ------------------------------------------------------------------------------------------------------------
class TreeTables(Record):
    """Stage tree's tables (tree.py); also in its folder: cg_labels.parquet (every CG's labels and leaf) and
    region_sets.bed (the leaves as the region-set table)."""
    labels: pl.DataFrame
    nodes: pl.DataFrame
    leaves: pl.DataFrame
    composition: pl.DataFrame


def tree_provenance(tree: Tree, reference: Path, key: str | None = None) -> list[str]:
    """The provenance lines of the tree's BED files: the reference, the tree settings and files (and the stage key)."""
    lines = [*([f"stage key: {key}"] if key else []), f"reference: {reference}",
             f"setting order: {list(tree.order)}", f"setting min_cgs: {tree.min_cgs}"]
    lines += [f"setting source {name}: drop_unlabeled {str(source.drop_unlabeled).lower()}"
              for name, source in tree.sources.items()]
    files = {f"source {name}": source.file for name, source in tree.sources.items()}
    return bed.provenance("template-mC, stage tree", inputs=files, extra=lines)


def tree_files(s: Settings) -> dict:
    """The fingerprints of the tree sources' files."""
    assert s.tree is not None
    return {name: file_fingerprint(source.file) for name, source in s.tree.sources.items()}


@stage(STAGES, TreeTables, when=lambda s: s.tree is not None,
       settings=lambda s: {"tree": s.tree, "reference": s.data.reference},
       data=lambda s, table: {"sources": tree_files(s), **reference_data(s)})
def tree(env: Env, p, out: Path) -> TreeTables:
    """The feature tree (tree.py): each node split by the next source's labels; every leaf is a region set. Its key
    never depends on the cells, so template-mc tree and template-mc run share it."""
    intervals = {name: read_intervals(source.file) for name, source in p.tree.sources.items()}
    tables = method.tree.build(env.cgs, p.tree, intervals)
    tables["cg_labels"].write_parquet(out / "cg_labels.parquet")
    key = out.name.removesuffix(".part")                 # the stage is written into <key>.part (store.py)
    bed.write(out / "region_sets.bed", tables["region_sets"], tree_provenance(p.tree, p.reference, key))
    leaves = tables["leaves"]
    env.log(f"tree: {leaves.height:,} leaves (region sets), {int(leaves['cgs'].sum()):,} CGs")
    return TreeTables(labels=tables["labels"], nodes=tables["nodes"], leaves=leaves, composition=tables["composition"])


# ---- breaks ----------------------------------------------------------------------------------------------------------
class Breaks(Record):
    """Stage breaks' outputs."""
    breaks: dict[str, NDArray[np.int64]]     # per chromosome its break gaps: i, between CG i and i + 1
    positions: pl.DataFrame                  # each break's chromosome, position and the levels either side

    def windows(self, cgs: PerCG, bp: int) -> method.windows.WindowBins:
        """The calls cache's windows: bp tiles restarted at the breaks (method.windows.window_bins)."""
        return method.windows.window_bins(cgs, {c: v.astype(np.int64) for c, v in self.breaks.items()}, bp)


@stage(STAGES, Breaks,
       settings=lambda s: {"delta": s.windows.delta, "dense": s.windows.dense, "dense_bp": s.windows.dense_bp,
                           "min_calls": s.windows.min_calls, "cells": s.windows.cells,
                           "position_base": s.data.position_base},
       data=lambda s, table: {**h5_data(s, table[breaks_sample(s, table)]), **reference_data(s)},
       options=lambda s: {"bp": s.windows.bp})
def breaks(env: Env, p, out: Path) -> Breaks:
    """Places where methylation changes sharply (windows.py), from the pooled levels of sampled train cells."""
    sample = method.windows.sample_rows(np.flatnonzero(env.split == "train"), p.cells)
    env.log(f"breaks: pooled levels over {len(sample):,} train cells (one pass over their h5 files)")
    m, n = amethyst.pooled(sample, env.h5, env.datasets, env.cgs, p.position_base, env.workers, env.log)
    found = method.windows.find_breaks(env.cgs, m, n, p.delta, p.dense, p.dense_bp, p.min_calls)
    rows = []
    for c, (gaps, left, right) in found.items():
        pos = env.cgs[c]
        rows.append(pl.DataFrame({"chrom": [c] * len(gaps), "position": (pos[gaps] + pos[gaps + 1]) // 2,
                                  "left_level": left, "right_level": right, "difference": np.abs(left - right)},
                                 schema={"chrom": pl.String, "position": pl.Int64, "left_level": pl.Float64,
                                         "right_level": pl.Float64, "difference": pl.Float64}))
    made = Breaks(breaks={c: v[0] for c, v in found.items()}, positions=pl.concat(rows))
    size = made.windows(env.cgs, p.bp).cgs                 # (the log only: the breaks do not depend on bp)
    plain = sum(len(np.unique(pos // p.bp)) for pos in env.cgs.values())
    env.log(f"breaks: {made.positions.height:,} breaks; with {p.bp} bp tiles {len(size):,} windows "
            f"({plain:,} plain {p.bp} bp tiles hold CGs), median {int(np.median(size))} CGs per window")
    return made


# ---- calls -----------------------------------------------------------------------------------------------------------
class CallsCache(Record):
    """Stage calls' folder: the calls cache (cache.py describes its files; cache.Calls reads it)."""

    def bins(self, partition_file: Path | None = None, half: int | None = None,
             bin_bp: int | None = None) -> cache.Calls:
        """The cache read as a run's model bins: on the run's part of the genome (kept_windows), pooled into bin_bp
        tiles when set."""
        return cache.Calls(self.path, kept_windows(self.path, partition_file, half), bin_bp)


def kept_windows(calls_folder: Path, partition_file: Path | None, half: int | None) -> NDArray[np.bool_] | None:
    """The calls cache's windows a run sees: None for all of them, else whether each window's start lies in the run's
    half of the genome partition."""
    if partition_file is None:
        return None
    meta = np.load(Path(calls_folder) / "bins" / "meta.npz")
    halves = partition.of_bins(partition.read(partition_file), [str(c) for c in meta["chromosomes"]], meta["chrom"],
                               meta["start"])
    keep = halves == half
    assert keep.any(), f"{partition_file}: half {half} holds none of the calls cache's windows"
    return keep


@stage(STAGES, CallsCache, reads=("breaks",),
       settings=lambda s: {"bp": s.windows.bp, "position_base": s.data.position_base},
       data=lambda s, table: {**h5_data(s, table), **reference_data(s)},
       options=lambda s: {"min_reference_match": s.data.min_reference_match})
def calls(env: Env, p, out: Path, *, breaks: Breaks) -> None:
    """Every cell's h5 file read once (amethyst.py), its calls counted per window of the breaks (cache.py)."""
    bins = breaks.windows(env.cgs, p.bp)
    env.log(f"calls: reading {env.cells.height:,} cells' h5 files into {len(bins.cgs):,} adaptive windows")
    cache.build(env.h5, env.datasets, env.cgs, bins, out, min_match=p.min_reference_match, workers=env.workers,
                base=p.position_base, log=env.log)


# ---- region_counts ---------------------------------------------------------------------------------------------------
class RegionCounts(Record):
    """Stage region_counts' outputs; also in its folder: region_sets_snapped.bed (the snapped region sets as runs of
    adjacent CGs in one set) and, for genome blocks, region_sets_blocks.bed."""
    counts_m: NDArray[np.uint32]             # cells x region sets: methylated calls
    counts_n: NDArray[np.uint32]             # cells x region sets: calls
    names: pl.DataFrame                      # region_set: the region sets, in order
    snapped: pl.DataFrame                    # per region set its CGs before and after snapping, and its windows
    snapping: pl.DataFrame                   # the counts of method.windows.snap


@stage(STAGES, RegionCounts, reads=("breaks", "calls", "tree"),
       settings=lambda s: {"region_sets": s.data.region_sets, "bp": s.windows.bp, "partition": s.run.partition,
                           "half": s.run.half,
                           "blocks_bp": s.data.blocks_bp if s.tree is None and s.data.region_sets is None else None},
       data=lambda s, table: {"region_sets": file_fingerprint(s.data.region_sets) if s.data.region_sets else None,
                              "genome": genome_data(s), **reference_data(s)})
def region_counts(env: Env, p, out: Path, *, breaks: Breaks, calls: CallsCache,
                  tree: TreeTables | None = None) -> RegionCounts:
    """The region sets snapped to the cache's windows (windows.py), and every cell's calls per region set summed from
    the calls cache. The region sets are the tree's leaves, [data] region_sets, or with neither, genome blocks. On
    one half of a genome partition, only that half's windows are counted."""
    if tree is not None:
        table, source = tree.path / "region_sets.bed", tree.path.name
    elif p.region_sets is not None:
        table, source = p.region_sets, str(p.region_sets)
    else:
        table, source = out / "region_sets_blocks.bed", f"genome blocks of {p.blocks_bp:,} bp"
        bed.write(table, method.tree.genome_blocks(env.cgs, p.blocks_bp),
                  bed.provenance("template-mC, stage region_counts (default region sets: genome blocks)",
                                 extra=[f"blocks: {p.blocks_bp:,} bp"]))
    intervals = read_intervals(table)
    names, set_of_cg = labels_of_cgs(env.cgs, intervals)
    assert any((x >= 0).any() for x in set_of_cg.values()), (
        f"{table}: no reference CG lies in a region set; its chromosomes are "
        f"{sorted(set(intervals['chrom']))[:5]}, the reference's {list(env.cgs)[:5]}")
    bins = breaks.windows(env.cgs, p.bp)
    meta = np.load(calls.path / "bins" / "meta.npz")
    assert np.array_equal(meta["w"], bins.cgs), f"{calls.path}: the cache's windows differ from the breaks' windows"
    set_of_window, stats = method.windows.snap(bins.of_cg, set_of_cg, len(bins.cgs))
    total = max(stats["region-set CGs"], 1)
    env.log(f"region counts: {len(names):,} region sets snapped to windows: of their CGs {stats['kept'] / total:.1%} "
            f"kept, {stats['moved'] / total:.1%} moved, {stats['dropped'] / total:.1%} dropped; "
            f"{stats['added']:,} CGs added")
    keep = kept_windows(calls.path, p.partition, p.half)
    counted = set_of_window if keep is None else np.where(keep, set_of_window, -1)
    m, n = method.windows.count_snapped(*cache.entries(calls.path), counted, len(names), env.log)
    # what snapping did: each region set's CGs before and after, and the snapped sets as a BED file
    before = np.concatenate([set_of_cg[c] for c in env.cgs])
    after = set_of_window[np.concatenate([bins.of_cg[c] for c in env.cgs])]
    k = len(names)
    snapped = pl.DataFrame({"region_set": names, "cgs": np.bincount(before[before >= 0], minlength=k),
                            "snapped_cgs": np.bincount(after[after >= 0], minlength=k),
                            "windows": np.bincount(set_of_window[set_of_window >= 0], minlength=k)})
    chrom = np.concatenate([np.full(len(pos), c, dtype=object) for c, pos in env.cgs.items()])
    bed.write(out / "region_sets_snapped.bed", bed.cg_runs(chrom, np.concatenate(list(env.cgs.values())), after, names),
              bed.provenance("template-mC, stage region_counts (region sets snapped to adaptive windows)",
                             extra=[f"region sets: {source}", f"breaks: {breaks.path.name}"]))
    return RegionCounts(counts_m=m, counts_n=n, names=pl.DataFrame({"region_set": names}), snapped=snapped,
                        snapping=pl.DataFrame([stats]))


# ---- region_embedding ------------------------------------------------------------------------------------------------
class RegionEmbedding(Record):
    """Stage region_embedding's outputs."""
    coords: NDArray[np.float64]              # cells x components: the region-set embedding
    variance_share: NDArray[np.float64]      # each component's share of the variance
    used: NDArray[np.bool_]                  # which region sets have a train cell's call (the others are dropped)
    intercepts: NDArray[np.float64]          # a_r of the used region sets
    cell_levels: NDArray[np.float64]         # h_i, each cell's region-set level
    effects: pl.DataFrame                    # the correction's effects table


@stage(STAGES, RegionEmbedding, version=3, reads=("region_counts",),
       settings=lambda s: {"design": s.design, "pcs": s.method.region_set_pcs}, data=design_data)
def region_embedding(env: Env, p, out: Path, *, region_counts: RegionCounts) -> RegionEmbedding:
    """Each cell's methylation in every region set relative to its own level, prepared (scaled, the removed factors
    subtracted) and reduced to its leading principal components (embedding.py)."""
    m, n = region_counts.counts_m.astype(np.float32), region_counts.counts_n.astype(np.float32)
    x, seen, a, h = method.embedding.region_set_values(m, n, env.learns)
    del m, n
    x, effects = method.embedding.prepare(x, env.cells, p.design, None, None)
    coords, share = method.embedding.pca(x, p.pcs, env.learns)
    env.log(f"region-set embedding: {int(seen.sum()):,} region sets with calls, {coords.shape[1]} components")
    return RegionEmbedding(coords=coords, variance_share=share, used=seen, intercepts=a, cell_levels=h,
                           effects=effects)


# ---- pseudogroups ----------------------------------------------------------------------------------------------------
class Pseudogroups(Record):
    """Stage pseudogroups' output."""
    pseudogroups: NDArray[np.str_]           # every cell's pseudogroup (c1, c2, ...: largest among train cells first)


@stage(STAGES, Pseudogroups, version=2, reads=("region_embedding",),
       settings=lambda s: {"pseudogroups": s.method.pseudogroups, "seed": s.run.seed})
def pseudogroups(env: Env, p, out: Path, *, region_embedding: RegionEmbedding) -> Pseudogroups:
    """K-means of the region-set embedding, fitted on the train cells and applied to all (method.embedding.kmeans)."""
    return Pseudogroups(pseudogroups=method.embedding.kmeans(region_embedding.coords, p.pseudogroups, p.seed, env.learns))


# ---- profiles --------------------------------------------------------------------------------------------------------
class Profiles(Record):
    """Stage profiles' outputs."""
    fold0_m: NDArray                         # fold 0: pseudogroups x bins, methylated calls (uint16 or uint32)
    fold0_n: NDArray                         #         calls
    fold1_m: NDArray                         # fold 1 likewise
    fold1_n: NDArray
    columns: NDArray[np.str_]                # the tables' rows: the pseudogroups, most train cells first
    folds: NDArray[np.int64]                 # every cell's fold
    w: NDArray[np.int64]                     # each bin's reference CGs
    bins: dict[str, NDArray]                 # chrom, start: each bin's; chromosomes: the chromosome names in order

    def tables(self) -> list[tuple[NDArray, NDArray]]:
        """Per fold (m, n) as the model reads them: bins x pseudogroups (a transposed view, nothing copied)."""
        return [(self.fold0_m.T, self.fold0_n.T), (self.fold1_m.T, self.fold1_n.T)]


@stage(STAGES, Profiles, reads=("pseudogroups", "calls"),
       settings=lambda s: {"bin_bp": s.method.bin_bp, "partition": s.run.partition, "half": s.run.half},
       data=lambda s, table: {"genome": genome_data(s), **design_data(s, table)})
def profiles(env: Env, p, out: Path, *, pseudogroups: Pseudogroups, calls: CallsCache) -> Profiles:
    """Per fold, each pseudogroup's train cells' calls summed per bin (profiles.py): what the templates are learned
    from. The tables are the output files, filled in place by the workers, one pseudogroup's row at a time."""
    counts = calls.bins(p.partition, p.half, p.bin_bp)
    names, row = method.profiles.order(pseudogroups.pseudogroups, env.learns)
    train = [np.flatnonzero(env.learns & (env.fold == f)) for f in (0, 1)]       # each fold's train cells
    dtype = method.profiles.count_type(row, train, int(counts.w.max(initial=0)))
    need = 4 * len(names) * len(counts.w) * np.dtype(dtype).itemsize              # 2 folds x (m, n)
    free = shutil.disk_usage(out).free
    if need > free * 0.95:
        raise RuntimeError(f"profiles need {need / 1e9:.1f} GB of disk space and {out} has {free / 1e9:.1f} GB free "
                           "(fewer pseudogroups, coarser bins or freeing space would help)")
    env.log(f"profiles: {len(names)} pseudogroups x {len(counts.w):,} bins as {np.dtype(dtype).name} "
            f"({need / 1e9:.1f} GB, {free / 1e9:.1f} GB free)")
    fill_profile_tables(env, counts, row, train, len(names), dtype, out)
    return Profiles(columns=np.array(names), folds=env.fold, w=counts.w,
                    bins={"chrom": counts.bin_chrom, "start": counts.bin_start,
                          "chromosomes": np.array(counts.chromosomes)})


# ---- model -----------------------------------------------------------------------------------------------------------
class Templates(Record):
    """Stage model's outputs (method.templates.fit)."""
    agreement_all: NDArray[np.float64]       # every learned direction's fold agreement
    kept: NDArray[np.bool_]                  # which of them are kept: the templates
    variance_share: NDArray[np.float64]      # every learned direction's share of the variance
    pseudogroup_scores: NDArray[np.float64]  # pseudogroups x templates
    fold0_loadings: NDArray[np.float32]      # fold 0: bins x templates
    fold0_intercepts: NDArray[np.float64]    #         each bin's intercept b_j
    fold1_loadings: NDArray[np.float32]      # fold 1 likewise
    fold1_intercepts: NDArray[np.float64]

    @property
    def agreement(self) -> NDArray[np.float64]:
        """The templates' fold agreement."""
        return self.agreement_all[self.kept]

    def models(self, ridge: float) -> list[method.templates.Model]:
        """Both folds' models as cells are scored on them, with the ridge penalty of [method] ridge."""
        return [method.templates.model(self.fold0_loadings, self.fold0_intercepts, ridge),
                method.templates.model(self.fold1_loadings, self.fold1_intercepts, ridge)]


@stage(STAGES, Templates, version=2, reads=("profiles",),
       settings=lambda s: {"agreement_min": s.method.agreement_min, "max_templates": s.method.max_templates})
def model(env: Env, p, out: Path, *, profiles: Profiles) -> Templates:
    """The templates learned from the two folds' profiles, and their fold agreement (templates.py)."""
    made = method.templates.fit(profiles.tables(), profiles.w, p.agreement_min, p.max_templates, env.workers, env.log)
    a = made["agreement_all"]
    env.log(f"model: {int(made['kept'].sum())} of {len(a)} templates kept (agreement >= {p.agreement_min}); the "
            f"last learned had agreement {a[-1]:.3f}")
    return Templates(**made)


# ---- coefficients ----------------------------------------------------------------------------------------------------
class Coefficients(Record):
    """Stage coefficients' outputs, one row per cell."""
    coefficients: NDArray[np.float32]        # cells x templates (NaN for a cell without them)
    levels: NDArray[np.float64]              # each cell's level c_i
    status: NDArray[np.str_]                 # scored, no calls, or not sampled
    calls: NDArray[np.int64]                 # the cell's calls in the model's bins
    covered_bins: NDArray[np.int64]          # the bins it has calls in

    @property
    def scored(self) -> NDArray[np.bool_]:
        return self.status == SCORED


@stage(STAGES, Coefficients, version=3, reads=("model", "profiles", "calls"),
       settings=lambda s: {"ridge": s.method.ridge, "bin_bp": s.method.bin_bp, "partition": s.run.partition,
                           "half": s.run.half},
       data=lambda s, table: {"genome": genome_data(s),
                              "used": cells.fingerprint(table.select(cells.USED)) if cells.USED in table.columns
                              else None})
def coefficients(env: Env, p, out: Path, *, model: Templates, profiles: Profiles, calls: CallsCache) -> Coefficients:
    """Every cell's coefficients on the templates of the fold it is not in (method.templates.score_cell): cross-fitted, so
    no cell is placed by templates it helped to learn."""
    counts = calls.bins(p.partition, p.half, p.bin_bp)
    scored = score_cells(env, counts, model.models(p.ridge), profiles.folds)
    status = np.array([r[2] for r in scored])
    env.log("coefficients: " + ", ".join(f"{s} {c:,}" for s, c in zip(*np.unique(status, return_counts=True))))
    return Coefficients(coefficients=np.array([r[0] for r in scored], np.float32),
                        levels=np.array([r[1] for r in scored]), status=status,
                        calls=np.array([r[3] for r in scored], np.int64),
                        covered_bins=np.array([r[4] for r in scored], np.int64))


# ---- embedding -------------------------------------------------------------------------------------------------------
class Embedding(Record):
    """Stage embedding's outputs."""
    coords: NDArray[np.float64]              # cells x templates: the final embedding (NaN for cells not scored)
    variance_share: NDArray[np.float64]      # each axis's share of the train cells' variance
    effects: pl.DataFrame                    # the correction's effects table


@stage(STAGES, Embedding, version=2, reads=("coefficients", "model"),
       settings=lambda s: {"agreement_power": s.method.agreement_power, "design": s.design}, data=design_data)
def embedding(env: Env, p, out: Path, *, coefficients: Coefficients, model: Templates) -> Embedding:
    """The scored cells' coefficients prepared (method.embedding.prepare): scaled, weighted by their templates' fold
    agreement, the removed factors subtracted."""
    ok = coefficients.scored
    x, effects = method.embedding.prepare(coefficients.coefficients[ok], env.cells.filter(pl.Series(ok)), p.design,
                                   model.agreement, p.agreement_power)
    coords = np.full((len(ok), x.shape[1]), np.nan)
    coords[ok] = x
    var = x[env.learns[ok]].astype(np.float64).var(0)
    return Embedding(coords=coords, variance_share=var / max(var.sum(), 1e-300), effects=effects)


# ---- clusters --------------------------------------------------------------------------------------------------------
class Clusters(Record):
    """Stage clusters' output."""
    clusters: NDArray[np.str_]               # every cell's cluster; "" for a cell without an embedding


@stage(STAGES, Clusters, version=2, reads=("embedding",),
       settings=lambda s: {"clusters": s.outputs.clusters, "seed": s.run.seed})
def clusters(env: Env, p, out: Path, *, embedding: Embedding) -> Clusters:
    """K-means of the final embedding ([outputs] clusters)."""
    coords = embedding.coords
    ok = np.isfinite(coords).all(1)
    groups = np.full(len(ok), "", dtype=object)
    groups[ok] = method.embedding.kmeans(coords[ok], p.clusters, p.seed, env.learns[ok])
    return Clusters(clusters=groups.astype(str))


# ---- going through the cells on the workers (workers.py) -------------------------------------------------------------
def fill_profile_tables(env: Env, counts: cache.Calls, row: NDArray[np.int64], train: list[NDArray[np.int64]],
                        n_rows: int, dtype: type, out: Path) -> None:
    """Stage profiles' tables fold<f>_m.npy and fold<f>_n.npy in out, each row summed by one worker task
    (_sum_pseudogroup) and written in place."""
    tables = []
    for f in (0, 1):
        for what in ("m", "n"):
            np.lib.format.open_memmap(out / f"fold{f}_{what}.npy", "w+", dtype, (n_rows, len(counts.w))).flush()
        tables.append((workers.Writable(str(out / f"fold{f}_m.npy")), workers.Writable(str(out / f"fold{f}_n.npy"))))
    with workers.Workers(env.workers, {"calls": counts, "column": row, "rows": train, "tables": tables}) as pool:
        for f in (0, 1):
            t0 = time.time()
            pool.map(_sum_pseudogroup, [(f, k) for k in range(n_rows)])
            env.log(f"profiles fold {f}: {len(train[f]):,} train cells, {n_rows} pseudogroups "
                    f"({time.time() - t0:.0f} s)")


def _sum_pseudogroup(f: int, k: int) -> None:
    """Fold f's profile of table row k: its train cells' calls summed per bin (profiles.pooled), written as one row
    of the fold's tables (in a worker: workers.STATE holds calls, column, rows and tables)."""
    counts, column = workers.STATE["calls"], workers.STATE["column"]
    rows = workers.STATE["rows"][f]
    m_table, n_table = workers.STATE["tables"][f]
    m_sum, n_sum = method.profiles.pooled((counts.row(int(i)) for i in rows[column[rows] == k]), m_table.shape[1])
    assert n_sum.max(initial=0) <= np.iinfo(n_table.dtype).max, "profile count exceeds its table's integer type"
    m_table[k] = m_sum                                     # exact: no sum exceeds the table's type (n checked above;
    #                                                        m <= n)
    n_table[k] = n_sum


def score_cells(env: Env, counts: cache.Calls, models: list[method.templates.Model], fold: NDArray[np.int64]) -> list[tuple]:
    """Every cell's (coefficients, level, status, calls, covered bins), each on the model of the other fold, a batch
    of cells at a time over the workers."""
    k = models[0].loadings.shape[1]
    state = {"calls": counts, "fold": fold, "models": models, "k": k, "used": env.used}
    out, t0 = [], time.time()
    with workers.Workers(env.workers, state) as pool:
        batch = max(BATCH, SPAN * 4 * env.workers)           # enough spans to keep every worker busy
        for a in range(0, counts.n_cells, batch):
            b = min(a + batch, counts.n_cells)
            for part in pool.map(_score_span, [(x, min(x + SPAN, b)) for x in range(a, b, SPAN)]):
                out += part
            env.log(f"  coefficients: {workers.progress(b, counts.n_cells, t0)}")
    return out


def _score(i: int) -> tuple:
    """Cell i's (coefficients, level, status, calls, covered bins) on the model of the other fold (in a worker:
    workers.STATE holds calls, fold, models, k and used)."""
    counts, fold, models, k = (workers.STATE[x] for x in ("calls", "fold", "models", "k"))
    if not workers.STATE["used"][i]:            # not in the run's sample of cells (the sweep's fractions)
        return np.full(k, np.nan), np.nan, NOT_SAMPLED, 0, 0
    idx, m, n = counts.row(i)
    scored = method.templates.score_cell(models[1 - fold[i]], idx, m, n)
    if scored is None:
        return np.full(k, np.nan), np.nan, NO_CALLS, 0, 0
    z, c = scored
    return z, c, SCORED, int(n.sum()), len(idx)


def _score_span(a: int, b: int) -> list:
    return [_score(i) for i in range(a, b)]


def settings_of(st: Stage, s: Settings) -> SimpleNamespace:
    """A stage's settings and options by name: the p its function is given."""
    return SimpleNamespace(**st.settings(s), **st.options(s))
