"""A run: its stages planned from the settings, each made unless the store already holds it, then its run folder.

The stages, in order (STAGES; each one's outputs are in <store>/<stage>/<key>/, store.py):
  tree              the feature tree and its region-set table (tree.py); only with a [tree] section
  breaks            pooled levels over sampled train cells, and the breaks of the adaptive windows (windows.py)
  calls             every cell's calls on every chromosome used, counted per adaptive window: the calls cache
                    (cache.py)
  region_counts     the region sets snapped to the windows, and every cell's calls per region set, summed from the
                    calls cache (windows.py); a run on one half of a partition counts that half's windows only
  region_embedding  region-set values, prepared, and their principal components (embedding.py)
  pseudogroups      k-means of the region-set embedding
  profiles          per fold, each pseudogroup's train cells' calls summed per bin (stored pseudogroups x bins)
  model             the templates: loadings and bin intercepts per fold, fold agreement, pseudogroup scores
                    (templates.py)
  coefficients      every cell's coefficients on the other fold's templates (templates.py)
  embedding         the coefficients prepared: the final embedding (embedding.py)
  clusters          k-means of the final embedding
Each stage is a function run_<stage>(ctx, node, out) that reads the folders of the stages it depends on (ctx.folder)
and writes its outputs into out.

A stage's key (plan) holds exactly what changes its output: its own settings, the keys of the stages it reads, and
fingerprints of the files it reads (the reference, the region-set table or tree sources' files, the h5 files, the columns of
the cells table it uses). The calls cache therefore depends only on the cells' h5 files and datasets, the reference,
[data] position_base and the windows: other settings never re-read the h5 files.

The run folder (<runs>/<name>/): cells.tsv (the cells table with every cell's results), templates.tsv,
region_sets.tsv, run.json (settings, stage keys), summary.txt, resources.tsv, and stages/<stage> links into the store.
"""
import dataclasses
import functools
import hashlib
import json
import shutil
import time
from collections.abc import Callable
from typing import Any
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
import polars as pl

from template_mc.io import bed

from template_mc.method import cache

from template_mc.io import cells

from template_mc.method import embedding

from template_mc.io import partition

from template_mc.method import templates

from template_mc.method import tree

from template_mc.method import windows

from template_mc.util import workers
from template_mc.io.reference import PerCG, chrom_sizes, labels_of_cgs, load_cgs, read_chrom_sizes, read_intervals
from template_mc.util.resources import Monitor
from template_mc.io.settings import Settings
from template_mc.io.store import Node, Store, file_fingerprint

SCORED, NO_CALLS, NOT_SAMPLED = "scored", "no calls", "not sampled"     # a cell's status in stage coefficients
BATCH = 256              # stage coefficients: cells per batch, with a progress line after each batch
SPAN = 16                # cells per task within a batch: few enough that tasks spread over the workers, enough that
#                          each task's overhead (sending its results back) is small


class Context:
    """What the stages share: the settings (s), the log, the store, the cells table as cells.read gives it (cells;
    a context for the tree alone, read_cells=False, has none), which cells the method learns from (learns), and the
    reference CGs (cgs, read when first used)."""

    def __init__(self, settings: Settings, log=print, read_cells: bool = True):
        self.s = settings
        self.log = log
        self.store = Store(settings.run.store)
        self._cells = cells.read(settings) if read_cells else None

    @property
    def cells(self) -> pl.DataFrame:
        assert self._cells is not None, "this context reads no cells table (read_cells=False: the tree alone)"
        return self._cells

    @functools.cached_property
    def learns(self) -> NDArray[np.bool_]:
        return cells.learns(self.cells)

    @functools.cached_property
    def cgs(self) -> PerCG:
        return load_cgs(self.s.data.reference, self.s.data.chromosomes)

    def folder(self, node: Node, name: str) -> Path:
        """The store folder of the stage `name`, one of node's inputs."""
        return self.store.folder(node.inputs[name])


# ---- the plan: every stage's settings and inputs ---------------------------------------------------------------------
def _hash(obj) -> str:
    """A short hash of a JSON-able object, for long lists in stage keys."""
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def h5_fingerprint(paths) -> str:
    """The fingerprint of the h5 files named (each once): their paths, sizes and modification times."""
    return _hash([file_fingerprint(Path(f)) for f in sorted(set(paths))])


def reference_part(s: Settings) -> dict:
    """The reference CGs in stage keys: the reference file's fingerprint and the chromosomes used."""
    return {"reference": file_fingerprint(s.data.reference),
            "chromosomes": list(s.data.chromosomes) if s.data.chromosomes else None}


def genome_part(s: Settings) -> dict | None:
    """The part of the genome a run sees, in stage keys: None for the whole genome, else the partition's fingerprint
    and the half."""
    if s.run.partition is None:
        return None
    return {"partition": file_fingerprint(s.run.partition), "half": s.run.half}


def kept_windows(s: Settings, calls_folder: Path) -> np.ndarray | None:
    """The calls cache's windows a run sees: None for all of them, else whether each window's start lies in the
    run's half of the partition."""
    if s.run.partition is None:
        return None
    meta = np.load(Path(calls_folder) / "bins" / "meta.npz")
    halves = partition.of_bins(partition.read(s.run.partition), [str(c) for c in meta["chromosomes"]],
                               meta["chrom"], meta["start"])
    keep = halves == s.run.half
    assert keep.any(), f"{s.run.partition}: half {s.run.half} holds none of the calls cache's windows"
    return keep


def breaks_sample(s: Settings, table: pl.DataFrame) -> np.ndarray:
    """The rows of the train cells whose calls are pooled for the breaks: up to [windows] cells of them, drawn with a
    fixed seed (not [run] seed: every run of the same cells table has the same windows), in table order. All train
    cells, whatever the sweep's fractions: runs on fractions share the windows and the calls cache."""
    train = np.flatnonzero((table[s.design.split].cast(pl.String) == "train").to_numpy())
    k = min(s.windows.cells, len(train))
    return np.sort(np.random.default_rng(0).choice(train, k, replace=False))


def tree_node(s: Settings) -> Node:
    """The tree stage's node: its key depends on the tree settings, the partition files and the reference CGs, never
    on the cells, so template-mc tree and template-mc run share it."""
    assert s.tree is not None, f"{s.path}: no [tree] section"
    t = s.tree
    sources = {name: {"drop_unlabeled": src.drop_unlabeled, "file": file_fingerprint(src.file)}
               for name, src in t.sources.items()}
    return Node("tree", {"order": list(t.order), "min_cgs": t.min_cgs, "sources": sources, **reference_part(s)})


def plan(s: Settings, table: pl.DataFrame) -> dict[str, Node]:
    """Every stage's node, by stage name, in the order of STAGES. table: the cells table as cells.read gives it.

    Some entries repeat what an input's key already holds (genome and design in profiles; genome and bin_bp in
    coefficients). They are kept on purpose, so that each key lists everything its stage reads."""
    d, method, r, w = s.data, s.method, s.run, s.windows
    genome = genome_part(s)
    design = {"roles": dataclasses.asdict(s.design), "cells": cells.design_fingerprint(table, s)}
    nodes: dict[str, Node] = {}
    if s.tree is not None:
        nodes["tree"] = tree_node(s)
        region_sets, region_input = {}, {"tree": nodes["tree"].key}
    elif d.region_sets is not None:
        region_sets, region_input = {"region_sets": file_fingerprint(d.region_sets)}, {}
    else:                                                # neither: genome blocks (blocks_table)
        region_sets, region_input = {"blocks_bp": d.blocks_bp, **reference_part(s)}, {}
    # the sample's fingerprint covers [windows] cells and the split: they decide which cells are pooled
    sample = table[breaks_sample(s, table)]
    nodes["breaks"] = Node("breaks", {
        "delta": w.delta, "dense": w.dense, "dense_bp": w.dense_bp, "min_calls": w.min_calls,
        "sample": cells.fingerprint(sample.select(d.h5, d.dataset)), "h5_files": h5_fingerprint(sample[d.h5]),
        "position_base": d.position_base, **reference_part(s)})
    nodes["calls"] = Node("calls", {
        "cells": cells.fingerprint(table.select(d.h5, d.dataset)), "h5_files": h5_fingerprint(table[d.h5]),
        "bp": w.bp, "position_base": d.position_base, **reference_part(s)},
        {"breaks": nodes["breaks"].key})
    nodes["region_counts"] = Node("region_counts", {**region_sets, "genome": genome},
                                  {"breaks": nodes["breaks"].key, "calls": nodes["calls"].key, **region_input})
    nodes["region_embedding"] = Node("region_embedding", {"design": design, "pcs": method.region_set_pcs},
                                     {"region_counts": nodes["region_counts"].key})
    nodes["pseudogroups"] = Node("pseudogroups", {"pseudogroups": method.pseudogroups, "seed": r.seed},
                                 {"region_embedding": nodes["region_embedding"].key})
    nodes["profiles"] = Node("profiles", {"bin_bp": method.bin_bp, "genome": genome, "design": design},
                             {"pseudogroups": nodes["pseudogroups"].key, "calls": nodes["calls"].key})
    nodes["model"] = Node("model", {"agreement_min": method.agreement_min, "max_templates": method.max_templates},
                          {"profiles": nodes["profiles"].key})
    used = cells.fingerprint(table.select(cells.USED)) if cells.USED in table.columns else None
    nodes["coefficients"] = Node("coefficients", {"ridge": method.ridge, "bin_bp": method.bin_bp, "genome": genome,
                                                  "used": used},
                                 {"model": nodes["model"].key, "profiles": nodes["profiles"].key,
                                  "calls": nodes["calls"].key})
    nodes["embedding"] = Node("embedding", {"agreement_power": method.agreement_power, "design": design},
                              {"coefficients": nodes["coefficients"].key, "model": nodes["model"].key})
    nodes["clusters"] = Node("clusters", {"clusters": s.outputs.clusters, "seed": r.seed},
                             {"embedding": nodes["embedding"].key})
    return nodes


# ---- the stages ------------------------------------------------------------------------------------------------------
def run_tree(ctx: Context, node: Node, out: Path) -> None:
    """Stage tree (tree.py): its tables, and its leaves as the region-set table region_sets.bed."""
    assert ctx.s.tree is not None
    tables = tree.build(ctx.cgs, ctx.s.tree)
    tables["cg_labels"].write_parquet(out / "cg_labels.parquet")
    for name in ("labels", "nodes", "leaves", "composition"):
        tables[name].write_csv(out / f"{name}.tsv", separator="\t")
    bed.write(out / "region_sets.bed", tables["region_sets"], tree_provenance(ctx.s, node))
    leaves = tables["leaves"]
    ctx.log(f"tree: {leaves.height:,} leaves (region sets), {int(leaves['cgs'].sum()):,} CGs")


def tree_provenance(s: Settings, node: Node) -> list[str]:
    """The provenance lines of the tree's BED files: the stage key, the reference, the tree settings and files."""
    tr = s.tree
    assert tr is not None
    settings = [f"stage key: {node.key}", f"reference: {s.data.reference}",
                f"setting order: {list(tr.order)}", f"setting min_cgs: {tr.min_cgs}"]
    settings += [f"setting source {name}: drop_unlabeled {str(source.drop_unlabeled).lower()}"
                 for name, source in tr.sources.items()]
    files = {f"source {name}": source.file for name, source in tr.sources.items()}
    return bed.provenance("template-mC, stage tree", inputs=files, extra=settings)


def run_breaks(ctx: Context, node: Node, out: Path) -> None:
    """Stage breaks (windows.py): pooled levels over sampled train cells, and the breaks. Writes breaks.npz (per
    chromosome its break gaps: i, between CG i and i + 1) and breaks.tsv (each break's position and levels)."""
    s, d, w = ctx.s, ctx.s.data, ctx.s.windows
    sample = breaks_sample(s, ctx.cells)
    ctx.log(f"breaks: pooled levels over {len(sample):,} train cells (one pass over their h5 files)")
    m, n = windows.pooled(sample, ctx.cells[d.h5].to_list(), ctx.cells[d.dataset].to_list(),
                          ctx.cgs, d.position_base, s.run.workers, ctx.log)
    found = windows.find_breaks(ctx.cgs, m, n, w.delta, w.dense, w.dense_bp, w.min_calls)
    breaks = {c: v[0] for c, v in found.items()}
    # (the ignore: numpy's stubs read the **kwargs of savez as its allow_pickle)
    np.savez(out / "breaks.npz", **breaks)  # pyright: ignore[reportArgumentType]
    rows = []
    for c, (gaps, left, right) in found.items():
        pos = ctx.cgs[c]
        rows.append(pl.DataFrame({"chrom": [c] * len(gaps), "position": (pos[gaps] + pos[gaps + 1]) // 2,
                                  "left_level": left, "right_level": right, "difference": np.abs(left - right)},
                                 schema={"chrom": pl.String, "position": pl.Int64, "left_level": pl.Float64,
                                         "right_level": pl.Float64, "difference": pl.Float64}))
    pl.concat(rows).write_csv(out / "breaks.tsv", separator="\t", float_precision=4)
    size = windows.window_bins(ctx.cgs, breaks, w.bp).cgs
    plain = sum(len(np.unique(p // w.bp)) for p in ctx.cgs.values())
    ctx.log(f"breaks: {sum(len(v) for v in breaks.values()):,} breaks; with {w.bp} bp tiles {len(size):,} windows "
            f"({plain:,} plain {w.bp} bp tiles hold CGs), median {int(np.median(size))} CGs per window")


def load_breaks(folder: Path) -> dict[str, np.ndarray]:
    """Stage breaks' break gaps per chromosome."""
    z = np.load(folder / "breaks.npz")
    return {c: z[c].astype(np.int64) for c in z.files}


def cache_windows(s: Settings, cgs: PerCG, breaks_folder: Path) -> windows.WindowBins:
    """The calls cache's windows: the [windows] bp tiles restarted at stage breaks' breaks (windows.window_bins)."""
    return windows.window_bins(cgs, load_breaks(breaks_folder), s.windows.bp)


def model_calls(s: Settings, calls_folder: Path) -> cache.Calls:
    """The calls cache read as the run's model bins: on the run's part of the genome (kept_windows), pooled into
    [method] bin_bp tiles when set."""
    return cache.Calls(calls_folder, kept_windows(s, calls_folder), s.method.bin_bp)


def run_calls(ctx: Context, node: Node, out: Path) -> None:
    """Stage calls (cache.py): every cell's h5 file read once, its calls counted per window of the breaks."""
    d = ctx.s.data
    bins = cache_windows(ctx.s, ctx.cgs, ctx.folder(node, "breaks"))
    ctx.log(f"calls: reading {ctx.cells.height:,} cells' h5 files into {len(bins.cgs):,} adaptive windows")
    cache.build(ctx.cells[d.h5].to_list(), ctx.cells[d.dataset].to_list(), ctx.cgs, bins, out,
                min_match=d.min_reference_match, workers=ctx.s.run.workers, base=d.position_base, log=ctx.log)


def region_set_table(ctx: Context, node: Node, out: Path) -> Path:
    """The region-set table: the tree's region_sets.bed, [data] region_sets, or with neither, genome blocks written
    into the stage's folder (blocks_table)."""
    if "tree" in node.inputs:
        return ctx.folder(node, "tree") / "region_sets.bed"
    if ctx.s.data.region_sets is not None:
        return ctx.s.data.region_sets
    path = out / "region_sets_blocks.bed"
    bed.write(path, blocks_table(ctx.cgs, ctx.s.data.blocks_bp),
              bed.provenance("template-mC, stage region_counts (default region sets: genome blocks)",
                             extra=[f"blocks: {ctx.s.data.blocks_bp:,} bp"]))
    return path


def blocks_table(cgs: PerCG, bp: int) -> pl.DataFrame:
    """Default region sets: each chromosome cut into blocks of bp from 0 to its last CG, each block a region set named
    <chromosome>:<start in Mb>Mb (in kb below 1 Mb blocks)."""
    unit, scale = ("Mb", 1e6) if bp >= 1_000_000 else ("kb", 1e3)
    rows = []
    for c, pos in cgs.items():
        if len(pos):
            for start in range(0, int(pos[-1]) + 2, bp):
                rows.append((c, start, start + bp, f"{c}:{start / scale:g}{unit}"))
    return pl.DataFrame(rows, schema={"chrom": pl.String, "start": pl.Int64, "end": pl.Int64, "label": pl.String},
                        orient="row")


def run_region_counts(ctx: Context, node: Node, out: Path) -> None:
    """Stage region_counts: the region sets snapped to the cache's windows (windows.py), and per cell and region set
    the methylated calls and calls summed from the calls cache (counts_m.npy, counts_n.npy: cells x region sets;
    names.tsv: the region sets in order). On one half of a partition, only that half's windows are counted."""
    table = region_set_table(ctx, node, out)
    names, of_cg = labels_of_cgs(ctx.cgs, read_intervals(table))
    assert any((x >= 0).any() for x in of_cg.values()), (
        f"{table}: no reference CG lies in a region set; its chromosomes are "
        f"{sorted(set(read_intervals(table)['chrom']))[:5]}, the reference's {list(ctx.cgs)[:5]}")
    bins = cache_windows(ctx.s, ctx.cgs, ctx.folder(node, "breaks"))
    calls_folder = ctx.folder(node, "calls")
    meta = np.load(calls_folder / "bins" / "meta.npz")
    assert np.array_equal(meta["w"], bins.cgs), f"{calls_folder}: the cache's windows differ from the breaks' windows"
    window_set, stats = windows.snap(bins.of_cg, of_cg, len(bins.cgs))
    total = max(stats["region-set CGs"], 1)
    ctx.log(f"region counts: {len(names):,} region sets snapped to windows: of their CGs {stats['kept'] / total:.1%} "
            f"kept, {stats['moved'] / total:.1%} moved, {stats['dropped'] / total:.1%} dropped; "
            f"{stats['added']:,} CGs added")
    keep = kept_windows(ctx.s, calls_folder)
    counted = window_set if keep is None else np.where(keep, window_set, -1)
    m, n = windows.count_snapped(*cache.entries(calls_folder), counted, len(names), ctx.log)
    np.save(out / "counts_m.npy", m)
    np.save(out / "counts_n.npy", n)
    pl.DataFrame({"region_set": names}).write_csv(out / "names.tsv", separator="\t")
    write_snapping_report(ctx, node, out, names, bins.of_cg, of_cg, window_set, stats)


def write_snapping_report(ctx: Context, node: Node, out: Path, names: list[str], of_window: PerCG, of_cg: PerCG,
                          window_set: np.ndarray, stats: dict[str, int]) -> None:
    """What snapping did: snapped.tsv (per region set its CGs before and after, and its windows), snapping.tsv (the
    counts of snap), and region_sets_snapped.bed (the snapped region sets as runs of adjacent CGs in one set)."""
    k = len(names)
    before = np.concatenate([of_cg[c] for c in ctx.cgs])
    after = window_set[np.concatenate([of_window[c] for c in ctx.cgs])]
    pl.DataFrame({"region_set": names,
                  "cgs": np.bincount(before[before >= 0], minlength=k),
                  "snapped_cgs": np.bincount(after[after >= 0], minlength=k),
                  "windows": np.bincount(window_set[window_set >= 0], minlength=k)}).write_csv(
        out / "snapped.tsv", separator="\t")
    pl.DataFrame([stats]).write_csv(out / "snapping.tsv", separator="\t")
    chrom = np.concatenate([np.full(len(p), c, dtype=object) for c, p in ctx.cgs.items()])
    pos = np.concatenate(list(ctx.cgs.values()))
    region_sets = node.inputs.get("tree", ctx.s.data.region_sets or f"genome blocks of {ctx.s.data.blocks_bp:,} bp")
    bed.write(out / "region_sets_snapped.bed", bed.cg_runs(chrom, pos, after, names),
              bed.provenance("template-mC, stage region_counts (region sets snapped to adaptive windows)",
                             extra=[f"region sets: {region_sets}", f"breaks: {node.inputs['breaks']}"]))


def run_region_embedding(ctx: Context, node: Node, out: Path) -> None:
    """Stage region_embedding (embedding.py): region-set values, prepared, and their principal components."""
    folder = ctx.folder(node, "region_counts")
    m, n = (np.load(folder / f"counts_{k}.npy").astype(np.float32) for k in ("m", "n"))
    x, seen, a, h = embedding.region_set_values(m, n, ctx.learns)
    del m, n
    x, effects = embedding.prepare(x, ctx.cells, ctx.s.design, None, None)
    coords, share = embedding.pca(x, ctx.s.method.region_set_pcs, ctx.learns)
    np.save(out / "coords.npy", coords)
    np.save(out / "variance_share.npy", share)
    np.save(out / "used.npy", seen)
    np.save(out / "intercepts.npy", a)
    np.save(out / "cell_levels.npy", h)                 # h_i, the region-set level (embedding.py)
    effects.write_csv(out / "effects.tsv", separator="\t")
    ctx.log(f"region-set embedding: {int(seen.sum()):,} region sets with calls, {coords.shape[1]} components")


def run_pseudogroups(ctx: Context, node: Node, out: Path) -> None:
    """Stage pseudogroups: k-means of the region-set embedding (fitted on the train cells, applied to all)."""
    coords = np.load(ctx.folder(node, "region_embedding") / "coords.npy")
    groups = embedding.kmeans(coords, ctx.s.method.pseudogroups, ctx.s.run.seed, ctx.learns)
    np.save(out / "pseudogroups.npy", groups)


def _sum_pseudogroup(f: int, k: int) -> None:
    """Fold f's profile of pseudogroup column k: its train cells' calls summed per bin in memory, then written as one
    row of the fold's tables (in a worker: workers.STATE holds calls, column, rows and tables)."""
    calls, column = workers.STATE["calls"], workers.STATE["column"]
    rows = workers.STATE["rows"][f]
    m_table, n_table = workers.STATE["tables"][f]
    m_sum = np.zeros(m_table.shape[1], np.uint32)
    n_sum = np.zeros(m_table.shape[1], np.uint32)
    for i in rows[column[rows] == k]:
        idx, m, n = calls.row(int(i))                      # a cell's bins are distinct, so += adds each once
        m_sum[idx] += m.astype(np.uint32)
        n_sum[idx] += n.astype(np.uint32)
    assert n_sum.max(initial=0) <= np.iinfo(n_table.dtype).max, "profile count exceeds its table's integer type"
    m_table[k] = m_sum                                     # exact: no sum exceeds the table's type (n checked above;
    #                                                        m <= n)
    n_table[k] = n_sum


def _profile_dtype(calls: cache.Calls, column: np.ndarray, rows: list[np.ndarray]) -> type:
    """The integer type of the profile tables: 2 bytes when no count can exceed 65,535, else 4, so counts are exact.
    A pseudogroup's count in a bin is at most its train cells in the fold times the most calls one cell can have in
    one bin, which is the most reference CGs of any bin (a cell has at most one call per CG). Both are known without
    reading the calls."""
    largest = max(int(np.bincount(column[r][column[r] >= 0], minlength=1).max()) for r in rows)
    per_cell = int(calls.w.max(initial=0))
    return np.uint16 if largest * per_cell <= np.iinfo(np.uint16).max else np.uint32


def run_profiles(ctx: Context, node: Node, out: Path) -> None:
    """Stage profiles: per fold, each pseudogroup's train cells' calls summed per bin (fold<f>_m.npy, fold<f>_n.npy:
    pseudogroups x bins; columns.npy: the pseudogroups in that order, largest first), and the bins (w.npy: reference
    CGs per bin; bins.npz: each bin's chromosome and start) and every cell's fold (folds.npy)."""
    s = ctx.s
    calls_folder = ctx.folder(node, "calls")
    calls = model_calls(s, calls_folder)
    groups = np.load(ctx.folder(node, "pseudogroups") / "pseudogroups.npy")
    fold = ctx.cells[s.design.fold].to_numpy()
    sizes = (pl.DataFrame({"g": groups[ctx.learns]}).group_by("g").len()
             .sort(["len", "g"], descending=[True, False]))
    names = sizes["g"].to_list()                          # the table rows: the pseudogroups, most train cells first
    index = {g: i for i, g in enumerate(names)}
    # each cell's table row: its pseudogroup's place in names; -1 for a pseudogroup without train cells
    column = np.array([index.get(g, -1) for g in groups])
    rows = [np.flatnonzero(ctx.learns & (fold == f)) for f in (0, 1)]   # each fold's train cells
    dtype = _profile_dtype(calls, column, rows)
    need = 4 * len(names) * len(calls.w) * np.dtype(dtype).itemsize   # 2 folds x (m, n)
    free = shutil.disk_usage(out).free
    if need > free * 0.95:
        raise RuntimeError(f"profiles need {need / 1e9:.1f} GB of disk space and {out} has {free / 1e9:.1f} GB free "
                           "(fewer pseudogroups, coarser bins or freeing space would help)")
    ctx.log(f"profiles: {len(names)} pseudogroups x {len(calls.w):,} bins as {np.dtype(dtype).name} "
            f"({need / 1e9:.1f} GB, {free / 1e9:.1f} GB free)")
    # the tables are the output files, written by the workers: each sums one pseudogroup in memory and writes it as
    # one contiguous row
    tables = []
    for f in (0, 1):
        for what in ("m", "n"):
            np.lib.format.open_memmap(out / f"fold{f}_{what}.npy", "w+", dtype, (len(names), len(calls.w))).flush()
        tables.append((workers.Writable(str(out / f"fold{f}_m.npy")), workers.Writable(str(out / f"fold{f}_n.npy"))))
    with workers.Workers(s.run.workers, {"calls": calls, "column": column, "rows": rows, "tables": tables}) as pool:
        for f in (0, 1):
            t0 = time.time()
            pool.map(_sum_pseudogroup, [(f, k) for k in range(len(names))])
            ctx.log(f"profiles fold {f}: {len(rows[f]):,} train cells, {len(names)} pseudogroups "
                    f"({time.time() - t0:.0f} s)")
    np.save(out / "folds.npy", fold)
    np.save(out / "columns.npy", np.array(names))
    np.save(out / "w.npy", calls.w)
    np.savez(out / "bins.npz", chrom=calls.bin_chrom, start=calls.bin_start, chromosomes=np.array(calls.chromosomes))


def run_model(ctx: Context, node: Node, out: Path) -> None:
    """Stage model (templates.py): the templates learned from the two folds' profiles."""
    pb = ctx.folder(node, "profiles")
    # stored pseudogroups x bins; the model reads bins x pseudogroups (a transposed view, nothing copied)
    profiles = [(np.load(pb / f"fold{f}_m.npy", mmap_mode="r").T, np.load(pb / f"fold{f}_n.npy", mmap_mode="r").T)
                for f in (0, 1)]
    result = templates.fit(profiles, np.load(pb / "w.npy"), ctx.s.method.agreement_min, ctx.s.method.max_templates,
                          ctx.s.run.workers, ctx.log)
    for name, arr in result.items():
        np.save(out / f"{name}.npy", arr)
    a = result["agreement_all"]
    ctx.log(f"model: {int(result['kept'].sum())} of {len(a)} templates kept (agreement >= "
            f"{ctx.s.method.agreement_min}); the last learned had agreement {a[-1]:.3f}")


def _coef(i: int) -> tuple:
    """Cell i's (coefficients, level, status, calls, covered bins) on the model of the other fold (in a worker:
    workers.STATE holds calls, fold, models, k and used)."""
    calls, fold, models, k = (workers.STATE[x] for x in ("calls", "fold", "models", "k"))
    if not workers.STATE["used"][i]:            # not in the run's sample of cells (the sweep's fractions)
        return np.full(k, np.nan), np.nan, NOT_SAMPLED, 0, 0
    idx, m, n = calls.row(i)
    scored = templates.score_cell(models[1 - fold[i]], idx, m, n)
    if scored is None:
        return np.full(k, np.nan), np.nan, NO_CALLS, 0, 0
    z, c = scored
    return z, c, SCORED, int(n.sum()), len(idx)


def _coef_span(a: int, b: int) -> list:
    return [_coef(i) for i in range(a, b)]


def run_coefficients(ctx: Context, node: Node, out: Path) -> None:
    """Stage coefficients (templates.py): every cell's coefficients on the other fold's templates, its level, status
    (scored, no calls, not sampled), calls and covered bins."""
    md, pb = ctx.folder(node, "model"), ctx.folder(node, "profiles")
    fold = np.load(pb / "folds.npy")
    models = templates.load_models(md, ctx.s.method.ridge)
    calls_folder = ctx.folder(node, "calls")
    calls = model_calls(ctx.s, calls_folder)
    k = models[0].loadings.shape[1]
    res, t0 = [], time.time()
    state = {"calls": calls, "fold": fold, "models": models, "k": k,
             "used": cells.used(ctx.cells)}
    with workers.Workers(ctx.s.run.workers, state) as pool:
        batch = max(BATCH, SPAN * 4 * ctx.s.run.workers)     # enough spans to keep every worker busy
        for a in range(0, calls.n_cells, batch):
            b = min(a + batch, calls.n_cells)
            for part in pool.map(_coef_span, [(x, min(x + SPAN, b)) for x in range(a, b, SPAN)]):
                res += part
            ctx.log(f"  coefficients: {workers.progress(b, calls.n_cells, t0)}")
    status = np.array([r[2] for r in res])
    np.save(out / "coefficients.npy", np.array([r[0] for r in res], np.float32))
    np.save(out / "levels.npy", np.array([r[1] for r in res]))
    np.save(out / "status.npy", status)
    np.save(out / "calls.npy", np.array([r[3] for r in res], np.int64))
    np.save(out / "covered_bins.npy", np.array([r[4] for r in res], np.int64))
    ctx.log("coefficients: " + ", ".join(f"{s} {c:,}" for s, c in zip(*np.unique(status, return_counts=True))))


def run_embedding(ctx: Context, node: Node, out: Path) -> None:
    """Stage embedding (embedding.py): the scored cells' coefficients prepared; NaN for the other cells."""
    co, md = ctx.folder(node, "coefficients"), ctx.folder(node, "model")
    coef = np.load(co / "coefficients.npy")
    ok = np.load(co / "status.npy") == SCORED
    agreement = np.load(md / "agreement_all.npy")[np.load(md / "kept.npy")]
    x, effects = embedding.prepare(coef[ok], ctx.cells.filter(pl.Series(ok)), ctx.s.design, agreement,
                                   ctx.s.method.agreement_power)
    coords = np.full((len(ok), x.shape[1]), np.nan)
    coords[ok] = x
    var = x[ctx.learns[ok]].astype(np.float64).var(0)
    np.save(out / "coords.npy", coords)
    np.save(out / "variance_share.npy", var / max(var.sum(), 1e-300))
    effects.write_csv(out / "effects.tsv", separator="\t")


def run_clusters(ctx: Context, node: Node, out: Path) -> None:
    """Stage clusters: k-means of the final embedding; "" for cells without an embedding."""
    coords = np.load(ctx.folder(node, "embedding") / "coords.npy")
    ok = np.isfinite(coords).all(1)
    groups = np.full(len(ok), "", dtype=object)
    groups[ok] = embedding.kmeans(coords[ok], ctx.s.outputs.clusters, ctx.s.run.seed, ctx.learns[ok])
    np.save(out / "clusters.npy", groups.astype(str))


STAGES: dict[str, Callable[[Context, Node, Path], None]] = {
    "tree": run_tree, "breaks": run_breaks, "calls": run_calls, "region_counts": run_region_counts,
    "region_embedding": run_region_embedding, "pseudogroups": run_pseudogroups, "profiles": run_profiles,
    "model": run_model, "coefficients": run_coefficients, "embedding": run_embedding, "clusters": run_clusters}


# ---- making the stages -----------------------------------------------------------------------------------------------
def make_stage(ctx: Context, name: str, node: Node) -> dict | None:
    """One stage, unless the store holds it: made into the store; returns what it cost (resources.Monitor), or None
    if it was made before."""
    if ctx.store.done(node.key):
        ctx.log(f"{name}: done before ({node.key})")
        return None
    out = ctx.store.start(node)
    with Monitor() as m:
        STAGES[name](ctx, node, out)
    ctx.store.finish(node, out, m.result)
    ctx.log(f"{name}: done in {m.result['wall_s']:.0f} s, peak {m.result['peak_rss_gb']} GB ({node.key})")
    return m.result


def build_tree(s: Settings, log=print) -> Path:
    """The tree stage alone (template-mc tree): made into the store unless made before; returns its folder."""
    ctx = Context(s, log=log, read_cells=False)
    node = tree_node(s)
    make_stage(ctx, "tree", node)
    return ctx.store.folder(node.key)


def status(ctx: Context) -> dict[str, tuple[str, bool]]:
    """Each stage's key and whether the store holds it."""
    return {name: (n.key, ctx.store.done(n.key)) for name, n in plan(ctx.s, ctx.cells).items()}


def check_sizes(ctx: Context) -> None:
    """Stops before any stage when k-means could not run: the pseudogroups and the clusters are fitted on the train
    cells the method learns from, so neither number may exceed them."""
    method, train = ctx.s.method, int(ctx.learns.sum())
    for name, k in (("pseudogroups", method.pseudogroups), ("clusters", ctx.s.outputs.clusters)):
        assert k <= train, (f"[method] {name} = {k}, but the run has only {train:,} train cells to fit them on; "
                            f"set {name} to at most that")


def run(ctx: Context, judge: Callable[[Settings, Callable], object] | None = None) -> dict[str, Node]:
    """Every stage not yet in the store, in order; then the run folder, the tree's browser files and, given judge
    (benchmark.run_and_judge passes benchmark.judge), the judging, timed into resources.tsv. The pipeline itself
    never imports the judging code. Returns the stages' nodes."""
    nodes = plan(ctx.s, ctx.cells)
    check_sizes(ctx)
    start = time.time()
    made: dict[str, dict] = {}                         # stage -> what it cost, for the stages made now
    for name, node in nodes.items():
        cost = make_stage(ctx, name, node)
        if cost is not None:
            made[name] = cost
    write_run(ctx, nodes)
    write_resources(ctx, nodes, made)
    if "tree" in nodes:
        export_tree(ctx.s, nodes["tree"], ctx.store.folder(nodes["tree"].key),
                    ctx.s.run.runs / ctx.s.run.name / "tree", genome=ctx.s.data.genome, log=ctx.log)
    if judge is not None:                           # judged as the settings say: every metric, partition twins too
        with Monitor() as m:
            judge(ctx.s, ctx.log)
        write_resources(ctx, nodes, made, {"judge": m.result})
    ctx.log(f"run {ctx.s.run.name}: {time.time() - start:.0f} s")
    return nodes


# ---- the tree's browser files ----------------------------------------------------------------------------------------
def export_tree(s: Settings, node: Node, stage: Path, out: Path, genome: str | None = None,
                chrom_sizes_file: Path | None = None, log=print) -> Path:
    """The tree's browser files (browser.py) in out, unless already made there from the same tree stage, genome name
    and chromosome sizes. The chromosome sizes: chrom_sizes_file, else [data] chrom_sizes, else the reference's (a
    FASTA, read again for them, or an .npz made by template-mc-regions reference), else each chromosome's last CG + 2
    (browser.export)."""
    from template_mc.io import browser
    assert s.tree is not None
    sizes_file = chrom_sizes_file or s.data.chrom_sizes
    stamp = out / "tree_key.txt"
    made = json.dumps({"tree": node.key, "layout": browser.LAYOUT, "genome": genome,
                       "sizes": file_fingerprint(sizes_file or s.data.reference)}, sort_keys=True)
    if stamp.exists() and stamp.read_text().strip() == made:
        log(f"browser files: up to date in {out}")
        return out
    sizes = read_chrom_sizes(sizes_file) if sizes_file else chrom_sizes(s.data.reference)
    prefixes = list(s.tree.sources)
    browser.export(stage, out, list(s.tree.order), prefixes, tree_provenance(s, node), genome=genome,
                   chrom_sizes=sizes, log=log)
    stamp.write_text(made + "\n")
    log(f"browser files: {out} (tracks/*.bb, bed/*.bed.gz, all_tracks.bed.gz, hub.txt, igv_session.xml, tree.txt)")
    return out


# ---- the run folder --------------------------------------------------------------------------------------------------
def write_run(ctx: Context, nodes: dict[str, Node]) -> Path:
    """The run folder (module docstring), file by file."""
    out = ctx.s.run.runs / ctx.s.run.name
    out.mkdir(parents=True, exist_ok=True)
    folder = {name: ctx.store.folder(node.key) for name, node in nodes.items()}
    write_stage_links(out, folder)
    table = write_cells_table(ctx, folder, out)
    write_templates(folder, out)
    pl.read_csv(folder["region_counts"] / "names.tsv", separator="\t").with_columns(
        used=pl.Series(np.load(folder["region_embedding"] / "used.npy"))).write_csv(out / "region_sets.tsv",
                                                                                     separator="\t")
    (out / "run.json").write_text(json.dumps({
        "settings_file": str(ctx.s.path), "settings": dataclasses.asdict(ctx.s),
        "stages": {name: node.key for name, node in nodes.items()},
        "cells_table": cells.fingerprint(ctx.cells)}, indent=1, default=str) + "\n")
    write_summary(ctx, folder, table, out)
    if ctx.s.outputs.umap_colors:                  # one UMAP per chosen cells.tsv column (plots.py)
        from template_mc.io import plots
        s = ctx.s
        plots.umap_panels(table, list(s.outputs.umap_colors), out / "umap", s.run.name, s.design.split, s.run.seed)
    ctx.log(f"run folder: {out}")
    return out


def write_stage_links(out: Path, folder: dict[str, Path]) -> None:
    """stages/<stage>: a link to each stage's store folder. Links left by an earlier run of this name are removed
    first, so no link points to a stage this run does not have."""
    links = out / "stages"
    links.mkdir(exist_ok=True)
    for old in links.iterdir():
        if old.is_symlink():                       # anything else (a folder the user put there) is left alone
            old.unlink()
    for name, target in folder.items():
        link = links / name
        assert not link.exists(), f"{link} exists and is not a link; move it to let the run link its stage there"
        link.symlink_to(target)


def write_cells_table(ctx: Context, folder: dict[str, Path], out: Path) -> pl.DataFrame:
    """cells.tsv: the cells table as read (h5 paths absolute), plus every cell's results (cells.RESULT_COLUMNS);
    returns it."""
    co = folder["coefficients"]
    coef = np.load(co / "coefficients.npy")
    coords = np.load(folder["embedding"] / "coords.npy")
    t = ctx.cells.drop(cells.LEARNS, cells.USED, strict=False)
    t = t.with_columns(status=pl.Series(np.load(co / "status.npy")), calls=pl.Series(np.load(co / "calls.npy")),
                       covered_bins=pl.Series(np.load(co / "covered_bins.npy")),
                       level=pl.Series(np.load(co / "levels.npy")),
                       pseudogroup=pl.Series(np.load(folder["pseudogroups"] / "pseudogroups.npy")),
                       cluster=pl.Series(np.load(folder["clusters"] / "clusters.npy")))
    t = t.hstack(pl.DataFrame(coef.astype(np.float64), schema=[f"t{k + 1}" for k in range(coef.shape[1])]))
    t = t.hstack(pl.DataFrame(coords, schema=[f"axis{k + 1}" for k in range(coords.shape[1])]))
    if ctx.s.outputs.umap:
        t = t.hstack(umap_layout(coords, ctx.s.run.seed))
    t = t.with_columns(pl.col("cluster").replace("", None)).fill_nan(None)
    t.write_csv(out / "cells.tsv", separator="\t", float_precision=6)
    return t


def write_templates(folder: dict[str, Path], out: Path) -> None:
    """templates.tsv: every learned template's fold agreement, variance share, whether kept, and its name (t<k>)."""
    md = folder["model"]
    kept = np.load(md / "kept.npy")
    number = np.full(len(kept), None, dtype=object)
    number[kept] = [f"t{k + 1}" for k in range(int(kept.sum()))]
    pl.DataFrame({"learned": np.arange(1, len(kept) + 1), "template": number.tolist(),
                  "agreement": np.load(md / "agreement_all.npy"), "variance_share": np.load(md / "variance_share.npy"),
                  "kept": kept}).write_csv(out / "templates.tsv", separator="\t")


def write_summary(ctx: Context, folder: dict[str, Path], table: pl.DataFrame, out: Path) -> None:
    """summary.txt: the cells, their statuses, the templates kept, the embedding, the part of the genome."""
    s = ctx.s
    kept = np.load(folder["model"] / "kept.npy")
    agreement = np.load(folder["model"] / "agreement_all.npy")
    status_counts = table["status"].value_counts(sort=True)
    fr = s.fractions
    lines = [f"cells: {table.height:,} ({int(ctx.learns.sum()):,} train)"
             + (f"; fractions used: train {fr.train:g}, test {fr.test:g}" if fr.train < 1 or fr.test < 1 else ""),
             "coefficients: " + ", ".join(f"{a} {b:,}" for a, b in status_counts.iter_rows()),
             f"templates: {int(kept.sum())} of {len(kept)} learned kept; agreement "
             f"{agreement[kept].min():.3f} to {agreement[kept].max():.3f}",
             f"embedding: {int(kept.sum())} axes; {s.outputs.clusters} clusters",
             ("genome: all" if s.run.partition is None else f"genome: half {s.run.half} of {s.run.partition}")
             + f"; seed {s.run.seed}"]
    (out / "summary.txt").write_text("\n".join(lines) + "\n")


def write_resources(ctx: Context, nodes: dict[str, Node], made: dict[str, dict], extra: dict | None = None) -> Path:
    """<run>/resources.tsv: per stage its wall time, CPU time and peak memory (resources.Monitor), whether made in this
    run or earlier (then as recorded in the stage's node.json when it was made), and the steps after the stages
    (judge)."""
    rows = []
    for name, node in nodes.items():
        r = made.get(name)
        when = "this run" if r is not None else "earlier"
        r = r if r is not None else (ctx.store.resources(node.key) or {})
        rows.append({"step": name, "key": node.key, "made": when, "wall_s": r.get("wall_s"),
                     "cpu_s": r.get("cpu_s"), "peak_rss_gb": r.get("peak_rss_gb")})
    for name, r in (extra or {}).items():
        rows.append({"step": name, "key": "", "made": "this run", "wall_s": r.get("wall_s"), "cpu_s": r.get("cpu_s"),
                     "peak_rss_gb": r.get("peak_rss_gb")})
    path = ctx.s.run.runs / ctx.s.run.name / "resources.tsv"
    pl.DataFrame(rows, schema={"step": pl.String, "key": pl.String, "made": pl.String, "wall_s": pl.Float64,
                               "cpu_s": pl.Float64, "peak_rss_gb": pl.Float64}).write_csv(path, separator="\t")
    return path


def umap_layout(coords: np.ndarray, seed: int) -> pl.DataFrame:
    """A 2-d UMAP of the embedded cells (umap-learn; 30 neighbours, min_dist 0.3); NaN for the others. Where umap-learn
    has compatibility_layout (0.6 on), it is set to True: the layout of 0.5, as before, without the warning that its
    default will change. The seed makes umap-learn run on one thread (its n_jobs warning): the layout is reproducible."""
    import inspect

    ok = np.isfinite(coords).all(1)
    xy = np.full((len(ok), 2), np.nan)
    from umap.umap_ import UMAP
    options: dict[str, Any] = {"n_neighbors": 30, "min_dist": 0.3, "random_state": seed}
    if "compatibility_layout" in inspect.signature(UMAP).parameters:
        options["compatibility_layout"] = True
    xy[ok] = np.asarray(UMAP(**options).fit_transform(coords[ok]))
    return pl.DataFrame({"umap_x": xy[:, 0], "umap_y": xy[:, 1]})
