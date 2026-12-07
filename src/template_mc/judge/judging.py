"""Judging embeddings on the same cells: the one path by which every embedding is judged, whether it is a template-mC
run judged on its own (benchmark.judge_folder, template-mc run and benchmark), half-cells (half_cells.judge) or
several methods compared (compare.collect). It reads embedding files and the reference run's cells, turns each
embedding into a space on the cells judged, and calls the metric engine (metrics.judge).

Terms
  reference run   the run the settings name: its cells.tsv gives the cells, their annotations (metadata, calls,
                  level, cluster, deviations) and the half-cells every embedding is judged on
  embedding       one method's (or one seed copy's) labelled files, each read as a table (Embedding):
                    embedding     its embedding of the cells (required)
                    twins         per [benchmark] partition: its embeddings of the cells made from half 1 and from
                                  half 2 of the genome (the partition BED's halves): the held-out-genome metrics
                    regions       per [benchmark] region file: its embedding from those regions alone: the
                                  sensitivity metrics
                    split         its embedding of the half-cells: the split-cell metrics
                  A metric whose files are missing is "not available" for that embedding, never 0.
  placed          a cell a file gives a place: a row with finite coordinates, or at least one listed neighbour
  lost            a pool or judged cell of the reference run that an embedding does not place

Each file is either
  neighbour lists  columns cell, neighbour (and optionally rank; else the file's order): each cell's neighbours,
                   nearest first. The engine needs them inside strata (same unit, same cluster, same depth bin):
                   it keeps the listed neighbours that fall in the stratum, so lists must be long (100 to 200 per
                   cell); a cell with fewer than min(metrics.MIN_LISTED, k) listed neighbours in a stratum has no
                   value there. A (cell, neighbour) pair may be listed only once
  coordinates      a column cell and numeric columns (the axis* columns if there are any, else every other numeric
                   column). A cell may be named only once
Cells are named by cell_names (the cells table's [compare] id column, else <h5>::<dataset>); half-cells as the export
names them (<cell>__<block>__<half>). Names are always read as text, so a name like 0012 keeps its zeros. A name may
appear only once in the cells table.

Same cells for all (judge_embeddings). The cells judged are the reference run's pool and judged cells ([benchmark]
pool and evaluate) that every embedding file of every embedding placed. The twin metrics of a partition use, among
those, the cells every twin file for that partition placed, and the same for each region file; the split-cell
metrics use the half-cells every split-cell file placed. Within one metric a cell counts only when every embedding
with that metric gives it a value (metrics.judge), so n is the same for every embedding. Strata that use this run's
clusters ("state" when there are no labels) come from this run's embedding for every embedding: label columns make a
fairer state.
"""
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from template_mc.judge import metrics
from template_mc.judge.metrics import NeighbourList
from template_mc.io.settings import Settings


# ---- reading tables -------------------------------------------------------------------------------------------------
def read_table(path: str | Path, text: Iterable[str] = ()) -> pl.DataFrame:
    """A tab-separated table, the columns named in text (those it has) read as text rather than given a type by
    inference, so that cell names such as 0012 keep their leading zeros and match across files."""
    header = pl.read_csv(path, separator="\t", n_rows=0).columns
    return pl.read_csv(path, separator="\t", infer_schema_length=100_000,
                       schema_overrides={c: pl.String for c in text if c in header})


# ---- reading embedding files ----------------------------------------------------------------------------------------
def read_file(path: str | Path) -> pl.DataFrame:
    """An embedding file (module docstring) as a table, its cell and neighbour columns as text. A coordinates file
    may name a cell once only; a neighbour-list file may list a (cell, neighbour) pair once only (a pair listed twice
    would fill two of the cell's k neighbour slots with one cell)."""
    t = read_table(path, ("cell", "neighbour"))
    assert "cell" in t.columns, f"{path}: needs a column cell (and neighbour, or numeric coordinates)"
    if is_list(t):
        pairs = t.select("cell", "neighbour")
        repeated = pairs.filter(pairs.is_duplicated()).unique().rows()
        assert not repeated, f"{path}: (cell, neighbour) pairs listed more than once, e.g. {repeated[:3]}"
    else:
        repeated = t.filter(pl.col("cell").is_duplicated())["cell"].unique().to_list()
        assert not repeated, f"{path}: cells named more than once, e.g. {repeated[:3]}"
    return t


def is_list(t: pl.DataFrame) -> bool:
    """Whether an embedding table holds neighbour lists (a column neighbour) rather than coordinates."""
    return "neighbour" in t.columns


def axes_of(t: pl.DataFrame) -> list[str]:
    """A coordinates table's coordinate columns: the axis* columns if there are any, else every numeric column."""
    axes = [c for c in t.columns if c.startswith("axis")] or [c for c in t.columns
                                                              if c != "cell" and t[c].dtype.is_numeric()]
    assert axes, "coordinates: no numeric columns"
    return axes


def placed(t: pl.DataFrame) -> set[str]:
    """The cells an embedding table places: rows with every coordinate finite, or cells with a listed neighbour."""
    if is_list(t):
        return set(t["cell"].to_list())
    finite = pl.all_horizontal([pl.col(a).cast(pl.Float64).is_finite().fill_null(False) for a in axes_of(t)])
    return set(t.filter(finite)["cell"].to_list())


def space(t: pl.DataFrame, ids: NDArray) -> metrics.Space:
    """An embedding table as a space on the rows whose names are ids (row r = the cell named ids[r]): neighbour lists
    (neighbours not among the rows dropped) or coordinates (NaN for rows the table lacks)."""
    row_of = pl.DataFrame({"cell": ids.astype(str), "_r": np.arange(len(ids))})
    if is_list(t):
        t = t.with_columns(pl.col("neighbour").cast(pl.String)).with_row_index("_order")
        order = ["_q", "rank"] if "rank" in t.columns else ["_q", "_order"]
        t = (t.join(row_of.rename({"_r": "_q"}), on="cell").join(row_of.rename({"cell": "neighbour"}), on="neighbour")
             .sort(order))
        q, r = t["_q"].to_numpy(), t["_r"].to_numpy()
        return NeighbourList(np.r_[0, np.cumsum(np.bincount(q, minlength=len(ids)))].astype(np.int64),
                             r.astype(np.int64))
    axes = axes_of(t)
    # one row per id, in the order of ids (sorted by _r: the order of a join is not relied on)
    j = row_of.join(t.select("cell", *axes), on="cell", how="left").sort("_r")
    assert j.height == len(ids), "coordinates: a cell is named more than once"
    return j.select(axes).cast(pl.Float64).to_numpy()


# ---- the cells as every embedding is judged on them -----------------------------------------------------------------
def name_columns(s: Settings) -> list[str]:
    """The cells-table columns cell names are made from, read as text: the [compare] id column, the h5 and dataset
    columns."""
    return [s.compare.id if s.compare else "cell_id", s.data.h5, s.data.dataset]


def cell_names(s: Settings, t: pl.DataFrame) -> pl.Series:
    """The names cells go by in embedding files: the cells table's [compare] id column (default cell_id), else
    <h5>::<dataset>."""
    cid = s.compare.id if s.compare else "cell_id"
    if cid in t.columns:
        return t[cid].cast(pl.String).alias("cell")
    return t.select(pl.concat_str([pl.col(s.data.h5).cast(pl.String), pl.col(s.data.dataset).cast(pl.String)],
                                  separator="::").alias("cell")).to_series()


def read_cells(s: Settings) -> pl.DataFrame:
    """The reference run's cells.tsv, every row, with its row number (_row) and each cell's name (cell)."""
    folder = s.run.runs / s.run.name
    assert (folder / "cells.tsv").exists(), f"run {s.run.name} is not finished (no {folder / 'cells.tsv'})"
    t = read_table(folder / "cells.tsv", name_columns(s)).with_row_index("_row")
    t = t.with_columns(cell_names(s, t))
    repeated = t.filter(pl.col("cell").is_duplicated())["cell"].unique().to_list()
    assert not repeated, f"{folder / 'cells.tsv'}: cells named alike ([compare] id), e.g. {repeated[:3]}"
    return t


def annotation_table(s: Settings, deviations: Path | None = None) -> pl.DataFrame:
    """The cells every embedding is judged on: the reference run's cells.tsv rows in the [benchmark] pool and
    evaluate splits (metadata, calls, level, cluster, axes), with each cell's name (cell), its row in cells.tsv
    (_row) and, when given, the deviation columns of deviations.tsv (deviations.py; joined by the h5 and dataset
    columns)."""
    b = s.benchmark
    assert b is not None, f"{s.path}: judging needs a [benchmark] (its pool and evaluate name the cells judged)"
    t = read_cells(s)
    t = t.filter(pl.col(s.design.split).cast(pl.String).is_in([*b.pool, *b.evaluate]))
    if deviations is not None:
        keys = [s.data.h5, s.data.dataset]
        more = read_table(deviations, keys)
        joined = t.join(more, on=keys, how="left").sort("_row")
        assert joined.height == t.height, f"{deviations}: a cell appears more than once"
        t = joined
    return t


def half_cell_table(s: Settings, half_cells: Path) -> pl.DataFrame:
    """The half-cells of a half_cells.tsv (half_cells.py) as they are judged: each half-cell's own columns (parent,
    block, half, its calls and level) with its parent's columns from the reference run's cells.tsv, the parent's
    level as parent_level, and the half-cell's name (cell: <parent name>__<block>__<half>)."""
    from template_mc.judge.half_cells import half_cell_id
    h = read_table(half_cells, ("block",))
    h = h.select([c for c in h.columns if not c.startswith("axis")])
    parents = read_cells(s).rename({"_row": "parent", "cell": "_parent_name"})
    more = [c for c in parents.columns if c not in h.columns and not c.startswith("axis") and c != "level"]
    h = h.join(parents.select("parent", *more, pl.col("level").alias("parent_level")), on="parent", how="left",
               maintain_order="left")
    names = [half_cell_id(p, bl, int(hf)) for p, bl, hf in h.select("_parent_name", "block", "half").iter_rows()]
    return h.with_columns(pl.Series("cell", names)).drop("_parent_name")


# ---- one embedding's files, read ------------------------------------------------------------------------------------
@dataclass
class Embedding:
    """One method's (or seed copy's) labelled files, each read as a table (module docstring)."""
    name: str
    embedding: pl.DataFrame
    twins: dict[str, tuple[pl.DataFrame, pl.DataFrame]] = field(default_factory=dict)
    regions: dict[str, pl.DataFrame] = field(default_factory=dict)
    split: pl.DataFrame | None = None


def run_coordinates(s: Settings, cells_tsv: Path) -> pl.DataFrame:
    """A template-mc run's embedding from its cells.tsv: column cell, then its axes; only cells with finite axes."""
    t = read_table(cells_tsv, name_columns(s))
    axes = [c for c in t.columns if c.startswith("axis")]
    t = t.with_columns(cell_names(s, t), pl.col(axes).cast(pl.Float64, strict=False))
    return t.filter(pl.all_horizontal([pl.col(a).is_finite().fill_null(False) for a in axes])).select("cell", *axes)


def run_embedding(s: Settings, twins: dict[str, tuple[Path, Path]] | None = None,
                  regions: dict[str, NDArray] | None = None, half_cells: Path | None = None) -> Embedding:
    """A finished template-mc run (s: its settings) as an Embedding named after it: its coordinates, its twins
    ({partition: (run folder on half 1, on half 2)}, their cells.tsv), its region embeddings ({file name: cells x
    axes} on the rows of its cells.tsv: attribute.region_embeddings) and its half-cells (a half_cells.tsv)."""
    folder = s.run.runs / s.run.name
    names = read_cells(s)["cell"].to_numpy()
    e = Embedding(s.run.name, run_coordinates(s, folder / "cells.tsv"))
    for p, (one, two) in (twins or {}).items():
        e.twins[p] = (run_coordinates(s, Path(one) / "cells.tsv"), run_coordinates(s, Path(two) / "cells.tsv"))
    for r, x in (regions or {}).items():
        ok = np.isfinite(x).all(1)
        e.regions[r] = pl.DataFrame(np.asarray(x[ok], np.float64),
                                    schema=[f"axis{j + 1}" for j in range(x.shape[1])]).insert_column(
            0, pl.Series("cell", names[ok]))
    if half_cells is not None:
        h = read_table(half_cells, ("block",))
        axes = [c for c in h.columns if c.startswith("axis")]
        h = h.with_columns(half_cell_table(s, half_cells)["cell"])        # the same rows, in the same order
        e.split = h.filter(pl.all_horizontal([pl.col(a).is_finite() for a in axes])).select("cell", *axes)
    return e


# ---- judging embeddings on the same cells ---------------------------------------------------------------------------
@dataclass
class Judged:
    """What judge_embeddings made: the metric rows (column run = the embedding's name, then metrics.COLUMNS), the
    cells judged (table, with its pool and judged rows), every embedding's spaces on them, the record of the cells
    (record: written as cells.tsv) and, per embedding, how many cells it placed and lost (counts)."""
    rows: pl.DataFrame
    table: pl.DataFrame
    pool: NDArray[np.bool_]
    judged: NDArray[np.bool_]
    spaces: dict[str, metrics.Spaces]
    record: pl.DataFrame
    counts: dict[str, dict]


def _placed_mask(names: NDArray, t: pl.DataFrame) -> NDArray[np.bool_]:
    """For each name: whether the table places it."""
    return np.isin(names, list(placed(t)))


def _all_place(names: NDArray, tables: list[pl.DataFrame]) -> NDArray[np.bool_]:
    """For each name: whether every table places it (all True for no tables)."""
    inside = np.ones(len(names), bool)
    for t in tables:
        inside &= _placed_mask(names, t)
    return inside


def judge_embeddings(s: Settings, decls: list[dict], embeddings: list[Embedding], deviations: Path | None = None,
                     half_cells: Path | None = None, log=print) -> Judged:
    """Every metric on every embedding, on the same cells (module docstring, "Same cells for all"). deviations: the
    reference run's deviations.tsv to join (or None); half_cells: the reference run's half_cells.tsv, which names the
    half-cells there are (or None)."""
    b = s.benchmark
    assert b is not None, f"{s.path}: judging needs a [benchmark]"
    names = [e.name for e in embeddings]
    assert len(set(names)) == len(names), f"two embeddings named alike: {names}"
    cells = annotation_table(s, deviations)
    all_names = cells["cell"].to_numpy()

    # the cells every embedding places, and among them the cells every twin or region file of a kind places
    inside = _all_place(all_names, [e.embedding for e in embeddings])
    table = cells.filter(pl.Series(inside))
    ids = table["cell"].to_numpy()
    split = table[s.design.split].cast(pl.String).to_numpy()
    pool, judged = np.isin(split, list(b.pool)), np.isin(split, list(b.evaluate))
    masks = {}
    for p in sorted({p for e in embeddings for p in e.twins}):
        masks[f"twin:{p}"] = _all_place(ids, [x for e in embeddings if p in e.twins for x in e.twins[p]])
    for r in sorted({r for e in embeddings for r in e.regions}):
        masks[f"region:{r}"] = _all_place(ids, [e.regions[r] for e in embeddings if r in e.regions])
    log(f"judging {len(embeddings)} embedding(s) on {table.height:,} of {cells.height:,} cells placed by every one "
        f"({int(judged.sum()):,} judged)")

    # the half-cells every split-cell file places
    half, half_ids, h_all, hin = None, None, None, None
    with_split = [e.split for e in embeddings if e.split is not None]       # their split-cell tables
    if half_cells is not None and with_split:
        h_all = half_cell_table(s, half_cells)
        hin = _all_place(h_all["cell"].to_numpy(), with_split)
        half = h_all.filter(pl.Series(hin))
        half_ids = half["cell"].to_numpy()

    # the reference run's twins' departures, for the shared-departures metrics (departures.py)
    departures = {}
    if any(metrics.parse_relation(d["relation"]).kind == "departures" for d in decls):
        from template_mc.judge import benchmark
        from template_mc.judge import departures as shared_departures
        for p, pair in benchmark.twins_of(s).items():
            try:
                departures[p] = shared_departures.Departures.of(pair, ids, s.run.runs / s.run.name / "shared_departures", log)
            except AssertionError as e:                 # a twin run not finished: its metrics are not available
                log(f"shared departures on {p}: not available ({e})")

    spaces = {e.name: metrics.Spaces(
        space(e.embedding, ids),
        {p: (space(one, ids), space(two, ids)) for p, (one, two) in e.twins.items()},
        {r: space(x, ids) for r, x in e.regions.items()},
        space(e.split, half_ids) if e.split is not None and half_ids is not None else None,
        {p: d for p, d in departures.items() if p in e.twins}) for e in embeddings}
    rows = metrics.judge(decls, table, pool, judged, half, spaces, masks, b.neighbours, log)
    if b.deviations and b.deviation_shuffles:           # the deviation metrics read against shuffled labels
        from template_mc.judge.deviations import declared_labels
        rows = metrics.shuffle_contrasts(rows, declared_labels(list(b.deviations)), b.deviation_shuffles)
    record = _cell_record(s, cells, inside, masks, h_all, hin)
    counts = {e.name: _placed_counts(e, all_names, ids, h_all) for e in embeddings}
    return Judged(rows, table, pool, judged, spaces, record, counts)


def _cell_record(s: Settings, cells: pl.DataFrame, inside: NDArray[np.bool_], masks: dict[str, NDArray[np.bool_]],
                 h_all: pl.DataFrame | None, hin: NDArray[np.bool_] | None) -> pl.DataFrame:
    """The record of the cells judged (cells.tsv): every pool and judged cell, with its split, whether every
    embedding placed it (embedding) and, per twin partition and region file, whether it is in that metric's cells;
    then every half-cell, with whether every split-cell file placed it (split_cells)."""
    record = cells.select("cell", pl.lit("cell").alias("kind"), pl.col(s.design.split).cast(pl.String).alias("split"),
                          pl.Series("embedding", inside))
    for key, m in masks.items():
        full = np.zeros(cells.height, bool)
        full[inside] = m
        record = record.with_columns(pl.Series(key, full))
    if h_all is not None:
        record = pl.concat([record, h_all.select("cell", pl.lit("half-cell").alias("kind"),
                                                 pl.col(s.design.split).cast(pl.String).alias("split"),
                                                 pl.Series("split_cells", hin))], how="diagonal")
    return record


def _placed_counts(e: Embedding, all_names: NDArray, ids: NDArray, h_all: pl.DataFrame | None) -> dict:
    """One embedding's counts for methods.tsv: the pool and judged cells its embedding places (embedded) and does
    not (lost), and how many of the cells judged its other files miss (missing: "twin <p> half <h>: n; ..." or
    "-")."""
    embedded = int(_placed_mask(all_names, e.embedding).sum())
    missing = [f"twin {p} half {h + 1}: {int((~_placed_mask(ids, x)).sum()):,}"
               for p, pair in e.twins.items() for h, x in enumerate(pair)]
    missing += [f"region {r}: {int((~_placed_mask(ids, x)).sum()):,}" for r, x in e.regions.items()]
    if e.split is not None and h_all is not None:
        missing.append(f"split cells: {int((~_placed_mask(h_all['cell'].to_numpy(), e.split)).sum()):,}")
    return {"embedded": embedded, "lost": len(all_names) - embedded,
            "missing": "; ".join(x for x in missing if not x.endswith(": 0")) or "-"}
