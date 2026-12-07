"""Judging a run: the one path from a finished run's files to the metric engine (metrics.judge), used by
benchmark.judge_folder (template-mc run and benchmark) and half_cells.judge.

The cells judged are the run's cells.tsv rows in the [benchmark] pool and evaluate splits that the run embedded
(finite axes). Everything else the metrics use is read on those same rows, so nothing is matched by name:
  twins        per [benchmark] partition, the run made on half 1 and on half 2 of the genome: their cells.tsv have
               the same rows as the run's (the same cells table), and give the held-out-genome metrics
  regions      per [benchmark] region file, the cells placed by those regions alone (attribute.region_embeddings:
               cells x axes on the rows of cells.tsv): the sensitivity metrics
  half-cells   the run's half_cells.tsv (half_cells.py): the split-cell metrics, among the half-cells with finite axes
  deviations   the run's deviations.tsv (deviations.py), joined as columns of the cells
A metric whose inputs are missing is "not available", never 0 (metrics.judge).

Cells are named (column cell) by cells.names: the cells table's cell_id column, else <h5>::<dataset>; half-cells
<cell>__<block>__<half>. Names are read as text, so a name like 0012 keeps its zeros. They only label the record of
the cells judged (<run>/benchmarks/cells.tsv).
"""
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from template_mc.io import cells as C
from template_mc.io.settings import Settings
from template_mc.judge import metrics


# ---- reading tables -------------------------------------------------------------------------------------------------
def read_table(path: str | Path, text: Iterable[str] = ()) -> pl.DataFrame:
    """A tab-separated table, the columns named in text (those it has) read as text rather than given a type by
    inference, so that cell names such as 0012 keep their leading zeros."""
    header = pl.read_csv(path, separator="\t", n_rows=0).columns
    return pl.read_csv(path, separator="\t", infer_schema_length=100_000,
                       schema_overrides={c: pl.String for c in text if c in header})


def read_cells(s: Settings, folder: Path | None = None) -> pl.DataFrame:
    """A run's cells.tsv (folder: default the run of s), every row, with its row number (_row) and each cell's name
    (cell)."""
    folder = folder or s.run.runs / s.run.name
    assert (folder / "cells.tsv").exists(), f"run {folder.name} is not finished (no {folder / 'cells.tsv'})"
    t = read_table(folder / "cells.tsv", (C.ID, s.data.h5, s.data.dataset)).with_row_index("_row")
    t = t.with_columns(C.names(s, t))
    repeated = t.filter(pl.col("cell").is_duplicated())["cell"].unique().to_list()
    assert not repeated, f"{folder / 'cells.tsv'}: cells named alike (column {C.ID}), e.g. {repeated[:3]}"
    return t


def axes(t: pl.DataFrame) -> NDArray[np.float64]:
    """A cells.tsv's or half_cells.tsv's embedding: its axis* columns (NaN for a cell without one)."""
    columns = [c for c in t.columns if c.startswith("axis")]
    return t.select(pl.col(columns).cast(pl.Float64, strict=False).fill_null(np.nan)).to_numpy()


def annotation_table(s: Settings, deviations: Path | None = None) -> pl.DataFrame:
    """The run's cells.tsv rows in the [benchmark] pool and evaluate splits (metadata, calls, level, cluster, axes),
    with each cell's name (cell), its row in cells.tsv (_row) and, when given, the deviation columns of
    deviations.tsv (deviations.py; joined by the h5 and dataset columns)."""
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
    block, half, its calls and level, its axes) with its parent's columns from the run's cells.tsv, the parent's
    level as parent_level, and the half-cell's name (cell: <parent name>__<block>__<half>)."""
    h = read_table(half_cells, ("block",))
    parents = read_cells(s).rename({"_row": "parent", "cell": "_parent_name"})
    more = [c for c in parents.columns if c not in h.columns and not c.startswith("axis") and c != "level"]
    h = h.join(parents.select("parent", *more, pl.col("level").alias("parent_level")), on="parent", how="left",
               maintain_order="left")
    return h.with_columns(cell=pl.format("{}__{}__{}", "_parent_name", "block", "half")).drop("_parent_name")


# ---- judging a run ---------------------------------------------------------------------------------------------------
@dataclass
class Judged:
    """What judge_run made: the metric rows (metrics.COLUMNS) and the record of the cells judged (written as
    <run>/benchmarks/cells.tsv)."""
    rows: pl.DataFrame
    record: pl.DataFrame


def judge_run(s: Settings, decls: list[dict], twins: dict[str, tuple[Path, Path]] | None = None,
              regions: dict[str, NDArray] | None = None, half_cells: Path | None = None,
              deviations: Path | None = None, log=print) -> Judged:
    """Every metric on the finished run of s (module docstring). twins: {partition: (run folder on half 1, on half
    2)}; regions: {file name: cells x axes on the rows of cells.tsv}; half_cells, deviations: the run's
    half_cells.tsv and deviations.tsv, or None."""
    b = s.benchmark
    assert b is not None, f"{s.path}: judging needs a [benchmark]"
    cells = annotation_table(s, deviations)
    placed = np.isfinite(axes(cells)).all(1)
    table = cells.filter(pl.Series(placed))
    row = table["_row"].to_numpy().astype(np.int64)
    split = table[s.design.split].cast(pl.String).to_numpy()
    pool, judged = np.isin(split, list(b.pool)), np.isin(split, list(b.evaluate))
    log(f"judging {s.run.name} on {table.height:,} of {cells.height:,} pool and judged cells it embedded "
        f"({int(judged.sum()):,} judged)")

    names = read_cells(s)["cell"]

    def twin_axes(folder: Path) -> NDArray[np.float64]:
        t = read_cells(s, Path(folder))
        assert t["cell"].equals(names), f"{folder}: its cells differ from run {s.run.name}'s"
        return axes(t)[row]

    sp = metrics.Spaces(axes(table),
                        {p: (twin_axes(one), twin_axes(two)) for p, (one, two) in (twins or {}).items()},
                        {r: np.asarray(x, np.float64)[row] for r, x in (regions or {}).items()})
    half, h_all, hin = None, None, None
    if half_cells is not None:
        h_all = half_cell_table(s, half_cells)
        hin = np.isfinite(axes(h_all)).all(1)
        half = h_all.filter(pl.Series(hin)).select(pl.exclude("^axis.*$"))
        sp.split = axes(h_all)[hin]
    # the twins' departures, for the shared-departures metrics (departures.py)
    if any(metrics.parse_relation(d["relation"]).kind == "departures" for d in decls):
        from template_mc.judge import benchmark
        from template_mc.judge.departures import Departures
        for p, pair in benchmark.twins_of(s).items():
            if p not in sp.twins:
                continue
            try:
                sp.departures[p] = Departures.of(pair, row, s.run.runs / s.run.name / "shared_departures", log)
            except AssertionError as e:                 # a twin run not finished: its metrics are not available
                log(f"shared departures on {p}: not available ({e})")
    rows = metrics.judge(decls, table, pool, judged, half, sp, b.neighbours, log)
    if b.deviations and b.deviation_shuffles:           # the deviation metrics read against shuffled labels
        from template_mc.judge.deviations import declared_labels
        rows = metrics.shuffle_contrasts(rows.select(pl.lit(s.run.name).alias("run"), pl.all()),
                                         declared_labels(list(b.deviations)), b.deviation_shuffles).drop("run")
    return Judged(rows, _cell_record(s, cells, placed, sp, h_all, hin))


def _cell_record(s: Settings, cells: pl.DataFrame, placed: NDArray[np.bool_], sp: metrics.Spaces,
                 h_all: pl.DataFrame | None, hin: NDArray[np.bool_] | None) -> pl.DataFrame:
    """The record of the cells judged (cells.tsv): every pool and judged cell, with its split, whether the run
    embedded it (embedding) and, per twin partition and region file, whether it is in that metric's cells (finite in
    both embeddings); then every half-cell, with whether it was embedded (split_cells)."""
    record = cells.select("cell", pl.lit("cell").alias("kind"), pl.col(s.design.split).cast(pl.String).alias("split"),
                          pl.Series("embedding", placed))
    pairs = {f"twin:{p}": pair for p, pair in sp.twins.items()} | {f"region:{r}": (x,) for r, x in sp.regions.items()}
    for key in sorted(pairs, key=lambda k: (k.split(":")[0] != "twin", k)):
        full = np.zeros(cells.height, bool)
        full[placed] = np.logical_and.reduce([np.isfinite(x).all(1) for x in pairs[key]])
        record = record.with_columns(pl.Series(key, full))
    if h_all is not None:
        record = pl.concat([record, h_all.select("cell", pl.lit("half-cell").alias("kind"),
                                                 pl.col(s.design.split).cast(pl.String).alias("split"),
                                                 pl.Series("split_cells", hin))], how="diagonal")
    return record
