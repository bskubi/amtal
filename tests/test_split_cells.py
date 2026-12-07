"""Tests of the split-cells benchmark (half_cells.py) on the fake atlas."""
import dataclasses
from typing import cast

import numpy as np
import polars as pl

from template_mc.judge import benchmark

from template_mc import pipeline

from template_mc.judge import half_cells
from template_mc.io.settings import load
from test_benchmark import benchmark_settings


def test_halves_split_by_block() -> None:
    chrom = np.zeros(1000, np.int64)
    pos = np.arange(1000) * 37
    keys = half_cells.block_keys("1000", chrom, np.arange(1000), pos, np.zeros(1000, np.int64))
    h = half_cells.halves(keys, 5, 0)
    for blk in np.unique(pos // 1000):                     # a block's CGs all in one half
        assert len(np.unique(h[pos // 1000 == blk])) == 1
    blocks_h = np.array([h[pos // 1000 == b][0] for b in np.unique(pos // 1000)])
    assert 0.3 < blocks_h.mean() < 0.7                       # about half the blocks each way
    assert not np.array_equal(h, half_cells.halves(keys, 6, 0))   # another cell, another split


def test_split_cells_runs(tmp_path, monkeypatch) -> None:
    s = benchmark_settings(tmp_path)
    ctx = pipeline.Context(s, log=lambda _: None)
    benchmark.run_and_judge(ctx)
    half = half_cells.run(s, ("cg", "window", "1000"), 60, log=lambda _: None)
    table = half_cells.judge(s, half, log=lambda _: None)
    v = {m: x for m, x in table.select("metric", "value").iter_rows()}
    for b in ("cg", "window", "1000"):                  # the fake's lineages: partners land together
        assert v[f"partner ratio, all [block {b}]"] > 3
    out = s.run.runs / s.run.name / "split_cells"
    assert (out / "split_cells.png").exists() and (out / "split_cells.tsv").exists()
    h = pl.read_csv(half, separator="\t")
    share = h.group_by("parent", "block").agg((pl.col("calls").min() / pl.col("parent_calls").first()).alias("s"))
    assert 0.3 < cast(float, share["s"].mean()) <= 0.5   # about even splits (cast: a float column's mean)
    # a "half" holding the whole cell lands exactly where the run put the cell
    monkeypatch.setattr(half_cells, "halves", lambda keys, row, seed: np.ones(len(keys), bool))
    half_cells.run(s, ("window",), 10, log=lambda _: None)
    halves = pl.read_csv(out / "half_cells.tsv", separator="\t").filter(pl.col("half") == 1)
    cells = pl.read_csv(s.run.runs / s.run.name / "cells.tsv", separator="\t")
    axes = [c for c in halves.columns if c.startswith("axis")]
    assert np.allclose(halves.select(axes).to_numpy(), cells[halves["parent"].to_numpy()].select(axes).to_numpy(),
                       atol=1e-4)


def test_holdout_half_cells_in_a_block_without_train_cells(tmp_path) -> None:
    """A block (fit_within value) made only of holdout cells is not corrected (the effects table shows fitting_cells
    = 0), and split cells on those holdout cells runs: their half-cells never enter the fit, so the run's own
    coordinates stay as they were (half_cells stops if they move)."""
    s = benchmark_settings(tmp_path)
    assert s.data.cells is not None, "the fake atlas has a cells table"
    table = pl.read_csv(s.data.cells, separator="\t")
    moved = (pl.col("split") == "test") & (pl.col("Prep") == 2)            # prep 2's test cells: a block of their own
    table.with_columns(pl.when(moved).then(3).otherwise(pl.col("Prep")).alias("Prep"),
                       pl.when(moved).then(pl.lit("holdout")).otherwise(pl.col("split")).alias("split")).write_csv(
        s.data.cells, separator="\t")
    s = load(s.path)
    ctx = pipeline.Context(s, log=lambda _: None)
    nodes = benchmark.run_and_judge(ctx)
    effects = pl.read_csv(ctx.store.folder(nodes["embedding"].key) / "effects.tsv", separator="\t")
    block3 = effects.filter(pl.col("block") == 3)
    assert block3.height > 0 and (block3["fitting_cells"] == 0).all() and (block3["rms"] == 0).all()
    assert s.benchmark is not None, "the settings have a [benchmark]"
    s = dataclasses.replace(s, benchmark=dataclasses.replace(s.benchmark, evaluate=("holdout",)))   # as holdout.py
    half = pl.read_csv(half_cells.run(s, ("window",), 30, log=lambda _: None), separator="\t")
    parents = ctx.cells[half["parent"].to_numpy()]
    assert (parents["split"] == "holdout").all() and (parents["Prep"] == 3).any()
