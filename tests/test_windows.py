"""Tests of adaptive windows and snapped region sets (windows.py, pipeline stages breaks, calls, region_counts)."""
import os
from pathlib import Path

import h5py
import numpy as np
import polars as pl
import pytest

import fake
from template_mc.calls import amethyst
from template_mc.calls import cache
from template_mc import pipeline, stages
from template_mc.method import windows
from template_mc.io import cells as C
from template_mc.io.reference import labels_of_cgs, read_intervals
from template_mc.io.settings import Settings, load


def test_breaks_by_hand() -> None:
    # 20 CGs 10 bp apart: the first 10 methylated (level 1), the last 10 not: one break, between CG 9 and 10
    pos = np.arange(20) * 10
    m = np.r_[np.full(10, 50), np.zeros(10)]
    n = np.full(20, 50)
    score, left, right = windows.break_scores(pos, m, n, dense=3, dense_bp=30, min_calls=30)
    br = windows.pick_breaks(pos, score, delta=0.5, dense_bp=30)
    assert br.tolist() == [9] and left[9] == 1 and right[9] == 0
    # sparse sides (fewer than `dense` CGs within dense_bp) give no break
    assert windows.break_scores(pos * 100, m, n, 3, 30, 30)[0].max() == 0
    # two strong gaps closer than dense_bp: only the stronger is kept
    score = np.zeros(19)
    score[[4, 6]] = [0.6, 0.9]
    assert windows.pick_breaks(pos, score, 0.5, 30).tolist() == [6]


def test_windows_and_snapping_by_hand() -> None:
    pos = np.array([0, 50, 150, 210, 260, 300, 450, 500])
    win = windows.adaptive_windows(pos, np.array([2]), 200)     # a break between CG 2 (150) and CG 3 (210)
    # segment 1 from 0: [0, 50, 150] one tile; segment 2 from 210: [210, 260, 300] one tile, [450, 500] the next
    assert win.tolist() == [0, 0, 0, 1, 1, 1, 2, 2]
    # snapping: a window takes the set holding most of its CGs if set CGs are at least half of them
    label = np.array([0, 0, -1, 1, -1, -1, 1, 0])
    assert windows.snap_windows(win, label, 3).tolist() == [0, -1, 0]     # window 1: 1 of 3 in a set; window 2: tie


def test_chromosome_without_cgs() -> None:
    """A chromosome with no reference CG (an unplaced contig named in [data] chromosomes) has no windows."""
    bins = windows.window_bins({"chr1": np.array([10, 20, 30, 400]), "chr2": np.zeros(0, np.int64),
                                "chr3": np.array([5])}, {}, 200)
    assert bins.of_cg["chr1"].tolist() == [0, 0, 0, 1] and len(bins.of_cg["chr2"]) == 0
    assert bins.of_cg["chr3"].tolist() == [2] and bins.chrom.tolist() == [0, 0, 2]
    assert bins.start.tolist() == [10, 400, 5] and bins.cgs.tolist() == [3, 1, 1]


def fake_with_breaks(tmp_path):
    """The fake atlas with break settings loose enough for its sparse CGs, so windows restart at level changes."""
    path = fake.make(tmp_path, n_cells=192)
    path.write_text(path.read_text().replace(fake.ONE_HALF, "") + """
[windows]
delta = 0.15
dense = 2
dense_bp = 400
min_calls = 10
""")
    return load(path)


@pytest.fixture(scope="module")
def breaks_run(tmp_path_factory) -> tuple[Path, Settings, pipeline.Context, dict]:
    """One run of the fake atlas with breaks (fake_with_breaks), shared by the tests below: (its folder, settings,
    context, stage nodes)."""
    folder = tmp_path_factory.mktemp("breaks")
    s = fake_with_breaks(folder)
    ctx = pipeline.Context(s, log=lambda _: None)
    return folder, s, ctx, pipeline.run(ctx)


def test_adaptive_cache_and_snapped_counts(breaks_run) -> None:
    tmp_path, s, ctx, nodes = breaks_run
    breaks = pipeline.outputs(ctx, nodes, "breaks", stages.Breaks).breaks
    assert sum(len(v) for v in breaks.values()) > 50                 # the fake's level changes give breaks
    of_window, _, start, size = windows.window_bins(ctx.cgs, breaks, 200)
    calls_f = ctx.store.folder(nodes["calls"].key)
    meta = np.load(calls_f / "bins" / "meta.npz")
    assert np.array_equal(meta["w"], size) and np.array_equal(meta["start"], start)
    for c, pos in ctx.cgs.items():                                     # no window crosses a break or spans 200 bp
        w = of_window[c]
        assert (np.diff(w) >= 0).all()
        first = np.r_[0, np.flatnonzero(np.diff(w)) + 1]
        last = np.r_[first[1:] - 1, len(w) - 1]
        assert (pos[last] - pos[first] < 200).all()
        assert (w[breaks[c]] != w[breaks[c] + 1]).all()
    # cache rows and snapped region counts equal each cell's own calls, summed per window / per snapped set
    names, of_cg = labels_of_cgs(ctx.cgs, read_intervals(s.data.region_sets))
    win_label, _ = windows.snap(of_window, of_cg, len(size))
    indptr = np.load(calls_f / "bins" / "indptr.npy")
    index, m, n = (np.load(calls_f / "bins" / f"{k}.npy") for k in ("index", "m", "n"))
    rc = ctx.store.folder(nodes["region_counts"].key)
    counts = {k: np.load(rc / f"counts_{k}.npy") for k in ("m", "n")}
    for row in (0, 57, 191):
        with h5py.File(ctx.cells[s.data.h5][row]) as h5:
            calls = amethyst.cell_calls(h5, ctx.cells[s.data.dataset][row], ctx.cgs, s.data.position_base)
        names_list = list(ctx.cgs)
        win = np.array([of_window[names_list[k]][g] for k, g in zip(calls.chrom, calls.cg)], np.int64)
        u, inv = np.unique(win, return_inverse=True)
        a, b = indptr[row], indptr[row + 1]
        assert np.array_equal(index[a:b], u)
        assert np.array_equal(n[a:b], np.bincount(inv)) and np.array_equal(m[a:b], np.bincount(inv, weights=calls.m))
        lab = win_label[win]
        sel = lab >= 0
        assert np.array_equal(counts["n"][row], np.bincount(lab[sel], minlength=len(names)))
        assert np.array_equal(counts["m"][row], np.bincount(lab[sel], weights=calls.m[sel], minlength=len(names)))
    assert (tmp_path / "runs" / "default" / "cells.tsv").exists()
    snapped = pl.read_csv(rc / "snapped.tsv", separator="\t")
    assert snapped["snapped_cgs"].sum() > 0.9 * int(snapped["cgs"].sum())


def test_breaks_key_follows_the_h5_files(tmp_path) -> None:
    """An h5 file rewritten in place (same path) changes the keys of the breaks and of the calls cache."""
    s = fake_with_breaks(tmp_path)
    table = C.read(s)
    before = pipeline.plan(s, table)
    sampled = table[stages.breaks_sample(s, table)][s.data.h5][0]
    stat = os.stat(sampled)
    os.utime(sampled, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    after = pipeline.plan(s, table)
    assert before["breaks"].key != after["breaks"].key and before["calls"].key != after["calls"].key


def test_model_bins_are_the_windows(breaks_run) -> None:
    # without [method] bin_bp the model's bins are the cache's windows one to one: a cell's row is its cache row
    _, s, ctx, nodes = breaks_run
    folder = ctx.store.folder(nodes["calls"].key)
    calls = cache.Calls(folder)
    meta = np.load(folder / "bins" / "meta.npz")
    assert calls.pooled == 1 and np.array_equal(calls.w, meta["w"])
    indptr, index, m = np.load(folder / "bins" / "indptr.npy"), np.load(folder / "bins" / "index.npy"), \
        np.load(folder / "bins" / "m.npy")
    for row in (0, 100):
        idx, mm, _ = calls.row(row)
        a, b = indptr[row], indptr[row + 1]
        assert np.array_equal(idx, index[a:b]) and np.array_equal(mm, m[a:b])
    # windows pooled into 200 bp tiles by their start: rows merged, so a cell's model bins stay distinct
    pooled = cache.Calls(folder, None, 200)
    assert pooled.pooled > 1 and len(pooled.w) < len(calls.w) and pooled.w.sum() == calls.w.sum()
    for row in (0, 100):
        idx, mm, nn = pooled.row(row)
        assert len(np.unique(idx)) == len(idx) and nn.sum() == calls.row(row)[2].sum()
    plan = pipeline.plan(s, ctx.cells)
    assert plan["profiles"].settings["bin_bp"] is None


def test_tile_size(breaks_run) -> None:
    # [windows] bp = 100: the same breaks stage (reused from the shared run), a cache of its own with windows under
    # 100 bp. The settings file sits beside the shared run's, so it names the same files and store
    _, s200, _, _ = breaks_run
    path = s200.path.with_name("bp100.toml")
    path.write_text(s200.path.read_text().replace("[windows]\n", "[windows]\nbp = 100\n")
                    .replace('[run]\n', '[run]\nname = "bp100"\n'))
    s100 = load(path)
    assert s100.windows.bp == 100
    ctx = pipeline.Context(s100, log=lambda _: None)
    p200, p100 = pipeline.plan(s200, ctx.cells), pipeline.plan(s100, ctx.cells)
    assert p200["breaks"].key == p100["breaks"].key and p200["calls"].key != p100["calls"].key
    logs: list[str] = []
    ctx.log = logs.append
    nodes = pipeline.run(ctx)
    assert any("breaks: done before" in x for x in logs)
    breaks = pipeline.outputs(ctx, nodes, "breaks", stages.Breaks).breaks
    of_window, _, _, size = windows.window_bins(ctx.cgs, breaks, 100)
    meta = np.load(ctx.store.folder(nodes["calls"].key) / "bins" / "meta.npz")
    assert np.array_equal(meta["w"], size)
    for c, pos in ctx.cgs.items():
        w = of_window[c]
        first = np.r_[0, np.flatnonzero(np.diff(w)) + 1]
        last = np.r_[first[1:] - 1, len(w) - 1]
        assert (pos[last] - pos[first] < 100).all()


def test_region_set_order_and_tie(tmp_path) -> None:
    """Region sets are numbered by their first interval with the table sorted by chromosome name (as text) and start,
    not by the table's own order; a snapping tie goes to the set numbered first."""
    # the table lists B (on chr2) before A (on chr10); sorted as text, chr10 comes first, so A is set 0
    (tmp_path / "sets.bed").write_text("chr2\t0\t100\tB\nchr10\t0\t100\tA\nchr2\t100\t200\tA\n")
    cgs = {"chr2": np.array([10, 20, 110, 120]), "chr10": np.array([10])}
    names, of_cg = labels_of_cgs(cgs, read_intervals(tmp_path / "sets.bed"))
    assert names == ["A", "B"]
    assert of_cg["chr2"].tolist() == [1, 1, 0, 0] and of_cg["chr10"].tolist() == [0]
    # one window holding chr2's four CGs: two in B, two in A, a tie, which A (set 0) wins
    window = {"chr2": np.zeros(4, np.int64), "chr10": np.ones(1, np.int64)}
    window_set, _ = windows.snap(window, of_cg, 2)
    assert window_set.tolist() == [0, 0]
