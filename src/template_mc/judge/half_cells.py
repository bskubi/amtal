"""Split cells: how reproducibly does the method place one cell? Each of a sample of test cells is split into two
half-cells that share no measurement, both are embedded with the finished run's model, and the metric engine
(metrics.py) asks how often a half's nearest half-cells include its partner, over the chance of that.

    template-mc split-cells SETTINGS [--blocks cg window 1000 10000 100000] [--cells 5000] [--seed 0]

Also made by the benchmark when [benchmark] split_cells lists blocks; the metrics join benchmarks.tsv (group
split_cells).

Terms
  block        the unit a cell's calls are split by, so that correlated neighbouring CGs (one read, one molecule)
               never land in both halves: "cg" (each CG alone: halves NOT independent, the reference point),
               "window" (each window of the calls cache), or a number of bp (genome tiles of that size from position
               0). Each block goes to half 1 or 2 at random (a hash of the block, the cell's row and --seed), so the
               halves hold about half the cell's calls each
  parent       a cell that is split: one of up to --cells scored cells of [benchmark] evaluate (default test; holdout
               cells for the holdout, holdout.py), drawn with --seed
  half-cell    a half's calls, read from the parent's h5 file and summed per model bin (the calls the run scored the
               parent on, split without loss: checked against the calls cache), given coefficients by the model the
               parent was scored on (that of the other fold), then prepared as the run prepares its cells: scaled
               and weighted as the train cells were, and corrected by the effects fitted for the run, using the
               parent's design values. Half-cells are not train cells, so they change neither the scaling nor the
               correction's fit, and the run's own cells keep exactly their coordinates (checked)
Metrics (metrics.builtin, group split_cells; per block, and over all blocks): relation partner:parent among the
half-cells only (like with like: both halves and their comparison cells carry half-depth noise), in the strata
  all                     every half-cell of the block
  unit, cluster           those of the parent's unit ([benchmark] unit) and cluster
  unit, cluster, level    those also of the parent's level bin (0.05): two halves of one cell are not close only
                          because the cell's global level is shared
ratio = how often the partner is among the k nearest / the chance of that (k over the stratum's other half-cells);
1 = no better than random. Strata need many half-cells: split thousands of cells (--cells).

Writes in <runs>/<name>/split_cells/: half_cells.tsv (each half-cell: parent row, block, half, level, calls,
embedding axes), split_cells.tsv (the metric rows), split_cells.png and split_cells_caption.txt.
"""
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from template_mc.method import amethyst

from template_mc.method import embedding

from template_mc import run_reader

from template_mc.method import templates
from template_mc.method.amethyst import CellCalls
from template_mc.io.cells import LEARNS
from template_mc.run_reader import FinishedRun
from template_mc.io.settings import Settings
from template_mc.util.workers import Workers

NAME = "split_cells"
DEFAULT_BLOCKS = ("cg", "window", "1000", "10000", "100000")
SCOPES = ("all", "unit, cluster", "unit, cluster, level")     # the strata of the metrics, as the plot shows them
PARENTS_PER_READ = 128                                        # parents read from their h5 files at a time, at
#                                                               least (amethyst.chunk_cells: enough for every worker)


def _calls_of(state, row: int, calls: CellCalls) -> tuple[NDArray, NDArray, NDArray]:
    """One cell's calls as (chromosome index, CG index, methylated 0/1) per call. amethyst.map_cells calls it with
    (state, row, calls); only the calls are needed here."""
    return calls.chrom.astype(np.int32), calls.cg.astype(np.int64), calls.m.astype(np.uint8)


def _mix(x: NDArray[np.uint64]) -> NDArray[np.uint64]:
    """splitmix64: a well-mixed 64-bit hash, so blocks go to halves at random."""
    with np.errstate(over="ignore"):
        x = x + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))


def block_keys(block: str, chrom: NDArray, cg: NDArray, pos: NDArray, cache_bin: NDArray) -> NDArray[np.uint64]:
    """Each call's block (module docstring), as a 64-bit key: the chromosome in the high bits and the CG or bp tile
    in the low ones, or the cache window's number."""
    c = chrom.astype(np.uint64) << np.uint64(40)
    if block == "cg":
        return c + cg.astype(np.uint64)
    if block == "window":
        return cache_bin.astype(np.uint64)
    return c + (pos // int(block)).astype(np.uint64)


def halves(keys: NDArray[np.uint64], row: int, seed: int) -> NDArray[np.bool_]:
    """Each call's half, from its block's key, the cell's row and the seed: True for half 1."""
    salt = _mix(np.array([np.uint64(row) * np.uint64(1_000_003) + np.uint64(seed)], np.uint64))[0]
    return (_mix(keys ^ salt) & np.uint64(1)).astype(bool)


def choose_parents(ok: NDArray[np.bool_], split: NDArray, evaluate: tuple[str, ...], n_cells: int,
                   seed: int) -> NDArray[np.int64]:
    """The cells split: up to n_cells scored cells of the judged splits, drawn with the seed (rows, sorted)."""
    candidates = np.flatnonzero(ok & np.isin(split, evaluate))
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(candidates, min(n_cells, len(candidates)), replace=False))


def parents_of(run: FinishedRun, n_cells: int, seed: int) -> NDArray[np.int64]:
    """The parents of a run: scored cells of [benchmark] evaluate (default test)."""
    b = run.s.benchmark
    split = run.cells[run.s.design.split].cast(pl.String).to_numpy()
    return choose_parents(run.scored, split, tuple(b.evaluate) if b else ("test",), n_cells, seed)


def half_cell_id(parent_id: str, block: str, half: int) -> str:
    """A half-cell's name in exports and other methods' files (compare.py)."""
    return f"{parent_id}__{block}__{half}"


def parent_calls(run: FinishedRun, parents: NDArray[np.int64], log=print, what: str = "split cells"
                 ) -> Iterator[tuple[int, NDArray, NDArray, NDArray, NDArray, NDArray]]:
    """Each parent's calls read from its h5 file, one call per row: (row, chromosome index, CG index, methylated 0/1,
    position, cache window), a chunk of parents at a time (amethyst.chunk_cells: at least PARENTS_PER_READ, and
    enough jobs for every worker)."""
    s, cgs = run.s, run.ctx.cgs
    names = list(cgs)
    of_window = run.cache_windows.of_cg
    h5, datasets = run.cells[s.data.h5].to_list(), run.cells[s.data.dataset].cast(pl.String).to_list()
    chunk = amethyst.chunk_cells(s.run.workers, PARENTS_PER_READ)
    with Workers(s.run.workers, {"fn_state": None, "cgs": cgs, "base": s.data.position_base}) as pool:
        for a in range(0, len(parents), chunk):
            part = parents[a:a + chunk]
            for row, (ch, cg, m) in zip(part, amethyst.map_cells(pool, _calls_of, list(part), h5, datasets)):
                pos = np.empty(len(cg), np.int64)
                window = np.empty(len(cg), np.int64)
                for ci, name in enumerate(names):
                    on = ch == ci
                    pos[on] = cgs[name][cg[on]]
                    window[on] = of_window[name][cg[on]]
                yield int(row), ch, cg, m, pos, window
            log(f"  {what}: {min(a + chunk, len(parents)):,} of {len(parents):,} cells")


def export(s: Settings, out: Path, blocks: tuple[str, ...], n_cells: int, seed: int = 0, log=print) -> Path:
    """The half-cells of a finished run, for another method to embed (compare.py): the same parents and the same
    split by block as run() makes. Writes out/half_cells.h5 (amethyst layout: /CG/<half-cell>/1 with chr, pos, c, t;
    one row per call, positions as in [data] position_base) and out/half_cells.tsv (half_cell, parent, block, half,
    calls); half-cells are named <parent name>__<block>__<half>, the parent's name as judging.cell_names gives it."""
    import h5py
    run = run_reader.load(s, ("calls", "coefficients"), "split cells export", log)
    from template_mc.judge.judging import cell_names
    ids = cell_names(s, run.cells).to_numpy()
    names = np.array(list(run.ctx.cgs), dtype="S")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with h5py.File(out / "half_cells.h5", "w") as f:
        for row, ch, cg, m, pos, window in parent_calls(run, parents_of(run, n_cells, seed), log,
                                                        "split cells export"):
            for block in blocks:
                h = halves(block_keys(block, ch, cg, pos, window), row, seed)
                for which, sel in ((1, h), (2, ~h)):
                    name = half_cell_id(ids[row], block, which)
                    table = np.zeros(int(sel.sum()), dtype=[("chr", names.dtype), ("pos", "i8"), ("c", "i4"),
                                                            ("t", "i4")])
                    table["chr"], table["pos"] = names[ch[sel]], pos[sel] + s.data.position_base
                    table["c"], table["t"] = m[sel], 1 - m[sel]
                    f.create_dataset(f"CG/{name}/1", data=table, compression="gzip")
                    rows.append({"half_cell": name, "parent": ids[row], "block": block, "half": which,
                                 "calls": int(sel.sum())})
    pl.DataFrame(rows).write_csv(out / "half_cells.tsv", separator="\t")
    log(f"split cells export: {len(rows):,} half-cells in {out / 'half_cells.h5'}")
    return out / "half_cells.tsv"


def bin_counts(model_bin: NDArray[np.int64], m: NDArray) -> tuple[NDArray[np.int64], NDArray, NDArray]:
    """Calls summed per model bin: (the bins, increasing; methylated calls; calls), as cache.Calls.row gives them."""
    idx, which = np.unique(model_bin, return_inverse=True)
    return (idx, np.bincount(which, weights=m.astype(np.float64), minlength=len(idx)),
            np.bincount(which, minlength=len(idx)).astype(np.float64))


def run(s: Settings, blocks: tuple[str, ...] = DEFAULT_BLOCKS, n_cells: int = 5000, seed: int = 0,
        log=print, folder_name: str = NAME) -> Path:
    """The half-cells of a finished run (module docstring); returns the half-cells table's path."""
    run_ = run_reader.load(s, ("calls", "profiles", "model", "coefficients", "embedding"), "split cells", log)
    out = s.run.runs / s.run.name / folder_name       # split_cells; split_cells_holdout for the holdout's (holdout.py)
    out.mkdir(parents=True, exist_ok=True)
    parents = parents_of(run_, n_cells, seed)
    log(f"split cells: {len(parents):,} cells of run {s.run.name}, blocks {', '.join(blocks)}")
    k = run_.coefficients.shape[1]
    half_coef, rows_meta = [], []
    for row, ch, cg, m, pos, window in parent_calls(run_, parents, log):
        model_bin = run_.calls.model_bin[window]          # -1: a window the run does not see
        use = model_bin >= 0
        # the calls read here are the calls the run scored the parent on (so the halves split them, losing none)
        idx, mm, nn = bin_counts(model_bin[use], m[use])
        cached = run_.calls.row(row)
        assert np.array_equal(idx, cached[0]) and np.array_equal(mm, cached[1]) and np.array_equal(nn, cached[2]), \
            f"split cells: cell {row}'s calls read from its h5 file differ from the calls cache"
        model = run_.models[1 - run_.fold[row]]
        for block in blocks:
            h = halves(block_keys(block, ch, cg, pos, window), row, seed)
            for which, sel in ((1, h & use), (2, ~h & use)):
                idx, mm, nn = bin_counts(model_bin[sel], m[sel])
                scored = templates.score_cell(model, idx, mm, nn)
                z, c = scored if scored is not None else (np.full(k, np.nan), np.nan)
                half_coef.append(z)
                rows_meta.append({"parent": row, "block": block, "half": which, "parent_calls": int(use.sum()),
                                  "level": c, "calls": int(nn.sum())})
    H = np.array(half_coef).reshape(-1, k)
    meta = pl.DataFrame(rows_meta, schema={"parent": pl.Int64, "block": pl.String, "half": pl.Int64,
                                           "parent_calls": pl.Int64, "level": pl.Float64, "calls": pl.Int64})
    half_x = prepare_halves(run_, H, meta["parent"].to_numpy())
    meta.hstack(pl.DataFrame(half_x, schema=[f"axis{j + 1}" for j in range(k)])).write_csv(
        out / "half_cells.tsv", separator="\t", float_precision=6)
    log(f"split cells: wrote {out / 'half_cells.tsv'}")
    return out / "half_cells.tsv"


def prepare_halves(run: FinishedRun, H: NDArray, parent: NDArray[np.int64]) -> NDArray[np.float64]:
    """The half-cells' coordinates: their coefficients H prepared together with the run's scored cells, as the run
    prepared those. The half-cells carry their parents' design values and are not train cells, so they enter neither
    the scaling's train means and sds nor the correction's fit (correction.py): the run's cells keep exactly their
    coordinates (checked). NaN for half-cells without coefficients."""
    ok = run.scored
    good = np.isfinite(H).all(1)
    halves_design = run.cells[parent[good]].with_columns(pl.lit(False).alias(LEARNS))
    design = pl.concat([run.cells.filter(pl.Series(ok)), halves_design], how="vertical_relaxed")
    x, _ = embedding.prepare(np.vstack([run.coefficients[ok], H[good]]), design, run.s.design, run.agreement,
                             run.s.method.agreement_power)
    run_coords = np.load(run.folder("embedding") / "coords.npy")
    assert np.allclose(x[:ok.sum()], run_coords[ok], atol=1e-5), "split cells: the run's coordinates changed"
    half_x = np.full(H.shape, np.nan)
    half_x[good] = x[ok.sum():]
    return half_x


def judge(s: Settings, half_cells, log=print) -> pl.DataFrame:
    """The split-cell metrics (metrics.builtin) on a half-cells table, judged as benchmark.judge_folder judges them
    (judging.judge_embeddings); also writes split_cells.tsv and the plot."""
    import dataclasses
    from template_mc.judge import judging
    from template_mc.judge import metrics
    from template_mc.io.settings import Benchmark
    if s.benchmark is None:
        s = dataclasses.replace(s, benchmark=Benchmark())
    decls = [d for d in metrics.builtin(s.benchmark, [], ["x"]) if d["group"] == NAME]
    folder = s.run.runs / s.run.name
    ours = judging.run_embedding(s, half_cells=Path(half_cells))
    table = judging.judge_embeddings(s, decls, [ours], half_cells=Path(half_cells), log=log).rows.drop("run")
    out = folder / NAME
    table.write_csv(out / "split_cells.tsv", separator="\t")
    plot(table, out, s.run.name)
    return table


def plot(table: pl.DataFrame, out, run_name: str) -> None:
    """split_cells.png: the partner ratio by block in each stratum, and its caption."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    rows = table.filter(pl.col("metric").str.contains(r"\[block ") & ~pl.col("metric").str.ends_with("observed"))
    if rows.height == 0:
        return
    rows = rows.with_columns(scope=pl.col("metric").str.extract(r"partner ratio, (.+?) \["),
                             block=pl.col("metric").str.extract(r"\[block (.+)\]"))
    blocks = list(dict.fromkeys(rows["block"].to_list()))
    order = {"cg": -2, "window": -1}
    blocks.sort(key=lambda x: order.get(x, int(x) if x.isdigit() else 0))
    fig, ax = plt.subplots(figsize=(6, 4))
    for scope, colour in zip(SCOPES, ("#3b6fb6", "#d1803a", "#4f9a6b")):
        ys = []
        for blk in blocks:
            v = rows.filter((pl.col("scope") == scope) & (pl.col("block") == blk))["value"]
            ys.append(v[0] if len(v) and v[0] is not None else np.nan)
        ax.plot(range(len(blocks)), ys, marker="o", color=colour, lw=2, label=scope)
    ax.set_xticks(range(len(blocks)), blocks)
    ax.set_xlabel("block")
    ax.set_ylabel("partner ratio (observed / expected)")
    ax.set_yscale("log")
    ax.axhline(1, color="#888888", lw=1, ls="--")
    ax.legend(frameon=False, title="stratum")
    ax.set_title("split cells")
    fig.tight_layout()
    fig.savefig(out / "split_cells.png", dpi=150)
    plt.close(fig)
    (out / "split_cells_caption.txt").write_text(
        f"Split cells, run {run_name}: test cells split into two half-cells by block (x axis: each CG alone, each "
        "cache window, or genome tiles of that many bp), embedded with the run's model and compared among the "
        "half-cells only. y: how often a half's partner is among its nearest half-cells, over the chance of that "
        "(log scale; dashed 1 = no better than a random half-cell), with neighbours searched among all half-cells of "
        "the block, among those of the parent's unit and cluster, and among those also of similar parent level. "
        "Single-CG blocks share molecules between halves, so their value is a ceiling, not a result; read the "
        "plateau of the larger blocks.\n")
