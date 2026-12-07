"""template-mC's tests, on the fake atlas (fake.py) and on small planted examples.

    .venv/bin/python -m pytest tests
"""
import dataclasses
import gzip
from pathlib import Path

import numpy as np
import polars as pl
import pybigtools
import pytest

import fake
from template_mc.io import bed
from template_mc import pipeline, run_folder, stages
from template_mc.io.reference import read_intervals
from template_mc.method import tree as T
from template_mc.io.settings import Source, Tree, load

HERE = Path(__file__).resolve().parent


def run(settings_path: Path, **changes) -> tuple[pipeline.Context, dict]:
    """A run in-process; changes: {"method": {...}, "run": {...}} replace settings."""
    s = load(settings_path)
    for part, values in changes.items():
        s = dataclasses.replace(s, **{part: dataclasses.replace(getattr(s, part), **values)})
    logs: list[str] = []
    ctx = pipeline.Context(s, log=logs.append)
    nodes = pipeline.run(ctx)
    return ctx, {"nodes": nodes, "logs": logs}


@pytest.fixture(scope="module")
def atlas(tmp_path_factory) -> tuple[Path, pipeline.Context, dict]:
    folder = tmp_path_factory.mktemp("atlas")
    settings = fake.make(folder)
    ctx, info = run(settings)
    return folder, ctx, info


# ---- the embedding --------------------------------------------------------------------------------------------------
def test_run_folder(atlas) -> None:
    """The run folder: the cells table as given plus every cell's results; templates; links into the store."""
    folder, ctx, info = atlas
    out = folder / "runs" / "default"
    cells = pl.read_csv(out / "cells.tsv", separator="\t")
    given = pl.read_csv(folder / "cells_mt.tsv", separator="\t")
    assert cells.height == given.height and cells.columns[:given.width] == given.columns
    kept = int(np.load(ctx.store.folder(info["nodes"]["model"].key) / "kept.npy").sum())
    assert [c for c in cells.columns if c.startswith("axis")] == [f"axis{k + 1}" for k in range(kept)]
    assert set(cells["cluster"].drop_nulls()) == {"c1", "c2", "c3", "c4"}
    templates = pl.read_csv(out / "templates.tsv", separator="\t")
    assert templates["kept"].sum() == kept
    assert all((out / "stages" / name).resolve() == ctx.store.folder(node.key)
               for name, node in info["nodes"].items())


def test_lineages_separate(atlas) -> None:
    """The embedding tells the fake lineages apart: each cluster is mostly one lineage."""
    folder, _, _ = atlas
    cells = pl.read_csv(folder / "runs" / "default" / "cells.tsv", separator="\t").join(
        pl.read_csv(folder / "lineages.tsv", separator="\t"), on="cell_id")
    lineage = cells["group"].is_in(["l1", "l2"])
    purity = (pl.DataFrame({"cluster": cells["cluster"], "a": lineage}).group_by("cluster")
              .agg(share=pl.col("a").mean())["share"])
    assert ((purity > 0.9) | (purity < 0.1)).all()


def test_changed_setting_reuses_earlier_stages(atlas) -> None:
    """A new agreement cutoff redoes the model and what follows, and reuses every stage before it."""
    folder, _, first = atlas
    _, second = run(folder / "template_mc.toml", method={"agreement_min": 0.5}, run={"name": "strict"})
    a, b = first["nodes"], second["nodes"]
    for name in ("calls", "region_counts", "region_embedding", "pseudogroups", "profiles"):
        assert a[name].key == b[name].key and any(f"{name}: done before" in x for x in second["logs"])
    for name in ("model", "coefficients", "embedding", "clusters"):
        assert a[name].key != b[name].key


def test_coarser_bins(atlas) -> None:
    """bin_bp 400 pools the windows into fewer, larger bins than bin_bp 200, with the same calls per cell and the same
    reference CGs in all; a run with bin_bp 400 finishes."""
    folder, ctx, info = atlas
    from template_mc.calls.cache import Calls
    calls_folder = ctx.store.folder(info["nodes"]["calls"].key)
    fine, coarse = Calls(calls_folder, None, 200), Calls(calls_folder, None, 400)
    assert coarse.w.sum() == fine.w.sum() and len(coarse.w) < len(fine.w)
    for i in (0, 7, 100):
        (_, m1, n1), (idx, m2, n2) = fine.row(i), coarse.row(i)
        assert n1.sum() == n2.sum() and m1.sum() == m2.sum() and np.all(np.diff(idx) > 0)
    run(folder / "template_mc.toml", method={"bin_bp": 400}, run={"name": "bins400"})
    assert (folder / "runs" / "bins400" / "cells.tsv").exists()


# ---- cells and calls ------------------------------------------------------------------------------------------------
def test_duplicate_cells_stop(tmp_path) -> None:
    """Two rows naming the same h5 file and dataset are refused."""
    settings = fake.make(tmp_path, n_cells=48)
    t = pl.read_csv(tmp_path / "cells_mt.tsv", separator="\t")
    t = t.with_columns(pl.when(pl.int_range(pl.len()) == 1).then(pl.col("h5").first()).otherwise(pl.col("h5"))
                       .alias("h5"), dataset=pl.lit("/CG/cell0/1"))      # cells 0 and 1: one file, one dataset
    t.write_csv(tmp_path / "cells_mt.tsv", separator="\t")
    with pytest.raises(AssertionError, match="same cell"):
        pipeline.Context(load(settings))


def test_wrong_reference_stops(tmp_path) -> None:
    """A reference whose CGs are not where the h5 rows are (here: every CG moved 5 bp) stops the calls stage."""
    settings = fake.make(tmp_path, n_cells=48)
    z = np.load(tmp_path / "cpgs.npz")
    np.savez(tmp_path / "cpgs.npz", **{c: z[c] + 5 for c in z.files})
    with pytest.raises(AssertionError, match="land on a reference CG"):
        run(settings)


# ---- the feature tree -----------------------------------------------------------------------------------------------
def test_source_keeping_unlabeled_cgs() -> None:
    """A level keeping unlabeled CGs: labels with at least the minimum become children, the largest first; small
    labels are pooled into "other" when they reach the minimum together, else join the largest child; a node no
    label can split is frozen (not split by later such levels)."""
    # level 0: labels 0 (1000), 1 (600), 2 (150), 3 (150); level 1 inside label 0: 0 (900), 1 (100)
    codes = np.array([[0, 0], [0, 1], [1, 0], [2, 0], [3, 1]])
    n = np.array([900, 100, 600, 150, 150])
    nodes, assign = T.split_tree(codes, n, [["a", "b", "c", "d"], ["x", "y"]], [False, False], 300, ["s", "t"])
    labels = dict(zip(nodes["id"], nodes["label"]))
    assert [labels[int(v)] for v in assign[:, 0]] == ["a", "a", "b", "other (c, d)", "other (c, d)"]
    assert labels[int(assign[0, 1])] == "x (+ minor)" and assign[0, 1] == assign[1, 1]     # y (100) joins x
    assert labels[int(assign[2, 1])] == "x"               # b: its one level-1 label is a child of its own
    assert assign[3, 1] == assign[3, 0] == assign[4, 1]    # other (c, d): x and y have 150 each, so not split
    # nothing reaches the minimum: the node is frozen at every later level
    nodes, assign = T.split_tree(codes, n, [["a", "b", "c", "d"], ["x", "y"]], [False, False], 5000, ["s", "t"])
    assert (assign == 0).all()


def test_drop_unlabeled_source() -> None:
    """A drop_unlabeled level: none and labels below the minimum are dropped; a node with no label at the minimum is
    dropped; every leaf below holds one label. Levels keeping unlabeled CGs after it pool within one of its labels."""
    # level 0 drop_unlabeled (labels 0, 1, 2 and none), level 1 keeping unlabeled CGs (labels 0, 1)
    codes = np.array([[0, 0], [0, 1], [1, 0], [1, 1], [2, 0], [-1, 0]])
    n = np.array([500, 100, 300, 300, 50, 900])
    nodes, assign = T.split_tree(codes, n, [["m0", "m1", "m2"], ["e0", "e1"]], [True, False], 200, ["mod", "el"])
    leaf = assign[:, -1]
    assert leaf[4] == -1 and leaf[5] == -1                 # label 2 (50 CGs) and none are dropped
    assert leaf[0] == leaf[1] != -1                        # within m0, e1 (100) joins e0 as "+ minor"
    assert leaf[2] != leaf[3] and min(leaf[2], leaf[3]) >= 0   # within m1 both e0 and e1 have 300
    labels = dict(zip(nodes["id"], nodes["label"]))
    assert labels[int(leaf[0])] == "e0 (+ minor)"


def test_many_labels_keep_combinations_apart(tmp_path) -> None:
    """CGs that differ only in the first of five levels, under four later levels of 65,535 labels each, get leaves of
    their own (a mixed-radix int64 key of the combinations would overflow here: the first level's place value would
    be 65,536^4 = 2^64 = 0)."""
    cgs = {"chr1": np.array([0, 2, 4, 6], np.int64)}
    (tmp_path / "first.bed").write_text("chr1\t0\t4\tA\nchr1\t4\t8\tB\n")       # CGs 0, 2: A; 4, 6: B
    sources = {"first": Source("first", tmp_path / "first.bed")}
    for k in range(4):           # 65,535 labels: CGs 0 and 4 under label 0, CGs 2 and 6 under label 1, none elsewhere
        rows = ["chr1\t0\t1\tx0\nchr1\t4\t5\tx0\nchr1\t2\t3\tx1\nchr1\t6\t7\tx1\n"]
        rows += [f"chr1\t{100 + i}\t{101 + i}\tx{i}\n" for i in range(2, 65_535)]
        (tmp_path / f"many{k}.bed").write_text("".join(rows))
        sources[f"many{k}"] = Source(f"many{k}", tmp_path / f"many{k}.bed")
    tables = T.build(cgs, Tree(tuple(sources), 1, sources), {k: read_intervals(v.file) for k, v in sources.items()})
    leaf = tables["cg_labels"]["leaf"].to_list()
    assert len(set(leaf)) == 4                                     # every CG its own combination, its own leaf


def test_source_labels_are_its_file_prefixed_by_its_name(tmp_path) -> None:
    """A source reads one file: each CG takes the label of the interval holding it, written <source name>:<label>."""
    cgs = {"chr1": np.array([10, 20, 30, 40, 50], np.int64)}
    (tmp_path / "a.bed").write_text("chr1\t5\t25\tA\nchr1\t25\t45\tB\n")
    labels, codes = T.source_labels(cgs, "s", read_intervals(tmp_path / "a.bed"))
    assert [labels[c] if c >= 0 else "none" for c in codes] == ["s:A", "s:A", "s:B", "s:B", "none"]


def test_tree_run(tmp_path) -> None:
    """A run whose region sets come from a tree: a drop_unlabeled source of lineage regions, a source of 50 kb blocks keeping unlabeled CGs;
    the region sets are the leaves, cover only labelled CGs, do not overlap, and the run finishes."""
    settings = fake.make(tmp_path)
    with open(tmp_path / "lineage.bed", "w") as f:            # the fake's lineage regions: 10 kb blocks r % 3 == 0
        f.write("track name=lineage\n# made by: hand\n")      # header lines, as the BED specification allows
        for c in fake.CHROMS:
            for a in range(0, fake.LENGTH, 30_000):
                f.write(f"{c}\t{a}\t{a + 10_000}\tlineage\n")
    with open(tmp_path / "blocks.bed", "w") as f:
        for c in fake.CHROMS:
            for a in range(0, fake.LENGTH, 50_000):
                f.write(f"{c}\t{a}\t{a + 50_000}\tb{(a // 50_000) % 3}\n")
    text = settings.read_text().replace('region_sets = "windows.bed"\n', "") + """
[tree]
order = ["lineage", "blocks"]
min_cgs = 200
[tree.sources.lineage]
drop_unlabeled = true
file = "lineage.bed"
[tree.sources.blocks]
file = "blocks.bed"
"""
    path = tmp_path / "tree.toml"
    path.write_text(text)
    ctx, info = run(path)
    tf = ctx.store.folder(info["nodes"]["tree"].key)
    leaves = pl.read_csv(tf / "leaves.tsv", separator="\t")
    assert leaves.height == 3 and all(p.startswith("lineage:lineage > ") for p in leaves["path"])
    cg = pl.read_parquet(tf / "cg_labels.parquet")
    assert (cg.filter(pl.col("leaf") >= 0)["lineage"] >= 0).all()          # only labelled CGs in region sets
    sets = bed.read(tf / "region_sets.bed")
    assert sets.intervals.filter(pl.col("start") < pl.col("end").shift(1).over("chrom")).height == 0
    assert sets.comments[0].startswith("made by: template-mC, stage tree")
    assert f"stage key: {info['nodes']['tree'].key}" in sets.comments
    assert "input source lineage > made by: hand" in sets.comments
    assert (tmp_path / "runs" / "default" / "cells.tsv").exists()
    # the run folder has the tree for genome browsers: one bigBed (BED9) per level, the last one the region sets
    folder = tmp_path / "runs" / "default" / "tree"
    joint = pybigtools.open(str(folder / "tracks" / "region_sets.bb"))
    assert "table bed9" in joint.sql()
    records = [(c, *r) for c in fake.CHROMS for r in joint.records(c)]
    assert sorted((c, s, e) for c, s, e, *_ in records) == sorted(
        (c, s, e) for c, s, e, _ in sets.intervals.iter_rows())          # the same intervals as region_sets.bed
    assert {r[3].rsplit("|", 1)[1] for r in records} == {f"leaf{k}" for k in range(3)}
    assert all(r[3].startswith("lineage|b") and ":" not in r[3] for r in records)   # labels in order, no prefixes
    # a level track: the level's own labels only, adjacent CGs with one label merged into one item
    level2 = bed.read(folder / "bed" / "level2_blocks.bed.gz")
    assert set(level2.intervals["label"]) == {"b0", "b1", "b2"}
    assert level2.intervals.height <= len(records)
    assert set(bed.read(folder / "bed" / "level1_lineage.bed.gz").intervals["label"]) == {"lineage"}
    # one file with every track, for a single upload
    lines = gzip.open(folder / "all_tracks.bed.gz", "rt").read().splitlines()
    assert sum(x.startswith("track ") for x in lines) == 3
    assert "lineage:lineage" in (folder / "tree.txt").read_text()
    assert (folder / "igv_session.xml").read_text().count("<Resource ") == 3
    assert not (folder / "hub.txt").exists()                     # no genome name given


def test_tree_command_alone(tmp_path) -> None:
    """template-mc tree builds the same tree stage as a run, without a cells table; the run then reuses it."""
    settings = fake.make(tmp_path)
    (tmp_path / "blocks.bed").write_text("".join(f"{c}\t{a}\t{a + 50_000}\tb{(a // 50_000) % 3}\n"
                                                 for c in fake.CHROMS for a in range(0, fake.LENGTH, 50_000)))
    text = settings.read_text().replace('region_sets = "windows.bed"\n', "") + """
[tree]
order = ["blocks"]
min_cgs = 200
[tree.sources.blocks]
file = "blocks.bed"
"""
    alone = tmp_path / "alone.toml"
    alone.write_text("\n".join(x for x in text.splitlines() if not x.startswith("cells =")) + "\n")
    s = load(alone)
    assert s.data.cells is None
    logs: list[str] = []
    stage = pipeline.build_tree(s, log=logs.append)
    run_folder.export_tree(s, pipeline.tree_node(s), stage, tmp_path / "view", genome="hg38", log=logs.append)
    view = tmp_path / "view"
    assert (view / "tracks" / "level1_blocks.bb").exists() and (view / "tree.txt").exists()
    # the chromosome sizes are [data] chrom_sizes; other sizes given make the files again
    assert (view / "chrom.sizes").read_text() == "".join(f"{c}\t{fake.LENGTH}\n" for c in fake.CHROMS)
    (tmp_path / "other.sizes").write_text("".join(f"{c}\t{fake.LENGTH + 5}\n" for c in fake.CHROMS))
    logs.clear()
    run_folder.export_tree(s, pipeline.tree_node(s), stage, view, genome="hg38",
                         chrom_sizes_file=tmp_path / "other.sizes", log=logs.append)
    assert not any("up to date" in x for x in logs) and "1000005" in (view / "chrom.sizes").read_text()
    hub = (view / "hub.txt").read_text()
    assert "genome hg38" in hub and hub.count("bigDataUrl tracks/") == 2 and "useOneFile on" in hub
    with pytest.raises(AssertionError, match="cells is required"):
        pipeline.Context(s)
    full = tmp_path / "full.toml"
    full.write_text(text)
    ctx, info = run(full)
    assert info["nodes"]["tree"].key == pipeline.tree_node(s).key
    assert any(x.startswith("tree: done before") for x in info["logs"])


def test_bad_fold_stops(tmp_path) -> None:
    """Every cell needs a fold of 0 or 1."""
    settings = fake.make(tmp_path, n_cells=48)
    t = pl.read_csv(tmp_path / "cells_mt.tsv", separator="\t")
    t.with_columns(fold=pl.when(pl.int_range(pl.len()) == 3).then(2).otherwise(pl.col("fold"))).write_csv(
        tmp_path / "cells_mt.tsv", separator="\t")
    with pytest.raises(AssertionError, match="must be 0 or 1"):
        pipeline.Context(load(settings))


def test_unknown_split_stops(tmp_path) -> None:
    """The split column holds only train, test or holdout."""
    settings = fake.make(tmp_path, n_cells=48)
    t = pl.read_csv(tmp_path / "cells_mt.tsv", separator="\t")
    t.with_columns(split=pl.when(pl.int_range(pl.len()) == 5).then(pl.lit("learn")).otherwise(pl.col("split"))
                   ).write_csv(tmp_path / "cells_mt.tsv", separator="\t")
    with pytest.raises(AssertionError, match="must be one of train, test, holdout"):
        pipeline.Context(load(settings))


def test_one_based_positions(tmp_path) -> None:
    """Tables whose positions count from 1 fail the reference check, and read correctly with position_base = 1."""
    import h5py
    settings = fake.make(tmp_path, n_cells=48)
    for f in (tmp_path / "wells").rglob("*.h5"):
        with h5py.File(f, "r+") as h5:
            cg = h5["CG"]
            assert isinstance(cg, h5py.Group), "the fake's cells are groups under /CG"
            for name in cg:
                table = h5[f"CG/{name}/1"]
                assert isinstance(table, h5py.Dataset), "a cell's calls are a table"
                d = table[()]
                d["pos"] += 1
                table[...] = d
    with pytest.raises(AssertionError, match="land on a reference CG"):
        run(settings)
    ctx, info = run(settings, data={"position_base": 1}, run={"name": "one_based"})
    z = np.load(ctx.store.folder(info["nodes"]["calls"].key) / "cells.npz")
    assert z["matched"].sum() == z["rows"].sum() > 0


def test_region_sets_on_other_chromosome_names_stop(tmp_path) -> None:
    """A region-set table whose chromosome names match none of the reference's stops with both sets of names."""
    settings = fake.make(tmp_path, n_cells=48)
    (tmp_path / "windows.bed").write_text("1\t0\t20000\ta\n2\t0\t20000\tb\n")
    with pytest.raises(AssertionError, match=r"no reference CG lies in a region set; its chromosomes are \['1', '2'\]"):
        run(settings)


def test_result_column_names_are_refused(tmp_path) -> None:
    """A cells table that already has a column the run adds (here t1, as in a run's cells.tsv) is refused up front."""
    settings = fake.make(tmp_path, n_cells=48)
    t = pl.read_csv(tmp_path / "cells_mt.tsv", separator="\t")
    t.with_columns(t1=pl.lit(0.5)).write_csv(tmp_path / "cells_mt.tsv", separator="\t")
    with pytest.raises(AssertionError, match=r"columns \['t1'\] have the names of columns a run adds"):
        pipeline.Context(load(settings))


def test_rows_without_reads_are_not_calls() -> None:
    """amethyst.binary: a CG whose rows have no reads (c = t = 0) gives no call; others agree or are dropped."""
    from template_mc.calls.amethyst import binary
    cg, m = binary(np.array([3, 3, 5, 7, 7]), np.array([0, 0, 2, 1, 0]), np.array([0, 0, 2, 1, 1]))
    assert cg.tolist() == [5] and m.tolist() == [1]


def test_store_clean(tmp_path) -> None:
    """clean removes stage folders not kept and every unfinished .part folder (even of a kept key), and leaves other
    files alone."""
    from template_mc.io.store import Store
    for name in ("calls/calls-a", "calls/calls-a.part", "calls/calls-b", "calls/calls-c.part"):
        (tmp_path / name).mkdir(parents=True)
    (tmp_path / "calls" / "notes.txt").write_text("x")
    assert sorted(Store(tmp_path).clean({"calls-a"})) == ["calls-a.part", "calls-b", "calls-c.part"]
    assert sorted(p.name for p in (tmp_path / "calls").iterdir()) == ["calls-a", "notes.txt"]


def _read_shared(i: int) -> float:
    from template_mc.util.workers import STATE
    return float(STATE["table"][i].sum())


def _write_shared(i: int) -> None:
    from template_mc.util.workers import STATE
    STATE["out"][i] = i + 1


def test_workers_share_files(tmp_path) -> None:
    """Workers (started from a forkserver) open memory-mapped arrays by path, transposed views included, and write
    into Writable files; one worker runs the same tasks in this process."""
    import os
    from template_mc.util.workers import THREAD_VARIABLES, OnDisk, Workers, Writable, _whole_file
    unset = [v for v in THREAD_VARIABLES if v not in os.environ]
    np.save(tmp_path / "t.npy", np.arange(12, dtype=np.float64).reshape(3, 4))
    table = np.load(tmp_path / "t.npy", mmap_mode="r").T                  # 4 x 3, a view of the file
    assert _whole_file(table) == OnDisk(str(tmp_path / "t.npy"), True)
    want = [float(table[i].sum()) for i in range(4)]
    for n in (1, 2):
        out = np.lib.format.open_memmap(tmp_path / f"o{n}.npy", "w+", np.int64, (4,))
        out.flush()
        with Workers(n, {"table": table, "out": Writable(str(tmp_path / f"o{n}.npy"))}) as pool:
            assert pool.map(_read_shared, [(i,) for i in range(4)]) == want
            pool.map(_write_shared, [(i,) for i in range(4)])
        assert np.load(tmp_path / f"o{n}.npy").tolist() == [1, 2, 3, 4]
    assert all(v not in os.environ for v in unset)          # set for the workers only, not in this process


# ---- the h5 passes, worker counts, profiles, interrupted runs -------------------------------------------------------
def test_h5_chunks_keep_every_worker_busy() -> None:
    """A chunk of an h5 pass holds JOBS_PER_WORKER jobs per worker even when all its cells come from one h5 file
    (the usual layout: one file's cells listed together)."""
    from template_mc.calls import amethyst
    from template_mc.util.workers import Workers

    class Recorder(Workers):                          # a stand-in pool: records the jobs, runs nothing
        jobs: list = []

        def __init__(self) -> None:                   # no worker processes and no shared state
            pass

        def map(self, fn, args):
            self.jobs = list(args)
            return [[(row, None) for row, _ in job[1]] for _, job in self.jobs]

    for workers in (1, 8, 32):
        chunk = amethyst.chunk_cells(workers, 256)
        assert chunk >= 256 and chunk >= amethyst.JOBS_PER_WORKER * amethyst.JOB_CELLS * workers
        rows = list(range(chunk))
        pool = Recorder()
        amethyst.map_cells(pool, lambda *_: None, rows, ["one.h5"] * chunk, [f"/CG/c{i}/1" for i in rows])
        assert len(pool.jobs) >= amethyst.JOBS_PER_WORKER * workers


def test_results_are_the_same_on_any_number_of_workers(tmp_path, monkeypatch) -> None:
    """A run on 1 worker and on 3 workers gives identical stage outputs: the breaks' pooled levels and breaks, the
    calls cache, the region counts, the profiles and the coefficients. Small jobs (4 cells) and chunks (8 cells) make
    each h5 pass many chunks of many jobs."""
    from template_mc.calls import amethyst
    from template_mc.calls import cache
    monkeypatch.setattr(amethyst, "JOB_CELLS", 4)
    monkeypatch.setattr(amethyst, "JOBS_PER_WORKER", 1)
    monkeypatch.setattr(cache, "CHUNK", 8)
    monkeypatch.setattr(amethyst, "POOL_CHUNK", 8)
    folders = {}
    for workers in (1, 3):
        (tmp_path / f"w{workers}").mkdir()
        settings = fake.make(tmp_path / f"w{workers}", n_cells=48)
        ctx, info = run(settings, run={"workers": workers})
        folders[workers] = {name: ctx.store.folder(node.key) for name, node in info["nodes"].items()}
    files = {"breaks": ["breaks.npz"], "calls": ["bins/indptr.npy", "bins/index.npy", "bins/m.npy", "bins/n.npy",
                                                 "cells.npz"],
             "region_counts": ["counts_m.npy", "counts_n.npy"],
             "profiles": ["fold0_m.npy", "fold0_n.npy", "fold1_m.npy", "fold1_n.npy", "columns.npy"],
             "coefficients": ["coefficients.npy", "levels.npy", "status.npy"]}
    for stage, names in files.items():
        for name in names:
            a, b = np.load(folders[1][stage] / name), np.load(folders[3][stage] / name)
            for key in (a.files if name.endswith(".npz") else [None]):
                x, y = (a, b) if key is None else (a[key], b[key])
                assert np.array_equal(x, y), f"{stage}/{name} {key or ''} differs between 1 and 3 workers"


def test_wrong_reference_stops_after_the_first_chunk(tmp_path, monkeypatch) -> None:
    """The reference check runs on the first chunk of cells, before the rest of the h5 files are read."""
    from template_mc.calls import cache
    settings = fake.make(tmp_path, n_cells=48)
    z = np.load(tmp_path / "cpgs.npz")
    np.savez(tmp_path / "cpgs.npz", **{c: z[c] + 5 for c in z.files})
    monkeypatch.setattr(cache, "CHUNK", 8)                 # chunks of 8 cells
    monkeypatch.setattr(cache.amethyst, "JOBS_PER_WORKER", 1)
    monkeypatch.setattr(cache.amethyst, "JOB_CELLS", 4)
    read = []                                              # the calls stage's chunks
    real = cache.amethyst.map_cells
    monkeypatch.setattr(cache.amethyst, "map_cells", lambda pool, fn, rows, *a: (
        read.append(rows) if fn is cache._cell else None) or real(pool, fn, rows, *a))
    with pytest.raises(AssertionError, match="of the first 8 cells land on a reference CG"):
        run(settings, run={"workers": 1})
    assert len(read) == 1                                  # one chunk read, not six


def test_windows_with_many_cgs_widen_the_counts(tmp_path) -> None:
    """[windows] bp large enough for a window to hold more than 255 reference CGs: the cache stores m and n as uint16
    (no overflow), and every cell keeps all its calls."""
    from template_mc.calls import cache
    from template_mc.method import windows as W
    s = load(fake.make(tmp_path, n_cells=48))
    ctx = pipeline.Context(s, log=lambda _: None)
    assert cache.count_dtype(np.array([3, 255])) == np.uint8 and cache.count_dtype(np.array([256])) == np.uint16
    h5, datasets = ctx.cells[s.data.h5].to_list(), ctx.cells[s.data.dataset].to_list()
    totals = {}
    for bp in (200, 100_000):                              # 100 kb windows hold about 600 CGs each
        bins = W.window_bins(ctx.cgs, {}, bp)
        out = tmp_path / f"cache{bp}"
        out.mkdir()
        cache.build(h5, datasets, ctx.cgs, bins, out, min_match=0.9, workers=1, base=0, log=lambda _: None)
        indptr, _, m, n = cache.entries(out)
        assert n.dtype == (np.uint8 if bp == 200 else np.uint16)
        totals[bp] = np.add.reduceat(n.astype(np.int64), indptr[:-1])
    assert int(totals[100_000].max()) > 255 and np.array_equal(totals[200], totals[100_000])


def test_profiles_are_sums_of_the_cells_calls(atlas, tmp_path, monkeypatch) -> None:
    """Each stored profile row is its pseudogroup's train cells' calls in that fold, summed per bin; the same holds
    when the tables are forced to uint32."""
    folder, ctx, info = atlas
    node = info["nodes"]["profiles"]
    pb = ctx.store.folder(node.key)
    calls = pipeline.outputs(ctx, info["nodes"], "calls", stages.CallsCache).bins(ctx.s.run.partition, ctx.s.run.half,
                                                                                 ctx.s.method.bin_bp)
    groups = pipeline.outputs(ctx, info["nodes"], "pseudogroups", stages.Pseudogroups).pseudogroups
    names = np.load(pb / "columns.npy")
    fold = ctx.cells[ctx.s.design.fold].to_numpy()

    def direct(f: int, k: int) -> tuple[np.ndarray, np.ndarray]:
        m, n = np.zeros(len(calls.w), np.int64), np.zeros(len(calls.w), np.int64)
        for i in np.flatnonzero(ctx.learns & (fold == f) & (groups == names[k])):
            idx, mi, ni = calls.row(int(i))
            m[idx] += mi.astype(np.int64)
            n[idx] += ni.astype(np.int64)
        return m, n

    for f in (0, 1):
        for k in (0, len(names) - 1):                      # the largest and the smallest pseudogroup
            m, n = direct(f, k)
            assert n.sum() > 0
            assert np.array_equal(np.load(pb / f"fold{f}_m.npy")[k], m)
            assert np.array_equal(np.load(pb / f"fold{f}_n.npy")[k], n)
    from template_mc.method import profiles
    monkeypatch.setattr(profiles, "count_type", lambda *_: np.uint32)
    st = stages.STAGES["profiles"]
    st.fn(ctx, stages.settings_of(st, ctx.s), tmp_path, **{r: stages.STAGES[r].makes.open(ctx.store.folder(k))
                                                           for r, k in node.inputs.items()})
    for f in (0, 1):
        for what in ("m", "n"):
            wide = np.load(tmp_path / f"fold{f}_{what}.npy")
            assert wide.dtype == np.uint32 and np.array_equal(wide, np.load(pb / f"fold{f}_{what}.npy"))


def test_interrupted_run_is_made_again(tmp_path, monkeypatch) -> None:
    """A stage that fails leaves no finished folder, only <key>.part; the next run redoes it from the start, reuses
    the stages before it, and leaves no .part folder."""
    settings = fake.make(tmp_path, n_cells=48)
    import dataclasses
    real = stages.STAGES["model"]

    def fails(env, p, out, **inputs):
        (out / "half_written.npy").write_text("x")
        raise KeyboardInterrupt                            # e.g. Ctrl-C in the middle of the stage

    monkeypatch.setitem(stages.STAGES, "model", dataclasses.replace(real, fn=fails))
    with pytest.raises(KeyboardInterrupt):
        run(settings)
    s = load(settings)
    ctx = pipeline.Context(s, log=lambda _: None)
    key = pipeline.plan(s, ctx.cells)["model"].key
    part = ctx.store.folder(key).with_name(key + ".part")
    assert not ctx.store.done(key) and (part / "half_written.npy").exists()
    monkeypatch.setitem(stages.STAGES, "model", real)
    _, info = run(settings)
    assert ctx.store.done(key) and not part.exists()
    assert not (ctx.store.folder(key) / "half_written.npy").exists()
    assert any("profiles: done before" in x for x in info["logs"])
    assert not any("model: done before" in x for x in info["logs"])


def test_stage_links_leave_other_entries(atlas) -> None:
    """write_stage_links replaces old links but leaves anything else in stages/ alone."""
    folder, ctx, info = atlas
    out = folder / "runs" / "default"
    (out / "stages" / "my_notes").mkdir()
    (out / "stages" / "gone").symlink_to(folder)           # a link left by an earlier run: removed
    run_folder.write_stage_links(out, {name: ctx.store.folder(n.key) for name, n in info["nodes"].items()})
    assert (out / "stages" / "my_notes").is_dir() and not (out / "stages" / "gone").is_symlink()
    (out / "stages" / "my_notes").rmdir()


def test_too_many_pseudogroups_stop_before_any_stage(tmp_path) -> None:
    """More pseudogroups than train cells stops the run before the h5 files are read."""
    settings = fake.make(tmp_path, n_cells=48)
    with pytest.raises(AssertionError, match="pseudogroups = 1000, but the run has only"):
        run(settings, method={"pseudogroups": 1000})
    assert not (tmp_path / "store").exists() or not any((tmp_path / "store").rglob("done"))
