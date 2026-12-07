"""Tests of the benchmarks (benchmark.py, benchmarks/*.py) on the fake atlas, and of chromosome naming and halves."""
import numpy as np
import polars as pl
import pytest

import fake
from template_mc.judge import benchmark
from template_mc.io.partition import first_half
from template_mc.io.reference import load_cgs
from template_mc.io.settings import Settings, load

CUSTOM = '''import json, sys
context = json.loads(open(sys.argv[1]).read())
with open(sys.argv[2], "w") as f:
    f.write("benchmark\\tmetric\\tvalue\\tn\\tnote\\n")
    f.write(f"mine\\taxes\\t{len(context['axes'])}\\t0\\ta user's own script\\n")
'''


def benchmark_settings(tmp_path, extra: str = "", blocks: bool = False) -> Settings:
    """The fake atlas: unit = embryo (prep x timepoint), plates inside embryos, lineage labels; plus a user's script
    and a script that fails; with blocks, a partition of 100 kb blocks (blocks.bed)."""
    path = fake.make(tmp_path, n_cells=192)
    if blocks:
        from template_mc.io.partition import build
        rows = build("blocks", tmp_path / "cpgs.npz", list(fake.CHROMS), tmp_path / "chrom.sizes", block_bp=100_000)
        (tmp_path / "blocks.bed").write_text("".join(f"{c}\t{s}\t{e}\t{h}\n" for c, s, e, h in rows))
    cells = pl.read_csv(tmp_path / "cells_mt.tsv", separator="\t")
    groups = pl.read_csv(tmp_path / "lineages.tsv", separator="\t")
    cells.join(groups, on="cell_id").with_columns(embryo=pl.format("e{}_{}", "Prep", "TimePoint")).write_csv(
        tmp_path / "cells_mt.tsv", separator="\t")
    (tmp_path / "mine.py").write_text(CUSTOM)
    (tmp_path / "broken.py").write_text("raise RuntimeError('this script is broken')\n")
    text = path.read_text().replace(fake.ONE_HALF, "") + f"""
[benchmark]
unit = "embryo"
condition = ["TimePoint"]
within_unit = ["plate"]
between_unit = ["Prep"]
labels = ["group"]
neighbours = 10
scripts = ["mine.py", "broken.py"]
{extra}
"""
    path.write_text(text)
    return load(path)


def test_benchmark_runs(tmp_path) -> None:
    s = benchmark_settings(tmp_path, 'partitions = ["halves.bed"]')
    logs: list[str] = []
    out = benchmark.run(s, log=logs.append)
    long = pl.read_csv(out / "benchmarks.tsv", separator="\t")
    assert set(long["run"]) == {"default", "default__seed1"}                     # twins are inputs, not judged
    for name in ("default__halves_1", "default__halves_2", "default__seed1__halves_1", "default__seed1__halves_2"):
        assert (tmp_path / "runs" / name / "cells.tsv").exists()
    base = {r["metric"]: r["value"] for r in long.filter(pl.col("run") == "default").iter_rows(named=True)}
    # the fake: lineages differ strongly, plates and timepoints not at all
    assert base["group: same label ratio"] > 1.5
    assert 0.7 < base["plate: mixing ratio"] < 1.3
    assert 0.7 < base["other units, other Prep: ratio"] < 1.3                 # one ratio per between-unit factor
    assert "other units, same Prep: ratio within state (group)" in base
    assert base["halves: twin neighbour overlap ratio, all pool cells"] > 2
    # neighbours from one half share their departures on the other half beyond any cells of their embryo (the fake's
    # lineages); judged cells spread like train cells
    assert base["halves: shared departures excess, within unit"] > 1.05
    assert base["halves: shared departures excess, within unit: neighbours"] > base[
        "halves: shared departures excess, within unit: random"]
    assert 1 <= base["spread against train cells ratio"] < 1.5
    assert base["axes"] > 0                                                       # the user's own script
    broken = long.filter(pl.col("benchmark") == "broken")
    assert broken.height == 2 and broken["note"][0].startswith("failed")         # recorded; others still ran
    summary = pl.read_csv(out / "summary.tsv", separator="\t")
    assert {"default", "default__seed1", "floor_log"} <= set(summary.columns)
    # a second call judges again without running anything
    logs.clear()
    benchmark.run(s, log=logs.append)
    assert not any(x.startswith("benchmark: running") for x in logs)


def test_plain_run_is_judged_in_full(tmp_path) -> None:
    """template-mc run with a [benchmark]: every metric, partition twins included (made by the run itself); the twins
    are plain runs, not judged themselves; a run on one half has no twins of its own."""
    from template_mc import pipeline
    s = benchmark_settings(tmp_path, 'seed_floor = false\npartitions = ["halves.bed", "blocks.bed"]',
                           blocks=True)
    benchmark.run_and_judge(pipeline.Context(s, log=lambda _: None))
    t = pl.read_csv(tmp_path / "runs" / "default" / "benchmarks" / "benchmarks.tsv", separator="\t")
    held = {m: v for m, v in t.filter(pl.col("benchmark") == "held_out_genome").select("metric", "value").iter_rows()}
    assert held["halves: twin neighbour overlap ratio, all pool cells"] > 2
    assert held["blocks: twin neighbour overlap ratio, all pool cells"] > 2
    assert not (tmp_path / "runs" / "default__halves_1" / "benchmarks").exists()
    assert not benchmark.twins_of(benchmark.renamed(s, "x", partition=tmp_path / "halves.bed", half=1))


def test_chromosome_names(tmp_path) -> None:
    # Ensembl naming is found by default; other naming must be listed
    # (the ignores on np.savez: numpy's stubs read its **kwargs as allow_pickle)
    ens = {"1": np.arange(3), "2": np.arange(3), "10": np.arange(3), "X": np.arange(3)}
    np.savez(tmp_path / "ens.npz", **ens)  # pyright: ignore[reportArgumentType]
    assert list(load_cgs(tmp_path / "ens.npz")) == ["1", "2", "10"]
    fly = {"2L": np.arange(3), "2R": np.arange(3), "3L": np.arange(3)}
    np.savez(tmp_path / "fly.npz", **fly)  # pyright: ignore[reportArgumentType]
    with pytest.raises(AssertionError, match="give the chromosomes to use"):
        load_cgs(tmp_path / "fly.npz")
    assert list(load_cgs(tmp_path / "fly.npz", ["2L", "2R", "3L"])) == ["2L", "2R", "3L"]
    # halves by size: the 1st, 3rd, 5th... largest and the 2nd, 4th...; ties in the given order
    names = ["2L", "2R", "3L", "3R", "4"]
    sizes = {"2L": 23_500_000, "2R": 25_300_000, "3L": 28_100_000, "3R": 32_100_000, "4": 1_300_000}
    first = first_half(names, sizes)                  # ranks: 3R, 3L, 2R, 2L, 4
    assert first.tolist() == [False, True, False, True, True]          # half 1: 2R, 3R, 4
    hg38 = {"chr10": 133_797_422, "chr11": 135_086_622, "chr12": 133_275_309}
    assert first_half(list(hg38), hg38).tolist() == [False, True, True]  # half 1: chr11, chr12 (not by number)
    with pytest.raises(AssertionError, match="no values .sizes, CG counts or gene coverage. for chromosomes"):
        first_half(names, {"2L": 1})


def test_partition_builders(tmp_path) -> None:
    """template-mc-regions partition: whole chromosomes ranked by size, CGs (a FASTA) or gene coverage (a GTF), or as
    a table assigns them; or alternating blocks. A partition file is checked when read."""
    from template_mc.io import partition
    names = ["chr1", "chr2", "chr3", "chr4"]
    sizes = tmp_path / "sizes"
    sizes.write_text("chr1\t100\nchr2\t400\nchr3\t300\nchr4\t200\n")                 # ranks 4, 1, 2, 3
    # (the ignore: numpy's stubs read the **kwargs of savez as its allow_pickle)
    np.savez(tmp_path / "ref.npz", **{c: np.arange(0, 40, 4) for c in names})  # pyright: ignore[reportArgumentType]

    def halves(rows):
        return [h for _, _, _, h in rows]
    assert halves(partition.build("size", tmp_path / "ref.npz", names, sizes)) == ["2", "1", "2", "1"]
    assert partition.build("size", tmp_path / "ref.npz", names, sizes)[1] == ("chr2", 0, 400, "1")
    # CGs: chr1 40, chr2 10, chr3 30, chr4 20 (half 1: chr1 and chr4)
    fa = tmp_path / "g.fa"
    fa.write_text("".join(f">{c}\n{'CGAT' * n}\n" for c, n in zip(names, (40, 10, 30, 20))))
    assert halves(partition.build("cgs", tmp_path / "ref.npz", names, sizes, fa)) == ["1", "2", "2", "1"]
    # genes: chr2 covered most (two overlapping genes merge), then chr3, chr1, chr4; GTF names 1, 2... match chr1...
    gtf = tmp_path / "g.gtf"
    rows = [("2", 100, 5000, "a"), ("2", 4000, 9000, "b"), ("3", 100, 6000, "c"), ("1", 100, 3000, "d"),
            ("4", 100, 1000, "e")]
    attrs = 'gene_id "{g}"; transcript_id "{g}.1"; gene_name "{g}"; gene_type "protein_coding";'
    gtf.write_text("".join(f"{c}\tx\t{kind}\t{s}\t{e}\t.\t+\t.\t{attrs.format(g=g)}\n"
                           for c, s, e, g in rows for kind in ("gene", "transcript", "exon")))
    assert halves(partition.build("genes", tmp_path / "ref.npz", names, sizes, gtf)) == ["1", "1", "2", "2"]
    tab = tmp_path / "halves.tsv"
    tab.write_text("chromosome\thalf\nchr1\t2\nchr2\todd\nchr3\tfirst\nchr4\teven\n")
    assert halves(partition.build("table", tmp_path / "ref.npz", names, sizes, tab)) == ["2", "1", "1", "2"]
    # blocks of 150 bp, alternating along the genome: chr2 (400 bp) is 3 blocks, the count runs on across chromosomes
    blocks = partition.build("blocks", tmp_path / "ref.npz", names, sizes, block_bp=150)
    assert [(c, s, e, h) for c, s, e, h in blocks if c in ("chr1", "chr2")] == [
        ("chr1", 0, 100, "1"), ("chr2", 0, 150, "2"), ("chr2", 150, 300, "1"), ("chr2", 300, 400, "2")]
    # reading: halves of positions; bad labels and overlaps stop
    (tmp_path / "p.bed").write_text("chr1\t0\t50\t1\nchr1\t50\t100\t2\n")
    part = partition.read(tmp_path / "p.bed")
    assert partition.halves_at(part, "chr1", np.array([0, 49, 50, 99, 100])).tolist() == [1, 1, 2, 2, 0]
    (tmp_path / "bad.bed").write_text("chr1\t0\t50\t1\nchr1\t40\t100\t2\n")
    with pytest.raises(AssertionError, match="overlapping"):
        partition.read(tmp_path / "bad.bed")
    (tmp_path / "bad2.bed").write_text("chr1\t0\t50\todd\n")
    with pytest.raises(AssertionError, match="1 or 2"):
        partition.read(tmp_path / "bad2.bed")


def test_run_on_one_half(tmp_path) -> None:
    """[run] partition and half: the run sees only that half's windows, shares the calls cache with a run on
    everything and with the other half, and its keys name the partition and half. The two halves' region counts add
    up to a run's on everything, as the partition covers every chromosome."""
    import dataclasses
    from template_mc import pipeline, stages
    path = fake.make(tmp_path, n_cells=96)
    s = load(path)
    ctx = pipeline.Context(s, log=lambda _: None)
    nodes = benchmark.run_and_judge(ctx)
    calls = pipeline.outputs(ctx, nodes, "calls", stages.CallsCache).bins(s.run.partition, s.run.half)
    assert {calls.chromosomes[c] for c in np.unique(calls.bin_chrom)} == {"chr1", "chr3"}
    s_all = dataclasses.replace(s, run=dataclasses.replace(s.run, partition=None, half=None,
                                                                             name="all"))
    s_two = dataclasses.replace(s, run=dataclasses.replace(s.run, half=2, name="two"))
    p1, pa, p2 = nodes, pipeline.plan(s_all, ctx.cells), pipeline.plan(s_two, ctx.cells)
    assert p1["calls"].key == pa["calls"].key == p2["calls"].key                    # one cache for every part
    assert len({p1["region_counts"].key, p2["region_counts"].key, pa["region_counts"].key}) == 3
    assert p1["profiles"].key != p2["profiles"].key and pa["profiles"].data["genome"] is None
    every, two = (benchmark.run_and_judge(pipeline.Context(x, log=lambda _: None)) for x in (s_all, s_two))

    def counts(folder_nodes):
        folder = ctx.store.folder(folder_nodes["region_counts"].key)
        return np.load(folder / "counts_m.npy"), np.load(folder / "counts_n.npy")
    (m1, n1), (m2, n2), (m, n) = counts(p1), counts(two), counts(every)
    assert n1.sum() > 0 and n2.sum() > 0
    assert np.array_equal(n1 + n2, n) and np.array_equal(m1 + m2, m)


def test_the_split_column_is_named_by_the_settings(tmp_path) -> None:
    """[design] split names the split column: judging, split cells and plots use it, not a column called split."""
    from template_mc import pipeline
    s = benchmark_settings(tmp_path, 'seed_floor = false\nsplit_cells = ["window"]\nsplit_cells_n = 20')
    cells = pl.read_csv(tmp_path / "cells_mt.tsv", separator="\t")
    cells.rename({"split": "role"}).write_csv(tmp_path / "cells_mt.tsv", separator="\t")
    text = s.path.read_text().replace('scripts = ["mine.py", "broken.py"]\n', "")
    text = text.replace("[design]\n", '[design]\nsplit = "role"\n').replace("clusters = 4\n",
                                                                           'clusters = 4\numap = true\numap_colors = ["plate"]\n')
    s.path.write_text(text)
    s = load(s.path)
    benchmark.run_and_judge(pipeline.Context(s, log=lambda _: None))
    folder = tmp_path / "runs" / "default"
    t = pl.read_csv(folder / "benchmarks" / "benchmarks.tsv", separator="\t")
    values = dict(zip(t["metric"], t["value"]))
    assert values["group: same label ratio"] > 1.5 and values["partner ratio, all"] > 1
    judged = pl.read_csv(folder / "benchmarks" / "cells.tsv", separator="\t")
    assert set(judged.filter(pl.col("kind") == "cell")["split"]) == {"train", "test"}
    # the judging is in the store: judged again it is found, not made; a changed [benchmark] setting makes the metrics again
    import json
    keys = json.loads((folder / "benchmarks" / "judged.json").read_text())["stages"]
    assert set(keys) == {"split_cells", "judged"} and (folder / "benchmarks" / "benchmarks.tsv").is_symlink()
    logs: list[str] = []
    again = benchmark.judge(s, log=logs.append)
    assert any("judged done before" in x for x in logs) and any("split_cells done before" in x for x in logs)
    assert again["value"].to_list() == pytest.approx(t["value"].to_list(), nan_ok=True)
    import dataclasses
    assert s.benchmark is not None
    logs.clear()
    benchmark.judge(dataclasses.replace(s, benchmark=dataclasses.replace(s.benchmark, neighbours=5)), log=logs.append)
    assert not any("judged done before" in x for x in logs) and any("split_cells done before" in x for x in logs)
    assert "holdout cells not shown" in (folder / "umap" / "umap_plate_caption.txt").read_text()


def test_by_splits_the_builtin_metrics(tmp_path) -> None:
    """[benchmark] by: every built-in metric on the cells table also per value of the column (here Prep)."""
    from template_mc import pipeline
    s = benchmark_settings(tmp_path, 'seed_floor = false\nby = ["Prep"]')
    benchmark.run_and_judge(pipeline.Context(s, log=lambda _: None))
    t = pl.read_csv(tmp_path / "runs" / "default" / "benchmarks" / "benchmarks.tsv", separator="\t")
    preps = sorted(pl.read_csv(tmp_path / "runs" / "default" / "cells.tsv", separator="\t")["Prep"].cast(pl.String)
                   .unique().to_list())
    for p in preps:
        assert f"plate: mixing ratio [Prep {p}]" in t["metric"].to_list()
        assert f"spread against train cells ratio [Prep {p}]" in t["metric"].to_list()
