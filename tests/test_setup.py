"""Tests of what makes a first run easier to set up: template-mc check (check.py), [benchmark] roles inferred from the
cells table (settings.infer_roles), genome halves made from the reference (benchmark.genome_halves_file), and default
genome-block region sets when neither a tree nor [data] region_sets is given (pipeline.blocks_table)."""
import numpy as np
import polars as pl
import pytest

import fake
from template_mc.judge import benchmark
from template_mc.setup import check
from template_mc import pipeline
from template_mc.io.settings import load


@pytest.fixture(scope="module")
def atlas(tmp_path_factory):
    folder = tmp_path_factory.mktemp("setup")
    return fake.make(folder)


def _with(path, text: str, name: str):
    out = path.parent / name
    out.write_text(path.read_text() + text)
    return out


def _check(path) -> check.Report:
    return check.run(path, say=lambda x: None)


def test_check_passes_a_good_setup(atlas) -> None:
    """The fake atlas with a benchmark passes every check; the inferred roles are listed."""
    r = _check(_with(atlas, '\n[benchmark]\nunit = "Prep"\n', "good.toml"))
    assert r.count("FAIL") == 0, [t for lv, t in r.lines if lv == "FAIL"]
    text = "\n".join(t for _, t in r.lines)
    assert "within_unit: ['plate', 'fold']  (inferred)" in text and "all 72 exist" in text


def test_check_reports_a_missing_file(atlas) -> None:
    path = atlas.parent / "bad.toml"
    path.write_text(atlas.read_text().replace('reference = "cpgs.npz"', 'reference = "none.npz"'))
    assert any(lv == "FAIL" and "files: missing [data] reference" in t for lv, t in _check(path).lines)


def test_check_reports_a_settings_file_that_does_not_load(atlas) -> None:
    path = atlas.parent / "typo.toml"
    path.write_text(atlas.read_text().replace("[method]", "[method]\npseudogroup = 3"))
    r = _check(path)
    assert r.count("FAIL") == 1 and "unknown settings ['pseudogroup']" in r.lines[0][1]


def test_check_finds_the_position_base(atlas) -> None:
    """With positions written one too high (as from 1) and position_base still 0, check says to set 1; and missing
    benchmark columns and too many pseudogroups fail."""
    folder = atlas.parent / "base1"
    folder.mkdir()
    fake.make(folder)
    import h5py
    for f in (folder / "wells").rglob("*.h5"):
        with h5py.File(f, "r+") as h:
            cg = h["CG"]
            assert isinstance(cg, h5py.Group), "the fake's cells are groups under /CG"
            for cell in cg:
                d = cg[f"{cell}/1"]
                assert isinstance(d, h5py.Dataset), "a cell's calls are a table"
                rows = d[()]
                rows["pos"] = rows["pos"] + 1 - (rows["pos"] % 2 == 1)           # every row on the C, then + 1
                d[...] = rows
    path = folder / "template_mc.toml"
    path.write_text(path.read_text().replace("pseudogroups = 12", "pseudogroups = 5000")
                    + '\n[benchmark]\nunit = "embryo"\n')
    fails = [t for lv, t in _check(path).lines if lv == "FAIL"]
    assert any("set [data] position_base = 1" in t for t in fails), fails
    assert any("no columns ['embryo']" in t for t in fails)
    assert any("pseudogroups = 5000" in t for t in fails)


def test_roles_are_inferred_by_nesting_in_the_unit(atlas) -> None:
    """condition from [design] keep; plate and fold vary within a Prep (within_unit); with unit = well, plate and
    Prep are constant within a well (between_unit) and fold too (wells are whole in one fold). Given roles stay."""
    b = load(_with(atlas, '\n[benchmark]\nunit = "Prep"\n', "prep.toml")).benchmark
    assert b is not None, "the settings have a [benchmark]"
    assert (b.condition, b.within_unit, b.between_unit) == (("TimePoint",), ("plate", "fold"), ())
    assert set(b.inferred) == {"condition", "within_unit", "between_unit"}
    b = load(_with(atlas, '\n[benchmark]\nunit = "well"\n', "well.toml")).benchmark
    assert b is not None, "the settings have a [benchmark]"
    assert b.within_unit == () and set(b.between_unit) == {"plate", "Prep", "fold"}
    b = load(_with(atlas, '\n[benchmark]\nunit = "Prep"\nwithin_unit = ["well"]\n', "given.toml")).benchmark
    assert b is not None, "the settings have a [benchmark]"
    assert b.within_unit == ("well",) and "within_unit" not in b.inferred and b.between_unit == ()


def test_genome_halves_are_made_once(atlas) -> None:
    """genome_halves = ["size"] makes <runs>/genome_halves/size.bed from the reference (chromosomes ranked by size
    into halves) and names it "size"; a second call keeps the file."""
    s = load(_with(atlas, '\n[benchmark]\nunit = "Prep"\ngenome_halves = ["size"]\n', "halves.toml"))
    names = benchmark.partition_names(s)
    path = names["size"]
    assert path == s.run.runs / "genome_halves" / "size.bed" and path.exists()
    halves = pl.read_csv(path, separator="\t", has_header=False, comment_prefix="#")
    assert sorted(halves[:, 3].to_list()) == [1, 1, 2, 2]
    mtime = path.stat().st_mtime_ns
    assert benchmark.partition_names(s)["size"].stat().st_mtime_ns == mtime
    with pytest.raises(AssertionError, match="genome_halves"):
        load(_with(atlas, '\n[benchmark]\ngenome_halves = ["genes"]\n', "genes.toml"))


def test_default_region_sets_are_genome_blocks(atlas) -> None:
    """Without [data] region_sets or a [tree], the region sets are blocks of [data] blocks_bp, named by position,
    and the run completes."""
    path = atlas.parent / "blocks.toml"
    path.write_text(atlas.read_text().replace('region_sets = "windows.bed"\n', "blocks_bp = 100000\n")
                    .replace('runs = "runs"', 'runs = "runs_blocks"'))
    s = load(path)
    logs: list[str] = []
    ctx = pipeline.Context(s, log=logs.append)
    nodes = pipeline.run(ctx)
    folder = ctx.store.folder(nodes["region_counts"].key)
    names = pl.read_csv(folder / "names.tsv", separator="\t")["region_set"].to_list()
    assert names[:2] == ["chr1:0kb", "chr1:100kb"] and len(names) <= 40
    assert np.load(folder / "counts_n.npy").shape[1] == len(names)
    assert (s.run.runs / s.run.name / "cells.tsv").exists()


def test_init_makes_a_project_that_passes_check(atlas, tmp_path) -> None:
    """From a metadata table with barcodes only (no dataset, split or fold), init finds every cell's calls table
    (amethyst's /CG/<barcode>/1), makes split and fold with wells whole, and writes settings that check passes."""
    import argparse
    from template_mc.setup import init
    folder = atlas.parent
    t = pl.read_csv(folder / "cells_mt.tsv", separator="\t", infer_schema=False)
    t = (t.with_columns(barcode=pl.col("dataset").str.split("/").list.get(2))
         .drop("dataset", "split", "fold").rename({"h5": "path"}))
    t.write_csv(folder / "meta.tsv", separator="\t")
    a = argparse.Namespace(metadata=folder / "meta.tsv", h5="path", barcode="barcode", dataset=None,
                           reference=folder / "cpgs.npz", out=tmp_path / "proj", unit="Prep", keep=["TimePoint"],
                           remove=["plate"], group="well", test=0.2, holdout=0.0, holdout_by=None, seed=0, force=False)
    settings = init.main(a, say=lambda x: None)
    cells = pl.read_csv(tmp_path / "proj" / "cells.tsv", separator="\t", infer_schema=False)
    assert cells.height == 576 and cells["dataset"].str.starts_with("/CG/cell").all()
    assert cells.group_by("well").agg(pl.col("split").n_unique(), pl.col("fold").n_unique()).select(
        pl.col("split").max(), pl.col("fold").max()).row(0) == (1, 1)                    # wells whole
    r = _check(settings)
    assert r.count("FAIL") == 0, [x for lv, x in r.lines if lv == "FAIL"]
    with pytest.raises(AssertionError, match="exists"):
        init.main(a, say=lambda x: None)
