"""Tests of the filter region builder (regions/filter.py) on a hand-made BED file with labels P1 (3 intervals), P2,
P3 and other."""
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from template_mc.io.reference import read_intervals
from template_mc.regions import filter as region_filter

BED = """chr1\t0\t100\tP1
chr1\t200\t300\tP2
chr1\t400\t500\tP1
chr1\t600\t700\tother
chr2\t0\t50\tP3
chr2\t100\t200\tP1
"""


@pytest.fixture
def folder(tmp_path) -> Path:
    (tmp_path / "in.bed").write_text(BED)
    np.savez(tmp_path / "cgs.npz", chr1=np.arange(0, 1000, 10), chr2=np.arange(0, 1000, 10))
    return tmp_path


def run(folder: Path, extra: str) -> list[tuple]:
    path = folder / "filter.toml"
    path.write_text(f'bed = "in.bed"\nout = "out"\n{extra}\n')
    region_filter.build(region_filter.load(path), say=lambda _: None)
    return read_intervals(folder / "out" / "regions.bed").rows()


def test_keep_and_exclude(folder) -> None:
    assert run(folder, 'labels = ["P1", "P3"]') == [("chr1", 0, 100, "P1"), ("chr1", 400, 500, "P1"),
                                                     ("chr2", 0, 50, "P3"), ("chr2", 100, 200, "P1")]
    assert run(folder, 'action = "exclude"\nlabels = ["other", "P1"]') == [("chr1", 200, 300, "P2"),
                                                                           ("chr2", 0, 50, "P3")]


def test_labels_from_files(folder) -> None:
    (folder / "names.txt").write_text("P2\n\nother\n")
    assert [r[3] for r in run(folder, 'labels_file = "names.txt"')] == ["P2", "other"]
    pl.DataFrame({"program": ["P3", "p1"], "note": ["a", "b"]}).write_csv(folder / "t.tsv", separator="\t")
    assert [r[3] for r in run(folder, 'labels_file = "t.tsv"\nlabels_column = "program"\nlabels = ["P2"]')] == \
        ["P2", "P3"]
    summary = (folder / "out" / "summary.txt").read_text()
    assert "not found, e.g. p1" in summary and "1 of the missing would match ignoring case" in summary


def test_none_found_and_counts(folder) -> None:
    with pytest.raises(SystemExit, match="none of the named labels"):
        run(folder, 'labels = ["P9"]')
    run(folder, 'labels = ["P1"]\nreference = "cgs.npz"')
    labels = pl.read_csv(folder / "out" / "labels.tsv", separator="\t")
    assert dict(labels.select("label", "cgs").iter_rows()) == {"P1": 30, "P2": 10, "P3": 5, "other": 10}
    assert labels.filter("kept")["label"].to_list() == ["P1"]


def test_counts_with_overlapping_intervals(tmp_path) -> None:
    """CG counts per label merge the label's overlapping intervals: a CG inside a long interval and a nested one of
    another label counts for both labels, and once for each."""
    (tmp_path / "in.bed").write_text("chr1\t0\t100\tA\nchr1\t10\t20\tB\nchr1\t50\t80\tA\n")
    np.savez(tmp_path / "cgs.npz", chr1=np.arange(0, 200, 10))
    path = tmp_path / "filter.toml"
    path.write_text('bed = "in.bed"\nout = "out"\nlabels = ["B"]\nreference = "cgs.npz"\n')
    region_filter.build(region_filter.load(path), say=lambda _: None)
    labels = pl.read_csv(tmp_path / "out" / "labels.tsv", separator="\t")
    assert dict(labels.select("label", "cgs").iter_rows()) == {"A": 10, "B": 1}
    assert "CGs in kept regions: 1 of 10 labelled in the input" in (tmp_path / "out" / "summary.txt").read_text()


def test_no_region_left_stops(folder) -> None:
    """Excluding every label of the input leaves no region: the builder stops with a message and writes nothing."""
    with pytest.raises(SystemExit, match="no region is left"):
        run(folder, 'action = "exclude"\nlabels = ["P1", "P2", "P3", "other"]')
    assert not (folder / "out" / "regions.bed").exists()
