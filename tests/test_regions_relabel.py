"""Tests of the relabel region builder (regions/relabel.py) on a hand-made BED file.

    chrom  start  end   input  output (mapping)
    chr1   0      100   g1     P1
    chr1   50     150   g2     P1          overlaps g1, same output: merged into [0, 150)
    chr1   200    300   g3     P2
    chr1   250    400   g4     P1          overlaps g3, different output: [250, 300) is contested
    chr1   400    500   g5     P1          touches g4: merged into [250, 500)
    chr1   600    700   gX     -           not in the mapping
    chr1   800    900   g7     P1, P3      two outputs
    chr2   0      10    g1     P1
    chr3   0      1000  g8     P1
    chr3   100    200   g9     P2          inside g8: P1 keeps [0, 100) and [200, 1000)
The mapping also names gZ, which the input lacks.
"""
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from template_mc.io.reference import read_intervals
from template_mc.regions import relabel

BED = """track name=test
chr1\t0\t100\tg1
chr1\t50\t150\tg2
chr1\t200\t300\tg3
chr1\t250\t400\tg4
chr1\t400\t500\tg5
chr1\t600\t700\tgX
chr1\t800\t900\tg7
chr2\t0\t10\tg1
chr3\t0\t1000\tg8
chr3\t100\t200\tg9
"""
MAPPING = [("g1", "P1"), ("g2", "P1"), ("g3", "P2"), ("g4", "P1"), ("g5", "P1"), ("g7", "P1"), ("g7", "P3"),
           ("g8", "P1"), ("g9", "P2"), ("gZ", "P9")]


@pytest.fixture
def folder(tmp_path) -> Path:
    (tmp_path / "genes.bed").write_text(BED)
    pl.DataFrame(MAPPING, schema=["gene", "program"], orient="row").write_csv(tmp_path / "map.tsv", separator="\t")
    np.savez(tmp_path / "cgs.npz", chr1=np.arange(0, 1000, 10), chr2=np.arange(0, 100, 10))
    return tmp_path


def run(folder: Path, extra: str = "") -> list[tuple]:
    path = folder / "relabel.toml"
    path.write_text(f'bed = "genes.bed"\nmapping = "map.tsv"\nout = "out"\n{extra}\n')
    relabel.build(relabel.load(path), say=lambda _: None)
    return read_intervals(folder / "out" / "regions.bed").rows()      # also checks there are no overlaps


def test_relabel(folder) -> None:
    got = run(folder, 'several = "first"\noverlaps = "drop"')
    assert got == [("chr1", 0, 150, "P1"), ("chr1", 200, 250, "P2"), ("chr1", 300, 500, "P1"),
                   ("chr1", 800, 900, "P1"), ("chr2", 0, 10, "P1"),
                   ("chr3", 0, 100, "P1"), ("chr3", 200, 1000, "P1")]
    summary = (folder / "out" / "summary.txt").read_text()
    assert "not found, e.g. gZ" in summary and "150 bp" in summary          # 50 bp on chr1, 100 on chr3


def test_choices(folder) -> None:
    with pytest.raises(SystemExit, match="several output labels"):
        run(folder, 'overlaps = "drop"')
    with pytest.raises(SystemExit, match="overlap intervals of another output label"):
        run(folder, 'several = "first"')
    assert ("chr1", 800, 900, "P1") not in run(folder, 'several = "drop"\noverlaps = "drop"')
    assert ("chr1", 600, 700, "gX") in run(folder, 'several = "first"\noverlaps = "drop"\nunmapped = "keep"')
    assert ("chr1", 600, 700, "rest") in run(
        folder, 'several = "first"\noverlaps = "drop"\nunmapped = "label"\nunmapped_label = "rest"')
    # columns by name, swapped: programs -> genes is a different mapping (P1 has several genes: first)
    got = run(folder, 'from_column = "gene"\nto_column = "program"\nseveral = "first"\noverlaps = "drop"')
    assert got[0] == ("chr1", 0, 150, "P1")


def test_cg_counts(folder) -> None:
    run(folder, 'several = "first"\noverlaps = "drop"\nreference = "cgs.npz"\nchromosomes = ["chr1", "chr2"]')
    labels = dict(pl.read_csv(folder / "out" / "labels.tsv", separator="\t").select("label", "cgs").iter_rows())
    assert labels == {"P1": 15 + 20 + 10 + 1, "P2": 5}
