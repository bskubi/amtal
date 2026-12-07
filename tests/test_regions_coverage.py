"""Tests of the coverage command (regions/coverage.py) on a hand-made reference: chr1 and chr2 of 1,000 bp, CGs every
10 bp (100 per chromosome, 10 per 100 bp)."""
import argparse

import numpy as np
import polars as pl

from template_mc.regions import coverage

BED = """track name=x
chr1\t0\t100\tA
chr1\t50\t150\tA
chr1\t500\t600\tB
chr2\t0\t200\tB
chr3\t0\t100\tA
"""


def test_coverage(tmp_path, capsys) -> None:
    np.savez(tmp_path / "ref.npz", chr1=np.arange(0, 1000, 10), chr2=np.arange(0, 1000, 10))
    (tmp_path / "sizes.tsv").write_text("chr1\t1000\nchr2\t1000\n")
    (tmp_path / "a.bed").write_text(BED)
    a = argparse.Namespace(beds=[tmp_path / "a.bed"], reference=tmp_path / "ref.npz", chromosomes=None,
                           chrom_sizes=tmp_path / "sizes.tsv", by_label=True, per_cell=0.1,
                           out=tmp_path / "cov.tsv")
    coverage.main(a)
    t = pl.read_csv(tmp_path / "cov.tsv", separator="\t")
    every = t.filter(pl.col("label") == "(all)").row(0, named=True)
    # chr1 [0,150) merged: 15 CGs; [500,600): 10; chr2 [0,200): 20 -> 45 CGs of 200, 450 bp of 2,000
    assert (every["regions"], every["bp"], every["cgs"]) == (4, 450, 45)
    assert every["cgs_pct"] == 22.5 and every["genome_pct"] == 22.5 and every["density_vs_genome"] == 1.0
    assert every["calls_per_cell"] == 4.5
    by = {r["label"]: r for r in t.iter_rows(named=True)}
    assert (by["A"]["bp"], by["A"]["cgs"]) == (150, 15) and (by["B"]["bp"], by["B"]["cgs"]) == (300, 30)
    assert "1 intervals off the chosen chromosomes, e.g. chr3 1" in capsys.readouterr().out


def test_reference_npz(tmp_path) -> None:
    """reference: a FASTA's CGs and lengths as an .npz; template-mC reads it like the FASTA; coverage then knows the
    genome's size."""
    from template_mc.io.reference import chrom_sizes, load_cgs
    from template_mc.regions import reference_npz
    (tmp_path / "g.fa").write_text(">chr1 test\nACGTcgAA\nCGT\n>chr1_alt\nCGCG\n>chr2\nTTTTCG\n")
    reference_npz.main(argparse.Namespace(fasta=tmp_path / "g.fa", out=tmp_path / "g.npz", chromosomes=None,
                                          all_records=False))
    ref = load_cgs(tmp_path / "g.npz")
    assert {c: p.tolist() for c, p in ref.items()} == {"chr1": [1, 4, 8], "chr2": [4]}   # chr1_alt left out
    assert {c: p.tolist() for c, p in load_cgs(tmp_path / "g.fa").items()} == {"chr1": [1, 4, 8], "chr2": [4]}
    assert chrom_sizes(tmp_path / "g.npz") == {"chr1": 11, "chr2": 6}
    assert chrom_sizes(tmp_path / "g.fa") == {"chr1": 11, "chr1_alt": 4, "chr2": 6}      # a FASTA: every record
    assert (tmp_path / "g.chrom.sizes").read_text() == "chr1\t11\nchr2\t6\n"
    (tmp_path / "a.bed").write_text("chr1\t0\t5\tA\n")
    a = argparse.Namespace(beds=[tmp_path / "a.bed"], reference=tmp_path / "g.npz", chromosomes=None,
                           chrom_sizes=None, by_label=False, per_cell=None, out=tmp_path / "c.tsv")
    coverage.main(a)
    row = pl.read_csv(tmp_path / "c.tsv", separator="\t").row(0, named=True)
    assert row["cgs"] == 2 and row["genome_pct"] == round(100 * 5 / 17, 4)
