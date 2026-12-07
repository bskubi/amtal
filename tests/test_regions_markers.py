"""Tests of the markers region builder (regions/markers.py) on the genes builder's hand-made genome
(test_regions_genes.py: reference CGs every 100 bp on chr1, genes gA..gH). Gene bodies (spans of all transcripts):

    gA + [1000, 3500)   gC + [2000, 2300)   gB - [8000, 10000)   gE + [12000, 13000)   gH + [12500, 14000)
    gD lncRNA [15000, 16000) (not kept: protein_coding only)   gF + [17000, 18000)   gG - [17500, 17800)
"""
import gzip
import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from template_mc.io import bed

from template_mc.judge import deviations
from template_mc.regions import markers
from test_regions_genes import write_gtf

# a Seurat FindAllMarkers table: T1's markers gA and gB; gC fails the fold change, gE the p value; gD is not kept
# (lncRNA) and notAGene is not in the annotation; T2's markers gB (so gB has both labels), gF and gG
SEURAT = [  # cluster, gene, avg_log2FC, p_val_adj
    ("T1", "gA", 2.0, 0.001), ("T1", "gB", 1.5, 0.01), ("T1", "gC", 0.5, 0.0), ("T1", "gE", 3.0, 0.2),
    ("T1", "gD", 2.0, 0.0), ("T1", "notAGene", 3.0, 0.0),
    ("T2", "gB", 2.0, 0.001), ("T2", "gF", 1.2, 0.0), ("T2", "gG", 4.0, "NA"), ("T2", "gG", 1.1, 0.03),
]


@pytest.fixture
def folder(tmp_path) -> Path:
    np.savez(tmp_path / "cgs.npz", chr1=np.arange(0, 20000, 100), chr2=np.arange(0, 5000, 100))
    write_gtf(tmp_path / "genes.gtf")
    rows = [(f"r{k}", 0.0, lfc, 0.5, 0.1, padj, c, g) for k, (c, g, lfc, padj) in enumerate(SEURAT)]
    # as R's write.csv writes it: an unnamed first column of row names
    pl.DataFrame(rows, schema=["", "p_val", "avg_log2FC", "pct.1", "pct.2", "p_val_adj", "cluster", "gene"],
                 orient="row").with_columns(pl.col("p_val_adj").cast(pl.String)).write_csv(tmp_path / "seurat.csv")
    return tmp_path


def settings(folder: Path, file: str, extra: str = "", sections: str = "") -> Path:
    path = folder / "markers.toml"
    if "min_genes" not in extra:
        extra = f"min_genes = 1\n{extra}"
    path.write_text(f'reference = "cgs.npz"\nannotation = "genes.gtf"\nout = "out"\n'
                    f'[markers]\nfile = "{file}"\n{extra}\n{sections}\n')
    return path


def run(path: Path) -> dict:
    return markers.build(markers.load(path), say=lambda _: None)


def intervals(r: dict) -> list[tuple]:
    return [(a, b, c) for _, a, b, c in r["regions"].iter_rows()]


def test_seurat_selection_several_labels_and_reasons(folder) -> None:
    r = run(settings(folder, "seurat.csv"))
    # T2: gF [17000, 18000) and gG [17500, 17800) merge; gB is in both sets, so the sets overlap
    assert intervals(r) == [(1000, 3500, "T1"), (8000, 10000, "T1"), (8000, 10000, "T2"), (17000, 18000, "T2")]
    labels = {x["label"]: x for x in r["labels"].iter_rows(named=True)}
    assert (labels["T1"]["genes"], labels["T1"]["cgs"]) == (2, 25 + 20)
    assert (labels["T2"]["genes"], labels["T2"]["cgs"]) == (3, 20 + 10)
    gg = r["markers"].filter(pl.col("name") == "gG")                      # the NA row is not a marker
    assert gg["log2fc"].to_list() == [1.1]
    why = dict(pl.read_csv(folder / "out" / "unmatched.tsv", separator="\t").select("name", "why").iter_rows())
    assert why == {"gD": "in the annotation but not kept (biotypes, transcript_tag)",
                   "notAGene": "not in the annotation"}
    # the deviation benchmark reads the file: overlapping labels are allowed
    assert deviations.labels_of(folder / "out" / "regions.bed") == ["T1", "T2"]


def test_top_skip_and_min_genes(folder) -> None:
    r = run(settings(folder, "seurat.csv", "top = 1", "[body]\nskip_tss_bp = 200"))
    # top 1 by fold change: T1 gA (2.0), T2 gB (2.0); gB is on the - strand, so its TSS end is 10000
    assert intervals(r) == [(1200, 3500, "T1"), (8000, 9800, "T2")]
    with pytest.raises(SystemExit, match="no set has 4 or more"):
        run(settings(folder, "seurat.csv", "min_genes = 4"))
    r = run(settings(folder, "seurat.csv", "min_genes = 3"))
    assert r["labels"]["label"].to_list() == ["T2"]


def test_scanpy_table_seurat3_and_auto(folder) -> None:
    t = pl.DataFrame({"group": ["N", "N", "N"], "names": ["gE", "gH", "gA"], "scores": [9.0, 8.0, 1.0],
                      "logfoldchanges": [2.0, 1.5, 3.0], "pvals": [0.0, 0.0, 0.5], "pvals_adj": [0.0, 0.0, 0.9]})
    t.write_csv(folder / "scanpy.tsv", separator="\t")
    r = run(settings(folder, "scanpy.tsv"))
    assert intervals(r) == [(12000, 14000, "N")]                          # gE and gH merged; gA fails its p
    # Seurat 3: avg_logFC is a natural log; 0.7 / ln 2 = 1.01 passes min_log2fc = 1, 0.6 / ln 2 = 0.87 does not
    pl.DataFrame({"cluster": ["A", "A"], "gene": ["gA", "gF"], "avg_logFC": [0.7, 0.6], "p_val_adj": [0.0, 0.0]}
                 ).write_csv(folder / "old.csv")
    r = run(settings(folder, "old.csv"))
    assert r["markers"]["name"].to_list() == ["gA"]
    assert r["markers"]["log2fc"][0] == pytest.approx(0.7 / math.log(2))


def test_gmt_and_plain_table(folder) -> None:
    with gzip.open(folder / "sets.gmt.gz", "wt") as f:
        f.write("Neuron\thttp://example\tgA\tgF\t\nGlia\tna\tgF\n")
    r = run(settings(folder, "sets.gmt.gz"))
    assert intervals(r) == [(1000, 3500, "Neuron"), (17000, 18000, "Glia"), (17000, 18000, "Neuron")]
    # a decoupler-style table with weights: columns chosen by name, weight threshold, then top per set
    pl.DataFrame({"target": ["gA", "gC", "gF", "gH"], "source": ["X", "X", "X", "Y"], "weight": [5.0, 1.0, 3.0, 9.0]}
                 ).write_csv(folder / "net.tsv", separator="\t")
    r = run(settings(folder, "net.tsv", 'set_column = "source"\ngene_column = "target"\nweight_column = "weight"\n'
                     'min_weight = 2\ntop = 1'))
    assert intervals(r) == [(1000, 3500, "X"), (12500, 14000, "Y")]
    r = run(settings(folder, "net.tsv", 'set_column = "source"\ngene_column = "target"\nsets = ["Y"]'))
    assert intervals(r) == [(12500, 14000, "Y")]


def test_mapping_ignore_case_and_gene_ids(folder) -> None:
    pl.DataFrame({"set": ["S", "S", "S"], "gene": ["GA", "human_F", "gc"]}).write_csv(folder / "m.tsv", separator="\t")
    pl.DataFrame({"name": ["human_F"], "symbol": ["gF"]}).write_csv(folder / "map.tsv", separator="\t")
    r = run(settings(folder, "m.tsv", "", '[names]\nmapping = "map.tsv"'))
    assert r["markers"]["name"].to_list() == ["human_F"]                  # mapped; GA and gc differ in case
    r = run(settings(folder, "m.tsv", "", '[names]\nmapping = "map.tsv"\nignore_case = true'))
    assert sorted(r["markers"]["name"]) == ["GA", "gc", "human_F"]
    # Ensembl ids with another version match the annotation's ids (test_regions_genes.gene_id: version .3)
    pl.DataFrame({"set": ["S"], "gene": [f"ENSG{ord('A'):011d}.9"]}).write_csv(folder / "ids.tsv", separator="\t")
    r = run(settings(folder, "ids.tsv", "", '[names]\nmatch = "gene_id"'))
    assert intervals(r) == [(1000, 3500, "S")]


def test_outputs_and_provenance(folder) -> None:
    run(settings(folder, "seurat.csv"))
    out = folder / "out"
    assert {p.name for p in out.iterdir()} == {"regions.bed", "markers.tsv", "unmatched.tsv", "labels.tsv",
                                               "summary.txt", "settings.toml"}
    comments = bed.read(out / "regions.bed").comments
    assert any("template-mc-regions markers" in x for x in comments)
    assert "selected: 7 markers in 2 sets" in (out / "summary.txt").read_text()
