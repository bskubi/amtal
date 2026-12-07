"""Tests of the genes region builder (regions/genes.py, regions/annotation.py), and of gene sets as genes followed by
relabel, on a small hand-made genome whose links can be worked out by hand. Reference CGs every 100 bp on chr1
(0..19,900) and chr2; TSS windows 200 bp upstream, 100 bp downstream. The set column is used only by the relabel
mapping.

    gene  strand set  biotype         transcripts (exons, 0-based, end excluded)          TSS
    gA    +      S1   protein_coding  tA1 [1000,1500) [3000,3500)                         1000
    gC    +      S2   protein_coding  tC1 [2000,2300)          (inside gA's intron)       2000
    gB    -      S2   protein_coding  tB1 [8000,8400) [9000,10000) (canonical)            9999
                                      tB2 [8000,8400) [8600,8700)                         8699
    gE    +      -    protein_coding  tE1 [12000,13000)        (no set)                   12000
    gH    +      S1   protein_coding  tH1 [12500,14000)        (overlaps gE)              12500
    gD    +      S1   lncRNA          tD1 [15000,16000)                                   15000
    gF    +      S1   protein_coding  tF1 [17000,18000)                                   17000
    gG    -      S2   protein_coding  tG1 [17500,17800)        (inside gF's exon)         17799
"""
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from template_mc.io import bed
from template_mc.io.reference import labels_of_cgs, read_intervals
from template_mc.regions import annotation, genes, relabel

GENES = [  # gene, strand, set, biotype, {transcript: (exons, tags)}
    ("gA", "+", "S1", "protein_coding", {"tA1": ([(1000, 1500), (3000, 3500)], ["Ensembl_canonical"])}),
    ("gC", "+", "S2", "protein_coding", {"tC1": ([(2000, 2300)], ["Ensembl_canonical"])}),
    ("gB", "-", "S2", "protein_coding", {"tB1": ([(8000, 8400), (9000, 10000)], ["Ensembl_canonical", "basic"]),
                                         "tB2": ([(8000, 8400), (8600, 8700)], ["basic"])}),
    ("gE", "+", None, "protein_coding", {"tE1": ([(12000, 13000)], ["Ensembl_canonical"])}),
    ("gH", "+", "S1", "protein_coding", {"tH1": ([(12500, 14000)], ["Ensembl_canonical"])}),
    ("gD", "+", "S1", "lncRNA", {"tD1": ([(15000, 16000)], ["Ensembl_canonical"])}),
    ("gF", "+", "S1", "protein_coding", {"tF1": ([(17000, 18000)], ["Ensembl_canonical"])}),
    ("gG", "-", "S2", "protein_coding", {"tG1": ([(17500, 17800)], ["Ensembl_canonical"])}),
]


def gene_id(g: str) -> str:
    return f"ENSG{ord(g[1]):011d}.3"


def write_gtf(path: Path) -> None:
    lines = ["#!genome-build test"]
    for g, strand, _, biotype, txs in GENES:
        a = f'gene_id "{gene_id(g)}"; gene_type "{biotype}"; gene_name "{g}";'
        lo = min(s for ex, _ in txs.values() for s, _ in ex)
        hi = max(e for ex, _ in txs.values() for _, e in ex)
        lines.append(f"chr1\ttest\tgene\t{lo + 1}\t{hi}\t.\t{strand}\t.\t{a}")
        for t, (ex, tags) in txs.items():
            ta = a + f' transcript_id "{t}";' + "".join(f' tag "{x}";' for x in tags)
            lines.append(f"chr1\ttest\ttranscript\t{ex[0][0] + 1}\t{ex[-1][1]}\t.\t{strand}\t.\t{ta}")
            for s, e in ex:
                lines.append(f"chr1\ttest\texon\t{s + 1}\t{e}\t.\t{strand}\t.\t{ta}")
                lines.append(f"chr1\ttest\tCDS\t{s + 1}\t{e}\t.\t{strand}\t0\t{ta}")
    path.write_text("\n".join(lines) + "\n")


def write_gff3(path: Path) -> None:
    lines = ["##gff-version 3"]
    for g, strand, _, biotype, txs in GENES:
        lo = min(s for ex, _ in txs.values() for s, _ in ex)
        hi = max(e for ex, _ in txs.values() for _, e in ex)
        gid = gene_id(g)
        lines.append(f"chr1\ttest\tgene\t{lo + 1}\t{hi}\t.\t{strand}\t.\t"
                     f"ID=gene:{gid};Name={g};biotype={biotype};gene_id={gid}")
        for t, (ex, tags) in txs.items():
            lines.append(f"chr1\ttest\tmRNA\t{ex[0][0] + 1}\t{ex[-1][1]}\t.\t{strand}\t.\t"
                         f"ID=transcript:{t};Parent=gene:{gid};transcript_id={t};tag={','.join(tags)}")
            for s, e in ex:
                lines.append(f"chr1\ttest\texon\t{s + 1}\t{e}\t.\t{strand}\t.\tParent=transcript:{t}")
    path.write_text("\n".join(lines) + "\n")


@pytest.fixture
def folder(tmp_path) -> Path:
    np.savez(tmp_path / "cgs.npz", chr1=np.arange(0, 20000, 100), chr2=np.arange(0, 5000, 100))
    write_gtf(tmp_path / "genes.gtf")
    write_gff3(tmp_path / "genes.gff3")
    sets = [(g, s) for g, _, s, _, _ in GENES if s] + [("notAGene", "S1")]
    pl.DataFrame(sets, schema=["gene", "set"], orient="row").write_csv(tmp_path / "sets.tsv", separator="\t")
    return tmp_path


def settings(folder: Path, extra: str = "", features: str = 'use = ["tss", "exon", "intron"]',
             annotation_file: str = "genes.gtf", out: str = "out") -> Path:
    path = folder / f"{out}.toml"
    path.write_text(f'reference = "cgs.npz"\nannotation = "{annotation_file}"\nout = "{out}"\n{extra}\n'
                    f'[features]\n{features}\ntss_upstream = 200\ntss_downstream = 100\ndistal_max = 1500\n')
    return path


def run(path: Path) -> pl.DataFrame:
    genes.build(genes.load(path), say=lambda _: None)
    return pl.read_parquet(genes.load(path).out / "cgs.parquet")


def at(cgs: pl.DataFrame, pos: int) -> tuple:
    r = cgs.filter((pl.col("chrom") == "chr1") & (pl.col("pos") == pos)).row(0, named=True)
    return r["label"], r["feature"], r["contested"]


def test_links_by_hand(folder) -> None:
    cgs = run(settings(folder))
    expected = {
        800: ("gA", "TSS", False),       # 200 bp upstream of gA's TSS: the window's edge, included
        700: (None, None, False),
        1100: ("gA", "TSS", False),      # 100 bp downstream: included
        1200: ("gA", "exon", False),
        2000: ("gC", "TSS", False),      # gC's TSS inside gA's intron
        2200: ("gC", "exon", False),     # exon of gC beats intron of gA (feature order)
        2500: ("gA", "intron", False),
        3600: (None, None, False),
        8500: ("gB", "intron", False),
        8600: ("gB", "TSS", False),      # tB2's TSS 8699 on the - strand: 8600 is 99 bp downstream
        9800: ("gB", "exon", False),
        10100: ("gB", "TSS", False),     # 101 bp upstream of 9999 on the - strand
        12600: ("gH", "TSS", False),     # 100 bp downstream of gH's TSS
        12700: ("gE", "exon", True),     # exons of gE and gH: the shorter gE
        13500: ("gH", "exon", False),
        15500: (None, None, False),      # gD is a lncRNA: not kept
        17200: ("gF", "exon", False),
        17600: ("gG", "exon", True),     # exons of gF and gG: the shorter gG
        17900: ("gG", "TSS", False),
    }
    for pos, want in expected.items():
        assert at(cgs, pos) == want, pos
    assert cgs.filter(pl.col("chrom") == "chr2")["gene_id"].null_count() == 50


def test_beds_label_the_same_cgs(folder) -> None:
    cgs = run(settings(folder))
    ref = {c: np.asarray(z) for c, z in np.load(folder / "cgs.npz").items()}
    for name, column in (("genes.bed", "label"), ("features.bed", "feature")):
        names, of_cg = labels_of_cgs(ref, read_intervals(folder / "out" / name))
        got = np.concatenate([np.array(names + [None], dtype=object)[of_cg[c]] for c in ref])
        assert list(got) == cgs[column].to_list(), name


def test_gff3_reads_like_gtf(folder) -> None:
    """The GTF and the GFF3 of the same genes give the same tables, transcript tags (GFF3: tag=a,b) included."""
    for a, b in zip(annotation.read(folder / "genes.gtf"), annotation.read(folder / "genes.gff3")):
        key = [c for c in a.columns if c != "tags"]
        assert a.sort(key).equals(b.sort(key))
    tags = [dict(zip(t["transcript_id"], t["tags"].to_list()))
            for t in (annotation.read(folder / f)[1] for f in ("genes.gtf", "genes.gff3"))]
    assert tags[0] == tags[1] and tags[0]["tB1"] == ["Ensembl_canonical", "basic"]
    assert run(settings(folder)).equals(run(settings(folder, annotation_file="genes.gff3", out="gff")))
    canonical = '[genes]\ntranscript_tag = "Ensembl_canonical"'
    assert run(settings(folder, canonical, out="gtf_tag")).equals(
        run(settings(folder, canonical, annotation_file="genes.gff3", out="gff_tag")))


def test_choices(folder) -> None:
    # canonical transcripts only: tB2 is gone, so 8600 is in gB's intron instead of at a TSS
    assert at(run(settings(folder, '[genes]\ntranscript_tag = "Ensembl_canonical"')), 8600)[:2] == ("gB", "intron")
    # every biotype: gD is linked
    assert at(run(settings(folder, "[genes]\nbiotypes = []")), 15500) == ("gD", "exon", False)
    # gene body and distal: 2500 and 2200 by the shortest gene; 11000 by its nearest TSS (gE at 12000, not gB)
    cgs = run(settings(folder, features='use = ["tss", "gene body", "distal"]'))
    assert at(cgs, 2500)[:2] == ("gA", "gene body") and at(cgs, 2200)[:2] == ("gC", "gene body")
    assert at(cgs, 11000)[:2] == ("gE", "distal") and at(cgs, 16000)[:2] == ("gF", "distal")
    assert at(cgs, 4900)[:2] == (None, None)                    # the nearest TSS (gC, 2000) is 2,900 bp away
    # only the genes of a table's column (here: the genes the gene-set mapping names): 12700 goes to gH
    cgs = run(settings(folder, '[genes]\nonly = "sets.tsv"\nonly_column = "gene"'))
    assert at(cgs, 12700) == ("gH", "exon", False)
    # gene ids as labels, without versions
    assert at(run(settings(folder, '[genes]\nlabel = "gene_id"')), 1200)[0] == gene_id("gA").split(".")[0]


def test_gene_sets_are_a_relabelling(folder) -> None:
    """Gene sets: the genes builder (CG -> gene), then relabel (gene -> set) on its genes.bed. Every CG gets the set
    of its gene, and CGs of genes without a set are left unlabelled."""
    cgs = run(settings(folder))
    (folder / "relabel.toml").write_text('bed = "out/genes.bed"\nmapping = "sets.tsv"\nout = "sets"\n'
                                         'reference = "cgs.npz"\n')
    relabel.build(relabel.load(folder / "relabel.toml"), say=lambda _: None)
    ref = {c: np.asarray(z) for c, z in np.load(folder / "cgs.npz").items()}
    names, of_cg = labels_of_cgs(ref, read_intervals(folder / "sets" / "regions.bed"))
    got = np.concatenate([np.array(names + [None], dtype=object)[of_cg[c]] for c in ref])
    set_of = {g: s for g, _, s, _, _ in GENES}
    assert list(got) == [set_of.get(g) for g in cgs["label"].to_list()]
    assert got[cgs["pos"].to_list().index(1200)] == "S1" and got[cgs["pos"].to_list().index(12700)] is None
    # the relabelled file carries both steps' provenance
    comments = bed.read(folder / "sets" / "regions.bed").comments
    assert comments[0].startswith("made by: template-mc-regions relabel")
    assert "input bed > made by: template-mc-regions genes (template-mC 0.1.0)" in comments
    assert "input bed > setting features.use: ['tss', 'exon', 'intron']" in comments
    assert any(c.startswith("input mapping: ") for c in comments)


def test_reports(folder) -> None:
    run(settings(folder))
    table = pl.read_csv(folder / "out" / "genes.tsv", separator="\t")
    ga = table.filter(pl.col("label") == "gA").row(0, named=True)
    assert ga["cgs"] == 4 + 8 + 10 and ga["cgs_tss"] == 4      # TSS 800-1100; exons; intron less gC's 5
    # 12700-12900: exons of gE and gH (12500 and 12600 are linked by gH's TSS)
    assert table.filter(pl.col("label") == "gE")["contested"].item() == 3
    assert "next: group genes with template-mc-regions relabel" in (folder / "out" / "summary.txt").read_text()


# ---- small annotations of their own ---------------------------------------------------------------------------------
def write_small_gtf(path: Path, genes_: list[tuple], biotypes: bool = True) -> None:
    """A GTF of exon lines only (as UCSC writes them): genes_ is a list of (gene_id, chrom, strand, exons), one
    transcript per gene and chromosome; gene_type protein_coding unless biotypes is False."""
    lines = []
    for gid, chrom, strand, exons in genes_:
        a = f'gene_id "{gid}"; transcript_id "{gid}_{chrom}";' + (' gene_type "protein_coding";' if biotypes else "")
        lines += [f"{chrom}\ttest\texon\t{s + 1}\t{e}\t.\t{strand}\t.\t{a}" for s, e in exons]
    path.write_text("\n".join(lines) + "\n")


def small_run(folder: Path, genes_: list[tuple], extra: str = "", use: str = '["tss", "exon", "intron"]',
              biotypes: bool = True) -> pl.DataFrame:
    """The builder on reference CGs every 100 bp of chr1 and chr2 (0 .. 9,900), TSS windows 200 bp up, 100 down."""
    np.savez(folder / "small.npz", chr1=np.arange(0, 10000, 100), chr2=np.arange(0, 10000, 100))
    write_small_gtf(folder / "small.gtf", genes_, biotypes)
    path = folder / "small.toml"
    path.write_text(f'reference = "small.npz"\nannotation = "small.gtf"\nout = "small"\n{extra}\n'
                    f'[features]\nuse = {use}\ntss_upstream = 200\ntss_downstream = 100\n')
    return run(path)


def labels(cgs: pl.DataFrame, chrom: str) -> dict[int, tuple]:
    """{position: (label, feature, contested)} of the linked CGs of one chromosome."""
    t = cgs.filter((pl.col("chrom") == chrom) & pl.col("label").is_not_null())
    return {p: (lab, f, c) for p, lab, f, c in t.select("pos", "label", "feature", "contested").iter_rows()}


def test_a_gene_id_on_two_chromosomes_stays_on_its_own(tmp_path) -> None:
    """One gene_id G with exons on chr1 (its first line) and on chr2: the exons on chr2 are dropped (and reported),
    and G's introns on chr1 are the gap between its chr1 exons only, not a span reaching chr2's coordinates."""
    cgs = small_run(tmp_path, [("G", "chr1", "+", [(1000, 1500), (3000, 3500)]),
                               ("G", "chr2", "+", [(2000, 2100), (9000, 9100)])], use='["exon", "intron"]')
    chr1 = labels(cgs, "chr1")
    assert {p for p, (_, f, _) in chr1.items() if f == "intron"} == set(range(1500, 3000, 100))
    assert max(chr1) == 3400 and labels(cgs, "chr2") == {}
    summary = (tmp_path / "small" / "summary.txt").read_text()
    assert "2 exons of 1 genes lie off their gene's chromosome and are dropped" in summary
    table = pl.read_csv(tmp_path / "small" / "genes.tsv", separator="\t")
    assert table.select("chrom", "start", "end").row(0) == ("chr1", 1000, 3500)


def test_a_cg_in_two_genes_tss_windows(tmp_path) -> None:
    """A bidirectional promoter: P on the - strand (TSS 1299, window 1199-1499) and Q on the + strand (TSS 1400,
    window 1200-1500). CGs 1200, 1300 and 1400 lie in both windows: contested, each to the nearer TSS."""
    cgs = small_run(tmp_path, [("P", "chr1", "-", [(1000, 1300)]), ("Q", "chr1", "+", [(1400, 1700)])],
                    use='["tss"]')
    assert labels(cgs, "chr1") == {1200: ("P", "TSS", True), 1300: ("P", "TSS", True), 1400: ("Q", "TSS", True),
                                   1500: ("Q", "TSS", False)}


def test_genes_of_equal_span_tie_by_gene_id(tmp_path) -> None:
    """Two genes with the same span hold the same CGs: the later gene_id (the higher gene index) takes them."""
    cgs = small_run(tmp_path, [("Y", "chr1", "+", [(5000, 5500)]), ("X", "chr1", "+", [(5000, 5500)])],
                    use='["exon"]')
    assert set(labels(cgs, "chr1").values()) == {("Y", "exon", True)}


def test_no_gene_left_stops_with_a_reason(tmp_path) -> None:
    """An annotation without biotypes and the default biotypes = ["protein_coding"]: no gene is kept, and the
    message says why and what to set."""
    with pytest.raises(SystemExit, match=r"no biotype attribute .* biotypes = \[\]"):
        small_run(tmp_path, [("G", "chr1", "+", [(1000, 1500)])], biotypes=False)
    assert labels(small_run(tmp_path, [("G", "chr1", "+", [(1000, 1500)])], "[genes]\nbiotypes = []",
                            biotypes=False), "chr1")[1200] == ("G", "exon", False)
    with pytest.raises(SystemExit, match="no kept gene has a transcript tagged 'MANE_Select'"):
        small_run(tmp_path, [("G", "chr1", "+", [(1000, 1500)])], '[genes]\ntranscript_tag = "MANE_Select"')


def test_chromosome_names_are_read_as_text(tmp_path) -> None:
    """chromosome_names maps the annotation's "01" to chr1: the names are read as written, not as numbers."""
    (tmp_path / "names.tsv").write_text("01\tchr1\n")
    cgs = small_run(tmp_path, [("G", "01", "+", [(1000, 1500)])], 'chromosome_names = "names.tsv"', use='["exon"]')
    assert labels(cgs, "chr1")[1200] == ("G", "exon", False)
