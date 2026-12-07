"""Builder genes: links every reference CG to one gene and writes a partition labelled by gene: the CG -> gene step.

    template-mc-regions genes SETTINGS

Gene sets or programs are not part of this step. They are a relabelling of its output, gene -> set, made by the
relabel builder (relabel.py) with your gene -> set table:

    template-mc-regions genes genes.toml        CG -> gene       out/genes.bed, labelled by gene
    template-mc-regions relabel relabel.toml    gene -> program  bed = "out/genes.bed", mapping = gene -> program

So every choice about which gene a CG belongs to is made here, once, and every choice about how genes are grouped is
made in the relabelling, which can be repeated with other tables on the same genes.bed.

Terms
  feature      a part of a gene a CG can lie in:
                 tss        within the window around a transcription start site (TSS): tss_upstream bp upstream to
                            tss_downstream bp downstream (by the gene's strand, both ends included); the TSSs are the
                            starts of the kept transcripts
                 exon       in an exon of a kept transcript
                 intron     between a gene's first and last exon (the span of a kept transcript) and in none of the
                            gene's exons
                 gene body  exon or intron, not told apart (cannot be used with exon or intron)
                 distal     the nearest TSS is at most distal_max bp away
  linking      each CG takes the first feature, in your order, that holds it, and that feature's gene: for tss the
               gene of the nearest TSS whose window holds the CG; for exon, intron and gene body the shortest gene
               (span of its kept transcripts) holding it; for distal the gene of the nearest TSS. Ties: between TSSs
               at the same distance, the one at the lower position; between genes of the same span, the one that
               starts later (then the later gene_id). A CG in none of the features is not linked
  chromosome   a gene lies on the chromosome of its first line in the annotation; exons of its transcripts on other
               chromosomes (copies sharing one gene_id) are dropped, and summary.txt says how many
  contested    a linked CG that more than one gene holds by the feature it was linked by; which gene it gets is then
               decided by the rule above (for distal, never contested)
  gene label   how genes.bed names a gene ([genes] label): its gene_name (its gene_id, as written, where it has no
               name), or its gene_id without an Ensembl version (the names the relabel mapping must use)

Settings (TOML; paths relative to the settings file):

    reference = "hg38.fa.gz"          # the run's reference: FASTA or .npz of CG positions (reference.py)
    annotation = "gencode.gtf.gz"     # genes: GTF or GFF3, plain or gzipped (annotation.py)
    out = "genes/tss_exon_intron"     # the output folder
    chromosomes = ["chr1", "chr2"]    # optional: default every chr<number> or <number> of the reference
    chromosome_names = "names.tsv"    # optional: annotation chromosome -> reference chromosome (two columns, no
                                      # header), e.g. for RefSeq's NC_000001.11 -> chr1

    [genes]                           # the genes CGs can link to
    label = "gene_name"               # the gene label: gene_name or gene_id
    biotypes = ["protein_coding"]     # [] keeps every biotype (needed for an annotation without biotypes)
    transcript_tag = ""               # keep only transcripts with this tag (e.g. Ensembl_canonical, MANE_Select,
                                      # basic); "" keeps all. Genes left without a transcript are dropped
    only = ""                         # optional file of genes (by gene label, one per line): only these exist for
                                      # linking
    only_column = ""                  # read only as a tab-separated table with a header and take this column (e.g.
                                      # the gene column of the relabel mapping, to link only among mapped genes)

    [features]
    use = ["tss", "exon", "intron"]   # in priority order; from tss, exon, intron, gene body, distal
    tss_upstream = 5000
    tss_downstream = 1000
    distal_max = 1000000

Outputs (in out):
  genes.bed       CGs labelled by gene label: the input of relabel
  features.bed    the same CGs labelled by feature (TSS, exon, ...); as a second tree source, or intersected with
                  the relabelled genes.bed, it splits each set by feature
  cgs.parquet     every reference CG: chrom, pos, gene_id, gene_name, label, feature, contested
  genes.tsv       every kept gene: its label, transcripts, span, CGs linked by each feature
  summary.txt     what each step kept and dropped, and what each feature holds (also printed)
  settings.toml   a copy of the settings
Both BED files label exactly the same CGs: runs of adjacent reference CGs with one label, from the first CG's C to the
last CG's G.
"""
import dataclasses
import shutil
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from template_mc.io import bed
from template_mc.io.reference import PerCG, load_cgs
from template_mc.regions import annotation
from template_mc.io.settings import read_section

FEATURES = ("tss", "exon", "intron", "gene body", "distal")
FEATURE_LABEL = {"tss": "TSS", "exon": "exon", "intron": "intron", "gene body": "gene body", "distal": "distal"}


@dataclass(frozen=True)
class Genes:
    label: str = "gene_name"
    biotypes: tuple[str, ...] = ("protein_coding",)
    transcript_tag: str = ""
    only: Path | None = None
    only_column: str = ""


@dataclass(frozen=True)
class Features:
    use: tuple[str, ...] = ("tss", "exon", "intron")
    tss_upstream: int = 5000
    tss_downstream: int = 1000
    distal_max: int = 1_000_000


@dataclass(frozen=True)
class Settings:
    reference: Path
    annotation: Path
    out: Path
    chromosomes: tuple[str, ...] | None = None
    chromosome_names: Path | None = None
    genes: Genes = field(default_factory=Genes)
    features: Features = field(default_factory=Features)
    path: Path | None = None


def load(path: Path) -> Settings:
    """The builder's settings file, read (settings.read_section) and checked."""
    path = Path(path)
    here = path.resolve().parent
    s = read_section(tomllib.loads(path.read_text()), Settings, str(path), here, internal=("path",), convert={
        "genes": lambda t: read_section(t, Genes, f"{path} [genes]", here),
        "features": lambda t: read_section(t, Features, f"{path} [features]", here)})
    s = dataclasses.replace(s, path=path, chromosomes=s.chromosomes or None)     # [] means the default
    f = s.features
    bad = [x for x in f.use if x not in FEATURES]
    assert not bad, f"{path}: unknown features {bad}; choose from {list(FEATURES)}"
    assert f.use, f"{path}: [features] use must list at least one feature"
    assert len(set(f.use)) == len(f.use), f"{path}: [features] use must list each feature once"
    assert not ("gene body" in f.use and {"exon", "intron"} & set(f.use)), \
        f"{path}: gene body is exon and intron together; use it or them, not both"
    assert s.genes.label in ("gene_name", "gene_id"), f"{path}: [genes] label is gene_name or gene_id"
    assert not s.genes.only_column or s.genes.only, f"{path}: [genes] only_column needs only"
    return s


# ---- genes ----------------------------------------------------------------------------------------------------------
def unversioned(ids: pl.Expr) -> pl.Expr:
    """ENSG00000141510.18 -> ENSG00000141510 (Ensembl versions)."""
    return ids.str.replace(r"^(ENS[A-Z]*\d+)\.\d+", "$1")


def label_expr(s: Settings) -> pl.Expr:
    """A gene's label (module docstring, gene label) from the genes table's columns."""
    return pl.col("gene_name") if s.genes.label == "gene_name" else unversioned(pl.col("gene_id"))


def named_genes(s: Settings) -> list[str]:
    """The genes of [genes] only, by gene label: one per line, or the column only_column of a table."""
    assert s.genes.only is not None, "[genes] only (the file of genes) is needed to name genes"
    if s.genes.only_column:
        table = pl.read_csv(s.genes.only, separator="\t", infer_schema=False)
        assert s.genes.only_column in table.columns, \
            f"{s.genes.only}: no column {s.genes.only_column!r} (columns: {table.columns})"
        names = table[s.genes.only_column].drop_nulls().str.strip_chars()
    else:
        names = pl.Series([x.strip() for x in Path(s.genes.only).read_text().splitlines()], dtype=pl.String)
    if s.genes.label == "gene_id":
        names = names.to_frame("x").select(unversioned(pl.col("x")))["x"]
    return names.filter(names != "").unique(maintain_order=True).to_list()


def read_genes(s: Settings, cgs: PerCG, report: list[str]) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """The annotation's genes on the reference chromosomes used, with their label column, and all its transcripts and
    exons (annotation.read), with chromosomes renamed by chromosome_names."""
    genes, transcripts, exons = annotation.read(s.annotation)
    report.append(f"annotation: {genes.height:,} genes, {transcripts.height:,} transcripts, {exons.height:,} exons")
    if s.chromosome_names:
        # read as text: a chromosome name such as "01" must stay as written
        names = pl.read_csv(s.chromosome_names, separator="\t", has_header=False, new_columns=["a", "r"],
                            infer_schema=False)
        rename = dict(names.iter_rows())
        genes = genes.with_columns(chrom=pl.col("chrom").replace(rename))
        exons = exons.with_columns(chrom=pl.col("chrom").replace(rename))
    on = genes.filter(pl.col("chrom").is_in(list(cgs)))
    if on.height == 0:
        raise SystemExit(f"no annotation gene is on the reference chromosomes {list(cgs)[:5]}...; annotation "
                         f"chromosomes are e.g. {genes['chrom'].unique().head(5).to_list()} (see chromosome_names)")
    report.append(f"  on the chromosomes used ({len(cgs)}): {on.height:,} genes")
    return on.with_columns(label=label_expr(s)), transcripts, exons


def _stop_if_none(genes: pl.DataFrame, report: list[str], why: str) -> None:
    """Stops with the report so far and the reason when no gene is left."""
    if genes.height == 0:
        raise SystemExit("\n".join(report) + f"\nno gene is left: {why}")


def filter_genes(s: Settings, genes: pl.DataFrame, transcripts: pl.DataFrame, report: list[str]
                 ) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The genes and transcripts kept by [genes] biotypes, transcript_tag and only; stops when no gene is left."""
    on = genes                                              # every gene on the chromosomes used
    if s.genes.biotypes:
        genes = genes.filter(pl.col("biotype").is_in(list(s.genes.biotypes)))
        report.append(f"  biotypes {list(s.genes.biotypes)}: {genes.height:,} genes")
        if on["biotype"].is_null().all():
            why = ("the annotation has no biotype attribute (gene_type, gene_biotype or biotype); set [genes] "
                   "biotypes = [] to keep every gene")
        else:
            common = on["biotype"].drop_nulls().value_counts(sort=True).head(5)["biotype"].to_list()
            why = f"no gene has the biotypes {list(s.genes.biotypes)}; the annotation's commonest are {common}"
        _stop_if_none(genes, report, why)
    if s.genes.transcript_tag:
        transcripts = transcripts.filter(pl.col("tags").list.contains(s.genes.transcript_tag))
        before = genes.height
        genes = genes.filter(pl.col("gene_id").is_in(transcripts["gene_id"].unique().implode()))
        report.append(f"  transcripts tagged {s.genes.transcript_tag}: {transcripts.height:,} transcripts; "
                      f"{before - genes.height:,} genes without one dropped, {genes.height:,} kept")
        _stop_if_none(genes, report, f"no kept gene has a transcript tagged {s.genes.transcript_tag!r}")
    if s.genes.only:
        named = named_genes(s)
        known = set(on.select(label_expr(s))[:, 0])
        missing = [x for x in named if x not in known]
        genes = genes.filter(pl.col("label").is_in(named))
        report.append(f"  [genes] only: {len(named):,} genes named, {len(named) - len(missing):,} in the annotation"
                      + (f" (not found, e.g. {', '.join(missing[:5])})" if missing else "")
                      + f"; {genes.height:,} kept")
        _stop_if_none(genes, report, f"no kept gene is named in {s.genes.only} (by gene label, {s.genes.label})")
    dup = genes.filter(pl.col("label").is_duplicated())
    if dup.height:
        report.append(f"  {dup['label'].n_unique():,} gene labels name several kept genes (loci), e.g. "
                      f"{', '.join(dup['label'].unique(maintain_order=True).head(3))}; their CGs share the label")
    return genes, transcripts


def gene_tables(genes: pl.DataFrame, transcripts: pl.DataFrame, exons: pl.DataFrame, report: list[str]):
    """(genes: gene index, gene_id, gene_name, label, biotype, chrom, strand, start, end, transcripts, sorted by chrom,
    start and gene_id, the gene index numbering them in that order;
    tss: gene, chrom, tss; exons and bodies: gene, chrom, start, end, merged per gene).

    A gene lies on one chromosome, its chrom (the chromosome of its first line in the annotation). Exons of its
    transcripts on any other chromosome are dropped, and the report says how many: a gene_id can name copies on
    several chromosomes (UCSC GTFs, whose gene_id is the gene symbol, list copies on alt contigs and other
    chromosomes; PAR genes can share an id on chrX and chrY), and spans and introns must not join them."""
    exons = (exons.join(transcripts.select("transcript_id", "gene_id"), on="transcript_id")
             .join(genes.select("gene_id", gene_chrom="chrom"), on="gene_id"))
    off = exons.filter(pl.col("chrom") != pl.col("gene_chrom"))
    if off.height:
        report.append(f"  {off.height:,} exons of {off['gene_id'].n_unique():,} genes lie off their gene's chromosome "
                      f"and are dropped, e.g. {', '.join(off['gene_id'].unique(maintain_order=True).head(3))}")
    exons = exons.filter(pl.col("chrom") == pl.col("gene_chrom")).drop("gene_chrom")
    # each transcript's span (first exon start to last exon end), then each gene's span over its transcripts
    tx = exons.group_by("transcript_id", "gene_id", "chrom").agg(start=pl.col("start").min(),
                                                                  end=pl.col("end").max())
    span = tx.group_by("gene_id").agg(start=pl.col("start").min(), end=pl.col("end").max(),
                                      transcripts=pl.len())
    genes = (genes.join(span, on="gene_id").sort("chrom", "start", "gene_id")
             .with_row_index("gene", 0).with_columns(pl.col("gene").cast(pl.Int64)))
    assert genes.height, "no kept gene has an exon on its own chromosome"
    ids = genes.select("gene_id", "gene", "strand")
    tx = tx.join(ids, on="gene_id")
    # a transcript's TSS: its start on the + strand, its last base (end - 1) on the - strand
    tss = (tx.select("gene", "chrom", tss=pl.when(pl.col("strand") == "+").then(pl.col("start"))
                     .otherwise(pl.col("end") - 1))
           .unique().sort("chrom", "tss", "gene"))
    exons = merge(exons.join(ids, on="gene_id").select("gene", "chrom", "start", "end"))
    bodies = merge(tx.select("gene", "chrom", "start", "end"))
    return genes, tss, exons, bodies


def kept_genes(s: Settings, cgs: PerCG, report: list[str]):
    """The genes CGs can link to and their parts: read_genes, filter_genes, then gene_tables (its return value)."""
    genes, transcripts, exons = read_genes(s, cgs, report)
    genes, transcripts = filter_genes(s, genes, transcripts, report)
    return gene_tables(genes, transcripts, exons, report)


def merge(iv: pl.DataFrame) -> pl.DataFrame:
    """Overlapping or touching intervals of each gene merged: gene, chrom, start, end, sorted by gene and start (a
    gene's intervals are all on its chromosome: gene_tables)."""
    return bed.merge(iv, ["gene"]).sort("gene", "start")


def introns(exons: pl.DataFrame, bodies: pl.DataFrame) -> pl.DataFrame:
    """Gaps between a gene's merged exons that lie inside one of its merged transcript spans (bodies)."""
    gaps = (exons.sort("gene", "start")
            .with_columns(next_start=pl.col("start").shift(-1).over("gene"))
            .filter(pl.col("next_start").is_not_null())
            .select("gene", "chrom", start=pl.col("end"), end=pl.col("next_start")))
    # a body's ends are exon ends (it starts at an exon's start and ends at an exon's end), so it cannot begin or end
    # inside a gap between exons: a gap is either wholly inside the body that starts before it or outside every body
    inside = (gaps.sort("start").join_asof(bodies.sort("start").rename({"end": "body_end"}).drop("chrom"),
                                           on="start", by="gene", strategy="backward", check_sortedness=False)
              .filter(pl.col("body_end") >= pl.col("end")))
    return inside.select("gene", "chrom", "start", "end").sort("gene", "start")


# ---- linking --------------------------------------------------------------------------------------------------------
def paint(pos: NDArray[np.int64], iv: pl.DataFrame, length: NDArray[np.int64]):
    """Each CG's shortest gene among the intervals holding it (-1 none), and whether it is contested: held by
    intervals of more than one gene. pos: one chromosome's CG positions; iv: gene, start, end on that chromosome;
    length: each gene's span. Ties (genes of equal span): the gene with the higher gene index, i.e. the one sorted
    later by start, then gene_id (gene_tables)."""
    gene = np.full(len(pos), -1, np.int64)                 # the gene painted last; -1 none yet
    contested = np.zeros(len(pos), bool)
    g, a, b = iv["gene"].to_numpy(), iv["start"].to_numpy(), iv["end"].to_numpy()
    # longest first, so the shortest is painted last; equal spans by gene index, so the higher index is painted last
    order = np.lexsort((g, -length[g]))
    lo, hi = np.searchsorted(pos, a[order]), np.searchsorted(pos, b[order])
    for k, i, j in zip(g[order], lo, hi):
        if i == j:
            continue
        current = gene[i:j]
        contested[i:j] |= (current != -1) & (current != k)
        gene[i:j] = k
    return gene, contested


def tss_links(pos, tss, tgene, strand_sign, up: int, down: int):
    """Each CG's gene by the nearest TSS whose window holds it (-1 none; ties: the TSS at the lower position), and
    whether it is contested: held by the windows of more than one gene. tss: one chromosome's TSS positions, sorted;
    tgene, strand_sign: each TSS's gene and strand (+1, -1)."""
    gene = np.full(len(pos), -1, np.int64)
    contested = np.zeros(len(pos), bool)
    if len(tss) == 0:
        return gene, contested
    width = max(up, down)
    lo, hi = np.searchsorted(tss, pos - width, "left"), np.searchsorted(tss, pos + width, "right")
    active = np.flatnonzero(hi > lo)
    best = np.full(len(pos), np.iinfo(np.int64).max)
    first_holder = np.full(len(pos), -1, np.int64)          # the first gene whose window holds the CG; -1 none yet
    k = 0
    # step k looks at each CG's k-th candidate TSS (those within max(up, down)); active: CGs with candidates left.
    # A CG is contested when a later candidate's window holds it and belongs to another gene than its first holder
    while len(active):
        idx = lo[active] + k
        p = pos[active]
        signed = (p - tss[idx]) * strand_sign[idx]          # > 0: downstream of the TSS
        inside = (signed >= -up) & (signed <= down)
        dist = np.abs(p - tss[idx])
        g = tgene[idx]
        seen = first_holder[active]
        contested[active] |= inside & (seen != -1) & (seen != g)
        first_holder[active] = np.where(inside & (seen == -1), g, seen)
        better = inside & (dist < best[active])             # strictly nearer: on a tie the earlier (lower) TSS stays
        best[active[better]] = dist[better]
        gene[active[better]] = tgene[idx[better]]
        k += 1
        active = active[lo[active] + k < hi[active]]
    return gene, contested


def distal_links(pos, tss, tgene, distal_max: int):
    """Each CG's gene by its nearest TSS at most distal_max away (-1 none; ties: the TSS at the lower position)."""
    if len(tss) == 0:
        return np.full(len(pos), -1, np.int64)
    right = np.clip(np.searchsorted(tss, pos), 0, len(tss) - 1)    # the first TSS at or after the CG (or the last)
    left = np.maximum(right - 1, 0)                                 # the TSS before it (or the first)
    near = np.where(np.abs(pos - tss[left]) <= np.abs(tss[right] - pos), left, right)
    return np.where(np.abs(pos - tss[near]) <= distal_max, tgene[near], -1)


def link(s: Settings, cgs: PerCG, genes: pl.DataFrame, tss: pl.DataFrame, exons: pl.DataFrame,
         bodies: pl.DataFrame) -> dict[str, NDArray]:
    """Per CG (chromosomes of cgs concatenated): gene (-1 none), feature (index into use, -1 none), contested (False
    for CGs not linked); and per feature the CGs it holds before priority (held_<feature>)."""
    f = s.features
    length = (genes["end"] - genes["start"]).to_numpy()
    strand = np.where(genes["strand"].to_numpy() == "-", -1, 1)
    parts = {"exon": exons, "gene body": bodies}
    if "intron" in f.use:
        parts["intron"] = introns(exons, bodies)
    out = {"gene": [], "feature": [], "contested": []} | {f"held_{x}": [] for x in f.use}
    for c, pos in cgs.items():
        gene = np.full(len(pos), -1, np.int64)
        feature = np.full(len(pos), -1, np.int64)
        contested = np.zeros(len(pos), bool)
        t = tss.filter(pl.col("chrom") == c)
        tpos, tgene = t["tss"].to_numpy(), t["gene"].to_numpy()
        for k, name in enumerate(f.use):
            if name == "tss":
                g, con = tss_links(pos, tpos, tgene, strand[tgene], f.tss_upstream, f.tss_downstream)
            elif name == "distal":
                g, con = distal_links(pos, tpos, tgene, f.distal_max), np.zeros(len(pos), bool)
            else:
                g, con = paint(pos, parts[name].filter(pl.col("chrom") == c), length)
            out[f"held_{name}"].append(g >= 0)
            take = (gene < 0) & (g >= 0)                    # CGs not linked by an earlier feature, held by this one
            gene[take], feature[take], contested[take] = g[take], k, con[take]
        out["gene"].append(gene)
        out["feature"].append(feature)
        out["contested"].append(contested)
    return {k: np.concatenate(v) for k, v in out.items()}


# ---- outputs --------------------------------------------------------------------------------------------------------
def _text(values) -> pl.Series:
    return pl.Series(list(values), dtype=pl.String)


def per_cg_table(chrom: NDArray, pos: NDArray[np.int64], genes: pl.DataFrame, links: dict[str, NDArray],
                 feature_names: list[str]) -> pl.DataFrame:
    """cgs.parquet: every reference CG with its gene's gene_id, gene_name and label, its feature and contested (null
    and False for CGs not linked)."""
    g, linked = links["gene"], links["gene"] >= 0
    # (ignores on np.where below: numpy's stubs refuse None as a value, which at run time makes an object array)

    def of_gene(column: str) -> pl.Series:
        values = genes[column].to_numpy()[np.maximum(g, 0)]
        return _text(np.where(linked, values, None))  # pyright: ignore[reportCallIssue, reportArgumentType]

    feature = np.array(feature_names, dtype=object)[np.maximum(links["feature"], 0)]
    feature = np.where(linked, feature, None)  # pyright: ignore[reportCallIssue, reportArgumentType]
    return pl.DataFrame({"chrom": _text(chrom), "pos": pos, "gene_id": of_gene("gene_id"),
                         "gene_name": of_gene("gene_name"), "label": of_gene("label"),
                         "feature": _text(feature), "contested": links["contested"]})


def per_gene_table(genes: pl.DataFrame, links: dict[str, NDArray], use: tuple[str, ...]) -> pl.DataFrame:
    """genes.tsv: every kept gene with its CGs linked (cgs), contested among them, and linked by each feature
    (cgs_<feature>)."""
    g, linked = links["gene"], links["gene"] >= 0
    counts = np.zeros((genes.height, len(use)), np.int64)          # genes x features: the CGs linked
    np.add.at(counts, (g[linked], links["feature"][linked]), 1)
    feature_cols = [f"cgs_{x.replace(' ', '_')}" for x in use]
    contested = np.bincount(g[links["contested"]], minlength=genes.height)   # contested CGs are linked ones
    return (genes.with_columns(cgs=pl.Series(counts.sum(1)), contested=pl.Series(contested),
                               **{c: pl.Series(counts[:, k]) for k, c in enumerate(feature_cols)})
            .select("label", "gene_id", "gene_name", "biotype", "chrom", "start", "end", "strand",
                    "transcripts", "cgs", "contested", *feature_cols))


def summary_lines(s: Settings, links: dict[str, NDArray], gene_table: pl.DataFrame, beds: dict[str, int]
                  ) -> list[str]:
    """What each feature holds and links, and the BED files written (summary.txt, after the report)."""
    linked = links["gene"] >= 0
    lines = [f"CGs linked to a gene: {int(linked.sum()):,} of {len(linked):,} ({linked.mean():.1%}); genes with "
             f"linked CGs: {int((gene_table['cgs'] > 0).sum()):,} of {gene_table.height:,}"]
    lines.append("by feature (priority order): held = CGs the feature holds on its own; linked = CGs it links "
                 "after earlier features; contested = linked CGs that more than one gene holds by that feature")
    for k, name in enumerate(s.features.use):
        mine = links["feature"] == k
        lines.append(f"  {FEATURE_LABEL[name]:9s} held {int(links[f'held_{name}'].sum()):>12,}  "
                     f"linked {int(mine.sum()):>12,}  contested {int((mine & links['contested']).sum()):>10,}")
    lines.append("BED files: " + ", ".join(f"{k} {v:,} intervals" for k, v in beds.items()))
    lines.append("next: group genes with template-mc-regions relabel (bed = genes.bed, mapping = gene -> set)")
    return lines


def build(s: Settings, say=print) -> dict:
    """Runs the builder: reference CGs, kept genes, links, then the outputs (module docstring); returns the per-CG
    table and the per-gene table."""
    report: list[str] = []
    cgs = load_cgs(s.reference, s.chromosomes)
    report.append(f"reference: {sum(len(p) for p in cgs.values()):,} CGs on {len(cgs)} chromosomes")
    genes, tss, exons, bodies = kept_genes(s, cgs, report)
    for line in report:
        say(line)
    links = link(s, cgs, genes, tss, exons, bodies)

    chrom = np.concatenate([np.full(len(p), c, dtype=object) for c, p in cgs.items()])
    pos = np.concatenate(list(cgs.values()))
    # each CG's label code (index into label_names) and feature code (index into use); -1 when not linked
    label_names = genes["label"].unique(maintain_order=True).to_list()
    label_code = genes["label"].replace_strict(label_names, range(len(label_names)), return_dtype=pl.Int64).to_numpy()
    gene_code = np.where(links["gene"] >= 0, label_code[np.maximum(links["gene"], 0)], -1)
    feature_names = [FEATURE_LABEL[x] for x in s.features.use]

    out = s.out
    out.mkdir(parents=True, exist_ok=True)
    made = bed.provenance("template-mc-regions genes", s, {"reference": s.reference, "annotation": s.annotation,
                                                          "chromosome_names": s.chromosome_names,
                                                          "genes.only": s.genes.only})
    beds = {"genes.bed": bed.write(out / "genes.bed", bed.cg_runs(chrom, pos, gene_code, label_names),
                                   made + ["labels: genes (gene label)"]),
            "features.bed": bed.write(out / "features.bed", bed.cg_runs(chrom, pos, links["feature"], feature_names),
                                      made + ["labels: features"])}
    per_cg = per_cg_table(chrom, pos, genes, links, feature_names)
    per_cg.write_parquet(out / "cgs.parquet")
    gene_table = per_gene_table(genes, links, s.features.use)
    gene_table.write_csv(out / "genes.tsv", separator="\t")
    lines = summary_lines(s, links, gene_table, beds)
    for line in lines:
        say(line)
    (out / "summary.txt").write_text("\n".join(report + lines) + "\n")
    if s.path is not None:
        shutil.copyfile(s.path, out / "settings.toml")
    say(f"wrote {out}")
    return {"cgs": per_cg, "genes": gene_table}
