"""Builder markers: the gene bodies of each cell type's marker genes, labelled by cell type, from a marker gene file
of a single-cell RNA analysis and a GTF/GFF3 annotation. The output is meant for the biological benchmarks' label
deviations ([benchmark] deviations), on the premise that gene-body CG methylation is higher where a gene is expressed.

    template-mc-regions markers SETTINGS

Terms
  set          a cell type, cluster or other group with marker genes; its name becomes the regions' label
  marker       a gene of a set: a row of a marker table that passes the selection, or a gene of a GMT line
  name         a marker's gene as the marker file writes it
  gene label   how the annotation names a gene ([names] match): its gene_name, or its gene_id without an Ensembl
               version (as in the genes builder)
  gene body    a kept gene's span: from the first base of its first exon to the last base of its last exon, over its
               kept transcripts (as in the genes builder), less skip_tss_bp bp at the TSS end (the start on the +
               strand, the end on the - strand), where gene-body methylation is low whether or not the gene is
               expressed

Marker file formats ([markers] format; "auto" decides from the file name and columns, in this order):
  gmt      a .gmt or .gmt.gz file: one set per line, tab-separated: set name, a description, then its genes
           (MSigDB, Enrichr, marker databases). Every gene is a marker.
  seurat   a table with columns cluster, gene, p_val_adj and avg_log2FC (Seurat's FindAllMarkers / FindMarkers,
           written with write.csv or write.table). An older table with avg_logFC (natural log, Seurat 3) has it
           divided by ln 2.
  scanpy   a table with columns group, names, pvals_adj and logfoldchanges (scanpy's
           sc.get.rank_genes_groups_df(adata, group=None), written with to_csv)
  table    any other table, one row per set and gene: set_column and gene_column (default its first and second
           columns), and optionally weight_column (decoupler's source, target, weight; CellMarker; your own lists)
  Tables are comma-separated when the file name ends in .csv or .csv.gz, else tab-separated, with a header.

Selecting markers
  seurat, scanpy  a row is a marker when its adjusted p is at most max_padj and its log2 fold change at least
                  min_log2fc (markers are genes higher in the set than in the other cells)
  table           with weight_column: a row is a marker when its weight is at least min_weight (if set). Without
                  weight_column every row is a marker
  gmt             every gene
  sets            if given, only these sets are kept
  top             if above 0, each set keeps its top markers by log2 fold change (seurat, scanpy) or weight (table
                  with weight_column), counted among the markers matched to genes (after "Matching" below), so a
                  name missing from the annotation takes no place; ties in file order. Not for gmt or a table
                  without weights
  A gene can be a marker of several sets: its body then has each of their labels (the regions overlap).

Matching names to the annotation
  1. If [names] mapping is given (a tab-separated table with a header: a marker-file name, then an annotation gene
     label; from_column and to_column choose other columns), each name it lists is replaced by its annotation
     label(s); names it does not list are kept as written.
  2. A name is matched to the kept genes with that gene label (ignoring case if ignore_case). A label with several
     genes (loci) gives every one of them. With match = "gene_id", Ensembl versions are removed on both sides.
  unmatched.tsv says why each unmatched marker was left out: not in the annotation (on the chromosomes used), in it
  but not kept (biotypes, transcript_tag), or its body empty after skip_tss_bp.
  Then top (above) is applied, and a set with fewer than min_genes matched genes is dropped.

Settings (TOML; paths relative to the settings file):

    reference = "genome.fa.gz"        # the run's reference: FASTA or .npz of CG positions (reference.py)
    annotation = "gencode.gtf.gz"     # genes: GTF or GFF3, plain or gzipped (annotation.py)
    out = "markers/celltypes"         # the output folder
    chromosomes = []                  # optional: default every chr<number> or <number> of the reference
    chromosome_names = ""             # optional: annotation chromosome -> reference chromosome (two columns, no
                                      # header)

    [markers]
    file = "markers.csv"              # the marker file
    format = "auto"                   # auto, seurat, scanpy, gmt or table
    set_column = ""                   # table: the set column ("" is the first column)
    gene_column = ""                  # table: the gene column ("" is the second column)
    weight_column = ""                # table: an optional score, higher for better markers
    min_weight = ""                   # table: the smallest weight kept ("" keeps every weight)
    max_padj = 0.05                   # seurat, scanpy: the largest adjusted p kept
    min_log2fc = 1.0                  # seurat, scanpy: the smallest log2 fold change kept
    top = 0                           # seurat, scanpy, table with weight: matched markers kept per set (0: all)
    sets = []                         # only these sets ([] keeps all)
    min_genes = 5                     # fewer matched genes: the set is dropped

    [names]
    match = "gene_name"               # the gene label the names are matched to: gene_name or gene_id
    mapping = ""                      # optional marker-file name -> gene label table
    from_column = ""                  # the mapping's marker-file name column ("" is its first column)
    to_column = ""                    # its gene label column ("" is its second column)
    ignore_case = false               # match names to gene labels ignoring case

    [genes]                           # the genes names can match (as in the genes builder)
    biotypes = ["protein_coding"]     # [] keeps every biotype
    transcript_tag = ""               # keep only transcripts with this tag (e.g. Ensembl_canonical); "" keeps all

    [body]
    skip_tss_bp = 0                   # bp left out of each gene body at its TSS end

Outputs (in out):
  regions.bed     the gene bodies, labelled by set: one interval per set and run of overlapping or touching bodies
                  of that set's genes; intervals of different sets may overlap. The input of [benchmark] deviations
  markers.tsv     every matched marker: set, name, gene label, gene_id, chrom, strand, body start and end, and the
                  selection's columns (log2fc and padj, or weight) where the format has them
  unmatched.tsv   every selected marker left out, with why
  labels.tsv      per set: genes, intervals, bp, CGs (reference CGs in its regions)
  summary.txt     what each step read, selected, matched and dropped (also printed)
  settings.toml   a copy of the settings
"""
import dataclasses
import gzip
import math
import shutil
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

from template_mc.io import bed
from template_mc.io.reference import PerCG, load_cgs
from template_mc.regions import genes as genes_builder
from template_mc.io.settings import read_section

FORMATS = ("auto", "seurat", "scanpy", "gmt", "table")
# the columns of the two single-cell tools' marker tables: set, gene, adjusted p, log2 fold change
SEURAT = {"set": "cluster", "gene": "gene", "padj": "p_val_adj", "log2fc": "avg_log2FC"}
SEURAT_LN_FC = "avg_logFC"            # Seurat 3: natural-log fold change
SCANPY = {"set": "group", "gene": "names", "padj": "pvals_adj", "log2fc": "logfoldchanges"}


@dataclass(frozen=True)
class Markers:
    file: Path
    format: str = "auto"
    set_column: str = ""
    gene_column: str = ""
    weight_column: str = ""
    min_weight: float | None = None
    max_padj: float = 0.05
    min_log2fc: float = 1.0
    top: int = 0
    sets: tuple[str, ...] = ()
    min_genes: int = 5


@dataclass(frozen=True)
class Names:
    match: str = "gene_name"
    mapping: Path | None = None
    from_column: str = ""
    to_column: str = ""
    ignore_case: bool = False


@dataclass(frozen=True)
class Genes:
    biotypes: tuple[str, ...] = ("protein_coding",)
    transcript_tag: str = ""


@dataclass(frozen=True)
class Body:
    skip_tss_bp: int = 0


@dataclass(frozen=True)
class Settings:
    reference: Path
    annotation: Path
    out: Path
    markers: Markers
    chromosomes: tuple[str, ...] | None = None
    chromosome_names: Path | None = None
    names: Names = field(default_factory=Names)
    genes: Genes = field(default_factory=Genes)
    body: Body = field(default_factory=Body)
    path: Path | None = None           # the settings file (not a setting)


def load(path: Path) -> Settings:
    """The builder's settings file, read (settings.read_section) and checked."""
    path = Path(path)
    here = path.resolve().parent
    s = read_section(tomllib.loads(path.read_text()), Settings, str(path), here, internal=("path",), convert={
        "markers": lambda t: read_section(t, Markers, f"{path} [markers]", here),
        "names": lambda t: read_section(t, Names, f"{path} [names]", here),
        "genes": lambda t: read_section(t, Genes, f"{path} [genes]", here),
        "body": lambda t: read_section(t, Body, f"{path} [body]", here)})
    s = dataclasses.replace(s, path=path, chromosomes=s.chromosomes or None)     # [] means the default
    m = s.markers
    assert m.format in FORMATS, f"{path}: [markers] format is one of {list(FORMATS)}"
    assert m.top >= 0 and m.min_genes >= 1, f"{path}: [markers] top is at least 0 and min_genes at least 1"
    assert s.names.match in ("gene_name", "gene_id"), f"{path}: [names] match is gene_name or gene_id"
    assert s.body.skip_tss_bp >= 0, f"{path}: [body] skip_tss_bp is at least 0"
    return s


# ---- reading the marker file ----------------------------------------------------------------------------------------
def _is_gmt(path: Path) -> bool:
    return path.name.lower().removesuffix(".gz").endswith(".gmt")


def read_gmt(path: Path) -> pl.DataFrame:
    """set, gene: one row per gene of each line of a GMT file."""
    opener = gzip.open if path.suffix == ".gz" else open
    rows = []
    with opener(path, "rt") as f:
        for line in f:
            fields = [x.strip() for x in line.rstrip("\n\r").split("\t")]
            if len(fields) >= 3 and fields[0]:
                rows += [(fields[0], g) for g in fields[2:] if g]
    assert rows, f"{path}: no set with genes (GMT lines are: name, description, genes, separated by tabs)"
    return pl.DataFrame(rows, schema={"set": pl.String, "gene": pl.String}, orient="row")


def read_table(path: Path) -> pl.DataFrame:
    """A marker table, every column as text: comma-separated if its name ends in .csv(.gz), else tab-separated."""
    csv = path.name.lower().removesuffix(".gz").endswith(".csv")
    return pl.read_csv(path, separator="," if csv else "\t", infer_schema=False)


def detect(path: Path, columns: list[str]) -> str:
    """The format of a marker file (module docstring, the order of "auto")."""
    if _is_gmt(path):
        return "gmt"
    have = set(columns)
    seurat = {SEURAT["set"], SEURAT["gene"], SEURAT["padj"]}
    if seurat <= have and (SEURAT["log2fc"] in have or SEURAT_LN_FC in have):
        return "seurat"
    if set(SCANPY.values()) <= have:
        return "scanpy"
    return "table"


def _number(column: str) -> pl.Expr:
    """A text column as numbers; text that is not a number (NA, "") becomes null."""
    return pl.col(column).str.strip_chars().cast(pl.Float64, strict=False)


def select_markers(s: Settings, report: list[str]) -> pl.DataFrame:
    """set, name and the selection's columns (log2fc, padj or weight, where the format has them): one row per marker
    (module docstring, Selecting markers), each set and name once."""
    m = s.markers
    if (m.format == "auto" and _is_gmt(m.file)) or m.format == "gmt":
        fmt, t = "gmt", read_gmt(m.file).rename({"gene": "name"})
        report.append(f"markers: {m.file.name} (gmt): {t.height:,} genes in {t['set'].n_unique():,} sets")
    else:
        raw = read_table(m.file)
        fmt = detect(m.file, raw.columns) if m.format == "auto" else m.format
        report.append(f"markers: {m.file.name} ({fmt}): {raw.height:,} rows")
        t = _table_markers(s, fmt, raw, report)
    t = (t.with_columns(pl.col("set", "name").str.strip_chars())
         .filter(pl.col("set").is_not_null() & pl.col("name").is_not_null() & (pl.col("set") != "")
                 & (pl.col("name") != ""))
         .unique(["set", "name"], keep="first", maintain_order=True))
    if m.sets:
        missing = [x for x in m.sets if x not in set(t["set"])]
        t = t.filter(pl.col("set").is_in(list(m.sets)))
        report.append(f"  sets kept: {t['set'].n_unique():,} of the {len(m.sets)} named"
                      + (f" (not in the file: {', '.join(missing[:5])})" if missing else ""))
    bad = t.filter(pl.col("set").str.contains(r"[\t\n\r]"))
    assert bad.height == 0, f"{m.file}: a set name holds a tab or line break: {bad['set'][0]!r}"
    if t.height == 0:
        raise SystemExit("\n".join(report) + "\nno marker is left (see the selection settings in [markers])")
    report.append(f"  selected: {t.height:,} markers in {t['set'].n_unique():,} sets, {t['name'].n_unique():,} "
                  f"distinct names ({format_counts(t)})")
    return t


def _table_markers(s: Settings, fmt: str, raw: pl.DataFrame, report: list[str]) -> pl.DataFrame:
    """The markers of a seurat, scanpy or other table (module docstring, Selecting markers)."""
    m = s.markers
    if fmt in ("seurat", "scanpy"):
        cols = dict(SEURAT if fmt == "seurat" else SCANPY)
        lfc = _number(cols["log2fc"])
        if fmt == "seurat" and cols["log2fc"] not in raw.columns and SEURAT_LN_FC in raw.columns:
            cols["log2fc"] = SEURAT_LN_FC
            lfc = _number(SEURAT_LN_FC) / math.log(2)
            report.append(f"  {SEURAT_LN_FC} (natural log) divided by ln 2 for a log2 fold change")
        absent = [c for c in cols.values() if c not in raw.columns]
        assert not absent, f"{m.file}: a {fmt} table needs the columns {absent} (columns: {raw.columns})"
        t = raw.select(set=pl.col(cols["set"]), name=pl.col(cols["gene"]), log2fc=lfc, padj=_number(cols["padj"]))
        t = t.filter((pl.col("padj") <= m.max_padj) & (pl.col("log2fc") >= m.min_log2fc))
        report.append(f"  adjusted p <= {m.max_padj:g} and log2 fold change >= {m.min_log2fc:g}: {t.height:,} rows")
        return t
    assert raw.width >= 2, f"{m.file}: a marker table needs a set column and a gene column"
    a, b = m.set_column or raw.columns[0], m.gene_column or raw.columns[1]
    for c in (a, b, *([m.weight_column] if m.weight_column else [])):
        assert c in raw.columns, f"{m.file}: no column {c!r} (columns: {raw.columns})"
    report.append(f"  sets from column {a!r}, genes from column {b!r}"
                  + (f", weights from {m.weight_column!r}" if m.weight_column else ""))
    if not m.weight_column:
        return raw.select(set=pl.col(a), name=pl.col(b))
    t = raw.select(set=pl.col(a), name=pl.col(b), weight=_number(m.weight_column))
    if m.min_weight is not None:
        t = t.filter(pl.col("weight") >= m.min_weight)
        report.append(f"  weight >= {m.min_weight:g}: {t.height:,} rows")
    return t


def format_counts(t: pl.DataFrame) -> str:
    """The fewest and most markers of a set, as text."""
    n = t.group_by("set").len()["len"]
    return f"{n.min():,} to {n.max():,} per set"


# ---- matching names to genes ----------------------------------------------------------------------------------------
def mapped_names(s: Settings, t: pl.DataFrame, report: list[str]) -> pl.DataFrame:
    """t with a column label: each name's annotation gene label(s) by the [names] mapping (one row per label), or
    the name itself where the mapping does not list it (module docstring, Matching, step 1)."""
    if s.names.mapping is None:
        return t.with_columns(label=pl.col("name"))
    table = pl.read_csv(s.names.mapping, separator="\t", infer_schema=False)
    assert table.width >= 2, f"{s.names.mapping}: needs two columns (marker-file name, gene label)"
    a, b = s.names.from_column or table.columns[0], s.names.to_column or table.columns[1]
    for c in (a, b):
        assert c in table.columns, f"{s.names.mapping}: no column {c!r} (columns: {table.columns})"
    pairs = (table.select(name=pl.col(a).str.strip_chars(), mapped=pl.col(b).str.strip_chars()).drop_nulls()
             .filter((pl.col("name") != "") & (pl.col("mapped") != "")).unique(maintain_order=True))
    out = t.join(pairs, on="name", how="left", maintain_order="left")
    listed = out.filter(pl.col("mapped").is_not_null())["name"].n_unique()
    report.append(f"names mapped by {s.names.mapping.name}: {listed:,} of {t['name'].n_unique():,} names "
                  f"({pairs.height:,} pairs in the table); the others are kept as written")
    return out.with_columns(label=pl.coalesce("mapped", "name")).drop("mapped")


def gene_bodies(s: Settings, cgs: PerCG, report: list[str]) -> tuple[pl.DataFrame, set[str]]:
    """(the kept genes' bodies: label, gene_id, chrom, strand, start, end, the genes builder's tables less
    skip_tss_bp at the TSS end, with empty bodies kept (start >= end) so that they can be reported; the gene labels
    of every annotation gene on the chromosomes used, kept or not)."""
    gs = genes_builder.Settings(reference=s.reference, annotation=s.annotation, out=s.out,
                                chromosomes=s.chromosomes, chromosome_names=s.chromosome_names,
                                genes=genes_builder.Genes(label=s.names.match, biotypes=s.genes.biotypes,
                                                          transcript_tag=s.genes.transcript_tag))
    on, transcripts, exons = genes_builder.read_genes(gs, cgs, report)
    kept, transcripts = genes_builder.filter_genes(gs, on, transcripts, report)
    table, _, _, _ = genes_builder.gene_tables(kept, transcripts, exons, report)
    skip = s.body.skip_tss_bp
    bodies = table.select(
        "label", "gene_id", "chrom", "strand",
        start=pl.when(pl.col("strand") == "-").then(pl.col("start")).otherwise(pl.col("start") + skip),
        end=pl.when(pl.col("strand") == "-").then(pl.col("end") - skip).otherwise(pl.col("end")))
    return bodies, set(on["label"].drop_nulls())


def match(s: Settings, t: pl.DataFrame, bodies: pl.DataFrame, known: set[str], report: list[str]
          ) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(matched: t's columns with gene_id, chrom, strand, start, end, one row per marker and gene, empty bodies
    removed; unmatched: set, name, why). Module docstring, Matching, step 2."""
    def key(e: pl.Expr) -> pl.Expr:
        e = genes_builder.unversioned(e) if s.names.match == "gene_id" else e
        return e.str.to_lowercase() if s.names.ignore_case else e

    t = t.with_columns(_key=key(pl.col("label")))
    hits = t.join(bodies.with_columns(_key=key(pl.col("label"))).drop("label"),
                  on="_key", how="left", maintain_order="left")
    known_keys = set(pl.Series(sorted(known), dtype=pl.String).to_frame("x").select(key(pl.col("x")))["x"])
    found = hits.filter(pl.col("gene_id").is_not_null())
    empty = found.filter(pl.col("start") >= pl.col("end"))
    matched = found.filter(pl.col("start") < pl.col("end")).drop("_key")
    missing = hits.filter(pl.col("gene_id").is_null()).with_columns(
        why=pl.when(pl.col("_key").is_in(list(known_keys))).then(pl.lit("in the annotation but not kept "
                                                                        "(biotypes, transcript_tag)"))
        .otherwise(pl.lit("not in the annotation")))
    unmatched = pl.concat([
        missing.select("set", "name", "why"),
        empty.select("set", "name", why=pl.lit(f"gene body empty after skip_tss_bp = {s.body.skip_tss_bp}"))])
    unmatched = unmatched.unique(maintain_order=True)
    n_names = t["name"].n_unique()
    gone = unmatched.filter(~pl.col("name").is_in(matched["name"].implode()))["name"].n_unique()
    by_why = unmatched.group_by("why", maintain_order=True).agg(pl.col("name").n_unique(), pl.col("name").head(3)
                                                                .alias("e"))
    report.append(f"matched to genes ({s.names.match}" + (", ignoring case" if s.names.ignore_case else "")
                  + f"): {n_names - gone:,} of {n_names:,} names, {matched.height:,} marker genes")
    for why, n, e in by_why.iter_rows():
        report.append(f"  {why}: {n:,} names, e.g. {', '.join(e)}")
    if gone > n_names / 2:
        # the commonest causes: another species' capitalisation, Ensembl ids against names, version suffixes
        names = set(missing["label"])
        lower = {x.lower() for x in known}
        bare = {x.split(".")[0] for x in known}
        report.append(f"  WARNING: most names are unmatched; {sum(x.lower() in lower for x in names):,} would match "
                      f"ignoring case, {sum(x.split('.')[0] in bare for x in names):,} without a version suffix "
                      "(check [names] match, the species, or give a mapping)")
    return matched, unmatched


def top_markers(s: Settings, matched: pl.DataFrame, report: list[str]) -> pl.DataFrame:
    """matched with each set's top `top` names by log2 fold change or weight (all genes of a kept name stay; ties in
    file order), or unchanged when top is 0 (module docstring, Selecting markers, top)."""
    top = s.markers.top
    if not top:
        return matched
    by = next((c for c in ("log2fc", "weight") if c in matched.columns), None)
    if by is None:
        raise SystemExit("\n".join(report) + "\n[markers] top needs a score: log2 fold changes (seurat, scanpy) or "
                         "weight_column (table)")
    # matched keeps the marker file's order, so each name's first row gives its place among ties
    names = (matched.unique(["set", "name"], keep="first", maintain_order=True).with_row_index("_row")
             .sort(["set", by, "_row"], descending=[False, True, False], nulls_last=True)
             .group_by("set", maintain_order=True).head(top).select("set", "name"))
    kept = matched.join(names, on=["set", "name"], how="semi", maintain_order="left")
    report.append(f"top {top} matched markers per set by {by}: {kept['name'].n_unique():,} names, {kept.height:,} "
                  "genes")
    return kept


def drop_small_sets(s: Settings, matched: pl.DataFrame, report: list[str]) -> pl.DataFrame:
    """matched without the sets of fewer than min_genes genes; stops if no set is left."""
    n = matched.group_by("set").agg(genes=pl.col("gene_id").n_unique())
    small = n.filter(pl.col("genes") < s.markers.min_genes)
    if small.height:
        report.append(f"sets with fewer than {s.markers.min_genes} genes dropped: {small.height:,}, e.g. "
                      + ", ".join(f"{a} ({b})" for a, b in small.sort("genes").head(5).iter_rows()))
    matched = matched.filter(~pl.col("set").is_in(small["set"].implode()))
    if matched.height == 0:
        raise SystemExit("\n".join(report) + f"\nno set has {s.markers.min_genes} or more matched genes")
    return matched


# ---- outputs --------------------------------------------------------------------------------------------------------
def cgs_per_label(cgs: PerCG, regions: pl.DataFrame) -> pl.DataFrame:
    """label, cgs: the reference CGs in each label's regions (merged per label, so no CG is counted twice)."""
    counts: dict[str, int] = {}
    for (label, chrom), d in regions.group_by("label", "chrom"):
        pos = cgs.get(chrom)
        if pos is None:
            continue
        n = np.searchsorted(pos, d["end"].to_numpy()) - np.searchsorted(pos, d["start"].to_numpy())
        counts[label] = counts.get(label, 0) + int(n.sum())
    return pl.DataFrame({"label": list(counts), "cgs": list(counts.values())},
                        schema={"label": pl.String, "cgs": pl.Int64})


def build(s: Settings, say=print) -> dict:
    """Runs the builder (the module docstring's steps and outputs); returns the regions, markers and labels tables."""
    report: list[str] = []
    cgs = load_cgs(s.reference, s.chromosomes)
    report.append(f"reference: {sum(len(p) for p in cgs.values()):,} CGs on {len(cgs)} chromosomes")
    t = select_markers(s, report)
    t = mapped_names(s, t, report)
    bodies, known = gene_bodies(s, cgs, report)
    matched, unmatched = match(s, t, bodies, known, report)
    matched = top_markers(s, matched, report)
    matched = drop_small_sets(s, matched, report)

    # one interval per set and run of overlapping or touching bodies of its genes; sets may overlap each other
    regions = (bed.merge(matched.select("chrom", "start", "end", label="set"), ["label"])
               .select("chrom", "start", "end", "label").sort("chrom", "start", "end", "label"))
    labels = (regions.group_by("label").agg(intervals=pl.len(), bp=(pl.col("end") - pl.col("start")).sum())
              .join(matched.group_by(label=pl.col("set")).agg(genes=pl.col("gene_id").n_unique()), on="label")
              .join(cgs_per_label(cgs, regions), on="label", how="left").with_columns(pl.col("cgs").fill_null(0))
              .select("label", "genes", "intervals", "bp", "cgs").sort("label"))
    several = matched.group_by("gene_id").agg(pl.col("set").n_unique()).filter(pl.col("set") > 1).height
    report.append(f"output: {regions.height:,} intervals, {labels.height:,} sets, "
                  f"{matched['gene_id'].n_unique():,} genes ({several:,} in several sets)")

    s.out.mkdir(parents=True, exist_ok=True)
    bed.write(s.out / "regions.bed", regions,
              bed.provenance("template-mc-regions markers", s,
                             {"reference": s.reference, "annotation": s.annotation, "markers.file": s.markers.file,
                              "names.mapping": s.names.mapping, "chromosome_names": s.chromosome_names})
              + ["labels: sets of marker genes (gene bodies; labels may overlap)"])
    first = ["set", "name", "label", "gene_id", "chrom", "strand", "start", "end"]
    markers = matched.select(*first, *[c for c in matched.columns if c not in first]).sort("set", "chrom", "start")
    markers.write_csv(s.out / "markers.tsv", separator="\t")
    unmatched.write_csv(s.out / "unmatched.tsv", separator="\t")
    labels.write_csv(s.out / "labels.tsv", separator="\t")
    (s.out / "summary.txt").write_text("\n".join(report) + "\n")
    if s.path is not None:
        shutil.copyfile(s.path, s.out / "settings.toml")
    for line in report:
        say(line)
    say(f"wrote {s.out}")
    return {"regions": regions, "markers": markers, "labels": labels}
