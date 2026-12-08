"""Reading a gene annotation (GTF or GFF3, plain or gzipped) into genes, transcripts and exons.

Terms
  gene         a gene of the annotation: its id (gene_id, or the GFF3 ID without a "gene:" prefix), name (gene_name, or
               Name; the id if it has none), biotype (gene_type, gene_biotype or biotype), chromosome and strand
  transcript   a transcript of a gene, with its tags (GTF: every `tag "..."`; GFF3: the comma-separated tag attribute)
  exon         an exon of a transcript. Positions are converted to 0-based, end excluded

GTF: every exon line names its gene_id and transcript_id; transcript and gene lines are used for names, biotypes and
tags where present. GFF3: exons point to their transcript by Parent, and transcripts to their gene by Parent; whatever
type those features have (mRNA, lnc_RNA, transcript, ...). Other lines (CDS, UTR, start_codon, ...) are not used.
"""
import gzip
import re
from pathlib import Path

import polars as pl

GTF_ATTRIBUTE = re.compile(r'(\S+) "([^"]*)"')
BIOTYPE_KEYS = ("gene_type", "gene_biotype", "biotype")


def _open(path: Path):
    return gzip.open(path, "rt") if str(path).endswith(".gz") else open(path)


def _is_gff3(path: Path) -> bool:
    """GFF3 if the first feature line's attributes are key=value, GTF if key "value"."""
    with _open(path) as f:
        for line in f:
            if line.startswith("##gff-version 3"):
                return True
            if line.startswith("#") or not line.strip():
                continue
            attributes = line.rstrip("\n").split("\t")[8]
            return not GTF_ATTRIBUTE.search(attributes)
    raise ValueError(f"{path}: no feature lines")


def read(path: Path) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """(genes: gene_id, gene_name, biotype, chrom, strand;
        transcripts: transcript_id, gene_id, tags (a list);
        exons: transcript_id, chrom, start, end (0-based, end excluded))."""
    path = Path(path)
    genes, transcripts, exons = (_read_gff3 if _is_gff3(path) else _read_gtf)(path)
    exons = pl.DataFrame(exons, schema={"transcript_id": pl.String, "chrom": pl.String, "start": pl.Int64,
                                        "end": pl.Int64}, orient="row")
    transcripts = pl.DataFrame(
        [(t, g, tags) for t, (g, tags) in transcripts.items()],
        schema={"transcript_id": pl.String, "gene_id": pl.String, "tags": pl.List(pl.String)}, orient="row")
    genes = pl.DataFrame([(g, *v) for g, v in genes.items()],
                         schema={"gene_id": pl.String, "gene_name": pl.String, "biotype": pl.String,
                                 "chrom": pl.String, "strand": pl.String}, orient="row")
    # only genes with a transcript that has exons, and transcripts of known genes
    transcripts = transcripts.filter(pl.col("transcript_id").is_in(exons["transcript_id"].unique().implode())
                                     & pl.col("gene_id").is_in(genes["gene_id"].implode()))
    genes = genes.filter(pl.col("gene_id").is_in(transcripts["gene_id"].unique().implode()))
    exons = exons.filter(pl.col("transcript_id").is_in(transcripts["transcript_id"].implode()))
    return genes, transcripts, exons


def _read_gtf(path: Path):
    genes: dict[str, list] = {}          # gene_id -> [name, biotype, chrom, strand]
    transcripts: dict[str, tuple] = {}   # transcript_id -> (gene_id, tags)
    exons = []
    with _open(path) as f:
        for line in f:
            if line.startswith("#"):
                continue
            field = line.rstrip("\n").split("\t")
            if len(field) < 9 or field[2] not in ("gene", "transcript", "exon"):
                continue
            pairs = GTF_ATTRIBUTE.findall(field[8])
            a = dict(pairs)
            gene = a.get("gene_id")
            if gene is None:
                continue
            if gene not in genes:
                genes[gene] = [gene, None, field[0], field[6]]
            g = genes[gene]
            if "gene_name" in a:
                g[0] = a["gene_name"]
            if g[1] is None:
                g[1] = next((a[k] for k in BIOTYPE_KEYS if k in a), None)
            t = a.get("transcript_id")
            if t is None:
                continue
            if field[2] == "transcript" or t not in transcripts:
                tags = [v for k, v in pairs if k == "tag"]
                if t in transcripts and not tags:
                    tags = transcripts[t][1]
                transcripts[t] = (gene, tags)
            if field[2] == "exon":
                exons.append((t, field[0], int(field[3]) - 1, int(field[4])))
    return {k: tuple(v) for k, v in genes.items()}, transcripts, exons


def _gff3_attributes(text: str) -> dict[str, str]:
    out = {}
    for part in text.strip().strip(";").split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _strip(identifier: str) -> str:
    """Ensembl's GFF3 writes ids as gene:ENSG..., transcript:ENST...; the prefix is dropped."""
    return identifier.split(":", 1)[1] if re.match(r"^(gene|transcript):", identifier) else identifier


def _read_gff3(path: Path):
    features: dict[str, tuple] = {}      # ID -> (chrom, strand, attributes)
    exon_rows = []                       # (parent ids, chrom, start, end)
    with _open(path) as f:
        for line in f:
            if line.startswith("##FASTA"):
                break
            if line.startswith("#"):
                continue
            field = line.rstrip("\n").split("\t")
            if len(field) < 9:
                continue
            a = _gff3_attributes(field[8])
            if field[2] == "exon":
                exon_rows.append((a.get("Parent", ""), field[0], int(field[3]) - 1, int(field[4])))
            elif "ID" in a:
                features[a["ID"]] = (field[0], field[6], a)
    genes, transcripts, exons = {}, {}, []
    for parents, chrom, start, end in exon_rows:
        for parent in parents.split(","):
            if parent not in features:
                continue
            _, _, ta = features[parent]
            gene_ref = ta.get("Parent", "").split(",")[0]
            if gene_ref not in features:                   # an exon directly under a gene: its own transcript
                gene_ref = parent
            t = _strip(ta.get("transcript_id", parent)) if gene_ref != parent else parent
            if t not in transcripts:
                gchrom, gstrand, ga = features[gene_ref]
                gid = _strip(ga.get("gene_id", gene_ref))
                transcripts[t] = (gid, [x for x in ta.get("tag", "").split(",") if x])
                if gid not in genes:
                    name = ga.get("gene_name", ga.get("Name", gid))
                    biotype = next((ga[k] for k in BIOTYPE_KEYS if k in ga), None)
                    genes[gid] = (name, biotype, gchrom, gstrand)
            exons.append((t, chrom, start, end))
    return genes, transcripts, exons
