"""Genome partitions: a BED file that puts regions of the genome into two halves, so that a run on one half and a run
on the other share no CG (the held-out-genome benchmark compares them).

    template-mc-regions partition --by size|cgs|genes|table|blocks --reference REF --out PARTITION.bed
        [--chrom-sizes FILE] [--file FILE] [--block-bp 10000000] [--chromosomes chr1 chr2 ...]

A partition is any BED file whose fourth column is 1 or 2 (the half): every region's label must be one of the two.
Parts of the genome that no region covers are in neither half. Write your own, or make one:
  size     whole chromosomes, ranked by length (bp: --chrom-sizes, else the reference's sizes)
  cgs      whole chromosomes, ranked by number of CGs (--file a FASTA to count them in, else the reference's CGs)
  genes    whole chromosomes, ranked by bp covered by genes (--file a GTF or GFF3; each gene from its first to its
           last exon, overlapping genes merged; names differing only by a "chr" prefix are matched)
  table    whole chromosomes as --file assigns them: per line a chromosome and its half (1, odd or first; 2, even or
           second), tab-separated
  blocks   tiles of --block-bp (default 10 Mb) along every chromosome, alternating halves along the genome (the
           count runs on across chromosomes)
Ranked chromosomes: from the largest, ranks 1, 3, 5... are half 1 and 2, 4, 6... half 2. A whole chromosome's
region is 0 to its length (--chrom-sizes, else the reference's sizes, else its last CG + 2).

In the settings: [run] partition = PARTITION.bed, half = 1 or 2 for a run on one half; [benchmark] partitions = a
list of them, each judged by twin runs on its two halves (benchmark.py).

This module is both the template-mc-regions partition command (making a partition) and the reader runs use
(read, of_bins), which is why it sits in the template-mC package rather than in template_mc.regions.
"""
import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from template_mc.io import bed
from template_mc.io.reference import chrom_sizes, default_chromosomes, fasta_cgs_and_sizes, load_cgs, read_chrom_sizes

HELP = "a genome partition: regions in two halves (by size, CGs, genes, a table or blocks), for held-out runs"
METHODS = ("size", "cgs", "genes", "table", "blocks")
BLOCK_BP = 10_000_000


# ---- making a partition ----------------------------------------------------------------------------------------------
def first_half(names: Sequence[str], values: dict[str, int]) -> NDArray[np.bool_]:
    """Whether each chromosome is in half 1: ranked by values (sizes, CGs, gene coverage) from the largest (ties: in
    the order of names), ranks 1, 3, 5, ... are half 1."""
    missing = [c for c in names if c not in values]
    assert not missing, f"no values (sizes, CG counts or gene coverage) for chromosomes {missing}"
    rank = sorted(range(len(names)), key=lambda i: (-values[names[i]], i))
    first = np.zeros(len(names), bool)
    first[rank[0::2]] = True
    return first


def match_names(values: dict[str, int], names: Sequence[str]) -> dict[str, int]:
    """values re-keyed to `names` where they differ only by a "chr" prefix (a GTF with 1, 2... for chr1, chr2...)."""
    out = dict(values)
    for c in names:
        if c not in out:
            alt = c.removeprefix("chr") if c.startswith("chr") else f"chr{c}"
            if alt in values:
                out[c] = values[alt]
    return out


def gene_coverage(path: Path) -> dict[str, int]:
    """Per chromosome, the bp covered by genes (each gene from its transcripts' first to last exon; overlapping
    genes merged), from a GTF or GFF3 file."""
    from template_mc.regions import annotation
    genes, transcripts, exons = annotation.read(Path(path))
    spans = (exons.join(transcripts.select("transcript_id", "gene_id"), on="transcript_id")
             .group_by("gene_id", "chrom").agg(pl.col("start").min(), pl.col("end").max()))
    merged = bed.merge(spans, [])
    return {str(c): int(bp) for c, bp in merged.group_by("chrom").agg((pl.col("end") - pl.col("start")).sum())
            .iter_rows()}


def read_halves_table(path: Path) -> dict[str, bool]:
    """An explicit assignment: per line a chromosome and its half (1, odd or first; 2, even or second), tab-separated;
    '#' lines and a header line starting with "chrom" skipped. True: half 1."""
    first = {"1": True, "odd": True, "first": True, "2": False, "even": False, "second": False}
    out = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith("#") or line.lower().startswith("chrom"):
            continue
        name, value = line.split("\t")[:2]
        assert value.strip().lower() in first, f"{path}: half {value!r} for {name}: use 1/2, odd/even or first/second"
        out[name.strip()] = first[value.strip().lower()]
    assert out, f"{path}: no chromosomes"
    return out


def lengths(reference: Path, names: Sequence[str], sizes: dict[str, int]) -> dict[str, int]:
    """Each chromosome's length: from sizes, else its last reference CG + 2."""
    missing = [c for c in names if c not in sizes]
    if missing:
        cgs = load_cgs(reference, missing)
        sizes = {**sizes, **{c: int(cgs[c][-1]) + 2 if len(cgs[c]) else 0 for c in missing}}
    return {c: sizes[c] for c in names}


def build(method: str, reference: Path, names: Sequence[str] | None = None, chrom_sizes_file: Path | None = None,
          file: Path | None = None, block_bp: int = BLOCK_BP) -> list[tuple[str, int, int, str]]:
    """The partition's regions (chrom, start, end, "1" or "2"), in chromosome order. names: the chromosomes
    (default: every chr<number> or <number> of the reference)."""
    assert method in METHODS, f"partition: --by one of {METHODS}"
    reference = Path(reference)
    sizes = read_chrom_sizes(chrom_sizes_file) if chrom_sizes_file else (chrom_sizes(reference) or {})
    if names is None:
        records = ([f for f in np.load(reference).files if not f.startswith("__")] if reference.suffix == ".npz"
                   else list(sizes))
        names = default_chromosomes(records)
    names = list(names)
    length = lengths(reference, names, sizes)
    if method == "blocks":
        rows, k = [], 0
        for c in names:
            for s in range(0, length[c], block_bp):
                rows.append((c, s, min(s + block_bp, length[c]), "1" if k % 2 == 0 else "2"))
                k += 1
        return rows
    if method == "table":
        assert file is not None, "partition --by table needs --file: chromosome and half per line"
        table = read_halves_table(Path(file))
        missing = [c for c in names if c not in table]
        assert not missing, f"{file}: no half for {missing}"
        first = np.array([table[c] for c in names])
    else:
        if method == "size":
            values = length
        elif method == "cgs":
            if file is not None:
                wanted = set(names)
                values = {c: len(p) for c, p in fasta_cgs_and_sizes(Path(file), wanted.__contains__)[0].items()}
            else:
                values = {c: len(p) for c, p in load_cgs(reference, names).items()}
        else:
            assert file is not None, "partition --by genes needs --file: a GTF or GFF3 file"
            values = match_names(gene_coverage(Path(file)), names)
        first = first_half(names, values)
    assert first.any() and (~first).any(), "partition: both halves need a chromosome"
    return [(c, 0, length[c], "1" if f else "2") for c, f in zip(names, first)]


# ---- reading a partition ---------------------------------------------------------------------------------------------
def read(path: Path) -> dict[str, tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int8]]]:
    """{chromosome: (starts, ends, halves)}, sorted by start; halves 1 or 2. Overlapping regions are an error."""
    t = bed.read(Path(path)).intervals
    out = {}
    for (c,), g in t.group_by(["chrom"], maintain_order=True):
        g = g.sort("start")
        labels = [str(x).strip() for x in g["label"].to_list()]
        bad = sorted({x for x in labels if x not in ("1", "2")})
        assert not bad, f"{path}: a partition's fourth column is 1 or 2, not {bad[:5]}"
        s, e = g["start"].to_numpy().astype(np.int64), g["end"].to_numpy().astype(np.int64)
        assert (s[1:] >= e[:-1]).all(), f"{path}: overlapping regions on {c}"
        out[str(c)] = (s, e, np.array([int(x) for x in labels], np.int8))
    assert any((h == 1).any() for *_, h in out.values()) and any((h == 2).any() for *_, h in out.values()), \
        f"{path}: both halves (1 and 2) need a region"
    return out


def halves_at(part: dict, chrom: str, pos: NDArray[np.int64]) -> NDArray[np.int8]:
    """The half (1, 2; 0: none) of each position on one chromosome."""
    out = np.zeros(len(pos), np.int8)
    if chrom not in part:
        return out
    s, e, h = part[chrom]
    i = np.searchsorted(s, pos, side="right") - 1      # the last region starting at or before each position
    ok = (i >= 0) & (pos < e[np.clip(i, 0, None)])
    out[ok] = h[i[ok]]
    return out


def of_bins(part: dict, chromosomes: Sequence[str], chrom: NDArray, start: NDArray) -> NDArray[np.int8]:
    """Each cache window's half (1, 2; 0: none), by the position of its start (its first CG). chromosomes: the
    cache's chromosome names; chrom, start: each window's chromosome index and start (cache.py, bins/meta.npz)."""
    out = np.zeros(len(start), np.int8)
    for k, c in enumerate(chromosomes):
        on = chrom == k
        out[on] = halves_at(part, c, np.asarray(start)[on].astype(np.int64))
    return out


# ---- the command -----------------------------------------------------------------------------------------------------
def add_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--by", choices=METHODS, required=True)
    ap.add_argument("--reference", type=Path, required=True, help="the reference CGs (.npz) or a FASTA")
    ap.add_argument("--out", type=Path, required=True, help="the partition BED to write (.bed, or .bed.gz)")
    ap.add_argument("--chrom-sizes", type=Path, help="chromosome lengths (two columns); default the reference's")
    ap.add_argument("--file", type=Path, help="cgs: a FASTA; genes: a GTF or GFF3; table: chromosome and half")
    ap.add_argument("--block-bp", type=int, default=BLOCK_BP, help="blocks: the tile size (default 10,000,000)")
    ap.add_argument("--chromosomes", nargs="+", help="the chromosomes (default: every chr<number> or <number>)")


def main(a: argparse.Namespace) -> None:
    rows = build(a.by, a.reference, a.chromosomes, a.chrom_sizes, a.file, a.block_bp)
    extra = [f"partition by {a.by}" + (f", blocks of {a.block_bp:,} bp" if a.by == "blocks" else "")]
    table = pl.DataFrame(rows, schema={"chrom": pl.String, "start": pl.Int64, "end": pl.Int64, "label": pl.String},
                         orient="row")
    inputs = {"reference": a.reference, "file": a.file, "chrom sizes": a.chrom_sizes}
    bed.write(a.out, table, bed.provenance("template-mc-regions partition", extra=extra, inputs=inputs))
    for h in ("1", "2"):
        bp = sum(e - s for _, s, e, x in rows if x == h)
        print(f"half {h}: {sum(1 for r in rows if r[3] == h):,} regions, {bp:,} bp")
    print(f"wrote {a.out}")
