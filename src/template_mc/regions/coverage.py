"""Command coverage: how much of a reference genome's CGs one or more BED files cover, in total and per label.

    template-mc-regions coverage BED [BED ...] --reference REF [--chromosomes chr1 chr2 ...] [--chrom-sizes FILE]
                                 [--by-label] [--per-cell 0.01] [--out TABLE.tsv]

Terms
  reference CGs  every CG of the reference (FASTA or .npz of CG positions, as template-mC reads it) on the chosen
                 chromosomes: by default every chr<number> or <number> (autosomes), as in a template-mc run
  covered        a CG whose C lies inside an interval (start <= position < end). Overlapping intervals are merged
                 before counting, so no CG or base is counted twice: within a file for its total, within a label
                 for the label's row
  genome bp      the chosen chromosomes' lengths: from --chrom-sizes, the FASTA, or an .npz made by
                 template-mc-regions reference (which stores them); unknown for an .npz without stored sizes, and the
                 columns that need it are then left empty

Columns (one row per file, and with --by-label one per file and label)
  regions           intervals on the chosen chromosomes (intervals elsewhere are counted in the printed notes)
  median_bp         their median width
  bp                bases covered (merged)
  genome_pct        bp as a share of genome bp
  cgs               reference CGs covered
  cgs_pct           cgs as a share of the reference CGs
  cgs_per_kb        cgs per 1,000 bp covered
  density_vs_genome cgs_per_kb relative to the genome's (reference CGs per genome kb): 1 is the genome average
  calls_per_cell    with --per-cell f: cgs x f, the calls a cell measuring a share f of all CGs would have there
"""
import argparse
from pathlib import Path
from typing import cast

import numpy as np
import polars as pl

from template_mc.io import bed
from template_mc.io.reference import chrom_sizes, load_cgs, read_chrom_sizes

HELP = "CG coverage of BED files against a reference genome, per file and optionally per label"


def count_cgs(iv: pl.DataFrame, cgs: dict[str, np.ndarray]) -> np.ndarray:
    """Reference CGs inside each interval (a CG inside two overlapping intervals is counted in both)."""
    out = np.zeros(iv.height, np.int64)
    chrom, start, end = iv["chrom"].to_numpy(), iv["start"].to_numpy(), iv["end"].to_numpy()
    for c, p in cgs.items():
        on = chrom == c
        if on.any():
            out[on] = np.searchsorted(p, end[on]) - np.searchsorted(p, start[on])
    return out


def chrom_lengths(reference: Path, chrom_sizes_file: Path | None, chromosomes: list[str]) -> int | None:
    """The chromosomes' total length: from the sizes file, else from the reference (None if it has no sizes)."""
    sizes = read_chrom_sizes(chrom_sizes_file) if chrom_sizes_file else chrom_sizes(reference)
    if sizes is None:
        return None
    missing = [c for c in chromosomes if c not in sizes]
    assert not missing, f"no sizes for {missing}"
    return sum(sizes[c] for c in chromosomes)


def table(files: list[Path], cgs: dict[str, np.ndarray], genome_bp: int | None, by_label: bool,
          per_cell: float | None, note=print) -> pl.DataFrame:
    """The coverage table (the module docstring's columns); note: where the intervals off the chosen chromosomes are
    reported."""
    n_cgs = sum(len(p) for p in cgs.values())
    rows = []
    for path in files:
        iv = bed.read(path).intervals
        off = iv.filter(~pl.col("chrom").is_in(list(cgs)))
        if off.height:
            top = off.group_by("chrom").len().sort("len", descending=True).head(5).rows()
            note(f"{path.name}: {off.height:,} intervals off the chosen chromosomes, e.g. "
                 + ", ".join(f"{c} {n:,}" for c, n in top))
        iv = iv.filter(pl.col("chrom").is_in(list(cgs))).with_columns(width=pl.col("end") - pl.col("start"))
        groups = [("(all)", iv)]
        if by_label:
            groups += [(lab, d) for (lab,), d in iv.group_by("label", maintain_order=True)]
        for label, d in groups:          # (cast below: a numeric column with rows has a number for its median)
            m = bed.merge(d, [])
            bp = int((m["end"] - m["start"]).sum())
            k = int(count_cgs(m, cgs).sum())
            rows.append({"file": path.name, "label": label, "regions": d.height,
                         "median_bp": int(cast(float, d["width"].median())) if d.height else 0, "bp": bp,
                         "genome_pct": round(100 * bp / genome_bp, 4) if genome_bp else None,
                         "cgs": k, "cgs_pct": round(100 * k / n_cgs, 4),
                         "cgs_per_kb": round(1000 * k / bp, 2) if bp else None,
                         "density_vs_genome": round((k / bp) / (n_cgs / genome_bp), 3) if genome_bp and bp
                         else None,
                         **({"calls_per_cell": round(k * per_cell, 1)} if per_cell else {})})
    return pl.DataFrame(rows)


def add_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("beds", type=Path, nargs="+", metavar="BED", help="BED files (4 columns: the 4th is the label)")
    ap.add_argument("--reference", type=Path, required=True,
                    help="the reference genome: FASTA (.fa, .fa.gz) or .npz of CG positions")
    ap.add_argument("--chromosomes", nargs="+", help="chromosomes to use (default: every chr<number> or <number>)")
    ap.add_argument("--chrom-sizes", type=Path, help="chromosome sizes (two columns), for genome bp with an .npz")
    ap.add_argument("--by-label", action="store_true", help="also one row per label")
    ap.add_argument("--per-cell", type=float, help="a cell's share of CGs measured, e.g. 0.01: adds calls_per_cell")
    ap.add_argument("--out", type=Path, help="write the table here (tab-separated)")


def main(a: argparse.Namespace) -> None:
    cgs = load_cgs(a.reference, a.chromosomes)
    genome_bp = chrom_lengths(a.reference, a.chrom_sizes, list(cgs))
    n = sum(len(p) for p in cgs.values())
    print(f"reference: {n:,} CGs on {len(cgs)} chromosomes"
          + (f", {genome_bp:,} bp ({1000 * n / genome_bp:.2f} CGs per kb)" if genome_bp else
             " (genome bp unknown for this .npz: remake it with template-mc-regions reference, or give "
             "--chrom-sizes, for genome_pct and density_vs_genome)"))
    t = table(a.beds, cgs, genome_bp, a.by_label, a.per_cell)
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=250, fmt_str_lengths=40,
                   tbl_hide_dataframe_shape=True, tbl_hide_column_data_types=True, thousands_separator=True):
        print(t)
    if a.out:
        t.write_csv(a.out, separator="\t")
        print(f"wrote {a.out}")
