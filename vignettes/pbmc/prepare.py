"""Prepares the PBMC vignette's inputs from public files (README.md in this folder says where to get them).

    python prepare.py --h5 GSE303678_pbmc.h5 --genome hg38.fa.gz --ccres GRCh38-cCREs.V4.bed --out DIR

Writes into DIR:
  hg38_cgs.npz       the CG positions of chr1-chr22 (the reference for template-mC)
  ccre_types.bed     ENCODE cCREs labelled by their type (PLS, pELS, dELS, CA-H3K4me3, CA-CTCF, CA-TF, CA, TF)
  blocks.bed         the genome in 10 Mb blocks, each its own label
  cells.tsv          one row per cell: h5 file, dataset, cell type, split and fold
  settings.toml      the run's settings

Cells are grouped by the first 10 bases of their barcode (the first round of indexing). Groups are dealt to fold 0
and fold 1 in turn, and every fifth group is a test group, so cells that were indexed together share a fold and a
split.
"""
import argparse
from pathlib import Path

import h5py
import numpy as np
import polars as pl

from template_mc.io.reference import fasta_cgs

HERE = Path(__file__).resolve().parent
BLOCK_BP = 10_000_000


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--h5", type=Path, required=True)
    ap.add_argument("--genome", type=Path, required=True)
    ap.add_argument("--ccres", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    autosomes = [f"chr{i}" for i in range(1, 23)]

    # the reference CGs (reading the genome takes a few minutes)
    ref = a.out / "hg38_cgs.npz"
    if not ref.exists():
        cgs = fasta_cgs(a.genome)
        np.savez(ref, **{c: cgs[c] for c in autosomes})
    cgs = np.load(ref)
    print(f"reference: {sum(len(cgs[c]) for c in autosomes):,} CGs on chr1-chr22")

    # ENCODE cCREs labelled by type, and 10 Mb blocks
    ccres = pl.read_csv(a.ccres, separator="\t", has_header=False,
                        new_columns=["chrom", "start", "end", "dhs", "ccre", "type"])
    ccres = ccres.filter(pl.col("chrom").is_in(autosomes)).sort("chrom", "start")
    ccres.select("chrom", "start", "end", "type").write_csv(a.out / "ccre_types.bed", separator="\t",
                                                            include_header=False)
    print("cCREs by type:", dict(ccres["type"].value_counts(sort=True).iter_rows()))
    blocks = []
    for c in autosomes:
        end = int(cgs[c][-1]) + 2
        for s in range(0, end, BLOCK_BP):
            blocks.append((c, s, min(s + BLOCK_BP, end), f"{c}:{s // 1_000_000}Mb"))
    pl.DataFrame(blocks, schema=["chrom", "start", "end", "label"], orient="row").write_csv(
        a.out / "blocks.bed", separator="\t", include_header=False)

    # the cells table: the labelled cells that have calls in the h5 file
    types = pl.read_csv(HERE / "cell_types.tsv", separator="\t")
    with h5py.File(a.h5) as h5:
        present = set(h5["CG"].keys())
    types = types.filter(pl.col("barcode").is_in(list(present)))
    group = types["barcode"].str.slice(0, 10)
    order = {g: i for i, g in enumerate(sorted(group.unique()))}
    index = group.replace_strict(order, return_dtype=pl.Int64)
    cells = types.with_columns(
        h5=pl.lit(str(a.h5.resolve())), dataset=pl.format("/CG/{}/1", "barcode"),
        index_group=group, fold=index % 2,
        split=pl.when(index % 5 == 4).then(pl.lit("test")).otherwise(pl.lit("train")))
    cells.write_csv(a.out / "cells.tsv", separator="\t")
    print(f"cells: {cells.height:,}; by split {dict(cells['split'].value_counts().iter_rows())}; "
          f"by fold {dict(cells['fold'].value_counts().iter_rows())}")

    (a.out / "settings.toml").write_text(SETTINGS)
    print(f"wrote {a.out}")


SETTINGS = """[data]
cells = "cells.tsv"
reference = "hg38_cgs.npz"
position_base = 1

[design]
split = "split"
fold = "fold"

[tree]
order = ["ccre", "blocks"]
min_cgs = 1000

[tree.sources.ccre]
drop_unlabeled = true
file = "ccre_types.bed"

[tree.sources.blocks]
file = "blocks.bed"

[method]
pseudogroups = 60
region_set_pcs = 30

[outputs]
clusters = 12

[run]
store = "store"
runs = "runs"
name = "pbmc"
workers = 16
"""


if __name__ == "__main__":
    main()
