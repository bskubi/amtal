"""A small fake atlas on disk, in the real layout:
amethyst h5 files per well (/CG/<cell>/1: chr, pos, c, t), the reference CGs (.npz), a region-set BED of 20 kb
tiles, lineage labels, a cells table (cells_mt.tsv) and a settings file (template_mc.toml).

Two lineages of two subtypes each, on four chromosomes. On every chromosome a third of the 10 kb regions tell the
lineages apart (90% against 10% methylated), a sixth the subtypes (80% against 30%); elsewhere 70%. Each cell covers
about 10% of CGs. The design: 2 preps x 3 days x 4 plates, one embryo per plate and day, three wells per embryo
(one of them test); fold 0 or 1 by well.
"""
from pathlib import Path

import h5py
import numpy as np
import polars as pl

CHROMS = ["chr1", "chr2", "chr3", "chr4"]
ONE_HALF = 'partition = "halves.bed"\nhalf = 1\n'   # the settings' run on half 1: remove for all chromosomes
LENGTH = 1_000_000
CGS = 6_000


def make(folder: Path, n_cells: int = 576, seed: int = 0) -> Path:
    """Writes the fake atlas into folder; returns template-mC's settings file."""
    folder = Path(folder)
    rng = np.random.default_rng(seed)
    cgs = {c: np.sort(rng.choice(LENGTH // 2, CGS, replace=False)) * 2 for c in CHROMS}
    # (the ignore: numpy's stubs read the **kwargs of savez as its allow_pickle)
    np.savez(folder / "cpgs.npz", **cgs)  # pyright: ignore[reportArgumentType]
    (folder / "chrom.sizes").write_text("".join(f"{c}\t{LENGTH}\n" for c in CHROMS))
    (folder / "halves.bed").write_text("".join(f"{c}\t0\t{LENGTH}\t{1 if k % 2 == 0 else 2}\n"     # chr1+3, chr2+4
                                               for k, c in enumerate(CHROMS)))
    region = {c: p // 10_000 for c, p in cgs.items()}
    rows, by_well = [], {}
    for i in range(n_cells):
        prep, plate, day = 1 + i % 2, (i // 2) % 4, (i // 8) % 3
        well_no = (i // 24) % 3
        well = f"P{prep}p{plate}d{day}w{well_no}"
        lineage, sub = rng.integers(2), rng.integers(2)
        depth = rng.uniform(0.07, 0.14)
        entries = []
        for c in CHROMS:
            r = region[c]
            level = np.full(len(r), 0.7)
            level[r % 3 == 0] = 0.9 if lineage == 0 else 0.1
            level[r % 6 == 1] = 0.8 if sub == 0 else 0.3
            idx = np.flatnonzero(rng.random(len(r)) < depth)
            meth = rng.random(len(idx)) < level[idx]
            minus = rng.random(len(idx)) < 0.5                  # + strand at the CG, - strand one after
            for p, mth in zip(cgs[c][idx] + minus, meth):
                entries.append((c.encode(), int(p), int(mth), int(not mth)))
        name = f"cell{i}"
        by_well.setdefault(well, []).append((name, np.array(entries, dtype=[("chr", "S5"), ("pos", "i8"),
                                                                             ("c", "i4"), ("t", "i4")])))
        rows.append({"cell_id": f"{well}/{name}", "well": well, "Prep": prep, "plate": f"P{prep}p{plate}",
                     "TimePoint": 9.0 + 2 * day, "sample_type": "embryo",
                     "split": "test" if well_no == 2 else "train", "fold": well_no % 2, "group": f"l{1 + 2 * lineage + sub}"})
    wells = folder / "wells"
    for well, cells in by_well.items():
        (wells / well).mkdir(parents=True, exist_ok=True)
        with h5py.File(wells / well / f"{well}.h5", "w") as h5:
            for name, table in cells:
                h5[f"CG/{name}/1"] = table
    design = pl.DataFrame(rows)
    design.drop("group").write_csv(folder / "cells.tsv", separator="\t")
    design.select("cell_id", "group").write_csv(folder / "lineages.tsv", separator="\t")
    # the cells table: h5 path and dataset added
    design.drop("group").with_columns(
        dataset=pl.format("/CG/{}/1", pl.col("cell_id").str.split("/").list.get(1)),
        h5=pl.format("wells/{}/{}.h5", "well", "well"),
    ).write_csv(folder / "cells_mt.tsv", separator="\t")
    with open(folder / "windows.bed", "w") as bed:
        for c in CHROMS:
            for a in range(0, LENGTH, 20_000):
                bed.write(f"{c}\t{a}\t{a + 20_000}\tw{c}_{a}\n")
    settings = folder / "template_mc.toml"
    settings.write_text(SETTINGS)
    return settings


SETTINGS = """[data]
cells = "cells_mt.tsv"
reference = "cpgs.npz"
chrom_sizes = "chrom.sizes"
region_sets = "windows.bed"

[design]
keep = ["TimePoint"]
remove = ["plate"]
fit_within = "Prep"
fit_on = "sample_type = 'embryo'"

[method]
pseudogroups = 12
region_set_pcs = 6
max_templates = 5

[outputs]
clusters = 4

[run]
store = "store"
runs = "runs"
partition = "halves.bed"
half = 1
workers = 2
"""
