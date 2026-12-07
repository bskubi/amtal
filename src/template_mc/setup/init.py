"""template-mc init: a new project's cells table and settings file, from a metadata table and the h5 files.

    template-mc init --metadata META.tsv --h5 COLUMN (--barcode COLUMN | --dataset COLUMN) --reference REF
                     --out FOLDER [--unit COL] [--keep COL ...] [--remove COL ...] [--group COL]
                     [--test 0.2] [--holdout 0] [--seed 0] [--force]

The metadata table (TSV, or CSV by its .csv name) has one row per cell: its h5 file (--h5; a relative path is read
from the metadata table's folder) and either the path of its calls table inside that file (--dataset) or its name in
the file (--barcode; e.g. amethyst's cell barcode), plus anything else known about the cell. Every column is carried
into the cells table.

Steps
  datasets     with --barcode, each cell's calls table is found by trying, in each h5 file, the layouts in
               LAYOUTS ({b}: the barcode; amethyst's is /CG/<barcode>/1); the first whose table exists, with
               columns chr, pos, c and t, for a cell of that file is used for the whole file. Cells whose table is
               not there are dropped and counted
  position     the position base (0 or 1): the one putting more of a sample of cells' positions exactly on a
               reference CG's C (check.add_exact)
  split, fold  splits.assign: --test of each stratum's cells as test (default 0.2), --holdout of the units
               held out (default none), groups (--group, e.g. a well) kept whole, strata from --keep, folds balanced
               in every combination of --keep and --remove
  settings     settings.toml: [data], [design] (--keep, --remove), [benchmark] with --unit (its other roles are
               inferred: settings.infer_roles), [run]; no region sets (the default genome blocks, [data] blocks_bp)
               and the settings a first run need not change left at their defaults. Every setting is commented
Writes into FOLDER: cells.tsv, cells.tsv.summary.tsv (cells per stratum, split and fold), settings.toml and
init.txt (what was found and decided). An existing settings.toml or cells.tsv is kept unless --force.
Then: template-mc check FOLDER/settings.toml.
"""
import argparse
import os
from pathlib import Path

import h5py
import numpy as np
import polars as pl

LAYOUTS = ("/CG/{b}/1", "/CG/{b}", "/{b}/CG/1", "/{b}/1", "/{b}")      # with --barcode, tried in this order
SAMPLE = 40                                                            # cells read for the position base
NEEDED = {"chr", "pos", "c", "t"}


def add_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--metadata", type=Path, required=True, help="one row per cell: its h5 file, its barcode or "
                                                                 "dataset, and anything known about it (TSV or CSV)")
    ap.add_argument("--h5", required=True, help="the metadata column with each cell's h5 file")
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--barcode", help="the column with each cell's name in its h5 file (its table is found by "
                                         "trying amethyst's layouts)")
    which.add_argument("--dataset", help="the column with the path of each cell's calls table in its h5 file")
    ap.add_argument("--reference", type=Path, required=True, help="the reference genome (FASTA or .npz)")
    ap.add_argument("--out", type=Path, required=True, help="the project folder to write")
    ap.add_argument("--unit", help="the biological replicate column (embryo, organoid, donor), for the benchmark")
    ap.add_argument("--keep", nargs="*", default=[], help="biological columns the correction keeps (timepoint, ...)")
    ap.add_argument("--remove", nargs="*", default=[], help="technical columns the correction removes (plate, ...)")
    ap.add_argument("--group", help="a column whose cells always share split and fold (e.g. a well)")
    ap.add_argument("--test", type=float, default=0.2, help="the share of each stratum's cells made test cells")
    ap.add_argument("--holdout", type=float, default=0.0, help="the share of units (or groups) held out")
    ap.add_argument("--holdout-by", help="hold out whole values of this column (default: --unit)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="replace an existing settings.toml and cells.tsv")


def read_metadata(path: Path) -> pl.DataFrame:
    return pl.read_csv(path, separator="," if path.suffix == ".csv" else "\t", infer_schema=False)


def find_datasets(t: pl.DataFrame, h5_col: str, barcode: str, say=print) -> list[str | None]:
    """Each cell's calls table (module docstring, datasets), None where not found."""
    out: list[str | None] = [None] * t.height
    for (path,), g in t.with_row_index("_row").group_by(h5_col, maintain_order=True):
        with h5py.File(path, "r") as h:
            layout = None
            for b in g[barcode].to_list():
                layout = next((x for x in LAYOUTS if _is_calls(h, x.format(b=b))), None)
                if layout:
                    break
            if layout is None:
                continue
            for row, b in zip(g["_row"].to_list(), g[barcode].to_list()):
                ds = layout.format(b=b)
                if ds in h and isinstance(h[ds], h5py.Dataset):
                    out[row] = ds
    return out


def _is_calls(h: h5py.File, ds: str) -> bool:
    if ds not in h:
        return False
    node = h[ds]
    return isinstance(node, h5py.Dataset) and NEEDED <= set(node.dtype.names or ())


def position_base(t: pl.DataFrame, h5_col: str, dataset: str, reference: Path) -> tuple[int, dict[int, float]]:
    """(the base putting more sampled positions exactly on a reference CG's C, the share for each base)."""
    from template_mc.setup.check import add_exact
    from template_mc.io.reference import load_cgs
    cgs = load_cgs(reference)
    exact = {0: [0, 0], 1: [0, 0]}
    pick = t.sample(min(SAMPLE, t.height), seed=0)
    for f, ds in pick.select(h5_col, dataset).iter_rows():
        with h5py.File(f, "r") as h:
            node = h[ds]
            assert isinstance(node, h5py.Dataset), f"{f}: {ds} is not a table of calls (an h5 dataset)"
            add_exact(exact, node[()], cgs)
    share = {b: x[1] / max(x[0], 1) for b, x in exact.items()}
    return max(share, key=lambda b: share[b]), share


def settings_text(name: str, reference: Path, base: int, keep: list[str], remove: list[str], unit: str | None,
                  workers: int) -> str:
    q = lambda xs: "[" + ", ".join(f'"{x}"' for x in xs) + "]"
    unit_line = (f'unit = "{unit}"' if unit else
                 '# unit = "embryo"               # the biological replicate column: most metrics need one')
    return f'''# template-mC settings made by template-mc init. Check them first: template-mc check settings.toml
# Every setting is described in the README ("Settings"); the ones not written here are at their defaults.

[data]
cells = "cells.tsv"                       # made by init: the metadata plus h5, dataset, split and fold
reference = "{reference}"
position_base = {base}                         # found by init from the h5 positions (0: counted from 0)
# no region sets: the region sets are genome blocks of blocks_bp (1 Mb). Add a [tree] or region_sets later.

[design]
split = "split"                           # train, test, holdout (made by init)
fold = "fold"                             # 0 or 1 (made by init)
keep = {q(keep)}{"" if keep else "                          # biology the correction keeps, e.g. [\"timepoint\"]"}
remove = {q(remove)}{"" if remove else "                        # technical factors it removes, e.g. [\"plate\"]"}

[outputs]
clusters = 100                            # k-means clusters of the embedding (also the benchmarks' cell state)
umap = false                              # true needs the umap extra; then umap_colors = ["column", ...]

[benchmark]
{unit_line}
# condition, within_unit and between_unit are inferred from [design] and the cells table when left out;
# template-mc check lists them. Name any technical column outside the design yourself, e.g. within_unit = ["well"].
seed_floor = false                        # true: also run a seed copy, the floor below which differences are noise
# genome_halves = ["size"]                # the held-out-genome metrics: the run again on each half of the genome

[run]
store = "store"                           # the checkpoint store (large: the calls cache)
runs = "runs"
name = "{name}"
workers = {workers}
'''


def main(a: argparse.Namespace, say=print) -> Path:
    from template_mc.setup.splits import assign
    out = Path(a.out)
    settings, cells_path = out / "settings.toml", out / "cells.tsv"
    for f in (settings, cells_path):
        assert a.force or not f.exists(), f"init: {f} exists; use --force to replace it"
    meta_path = Path(a.metadata).resolve()
    t = read_metadata(meta_path)
    report = [f"metadata: {meta_path}: {t.height:,} cells, columns {t.columns}"]
    for c in [a.h5, a.barcode or a.dataset, a.unit, *a.keep, *a.remove, a.group, a.holdout_by]:
        assert c is None or c in t.columns, f"init: no column {c!r} in {meta_path}"
    taken = [c for c in ("h5", "dataset", "split", "fold") if c in t.columns and c not in (a.h5, a.dataset)]
    assert not taken, f"init: the metadata already has columns {taken}, which init writes; rename them"
    t = t.with_columns(h5=pl.Series([str((meta_path.parent / p).resolve()) for p in t[a.h5].to_list()]))
    missing = sorted({p for p in t["h5"].unique().to_list() if not Path(p).exists()})
    assert not missing, f"init: {len(missing)} h5 files missing, e.g. {missing[:3]}"
    if a.barcode:
        found = find_datasets(t, "h5", a.barcode, say)
        t = t.with_columns(dataset=pl.Series(found, dtype=pl.String))
        lost = t["dataset"].null_count()
        report.append(f"datasets: found for {t.height - lost:,} cells (layouts tried: {', '.join(LAYOUTS)})"
                      + (f"; {lost:,} cells without one dropped" if lost else ""))
        t = t.filter(pl.col("dataset").is_not_null())
        assert t.height, "init: no cell's calls table was found; give --dataset with each cell's table path"
    else:
        t = t.with_columns(dataset=pl.col(a.dataset))
    base, share = position_base(t, "h5", "dataset", a.reference)
    from template_mc.setup.check import BASE_MARGIN
    clear = abs(share[0] - share[1]) >= BASE_MARGIN
    report.append(f"position base: {base} (positions exactly on a CG's C counting from 0: {share[0]:.1%}, "
                  f"from 1: {share[1]:.1%})" + ("" if clear else "; not clear from the positions (calls on both "
                  "strands?): check [data] position_base against how the h5 files were made"))
    split, fold, problems = assign(t, a.group, a.holdout, a.holdout_by or (a.unit if a.holdout else None), a.test,
                                   list(a.keep), list(dict.fromkeys([*a.keep, *a.remove])), a.seed)
    t = t.with_columns(split=pl.Series(split.astype(str)), fold=pl.Series(fold))
    counts = dict(t["split"].value_counts().iter_rows())
    report.append("split: " + ", ".join(f"{k} {v:,}" for k, v in sorted(counts.items()))
                  + f"; groups by {a.group or 'cell'}; strata {list(a.keep) or 'none'}")
    report += [f"split: problem: {p}" for p in problems]
    out.mkdir(parents=True, exist_ok=True)
    t.write_csv(cells_path, separator="\t")
    (t.group_by([*a.keep, "split", "fold"]).len("cells").sort([*a.keep, "split", "fold"])
     .write_csv(Path(str(cells_path) + ".summary.tsv"), separator="\t"))
    settings.write_text(settings_text(out.resolve().name, Path(a.reference).resolve(), base, list(a.keep),
                                      list(a.remove), a.unit, min(os.cpu_count() or 1, 16)))
    report.append(f"wrote {cells_path}, {settings} and init.txt; next: template-mc check {settings}")
    (out / "init.txt").write_text("\n".join(report) + "\n")
    for line in report:
        say(line)
    return settings
