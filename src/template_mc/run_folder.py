"""A run's folder, written from its finished stages, and the tree's browser files.

The run folder (<runs>/<name>/):
  cells.tsv        the cells table as read (h5 paths absolute) with every cell's results: status, calls, covered
                   bins, level, pseudogroup, cluster, coefficients t<k>, embedding axes axis<k>, and with [outputs]
                   umap its UMAP layout
  templates.tsv    every learned template's fold agreement, variance share, whether kept, and its name
  region_sets.tsv  the region sets, and which were used
  run.json         the settings and the stages' keys
  summary.txt      the cells, their statuses, the templates kept, the embedding, the part of the genome
  resources.tsv    per stage its wall time, CPU time and peak memory
  stages/<stage>   links into the store
  umap/            one UMAP per [outputs] umap_colors column (plots.py)
"""
import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from template_mc import stages
from template_mc.io import cells
from template_mc.io.reference import chrom_sizes, read_chrom_sizes
from template_mc.io.settings import Settings
from template_mc.io.store import Node, file_fingerprint
from template_mc.stages import Context


# ---- the tree's browser files ----------------------------------------------------------------------------------------
def export_tree(s: Settings, node: Node, stage: Path, out: Path, genome: str | None = None,
                chrom_sizes_file: Path | None = None, log=print) -> Path:
    """The tree's browser files (browser.py) in out, unless already made there from the same tree stage, genome name
    and chromosome sizes. The chromosome sizes: chrom_sizes_file, else [data] chrom_sizes, else the reference's (a
    FASTA, read again for them, or an .npz made by template-mc-regions reference), else each chromosome's last CG + 2
    (browser.export)."""
    from template_mc.io import browser
    assert s.tree is not None
    sizes_file = chrom_sizes_file or s.data.chrom_sizes
    stamp = out / "tree_key.txt"
    made = json.dumps({"tree": node.key, "layout": browser.LAYOUT, "genome": genome,
                       "sizes": file_fingerprint(sizes_file or s.data.reference)}, sort_keys=True)
    if stamp.exists() and stamp.read_text().strip() == made:
        log(f"browser files: up to date in {out}")
        return out
    sizes = read_chrom_sizes(sizes_file) if sizes_file else chrom_sizes(s.data.reference)
    prefixes = list(s.tree.sources)
    browser.export(stage, out, list(s.tree.order), prefixes,
                   stages.tree_provenance(s.tree, s.data.reference, node.key), genome=genome,
                   chrom_sizes=sizes, log=log)
    stamp.write_text(made + "\n")
    log(f"browser files: {out} (tracks/*.bb, bed/*.bed.gz, all_tracks.bed.gz, hub.txt, igv_session.xml, tree.txt)")
    return out


# ---- the run folder --------------------------------------------------------------------------------------------------
def write_run(ctx: Context, nodes: dict[str, Node]) -> Path:
    """The run folder (module docstring), file by file."""
    out = ctx.s.run.runs / ctx.s.run.name
    out.mkdir(parents=True, exist_ok=True)
    folder = {name: ctx.store.folder(node.key) for name, node in nodes.items()}
    write_stage_links(out, folder)
    table = write_cells_table(ctx, folder, out)
    model = stages.Templates.open(folder["model"])
    write_templates(model, out)
    stages.RegionCounts.open(folder["region_counts"]).names.with_columns(
        used=pl.Series(np.asarray(stages.RegionEmbedding.open(folder["region_embedding"]).used))).write_csv(
        out / "region_sets.tsv", separator="\t")
    (out / "run.json").write_text(json.dumps({
        "settings_file": str(ctx.s.path), "settings": dataclasses.asdict(ctx.s),
        "stages": {name: node.key for name, node in nodes.items()},
        "cells_table": cells.fingerprint(ctx.cells)}, indent=1, default=str) + "\n")
    write_summary(ctx, model, table, out)
    if ctx.s.outputs.umap_colors:                  # one UMAP per chosen cells.tsv column (plots.py)
        from template_mc.io import plots
        s = ctx.s
        plots.umap_panels(table, list(s.outputs.umap_colors), out / "umap", s.run.name, s.design.split, s.run.seed)
    ctx.log(f"run folder: {out}")
    return out


def write_stage_links(out: Path, folder: dict[str, Path]) -> None:
    """stages/<stage>: a link to each stage's store folder. Links left by an earlier run of this name are removed
    first, so no link points to a stage this run does not have."""
    links = out / "stages"
    links.mkdir(exist_ok=True)
    for old in links.iterdir():
        if old.is_symlink():                       # anything else (a folder the user put there) is left alone
            old.unlink()
    for name, target in folder.items():
        link = links / name
        assert not link.exists(), f"{link} exists and is not a link; move it to let the run link its stage there"
        link.symlink_to(target)


def write_cells_table(ctx: Context, folder: dict[str, Path], out: Path) -> pl.DataFrame:
    """cells.tsv: the cells table as read (h5 paths absolute), plus every cell's results (cells.RESULT_COLUMNS);
    returns it."""
    co = stages.Coefficients.open(folder["coefficients"])
    coef = np.asarray(co.coefficients)
    coords = np.asarray(stages.Embedding.open(folder["embedding"]).coords)
    t = ctx.cells.drop(cells.LEARNS, cells.USED, strict=False)
    t = t.with_columns(status=pl.Series(np.asarray(co.status)), calls=pl.Series(np.asarray(co.calls)),
                       covered_bins=pl.Series(np.asarray(co.covered_bins)), level=pl.Series(np.asarray(co.levels)),
                       pseudogroup=pl.Series(np.asarray(stages.Pseudogroups.open(folder["pseudogroups"]).pseudogroups)),
                       cluster=pl.Series(np.asarray(stages.Clusters.open(folder["clusters"]).clusters)))
    t = t.hstack(pl.DataFrame(coef.astype(np.float64), schema=[f"t{k + 1}" for k in range(coef.shape[1])]))
    t = t.hstack(pl.DataFrame(coords, schema=[f"axis{k + 1}" for k in range(coords.shape[1])]))
    if ctx.s.outputs.umap:
        t = t.hstack(umap_layout(coords, ctx.s.run.seed))
    t = t.with_columns(pl.col("cluster").replace("", None)).fill_nan(None)
    t.write_csv(out / "cells.tsv", separator="\t", float_precision=6)
    return t


def write_templates(model: stages.Templates, out: Path) -> None:
    """templates.tsv: every learned template's fold agreement, variance share, whether kept, and its name (t<k>)."""
    kept = np.asarray(model.kept)
    number = np.full(len(kept), None, dtype=object)
    number[kept] = [f"t{k + 1}" for k in range(int(kept.sum()))]
    pl.DataFrame({"learned": np.arange(1, len(kept) + 1), "template": number.tolist(),
                  "agreement": np.asarray(model.agreement_all), "variance_share": np.asarray(model.variance_share),
                  "kept": kept}).write_csv(out / "templates.tsv", separator="\t")


def write_summary(ctx: Context, model: stages.Templates, table: pl.DataFrame, out: Path) -> None:
    """summary.txt: the cells, their statuses, the templates kept, the embedding, the part of the genome."""
    s = ctx.s
    kept, agreement = np.asarray(model.kept), np.asarray(model.agreement_all)
    status_counts = table["status"].value_counts(sort=True)
    fr = s.fractions
    lines = [f"cells: {table.height:,} ({int(ctx.learns.sum()):,} train)"
             + (f"; fractions used: train {fr.train:g}, test {fr.test:g}" if fr.train < 1 or fr.test < 1 else ""),
             "coefficients: " + ", ".join(f"{a} {b:,}" for a, b in status_counts.iter_rows()),
             f"templates: {int(kept.sum())} of {len(kept)} learned kept; agreement "
             f"{agreement[kept].min():.3f} to {agreement[kept].max():.3f}",
             f"embedding: {int(kept.sum())} axes; {s.outputs.clusters} clusters",
             ("genome: all" if s.run.partition is None else f"genome: half {s.run.half} of {s.run.partition}")
             + f"; seed {s.run.seed}"]
    (out / "summary.txt").write_text("\n".join(lines) + "\n")


def write_resources(ctx: Context, nodes: dict[str, Node], made: dict[str, dict], extra: dict | None = None) -> Path:
    """<run>/resources.tsv: per stage its wall time, CPU time and peak memory (resources.Monitor), whether made in this
    run or earlier (then as recorded in the stage's node.json when it was made), and the steps after the stages
    (judge)."""
    rows = []
    for name, node in nodes.items():
        r = made.get(name)
        when = "this run" if r is not None else "earlier"
        r = r if r is not None else (ctx.store.resources(node.key) or {})
        rows.append({"step": name, "key": node.key, "made": when, "wall_s": r.get("wall_s"),
                     "cpu_s": r.get("cpu_s"), "peak_rss_gb": r.get("peak_rss_gb")})
    for name, r in (extra or {}).items():
        rows.append({"step": name, "key": "", "made": "this run", "wall_s": r.get("wall_s"), "cpu_s": r.get("cpu_s"),
                     "peak_rss_gb": r.get("peak_rss_gb")})
    path = ctx.s.run.runs / ctx.s.run.name / "resources.tsv"
    pl.DataFrame(rows, schema={"step": pl.String, "key": pl.String, "made": pl.String, "wall_s": pl.Float64,
                               "cpu_s": pl.Float64, "peak_rss_gb": pl.Float64}).write_csv(path, separator="\t")
    return path


def umap_layout(coords: np.ndarray, seed: int) -> pl.DataFrame:
    """A 2-d UMAP of the embedded cells (umap-learn; 30 neighbours, min_dist 0.3); NaN for the others. Where umap-learn
    has compatibility_layout (0.6 on), it is set to True: the layout of 0.5, as before, without the warning that its
    default will change. The seed makes umap-learn run on one thread (its n_jobs warning): the layout is reproducible."""
    import inspect

    ok = np.isfinite(coords).all(1)
    xy = np.full((len(ok), 2), np.nan)
    from umap.umap_ import UMAP
    options: dict[str, Any] = {"n_neighbors": 30, "min_dist": 0.3, "random_state": seed}
    if "compatibility_layout" in inspect.signature(UMAP).parameters:
        options["compatibility_layout"] = True
    xy[ok] = np.asarray(UMAP(**options).fit_transform(coords[ok]))
    return pl.DataFrame({"umap_x": xy[:, 0], "umap_y": xy[:, 1]})
