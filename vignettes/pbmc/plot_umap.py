"""A UMAP of the PBMC vignette's embedding, one panel per cell type (that type's cells in colour over all cells in
grey), written as umap_by_type.png with its caption in umap_by_type_caption.txt.

    python plot_umap.py RUN_FOLDER OUT_FOLDER

RUN_FOLDER is the run folder (runs/pbmc). The layout is UMAP (umap-learn: 30 neighbours, min_dist 0.3, seed 0) of
the embedding axes in cells.tsv.
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import polars as pl

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import umap  # noqa: E402

HIGHLIGHT = "#2a78d6"      # one hue: the panel's title says which type it shows
BACKGROUND = "#d9d8d4"
INK, MUTED = "#0b0b0b", "#52514e"


def main() -> None:
    run, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    cells = pl.read_csv(run / "cells.tsv", separator="\t")
    axes = [c for c in cells.columns if c.startswith("axis")]
    ok = cells.select(pl.all_horizontal(pl.col(axes).is_not_null())).to_series().to_numpy()
    cells = cells.filter(pl.Series(ok))
    xy = umap.UMAP(n_neighbors=30, min_dist=0.3, random_state=0).fit_transform(cells.select(axes).to_numpy())
    types = cells["type"].value_counts(sort=True)["type"].to_list()          # largest first
    t = cells["type"].to_numpy()
    fig, panels = plt.subplots(2, 3, figsize=(12, 8), sharex=True, sharey=True)
    for ax, ty in zip(panels.flat, types):
        on = t == ty
        ax.scatter(xy[~on, 0], xy[~on, 1], s=3, c=BACKGROUND, linewidths=0, rasterized=True)
        ax.scatter(xy[on, 0], xy[on, 1], s=5, c=HIGHLIGHT, linewidths=0, rasterized=True)
        ax.set_title(f"{ty.replace('_', ' ')}  ({int(on.sum()):,} cells)", color=INK, fontsize=12, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_color(BACKGROUND)
    for ax in panels[-1]:
        ax.set_xlabel("UMAP 1", color=MUTED)
    for ax in panels[:, 0]:
        ax.set_ylabel("UMAP 2", color=MUTED)
    fig.tight_layout()
    fig.savefig(out / "umap_by_type.png", dpi=150)
    (out / "umap_by_type_caption.txt").write_text(
        f"UMAP of the template-mC embedding of {len(t):,} human PBMCs (GEO GSE303678), {len(axes)} embedding axes. "
        "Each panel shows one cell type, as labelled by the dataset's authors, in blue over all cells in grey. "
        "Layout: umap-learn, 30 neighbours, min_dist 0.3, seed 0.\n")
    print(f"wrote {out / 'umap_by_type.png'}")


if __name__ == "__main__":
    main()
