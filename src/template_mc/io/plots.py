"""UMAP plots of a run's cells, one per column of its cells.tsv that [outputs] umap_colors names (metadata such as
timepoint, plate or prep, or the run's own columns such as calls, level or cluster).

    [outputs] umap = true
              umap_colors = ["TimePoint", "calls:log", {column = "plate", kind = "categorical"}]
    template-mc plot SETTINGS [--columns c1 c2:log c3:categorical ...]    the same for a finished run

template-mc run writes them into runs/<name>/umap/ when umap_colors is set: umap_<column>.png, each with its caption
in umap_<column>_caption.txt. Holdout cells are never drawn (they are embedded but not examined).

Each entry (settings.UmapColor) is a column with how to colour it:
  kind    continuous   a colour scale (the column must be numeric), from the 1st to the 99th percentile
          categorical  one colour per value: numbers in increasing order, other values largest first; past
                       MAX_CATEGORIES the rest (the last numbers, the smallest groups) are pooled as "other" (grey)
          auto         continuous when the column is numeric with more than MAX_CATEGORIES values, else categorical
  scale   linear or log (continuous only); auto: log when all values are positive and span more than a hundredfold,
          as calls do. On a log scale, cells with a value of 0 or below have no colour and are drawn as missing
Written as a name ("plate"), a name with options in any order ("calls:log", "TimePoint:categorical",
"level:continuous:linear"; at most one kind and one scale), or in the settings a table {column = ..., kind = ...,
scale = ...}. Each column may be named once (its plot is umap_<column>.png).
Cells are drawn in a random order, so no category hides another by being drawn last; cells with no value are drawn
first, in light grey.
"""
from pathlib import Path

import numpy as np
import polars as pl

MAX_CATEGORIES = 20
# a fixed categorical order (Tableau 20, strong tones first, then their light partners)
PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22",
           "#7f7f7f", "#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5", "#c49c94", "#f7b6d2", "#9edae5",
           "#dbdb8d", "#c7c7c7"]
OTHER, MISSING = "#b0b0b0", "#e6e6e6"


def safe(name: str) -> str:
    """A column name as part of a file name: characters other than letters, digits, _ - . replaced by _."""
    return "".join(ch if ch.isalnum() or ch in "_-." else "_" for ch in name)


def is_continuous(values: pl.Series) -> bool:
    """Kind auto: continuous when the column is numeric with more than MAX_CATEGORIES values."""
    return values.dtype.is_numeric() and values.drop_nulls().n_unique() > MAX_CATEGORIES


def umap_panels(cells: pl.DataFrame, colors: list, out: Path, run_name: str, split: str | None,
                seed: int = 0) -> list[Path]:
    """One UMAP per entry of colors (settings.UmapColor, or a name or "name:kind:scale" string); returns the images
    written. split: the cells table's split column ([design] split), whose holdout cells are not drawn; None for a
    table without splits (every cell drawn)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, Normalize
    from matplotlib.lines import Line2D
    from template_mc.io.settings import UmapColor, umap_color

    specs = [c if isinstance(c, UmapColor) else umap_color(c, "plot") for c in colors]
    assert {"umap_x", "umap_y"} <= set(cells.columns), "plot: the cells table has no UMAP ([outputs] umap = true)"
    missing = [c.column for c in specs if c.column not in cells.columns]
    assert not missing, f"plot: no columns {missing} in the cells table"
    names = [c.column for c in specs]
    twice = sorted({c for c in names if names.count(c) > 1})
    assert not twice, f"plot: columns {twice} named more than once (each column has one plot, umap_<column>.png)"
    t = cells.filter(pl.col("umap_x").is_not_null() & pl.col("umap_x").is_finite())
    if split is not None:
        assert split in cells.columns, f"plot: no split column {split!r} ([design] split) in the cells table"
        t = t.filter(pl.col(split).cast(pl.String) != "holdout")
    order = np.random.default_rng(seed).permutation(t.height)
    t = t[order]
    x, y = t["umap_x"].to_numpy(), t["umap_y"].to_numpy()
    size = float(np.clip(20_000 / max(t.height, 1), 0.3, 8))
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for spec in specs:
        col = spec.column
        v = t[col]
        kind = spec.kind if spec.kind != "auto" else ("continuous" if is_continuous(v) else "categorical")
        assert kind == "categorical" or v.dtype.is_numeric(), \
            f"plot {col}: a continuous colour needs a numeric column (its type is {v.dtype})"
        fig, ax = plt.subplots(figsize=(7.5, 6))
        none = v.is_null().to_numpy()
        if v.dtype.is_float():
            none |= ~np.isfinite(v.fill_null(np.nan).to_numpy())
        if kind == "continuous":
            vals = v.cast(pl.Float64).fill_null(np.nan).to_numpy()
            ok = ~none
            positive = ok & (vals > 0)
            log = (spec.scale == "log" or (spec.scale == "auto" and ok.any() and positive.sum() == ok.sum()
                                           and vals[ok].max() / vals[ok].min() > 100))
            dropped = 0
            if log:                                  # a value of 0 or below has no place on a log scale
                dropped = int((ok & ~positive).sum())
                none = none | (ok & ~positive)
            has = ~none
            ax.scatter(x[none], y[none], s=size, c=MISSING, linewidths=0, rasterized=True)
            vv = vals[has]
            lo, hi = np.percentile(vv, [1, 99]) if vv.size else (1.0, 10.0)
            if log:                                  # the colour scale needs hi above lo
                hi = max(hi, lo * (1 + 1e-9))
                norm = LogNorm(lo, hi)
            else:
                hi = max(hi, lo + 1e-12)
                norm = Normalize(lo, hi)
            sc = ax.scatter(x[has], y[has], s=size, c=vv, cmap="viridis", norm=norm, linewidths=0, rasterized=True)
            fig.colorbar(sc, ax=ax, label=col + (" (log scale)" if log else ""), shrink=0.8)
            how = (f"colour: {col} on a {'log' if log else 'linear'} scale from its 1st to 99th percentile "
                   f"({lo:.3g} to {hi:.3g}; cells beyond take the end colours)"
                   + (f"; {dropped:,} cells with a value of 0 or below cannot be placed on a log scale and are "
                      "drawn as missing" if dropped else ""))
        else:
            has = ~none
            ax.scatter(x[none], y[none], s=size, c=MISSING, linewidths=0, rasterized=True)
            raw = v.to_numpy()[has]
            labels = v.cast(pl.String).to_numpy()[has]
            names, counts = np.unique(labels, return_counts=True)
            if v.dtype.is_numeric():                     # numbers in increasing order (e.g. timepoints)
                value_of = dict(zip(labels, raw))
                ranked = sorted(names, key=lambda n: float(value_of[n]))
                order_text = "in increasing order"
            else:
                ranked = list(names[np.argsort(-counts, kind="stable")])
                order_text = "largest first"
            shown = ranked if len(ranked) <= MAX_CATEGORIES else ranked[:MAX_CATEGORIES - 1]
            colour = {n: PALETTE[k] for k, n in enumerate(shown)}
            ax.scatter(x[has], y[has], s=size, c=[colour.get(n, OTHER) for n in labels], linewidths=0,
                       rasterized=True)
            handles = [Line2D([], [], marker="o", ls="", color=colour[n], label=str(n)) for n in shown]
            if len(shown) < len(ranked):
                handles.append(Line2D([], [], marker="o", ls="", color=OTHER,
                                          label=f"other ({len(ranked) - len(shown)})"))
            ax.legend(handles=handles, title=col, loc="center left", bbox_to_anchor=(1, 0.5), frameon=False,
                      fontsize=8, markerscale=1.2)
            pooled = len(ranked) - len(shown)
            how = (f"colour: {col}, {len(ranked)} values, one colour each, {order_text}"
                   + (f"; the {pooled} {'last' if v.dtype.is_numeric() else 'smallest'} pooled as other (grey)"
                      if pooled else ""))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        ax.set_title(col)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        fig.tight_layout()
        path = out / f"umap_{safe(col)}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        (out / f"umap_{safe(col)}_caption.txt").write_text(
            f"UMAP of run {run_name}'s embedded cells ({t.height:,}"
            + ("; holdout cells not shown" if split is not None else "") + f"), {how}. "
            f"Cells without a value ({int(none.sum()):,}) in light grey. Cells drawn in random order.\n")
        written.append(path)
    return written
