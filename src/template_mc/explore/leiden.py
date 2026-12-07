"""Leiden clustering of one chosen embedding, over a grid of its parameters ([leiden] in the settings).

    template-mc leiden SETTINGS [--embedding TABLE] [--out DIR]

Meant for the end, once an embedding has been chosen: the default embedding is this run's own (the axes of its
cells.tsv). --embedding takes any other embedding of the run's cells instead: a tab-separated table with a column
cell (the cells' names: cells.names) and numeric columns (its axis* columns if it has any, else every numeric one).

Cells: the run's pool and judged cells ([benchmark] pool and evaluate; judging.annotation_table), or without a
[benchmark] every cell whose split is not holdout, that the embedding places (finite coordinates); holdout cells are
never clustered.

Steps
  graph      for each n_neighbors and weighting: each cell's k nearest cells in the embedding (exact for up to
             EXACT_UP_TO cells, else approximate: pynndescent), weighted as
               umap     the fuzzy simplicial set of UMAP (umap-learn's fuzzy_simplicial_set), as scanpy's
                        neighbours graph
               jaccard  shared neighbours: an edge between i and j (j among i's k, or i among j's) weighted
                        |N(i) and N(j)| / |N(i) or N(j)|, N including the cell itself, as PhenoGraph
             made once and reused for every resolution, objective and seed
  partition  leidenalg on the graph: objective modularity (RBConfigurationVertexPartition, resolution_parameter)
             or cpm (CPMVertexPartition), n_iterations ([leiden] n_iterations; negative: until no improvement), one
             partition per seed 0 .. seeds - 1. One [leiden] resolution grid serves both objectives, but their scales
             differ: for modularity 1 is the classic modularity, while CPM's resolution is an edge-weight density
             that a cluster must exceed, so with weights of at most 1 (umap, jaccard) values near 1 give tiny
             clusters; give CPM its own, much smaller values (e.g. 0.001 to 0.1) in a separate call
For each combination (n_neighbors, weighting, objective, resolution), over its seeds:
  clusters            the median number of clusters
  smallest, median_size  cluster sizes (cells), seed 0
  in_small            the share of cells in clusters of fewer than 10 cells, seed 0
  seed_ari            how alike the seeds' partitions are: the mean ARI over every pair of seeds (1: identical)
  quality             the partition's objective value, seed 0
  ari_<c>, ami_<c>    agreement of seed 0 with each [benchmark] label and condition column present
  wall_s, peak_rss_gb its partitions' time and peak memory (the graph's: in graphs.tsv)
Nothing is chosen: the summary and plots are for choosing.

Writes in DIR (default <runs>/<name>/leiden/): labels.parquet (column cell, then one column per combination and seed,
named k<k>_<weighting>_<objective>_r<resolution>_s<seed>, the resolution as settings.short_number writes it),
summary.tsv, graphs.tsv, summary.png (one line per neighbour count, weighting and objective; colours repeat after
20, then with another line style) with its caption, and umap/ (the embedding's UMAP coloured by seed 0 of each
combination).
"""
import itertools
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp

from template_mc.judge import judging
from template_mc.util.resources import Monitor
from template_mc.io.settings import Settings, short_number

EXACT_UP_TO = 20_000
SMALL = 10


def knn(x: np.ndarray, k: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(indices, distances): each cell's k nearest cells, the cell itself among them (normally first; with
    duplicate coordinates another cell at distance 0 can come first, which changes nothing below)."""
    if len(x) <= EXACT_UP_TO:
        from sklearn.neighbors import NearestNeighbors
        d, i = NearestNeighbors(n_neighbors=k).fit(x).kneighbors(x)
        return i, d
    from pynndescent import NNDescent
    nn = NNDescent(x, n_neighbors=k, random_state=seed, n_jobs=-1).neighbor_graph
    assert nn is not None, "pynndescent gave no neighbour graph (it gives none for compressed indexes)"
    i, d = nn
    return i, d


def graph(x: np.ndarray, k: int, weighting: str, seed: int = 0) -> sp.csr_matrix:
    """The weighted, symmetric kNN graph (module docstring)."""
    idx, dist = knn(x, k, seed)
    n = len(x)
    if weighting == "umap":
        from umap.umap_ import fuzzy_simplicial_set
        g = fuzzy_simplicial_set(x, k, random_state=np.random.RandomState(seed), metric="euclidean",
                                 knn_indices=idx, knn_dists=dist)[0]          # (graph, sigmas, rhos)
        return sp.csr_matrix(g)
    a = sp.csr_matrix((np.ones(idx.size), (np.repeat(np.arange(n), k), idx.ravel())), shape=(n, n))
    pattern = ((a + a.T) > 0).astype(np.float64)                  # the kNN edges, either direction
    shared = (a @ a.T).multiply(pattern).tocoo()                   # |N(i) and N(j)| on those edges
    w = shared.data / (2 * k - shared.data)
    keep = (shared.row != shared.col) & (w > 0)
    return sp.csr_matrix((w[keep], (shared.row[keep], shared.col[keep])), shape=(n, n))


def to_igraph(g: sp.csr_matrix):
    """The graph for leidenalg (made once per graph, reused by every partition of it)."""
    import igraph as ig
    up = sp.triu(g, k=1).tocoo()
    n: int = g.shape[0]  # pyright: ignore[reportOptionalSubscript]  (scipy untyped: shape seen as None)
    gr = ig.Graph(n=n, edges=np.column_stack([up.row, up.col]).tolist(), directed=False)
    gr.es["weight"] = up.data.tolist()
    return gr


def partition(gr, objective: str, resolution: float, seed: int, n_iterations: int):
    """(each cell's cluster, the partition's quality) from leidenalg (module docstring)."""
    import leidenalg
    kind = (leidenalg.RBConfigurationVertexPartition if objective == "modularity"
            else leidenalg.CPMVertexPartition)
    p = leidenalg.find_partition(gr, kind, weights="weight", resolution_parameter=resolution, seed=seed,
                                 n_iterations=n_iterations)
    return np.array(p.membership), float(p.quality())


def combination(k: int, weighting: str, objective: str, resolution: float) -> str:
    """A combination's name in labels.parquet and summary.tsv: k<k>_<weighting>_<objective>_r<resolution>."""
    return f"k{k}_{weighting}_{objective}_r{short_number(resolution)}"


def cells_clustered(s: Settings) -> pl.DataFrame:
    """The reference run's cells that may be clustered (module docstring, "Cells"), before keeping those the
    embedding places: the [benchmark] pool and judged cells, or without a [benchmark] every cell not holdout."""
    if s.benchmark is not None:
        return judging.annotation_table(s)
    t = judging.read_cells(s)
    assert s.design.split in t.columns, \
        f"leiden: no split column {s.design.split!r} ([design] split) in the run's cells"
    return t.filter(pl.col(s.design.split).cast(pl.String) != "holdout")


def coordinates(table: pl.DataFrame, embedding: Path | None) -> np.ndarray:
    """The embedding on the rows of table (the run's cells): the run's own axes, or the table at embedding (module
    docstring), matched by cell name; NaN for a cell it lacks."""
    if embedding is None:
        return judging.axes(table)
    e = judging.read_table(embedding, ("cell",))
    assert "cell" in e.columns, f"{embedding}: needs a column cell and numeric coordinate columns"
    assert not e["cell"].is_duplicated().any(), f"{embedding}: a cell is named more than once"
    columns = [c for c in e.columns if c.startswith("axis")] or [c for c in e.columns
                                                                 if c != "cell" and e[c].dtype.is_numeric()]
    assert columns, f"{embedding}: no numeric columns"
    e = e.select("cell", pl.col(columns).cast(pl.Float64).name.prefix("axis:"))
    return judging.axes(table.select("cell").join(e, on="cell", how="left", maintain_order="left"))


def run(s: Settings, embedding: Path | None = None, out: Path | None = None, log=print) -> Path:
    """The Leiden grid on one embedding (module docstring): embedding a coordinates table (default: this run's own
    axes), out the output folder (default <runs>/<name>/leiden). Returns out."""
    from sklearn.metrics import adjusted_mutual_info_score as ami, adjusted_rand_score as ari
    le = s.leiden
    folder = s.run.runs / s.run.name
    name = s.run.name if embedding is None else Path(embedding).stem
    out = Path(out) if out else folder / "leiden"
    out.mkdir(parents=True, exist_ok=True)
    table = cells_clustered(s)
    x = coordinates(table, embedding)
    placed = np.isfinite(x).all(1)
    table, x = table.filter(pl.Series(placed)), x[placed]
    log(f"leiden: {name}, {len(x):,} cells x {x.shape[1]} dimensions")
    b = s.benchmark
    against = [c for c in ([*b.labels, *b.condition] if b else []) if c in table.columns]

    labels = {"cell": table["cell"].to_list()}
    rows, graphs = [], []
    for k, weighting in itertools.product(le.n_neighbors, le.weighting):
        with Monitor() as m:
            g = graph(x, k, weighting, s.run.seed)
            gr = to_igraph(g)
        graphs.append({"n_neighbors": k, "weighting": weighting, "edges": int(g.nnz // 2), **m.result})
        log(f"leiden: graph k={k} {weighting}: {g.nnz // 2:,} edges, {m.result['wall_s']:.0f} s")
        for objective, res in itertools.product(le.objective, le.resolution):
            name = combination(k, weighting, objective, res)
            parts, quality = [], []
            with Monitor() as m:
                for seed in range(le.seeds):
                    mem, q = partition(gr, objective, res, seed, le.n_iterations)
                    parts.append(mem)
                    quality.append(q)
                    labels[f"{name}_s{seed}"] = mem.tolist()
            first = parts[0]
            sizes = np.bincount(first)
            pairs = list(itertools.combinations(range(len(parts)), 2))
            row = {"combination": name, "n_neighbors": k, "weighting": weighting, "objective": objective,
                   "resolution": res, "clusters": float(np.median([p.max() + 1 for p in parts])),
                   "smallest": int(sizes.min()), "median_size": float(np.median(sizes)),
                   "in_small": float((sizes[first] < SMALL).mean()),
                   "seed_ari": float(np.mean([ari(parts[i], parts[j]) for i, j in pairs])) if pairs else None,
                   "quality": quality[0]}
            for c in against:
                v = table[c].cast(pl.String).to_numpy()
                have = table[c].is_not_null().to_numpy()
                row[f"ari_{c}"] = float(ari(v[have], first[have]))
                row[f"ami_{c}"] = float(ami(v[have], first[have]))
            rows.append({**row, "wall_s": m.result["wall_s"], "peak_rss_gb": m.result["peak_rss_gb"]})
            log(f"leiden: {name}: {row['clusters']:g} clusters, seed ARI {row['seed_ari']}")
    pl.DataFrame(labels).write_parquet(out / "labels.parquet")
    summary = pl.DataFrame(rows)
    summary.write_csv(out / "summary.tsv", separator="\t", float_precision=4)
    pl.DataFrame(graphs).write_csv(out / "graphs.tsv", separator="\t")
    _plot_summary(summary, out, name, le.seeds)
    _umaps(s, table, x, labels, summary, out, name, log)
    log(f"leiden: wrote {out}")
    return out


LINE_STYLES = ("-", "--", ":", "-.")      # summary.png: after every colour of plots.PALETTE, the next line style


def _plot_summary(summary: pl.DataFrame, out: Path, name: str, seeds: int) -> None:
    """summary.png and its caption: clusters and seed agreement against resolution, one line per combination of
    neighbour count, weighting and objective (every one drawn: line i takes colour i mod 20 and the line style
    i // 20)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    from template_mc.io.plots import PALETTE
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    groups = summary.select("n_neighbors", "weighting", "objective").unique(maintain_order=True)
    for i, (k, w, o) in enumerate(groups.iter_rows()):
        colour, style = PALETTE[i % len(PALETTE)], LINE_STYLES[(i // len(PALETTE)) % len(LINE_STYLES)]
        g = summary.filter((pl.col("n_neighbors") == k) & (pl.col("weighting") == w) & (pl.col("objective") == o)
                           ).sort("resolution")
        label = f"k={k}, {w}, {o}"
        axes[0].plot(g["resolution"], g["clusters"], marker="o", color=colour, ls=style, lw=2, label=label)
        if g["seed_ari"].is_not_null().any():
            axes[1].plot(g["resolution"], g["seed_ari"], marker="o", color=colour, ls=style, lw=2, label=label)
    for ax, ylab in zip(axes, ("clusters (median over seeds)", "seed agreement (mean ARI)")):
        ax.set_xscale("log")
        ax.set_xlabel("resolution")
        ax.set_ylabel(ylab)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    drawn = len(axes[0].lines)                    # the caption counts the lines actually drawn
    axes[1].set_ylim(0, 1.02)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "summary.png", dpi=150)
    plt.close(fig)
    (out / "summary_caption.txt").write_text(
        f"Leiden clustering of {name}'s embedding over its parameter grid. Left: clusters against resolution (median "
        f"over {seeds} seeds). Right: how alike the seeds' partitions are (mean adjusted Rand index over pairs of "
        f"seeds; 1 = identical). One line per neighbour count, graph weighting and objective ({drawn} lines).\n")


def _umaps(s: Settings, table: pl.DataFrame, x: np.ndarray, labels: dict, summary: pl.DataFrame, out: Path,
           name: str, log) -> None:
    """umap/: the embedding's UMAP coloured by seed 0 of each combination (plots.umap_panels)."""
    try:
        from template_mc.io import plots
        from template_mc.run_folder import umap_layout
        from template_mc.io.settings import UmapColor
        xy = umap_layout(x, s.run.seed)
    except ImportError:
        log("leiden: no umap-learn installed: no UMAP plots")
        return
    cols = {c: pl.Series(c, [str(v) for v in labels[f"{c}_s0"]]) for c in summary["combination"].to_list()}
    t = table.with_columns(xy["umap_x"], xy["umap_y"], *cols.values())
    plots.umap_panels(t, [UmapColor(c, "categorical") for c in cols], out / "umap", name, s.design.split, s.run.seed)
