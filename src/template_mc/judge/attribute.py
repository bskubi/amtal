"""Attribution: which parts of the genome each cell's place in the embedding comes from, exactly; and, from it, the
region embeddings the metric engine's region relation compares with (regions the embedding should and should not
draw on).

    template-mc attribute SETTINGS --chunks chromosomes | <bp> | BED... [--by label|file] [--out DIR]

Symbols, for one cell scored on the model of the other fold (templates.py), over the bins j it covers: m_j and n_j its
methylated calls and calls; L the loadings (bins x templates) and b_j the bin intercepts of that model; c the cell's
level; q_j(c) = sigma(b_j + c), sigma the logistic function; W = diag(n_j); P = diag(P_k), the ridge penalty.

The decomposition. With c fixed, the cell's coefficients are z = (L'WL + P)^-1 L' r, r_j = m_j - n_j q_j(c): its
calls' departures from its level-shifted intercepts. z is linear in r, so it splits exactly over chunks of the bins:
chunk B gets z_B = (L'WL + P)^-1 g_B, with vectors g_B that sum to L' r over the chunks. The level couples the chunks:
c is fitted from all bins, so a chunk that lowers it (say, lineage regions unmethylated in this cell) makes every
other bin look relatively methylated, and charging those departures to the bins where they appear would credit
uninformative regions with the lineage signal. So each bin's departure is split as r_j = e_j - l_j:
  e_j = m_j - n_j q_j(0)            its departure from the intercepts themselves; stays with its chunk
  l_j = n_j (q_j(c) - q_j(0))       the level step
and the level step's total L'l = sum_j L_j l_j is charged to the chunks by their share of what set the level:
  score_B = sum_{j in B} e_j,   share_B = score_B / sum_B score_B,   g_B = sum_{j in B} L_j e_j - share_B L'l.
sum_B share_B = 1, so sum_B g_B = L'e - L'l = L'r and sum_B z_B = z exactly. The shares can be large when sum_B score_B
is near 0, but the charge stays small: c solves sum_j e_j = sum_j l_j (template.cell_level; this holds unless c is
held at +-C_BOUND, as for a cell whose calls are all methylated or all unmethylated, whose z is about 0), so
L'l / sum_B score_B is an average of the loadings weighted by l_j / sum_j l_j (all l_j have the sign of c), and
share_B L'l = score_B times that average. When sum_B score_B is 0 to 1e-9 (c = 0, no level step), share_B is the
chunk's share of the calls. Interactions between chunks enter only through (L'WL + P)^-1, which depends on which bins
the cell covers, and are not separated out.

The embedding's preparation is linear too (embedding.prepare: each column centred and divided by its sd over the train
cells, times its template's agreement weight; then the correction, whose fitted effects are linear in the table, set
up once for the run's cells and applied to every chunk: correction.Correction). So a chunk's coordinates x_B are z_B
prepared the same way, centred by z_B's own mean over the train cells, and sum_B x_B is the cell's coordinates. Not
linear, and so not reproduced: the preparation's clipping at +-CLIP_SD sd (check.txt counts the cells it touched) and
c, which is held at the run's value.

Shares (each sums to 1 over the chunks). x_i is cell i's coordinates (the sum of its x_iB); its "departure from the
centre" is x_i itself, as the preparation centres every column on the train cells (the correction then moves the
centre only by the removed factors' fitted effects).
  cell       s_iB = x_iB . x_i / |x_i|^2: how much of the cell's departure from the centre chunk B makes
  cluster    the mean of x_iB over the cluster's pool cells, projected on the cluster's mean x_i the same way: which
             chunks put the cluster where it is
  dataset    sum_i x_iB . x_i / sum_i |x_i|^2 over the pool cells: which chunks the embedding's spread is built from
  expected   a chunk's share of the calls (of the cluster's pool cells, or of all pool cells): its share of the data
  enrichment observed share / expected share: above 1, the embedding leans on the chunk more than its share of the
             data; below 1, less
Chunks: "chromosomes" (a bin's chunk is its chromosome); a number (genome tiles of that many bp, named
chrom:start-in-Mb; a bin's chunk is the tile holding its start); or BED files, by label (one chunk per name in the
fourth column) or by file (one chunk per file, named as bed.file_name names it: markers.bed.gz is "markers"; two
files with the same name stop the run). With BED files a bin belongs to a region when one of its reference CGs
lies in it (run_reader.py); a bin in regions of several chunks goes to the chunk of the first region listed (files in
the order given, rows in file order). Bins in no chunk form the chunk "other".

The region embeddings of the metric engine (metrics.py, relation region:<file>) are the chunk coordinates x_B of BED
files by file (region_embeddings): each cell placed by one file's regions' part of its position alone.

Writes in DIR (default <runs>/<name>/attribution/<chunks name>): dataset.tsv, clusters.tsv, cells.parquet (per-cell
shares), check.txt (the decomposition's error against the run), contributions.npy (cells x chunks x templates: z_B),
coords_by_chunk.npy (chunks x cells x axes: x_B), calls_by_chunk.npy, clusters.png and clusters_caption.txt.
"""
import time
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from template_mc.io import bed

from template_mc.method import correction

from template_mc.method import embedding

from template_mc import run_reader
from template_mc.util import workers as W
from template_mc.io.cells import LEARNS
from template_mc.run_reader import FinishedRun, ModelBins
from template_mc.util.numerics import sigmoid
from template_mc.io.settings import Settings

CELLS_PER_TASK = 50
CELLS_PER_LOG = 2000


# ---- chunks ---------------------------------------------------------------------------------------------------------
def chunks_of_bins(spec: list[str], by: str, bins: ModelBins) -> tuple[list[str], NDArray[np.int64]]:
    """(chunk names, each model bin's chunk) for the --chunks given (module docstring); the last name is "other",
    the chunk of bins in no other."""
    if spec == ["chromosomes"]:
        return list(bins.chromosomes) + ["other"], bins.chrom.astype(np.int64)
    if len(spec) == 1 and spec[0].isdigit():
        bp = int(spec[0])
        tiles, chunk = np.unique(np.stack([bins.chrom, bins.start // bp], 1).reshape(-1, 2), axis=0,
                                 return_inverse=True)
        names = [f"{bins.chromosomes[int(c)]}:{int(t) * bp / 1e6:g}Mb" for c, t in tiles]
        return names + ["other"], chunk.reshape(-1).astype(np.int64)
    # BED files: every region in the order listed, named by its label or by its file's name (bed.file_name: without
    # .gz and .bed, the name the benchmark gives the file too; two files with one name stop here)
    tables = []
    for name, path in bed.file_names(spec, "attribute --chunks").items():
        t = bed.read(path).intervals
        tables.append(t.with_columns(name=pl.lit(name) if by == "file" else pl.col("label").cast(pl.String)))
    regions = pl.concat(tables)
    names = regions["name"].unique(maintain_order=True).to_list()
    name_of_region = regions["name"].replace_strict(names, range(len(names)), return_dtype=pl.Int64).to_numpy()
    region, bin_ = bins.region_bins(regions)
    first = np.full(len(bins.start), len(regions), np.int64)       # each bin's first region listed (none: len)
    np.minimum.at(first, bin_, region)
    has = first < len(regions)                                     # bins with a region
    chunk = np.full(len(first), len(names), np.int64)              # the others are in "other", the last chunk
    chunk[has] = name_of_region[first[has]]
    return names + ["other"], chunk


# ---- each cell's chunk contributions z_B (workers) -------------------------------------------------------------------
def _attribute_cells(a: int, b: int) -> None:
    """Cells rows[a:b]: their contributions z_B and calls per chunk, written into the output files (in a worker:
    workers.STATE holds calls, fold, models, levels, chunk, n_chunks, rows, out and ncalls)."""
    st = W.STATE
    calls, chunk, n_chunks, rows = st["calls"], st["chunk"], st["n_chunks"], st["rows"]
    for j in range(a, b):
        i = int(rows[j])
        idx, m, n = calls.row(i)
        if n.sum() == 0:
            continue
        model = st["models"][1 - st["fold"][i]]
        L = np.asarray(model.loadings[idx], np.float64)
        b_j = np.asarray(model.intercepts[idx], np.float64)
        q0, q = sigmoid(b_j), sigmoid(b_j + st["levels"][i])     # q_j(0) and q_j(c)
        e = m - n * q0                                     # each bin's departure from the intercepts
        level_step = n * (q - q0)                          # l_j; e - l = m - n q(c), the departures the fit uses
        A = (L * n[:, None]).T @ L + np.diag(model.penalty)      # L'WL + P
        ch = chunk[idx]
        G = np.zeros((n_chunks, L.shape[1]))               # g_B, one row per chunk
        np.add.at(G, ch, L * e[:, None])
        score = np.bincount(ch, weights=e, minlength=n_chunks)
        total = score.sum()
        share = score / total if abs(total) > 1e-9 else np.bincount(ch, weights=n, minlength=n_chunks) / n.sum()
        G -= share[:, None] * (L * level_step[:, None]).sum(0)[None, :]
        try:
            z_by_chunk = np.linalg.solve(A, G.T).T
        except np.linalg.LinAlgError:
            z_by_chunk = (np.linalg.pinv(A) @ G.T).T
        st["out"][j] = z_by_chunk.astype(np.float32)
        st["ncalls"][j] = np.bincount(ch, weights=n, minlength=n_chunks)


def contributions(run: FinishedRun, chunk: NDArray[np.int64], n_chunks: int, rows: NDArray[np.int64], out: Path,
                  log=print) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Every scored cell's z_B (cells x chunks x templates, contributions.npy) and calls per chunk (cells x chunks,
    calls_by_chunk.npy); rows: the scored cells' rows in the cells table."""
    k = run.coefficients.shape[1]
    for name, shape in (("contributions", (len(rows), n_chunks, k)), ("calls_by_chunk", (len(rows), n_chunks))):
        np.lib.format.open_memmap(out / f"{name}.npy", "w+", np.float32, shape).flush()
    state = {"calls": run.calls, "fold": run.fold, "models": run.models, "levels": run.levels, "chunk": chunk,
             "n_chunks": n_chunks, "rows": rows, "out": W.Writable(str(out / "contributions.npy")),
             "ncalls": W.Writable(str(out / "calls_by_chunk.npy"))}
    t0 = time.time()
    with W.Workers(run.s.run.workers, state) as pool:
        for a in range(0, len(rows), CELLS_PER_LOG):
            b = min(a + CELLS_PER_LOG, len(rows))
            pool.map(_attribute_cells, [(x, min(x + CELLS_PER_TASK, b)) for x in range(a, b, CELLS_PER_TASK)])
            log(f"  attribute: {W.progress(b, len(rows), t0)}")
    return np.load(out / "contributions.npy", mmap_mode="r"), np.load(out / "calls_by_chunk.npy")


def chunk_coordinates(run: FinishedRun, contrib: NDArray, rows: NDArray[np.int64], out: Path
                      ) -> tuple[NDArray[np.float32], NDArray[np.float64]]:
    """Each chunk's coordinates x_B: its z_B prepared as the run prepares its cells, without the clipping (chunks x
    cells x axes, coords_by_chunk.npy); and their sum over the chunks."""
    design = run.cells[rows]
    learns = design[LEARNS].to_numpy()
    _, sd = embedding.train_mean_sd(run.coefficients[rows], learns)
    # the scale's divisor and the agreement weight in one factor per axis; 0 for axes constant over the train cells
    factor = np.where(sd > embedding.CONSTANT_SD, 1 / np.maximum(sd, embedding.CONSTANT_SD), 0) * \
        embedding.agreement_weight(run.agreement, run.s.method.agreement_power)
    # the run's correction of these cells, set up once and applied to each chunk: its effects are linear in the
    # values, so the chunks' corrections sum to the correction of their sum (correction.Correction)
    corrected = correction.fit(design, run.s.design)
    n_chunks, k = contrib.shape[1], contrib.shape[2]
    xs = np.lib.format.open_memmap(out / "coords_by_chunk.npy", "w+", np.float32, (n_chunks, len(rows), k))
    total = np.zeros((len(rows), k))
    for B in range(n_chunks):
        xb = np.asarray(contrib[:, B, :], np.float64)
        xb = (xb - xb[learns].mean(0)) * factor
        xb, _ = corrected.apply(xb)
        xs[B] = xb
        total += xb
    xs.flush()
    return xs, total


def shares(run: FinishedRun, names: list[str], xs: NDArray, total: NDArray[np.float64], ncalls: NDArray,
           rows: NDArray[np.int64]) -> tuple[pl.DataFrame, pl.DataFrame, NDArray[np.float64]]:
    """(dataset table, clusters table, per-cell shares), module docstring."""
    b = run.s.benchmark
    split = run.cells[rows][run.s.design.split].cast(pl.String).to_numpy()
    pool = np.isin(split, b.pool if b else ("train", "test"))
    clusters = np.load(run.folder("clusters") / "clusters.npy").astype(str)[rows]
    dots = np.stack([(np.asarray(xs[B], np.float64) * total).sum(1) for B in range(len(names))], 1)   # x_iB . x_i
    norm2 = (total ** 2).sum(1)
    cell_share = dots / np.maximum(norm2, 1e-300)[:, None]
    expected = ncalls[pool].sum(0) / max(ncalls[pool].sum(), 1e-300)
    observed = dots[pool].sum(0) / max(norm2[pool].sum(), 1e-300)
    dataset = pl.DataFrame({"chunk": names, "observed_share": observed, "expected_share": expected,
                            "enrichment": observed / np.maximum(expected, 1e-12)})
    rows_out = []
    for g in np.unique(clusters[pool]):
        sel = pool & (clusters == g)
        centre = total[sel].mean(0)                      # the cluster's mean position
        size2 = float(centre @ centre)
        if size2 <= 0:
            continue
        obs = np.array([float(np.asarray(xs[B], np.float64)[sel].mean(0) @ centre) / size2 for B in range(len(names))])
        exp = ncalls[sel].sum(0) / max(ncalls[sel].sum(), 1e-300)
        for B, name in enumerate(names):
            rows_out.append({"cluster": g, "cells": int(sel.sum()), "chunk": name, "observed_share": obs[B],
                             "expected_share": exp[B], "enrichment": obs[B] / max(exp[B], 1e-12)})
    return dataset, pl.DataFrame(rows_out), cell_share


def decompose(s: Settings, spec: list[str], by: str = "label", out: Path | None = None, log=print,
              max_gb: float = 100.0) -> dict:
    """The attribution of a finished run (module docstring); returns its tables and paths, and the decomposition's
    errors against the run: z_error (largest |sum of z_B - z| over cells and templates) and x_error (per cell, largest
    |sum of x_B - x| over the axes)."""
    run = run_reader.load(s, ("calls", "profiles", "model", "coefficients", "embedding", "clusters"), "attribute", log)
    name = spec[0] if len(spec) == 1 and not Path(spec[0]).suffix else "+".join(bed.file_name(p) for p in spec)
    out = out or s.run.runs / s.run.name / "attribution" / name
    out.mkdir(parents=True, exist_ok=True)
    names, chunk = chunks_of_bins(spec, by, run.bins)
    rows = np.flatnonzero(run.scored)
    k, n_chunks = run.coefficients.shape[1], len(names)
    size_gb = len(rows) * n_chunks * k * 4 * 2 / 1e9
    assert size_gb <= max_gb, (f"attribute: {len(rows):,} cells x {n_chunks:,} chunks x {k} templates need about "
                               f"{size_gb:.0f} GB; use fewer chunks (or raise max_gb)")
    log(f"attribute: {len(rows):,} cells, {n_chunks - 1:,} chunks (+ other), {k} templates")
    contrib, ncalls = contributions(run, chunk, n_chunks, rows, out, log)
    z_error = float(np.abs(contrib.sum(1, dtype=np.float64) - run.coefficients[rows]).max())
    xs, total = chunk_coordinates(run, contrib, rows, out)
    x_error = np.abs(total - np.load(run.folder("embedding") / "coords.npy")[rows]).max(1)
    check = (f"coefficients: max |sum of chunks - run| {z_error:.2e}\n"
             f"coordinates: max |sum of chunks - run| {x_error.max():.2e}; cells off by more than 1e-3 (clipping at "
             f"+-{embedding.CLIP_SD} sd): {int((x_error > 1e-3).sum()):,} of {len(rows):,}\n")
    (out / "check.txt").write_text(check)
    log("attribute: " + check.replace("\n", "; "))
    dataset, clusters_t, cell_share = shares(run, names, xs, total, ncalls, rows)
    dataset.write_csv(out / "dataset.tsv", separator="\t", float_precision=6)
    clusters_t.write_csv(out / "clusters.tsv", separator="\t", float_precision=6)
    clusters = np.load(run.folder("clusters") / "clusters.npy").astype(str)[rows]
    ids = run.cells[rows].select(s.data.h5, s.data.dataset).with_columns(cluster=pl.Series(clusters))
    ids.hstack(pl.DataFrame(cell_share.astype(np.float32), schema=names)).write_parquet(out / "cells.parquet")
    heatmap(clusters_t, names, out, s.run.name, spec)
    log(f"attribute: wrote {out}")
    return {"names": names, "dataset": dataset, "clusters": clusters_t, "folder": out, "check": check, "rows": rows,
            "n_cells": run.cells.height, "z_error": z_error, "x_error": x_error}


def region_embeddings(s: Settings, files: list[str], log=print) -> dict[str, NDArray[np.float32]]:
    """{file name: cells x axes}: every cell (rows of the cells table; NaN if not scored) placed by that file's
    regions' part of its position alone (chunks by file; where files overlap, the first listed wins)."""
    res = decompose(s, list(files), by="file", out=s.run.runs / s.run.name / "attribution" / "regions", log=log)
    xs = np.load(res["folder"] / "coords_by_chunk.npy", mmap_mode="r")
    out = {}
    for bi, name in enumerate(res["names"][:-1]):
        full = np.full((res["n_cells"], xs.shape[2]), np.nan, np.float32)
        full[res["rows"]] = xs[bi]
        out[name] = full
    return out


def heatmap(t: pl.DataFrame, names: list[str], out: Path, run_name: str, spec: list[str]) -> None:
    """clusters.png: the clusters table's enrichment by cluster and chunk (log2; none above 200 chunks), and its
    caption."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    if t.height == 0 or len(names) > 200:
        return
    cl = (t.select("cluster", "cells").unique().sort("cells", descending=True)["cluster"].to_list())
    M = np.array([[t.filter((pl.col("cluster") == c) & (pl.col("chunk") == n))["enrichment"][0] for n in names]
                  for c in cl])
    L = np.log2(np.clip(M, 1 / 16, 16))
    fig, ax = plt.subplots(figsize=(max(6, 0.25 * len(names) + 2), max(4, 0.18 * len(cl) + 1.5)))
    im = ax.imshow(L, aspect="auto", cmap="RdBu_r", vmin=-4, vmax=4)
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=7)
    ax.set_yticks(range(len(cl)), cl, fontsize=7)
    ax.set_xlabel("chunk")
    ax.set_ylabel("cluster")
    fig.colorbar(im, ax=ax, label="log2 enrichment")
    fig.tight_layout()
    fig.savefig(out / "clusters.png", dpi=150)
    plt.close(fig)
    (out / "clusters_caption.txt").write_text(
        f"Attribution, run {run_name}, chunks {' '.join(spec)}: for each cluster (rows, largest first) and chunk "
        "(columns), the chunk's share of what puts the cluster where it is in the embedding, divided by the chunk's "
        "share of the cluster's calls (log2; red: the embedding leans on the chunk more than its share of the data, "
        "blue: less; clipped at 16-fold).\n")
