"""Builder cluster: a labelled BED file for the feature tree made from peak files, by clustering the genome's tiles on
which peak sets they overlap. It spares choosing labels by hand: give the peaks (ChIP, ATAC, per cell type or per
factor), get a few dozen region labels, each a recurring pattern of overlap.

    template-mc-regions cluster SETTINGS

The method is the standard one for single-cell ATAC (latent semantic indexing, as Signac's RunTFIDF and RunSVD),
with the roles turned around: the genome's tiles play the cells, the peak sets play the features.
  1. Tiles. tiles = "peaks": the union of every peak set's peaks, overlapping or touching ones merged; tiles = "bins":
     the genome's tile_bp bins that any peak overlaps. Only tiles on the reference's chosen chromosomes and holding
     at least one CG are kept; the rest of the genome is in no tile (unlabelled: "none" in the tree).
  2. Overlap. X[t, f] = 1 when tile t shares at least min_overlap_bp bp with peak set f's peaks, else 0.
  3. TF-IDF (Signac method 1): TF[t, f] = X[t, f] / (peak sets tile t overlaps); IDF[f] = (tiles) / (tiles
     overlapping f); M = log(1 + TF x IDF x 10^4). A peak set found at few tiles weighs more than one found at many,
     which keeps a broad set (constitutive peaks, a large cell type) from making one catch-all cluster.
  4. SVD of M: each tile's first `components` coordinates (at most peak sets - 1), each scaled to mean 0 and sd 1
     over the tiles. With drop_first, component 1 is left out: in LSI it follows how many sets a tile overlaps rather
     than which (summary.txt gives its correlation with that count).
  5. k-means (scikit-learn, 10 starts, seeded) of the tiles' coordinates into `clusters` clusters. Tiles with the
     same overlap pattern have the same coordinates, so the patterns are clustered, each weighted by its tiles:
     exactly the k-means of all tiles, much faster.
  6. Labels c1, c2, ... by the clusters' CGs, largest first.

Settings (TOML; paths relative to the settings file):

    files = ["peaks/RG.narrowPeak", "peaks/IPC.bed"]   # peak files, each one peak set named by its file name
    folder = "peaks"                 # and/or every peak file in a folder (.bed, .narrowPeak, .broadPeak, optionally
    #                                  .gz), each one peak set
    labelled_files = ["types.bed"]   # and/or labelled BED files: each label one peak set, named <file>:<label>
    reference = "hg38_cgs.npz"       # the run's reference (FASTA or .npz)
    chromosomes = []                 # default: every chr<number> or <number> of the reference
    out = "clusters"                 # the output folder
    tiles = "peaks"                  # peaks or bins (above)
    tile_bp = 500                    # bins: their size
    min_overlap_bp = 1               # bp a tile must share with a set's peaks to count as overlapping it
    components = 30                  # SVD components (at most peak sets - 1; component 1 included in the count)
    drop_first = true                # leave out component 1
    clusters = 30                    # k-means clusters
    seed = 0

Peak files need 3 fields (chromosome, start, end; more are ignored), read by the BED rules of bed.py. Peaks on
chromosomes outside the chosen ones are ignored. At least 2 peak sets are needed, and at least `clusters` distinct
overlap patterns.

Outputs (in out):
  regions.bed           the tiles labelled by cluster (no overlaps: a file a tree source can read)
  clusters.tsv          per cluster: tiles, overlap patterns, bp, CGs and their share of the reference's CGs, the
                        mean number of sets its tiles overlap, and its leading sets: those overlapping at least a
                        quarter of its tiles, by enrichment (their share of the cluster's tiles over their share of
                        all tiles), as "set share (x enrichment)"
  cluster_sets.tsv      per cluster and peak set: the share of the cluster's tiles overlapping the set, and enrichment
  sets.tsv              per peak set: peaks, bp (merged), tiles overlapping it, CGs in its peaks
  summary.txt           tiles, CGs covered, patterns, components, cluster sizes, and a warning when one cluster holds
                        more than half the tiles' CGs (a catch-all: try more clusters or fewer, broader sets)
  settings.toml         a copy of the settings
"""
import dataclasses
import shutil
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy import sparse

from template_mc.io import bed as bedfile
from template_mc.io.reference import load_cgs
from template_mc.regions.coverage import count_cgs
from template_mc.io.settings import read_section

PEAK_SUFFIXES = (".bed", ".narrowPeak", ".broadPeak")
SCALE = 1e4                  # Signac's TF-IDF scale factor
GRAM_MAX_SETS = 5000         # up to this many sets the SVD is exact (from the sets x sets Gram matrix)
CATCH_ALL = 0.5              # a cluster holding more than this share of the tiles' CGs is reported as a catch-all


@dataclass(frozen=True)
class Settings:
    reference: Path
    out: Path
    files: tuple[Path, ...] = ()
    folder: Path | None = None
    labelled_files: tuple[Path, ...] = ()
    chromosomes: tuple[str, ...] | None = None
    tiles: str = "peaks"
    tile_bp: int = 500
    min_overlap_bp: int = 1
    components: int = 30
    drop_first: bool = True
    clusters: int = 30
    seed: int = 0
    path: Path | None = None           # the settings file (not a setting)


def load(path: Path) -> Settings:
    """The builder's settings file, read (settings.read_section) and checked."""
    path = Path(path)
    s = read_section(tomllib.loads(path.read_text()), Settings, str(path), path.resolve().parent, internal=("path",))
    s = dataclasses.replace(s, path=path, chromosomes=s.chromosomes or None)     # [] means the default
    assert s.files or s.folder or s.labelled_files, f"{path}: give peak files (files, folder and/or labelled_files)"
    assert s.tiles in ("peaks", "bins"), f"{path}: tiles is peaks or bins"
    assert s.tile_bp > 0 and s.min_overlap_bp > 0, f"{path}: tile_bp and min_overlap_bp must be positive"
    assert s.components >= 1 + s.drop_first, f"{path}: components must be at least {1 + s.drop_first}"
    assert s.clusters >= 2, f"{path}: clusters must be at least 2"
    return s


def _is_peak_file(p: Path) -> bool:
    return p.is_file() and p.name.removesuffix(".gz").endswith(PEAK_SUFFIXES)


def peak_sets(s: Settings, chromosomes: list[str] | None = None) -> dict[str, pl.DataFrame]:
    """{set name: its intervals (chrom, start, end)}, in the order given: files, then the folder's files (sorted by
    name), then each labelled file's labels (in order of first appearance). Names: the file name without .gz and
    the peak suffix; <file name>:<label> for labels. Two sets with the same name stop the build. chromosomes: keep
    only peaks on these (read once, so a large file is not held twice)."""
    paths = list(s.files)
    if s.folder is not None:
        assert s.folder.is_dir(), f"folder {s.folder} is not a folder"
        found = sorted(p for p in s.folder.iterdir() if _is_peak_file(p))
        assert found, f"{s.folder}: no peak files ({', '.join(PEAK_SUFFIXES)}, optionally .gz)"
        paths += found
    out: dict[str, pl.DataFrame] = {}

    def add(name: str, intervals: pl.DataFrame, where: Path) -> None:
        assert name not in out, f"two peak sets are named {name!r} (the second from {where}); rename one"
        if chromosomes is not None:
            intervals = intervals.filter(pl.col("chrom").is_in(chromosomes))
        out[name] = intervals.select("chrom", "start", "end")
    for p in paths:
        name = p.name.removesuffix(".gz")
        for suffix in PEAK_SUFFIXES:
            name = name.removesuffix(suffix)
        add(name, bedfile.read_ranges(p), p)
    for p in s.labelled_files:
        table = bedfile.read(p).intervals
        if chromosomes is not None:
            table = table.filter(pl.col("chrom").is_in(chromosomes))
        stem = bedfile.file_name(p)
        # one table ordered by label (labels numbered by first appearance; sorting the numbers, not the texts, holds
        # far less memory), each label's set a slice of it: no copy per set
        first = table["label"].unique(maintain_order=True)
        code = table["label"].replace_strict(first, pl.Series(np.arange(len(first), dtype=np.int32)),
                                             return_dtype=pl.Int32).to_numpy()
        order = np.argsort(code, kind="stable")
        offset = np.concatenate([[0], np.cumsum(np.bincount(code, minlength=len(first)))])
        del code
        table = table[order]
        del order
        for k, label in enumerate(first.to_list()):
            add(f"{stem}:{label}", table.slice(int(offset[k]), int(offset[k + 1] - offset[k])), p)
        del table
    assert len(out) >= 2, f"{len(out)} peak set: clustering needs at least 2"
    return out


def make_tiles(sets: dict[str, pl.DataFrame], cgs: dict[str, NDArray[np.int64]], s: Settings) -> pl.DataFrame:
    """The tiles (chrom, start, end, cgs), in reference order, each holding at least one CG (module docstring, 1)."""
    order = {c: k for k, c in enumerate(cgs)}
    assert any(x.height for x in sets.values()), \
        f"no peak lies on the chosen chromosomes ({', '.join(list(cgs)[:5])}, ...)"
    if s.tiles == "peaks":
        tiles = bedfile.merge(pl.concat(list(sets.values())), [])
    else:
        # each bin a peak touches, as one number: chromosome index x 2^40 + bin (set by set, then the distinct ones)
        b, keys = s.tile_bp, []
        for x in sets.values():
            c = x["chrom"].replace_strict(order, return_dtype=pl.Int64).to_numpy()
            start, end = x["start"].to_numpy(), x["end"].to_numpy()
            first, last = start // b, np.maximum(end - 1, start) // b
            n = last - first + 1
            within = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)           # 0, 1, ... within each peak
            keys.append(np.unique((np.repeat(c, n) << 40) + np.repeat(first, n) + within))
        key = np.unique(np.concatenate(keys))
        del keys
        names = list(cgs)
        tiles = pl.DataFrame({"chrom": pl.Series(key >> 40).replace_strict(dict(enumerate(names)),
                                                                     return_dtype=pl.String),
                              "start": (key & ((1 << 40) - 1)) * b, "end": ((key & ((1 << 40) - 1)) + 1) * b})
    tiles = (tiles.with_columns(o=pl.col("chrom").replace_strict(order, return_dtype=pl.Int64))
             .sort("o", "start").drop("o"))
    return tiles.with_columns(cgs=pl.Series(count_cgs(tiles, cgs)))


def tile_index(tiles: pl.DataFrame) -> dict[str, tuple[int, NDArray[np.int64], NDArray[np.int64]]]:
    """{chromosome: (its first tile's row, its tiles' starts, ends)}: the tiles sorted by chromosome, then start."""
    out = {}
    for (c,), g in tiles.with_row_index("row").group_by("chrom", maintain_order=True):
        out[c] = (int(g["row"][0]), g["start"].to_numpy(), g["end"].to_numpy())
    return out


def overlap_bp(tiles: pl.DataFrame | dict, peaks: pl.DataFrame) -> NDArray[np.int64]:
    """Each tile's bp shared with the peaks (merged first, so a bp counts once): C(end) - C(start), where C(x) is the
    peaks' bp before x on the tile's chromosome. tiles: the tiles, or their tile_index."""
    index = tiles if isinstance(tiles, dict) else tile_index(tiles)
    merged = bedfile.merge(peaks, [])
    out = np.zeros(sum(len(x[1]) for x in index.values()), np.int64)
    for (c,), g in merged.group_by("chrom"):
        if c not in index:
            continue
        row, tstart, tend = index[c]
        s, e = g["start"].to_numpy(), g["end"].to_numpy()
        before = np.concatenate([[0], np.cumsum(e - s)])        # bp of the peaks before peak j

        def covered(x: NDArray[np.int64]) -> NDArray[np.int64]:
            j = np.searchsorted(e, x, side="right")             # peaks ending at or before x are whole
            part = np.where(j < len(s), np.maximum(x - s[np.minimum(j, len(s) - 1)], 0), 0)
            return before[j] + part
        out[row:row + len(tstart)] = covered(tend) - covered(tstart)
    return out


def patterns(X: sparse.csr_matrix) -> tuple[sparse.csr_matrix, NDArray[np.int64], NDArray[np.int64]]:
    """The distinct rows of a 0/1 matrix: (patterns, each row's pattern, each pattern's rows)."""
    # (this ignore and those on .shape below: scipy is untyped, and pyright infers a sparse matrix's shape as None)
    n_rows: int = X.shape[0]  # pyright: ignore[reportOptionalSubscript]
    keys = [X.indices[X.indptr[i]:X.indptr[i + 1]].tobytes() for i in range(n_rows)]
    index: dict[bytes, int] = {}
    of_row = np.array([index.setdefault(k, len(index)) for k in keys], np.int64)
    first = np.zeros(len(index), np.int64)
    first[of_row[::-1]] = np.arange(n_rows)[::-1]              # each pattern's first row
    return X[first], of_row, np.bincount(of_row, minlength=len(index))


def lsi(P: sparse.csr_matrix, w: NDArray[np.int64], components: int, drop_first: bool, seed: int
        ) -> tuple[NDArray[np.float64], float]:
    """The patterns' LSI coordinates (module docstring, 3-4), each pattern standing for w of the tiles: (coordinates,
    the tile-weighted correlation of component 1 with the number of sets a tile overlaps)."""
    n, F = int(w.sum()), P.shape[1]  # pyright: ignore[reportOptionalSubscript]  (scipy untyped: shape seen as None)
    per_tile = np.asarray(P.sum(1)).ravel()                       # sets each pattern overlaps
    per_set = np.asarray(P.T @ w).ravel()                        # tiles overlapping each set
    idf = n / np.maximum(per_set, 1)
    M = sparse.diags(1 / per_tile) @ P @ sparse.diags(idf)
    M = M.tocsr()
    M.data = np.log1p(M.data * SCALE)
    k = min(components, F - 1)
    if F <= GRAM_MAX_SETS:                                        # exact: eigenvectors of the tile-weighted Gram matrix
        G = (M.T @ sparse.diags(w.astype(np.float64)) @ M).toarray()
        values, V = np.linalg.eigh(G)
        V = V[:, ::-1][:, :k]
        coords = M @ V                                            # = U S over the tiles
    else:                                                         # many sets: randomized SVD of the tiles' rows
        from sklearn.utils.extmath import randomized_svd
        R = sparse.diags(np.sqrt(w.astype(np.float64))) @ M
        _, _, Vt = randomized_svd(R, k, random_state=seed)
        coords = M @ Vt.T
    coords = np.asarray(coords)
    mean = (w[:, None] * coords).sum(0) / n
    sd = np.sqrt((w[:, None] * (coords - mean) ** 2).sum(0) / n)
    coords = (coords - mean) / np.where(sd > 0, sd, 1)
    a, b = coords[:, 0], per_tile.astype(np.float64)
    am, bm = (w * a).sum() / n, (w * b).sum() / n
    cov = (w * (a - am) * (b - bm)).sum()
    den = np.sqrt((w * (a - am) ** 2).sum() * (w * (b - bm) ** 2).sum())
    r = float(cov / den) if den > 0 else 0.0
    return (coords[:, 1:] if drop_first else coords), r


def build(s: Settings, say=print) -> dict:
    """Runs the builder (the module docstring's outputs); returns the labelled tiles and the clusters table."""
    from sklearn.cluster import KMeans
    report: list[str] = []
    cgs = load_cgs(s.reference, s.chromosomes)
    n_ref = sum(len(x) for x in cgs.values())
    sets = peak_sets(s, list(cgs))
    names = list(sets)
    report.append(f"peak sets: {len(names)} ({', '.join(names[:8])}{' ...' if len(names) > 8 else ''})")
    tiles = make_tiles(sets, cgs, s)
    empty = int((tiles["cgs"] == 0).sum())
    tiles = tiles.filter(pl.col("cgs") > 0)
    assert tiles.height, "no tile holds a CG"
    report.append(f"tiles ({s.tiles}{f', {s.tile_bp} bp' if s.tiles == 'bins' else ''}): {tiles.height:,} with CGs "
                  f"({empty:,} without CGs left out), {int((tiles['end'] - tiles['start']).sum()):,} bp, "
                  f"{int(tiles['cgs'].sum()):,} CGs ({tiles['cgs'].sum() / n_ref:.2%} of {n_ref:,} reference CGs)")

    cols, set_rows = [], []
    index = tile_index(tiles)
    for f, name in enumerate(names):
        peaks = sets.pop(name)                    # each set's peaks are dropped once counted
        on = np.flatnonzero(overlap_bp(index, peaks) >= s.min_overlap_bp).astype(np.int32)
        cols.append(on)
        merged = bedfile.merge(peaks, [])
        set_rows.append({"set": name, "peaks": peaks.height, "bp": int((merged["end"] - merged["start"]).sum()),
                         "tiles": len(on), "cgs": int(count_cgs(merged, cgs).sum())})
    sizes = [len(c) for c in cols]
    rows = np.concatenate(cols)
    del cols
    X = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, np.repeat(np.arange(len(names), dtype=np.int32),
                                                                             sizes))),
                          shape=(tiles.height, len(names)))
    del rows
    none = np.asarray(X.sum(1)).ravel() == 0
    if none.any():                       # a tile that touches a peak by less than min_overlap_bp
        report.append(f"  {int(none.sum()):,} tiles overlap no set by min_overlap_bp ({s.min_overlap_bp}) and are left out")
        keep = ~none
        tiles, X = tiles.filter(pl.Series(keep)), X[np.flatnonzero(keep)]
    P, of_tile, w = patterns(X)
    n_patterns: int = P.shape[0]  # pyright: ignore[reportOptionalSubscript]  (scipy untyped: shape seen as None)
    assert n_patterns >= s.clusters, (f"only {n_patterns} distinct overlap patterns for {s.clusters} clusters: ask "
                                      f"for at most {n_patterns}")
    coords, r = lsi(P, w, s.components, s.drop_first, s.seed)
    report.append(f"overlap patterns: {n_patterns:,}; components: {coords.shape[1] + s.drop_first} "
                  f"({'component 1 left out' if s.drop_first else 'all kept'}; its correlation with the number of "
                  f"sets a tile overlaps: {r:+.2f})")
    # sklearn is untyped: pyright takes n_init's type (str) from its default "auto", and labels_ (before fit) as None
    km = KMeans(s.clusters, n_init=10,  # pyright: ignore[reportArgumentType]
                random_state=s.seed).fit(coords, sample_weight=w.astype(np.float64))
    raw = km.labels_[of_tile]  # pyright: ignore[reportOptionalSubscript]
    cg = tiles["cgs"].to_numpy()
    by_cgs = np.argsort(-np.bincount(raw, weights=cg, minlength=s.clusters), kind="stable")
    rank = np.empty(s.clusters, np.int64)
    rank[by_cgs] = np.arange(s.clusters)
    width = len(str(s.clusters))
    labels = [f"c{k + 1:0{width}d}" for k in range(s.clusters)]
    cluster = rank[raw]
    tiles = tiles.with_columns(label=pl.Series([labels[k] for k in cluster]))

    # the clusters' composition: tiles of each cluster overlapping each set, by one product
    onehot = sparse.csr_matrix((np.ones(len(cluster), np.float32), (cluster, np.arange(len(cluster)))),
                               shape=(s.clusters, len(cluster)))
    # clusters x sets (scipy is untyped: the sparse product is inferred as a dense array)
    counts = (onehot @ X).toarray()  # pyright: ignore[reportAttributeAccessIssue]
    n_in = np.bincount(cluster, minlength=s.clusters)
    per_tile = np.asarray(X.sum(1)).ravel()
    background = np.asarray(X.mean(0)).ravel()
    long, rows_out = [], []
    for k, label in enumerate(labels):
        mine = cluster == k
        share = counts[k] / max(n_in[k], 1)
        enrich = share / np.where(background > 0, background, 1)
        long += [{"cluster": label, "set": names[f], "share": float(share[f]), "enrichment": float(enrich[f])}
                 for f in range(len(names))]
        lead = [f for f in np.argsort(-enrich, kind="stable") if share[f] >= 0.25][:5]
        t = tiles.filter(pl.Series(mine))
        rows_out.append({"cluster": label, "tiles": int(mine.sum()), "patterns": len(np.unique(of_tile[mine])),
                         "bp": int((t["end"] - t["start"]).sum()), "cgs": int(t["cgs"].sum()),
                         "cg_share": float(t["cgs"].sum() / n_ref),
                         "sets_per_tile": float(per_tile[mine].mean()),
                         "leading_sets": "; ".join(f"{names[f]} {share[f]:.2f} (x{enrich[f]:.1f})" for f in lead)})
    table = pl.DataFrame(rows_out)
    top = table.row(0, named=True)
    total = table["cgs"].sum()
    report.append(f"clusters: {s.clusters}; CGs per cluster from {table['cgs'].min():,} to {table['cgs'].max():,} "
                  f"(median {int(cast(float, table['cgs'].median())):,})")  # a numeric column's median
    if top["cgs"] / total > CATCH_ALL:
        report.append(f"warning: {top['cluster']} holds {top['cgs'] / total:.0%} of the tiles' CGs (a catch-all): try "
                      f"more clusters, or fewer and broader peak sets")

    s.out.mkdir(parents=True, exist_ok=True)
    inputs = {f"file {p.name}": p for p in s.files} | {f"labelled {p.name}": p for p in s.labelled_files}
    if s.folder is not None:
        inputs |= {f"folder {p.name}": p for p in sorted(s.folder.iterdir()) if _is_peak_file(p)}
    bedfile.write(s.out / "regions.bed", tiles,
                  bedfile.provenance("template-mc-regions cluster", s, {**inputs, "reference": s.reference}))
    table.write_csv(s.out / "clusters.tsv", separator="\t")
    pl.DataFrame(long).write_csv(s.out / "cluster_sets.tsv", separator="\t")
    pl.DataFrame(set_rows).write_csv(s.out / "sets.tsv", separator="\t")
    (s.out / "summary.txt").write_text("\n".join(report) + "\n")
    if s.path is not None:
        shutil.copyfile(s.path, s.out / "settings.toml")
    for line in report:
        say(line)
    say(f"wrote {s.out}")
    return {"regions": tiles, "clusters": table}
