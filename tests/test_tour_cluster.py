"""A tour of the cluster builder (regions/cluster.py, template-mc-regions cluster): peak files turned into a labelled
BED file for the feature tree by clustering the genome's tiles on which peak sets they overlap. Start it with
TestLens's "Start tour"; under plain pytest it checks that every step still happens (it is skipped if the
testlens_tour package is not installed)."""
import numpy as np
import pytest

from template_mc.regions import cluster

tour_package = pytest.importorskip("testlens_tour")
chart = tour_package.chart

FLOW = """
flowchart LR
  peaks[peak files: one peak set each] --> tiles[tiles: the peaks merged]
  tiles --> overlap[X: which sets each tile overlaps] --> patterns[distinct overlap patterns]
  patterns --> tfidf[TF-IDF] --> svd[SVD: LSI coordinates] --> kmeans[k-means, weighted by tiles]
  kmeans --> labels[labels c1, c2, ... by CGs: regions.bed]
"""

# the made-up peaks: each tile region (200 bp, 1 kb apart) is a peak in these sets
PATTERNS = [(("RG",), 12), (("RG", "IPC"), 8), (("ExN",), 10), (("InN",), 10), (("ExN", "InN"), 6),
            (("RG", "IPC", "ExN", "InN", "Astro", "CTCF"), 5), (("Astro",), 9)]
SETS = ["RG", "IPC", "ExN", "InN", "Astro", "CTCF"]


def write_inputs(folder) -> dict[tuple[str, ...], list[int]]:
    """A reference of CGs every 10 bp on chr1 (ref.npz), one peak file per set and the builder's settings
    (cluster.toml, 5 clusters); returns each pattern's region starts."""
    np.savez(folder / "ref.npz", chr1=np.arange(5, 200_000, 10, dtype=np.int64))
    peaks: dict[str, list[str]] = {s: [] for s in SETS}
    starts: dict[tuple[str, ...], list[int]] = {}
    pos = 1000
    for sets, n in PATTERNS:
        starts[sets] = []
        for _ in range(n):
            for s in sets:
                peaks[s].append(f"chr1\t{pos}\t{pos + 200}\n")
            starts[sets].append(pos)
            pos += 1000
    for s, lines in peaks.items():
        (folder / f"{s}.bed").write_text("".join(lines))
    files = ", ".join(f'"{s}.bed"' for s in SETS)
    (folder / "cluster.toml").write_text(f'reference = "ref.npz"\nout = "out"\nfiles = [{files}]\nclusters = 5\n'
                                         'components = 6\n')
    return starts


@pytest.mark.example
def test_tour_of_the_cluster_builder(tour, tmp_path):
    starts = write_inputs(tmp_path)
    settings = cluster.load(tmp_path / "cluster.toml")

    tour.intro("A tree source needs labels. Given peak files (ATAC or ChIP peaks per cell type or factor), the cluster "
               "builder makes them: it clusters the genome's tiles by which peak sets they overlap, the standard LSI "
               "of single-cell ATAC with roles turned around (tiles play the cells, peak sets the features). Here 6 "
               "made-up peak sets, RG, IPC, ExN, InN, Astro and CTCF, have 60 peak regions in 7 patterns: RG alone, RG "
               "with IPC, ExN alone, InN alone, ExN with InN, Astro alone, and all six at once.")
    tour.diagram("flow", FLOW)
    tour.when(cluster.make_tiles, returns=True, at="flow:tiles",
              say="With tiles = \"peaks\" (the default), the tiles are every set's peaks, merged where they overlap or "
                  "touch: here {returned.height} tiles. CGs outside every peak are in no tile: none, in the tree.")
    tour.when(cluster.build, sets="none", at="flow:overlap", chart=chart.heatmap(z="X.toarray()"),
              say="X has a row per tile and a column per peak set: 1 where the tile shares at least min_overlap_bp "
                  "with the set's peaks. (The step stops on the line after X's, whose statement spans several lines.)")
    tour.when(cluster.patterns, returns=True, at="flow:patterns", chart=chart.heatmap(z="returned[0].toarray()"),
              say="Tiles with the same row of X have the same overlap pattern, and would get the same coordinates. So "
                  "the patterns (rows of the heatmap) are worked on instead, each weighted by its number of tiles: "
                  "{returned[2]}. Real peak files have far fewer patterns than tiles, which is what lets the builder "
                  "scale to ReMap-sized inputs.")
    tour.when(cluster.lsi, sets="k", at="flow:tfidf", chart=chart.heatmap(z="M.toarray()"),
              say="TF-IDF, as Signac's: a tile's 1s are divided by the sets it overlaps (TF), each set weighted by "
                  "(tiles) / (tiles overlapping it) (IDF), then log(1 + 10^4 x TF x IDF). A set found at few tiles "
                  "weighs more than one found at many, so a broad set cannot make one catch-all cluster.")
    tour.when(cluster.lsi, returns=True, at="flow:svd",
              chart=chart.points(x="returned[0][:, 0]", y="returned[0][:, 1]",
                                 title="the patterns on LSI components 2 and 3"),
              say="An SVD of the patterns' TF-IDF gives their coordinates, each scaled to sd 1 over the tiles. "
                  "Component 1 is left out (drop_first): in LSI it follows how many sets a tile overlaps, not which. "
                  "Here its correlation with that count is {returned[1]:+.2f}.")
    tour.when(cluster.build, sets="raw", at="flow:kmeans", show=["raw"],
              say="K-means of the patterns' coordinates, each pattern weighted by its tiles (the same as k-means of "
                  "every tile, but much faster), into clusters = 5 clusters for 7 patterns. Two pairs of patterns "
                  "share a cluster: ExN with InN joins InN alone, and RG with IPC joins the all-six pattern.")
    tour.when(cluster.build, returns=True, at="flow:labels",
              say="The clusters are named c1, c2, ... by their CGs, largest first, and written as regions.bed, ready "
                  "for a [tree.sources.NAME] file. clusters.tsv says what each cluster is: its tiles, CGs and leading "
                  "sets with their enrichment, e.g. c1 is InN 1.00 (x2.9); ExN 0.38 (x1.1).")

    out = cluster.build(settings, say=lambda _: None)
    label_at = dict(zip(out["regions"]["start"].to_list(), out["regions"]["label"].to_list()))
    label = {sets: {label_at[s] for s in xs} for sets, xs in starts.items()}
    assert all(len(v) == 1 for v in label.values())                          # a pattern is never split
    assert label[("ExN", "InN")] == label[("InN",)] == {"c1"}                 # the merges the tour describes
    assert label[("RG", "IPC")] == label[tuple(SETS)]
    assert len({next(iter(v)) for v in label.values()}) == 5
    assert out["clusters"]["leading_sets"][0] == "InN 1.00 (x2.9); ExN 0.38 (x1.1)"
