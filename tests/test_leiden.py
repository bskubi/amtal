"""Tests of the Leiden grid (leiden.py) on the fake atlas."""
import numpy as np
import polars as pl
import pytest

from template_mc.explore import leiden

from template_mc import pipeline
from template_mc.io.settings import load
from test_benchmark import benchmark_settings


def test_jaccard_weights_by_hand() -> None:
    x = np.array([[0.0], [0.1], [0.2], [5.0], [5.1], [5.2]])
    g = leiden.graph(x, 3, "jaccard")
    # within a group of three every cell's 3 neighbours (itself included) are the group: weight 3 / (6 - 3) = 1
    assert g[0, 1] == pytest.approx(1.0) and g[0, 3] == 0 and g[0, 0] == 0
    assert (abs(g - g.T) > 1e-12).nnz == 0


def test_grid_on_the_fake_atlas(tmp_path) -> None:
    s = benchmark_settings(tmp_path, "seed_floor = false")
    s.path.write_text(s.path.read_text().replace('scripts = ["mine.py", "broken.py"]\n', "") + """
[leiden]
n_neighbors = [10]
weighting = ["umap", "jaccard"]
resolution = [0.2, 1.0]
seeds = 2
""")
    s = load(s.path)
    pipeline.run(pipeline.Context(s, log=lambda _: None))
    out = leiden.run(s, log=lambda _: None)
    summary = pl.read_csv(out / "summary.tsv", separator="\t")
    assert summary.height == 4 and set(summary["weighting"]) == {"umap", "jaccard"}
    # four groups of cells in the fake atlas: a low resolution finds them, in agreement with the labels
    low = summary.filter((pl.col("resolution") == 0.2) & (pl.col("weighting") == "umap")).row(0, named=True)
    assert 2 <= low["clusters"] <= 6 and low["ari_group"] > 0.5 and low["seed_ari"] > 0.8
    labels = pl.read_parquet(out / "labels.parquet")
    assert labels.columns[0] == "cell" and "k10_umap_modularity_r1_s1" in labels.columns
    cells = pl.read_csv(s.run.runs / s.run.name / "cells.tsv", separator="\t")
    assert labels.height == cells.filter(pl.col("split") != "holdout").height     # no holdout cells
    assert (out / "summary.png").exists() and (out / "umap" / "umap_k10_jaccard_modularity_r0.2.png").exists()
    graphs = pl.read_csv(out / "graphs.tsv", separator="\t")
    assert graphs.height == 2 and (graphs["edges"] > 0).all()
    # another embedding of the same cells, given as a table in another row order: here the run's own axes again
    from template_mc.io.cells import names
    other = cells.select(names(s, cells), pl.col("^axis.*$").name.prefix("d")).sample(
        fraction=1.0, shuffle=True, seed=1)
    other.write_csv(tmp_path / "other.tsv", separator="\t")
    out3 = leiden.run(s, tmp_path / "other.tsv", tmp_path / "leiden_other", log=lambda _: None)
    assert pl.read_parquet(out3 / "labels.parquet").equals(labels)
    # without a [benchmark]: every cell not holdout is clustered
    import dataclasses
    plain = dataclasses.replace(s, benchmark=None, leiden=dataclasses.replace(s.leiden, weighting=("jaccard",),
                                                                               resolution=(0.5,), seeds=1))
    out2 = leiden.run(plain, out=tmp_path / "leiden_plain", log=lambda _: None)
    assert pl.read_parquet(out2 / "labels.parquet").height == cells.filter(pl.col("split") != "holdout").height


def test_summary_plot_draws_every_combination(tmp_path) -> None:
    """3 neighbour counts x 2 weightings x 2 objectives: 12 lines, more than the 8 colours once used, all drawn."""
    import itertools
    rows = [{"n_neighbors": k, "weighting": w, "objective": o, "resolution": r, "clusters": 5.0, "seed_ari": 0.9}
            for k, w, o, r in itertools.product([10, 15, 30], ["umap", "jaccard"], ["modularity", "cpm"], [0.5, 1.0])]
    leiden._plot_summary(pl.DataFrame(rows), tmp_path, "toy", 2)
    assert (tmp_path / "summary.png").exists()
    assert "(12 lines)" in (tmp_path / "summary_caption.txt").read_text()


def test_combination_names_keep_every_digit() -> None:
    assert leiden.combination(15, "umap", "cpm", 0.1234561) != leiden.combination(15, "umap", "cpm", 0.1234564)
    assert leiden.combination(15, "umap", "modularity", 1.0) == "k15_umap_modularity_r1"
