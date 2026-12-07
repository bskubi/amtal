"""A tour of the region-set embedding and the pseudogroups (method/embedding.py, stages region_embedding and
pseudogroups): each cell's calls per region set turned into values with its overall level taken out, their principal
components, and k-means into pseudogroups. Start it with TestLens's "Start tour"; under plain pytest it checks that
every step still happens (it is skipped if the testlens_tour package is not installed)."""
import numpy as np
import polars as pl
import pytest

from template_mc.io.cells import LEARNS
from template_mc.io.settings import Design
from template_mc.method import embedding
from template_mc.util.numerics import logit, sigmoid

tour_package = pytest.importorskip("testlens_tour")
chart = tour_package.chart

FLOW = """
flowchart LR
  counts[calls per cell and region set] --> seen[region sets with train calls]
  seen --> intercepts[region-set intercepts a_r] --> levels[each cell's level h_i]
  levels --> values[values x_ir] --> scaled[scaled over the train cells] --> pcs[principal components]
  pcs --> pseudogroups[k-means: pseudogroups]
"""

CELLS = 60
USUAL = np.array([0.8, 0.7, 0.2, 0.6, 0.85, 0.4, 0.5])     # each region set's usual fraction


def made_up_cells(seed: int = 0):
    """(m, n, learns, kind, shift): 60 cells x 7 region sets of methylated calls m and calls n (about 60 per cell and
    region set). Cells 0-29 are of kind 0, cells 30-59 of kind 1, which is 0.35 less methylated in region sets 0 and 1.
    Every cell also has its own overall level: its fractions shifted by `shift` on the logit scale (sd 0.6), the kind
    of difference that depth, conversion or the cell's state can make. Cells 24-29 and 54-59 are test cells; the rest
    train cells. Region set 6 has calls in test cells only."""
    rng = np.random.default_rng(seed)
    kind = np.repeat([0, 1], CELLS // 2)
    learns = np.ones(CELLS, bool)
    learns[24:30] = learns[54:60] = False
    shift = rng.normal(0, 0.6, CELLS)
    p = np.tile(USUAL, (CELLS, 1))
    p[kind == 1, 0:2] -= 0.35
    p = sigmoid(logit(p) + shift[:, None])
    n = rng.poisson(60, p.shape).astype(np.float64)
    n[learns, 6] = 0
    m = rng.binomial(n.astype(np.int64), p).astype(np.float64)
    return m, n, learns, kind, shift


@pytest.mark.example
def test_tour_of_the_region_set_embedding(tour):
    m, n, learns, kind, shift = made_up_cells()
    design = pl.DataFrame({LEARNS: learns})

    tour.intro("Before any template is learned, similar cells are pooled into pseudogroups. A single cell has too "
               "few calls per bin, but plenty per region set (a region set is a leaf of the feature tree: thousands of "
               "CGs). Here 60 made-up cells have calls in 7 region sets. Cells 0-29 and cells 30-59 are two kinds: "
               "the second is less methylated in region sets 0 and 1. Every cell also has its own overall level, "
               "which must not decide the pseudogroups.")
    tour.diagram("flow", FLOW)
    tour.when(embedding.region_set_values, sets="seen", at="flow:seen", show=["seen"],
              say="Only region sets in which some train cell has a call are used. Region set 6 has calls in test cells "
                  "only, so it is dropped: nothing about the embedding is learned from test cells.")
    tour.when(embedding.region_set_values, sets="a", at="flow:intercepts", show=["a"],
              chart=chart.bars(y="1 / (1 + 2.718281828 ** -a)",
                               title="each region set's intercept a_r, as a fraction"),
              say="Each region set's intercept a_r is fitted on the train cells, together with a level per train cell "
                  "(templates.fit_intercepts, the same fit as the template step's step 2, with region sets as rows "
                  "and train cells as columns). As fractions they are close to the usual 0.8, 0.7, 0.2, 0.6, 0.85, "
                  "0.4, pulled toward the middle in region sets 0 and 1, where half the cells are less methylated.")
    tour.when(embedding.region_set_values, sets="h", at="flow:levels",
              chart=chart.points(x="h", y="m.sum(1) / n.sum(1)",
                                 title="each cell's level h_i (logit) against its overall fraction"),
              say="Then every cell, train or test, gets its own level h_i with the a_r fixed: the shift on the logit "
                  "scale that makes its expected methylated calls, sum_r n_r sigma(a_r + h_i), equal its observed ones. "
                  "It follows the cell's overall fraction.")
    tour.when(embedding.region_set_values, returns=True, at="flow:values",
              chart=chart.heatmap(z="returned[0]"),
              say="A cell's value in region set r is x_ir = (m_ir + 5 q_ir) / (n_ir + 5) - q_ir, with q_ir = "
                  "sigma(a_r + h_i): its fraction (shrunk toward q_ir by 5 pseudocounts) minus what its level "
                  "predicts. The level is taken out on the logit scale and the pattern kept on the fraction scale. "
                  "In the table (cells x region sets), cells 30-59 stand out in region sets 0 and 1.")
    tour.when(embedding.scale, sets="constant", show=["mean", "sd"],
              at="flow:scaled",
              say="Each column is centred and divided by its sd over the train cells only (and clipped at 10 sd), so "
                  "every region set counts on the same scale. A column with no spread over the train cells would be "
                  "set to 0. Then the design's technical factors would be removed (correction.py; none here).")
    tour.when(embedding.pca, returns=True, at="flow:pcs",
              chart=chart.points(x="returned[0][:, 0]", y="returned[0][:, 1]",
                                 title="every cell on the first two principal components"),
              say="The principal components are fitted on the train cells and every cell placed on them. The first "
                  "explains {returned[1][0]:.0%} of the variance and separates the two kinds: cells 0-29 on one side, "
                  "cells 30-59 on the other.")
    tour.when(embedding.kmeans, sets="sizes", at="flow:pseudogroups", show=["sizes"],
              chart=chart.points(x="coords[:, 0]", y="coords[:, 1]", color="labels",
                                 title="k-means clusters of the train cells, applied to every cell"),
              say="K-means, fitted on the train cells and applied to every cell, makes the pseudogroups: here 2, "
                  "one per kind ([method] pseudogroups is 300 by default, many more than the cell types, so each "
                  "pseudogroup pools cells that are alike). The clusters are named c1, c2, ... by their number of "
                  "train cells, so that test cells can never rename one.")

    x, seen, a, h = embedding.region_set_values(m, n, learns)
    x, _ = embedding.prepare(x, design, Design(), None, None)
    coords, share = embedding.pca(x, 3, learns)
    groups = embedding.kmeans(coords, 2, 0, learns)
    assert seen.tolist() == [True] * 6 + [False]
    assert len(set(groups[kind == 0])) == 1 and len(set(groups[kind == 1])) == 1 and groups[0] != groups[-1]
    assert np.corrcoef(h, shift)[0, 1] > 0.75                  # the levels follow each cell's own shift
    # the point of taking the level out: on the raw fractions, scaled the same way, the first component follows
    # each cell's overall level (correlation 0.92) instead of telling the kinds apart
    raw = (m / np.maximum(n, 1))[:, seen]
    raw = (raw - raw[learns].mean(0)) / raw[learns].std(0)
    raw_coords, _ = embedding.pca(raw, 3, learns)
    assert abs(np.corrcoef(raw_coords[:, 0], shift)[0, 1]) > 0.9
    assert abs(np.corrcoef(coords[:, 0], shift)[0, 1]) < 0.3
