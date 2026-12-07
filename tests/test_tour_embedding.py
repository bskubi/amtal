"""A tour of the final embedding (method/embedding.py, stages embedding and clusters): the cells' coefficients scaled,
weighted by each template's fold agreement, corrected, and clustered. Start it with TestLens's "Start tour"; under
plain pytest it checks that every step still happens (it is skipped if the testlens_tour package is not installed)."""
import numpy as np
import polars as pl
import pytest

from template_mc.io.cells import LEARNS
from template_mc.io.settings import Design
from template_mc.method import embedding

tour_package = pytest.importorskip("testlens_tour")
chart = tour_package.chart

FLOW = """
flowchart LR
  coefficients[cell coefficients: one column per template] --> scaled[scaled over the train cells]
  scaled --> weighted[weighted by fold agreement] --> corrected[technical effects removed]
  corrected --> embedding[the final embedding] --> clusters[k-means: clusters]
"""

AGREEMENT = np.array([0.95, 0.6, 0.2])          # each kept template's fold agreement (templates.py, step 5)


def made_up_coefficients(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(coefficients: 80 cells x 3 templates, learns, kind). Cells 0-39 and 40-79 are two kinds, apart on template 0
    (coefficients -0.4 and +0.4, noise sd 0.15). Template 1 tells two halves of each kind apart, less clearly. Template
    2 is noise only: the made-up counterpart of a template kept with a low fold agreement. Every fifth cell is a test
    cell."""
    rng = np.random.default_rng(seed)
    kind = np.repeat([0, 1], 40)
    half = np.tile(np.repeat([0, 1], 20), 2)
    z = np.column_stack([np.where(kind == 1, 0.4, -0.4) + rng.normal(0, 0.15, 80),
                         np.where(half == 1, 0.1, -0.1) + rng.normal(0, 0.1, 80),
                         rng.normal(0, 0.3, 80)])
    learns = np.arange(80) % 5 != 0
    return z.astype(np.float32), learns, kind


def variance_shares(x: np.ndarray, learns: np.ndarray) -> np.ndarray:
    """Each column's share of the train cells' total variance."""
    v = x[learns].astype(np.float64).var(0)
    return v / v.sum()


@pytest.mark.example
def test_tour_of_the_final_embedding(tour):
    z, learns, kind = made_up_coefficients()
    design = pl.DataFrame({LEARNS: learns})

    tour.intro("Each cell's coefficients on the templates (test_tour_scoring.py) become its place in the final "
               "embedding: one axis per kept template, with no principal components on top. Here 80 made-up cells "
               "have coefficients on 3 templates. Template 0 tells two kinds of cell apart, template 1 two halves of "
               "each kind, and template 2 is noise. Their fold agreements are 0.95, 0.6 and 0.2.")
    tour.diagram("flow", FLOW)
    tour.when(embedding.scale, sets="constant", at="flow:scaled", show=["sd"],
              say="Each axis is centred and divided by its sd over the train cells (sd shown), so every template "
                  "starts on the same footing, however large its coefficients run. That would let the noisy template "
                  "2 count as much as template 0.")
    tour.when(embedding.agreement_weight, returns=True, at="flow:weighted", show=["returned"],
              say="The fold agreement decides instead. Each axis is multiplied by max(rho_k, 0) ** p, rho_k its "
                  "template's fold agreement and p [method] agreement_power (0.75 by default). A template that "
                  "reproduces across the folds keeps most of its weight; one that barely does is shrunk: weights "
                  "{returned[0]:.2f}, {returned[1]:.2f} and {returned[2]:.2f}.")
    tour.when(embedding.prepare, returns=True, at="flow:corrected",
              chart=chart.bars(y="returned[0][:, 0]", title="the final embedding's first axis, cell by cell"),
              say="Last, the design's technical factors would be removed (test_tour_correction.py; none here). The "
                  "result is the final embedding. Its first axis puts cells 0-39 below 0 and cells 40-79 above.")
    tour.when(embedding.kmeans, sets="sizes", at="flow:clusters", show=["sizes"],
              chart=chart.points(x="coords[:, 0]", y="coords[:, 1]", color="labels",
                                 title="k-means clusters on the first two axes"),
              say="[outputs] clusters asks for k-means clusters of the final embedding, fitted on the train cells and "
                  "applied to all, named c1, c2, ... from the largest. Here 2 clusters: the two kinds.")

    x, _ = embedding.prepare(z.copy(), design, Design(), AGREEMENT, 0.75)
    clusters = embedding.kmeans(x.astype(np.float64), 2, 0, learns)
    assert len(set(clusters[kind == 0])) == 1 and len(set(clusters[kind == 1])) == 1
    assert clusters[0] != clusters[-1]
    assert (x[kind == 0, 0] < 0).all() and (x[kind == 1, 0] > 0).all()     # as the tour says of the first axis
    # the weights shrink the noisy template's share of the embedding's variance, from a third (after scaling alone)
    unweighted, _ = embedding.prepare(z.copy(), design, Design(), None, None)
    assert variance_shares(unweighted, learns)[2] == pytest.approx(1 / 3)
    assert variance_shares(x, learns)[2] < 0.1
