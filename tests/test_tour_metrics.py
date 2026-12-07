"""A tour of the metric engine (judge/metrics.py): how one neighbour metric judges an embedding, observed against
expected, for a technical metric (do a cell's neighbours share its plate?) and a twin metric (do two embeddings made
from different halves of the genome give a cell the same neighbours?). Start it with TestLens's "Start tour"; under
plain pytest it checks that every step still happens (it is skipped if the testlens_tour package is not installed)."""
import numpy as np
import polars as pl
import pytest

from template_mc.judge import declare, metrics, report

tour_package = pytest.importorskip("testlens_tour")
chart = tour_package.chart

FLOW = """
flowchart LR
  table[cells table and embedding] --> strata[strata: within columns]
  strata --> neighbours[each judged cell's k nearest pool cells]
  neighbours --> observed[observed: share of neighbours related]
  strata --> expected[expected: share of all other pool cells related]
  observed --> value[value = sum observed / sum expected]
  expected --> value
"""

CELLS = 60


def made_up_embedding(seed: int = 0):
    """(cells table, embedding, twin embeddings). 60 cells of 2 types on 3 plates (every combination 10 cells). The
    embedding puts the types far apart (3 units) and, a technical leak, shifts each plate by 0.8 units on a second
    axis (noise sd 0.3). The twins are the embedding plus independent noise (sd 0.5): stand-ins for embeddings made
    from the two halves of a genome partition. Every fourth cell is judged (split test); all cells are pool cells."""
    rng = np.random.default_rng(seed)
    cell = np.arange(CELLS)
    table = pl.DataFrame({"cell_id": [f"c{i}" for i in cell], "type": cell % 2, "plate": [f"p{i % 3}" for i in cell],
                          "split": np.where(cell % 4 == 0, "test", "train")})
    x = np.column_stack([3.0 * (cell % 2), 0.8 * (cell % 3)]) + rng.normal(0, 0.3, (CELLS, 2))
    twins = (x + rng.normal(0, 0.5, x.shape), x + rng.normal(0, 0.5, x.shape))
    return table, x, twins


@pytest.mark.example
def test_tour_of_a_metric(tour):
    table, x, twins = made_up_embedding()
    pool = np.ones(CELLS, bool)
    judged = (table["split"] == "test").to_numpy()
    plate = declare.check({"name": "same plate", "category": "technical", "relation": "same:plate",
                           "within": ["type"], "target": "equal"})
    twin = declare.check({"name": "twins", "category": "reproducibility", "relation": "twin:halves",
                          "target": "above"})

    tour.intro("A benchmark judges an embedding by its neighbours. Every metric is the same computation: for each "
               "judged cell, a relation is counted among its k nearest neighbours (observed) and among all other "
               "cells that could have been its neighbours (expected, what random neighbours would give). Here 60 "
               "made-up cells of 2 types on 3 plates have an embedding that separates the types but also leaks the "
               "plate. Two metrics judge it.")
    tour.diagram("flow", FLOW)
    tour.when(metrics.cell_values, sets="strata", at="flow:strata", show=["strata"],
              say="The first metric, 'same plate', asks whether a cell's neighbours share its plate, within each type "
                  "(within = [\"type\"]): neighbours and random cells alike are drawn from the cell's own stratum, so "
                  "the metric is not fooled by the types themselves. Its target is equal: a good embedding gives about "
                  "1, as if the plate did not matter.")
    tour.when(metrics._nearest, returns=True, at="flow:neighbours", show=["returned"],
              say="Each judged cell's k = 5 nearest pool cells of its stratum (itself excluded), as rows of the "
                  "table. Pool cells are those that may be neighbours ([benchmark] pool, train and test by default); "
                  "judged cells are those that get a value ([benchmark] evaluate, test by default).")
    tour.when(metrics._indicator, sets="observed", at="flow:observed", show=["related"],
              say="related marks, per judged cell, which of its neighbours are on its plate. observed is their share.")
    tour.when(metrics._related_pool_rows, returns=True, at="flow:expected", show=["returned"],
              say="expected needs, for each judged cell, how many other pool cells of its stratum share its plate "
                  "(here 9 of the 29: a third), counted from group sizes rather than by looking at every pair.")
    tour.when(report.ratio_rows, sets="ratio", at="flow:value", show=["n", "ratio"],
              say="The value is sum(observed) / sum(expected) over the {n} judged cells: {ratio:.2f}. Neighbours share "
                  "the plate {ratio:.1f} times as often as random cells would: the embedding has kept a plate effect "
                  "that a correction ([design] remove) should have taken out.")
    tour.when(metrics._overlap, returns=True, at="flow:observed",
              chart=chart.bars(y="returned[0]", title="each judged cell: overlap of its 5 neighbours in the two twins"),
              say="The second metric, 'twins', compares two embeddings of the same cells made from the two halves of "
                  "a genome partition (twin:<partition>). observed is the overlap of a cell's 5 neighbours in one "
                  "with its 5 in the other; expected is the chance that a "
                  "random cell is among them: 5 of the 59 other pool cells, {returned[1][0]:.3f}. (No within here: "
                  "the stratum is every cell.)")
    tour.when(report.ratio_rows, sets="ratio", at="flow:value", show=["n", "ratio"],
              say="The twins share neighbours {ratio:.1f} times as often as chance (target above; at most 59 / 5 = 11.8 here, for identical neighbours): what the "
                  "embedding finds in one half of the genome, the other half finds too. That is the held-out genome "
                  "check: biology repeats across the genome, noise does not.")

    same_plate = metrics.evaluate(plate, table, x, pool, judged, k_default=5)
    twin_rows = metrics.evaluate(twin, table, None, pool, judged, k_default=5, twin=twins)
    assert same_plate[0]["metric"] == "same plate" and same_plate[0]["value"] > 1.5
    assert twin_rows[0]["value"] > 3
