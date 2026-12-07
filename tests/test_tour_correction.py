"""A tour of the technical correction (method/correction.py, used by both embeddings): plate effects fitted together
with the timepoint's and subtracted, the timepoint's left in. Start it with TestLens's "Start tour"; under plain
pytest it checks that every step still happens (it is skipped if the testlens_tour package is not installed)."""
import numpy as np
import polars as pl
import pytest

from template_mc.io.cells import LEARNS
from template_mc.io.settings import Design
from template_mc.method import correction

tour_package = pytest.importorskip("testlens_tour")
chart = tour_package.chart

FLOW = """
flowchart LR
  cells[the cells table: design columns] --> fitting[fitting cells] --> combos[combinations and their means]
  combos --> fit[least squares: timepoint + plate] --> effects[plate effects] --> subtract[subtracted from every cell]
"""

TIMEPOINT_EFFECT = 1.0                                      # E2 cells are 1.0 higher than E1 cells
PLATE_EFFECT = {"p1": 0.5, "p2": -0.2, "p3": -0.3, "p4": 0.8}


def made_up_cells(seed: int = 0) -> tuple[pl.DataFrame, np.ndarray]:
    """(cells table, values: cells x 1). Each value is the timepoint's effect plus the plate's plus noise (sd 0.05).

    The plates hold the timepoints unevenly: p1 6 E1 and 2 E2 train cells, p2 4 and 4, p3 1 and 7. Each of p1-p3
    also has one test cell of each timepoint. Plate p1 has a control cell (sample_type control), and plate p4 holds a
    single test cell."""
    rng = np.random.default_rng(seed)
    rows = []
    for plate, (e1, e2) in {"p1": (6, 2), "p2": (4, 4), "p3": (1, 7)}.items():
        for timepoint, count in (("E1", e1), ("E2", e2)):
            rows += [(plate, timepoint, "embryo", "train")] * count + [(plate, timepoint, "embryo", "test")]
    rows += [("p1", "E1", "control", "train"), ("p4", "E2", "embryo", "test")]
    t = pl.DataFrame(rows, schema=["plate", "timepoint", "sample_type", "split"], orient="row")
    t = t.with_columns(pl.col("split").eq("train").alias(LEARNS))
    true = np.array([TIMEPOINT_EFFECT * (tp == "E2") + PLATE_EFFECT[p] for p, tp in zip(t["plate"], t["timepoint"])])
    return t, (true + rng.normal(0, 0.05, t.height))[:, None]


def timepoint_gap(t: pl.DataFrame, x: np.ndarray) -> float:
    """The mean of the E2 train cells minus that of the E1 train cells."""
    tp, learns = t["timepoint"].to_numpy(), t[LEARNS].to_numpy()
    return float(x[learns & (tp == "E2"), 0].mean() - x[learns & (tp == "E1"), 0].mean())


@pytest.mark.example
def test_tour_of_the_correction(tour):
    cells, x = made_up_cells()
    roles = Design(keep=("timepoint",), remove=("plate",), fit_on="sample_type = 'embryo'")

    tour.intro("Both embeddings remove technical effects ([design] remove) while keeping biological ones ([design] "
               "keep). Here one column of values has a timepoint effect (E2 is 1.0 above E1) and a plate effect (p1 "
               "+0.5, p2 -0.2, p3 -0.3). The plates hold the timepoints unevenly, p3 mostly E2, so a plate's mean "
               "mixes its own effect with its timepoints'. Subtracting each plate's mean would therefore remove part "
               "of the timepoint effect too.")
    tour.diagram("flow", FLOW)
    tour.when(correction.fitting_cells, returns=True, at="flow:fitting", show=["returned"],
              say="Which cells are fitting cells (True). The fit learns only from them: train cells that meet [design] fit_on (here "
                  "sample_type = 'embryo') and have every factor's value. The test cells, the control cell and plate "
                  "p4's single test cell are left out of the fit; all of them are still corrected.")
    tour.when(correction.BlockFit.__init__, sets="rank", at="flow:combos", show=["combos"],
              chart=chart.heatmap(z="self.X"),
              say="The fit works on combinations: each distinct (timepoint, plate) among the fitting cells. The design "
                  "matrix X (the heatmap) has one row per combination. The first kept factor gets one column per level (E1, E2: they "
                  "play the part of an intercept); each removed factor is coded sum-to-zero, one column per level but "
                  "the last, so the plate effects sum to 0. This is lm(y ~ timepoint + plate) on the combination "
                  "means.")
    tour.when(correction.BlockFit.effects, sets="coef", at="flow:fit", show=["coef"],
              say="Least squares over the combinations' means (each combination counts once, whatever its number of "
                  "cells) gives the coefficients: the E1 and E2 levels, then plate effects for p1 and p2; p3's is "
                  "minus their sum.")
    tour.when(correction.Correction.apply, sets="stack", at="flow:effects", show=["stack"],
              say="The plate effects, one row per plate (p1, p2, p3), with an extra row of 0 for cells whose plate had "
                  "no fitting cell. They are close to the true +0.5, -0.2 and -0.3, on top of the plates' mean "
                  "effect of 0 (the true effects average 0, too).")
    tour.when(correction.correct, returns=True, at="flow:subtract", show=["returned"],
              say="Every cell has its plate's effect subtracted, fitting or not. Plate p4 has no fitting cell, so its "
                  "test cell keeps its value (fitting_cells 0 in the effects table): nothing is ever fitted on test "
                  "cells. The timepoint effect and each cell's own departure stay in place.")

    before = timepoint_gap(cells, x)
    naive = x.copy()                                       # each plate's mean subtracted, for comparison
    for plate in ("p1", "p2", "p3"):
        rows = (cells["plate"] == plate).to_numpy() & cells[LEARNS].to_numpy()
        naive[(cells["plate"] == plate).to_numpy()] -= naive[rows].mean()
    x, effects = correction.correct(x, cells, roles)
    assert abs(timepoint_gap(cells, x) - TIMEPOINT_EFFECT) < 0.05          # the timepoint effect kept
    assert timepoint_gap(cells, naive) < 0.75                              # plate means would have eaten into it
    assert before != pytest.approx(timepoint_gap(cells, x))
    p4 = (cells["plate"] == "p4").to_numpy()
    assert effects.filter(pl.col("level") == "p4")["fitting_cells"].item() == 0
    assert x[p4, 0].item() == pytest.approx(TIMEPOINT_EFFECT + PLATE_EFFECT["p4"], abs=0.2)   # left as it was
