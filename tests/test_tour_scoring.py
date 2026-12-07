"""A tour of scoring one cell on the templates (method/templates.py, stage coefficients): the cell's level, its
departures from the model's bin intercepts, and its coefficients by weighted ridge regression on the loadings of the
fold it is not in (cross-fitting). Start it with TestLens's "Start tour"; under plain pytest it checks that every step
still happens (it is skipped if the testlens_tour package is not installed)."""
import numpy as np
import pytest

from template_mc.method import templates
from template_mc.util.numerics import sigmoid

from test_tour_templates import BINS, made_up_profiles

tour_package = pytest.importorskip("testlens_tour")
chart = tour_package.chart

FLOW = """
flowchart LR
  calls[the cell's calls in the bins it covers] --> model[the other fold's model: b_j and loadings]
  model --> level[the cell's level c] --> departures[departures y_j] --> ridge[weighted ridge regression]
  ridge --> coefficients[coefficients z: one per template]
"""


def a_cell_like_pseudogroup_0(seed: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(covered bins, methylated calls, calls) of one made-up cell drawn like pseudogroup 0 of made_up_profiles (less
    methylated in bins 0-19), at single-cell depth: 4 calls in each of 40 of the 60 bins."""
    rng = np.random.default_rng(seed)
    usual = np.tile([0.8, 0.8, 0.2, 0.5, 0.8, 0.3], BINS // 6)
    p = usual.copy()
    p[0:20] = np.clip(p[0:20] - 0.3, 0.02, 0.98)       # as made_up_profiles does
    idx = np.sort(rng.choice(BINS, 40, replace=False))
    n = np.full(len(idx), 4.0)
    return idx, rng.binomial(4, p[idx]).astype(np.float64), n


@pytest.mark.example
def test_tour_of_scoring_a_cell(tour):
    out = templates.fit(made_up_profiles(), np.ones(BINS), agreement_min=0.15, max_templates=400)
    # the cell is in fold 0, so it is scored on fold 1's model (pipeline._coef: models[1 - fold])
    L = out["fold1_loadings"]
    other_fold = templates.Model(L, out["fold1_intercepts"], templates.ridge_penalty(L, ridge=1.0))
    idx, m, n = a_cell_like_pseudogroup_0()

    tour.intro("Once the templates are learned (test_tour_templates.py), every cell gets one coefficient per "
               "template: how strongly the cell shows that template's pattern. This cell is made up like the cells of "
               "pseudogroup 0: less methylated in bins 0-19. It is in fold 0, so it is scored on fold 1's model, "
               "whose bin intercepts and loadings were fitted without fold 0's cells. That is cross-fitting: a cell's "
               "own noise never shaped the loadings it is scored on.")
    tour.diagram("flow", FLOW)
    tour.when(templates.score_cell, starts=True, at="flow:calls",
              say="A cell has few calls: here 4 in each of the {idx.size} bins it covers (of 60). Only the covered "
                  "bins enter its score: the model's intercepts and loadings are taken at those bins.")
    tour.when(templates.score_cell, sets="L", at="flow:model", show=["b", "L"],
              chart=chart.bars(y="L[:, 0]", x="idx", title="template 0's loadings at the covered bins (fold 1)"),
              say="b holds the model's bin intercepts b_j (logit scale) and L its loadings (bins x templates) at the "
                  "covered bins. Template 0 stands out in bins 0-19.")
    tour.record(templates.cell_level, "c", at="flow:level",
                chart=chart.bars(y="[lo, c, hi]", x="['lower end', 'c', 'upper end']",
                                 title="the bracket around the cell's level, narrowing"),
                say="The cell's level c is its overall methylation relative to the bin intercepts: it solves "
                    "sum_j n_j sigma(b_j + c) = sum_j m_j, the expected methylated calls equal to the observed. "
                    "Newton steps find it inside a bracket that every step narrows (press Play). Here c = {returned:.3f} "
                    "(logit scale): the cell is a little less methylated overall than the intercepts b_j, as a cell "
                    "losing methylation in bins 0-19 should be. Taking c out first keeps a cell's overall level from "
                    "passing for a pattern.")
    tour.when(templates.coefficients, sets="q", at="flow:departures",
              chart=chart.bars(y="m / n - q", title="departures y_j = m_j / n_j - sigma(b_j + c), covered bins in order"),
              say="With the level set, each covered bin has an expected fraction q_j = sigma(b_j + c). The cell's "
                  "departures y_j = m_j / n_j - q_j are what the templates must explain. With 4 calls a bin, each "
                  "departure is very noisy (calls come in quarters), but the first 12 bars, the covered bins among 0-19, "
                  "lean below 0: they average -0.08, against +0.04 for the rest (checked below).")
    tour.when(templates.ridge_solve, sets="G", at="flow:ridge", show=["G", "penalty"],
              say="The coefficients z minimise sum_j n_j (y_j - sum_k z_k L_jk)^2 + sum_k P_k z_k^2: a regression of the "
                  "departures on the loadings, each bin weighted by its calls, with a ridge penalty P_k pulling each "
                  "coefficient toward 0. G = L'NL + diag(P) is the matrix of its normal equations, solved by "
                  "Cholesky. P_k is [method] ridge times the variance of template k's loadings, so the penalty is the "
                  "same size relative to each template's own scale.")
    tour.when(templates.score_cell, returns=True, at="flow:coefficients", show=["returned"],
              say="The result: coefficients z = {returned[0]} and level c = {returned[1]:.3f}. z_0 is negative, the "
                  "side of template 0 where pseudogroups 0-2 sit (their weights in its direction are negative): the "
                  "cell is placed with its lineage from 160 calls. These coefficients, scaled and weighted by each "
                  "template's fold agreement, are the cell's place in the final embedding (test_tour_embedding.py).")

    scored = templates.score_cell(other_fold, idx, m, n)
    assert scored is not None                                   # (None only for a cell without calls)
    z, c = scored
    assert z.shape == (2,) and z[0] < 0 < out["pseudogroup_scores"][3, 0]
    q = sigmoid(other_fold.intercepts[idx] + c)
    assert abs((n * q).sum() - m.sum()) < 1e-6                  # the level matches expected and observed calls
    y, early = m / n - q, idx < 20                              # the departures' averages that the tour quotes
    assert early.sum() == 12 and round(y[early].mean(), 2) == -0.08 and round(y[~early].mean(), 2) == 0.04
