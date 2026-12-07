"""The two embeddings and what they share.

Region-set values. For cell i and region set r, with m_ir methylated calls of n_ir calls in the set:
  q_ir = sigma(a_r + h_i), sigma the logistic function, a_r the region-set intercept and h_i the cell's region-set
  level. The a_r are fitted together with the train cells' intercepts on the train cells (templates.fit_intercepts
  with region sets as rows and train cells as columns: binomial likelihood, a normal prior on each a_r standing for
  INTERCEPT_PSEUDO pseudocounts at the train cells' overall fraction). Then every cell's h_i is fitted with the a_r
  fixed (cell_intercepts). h_i is not the cell's level c_i of the template step (templates.py, cells.tsv), which is
  fitted against the bin intercepts of a model.
  x_ir = (m_ir + K q_ir) / (n_ir + K) - q_ir, K = REGION_SET_PSEUDO: the cell's fraction in the set, shrunk toward
  q_ir, minus q_ir.
The cell's level is removed on the logit scale and its pattern kept on the fraction scale, so a cell's level barely
moves region sets that are unmethylated everywhere. Region sets in which no train cell has a call are dropped.

Preparing a table (both embeddings; prepare):
  scale     each column centred and divided by its sd over the train cells, then clipped at +-CLIP_SD. A column whose
            sd over the train cells is at most CONSTANT_SD carries no information and is set to 0 for every cell
  weigh     (final embedding only) each column times max(rho_k, 0) ** p, rho_k its template's fold agreement
            (templates.py, step 5) and p [method] agreement_power
  correct   the removed factors' effects subtracted (correction.py)
The embeddings:
  region-set embedding  the prepared region-set values' first [method] region_set_pcs principal components (pca), then
                        k-means into [method] pseudogroups clusters of the train cells, every cell assigned to its
                        nearest
  final embedding       the prepared cell coefficients themselves: one axis per kept template (no PCA)
  clusters              k-means of the final embedding into [outputs] clusters
K-means (scikit-learn, KMEANS_INITS initializations, the best kept) is fitted on the train cells, seeded by the run's
seed; clusters are named c1, c2, ... from the largest.
"""
from typing import cast

import numpy as np
import polars as pl
from numpy.typing import NDArray
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from template_mc.method import correction
from template_mc.io.cells import LEARNS
from template_mc.util.numerics import column_blocks, sigmoid
from template_mc.io.settings import Design
from template_mc.method.templates import C_BOUND, fit_intercepts
from template_mc.util.workers import Workers

REGION_SET_PSEUDO = 5.0         # K of x_ir
INTERCEPT_PSEUDO = 20.0         # pseudocounts of the prior on the region-set intercepts a_r
CLIP_SD = 10.0                  # scale: values clipped at +-CLIP_SD sd
CONSTANT_SD = 1e-8              # scale: a column with sd at most this over the train cells is constant
KMEANS_INITS = 10
EXACT_COLUMNS = 5_000           # pca: up to this many columns, exact; above, ARPACK


def cell_intercepts(m: NDArray[np.float64], n: NDArray[np.float64], a: NDArray[np.float64],
                    steps: int = 60) -> NDArray[np.float64]:
    """Each cell's region-set level h solving sum_r n_r sigma(a_r + h) = sum_r m_r, within +-C_BOUND (cells without
    calls: 0), by safeguarded Newton steps from 0 as templates.cell_level (a bracket per cell that every step narrows;
    a step leaving it, or with no slope, halves it instead), a fixed number of steps vectorized over all cells (a
    cells x region sets table); templates.cell_level solves the same kind of equation per cell, against a model's
    bin intercepts."""
    h = np.zeros(m.shape[0])
    lo, hi = np.full(m.shape[0], -C_BOUND), np.full(m.shape[0], C_BOUND)
    target = m.sum(1)
    has = n.sum(1) > 0
    for _ in range(steps):
        q = sigmoid(a[None, :] + h[:, None])
        f = (n * q).sum(1) - target
        slope = (n * q * (1 - q)).sum(1)
        hi = np.where(f > 0, h, hi)
        lo = np.where(f > 0, lo, h)
        with np.errstate(divide="ignore", invalid="ignore"):
            new = np.where(slope > 1e-12, h - f / slope, np.nan)
        inside = (new > lo) & (new < hi)
        h = np.where(inside, new, 0.5 * (lo + hi))
    return np.where(has, h, 0.0)


def region_set_values(m: NDArray, n: NDArray, learns: NDArray[np.bool_]
                      ) -> tuple[NDArray[np.float32], NDArray[np.bool_], NDArray[np.float64], NDArray[np.float64]]:
    """(values x, cells x kept region sets; which region sets are kept; their intercepts a_r; each cell's region-set
    level h_i)."""
    seen = n[learns].sum(0) > 0
    m, n = m[:, seen].astype(np.float64), n[:, seen].astype(np.float64)
    # the intercepts on the train cells: region sets as rows, train cells as columns, in this process
    with Workers(1, {"tables": [(m[learns].T, n[learns].T)]}) as pool:
        a, _ = fit_intercepts(pool, 0, int(seen.sum()), int(learns.sum()), INTERCEPT_PSEUDO)
    h = cell_intercepts(m, n, a)
    q = sigmoid(a[None, :] + h[:, None])
    return ((m + REGION_SET_PSEUDO * q) / (n + REGION_SET_PSEUDO) - q).astype(np.float32), seen, a, h


def train_mean_sd(x: NDArray, learns: NDArray[np.bool_]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Each column's mean and sd over the train cells."""
    rows = np.flatnonzero(learns)
    mean, sd = np.zeros(x.shape[1]), np.zeros(x.shape[1])
    for block in column_blocks(len(rows), x.shape[1]):
        part = x[rows, block].astype(np.float64)
        mean[block], sd[block] = part.mean(0), part.std(0)
    return mean, sd


def scale(x: NDArray, learns: NDArray[np.bool_]) -> NDArray:
    """Each column centred and divided by its sd over the train cells, clipped at +-CLIP_SD; columns constant over
    the train cells set to 0. In place."""
    mean, sd = train_mean_sd(x, learns)
    constant = sd <= CONSTANT_SD
    divisor = np.where(constant, 1.0, sd)
    for block in column_blocks(len(x), x.shape[1]):
        part = x[:, block]
        part -= mean[block].astype(x.dtype)
        part /= divisor[block].astype(x.dtype)
        np.clip(part, -CLIP_SD, CLIP_SD, out=part)
        part[:, constant[block]] = 0
    return x


def agreement_weight(agreement: NDArray[np.float64], power: float) -> NDArray[np.float64]:
    """Each template's weight in the final embedding: max(rho_k, 0) ** power, rho_k its fold agreement."""
    return np.clip(agreement, 0, None) ** power


def weigh(x: NDArray, agreement: NDArray[np.float64], power: float) -> NDArray:
    """Each column times its template's agreement weight, in place."""
    column = agreement_weight(agreement, power)
    for block in column_blocks(len(x), x.shape[1]):
        x[:, block] *= column[block].astype(x.dtype)
    return x


def pca(x: NDArray, k: int, learns: NDArray[np.bool_]) -> tuple[NDArray[np.float64], NDArray]:
    """(every cell's coordinates on the train cells' first k principal components, each component's variance share).
    Up to EXACT_COLUMNS columns the components are the exact eigenvectors of the train cells' covariance
    (scikit-learn's "covariance_eigh"); above, ARPACK's iterative solution for the leading ones, with k at most
    min(cells, columns) - 1."""
    learning = x[learns]
    exact = x.shape[1] <= EXACT_COLUMNS
    k = min(k, *learning.shape) if exact else min(k, min(learning.shape) - 1)
    model = PCA(k, svd_solver="covariance_eigh" if exact else "arpack", copy=False, random_state=0).fit(learning)
    del learning
    return model.transform(x).astype(np.float64), model.explained_variance_ratio_


def kmeans(coords: NDArray[np.float64], groups: int, seed: int, learns: NDArray[np.bool_]) -> NDArray[np.str_]:
    """Every cell's cluster name: k-means fitted on the train cells (learns) and applied to every cell; the clusters
    named c1, c2, ... by their size among the train cells, largest first (ties: k-means' own order). Sizes among the
    train cells only, so that test and holdout cells can never rename a cluster."""
    # sklearn is untyped: pyright takes n_init's type (str) from its default "auto"
    model = KMeans(groups, n_init=KMEANS_INITS, random_state=seed)  # pyright: ignore[reportArgumentType]
    # cast: predict returns one integer label per row (pyright's inference of sklearn's untyped code adds a tuple)
    labels = cast(NDArray[np.integer], model.fit(coords[learns]).predict(coords))
    sizes = np.bincount(labels[learns], minlength=groups)
    rank = np.empty(groups, int)
    rank[np.argsort(-sizes, kind="stable")] = np.arange(groups)
    return np.array([f"c{i + 1}" for i in rank])[labels]


def prepare(x: NDArray, design: pl.DataFrame, roles: Design, agreement: NDArray[np.float64] | None,
            power: float | None) -> tuple[NDArray, pl.DataFrame]:
    """Scale, weigh (when agreement is given, with [method] agreement_power as power), correct; in place. design: the
    cells table's rows of x, in order. Returns the table and the correction's effects table."""
    x = scale(x, design[LEARNS].to_numpy())
    if agreement is not None:
        assert power is not None, "prepare: weighing needs the agreement power"
        x = weigh(x, agreement, power)
    return correction.correct(x, design, roles)
