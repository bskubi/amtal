"""Removing technical effects from a cells x columns table while keeping biological ones ([design] in the settings).

Terms
  kept factor     a column of the cells table whose effects must stay, e.g. timepoint ([design] keep)
  removed factor  a column whose effects are subtracted, e.g. plate ([design] remove)
  level           one value of a factor, e.g. plate p3. Factors are categorical: every distinct value is a level
  block           one value of [design] fit_within (e.g. one prep), or the whole table when fit_within is unset. Each
                  block is fitted on its own, so a removed level's effect is its effect within its block
  fitting cell    a train cell (split = train) that satisfies [design] fit_on (an SQL condition on the cells table,
                  e.g. "sample_type = 'embryo'"; unset: every train cell) and has a value of fit_within and of every
                  kept and removed factor. Only fitting cells' values enter the fit
  combination     one combination of kept and removed levels within a block (e.g. timepoint E9.5 on plate p3 in prep
                  1) that holds at least one fitting cell

The fit, per block and per column of the table. Each combination u's mean over its fitting cells, y_u, is modelled as
one effect per kept factor plus one per removed factor, at u's levels:
  y_u = sum over kept factors F of beta_F(level of u) + sum over removed factors F of gamma_F(level of u) + error,
fitted by ordinary least squares over the block's combinations. The fit is unweighted: every combination counts once,
whatever its number of fitting cells (as R's lm on the combination means would). Coding: the first kept factor has one
coefficient per level (it plays the part of the intercept; with no kept factor there is one intercept), and every
other factor is in sum-to-zero coding, so each removed factor's effects gamma sum to 0 over its levels in the block.
With one kept and one removed factor this is lm(y ~ timepoint + plate).

The correction. Every cell, fitting or not (test and holdout cells, control cells that fail fit_on), has subtracted,
for each removed factor, the fitted effect gamma of its level in its block. That effect is 0, and the cell keeps its
value as far as that factor goes, when
  - the cell's block has no fitting cells (e.g. a block made only of test or holdout cells): nothing is fitted on
    test or holdout cells, so such a block is not corrected at all
  - the cell's level has no fitting cell in its block (e.g. a plate holding only control cells)
  - the cell's block or level is missing (null)
The kept factors' effects and each cell's departure from its combination's mean stay in place.

In the code: fit(design, roles) sets up what depends on the design alone (the fitting cells, each block's design
matrix and combinations, each cell's row of the effects), as a Correction; its apply(X) fits the effects to X's values
and subtracts them. correct(X, design, roles) does both. Since only fitting
cells enter the fit, adding rows that are not train cells (as half_cells.py adds half-cells) never changes any
other cell's correction.

The effects table (one row per block, removed factor and level that the block's cells have): cells (the block's cells
at that level), fitting_cells (those the fit used; 0 means the effect is 0: those cells are not corrected for this
factor) and rms (the root mean square of the level's effect over the table's columns).

Confounding: if a block's design matrix is not of full column rank (a removed factor cannot be told apart from the
kept ones, e.g. every plate holding a single timepoint), the run stops and names the block.

Example: keep = timepoint, remove = plate, fit_within = prep (each prep's plates fitted on their own), fit_on =
"sample_type = 'embryo'" (control cells corrected but not fitted on).
"""
import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy import sparse

from template_mc.io.cells import LEARNS
from template_mc.util.numerics import column_blocks, first_index
from template_mc.io.settings import Design

EFFECTS_SCHEMA = {"block": pl.String, "term": pl.String, "level": pl.String, "cells": pl.Int64,
                  "fitting_cells": pl.Int64, "rms": pl.Float64}


def group_means(Y: NDArray, index: NDArray[np.int64], n_groups: int) -> NDArray[np.float64]:
    """The mean row of Y in each group (index: each row's group, 0 .. n_groups - 1)."""
    members = sparse.csr_matrix((np.ones(len(index)), (index, np.arange(len(index)))), shape=(n_groups, len(index)))
    n = np.bincount(index, minlength=n_groups).astype(np.float64)
    return np.asarray(members @ Y, np.float64) / np.maximum(n, 1)[:, None]


def _coded(levels: NDArray[np.int64], full: bool) -> NDArray[np.float64]:
    """A categorical's columns of the design matrix: one-hot (full), or sum-to-zero (one column per level but the
    last, which is -1 in every column)."""
    k = int(levels.max()) + 1
    onehot = np.eye(k)[levels]
    return onehot if full else onehot[:, :-1] - onehot[:, -1:]


def factor_columns(roles: Design) -> list[str]:
    """fit_within (if set), the kept factors and the removed factors."""
    return [*([roles.fit_within] if roles.fit_within else []), *roles.keep, *roles.remove]


def fitting_cells(design: pl.DataFrame, roles: Design) -> NDArray[np.bool_]:
    """Which cells the fit uses (module docstring): train cells that satisfy fit_on and have every factor's value."""
    fits = design[LEARNS].to_numpy().copy()
    if roles.fit_on:
        fits &= design.select(pl.sql_expr(roles.fit_on)).to_series().fill_null(False).to_numpy()
    for c in factor_columns(roles):
        fits &= design[c].is_not_null().to_numpy()
    return fits


class BlockFit:
    """One block's least squares fit: its fitting cells (rows of the table), each one's combination, the design
    matrix over the combinations, and each removed factor's levels and coefficient columns."""

    def __init__(self, block: str, rows: NDArray[np.int64], design: pl.DataFrame, roles: Design):
        self.block, self.rows = block, rows
        values = design[rows].select(pl.col(c).cast(pl.String) for c in [*roles.keep, *roles.remove])
        combos, self.combo = first_index(list(values.iter_rows()))       # each fitting cell's combination
        self.n_combos = len(combos)
        # each combination's level of every factor (a combination fixes them all)
        level = {c: first_index([u[k] for u in combos]) for k, c in enumerate(values.columns)}
        columns = ([_coded(level[roles.keep[0]][1], True)] if roles.keep else [np.ones((len(combos), 1))])
        columns += [_coded(level[c][1], False) for c in roles.keep[1:]]
        self.levels: list[list[str]] = []          # per removed factor: its levels in this block
        self.columns: list[slice] = []             # per removed factor: its coefficients' columns
        at = sum(c.shape[1] for c in columns)
        for c in roles.remove:
            names, codes = level[c]
            coded = _coded(codes, False)
            self.levels.append(names)
            self.columns.append(slice(at, at + coded.shape[1]))
            columns.append(coded)
            at += coded.shape[1]
        self.X = np.hstack(columns)
        rank = np.linalg.matrix_rank(self.X)
        assert rank == self.X.shape[1], (f"correction, block {block!r}: the removed terms cannot be told apart from "
                                         f"the kept ones (design rank {rank} of {self.X.shape[1]})")

    def effects(self, Y: NDArray[np.float64]) -> list[NDArray[np.float64]]:
        """Per removed factor, its levels x columns effects gamma (sum 0 over the levels), from Y, the table's rows
        of this block's fitting cells (in the order of self.rows)."""
        coef = np.linalg.lstsq(self.X, group_means(Y, self.combo, self.n_combos), rcond=None)[0]
        # sum-to-zero coding: the last level's effect is minus the sum of the others'
        return [np.vstack([coef[s], -coef[s].sum(0, keepdims=True)]) for s in self.columns]


def block_fits(design: pl.DataFrame, roles: Design, block_of_cell: NDArray, fits: NDArray[np.bool_]
               ) -> list[BlockFit]:
    """One fit per block that has fitting cells (fits: which cells are fitting cells), in sorted block order."""
    return [BlockFit(b, np.flatnonzero(fits & (block_of_cell == b)), design, roles)
            for b in sorted(set(block_of_cell[fits]))]


class Correction:
    """The correction of one cells table (the rows of `design`), set up from the design alone: the fitting cells,
    each block's fit (BlockFit) and, per removed factor, each cell's row in the stack of fitted effects. The effects
    themselves are computed by apply from the values it is given: each is a least-squares fit to combination means,
    so it is linear in the values. One Correction applied to several tables of the same cells (attribution's chunks)
    therefore subtracts, from their sum, exactly what applying it to the summed table would."""

    def __init__(self, design: pl.DataFrame, roles: Design):
        self.design, self.roles = design, roles
        self.block_of_cell = np.array(design[roles.fit_within].cast(pl.String).to_list() if roles.fit_within
                                      else ["all"] * design.height, dtype=object)
        self.fitting = fitting_cells(design, roles)
        self.fits = block_fits(design, roles, self.block_of_cell, self.fitting) if roles.remove else []
        # per removed factor: the (block, level) of each row of its stacked effects (every fit's levels in turn), and
        # each cell's row in that stack; a cell with no fitted (block, level) gets the extra last row, which is 0
        self.keys = [[(f.block, level) for f in self.fits for level in f.levels[t]] for t in range(len(roles.remove))]
        self.row_of_cell = []
        for t, term in enumerate(roles.remove):
            where = {key: i for i, key in enumerate(self.keys[t])}
            self.row_of_cell.append(np.array([where.get(key, len(self.keys[t])) for key in
                                              zip(self.block_of_cell, design[term].cast(pl.String).to_list())],
                                             np.int64))

    def apply(self, X: NDArray) -> tuple[NDArray, pl.DataFrame]:
        """X (cells x columns, rows in the order of the design) minus its removed factors' effects fitted on X's own
        values, in place (module docstring). Returns X and the effects table."""
        assert X.shape[0] == self.design.height, "correction: X has a row per cell of the design"
        if not self.roles.remove:
            return X, pl.DataFrame(schema=EFFECTS_SCHEMA)
        squares = [np.zeros(len(k)) for k in self.keys]  # per stacked row: its squared effects summed over the columns
        for cols in column_blocks(X.shape[0], X.shape[1]):
            Y = X[:, cols].astype(np.float64)
            per_fit = [f.effects(Y[f.rows]) for f in self.fits]            # all from Y before any subtraction
            for t in range(len(self.roles.remove)):
                stack = np.vstack([*(e[t] for e in per_fit), np.zeros((1, Y.shape[1]))])
                Y -= stack[self.row_of_cell[t]]
                squares[t] += np.square(stack[:-1]).sum(1)
            X[:, cols] = Y
        return X, self.effects_table(squares, X.shape[1])

    def effects_table(self, squares: list[NDArray], n_columns: int) -> pl.DataFrame:
        """The effects table (module docstring): every (block, removed factor, level) the cells have; squares: per
        removed factor and stacked row, the squared effects summed over the columns."""
        tables = []
        for t, term in enumerate(self.roles.remove):
            rms = {key: float(np.sqrt(s / max(n_columns, 1))) for key, s in zip(self.keys[t], squares[t])}
            counts = (pl.DataFrame({"block": self.block_of_cell.tolist(), "level": self.design[term].cast(pl.String),
                                    "fitting": self.fitting},
                                   schema={"block": pl.String, "level": pl.String, "fitting": pl.Boolean})
                      .drop_nulls(["block", "level"])
                      .group_by("block", "level", maintain_order=True)
                      .agg(cells=pl.len(), fitting_cells=pl.col("fitting").sum()))
            tables.append(counts.with_columns(
                term=pl.lit(term),
                rms=pl.Series([rms.get((b, lv), 0.0) for b, lv in zip(counts["block"], counts["level"])],
                              dtype=pl.Float64)))
        return pl.concat(tables).select(list(EFFECTS_SCHEMA)).cast(EFFECTS_SCHEMA)


def fit(design: pl.DataFrame, roles: Design) -> Correction:
    """The correction of the cells of `design` (the cells table's rows, in the order of the tables it will be applied
    to), ready to apply (Correction)."""
    return Correction(design, roles)


def correct(X: NDArray, design: pl.DataFrame, roles: Design) -> tuple[NDArray, pl.DataFrame]:
    """X (cells x columns, rows in the order of `design`) minus its removed factors' effects, in place (module
    docstring): fit, then apply. Returns X and the effects table."""
    return fit(design, roles).apply(X)
