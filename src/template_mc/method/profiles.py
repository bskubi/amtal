"""Pseudogroup profiles (stage profiles): per fold, each pseudogroup's train cells' calls summed per bin. The
template step learns from these pooled profiles, because single cells have too few calls per bin.

Terms
  profile   one pseudogroup's methylated calls and calls per bin, summed over its train cells of one fold
  table     a fold's profiles, pseudogroups x bins: one row per pseudogroup with train cells, the pseudogroups with
            most train cells first (order)
"""
import numpy as np
from numpy.typing import NDArray


def order(groups: NDArray, learns: NDArray[np.bool_]) -> tuple[list, NDArray[np.int64]]:
    """(the pseudogroups with train cells, most train cells first, ties by name; each cell's row in that order, -1
    for a cell whose pseudogroup has no train cell). groups: every cell's pseudogroup; learns: the train cells."""
    names, sizes = np.unique(groups[learns], return_counts=True)
    by_size = np.lexsort((names, -sizes))                     # most train cells first, then by name
    names = names[by_size].tolist()
    index = {g: i for i, g in enumerate(names)}
    return names, np.array([index.get(g, -1) for g in groups.tolist()], np.int64)


def count_type(row: NDArray[np.int64], rows: list[NDArray[np.int64]], most_per_cell: int) -> type:
    """The integer type of the tables: 2 bytes when no count can exceed 65,535, else 4, so counts are exact. A
    pseudogroup's count in a bin is at most its train cells in the fold (rows: each fold's train cells; row: every
    cell's table row) times most_per_cell, the most calls one cell can have in one bin: the most reference CGs of
    any bin, as a cell has at most one call per CG. Both are known without reading the calls."""
    largest = max(int(np.bincount(row[r][row[r] >= 0], minlength=1).max()) for r in rows)
    return np.uint16 if largest * most_per_cell <= np.iinfo(np.uint16).max else np.uint32


def pooled(cells, n_bins: int) -> tuple[NDArray[np.uint32], NDArray[np.uint32]]:
    """One profile: (methylated calls, calls) per bin summed over cells, an iterable of each cell's (bins it has
    calls in, m, n in each). A cell's bins are distinct, so each is added once."""
    m_sum, n_sum = np.zeros(n_bins, np.uint32), np.zeros(n_bins, np.uint32)
    for idx, m, n in cells:
        m_sum[idx] += m.astype(np.uint32)
        n_sum[idx] += n.astype(np.uint32)
    return m_sum, n_sum
