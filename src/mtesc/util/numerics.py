"""Small numerical helpers shared by the steps."""
import numpy as np
from numpy.typing import ArrayLike, NDArray


def logit(p: ArrayLike) -> NDArray[np.float64]:
    """log(p / (1 - p)), with p kept within [0.0001, 0.9999] so that a fraction of exactly 0 or 1 stays finite."""
    q = np.clip(np.asarray(p, np.float64), 1e-4, 1 - 1e-4)
    return np.log(q / (1 - q))


def sigmoid(x: ArrayLike) -> NDArray[np.float64]:
    """The inverse of logit: 1 / (1 + exp(-x))."""
    return 1 / (1 + np.exp(-np.asarray(x, np.float64)))


def column_blocks(n_rows: int, n_columns: int) -> list[slice]:
    """Slices of columns small enough that a block of n_rows rows in float64 takes about 1 GB."""
    width = max(1, (1 << 27) // max(n_rows, 1))
    return [slice(a, min(a + width, n_columns)) for a in range(0, n_columns, width)]


def first_index[T](values: list[T]) -> tuple[list[T], NDArray[np.int64]]:
    """(distinct values in first-appearance order, each value's 0-based index among them)."""
    names = list(dict.fromkeys(values))
    position = {v: i for i, v in enumerate(names)}
    return names, np.array([position[v] for v in values], np.int64)


def ranges(starts: NDArray[np.int64], counts: NDArray[np.int64]) -> NDArray[np.int64]:
    """The integers start, start + 1, ..., start + count - 1 of each (start, count) pair, concatenated in order: e.g.
    starts [10, 50], counts [3, 2] give [10, 11, 12, 50, 51]."""
    starts, counts = np.asarray(starts, np.int64), np.asarray(counts, np.int64)
    total = int(counts.sum())
    # position within its own range: the running index minus where its range begins in the output
    within = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
    return np.repeat(starts, counts) + within
