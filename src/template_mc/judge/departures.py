"""Shared departures across the halves of a genome partition: a label-free measure of biology (the metric relation
"departures:<partition>"; metrics.py), after the ladder's held-out-chromosome yardstick ("between").

Do the cells an embedding puts next to each other share methylation structure on the part of the genome it never
saw? A partition's two twin runs (benchmark.twins_of) each see one half of the genome. For a judged cell, its
neighbours are found in the embedding made from one half, and the cell's departures are compared with its
neighbours' on the other half, which that embedding never saw; then the same with the halves swapped.

Departures. In a twin run on half h, for cell i and model bin b of half h that the cell covers (n_ib calls, m_ib
methylated):
  q_ib  = sigma(b_b + c_i), the bin's intercept in the model of the fold the cell is not in plus the cell's level
          (the run's own, fitted on half h): what an average cell at this cell's level gives (as deviations.py)
  D_ib  = m_ib - n_ib q_ib, the cell's methylated calls above (> 0) or below (< 0) that
  S_ib  = n_ib sqrt(q_ib (1 - q_ib)), their typical size
Two cells share structure where they depart the same way at the same bins: sum_b D_ib D_jb is positive. Its scale
grows with the bins they share, so it is read against sum_b S_ib S_jb, the size it would have if every departure
were typical and the same way.

The measure (the ladder's yardstick). Over the judged cells i, with N(i) the cell's neighbours (pool cells of its
stratum, e.g. its embryo) and R(i) every other pool cell of the stratum:
  rho_N = sum_i sum_{j in N(i)} D_i . D_j / sum_i sum_{j in N(i)} S_i . S_j
  rho_R = sum_i mean_{j in R(i)} D_i . D_j / sum_i mean_{j in R(i)} S_i . S_j: what random cells of the stratum
          share (in one embryo: the day's and the embryo's own departures, anything common to its cells)
  value = exp(rho_N - rho_R) (metrics.departure_rows): the excess rho_N - rho_R on the log scale the scores read, so
          1 when neighbours share no more than random cells of their stratum, above 1 for cell state. A difference
          and not a ratio, because rho_R can be about 0 (a stratum of many cell states sharing little on average).
The two directions' sums are added. Means over R(i) come from each stratum's totals:
mean_{j in R(i)} D_i . D_j = D_i . (T_D - D_i) / (its other pool cells), T_D the sum of D_j over the stratum's pool
cells (minus D_i only when i is itself a pool cell). Cells a twin run did not score (no calls on its half) count on
neither side.
"""
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from template_mc import run_reader
from template_mc.util import workers as W
from template_mc.util.numerics import sigmoid
from template_mc.io.settings import Settings

ROWS_PER_TASK = 2000          # pool cells per task when summing a stratum's totals
CELLS_PER_TASK = 200          # judged cells per task when summing their neighbours


@dataclass
class Half:
    """One twin run's departures, on the rows of the judging table: run_row[r] is table row r's row in the twin run
    (-1: not in it, or not scored there)."""
    s: Settings
    run_row: NDArray[np.int64]

    @classmethod
    def of(cls, s: Settings, names: NDArray, log=print) -> "Half":
        """The twin run of settings s, matched to the judging table's cell names (judging.cell_names)."""
        from template_mc.judge import judging
        run = run_reader.load(s, ("calls", "profiles", "model", "coefficients"), "shared departures", log)
        theirs = judging.cell_names(s, run.cells).to_numpy()
        at = {name: i for i, name in enumerate(theirs)}
        scored = run.scored
        rows = np.array([at.get(x, -1) for x in names], np.int64)
        rows[rows >= 0] = np.where(scored[rows[rows >= 0]], rows[rows >= 0], -1)
        return cls(s, rows)

    def state(self) -> dict:
        run = run_reader.load(self.s, ("calls", "profiles", "model", "coefficients"), "shared departures")
        return {"calls": run.calls, "fold": run.fold, "levels": run.levels,
                "intercepts": [np.asarray(m.intercepts, np.float64) for m in run.models],
                "n_bins": len(run.models[0].intercepts)}


def departures(st: dict, i: int) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
    """Twin-run row i's (bins, D, S) (module docstring)."""
    idx, m, n = st["calls"].row(i)
    q = sigmoid(st["intercepts"][1 - int(st["fold"][i])][idx] + st["levels"][i])
    return idx, m - n * q, n * np.sqrt(q * (1 - q))


def _totals(rows: NDArray[np.int64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Worker task: the sums of D and of S over the twin-run rows, as dense vectors over the bins."""
    st = W.STATE
    td, ts = np.zeros(st["n_bins"]), np.zeros(st["n_bins"])
    for i in rows:
        idx, d, s = departures(st, int(i))
        td[idx] += d
        ts[idx] += s
    return td, ts


def _neighbour_sums(task: int, a: int, b: int) -> NDArray[np.float64]:
    """Worker task: for judged cells a:b of task `task` (STATE["tasks"]): per cell (dd_N, ss_N, dd_R, ss_R)."""
    st = W.STATE
    rows, nbs, strata, self_in = (st[k][task] for k in ("query", "neighbours", "stratum", "self_in"))
    out = np.full((b - a, 4), np.nan)
    dense_d, dense_s = st.setdefault("_dense", (np.zeros(st["n_bins"]), np.zeros(st["n_bins"])))
    for r in range(a, b):
        i = int(rows[r])
        if i < 0:
            continue
        idx, d, s = departures(st, i)
        dense_d[idx], dense_s[idx] = d, s
        dd = ss = 0.0
        for j in nbs[r]:
            if j < 0:
                continue
            jdx, dj, sj = departures(st, int(j))
            dd += float(dense_d[jdx] @ dj)
            ss += float(dense_s[jdx] @ sj)
        dense_d[idx], dense_s[idx] = 0.0, 0.0
        g = int(strata[r])
        td, ts = st["totals"][g, 0], st["totals"][g, 1]
        dd_r, ss_r = float(td[idx] @ d), float(ts[idx] @ s)
        others = st["counts"][g]
        if self_in[r]:                                  # the cell is in its stratum's totals: not its own neighbour
            dd_r -= float(d @ d)
            ss_r -= float(s @ s)
            others -= 1
        if others < 1:
            continue
        out[r - a] = dd, ss, dd_r / others, ss_r / others
    return out


def sums(half: Half, strata: list[tuple[NDArray, NDArray, NDArray, NDArray]], workers: int, folder: Path,
         log=print) -> list[NDArray[np.float64]]:
    """Per stratum (pool rows, judged rows, their neighbours as table rows (-1: none), self_in): per judged cell
    (dd_N, ss_N: sums over its neighbours; dd_R, ss_R: means over the stratum's other pool cells) on this half (module
    docstring), NaN for a cell the twin run did not score. Neighbours
    and pool cells the twin run did not score count for nothing."""
    st = half.state()
    t0 = time.time()
    folder.mkdir(parents=True, exist_ok=True)
    totals = np.lib.format.open_memmap(folder / "totals.npy", "w+", np.float64, (len(strata), 2, st["n_bins"]))
    counts = np.zeros(len(strata), np.int64)            # each stratum's pool cells in the totals
    with W.Workers(half.s.run.workers, st) as pool:
        for g, (prow, _, _, _) in enumerate(strata):
            rows = half.run_row[prow]
            rows = rows[rows >= 0]
            counts[g] = len(rows)
            parts = pool.map(_totals, [(rows[a:a + ROWS_PER_TASK],) for a in range(0, len(rows), ROWS_PER_TASK)])
            totals[g, 0] = np.sum([p[0] for p in parts], 0) if parts else 0.0
            totals[g, 1] = np.sum([p[1] for p in parts], 0) if parts else 0.0
    totals.flush()
    log(f"  shared departures: {half.s.run.name}: totals of {len(strata)} strata ({time.time() - t0:.0f} s)")
    st = {**st, "totals": W.OnDisk(str(folder / "totals.npy")).open(),
          "query": [half.run_row[q] for _, q, _, _ in strata],
          "neighbours": [np.where(nb >= 0, half.run_row[np.maximum(nb, 0)], -1) for _, _, nb, _ in strata],
          "stratum": [np.full(len(q), g) for g, (_, q, _, _) in enumerate(strata)],
          "self_in": [si for _, _, _, si in strata], "counts": counts}
    out = []
    with W.Workers(half.s.run.workers, st) as pool:
        for g, (_, q, _, _) in enumerate(strata):
            parts = pool.map(_neighbour_sums, [(g, a, min(a + CELLS_PER_TASK, len(q)))
                                               for a in range(0, len(q), CELLS_PER_TASK)])
            out.append(np.concatenate(parts) if parts else np.zeros((0, 4)))
    log(f"  shared departures: {half.s.run.name}: {sum(len(q) for _, q, _, _ in strata):,} cells "
        f"({time.time() - t0:.0f} s)")
    (folder / "totals.npy").unlink()
    return out


@dataclass
class Departures:
    """A partition's two twin runs' departures, on the judging table's rows (the metric engine reads it through
    sums: metrics.departure_values). folder: where the strata's totals are written while they are summed."""
    halves: tuple[Half, Half]
    folder: Path

    @classmethod
    def of(cls, twins: tuple[Settings, Settings], names: NDArray, folder: Path, log=print) -> "Departures":
        return cls((Half.of(twins[0], names, log), Half.of(twins[1], names, log)), folder)

    def sums(self, h: int, strata: list, log=print) -> list[NDArray[np.float64]]:
        """sums() on half h (0: the twin run on half 1, 1: on half 2)."""
        return sums(self.halves[h], strata, self.halves[h].s.run.workers, self.folder / f"half{h + 1}", log)
