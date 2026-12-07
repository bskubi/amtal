"""The metric engine: every neighbour metric is one computation.

For each judged cell: its k nearest pool cells inside its stratum. Observed = the mean of a relation between the cell
and those neighbours; expected = the mean of the same relation between the cell and every other pool cell of the
stratum (what random neighbours would give). The metric's value is sum(observed) / sum(expected) over the judged
cells, and its target says what a good embedding gives (equal: about 1; above; below).

Pool cells are the cells that can be neighbours ([benchmark] pool, default train and test); judged cells are those a
value is computed for ([benchmark] evaluate, default test). Cells whose expected value is 0 (e.g. a unit with one
plate, a condition with one unit) carry no information and are left out; so are cells missing any column the metric
uses.

How a metric is declared (its relation, stratum, target, ...) and the built-in metrics: declare.py. The rows a
metric gives: report.py. Here: cell_values, the per-cell observed and expected values of one metric; and judge, every
metric on one run. A metric whose inputs the run lacks is "not available" (an empty value, never 0); a metric that
fails is recorded as failed and the others go on.
"""
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import polars as pl
from numpy.typing import NDArray
from sklearn.neighbors import NearestNeighbors

from template_mc.judge import report
from template_mc.judge.declare import Relation, parse_relation


# ---- one metric on one embedding ------------------------------------------------------------------------------------
def _binned(spec: str) -> pl.Expr:
    """A stratum column: the column itself, or for "col/width" floor(col / width) as an integer column named spec.
    A missing, NaN or infinite value has no bin (null), so cell_values leaves that row out, as it does a row with any
    missing column."""
    if "/" in spec:
        col, width = spec.split("/", 1)
        return (pl.col(col).cast(pl.Float64) / float(width)).floor().cast(pl.Int64, strict=False).alias(spec)
    return pl.col(spec)


def _key(t: pl.DataFrame, columns: list[str]) -> NDArray[np.int64]:
    """One integer per row for its combination of the columns' values (all rows 0 for no columns)."""
    if not columns:
        return np.zeros(t.height, np.int64)
    return t.select(pl.struct([pl.col(c).cast(pl.String) for c in columns]).rank("dense")).to_series().to_numpy() \
        .astype(np.int64)


def _stratum_k(k: int, pool_rows: int) -> int:
    """The neighbours each judged cell of a stratum gets: k, or fewer in a small stratum, where a cell gets every
    other pool cell (pool_rows - 1). A judged cell that is not itself a pool cell then has one candidate more than
    it is given; that is still unbiased, because its expected value is taken over all its candidates."""
    return min(k, pool_rows - 1)


def _nearest(x: NDArray, prow: NDArray, qrow: NDArray, k: int) -> NDArray[np.int64]:
    """Each query row's k nearest pool rows of the stratum (prow) in the coordinates x (exact, Euclidean), itself
    excluded, as indices into the table."""
    # k + 1 neighbours, so that k remain once the query row itself (when it is a pool row) is dropped
    nn = NearestNeighbors(n_neighbors=k + 1).fit(x[prow])
    idx = prow[nn.kneighbors(x[qrow], return_distance=False)]
    out = np.empty((len(qrow), k), np.int64)
    for r in range(len(qrow)):
        out[r] = idx[r][idx[r] != qrow[r]][:k]
    return out


def _related_pool_rows(t: pl.DataFrame, rel: Relation, stratum_rows: NDArray, pool: NDArray[np.bool_],
                       queries: NDArray, self_in: NDArray) -> NDArray[np.float64]:
    """For each query row: how many OTHER pool rows of the stratum (stratum_rows) are related to it. A relation
    "same S and differ D" counts by inclusion-exclusion over the differ columns:
    prod_{same} 1[equal] x prod_{d in D} (1 - 1[equal in d]) = sum over subsets T of D of (-1)^|T| 1[equal in S and T],
    so only counts of rows equal in a set of columns are needed. self_in: 1 where the query row is itself a pool row
    (it is not its own neighbour)."""
    sub = t[stratum_rows]
    pool_sub = pool[stratum_rows]
    pos = {r: i for i, r in enumerate(stratum_rows)}
    q = np.array([pos[r] for r in queries])
    total = np.zeros(len(queries))
    for size in range(len(rel.differ) + 1):
        for T in combinations(rel.differ, size):
            cols = [*rel.same, *T]
            if cols:
                key = _key(sub, cols)
                counts = np.bincount(key[pool_sub], minlength=int(key.max()) + 1)
                n = counts[key[q]].astype(np.float64) - self_in
            else:
                n = np.full(len(queries), pool_sub.sum(), np.float64) - self_in
            total += (-1) ** size * n
    return total


def _indicator(t: pl.DataFrame, rel: Relation, keys: dict, pool: NDArray[np.bool_], here: NDArray[np.bool_],
               qrow: NDArray, nb: NDArray, self_in: NDArray, others: NDArray) -> tuple[NDArray, NDArray]:
    """same/differ/partner: (observed = the share of the cell's neighbours related to it, expected = the share of the
    stratum's other pool cells related to it)."""
    related = np.ones(nb.shape, bool)
    for cols, want in ((rel.same, True), (rel.differ, False)):
        for c in cols:
            v = keys[c]
            related &= (v[nb] == v[qrow][:, None]) == want
    observed = related.mean(1)
    expected = _related_pool_rows(t, rel, np.flatnonzero(here), pool, qrow, self_in) / others
    return observed, expected


def _close(values: NDArray, prow: NDArray, qrow: NDArray, nb: NDArray, others: NDArray) -> tuple[NDArray, NDArray]:
    """close: (observed = the mean |x_i - x_j| over the cell's neighbours j, expected = the mean over the stratum's
    other pool cells). The expected sum over all pool cells j is computed in closed form from the sorted values: with
    i of them below x_i, sum_j |x_i - x_j| = x_i * i - (sum below) + (sum above) - x_i * (rest); the cell itself adds
    0."""
    v = np.sort(values[prow])
    csum = np.r_[0, np.cumsum(v)]
    xi = values[qrow]
    below = np.searchsorted(v, xi)
    total = xi * below - csum[below] + (csum[-1] - csum[below]) - xi * (len(v) - below)
    return np.abs(values[nb] - xi[:, None]).mean(1), total / others


def _overlap(second: NDArray, prow: NDArray, qrow: NDArray, nb: NDArray, k: int,
             others: NDArray) -> tuple[NDArray, NDArray]:
    """twin, region: the overlap of the cell's k neighbours in the two embeddings: observed = |neighbours in one ∩
    neighbours in the other| / k, expected = k / (other pool cells of the stratum), the chance that a random cell is
    among them."""
    nb2 = _nearest(second, prow, qrow, k)
    observed = np.array([len(np.intersect1d(a, b)) for a, b in zip(nb, nb2)]) / k
    return observed, k / others


def cell_values(decl: dict, table: pl.DataFrame, x: NDArray | None, pool: NDArray[np.bool_],
                judged: NDArray[np.bool_], k_default: int, twin: tuple[NDArray, NDArray] | None = None
                ) -> tuple[NDArray, NDArray, pl.DataFrame]:
    """One metric on one embedding, per cell: (observed, expected, the table with the binned stratum columns). Both
    arrays have one value per table row, NaN where the row has none (not judged, missing a column, no coordinates).
    table: the cells (rows aligned with x, pool and judged). x: the embedding's coordinates. twin: for twin and
    region relations, the two embeddings on the same rows (x is then not used)."""
    rel = parse_relation(decl["relation"])
    k = decl["k"] or k_default
    t = table.with_columns([_binned(w) for w in decl["within"]]) if decl["within"] else table
    keep = np.ones(t.height, bool)                # rows with every column the metric uses
    for c in [*decl["within"], *rel.columns()]:  # (by columns pick judged cells only: rows, _by_values)
        keep &= t[c].is_not_null().to_numpy()
        if t[c].dtype.is_float():
            keep &= np.isfinite(t[c].fill_null(np.nan).to_numpy())
    if rel.kind in ("twin", "region"):
        assert twin is not None, f"metric {decl['name']!r}: no second embedding for {rel.column!r}"
        first, second = twin
    else:
        first, second = x, None
    assert first is not None, f"metric {decl['name']!r}: no embedding to find neighbours in"
    for space in (first, second):                 # rows without coordinates are in no stratum
        if space is not None:
            keep &= np.isfinite(space).all(1)
    strata = _key(t, decl["within"])
    observed = np.full(t.height, np.nan)
    expected = np.full(t.height, np.nan)
    values = None
    if rel.kind == "close":
        values = t[rel.column].cast(pl.Float64).to_numpy()
        values = np.log10(np.maximum(values, 1e-300)) if rel.log10 else values
    keys = {c: _key(t, [c]) for c in (*rel.same, *rel.differ)}
    for g in np.unique(strata[keep]):
        here = keep & (strata == g)
        prow, qrow = np.flatnonzero(here & pool), np.flatnonzero(here & judged)
        kk = _stratum_k(k, len(prow))
        if kk < 1 or not len(qrow):
            continue
        nb = _nearest(first, prow, qrow, kk)
        self_in = pool[qrow].astype(np.float64)
        others = len(prow) - self_in              # the stratum's pool rows other than the cell itself
        if rel.kind == "indicator":
            o, e = _indicator(t, rel, keys, pool, here, qrow, nb, self_in, others)
        elif rel.kind == "close":
            assert values is not None, "close: the column's values are read above"
            o, e = _close(values, prow, qrow, nb, others)
        else:
            assert second is not None, f"{rel.kind}: the second embedding is checked above"
            o, e = _overlap(second, prow, qrow, nb, kk, others)
        observed[qrow], expected[qrow] = o, e
    return observed, expected, t


def departure_values(decl: dict, table: pl.DataFrame, twin: tuple[NDArray, NDArray], departures, pool: NDArray[np.bool_],
                     judged: NDArray[np.bool_], k_default: int, log=print) -> tuple[NDArray, pl.DataFrame]:
    """A departures:P metric's per-cell sums (departures.py): (cells x (dd_N, ss_N, dd_R, ss_R), the table with the
    stratum columns), NaN rows for cells without a value. twin: the embeddings from half 1 and half 2; departures:
    departures.Departures of the two twin runs. Neighbours come from one half's embedding and departures from the other
    half, both ways round, the two directions' sums added. dd_N, ss_N are sums over the cell's neighbours; dd_R, ss_R
    means over the other pool cells of its stratum."""
    k = decl["k"] or k_default
    t = table.with_columns([_binned(w) for w in decl["within"]]) if decl["within"] else table
    keep = np.ones(t.height, bool)
    for c in decl["within"]:
        keep &= t[c].is_not_null().to_numpy()
    for space in twin:
        keep &= np.isfinite(space).all(1)
    strata_key = _key(t, decl["within"])
    groups = []                                   # per stratum: pool rows, judged rows, k
    for g in np.unique(strata_key[keep]):
        here = keep & (strata_key == g)
        prow, qrow = np.flatnonzero(here & pool), np.flatnonzero(here & judged)
        kk = _stratum_k(k, len(prow))
        if kk >= 1 and len(qrow):
            groups.append((prow, qrow, kk))
    total = np.zeros((t.height, 4))
    seen = np.zeros(t.height, bool)
    for space_half, dep_half in ((0, 1), (1, 0)):  # neighbours from one half's embedding, departures from the other
        strata = [(prow, qrow, _nearest(twin[space_half], prow, qrow, kk), pool[qrow]) for prow, qrow, kk in groups]
        for (_, qrow, _), got in zip(groups, departures.sums(dep_half, strata, log)):
            ok = np.isfinite(got).all(1)
            total[qrow[ok]] += got[ok]
            seen[qrow[ok]] = True
    total[~seen] = np.nan
    return total, t


def spread_rows(decl: dict, t: pl.DataFrame, x: NDArray, pool: NDArray[np.bool_], judged: NDArray[np.bool_]
                ) -> list[dict]:
    """A spread:c=v metric's rows (module docstring): the judged cells' spread along each axis against that of the
    pool cells with c = v, overall and for each value of each by column (the reference cells then share that value
    too). value = exp(sum_r w_r |log(sd_judged,r / sd_ref,r)| / sum_r w_r), w_r = sd_ref,r^2: axes with little
    spread among the reference cells count little; n = judged cells."""
    rel = parse_relation(decl["relation"])
    reference = pool & (t[rel.column].cast(pl.String).to_numpy() == rel.value)
    finite = np.isfinite(x).all(1)
    out = []
    for by, v, on in report.subsets(decl, t, judged & finite):
        a, r = judged & on & finite, reference & on & finite
        value, note = None, f"target {decl['target']}"
        if a.sum() >= 2 and r.sum() >= 2:
            sd_a, sd_r = x[a].std(0, ddof=1), x[r].std(0, ddof=1)
            use = (sd_a > 0) & (sd_r > 0)
            if use.any():
                w = sd_r[use] ** 2
                value = float(np.exp((w * np.abs(np.log(sd_a[use] / sd_r[use]))).sum() / w.sum()))
        else:
            note += f"; fewer than 2 judged or {rel.column} = {rel.value} cells"
        out.append(report.row(decl, by, v, report.VALUE, value, int(a.sum()), note))
    return out


def usable(judged: NDArray[np.bool_], observed: NDArray, expected: NDArray) -> NDArray[np.bool_]:
    """The judged rows with a value: finite observed and expected, expected above 0."""
    with np.errstate(invalid="ignore"):
        return judged & np.isfinite(observed) & np.isfinite(expected) & (expected > 0)


def evaluate(decl: dict, table: pl.DataFrame, x: NDArray | None, pool: NDArray[np.bool_], judged: NDArray[np.bool_],
             k_default: int, twin: tuple[NDArray, NDArray] | None = None) -> list[dict]:
    """One metric's rows for one embedding on its own (cell_values, then rows over the judged cells with a value)."""
    observed, expected, t = cell_values(decl, table, x, pool, judged, k_default, twin)
    return report.ratio_rows(decl, t, observed, expected, usable(judged, observed, expected))


# ---- every metric on one run -----------------------------------------------------------------------------------------
@dataclass
class Spaces:
    """A run's embeddings on the rows of the judged tables. embedding: on the cells table's rows; twins {partition:
    (from half 1, from half 2)} and regions {region file: coordinates} on the same rows; split: on the half-cells
    table's rows. Missing entries make their metrics "not available"."""
    embedding: NDArray
    twins: dict[str, tuple[NDArray, NDArray]] = field(default_factory=dict)
    regions: dict[str, NDArray] = field(default_factory=dict)
    split: NDArray | None = None
    departures: dict = field(default_factory=dict)   # {partition: departures.Departures}: the run's twins


def _inputs(decl: dict, rel: Relation, sp: Spaces, table: pl.DataFrame, pool, judged, half: pl.DataFrame | None
            ) -> tuple | str:
    """What one metric needs: (table, x, twin, pool, judged) as cell_values takes them, or the reason it is not
    available."""
    if decl["table"] == "half_cells":
        if sp.split is None or half is None:
            return "no half-cells in the run"
        on = np.ones(half.height, bool)
        return half, sp.split, None, on, on
    if rel.kind in ("twin", "departures") and rel.column not in sp.twins:
        return f"no embeddings from the halves of partition {rel.column}"
    if rel.kind == "departures" and rel.column not in sp.departures:
        return f"no departures of the run's twins on partition {rel.column}"
    if rel.kind == "region" and rel.column not in sp.regions:
        return f"no embedding from region file {rel.column}"
    if rel.kind in ("twin", "departures"):
        return table, None, sp.twins[rel.column], pool, judged
    if rel.kind == "region":
        return table, None, (sp.embedding, sp.regions[rel.column]), pool, judged
    return table, sp.embedding, None, pool, judged


def judge(decls: list[dict], table: pl.DataFrame, pool: NDArray[np.bool_], judged: NDArray[np.bool_],
          half: pl.DataFrame | None, sp: Spaces, k: int, log=print) -> pl.DataFrame:
    """Every metric on one run's embeddings (sp), as one table (report.COLUMNS). table: the cells judged, with pool
    and judged; half: the half-cells table, or None. A metric the run lacks the inputs for is "not available" (an
    empty value, never 0); a metric that fails is recorded as failed and the others go on."""
    out = []
    for d in decls:
        rel = parse_relation(d["relation"])
        try:
            got = _inputs(d, rel, sp, table, pool, judged, half)
            if isinstance(got, str):
                made = report.unavailable(d, f"not available: {got}")
            else:
                t, x, twin, p, j = got
                if rel.kind == "spread":
                    made = spread_rows(d, t, x, p, j)
                elif rel.kind == "departures":
                    sums, tb = departure_values(d, t, twin, sp.departures[rel.column], p, j, k, log)
                    made = report.departure_rows(d, tb, sums, j & np.isfinite(sums).all(1))
                else:
                    o, e, tb = cell_values(d, t, x, p, j, k, twin)
                    made = report.ratio_rows(d, tb, o, e, usable(j, o, e))
        except Exception as e:                                  # one metric failing does not stop the others
            log(f"metric {d['name']!r} failed: {e!r}")
            made = report.unavailable(d, f"failed: {e!r}")
        out += [{**r, "category": d["category"]} for r in made]
    return pl.DataFrame(out, schema=report.SCHEMA).select(report.COLUMNS)
