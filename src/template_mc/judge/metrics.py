"""The metric engine: every neighbour metric is one computation, declared in the settings.

For each judged cell: its k nearest pool cells inside its stratum. Observed = the mean of a relation between the cell
and those neighbours; expected = the mean of the same relation between the cell and every other pool cell of the
stratum (what random neighbours would give). The metric's value is sum(observed) / sum(expected) over the judged
cells, and its target says what a good embedding gives:
  equal   about 1: the embedding ignores what the relation measures (technical factors, nuisance values)
  above   above 1: neighbours share it (biology, reproducibility)
  below   below 1
Pool cells are the cells that can be neighbours ([benchmark] pool, default train and test); judged cells are those a
value is computed for ([benchmark] evaluate, default test). Cells whose expected value is 0 (e.g. a unit with one
plate, a condition with one unit) carry no information and are left out; so are cells missing any column the metric
uses.

A metric ([[benchmark.metric]] in the settings):
  name      the metric's name in the tables
  category  required: technical, biological, reproducibility, or a name of your own (the summaries count better and
            worse metrics per category: benchmark.py)
  group     the benchmark column of its rows (default "declared")
  within    the stratum, a list: columns of the cells table (cells.tsv) whose values a cell's neighbours must share,
            e.g. ["organoid", "cluster"]; "col/width" bins a number (floor(col / width)), e.g. "level/0.05", and a
            cell whose value is missing, NaN or infinite is in no bin (left out); default none
  relation  what is counted for a cell i and a neighbour j:
              same:c / differ:c        the cells' values of column c are equal / differ
              A & B & ...              all of these (same and differ only; e.g. "differ:organoid & same:prep")
              close:c, close:log10:c   |c_i - c_j| (a number; target equal: below 1 means the embedding tracks c)
              partner:c                the other half-cell of the same parent (table "half_cells"; same as same:c)
              twin:P                   the overlap of two neighbour sets: the cell's neighbours are found in the
                                       embedding made from half 1 of genome partition P and looked up among its
                                       neighbours in the embedding made from half 2 (the full embedding is not used)
              departures:P             shared departures (departures.py): the cell's neighbours are found in the
                                       embedding made from one half of genome partition P, and the cell's
                                       methylation departures on the other half are compared with theirs (rho = sum
                                       over shared bins of D_i D_j over the sum of S_i S_j); both directions. Not a
                                       ratio of sums: value exp(rho_N - rho_R), the excess over random cells of the
                                       stratum (departure_rows). Label-free biology on genome the embedding never saw
              spread:c=v               not a neighbour metric: the judged cells' spread along each embedding axis
                                       against that of the pool cells with c = v (e.g. "spread:split=train"):
                                       exp of the variance-weighted mean of |log(sd_judged / sd_v)| over the axes,
                                       1 when judged cells sit like those cells (target equal). within must be empty
              region:R                 the same, the cell's neighbours found in the full embedding and looked up
                                       among its neighbours when every cell is placed by the regions of BED file R
                                       alone (for a template-mc run, its exact part of the position: attribute.py);
                                       R one of [benchmark] regions_should, regions_shouldnt, regions (by file name)
  target    equal, above or below
  by        optional list of columns: the metric also for each of their values, over the judged cells having it
  table     "cells" (default: the run's cells.tsv, with the deviation columns when [benchmark] deviations is set:
            dev.<file>.<label>, nbin.<file>.<label> = floor(log2 of the cell's calls under the label),
            top_hypo.<file>, top_hyper.<file>; deviations.py) or "half_cells" (split cells: each parent cell's two
            halves, judged and compared among half-cells only, like with like)
  k         neighbours, a positive integer (default [benchmark] neighbours). A stratum with k or fewer other pool
            cells gives each judged cell all of them as neighbours (_stratum_k)
The rows: value = the ratio, n = judged cells counted, note = target and why a value is missing; and a second row
"<name>: observed" (the mean observed value itself: e.g. the share of neighbours at another plate).

Neighbour lists. Another method can be given as each cell's neighbours rather than coordinates (judging.py): the
neighbours used are its listed neighbours that are pool cells of the stratum, in order. A cell with fewer than
min(MIN_LISTED, k) such neighbours has no value in that metric.

Several embeddings judged together (judge): each metric is computed for every embedding on the same table, and a
judged cell is counted only when every embedding that has the metric gives it a value. So within one metric, every
embedding is judged on exactly the same cells (the n column is the same for all of them).

Built-in metrics are made from the [benchmark] roles (builtin()), unless builtin_metrics = false; declared metrics
are added. See README "Benchmarks".
"""
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import polars as pl
from numpy.typing import NDArray
from sklearn.neighbors import NearestNeighbors

TARGETS = ("equal", "above", "below")
KEYS = {"name", "group", "category", "within", "relation", "target", "by", "table", "k"}
# The built-in groups' categories (README "Metric categories"). The group "sensitivity" is not here: its category
# depends on the file (biological for regions_should, technical for regions_shouldnt) and is set in builtin().
# [benchmark] categories re-files a group.
CATEGORIES = {"within_unit_mixing": "technical", "replicate_units": "technical", "nuisance": "technical",
              "condition_structure": "biological", "labels": "biological", "deviations": "biological",
              "held_out_genome": "reproducibility", "split_cells": "reproducibility",
              "shared_departures": "biological", "generalization": "reproducibility"}


@dataclass(frozen=True)
class Relation:
    """A metric's relation, parsed (module docstring)."""
    kind: str                                   # "indicator" (same/differ/partner), "close", "twin", "region",
    #                                             "departures" or "spread"
    same: tuple[str, ...] = ()                  # indicator: columns that must be equal
    differ: tuple[str, ...] = ()                # indicator: columns that must differ
    column: str = ""                            # close, spread: the column; twin, departures: the partition;
    #                                             region: the region file
    log10: bool = False                         # close: compare log10 of the column
    value: str = ""                             # spread: the value of column that names the reference cells

    def columns(self) -> list[str]:
        """The cells-table columns the relation reads."""
        return [*self.same, *self.differ, *([self.column] if self.kind in ("close", "spread") else [])]


def parse_relation(text: str) -> Relation:
    """A relation written as in the module docstring ("same:a & differ:b", "close:log10:calls", "twin:halves"),
    parsed; stops with a message for any other form."""
    parts = [p.strip() for p in text.split("&")]
    if len(parts) == 1 and parts[0].startswith("close:"):
        rest = parts[0].removeprefix("close:")
        if rest.startswith("log10:"):
            return Relation("close", column=rest.removeprefix("log10:"), log10=True)
        return Relation("close", column=rest)
    if len(parts) == 1 and parts[0].startswith("twin:"):
        return Relation("twin", column=parts[0].removeprefix("twin:"))
    if len(parts) == 1 and parts[0].startswith("region:"):
        return Relation("region", column=parts[0].removeprefix("region:"))
    if len(parts) == 1 and parts[0].startswith("departures:"):
        return Relation("departures", column=parts[0].removeprefix("departures:"))
    if len(parts) == 1 and parts[0].startswith("spread:"):
        col, eq, val = parts[0].removeprefix("spread:").partition("=")
        assert eq and col and val, f"metric relation {text!r}: spread:<column>=<value>, e.g. spread:split=train"
        return Relation("spread", column=col.strip(), value=val.strip())
    same, differ = [], []
    for p in parts:
        m = re.fullmatch(r"(same|differ|partner):(.+)", p)
        assert m, f"metric relation {text!r}: each part is same:<column>, differ:<column> or partner:<column> " \
                  "(close:, twin:, region:, departures: and spread: stand alone)"
        (differ if m.group(1) == "differ" else same).append(m.group(2).strip())
    return Relation("indicator", tuple(same), tuple(differ))


def check(decl: dict) -> dict:
    """A declared metric, checked and filled with defaults (module docstring). Each key must have its type: within
    and by lists of column names (a single text would be read as its letters), name, relation, category, group,
    target and table texts, k a positive integer."""
    unknown = set(decl) - KEYS
    assert not unknown, f"[[benchmark.metric]] {decl.get('name')!r}: unknown keys {sorted(unknown)}"
    assert "name" in decl and "relation" in decl and "target" in decl, \
        f"[[benchmark.metric]]: name, relation and target are required ({decl})"
    where = f"[[benchmark.metric]] {decl['name']!r}"
    for key in ("name", "relation", "target", "category", "group", "table"):
        assert key not in decl or isinstance(decl[key], str), f"{where}: {key} is a text, not {decl[key]!r}"
    assert decl.get("category"), (f"{where}: a category is required (technical, biological, reproducibility, or a "
                                  "name of your own)")
    assert decl["target"] in TARGETS, f"{where}: target one of {TARGETS}"
    rel = parse_relation(decl["relation"])
    assert rel.kind != "spread" or not decl.get("within"), f"{where}: a spread metric has no within"
    out = {"group": "declared", "within": [], "by": [], "table": "cells", "k": None, **decl}
    for key in ("within", "by"):
        assert isinstance(out[key], (list, tuple)) and all(isinstance(c, str) for c in out[key]), \
            f"{where}: {key} is a list of column names, e.g. [{out[key]!r}], not {out[key]!r}"
        out[key] = list(out[key])
    k = out["k"]
    assert k is None or (isinstance(k, int) and not isinstance(k, bool) and k > 0), \
        f"{where}: k is a positive integer, not {k!r}"
    assert out["table"] in ("cells", "half_cells"), f"{where}: table cells or half_cells"
    return out


# ---- the built-in metrics, from the design roles ---------------------------------------------------------------------
SHUFFLED = "__shuffled"           # a deviations file's shuffled copies are named <file>__shuffled<k> (deviations.py)


def shuffled_name(file: str, k: int) -> str:
    """The name of file's k-th shuffled copy (deviations.py, Shuffled labels)."""
    return f"{file}{SHUFFLED}{k}"


def _deviation_metrics(f: str, labels: Sequence[str], depth_of_all: str) -> list[dict]:
    """File f's deviation metrics: per label, how much neighbours' deviations differ, over random cells, among cells
    at a similar depth under it; per file, how often neighbours share the top hypo and top hyper label, among cells
    at a similar depth under depth_of_all (the file's "all"; a shuffled copy uses its file's)."""
    out = [{"group": "deviations", "name": f"{f} {lab}: deviation difference ratio", "within": [f"nbin.{f}.{lab}"],
            "relation": f"close:dev.{f}.{lab}", "target": "below"} for lab in labels]
    out += [{"group": "deviations", "name": f"{f}: same top {kind} label ratio", "within": [f"nbin.{depth_of_all}.all"],
             "relation": f"same:top_{kind}.{f}", "target": "above"} for kind in ("hypo", "hyper")]
    return out


def builtin(b, partitions: Sequence[str], split_blocks: Sequence[str], should: Sequence[str] = (),
            shouldnt: Sequence[str] = (), deviations: dict[str, list[str]] | None = None,
            shuffles: int = 0, split: str | None = None) -> list[dict]:
    """The metrics made from the [benchmark] roles (b: settings.Benchmark): the integration, biology, reproducibility,
    nuisance, split-cell, shared-departure, spread and deviation metrics (README "Benchmarks"). deviations: {file
    name: its labels} (deviations.declared_labels); shuffles: the shuffled copies of each ([benchmark]
    deviation_shuffles), whose metrics are made too and compared with the file's by shuffle_contrasts; split: the
    split column ([design] split), for the spread of judged cells against train cells. Every metric on the cells
    table is also given for each value of [benchmark] by (e.g. a period column: early and late cells)."""
    out = []
    unit, state = b.unit, (b.labels[0] if b.labels else "cluster")
    if unit:
        for f in b.within_unit:            # within_unit_mixing
            out.append({"group": "within_unit_mixing", "name": f"{f}: mixing ratio", "within": [unit],
                        "relation": f"differ:{f}", "target": "equal"})
        for within, suffix in ((list(b.condition), ""), (list(b.condition) + [state], f" within state ({state})")):
            out.append({"group": "replicate_units", "name": f"other units, all: ratio{suffix}", "within": within,
                        "relation": f"differ:{unit}", "target": "equal"})
            for f in b.between_unit:
                out.append({"group": "replicate_units", "name": f"other units, same {f}: ratio{suffix}",
                            "within": within, "relation": f"differ:{unit} & same:{f}", "target": "equal"})
                out.append({"group": "replicate_units", "name": f"other units, other {f}: ratio{suffix}",
                            "within": within, "relation": f"differ:{unit} & differ:{f}", "target": "equal"})
    if b.condition:                        # condition_structure
        out.append({"group": "condition_structure", "name": "same all condition columns ratio",
                    "relation": " & ".join(f"same:{c}" for c in b.condition), "target": "above"})
        if len(b.condition) > 1:
            for c in b.condition:
                out.append({"group": "condition_structure", "name": f"same {c} ratio", "relation": f"same:{c}",
                            "target": "above"})
    for col in b.labels:                   # labels
        out.append({"group": "labels", "name": f"{col}: same label ratio", "relation": f"same:{col}",
                    "target": "above"})
    for cov in b.covariates:               # nuisance: neighbours as alike in the covariate as random cells
        rel = f"close:log10:{cov}" if cov == "calls" else f"close:{cov}"
        for within, label in (([unit] if unit else [], "within unit"),
                              (([unit] if unit else []) + [state], f"within unit and state ({state})")):
            out.append({"group": "nuisance", "name": f"{cov}: neighbour difference ratio, {label}", "within": within,
                        "relation": rel, "target": "equal"})
    for p in partitions:                   # shared departures: neighbours from one half, departures on the other
        out.append({"group": "shared_departures", "name": f"{p}: shared departures excess, {'within unit' if unit else 'all pool cells'}",
                    "within": [unit] if unit else [], "relation": f"departures:{p}", "target": "above"})
    if split:                              # generalization: judged cells spread like train cells
        out.append({"group": "generalization", "name": "spread against train cells ratio",
                    "relation": f"spread:{split}=train", "target": "equal"})
    for p in partitions:                   # held_out_genome
        out.append({"group": "held_out_genome", "name": f"{p}: twin neighbour overlap ratio, all pool cells",
                    "relation": f"twin:{p}", "target": "above"})
        if unit:
            out.append({"group": "held_out_genome", "name": f"{p}: twin neighbour overlap ratio, within unit",
                        "within": [unit], "relation": f"twin:{p}", "target": "above"})
    region_strata = [([], "all pool cells")] + ([([unit], "within unit")] if unit else [])
    for names, target, kind in ((should, "above", "should"), (shouldnt, "equal", "shouldnt")):   # sensitivity
        for r in names:
            for within, label in region_strata:
                out.append({"group": "sensitivity", "name": f"{kind} {r}: neighbour recovery ratio, {label}",
                            "within": within, "relation": f"region:{r}", "target": target,
                            "category": "biological" if kind == "should" else "technical"})
    if split_blocks:                       # split cells: halves of one cell among half-cells
        u = [unit] if unit else []
        for within, label in ((["block"], "all"), (["block", *u, "cluster"], "unit, cluster"),
                              (["block", *u, "cluster", "parent_level/0.05"], "unit, cluster, level")):
            out.append({"group": "split_cells", "name": f"partner ratio, {label}", "within": within,
                        "relation": "partner:parent", "target": "above", "table": "half_cells", "by": ["block"]})
    for f, labels in (deviations or {}).items():   # deviations (deviations.py), and their shuffled copies
        out += _deviation_metrics(f, labels, f)
        for k in range(1, shuffles + 1):
            out += _deviation_metrics(shuffled_name(f, k), labels, f)
    for d in out:
        d.setdefault("category", CATEGORIES.get(d["group"]))
        if d.get("table", "cells") == "cells":          # [benchmark] by: each metric also per value of these columns
            d["by"] = [*d.get("by", []), *[c for c in getattr(b, "by", ()) if c not in d.get("by", [])]]
    return [check(d) for d in out]


def shuffle_contrasts(rows: pl.DataFrame, deviations: dict[str, list[str]], shuffles: int) -> pl.DataFrame:
    """The deviation metrics read against shuffled labels (deviations.py, Shuffled labels), per run (rows: judge's
    table). For each metric of a file F with a value under at least one shuffled copy:
      "<metric> over shuffled"  F's ratio divided by the geometric mean of its copies' ratios, with F's target
                                (below for a label's deviation difference: neighbours share the departure under the
                                real label more than under labels of the same size made of other regions of F; above
                                for the same top label). n is F's.
    and per file "F: median label deviation difference over shuffled", exp of the median over F's labels of the log of
    their ratios over shuffled (target below): one number for the file.
    The plain and shuffled rows stay, without a target: context, not scored (benchmark.category_table and the atlas
    score only rows with a target). With no shuffles the rows are returned unchanged."""
    if not shuffles or not deviations or rows.height == 0:
        return rows
    plain = {}                                  # plain metric name -> its shuffled copies' names
    for f, labels in deviations.items():
        for lab in labels:
            plain[f"{f} {lab}: deviation difference ratio"] = [
                f"{shuffled_name(f, k)} {lab}: deviation difference ratio" for k in range(1, shuffles + 1)]
        for kind in ("hypo", "hyper"):
            plain[f"{f}: same top {kind} label ratio"] = [
                f"{shuffled_name(f, k)}: same top {kind} label ratio" for k in range(1, shuffles + 1)]
    copies = {c for cs in plain.values() for c in cs}
    added = []
    for run in rows["run"].unique(maintain_order=True).to_list():
        here = rows.filter((pl.col("run") == run) & pl.col("target").is_not_null())
        value = {m: (v, n, t, c) for m, v, n, t, c in here.select("metric", "value", "n", "target", "category").iter_rows()}
        # "" and each " [column value]" of a by column ([benchmark] by): the contrasts are made for each
        suffixes = [""] + sorted({" [" + m.rsplit(" [", 1)[1] for m in value
                                  if m.endswith("]") and " [" in m and m.rsplit(" [", 1)[0] in plain})
        for sfx in suffixes:
            per_file: dict[str, list[float]] = {f: [] for f in deviations}
            for name, names in plain.items():
                if name + sfx not in value:
                    continue
                v, n, target, category = value[name + sfx]
                null = [value[c + sfx][0] for c in names
                        if c + sfx in value and value[c + sfx][0] is not None and value[c + sfx][0] > 0]
                ratio, note = None, f"target {target}; no value"
                if v is not None and v > 0 and null:
                    logs = np.log(null)
                    ratio = float(v / math.exp(logs.mean()))
                    note = (f"target {target}; {v:.4g} over the geometric mean of {len(null)} shuffled copies "
                            f"({math.exp(logs.mean()):.4g}; sd of their log "
                            f"{logs.std(ddof=1) if len(null) > 1 else 0:.3g})")
                added.append({"run": run, "benchmark": "deviations", "category": category,
                              "metric": f"{name} over shuffled{sfx}", "target": target, "value": ratio, "n": n,
                              "note": note})
                f = name.split(" ")[0].removesuffix(":")
                if ratio is not None and name.endswith("deviation difference ratio") and f in per_file:
                    per_file[f].append(math.log(ratio))
            for f, logs in per_file.items():
                category = next((c for m, (_, _, _, c) in value.items() if m.startswith(f"{f} ")), "biological")
                added.append({"run": run, "benchmark": "deviations", "category": category,
                              "metric": f"{f}: median label deviation difference over shuffled{sfx}",
                              "target": "below", "value": float(math.exp(np.median(logs))) if logs else None,
                              "n": len(logs),
                              "note": f"target below; median over {len(logs)} labels (n counts labels, not cells)"})
    base = pl.col("metric").str.replace(r" \[[^\]]*\]$", "")        # the name without a by suffix
    is_context = base.is_in(list(plain) + list(copies)) & pl.col("target").is_not_null()
    out = rows.with_columns(
        note=pl.when(is_context).then(pl.lit("context, not scored: read through its ratio over shuffled labels; ")
                                      + pl.col("note")).otherwise(pl.col("note")),
        target=pl.when(is_context).then(None).otherwise(pl.col("target")))
    return pl.concat([out, pl.DataFrame(added, schema=out.schema).select(out.columns)], how="vertical")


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


# A judged cell needs at least min(MIN_LISTED, k) neighbours in its stratum to have a value. Coordinates always give
# k neighbours; a neighbour list can give fewer (its listed neighbours that are pool cells of the stratum).
MIN_LISTED = 5


def _stratum_k(k: int, pool_rows: int) -> int:
    """The neighbours each judged cell of a stratum gets: k, or fewer in a small stratum, where a cell gets every
    other pool cell (pool_rows - 1). A judged cell that is not itself a pool cell then has one candidate more than
    it is given; that is still unbiased, because its expected value is taken over all its candidates."""
    return min(k, pool_rows - 1)


@dataclass(frozen=True)
class NeighbourList:
    """Another method's neighbours, given as lists rather than coordinates (judging.py): each row's neighbours,
    nearest first, as rows of the same table (compressed rows: row r's neighbours are idx[indptr[r]:indptr[r + 1]])."""
    indptr: NDArray[np.int64]
    idx: NDArray[np.int64]

    def depth(self) -> NDArray[np.int64]:
        """How many neighbours each row lists."""
        return np.diff(self.indptr)


type Space = NDArray | NeighbourList     # coordinates (one row per table row) or neighbour lists


def _nearest(space: Space, prow: NDArray, qrow: NDArray, k: int) -> NDArray[np.int64]:
    """Each query row's k nearest pool rows of the stratum (prow), itself excluded, as indices into the table; -1
    where a neighbour list has fewer listed neighbours there. Coordinates: searched (exact, Euclidean); a list: its
    listed neighbours that are in prow, in order."""
    if isinstance(space, NeighbourList):
        inside = np.zeros(len(space.indptr) - 1, bool)
        inside[prow] = True
        out = np.full((len(qrow), k), -1, np.int64)
        for r, q in enumerate(qrow):
            c = space.idx[space.indptr[q]:space.indptr[q + 1]]
            c = c[inside[c] & (c != q)][:k]
            out[r, :len(c)] = c
        return out
    # k + 1 neighbours, so that k remain once the query row itself (when it is a pool row) is dropped
    nn = NearestNeighbors(n_neighbors=k + 1).fit(space[prow])
    idx = prow[nn.kneighbors(space[qrow], return_distance=False)]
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
               qrow: NDArray, nb: NDArray, self_in: NDArray, others: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    """same/differ/partner: (observed = the share of the cell's neighbours related to it, expected = the share of the
    stratum's other pool cells related to it, neighbours used)."""
    valid = nb >= 0
    safe = np.where(valid, nb, 0)
    related = valid.copy()
    for cols, want in ((rel.same, True), (rel.differ, False)):
        for c in cols:
            v = keys[c]
            related &= (v[safe] == v[qrow][:, None]) == want
    listed = valid.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        observed = related.sum(1) / listed
    expected = _related_pool_rows(t, rel, np.flatnonzero(here), pool, qrow, self_in) / others
    return observed, expected, listed


def _close(values: NDArray, prow: NDArray, qrow: NDArray, nb: NDArray,
           others: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    """close: (observed = the mean |x_i - x_j| over the cell's neighbours j, expected = the mean over the stratum's
    other pool cells, neighbours used). The expected sum over all pool cells j is computed in closed form from the
    sorted values: with i of them below x_i, sum_j |x_i - x_j| = x_i * i - (sum below) + (sum above) - x_i * (rest);
    the cell itself adds 0."""
    v = np.sort(values[prow])
    csum = np.r_[0, np.cumsum(v)]
    xi = values[qrow]
    below = np.searchsorted(v, xi)
    total = xi * below - csum[below] + (csum[-1] - csum[below]) - xi * (len(v) - below)
    valid = nb >= 0
    d = np.where(valid, np.abs(values[np.maximum(nb, 0)] - xi[:, None]), 0.0)
    listed = valid.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        observed = d.sum(1) / listed
    return observed, total / others, listed


def _overlap(second: Space, prow: NDArray, qrow: NDArray, nb: NDArray, k: int,
             others: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    """twin, region: the overlap of the cell's neighbours in the two spaces. With m = the fewer of the two spaces'
    neighbours (k for coordinates): observed = |first m in one ∩ first m in the other| / m, expected = m / (other pool
    cells of the stratum), the chance that a random cell is among them; neighbours used = m."""
    nb2 = _nearest(second, prow, qrow, k)
    observed, m = np.full(len(qrow), np.nan), np.zeros(len(qrow), np.int64)
    for r, (a, b) in enumerate(zip(nb, nb2)):
        a, b = a[a >= 0], b[b >= 0]
        m[r] = min(len(a), len(b))
        if m[r]:
            observed[r] = len(np.intersect1d(a[:m[r]], b[:m[r]])) / m[r]
    return observed, m / others, m


def cell_values(decl: dict, table: pl.DataFrame, x: Space | None, pool: NDArray[np.bool_],
                judged: NDArray[np.bool_], k_default: int, twin: tuple[Space, Space] | None = None
                ) -> tuple[NDArray, NDArray, pl.DataFrame]:
    """One metric on one embedding, per cell: (observed, expected, the table with the binned stratum columns). Both
    arrays have one value per table row, NaN where the row has none (not judged, missing a column, no coordinates, too
    few neighbours). table: the cells (rows aligned with x, pool and judged). x: coordinates or neighbour lists. twin:
    for twin and region relations, the two spaces on the same rows (x is then not used)."""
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
        if space is not None and not isinstance(space, NeighbourList):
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
            o, e, listed = _indicator(t, rel, keys, pool, here, qrow, nb, self_in, others)
        elif rel.kind == "close":
            assert values is not None, "close: the column's values are read above"
            o, e, listed = _close(values, prow, qrow, nb, others)
        else:
            assert second is not None, f"{rel.kind}: the second embedding is checked above"
            o, e, listed = _overlap(second, prow, qrow, nb, kk, others)
        o[listed < min(MIN_LISTED, kk)] = np.nan          # too few listed neighbours in the stratum
        observed[qrow], expected[qrow] = o, e
    return observed, expected, t


def departure_values(decl: dict, table: pl.DataFrame, twin: tuple[Space, Space], departures, pool: NDArray[np.bool_],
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
        if not isinstance(space, NeighbourList):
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
        for (prow, qrow, kk), (_, _, nb, _), got in zip(groups, strata, departures.sums(dep_half, strata, log)):
            # as cell_values: too few listed neighbours in the stratum (a neighbour list) gives no value
            ok = np.isfinite(got).all(1) & ((nb >= 0).sum(1) >= min(MIN_LISTED, kk))
            total[qrow[ok]] += got[ok]
            seen[qrow[ok]] = True
    total[~seen] = np.nan
    return total, t


def departure_rows(decl: dict, t: pl.DataFrame, sums: NDArray, use: NDArray[np.bool_]) -> list[dict]:
    """A departures:P metric's rows over the cells use, overall and for each value of each by column:
    rho_N = sum dd_N / sum ss_N (the neighbours), rho_R = sum dd_R / sum ss_R (random cells of the stratum), and the
    value exp(rho_N - rho_R): the excess of the ladder's yardstick, on the scale the scores read (log value = the
    excess), 1 when neighbours share no more than random cells of their stratum. Two unscored rows give rho_N and
    rho_R themselves."""
    def one(name: str, on: NDArray[np.bool_]) -> list[dict]:
        n = int(on.sum())
        rho_n = rho_r = value = None
        if n:
            ss_n, ss_r = sums[on, 1].sum(), sums[on, 3].sum()
            if ss_n > 0 and ss_r > 0:
                rho_n, rho_r = float(sums[on, 0].sum() / ss_n), float(sums[on, 2].sum() / ss_r)
                value = float(np.exp(rho_n - rho_r))
        note = f"target {decl['target']}" + ("" if n else "; no cells with a value")
        return [{"benchmark": decl["group"], "metric": name, "target": decl["target"], "value": value, "n": n,
                 "note": note},
                {"benchmark": decl["group"], "metric": f"{name}: neighbours", "target": None, "value": rho_n, "n": n,
                 "note": "rho_N: shared departures of the cells' neighbours"},
                {"benchmark": decl["group"], "metric": f"{name}: random", "target": None, "value": rho_r, "n": n,
                 "note": "rho_R: shared departures of random cells of the same stratum"}]

    out = one(decl["name"], use)
    for c in decl["by"]:
        vals, ok = _by_values(t, c)
        for v in sorted(set(vals[use & ok])):
            out += one(f"{decl['name']} [{c} {v}]", use & (vals == v))
    return out


def spread_rows(decl: dict, t: pl.DataFrame, x: Space, pool: NDArray[np.bool_], judged: NDArray[np.bool_]
                ) -> list[dict]:
    """A spread:c=v metric's rows (module docstring): the judged cells' spread along each axis against that of the
    pool cells with c = v, overall and for each value of each by column (the reference cells then share that value
    too). value = exp(sum_r w_r |log(sd_judged,r / sd_ref,r)| / sum_r w_r), w_r = sd_ref,r^2: axes with little
    spread among the reference cells count little; n = judged cells."""
    rel = parse_relation(decl["relation"])
    assert not isinstance(x, NeighbourList), f"metric {decl['name']!r}: neighbour lists have no spread"  # (_inputs)
    ref_all = pool & (t[rel.column].cast(pl.String).to_numpy() == rel.value)
    finite = np.isfinite(x).all(1)

    def one(name: str, on: NDArray[np.bool_]) -> dict:
        a, r = judged & on & finite, ref_all & on & finite
        value, note = None, f"target {decl['target']}"
        if a.sum() >= 2 and r.sum() >= 2:
            sd_a, sd_r = x[a].std(0, ddof=1), x[r].std(0, ddof=1)
            use = (sd_a > 0) & (sd_r > 0)
            if use.any():
                w = sd_r[use] ** 2
                value = float(np.exp((w * np.abs(np.log(sd_a[use] / sd_r[use]))).sum() / w.sum()))
        else:
            note += f"; fewer than 2 judged or {rel.column} = {rel.value} cells"
        return {"benchmark": decl["group"], "metric": name, "target": decl["target"], "value": value,
                "n": int(a.sum()), "note": note}

    out = [one(decl["name"], np.ones(t.height, bool))]
    for c in decl["by"]:
        vals, ok = _by_values(t, c)
        for v in sorted(set(vals[judged & finite & ok])):
            out.append(one(f"{decl['name']} [{c} {v}]", vals == v))
    return out


def _by_values(t: pl.DataFrame, c: str) -> tuple[NDArray, NDArray[np.bool_]]:
    """A by column's values as text, and which rows have one (not missing; for a number, finite). A row without one
    is in no subset, but still counts in the metric over all cells, as a judged cell and as a neighbour."""
    ok = t[c].is_not_null().to_numpy()
    if t[c].dtype.is_float():
        ok &= np.isfinite(t[c].fill_null(np.nan).to_numpy())
    return t[c].cast(pl.String).to_numpy(), ok


def usable(judged: NDArray[np.bool_], observed: NDArray, expected: NDArray) -> NDArray[np.bool_]:
    """The judged rows with a value: finite observed and expected, expected above 0."""
    with np.errstate(invalid="ignore"):
        return judged & np.isfinite(observed) & np.isfinite(expected) & (expected > 0)


def rows(decl: dict, t: pl.DataFrame, observed: NDArray, expected: NDArray, use: NDArray[np.bool_]) -> list[dict]:
    """One metric's rows over the rows use: the ratio and the mean observed value, then the same for each value of
    each by column."""
    note = f"target {decl['target']}"
    out = _pair(decl, decl["name"], observed, expected, use, note)
    for c in decl["by"]:
        vals, ok = _by_values(t, c)
        for v in sorted(set(vals[use & ok])):
            out += _pair(decl, f"{decl['name']} [{c} {v}]", observed, expected, use & (vals == v), note)
    return out


def _pair(decl: dict, name: str, observed, expected, use, note: str) -> list[dict]:
    """The ratio sum(observed) / sum(expected) over use, with the metric's target, and the mean observed value (row
    "<name>: observed", no target: it is not scored)."""
    n = int(use.sum())
    ratio = float(observed[use].sum() / expected[use].sum()) if n else None
    if ratio is not None and not math.isfinite(ratio):
        ratio = None
    mean_observed = float(observed[use].mean()) if n else None
    return [{"benchmark": decl["group"], "metric": name, "target": decl["target"], "value": ratio, "n": n,
             "note": note + ("" if n else "; no cells with an expected value (e.g. one level per stratum)")},
            {"benchmark": decl["group"], "metric": f"{name}: observed", "target": None, "value": mean_observed,
             "n": n, "note": ""}]


def evaluate(decl: dict, table: pl.DataFrame, x: Space | None, pool: NDArray[np.bool_], judged: NDArray[np.bool_],
             k_default: int, twin: tuple[Space, Space] | None = None) -> list[dict]:
    """One metric's rows for one embedding on its own (cell_values, then rows over the judged cells with a value)."""
    observed, expected, t = cell_values(decl, table, x, pool, judged, k_default, twin)
    return rows(decl, t, observed, expected, usable(judged, observed, expected))


# ---- several embeddings judged on the same cells --------------------------------------------------------------------
@dataclass
class Spaces:
    """One embedding's spaces on the rows of the judged tables. embedding: on the cells table's rows; twins
    {partition: (from half 1, from half 2)} and regions {region file: space} on the same rows; split: on the
    half-cells table's rows. Missing entries make their metrics "not available"."""
    embedding: Space
    twins: dict[str, tuple[Space, Space]] = field(default_factory=dict)
    regions: dict[str, Space] = field(default_factory=dict)
    split: Space | None = None
    departures: dict = field(default_factory=dict)   # {partition: shared.Departures}: the reference run's twins


COLUMNS = ["benchmark", "category", "metric", "target", "value", "n", "note"]
SCHEMA = {"benchmark": pl.String, "category": pl.String, "metric": pl.String, "target": pl.String,
          "value": pl.Float64, "n": pl.Int64, "note": pl.String}


def _inputs(decl: dict, rel: Relation, sp: Spaces, table: pl.DataFrame, pool, judged, half: pl.DataFrame | None,
            masks: dict[str, NDArray]) -> tuple | str:
    """What one metric needs from one embedding: (table, x, twin, pool, judged) as cell_values takes them, or the
    reason it is not available."""
    if decl["table"] == "half_cells":
        if sp.split is None:
            return "no split-cell embedding"
        if half is None:
            return "no half-cells in the reference run, or no half-cell placed by every split-cell embedding"
        on = np.ones(half.height, bool)
        return half, sp.split, None, on, on
    if rel.kind == "departures":
        if rel.column not in sp.twins:
            return f"no embeddings from the halves of partition {rel.column}"
        if rel.column not in sp.departures:
            return f"no departures of the reference run's twins on partition {rel.column}"
        m = masks[f"twin:{rel.column}"]
        return table, None, sp.twins[rel.column], pool & m, judged & m
    if rel.kind == "spread" and isinstance(sp.embedding, NeighbourList):
        return "neighbour lists have no coordinates to measure spread on"
    if rel.kind in ("twin", "region"):
        second = (sp.twins.get(rel.column) if rel.kind == "twin" else
                  None if rel.column not in sp.regions else (sp.embedding, sp.regions[rel.column]))
        if second is None:
            return (f"no embeddings from the halves of partition {rel.column}" if rel.kind == "twin"
                    else f"no embedding from region file {rel.column}")
        m = masks[f"{rel.kind}:{rel.column}"]          # the rows every embedding with these files placed
        return table, None, second, pool & m, judged & m
    return table, sp.embedding, None, pool, judged


def judge(decls: list[dict], table: pl.DataFrame, pool: NDArray[np.bool_], judged: NDArray[np.bool_],
          half: pl.DataFrame | None, spaces: dict[str, Spaces], masks: dict[str, NDArray[np.bool_]], k: int,
          log=print) -> pl.DataFrame:
    """Every metric on every embedding (spaces: {name: Spaces}), as one table with a column run (the embedding's
    name). table: the cells every embedding placed, with pool and judged; half: the half-cells table, or None; masks:
    {"twin:<partition>" or "region:<file>": the table rows every embedding with those files placed}. For each metric,
    a judged cell counts only when every embedding that has the metric gives it a value, so all of them are judged on
    the same cells. A metric an embedding lacks the files for is "not available" for it (an empty value, never 0); a
    metric that fails is recorded as failed and the others go on."""
    out = []
    for d in decls:
        rel = parse_relation(d["relation"])
        made = []
        try:
            values, missing = {}, {}
            for name, sp in spaces.items():
                got = _inputs(d, rel, sp, table, pool, judged, half, masks)
                if isinstance(got, str):
                    missing[name] = got
                    continue
                t, x, twin, p, j = got
                if rel.kind == "spread":
                    values[name] = spread_rows(d, t, x, p, j)
                    continue
                if rel.kind == "departures":
                    sums, tb = departure_values(d, t, twin, sp.departures[rel.column], p, j, k, log)
                    values[name] = (sums, None, tb, j & np.isfinite(sums).all(1))
                    continue
                o, e, tb = cell_values(d, t, x, p, j, k, twin)
                values[name] = (o, e, tb, usable(j, o, e))
            shared = None
            if values and rel.kind != "spread":               # the cells every embedding gives a value
                shared = np.logical_and.reduce([v[3] for v in values.values()])
            for name in spaces:
                if name in missing:
                    made.append([{"run": name, "benchmark": d["group"], "metric": d["name"], "target": d["target"],
                                  "value": None, "n": 0, "note": f"not available: {missing[name]}"}])
                elif rel.kind == "spread":
                    made.append([{"run": name, **r} for r in values[name]])
                elif rel.kind == "departures":
                    assert shared is not None, "an embedding with values makes shared"
                    sums, _, tb, _ = values[name]
                    made.append([{"run": name, **r} for r in departure_rows(d, tb, sums, shared)])
                else:
                    assert shared is not None, "an embedding with values makes shared"
                    o, e, tb, _ = values[name]
                    made.append([{"run": name, **r} for r in rows(d, tb, o, e, shared)])
        except Exception as e:                                  # one metric failing does not stop the others
            log(f"metric {d['name']!r} failed: {e!r}")
            made = [[{"run": name, "benchmark": d["group"], "metric": d["name"], "target": d["target"],
                      "value": None, "n": 0, "note": f"failed: {e!r}"}] for name in spaces]
        for group in made:                    # each row's category
            for r in group:
                out.append({**r, "category": d["category"]})
    return pl.DataFrame(out, schema={"run": pl.String, **SCHEMA}).select("run", *COLUMNS)
