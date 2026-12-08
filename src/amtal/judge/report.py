"""What the judging reports: a metric's rows, the deviation metrics read against shuffled labels, and the summaries
of several runs with their floors.

A metric's rows (COLUMNS), one per value it gives:
  benchmark, category   the metric's group and category (declare.py)
  metric                the row's name: the metric's, then " [<column> <value>]" for the cells with one value of a
                        `by` column, then ": <stat>" for a row that is not the metric's value itself
  target                the metric's target on the row that is scored (its value); empty on the others
  value, n, note        the value, the cells it is over, and why a value is missing
  base, stat, by, by_value   the same as the name says, apart: the metric's own name; value, or what else the row
                        holds (observed: the mean observed value, e.g. the share of neighbours at another plate;
                        neighbours and random: a departures metric's two parts); the `by` column and its value
                        (empty over all cells). Read these rather than taking the name apart.
"""
import math
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from amtal.judge.declare import DEVIATION, TARGETS

COLUMNS = ["benchmark", "category", "metric", "target", "value", "n", "note", "base", "stat", "by", "by_value"]
SCHEMA = {"benchmark": pl.String, "category": pl.String, "metric": pl.String, "target": pl.String,
          "value": pl.Float64, "n": pl.Int64, "note": pl.String, "base": pl.String, "stat": pl.String,
          "by": pl.String, "by_value": pl.String}
VALUE = "value"            # the stat of the row that holds the metric's value


# ---- one metric's rows -----------------------------------------------------------------------------------------------
def subsets(decl: dict, t: pl.DataFrame, use: NDArray[np.bool_]) -> list[tuple[str | None, str | None, NDArray]]:
    """The cells a metric is given for: all of them, then for each `by` column each of its values among the cells
    `use`, as (by column, value, which rows have it); (None, None, every row) comes first. A row without a value of
    a by column (missing; for a number, not finite) is in none of its subsets."""
    out: list[tuple[str | None, str | None, NDArray]] = [(None, None, np.ones(t.height, bool))]
    for c in decl["by"]:
        ok = t[c].is_not_null().to_numpy()
        if t[c].dtype.is_float():
            ok &= np.isfinite(t[c].fill_null(np.nan).to_numpy())
        values = t[c].cast(pl.String).to_numpy()
        out += [(c, v, ok & (values == v)) for v in sorted(set(values[use & ok]))]
    return out


def row(decl: dict, by: str | None, by_value: str | None, stat: str, value: float | None, n: int,
        note: str = "") -> dict:
    """One row of a metric (module docstring). Only the row of the metric's value carries its target."""
    name = decl["name"] + (f" [{by} {by_value}]" if by is not None else "") + ("" if stat == VALUE else f": {stat}")
    if value is not None and not math.isfinite(value):
        value = None
    return {"benchmark": decl["group"], "metric": name, "target": decl["target"] if stat == VALUE else None,
            "value": value, "n": n, "note": note, "base": decl["name"], "stat": stat, "by": by, "by_value": by_value}


def unavailable(decl: dict, why: str) -> list[dict]:
    """The row of a metric that has no value: not available (its inputs are missing) or failed."""
    return [row(decl, None, None, VALUE, None, 0, why)]


def ratio_rows(decl: dict, t: pl.DataFrame, observed: NDArray, expected: NDArray, use: NDArray[np.bool_]
               ) -> list[dict]:
    """A neighbour metric's rows from its per-cell values, over the cells `use` and over each subset of them: the
    ratio sum(observed) / sum(expected), and the mean observed value (stat observed)."""
    out = []
    for by, v, on in subsets(decl, t, use):
        on = use & on
        n = int(on.sum())
        note = f"target {decl['target']}" + ("" if n else "; no cells with an expected value (e.g. one level per "
                                                           "stratum)")
        ratio = float(observed[on].sum() / expected[on].sum()) if n else None
        out += [row(decl, by, v, VALUE, ratio, n, note),
                row(decl, by, v, "observed", float(observed[on].mean()) if n else None, n)]
    return out


def departure_rows(decl: dict, t: pl.DataFrame, sums: NDArray, use: NDArray[np.bool_]) -> list[dict]:
    """A departures:P metric's rows from its per-cell sums (metrics.departure_values), over the cells `use` and each
    subset of them: rho_N = sum dd_N / sum ss_N (the neighbours), rho_R = sum dd_R / sum ss_R (random cells of the
    stratum), and the value exp(rho_N - rho_R): the excess of the ladder's yardstick, on the scale the scores read
    (log value = the excess), 1 when neighbours share no more than random cells of their stratum. Two unscored rows
    give rho_N (stat neighbours) and rho_R (stat random) themselves."""
    out = []
    for by, v, on in subsets(decl, t, use):
        on = use & on
        n = int(on.sum())
        rho_n = rho_r = value = None
        if n and sums[on, 1].sum() > 0 and sums[on, 3].sum() > 0:
            rho_n = float(sums[on, 0].sum() / sums[on, 1].sum())
            rho_r = float(sums[on, 2].sum() / sums[on, 3].sum())
            value = float(np.exp(rho_n - rho_r))
        out += [row(decl, by, v, VALUE, value, n, f"target {decl['target']}" + ("" if n else "; no cells with a value")),
                row(decl, by, v, "neighbours", rho_n, n, "rho_N: shared departures of the cells' neighbours"),
                row(decl, by, v, "random", rho_r, n, "rho_R: shared departures of random cells of the same stratum")]
    return out


# ---- the deviation metrics against shuffled labels -------------------------------------------------------------------
def shuffle_contrasts(rows: pl.DataFrame, decls: list[dict], shuffles: int) -> pl.DataFrame:
    """The deviation metrics read against shuffled labels (deviations.py, Shuffled labels), per run when rows has a
    column run. decls: the metrics judged; those of a deviations file F and of its shuffled copies carry DEVIATION
    (declare.py), which pairs them. For each metric of F with a value under at least one shuffled copy:
      "<metric> over shuffled"  F's ratio divided by the geometric mean of its copies' ratios, with F's target
                                (below for a label's deviation difference: neighbours share the departure under the
                                real label more than under labels of the same size made of other regions of F; above
                                for the same top label). n is F's.
    and per file "F: median label deviation difference over shuffled", exp of the median over F's labels of the log of
    their ratios over shuffled (target below): one number for the file.
    The plain and shuffled rows stay, without a target: context, not scored (category_table and the atlas score only
    rows with a target). With no shuffles the rows are returned unchanged."""
    tag = {d["name"]: d[DEVIATION] for d in decls if DEVIATION in d}      # metric -> (file, label or top kind, copy)
    if not shuffles or not tag or rows.height == 0:
        return rows
    real = {name: d for name, d in ((d["name"], d) for d in decls if DEVIATION in d) if tag[name][2] == 0}
    copies = {(f, what): [name for name, (g, w, k) in tag.items() if (g, w) == (f, what) and k > 0]
              for f, what, _ in tag.values()}
    files = list(dict.fromkeys(f for f, _, _ in tag.values()))
    scored = rows.filter((pl.col("stat") == VALUE) & pl.col("base").is_in(list(tag)) & pl.col("target").is_not_null())
    added = []
    runs = rows["run"].unique(maintain_order=True).to_list() if "run" in rows.columns else [None]
    for run in runs:
        here = scored if run is None else scored.filter(pl.col("run") == run)
        value = {(r["base"], r["by"], r["by_value"]): r for r in here.iter_rows(named=True)}
        groups = [(None, None)] + sorted({(by, v) for name, by, v in value if by is not None and name in real})
        for by, v in groups:
            logs: dict[str, list[float]] = {f: [] for f in files}
            for name, d in real.items():
                r = value.get((name, by, v))
                if r is None:
                    continue
                f, what, _ = tag[name]
                null = [x["value"] for x in (value.get((c, by, v)) for c in copies[(f, what)])
                        if x is not None and x["value"] is not None and x["value"] > 0]
                ratio, note = None, f"target {r['target']}; no value"
                if r["value"] is not None and r["value"] > 0 and null:
                    mean, sd = float(np.mean(np.log(null))), float(np.std(np.log(null), ddof=1)) if len(null) > 1 else 0
                    ratio = r["value"] / math.exp(mean)
                    note = (f"target {r['target']}; {r['value']:.4g} over the geometric mean of {len(null)} shuffled "
                            f"copies ({math.exp(mean):.4g}; sd of their log {sd:.3g})")
                    if not what.startswith("top "):
                        logs[f].append(math.log(ratio))
                added.append({"run": run, "category": r["category"],
                              **row({**d, "name": f"{name} over shuffled"}, by, v, VALUE, ratio, r["n"], note)})
            for f in files:
                category = next((r["category"] for (name, _, _), r in value.items() if tag[name][0] == f
                                 and tag[name][2] == 0), "biological")
                d = {"group": "deviations", "target": "below",
                     "name": f"{f}: median label deviation difference over shuffled"}
                added.append({"run": run, "category": category,
                              **row(d, by, v, VALUE, float(math.exp(np.median(logs[f]))) if logs[f] else None,
                                    len(logs[f]), f"target below; median over {len(logs[f])} labels (n counts "
                                                  "labels, not cells)")})
    is_context = pl.col("base").is_in(list(tag)) & pl.col("target").is_not_null()
    out = rows.with_columns(
        note=pl.when(is_context).then(pl.lit("context, not scored: read through its ratio over shuffled labels; ")
                                      + pl.col("note")).otherwise(pl.col("note")),
        target=pl.when(is_context).then(None).otherwise(pl.col("target")))
    return pl.concat([out, pl.DataFrame(added, schema=out.schema).select(out.columns)], how="vertical")


# ---- several runs: summaries and floors --------------------------------------------------------------------------------
def write_summaries(long: pl.DataFrame, out: Path, base: str, seeds: list[str], variants: list[str],
                    own_seeds: dict[str, list[str]], summary_runs: list[str] | None = None, log=print) -> None:
    """summary.tsv and categories.tsv (category_table: each of variants against base, with the base's seed copies
    seeds and own_seeds). summary.tsv: one row per metric, one column per run (summary_runs; default every run in
    long), and when the base has seed copies, floor_log = sqrt(2) x the base's noise in log(value) (noise_sd): the
    floor of a difference in log(value) between two runs as noisy as the base, on the same scale as
    categories.tsv's floors. Compare two columns a and b by |log a - log b| against floor_log, not by a - b. When
    the base has no rows in long (it failed), categories.tsv cannot be made and is removed."""
    rows = long.filter(pl.col("metric") != "(script)")
    if summary_runs is not None:
        rows = rows.filter(pl.col("run").is_in(summary_runs))
    wide = rows.pivot(on="run", index=["category", "benchmark", "metric", "target"], values="value",
                      aggregate_function="first")
    present = [x for x in seeds if x in wide.columns]
    if present and base in wide.columns:
        values = wide.select(base, *present).to_numpy()
        floor = [None if (sd := noise_sd([log_value(v) for v in row])) is None else math.sqrt(2) * sd
                 for row in values]
        wide = wide.with_columns(floor_log=pl.Series(floor, dtype=pl.Float64))
    wide.sort("category", maintain_order=True).write_csv(out / "summary.tsv", separator="\t", float_precision=4)
    if base in wide.columns:
        category_table(long, base, present or None, variants, own_seeds).write_csv(
            out / "categories.tsv", separator="\t", float_precision=4)
    elif (out / "categories.tsv").exists():
        (out / "categories.tsv").unlink()
        log(f"benchmark: the base run {base} has no results: no categories.tsv (the earlier one was removed)")


FLOOR_ZERO = 1e-12      # a floor below this (values equal up to float rounding) is taken as exactly 0


def log_value(value: float | None) -> float | None:
    """log(value), the scale noise is measured on; None for a missing or non-positive value."""
    if value is None or not math.isfinite(value) or not value > 0:
        return None
    return math.log(value)


def metric_score(value: float | None, target: str | None) -> float | None:
    """A metric's value as a score where higher is better: target equal -|log v|, above log v, below -log v."""
    lv = log_value(value)
    if lv is None or target not in TARGETS:
        return None
    return -abs(lv) if target == "equal" else lv if target == "above" else -lv


def noise_sd(values) -> float | None:
    """The sd (ddof 1) of the values that are not None; None with fewer than two. Used on log(value) of one metric
    over a run and its seed copies: the run's noise in that metric."""
    v = np.array([x for x in values if x is not None and math.isfinite(x)], np.float64)
    return float(v.std(ddof=1)) if len(v) >= 2 else None


def category_table(long: pl.DataFrame, base: str, seeds: list[str] | None, runs: list[str],
                   own_seeds: dict[str, list[str]] | None = None) -> pl.DataFrame:
    """Per run and category: how many metrics are better, worse or within the floor than in the base run
    (docs/benchmarks.md, "Metric categories" and "Floors").
      difference  score_of(run) - score_of(base), scores from metric_score (equal: -|log v|, above: log v,
                  below: -log v)
      noise       a run's noise in a metric is noise_sd of log v (signed, for every target) over the run and its seed
                  copies: the base's over base and seeds; a run's own over it and own_seeds[run] if it has them, else
                  taken equal to the base's. Noise is measured on log v, not on the score: for target equal the
                  score folds values around 1, so two noisy values on either side of 1 would give almost no noise.
                  As |change in -|log v|| <= |change in log v|, this floor is never too small for the score
      floor       sqrt(noise_base^2 + noise_run^2) (with one seed copy and no own copies: |log v(base) - log v(seed)|);
                  below FLOOR_ZERO it is 0
      better      difference > floor; worse: difference < -floor; within_floor: the rest
      no_floor    metrics without a floor (fewer than two of the base's values); without seed copies (seeds None)
                  better and worse are by sign and within_floor, no_floor and median_floors are empty
      median_floors      the median of difference / floor over the metrics with a floor above 0
      median_difference  the median difference, in score units (log ratio)"""
    scored = long.filter(pl.col("target").is_not_null() & (pl.col("metric") != "(script)"))
    # a metric m is (category, benchmark, metric); value: (run, *m) -> (value, target)
    value = {(r["run"], r["category"], r["benchmark"], r["metric"]): (r["value"], r["target"])
             for r in scored.iter_rows(named=True)}

    def score_of(run: str, m: tuple) -> float | None:
        v = value.get((run, *m))
        return None if v is None else metric_score(*v)

    def log_value_of(run: str, m: tuple) -> float | None:
        v = value.get((run, *m))
        return None if v is None else log_value(v[0])

    def noise(run: str, copies: list[str], m: tuple) -> float | None:
        return noise_sd([log_value_of(run, m), *(log_value_of(x, m) for x in copies)])

    keys = sorted({k[1:] for k in value if k[0] == base and score_of(base, k[1:]) is not None})
    base_noise = {m: noise(base, seeds, m) if seeds else None for m in keys}
    own_seeds = own_seeds or {}

    def floor_of(run: str, m: tuple) -> float | None:
        """The floor of run's difference from the base in metric m (None: no floor; below FLOOR_ZERO: 0)."""
        nb = base_noise[m]
        if nb is None:
            return None
        own = own_seeds.get(run)
        nr = noise(run, own, m) if own else None
        floor = math.hypot(nb, nb if nr is None else nr)       # no noise of its own: taken equal to the base's
        return 0.0 if floor < FLOOR_ZERO else floor

    rows = []
    for run in runs:
        for cat in sorted({m[0] for m in keys}):
            diffs, floors = [], []
            for m in (m for m in keys if m[0] == cat):
                v, v_base = score_of(run, m), score_of(base, m)
                if v is None:
                    continue
                assert v_base is not None, f"{m}: the base has no score"     # keys hold only the base's scored metrics
                diffs.append(v - v_base)
                floors.append(floor_of(run, m))
            if not diffs:
                continue
            d = np.array(diffs)
            has = np.array([f is not None for f in floors])
            if seeds:
                fl = np.array([f if f is not None else 0.0 for f in floors])
                better, worse = int((has & (d > fl)).sum()), int((has & (d < -fl)).sum())
                ratio = [x / y for x, y, h in zip(d, fl, has) if h and y > 0]
                median_floors = float(np.median(ratio)) if ratio else None
                within, no_floor = int(has.sum()) - better - worse, int((~has).sum())
            else:                                    # no seed copies: by sign alone
                better, worse = int((d > 0).sum()), int((d < 0).sum())
                median_floors, within, no_floor = None, None, None
            rows.append({"run": run, "category": cat, "metrics": len(d), "better": better, "worse": worse,
                         "within_floor": within, "no_floor": no_floor, "median_floors": median_floors,
                         "median_difference": float(np.median(d))})
    schema = {"run": pl.String, "category": pl.String, "metrics": pl.Int64, "better": pl.Int64, "worse": pl.Int64,
              "within_floor": pl.Int64, "no_floor": pl.Int64, "median_floors": pl.Float64,
              "median_difference": pl.Float64}
    return pl.DataFrame(rows, schema=schema)
