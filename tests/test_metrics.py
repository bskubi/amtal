"""Tests of the metric engine (metrics.py): observed and expected against brute force, relations, strata, settings."""
import numpy as np
import polars as pl
import pytest

from template_mc.judge import benchmark
from template_mc.judge import metrics
from template_mc.judge import metrics as M
from template_mc.io.settings import load
import fake


def strata_of(t: pl.DataFrame, within: list[str]) -> list[tuple]:
    """Each row's stratum as a tuple, "col/width" binned as floor(col / width)."""
    def column(spec):
        if "/" in spec:
            col, width = spec.split("/")
            return np.floor(t[col].to_numpy() / float(width))
        return t[spec].to_numpy()
    cols = [column(w) for w in within]
    return [tuple(c[i] for c in cols) for i in range(t.height)]


def brute(t, x, pool, judged, within, rel, k, second=None):
    """sum(observed) / sum(expected) by explicit loops, the module docstring's definition written out: a judged cell's
    candidates are the stratum's pool cells other than itself; it gets min(k, the stratum's pool cells - 1)
    neighbours (so one candidate fewer than it has when it is not itself a pool cell); twin: x is the half-1
    embedding and second the half-2 one."""
    r = metrics.parse_relation(rel)
    strat = strata_of(t, within) if within else [()] * t.height
    col = {c: t[c].to_numpy() for c in t.columns}

    def related(i, j):
        if r.kind == "close":
            v = np.log10(col[r.column]) if r.log10 else col[r.column]
            return abs(v[i] - v[j])
        return all(col[c][i] == col[c][j] for c in r.same) and all(col[c][i] != col[c][j] for c in r.differ)

    def nearest(space, i, others, kk):
        d = np.linalg.norm(space[others] - space[i], axis=1)
        return [others[q] for q in np.argsort(d, kind="stable")[:kk]]
    O = E = 0.0
    for i in np.flatnonzero(judged):
        in_stratum = [j for j in np.flatnonzero(pool) if strat[j] == strat[i]]
        others = [j for j in in_stratum if j != i]
        kk = min(k, len(in_stratum) - 1)
        if kk < 1:
            continue
        nb = nearest(x, i, others, kk)
        if r.kind == "twin":
            o, e = len(set(nb) & set(nearest(second, i, others, kk))) / kk, kk / len(others)
        else:
            o, e = np.mean([related(i, j) for j in nb]), np.mean([related(i, j) for j in others])
        if e <= 0:
            continue
        O += o
        E += e
    return O / E


def table(n: int, seed: int) -> tuple:
    """A random table (u, a, b: categories; v: a number; w: a positive number; lvl in [0, 1); g: a text), its
    coordinates (a partly embedded), a second embedding (a twin) and random pool and judged cells, drawn
    independently so that some judged cells are not pool cells."""
    rng = np.random.default_rng(seed)
    t = pl.DataFrame({"u": rng.integers(0, 4, n), "a": rng.integers(0, 3, n), "b": rng.integers(0, 2, n),
                      "v": rng.normal(size=n), "w": rng.lognormal(3, 1, n), "lvl": rng.random(n),
                      "g": rng.choice(["x", "y"], n)})
    x = rng.normal(size=(n, 3)) + t["a"].to_numpy()[:, None] * 0.7           # a is partly embedded
    second = x + rng.normal(scale=0.8, size=x.shape)                         # a noisy copy: a twin embedding
    return t, x, second, rng.random(n) < 0.8, rng.random(n) < 0.4


@pytest.mark.parametrize("within,rel", [([], "same:a"), (["u"], "differ:a"), (["a"], "differ:u & same:b"),
                                        (["b"], "differ:a & differ:u"), (["u", "a"], "same:b"), (["u"], "close:v"),
                                        (["u"], "close:log10:w"), (["lvl/0.25"], "same:a"),
                                        (["lvl/0.25"], "differ:u & same:b"), ([], "twin:p"), (["u"], "twin:p"),
                                        (["lvl/0.25"], "twin:p")])
def test_engine_matches_brute_force(within, rel) -> None:
    """Every row, the overall one and one per value of a by column, equals the brute force over the judged cells
    having that value (the pool is the same for all)."""
    t, x, second, pool, judged = table(300, 0)
    decl = metrics.check({"name": "m", "within": within, "relation": rel, "target": "equal", "category": "technical",
                          "by": ["g"]})
    rows = metrics.evaluate(decl, t, None if rel.startswith("twin") else x, pool, judged, 7,
                            (x, second) if rel.startswith("twin") else None)
    got = {r["metric"]: r["value"] for r in rows}
    g = t["g"].to_numpy()
    for name, use in (("m", judged), ("m [g x]", judged & (g == "x")), ("m [g y]", judged & (g == "y"))):
        assert got[name] == pytest.approx(brute(t, x, pool, use, within, rel, 7, second), rel=1e-12), name


@pytest.mark.parametrize("rel", ["same:a", "close:v", "twin:p"])
def test_small_strata_match_brute_force(rel) -> None:
    """Strata of 1 to 6 cells, smaller than k + 1: each judged cell gets every other pool cell of its stratum (one
    fewer than its candidates when it is not a pool cell itself)."""
    t, x, second, pool, judged = table(60, 4)
    within = ["u", "a", "b"]
    sizes = t.group_by(within).len()["len"]
    assert sizes.max() < 8                                                      # k = 7 binds in every stratum
    decl = metrics.check({"name": "m", "within": within, "relation": rel, "target": "above", "category": "c"})
    row = metrics.evaluate(decl, t, None if rel == "twin:p" else x, pool, judged, 7,
                           (x, second) if rel == "twin:p" else None)[0]
    assert row["n"] > 0
    assert row["value"] == pytest.approx(brute(t, x, pool, judged, within, rel, 7, second), rel=1e-12)


def test_binned_stratum_leaves_out_nan_and_infinite_values() -> None:
    """A NaN or infinite value in a binned column puts that cell in no stratum (as a missing value does): the
    metric has a value, the same as on the table without those rows, rather than failing."""
    t, x, _, pool, judged = table(200, 1)
    lvl = t["lvl"].to_numpy().copy()
    lvl[0], lvl[1] = np.nan, np.inf
    pool[:2] = judged[:2] = True
    bad = t.with_columns(pl.Series("lvl", lvl))
    decl = metrics.check({"name": "m", "within": ["lvl/0.25"], "relation": "same:a", "target": "above",
                          "category": "c"})
    with_bad = metrics.evaluate(decl, bad, x, pool, judged, 5)[0]
    without = metrics.evaluate(decl, bad[2:], x[2:], pool[2:], judged[2:], 5)[0]
    assert with_bad["value"] is not None and "failed" not in with_bad["note"]
    assert (with_bad["value"], with_bad["n"]) == (without["value"], without["n"])


@pytest.mark.parametrize("change, message", [
    ({"within": "lv"}, r"within is a list of column names, e.g. \['lv'\]"),
    ({"by": "g"}, r"by is a list of column names"),
    ({"within": [3]}, r"within is a list of column names"),
    ({"relation": ["same:a"]}, r"relation is a text"),
    ({"k": 0}, r"k is a positive integer"),
    ({"k": "5"}, r"k is a positive integer"),
    ({"target": "high"}, r"target one of"),
])
def test_declared_metrics_are_type_checked(change, message) -> None:
    """A wrong type stops when the settings are read, not later as a failed metric (a text within would otherwise
    be read letter by letter)."""
    with pytest.raises(AssertionError, match=message):
        metrics.check({"name": "m", "relation": "same:a", "target": "above", "category": "c", **change})


def test_rows_carry_their_target_whatever_the_name() -> None:
    """The observed row has no target and the ratio row has the metric's, even for a name ending in ": observed"."""
    t, x, _, pool, judged = table(100, 2)
    d = metrics.check({"name": "x: observed", "relation": "same:a", "target": "above", "category": "c"})
    rows = metrics.judge([d], t, pool, judged, None, {"e": metrics.Spaces(x)}, {}, 5)
    assert rows["metric"].to_list() == ["x: observed", "x: observed: observed"]
    assert rows["target"].to_list() == ["above", None]


def test_declared_metrics_in_settings(tmp_path) -> None:
    path = fake.make(tmp_path, n_cells=48)
    path.write_text(path.read_text() + """
[benchmark]
unit = "plate"

[[benchmark.metric]]
name = "my mixing"
within = ["plate"]
relation = "differ:Prep"
target = "equal"
category = "technical"
""")
    s = load(path)
    assert s.benchmark is not None, "the settings have a [benchmark]"
    assert s.benchmark.metrics[0]["name"] == "my mixing" and s.benchmark.metrics[0]["within"] == ["plate"]
    path.write_text(path.read_text().replace('category = "technical"\n', ""))
    # declared metrics are read when a benchmark starts (benchmark.declared; also template-mc check), not on loading
    with pytest.raises(AssertionError, match="a category is required"):
        benchmark.declared(load(path))
    path.write_text(path.read_text() + 'category = "technical"\n')
    path.write_text(path.read_text().replace('relation = "differ:Prep"', 'relation = "unlike:Prep"'))
    with pytest.raises(AssertionError, match="same:<column>"):
        benchmark.declared(load(path))


def test_no_information_gives_no_value() -> None:
    """A relation that cannot hold inside the stratum (differ:u within u) has expected 0 everywhere: no value."""
    rng = np.random.default_rng(2)
    t = pl.DataFrame({"u": rng.integers(0, 3, 50)})
    on = np.ones(50, bool)
    row = metrics.evaluate(metrics.check({"name": "m", "within": ["u"], "relation": "differ:u", "target": "equal", "category": "technical"}),
                           t, rng.normal(size=(50, 2)), on, on, 5)[0]
    assert row["value"] is None and row["n"] == 0


def test_judge_counts_the_same_cells_for_every_embedding() -> None:
    """A neighbour list too short for some cells leaves them out of the metric for every embedding, not only its own."""
    rng = np.random.default_rng(3)
    n = 120
    t = pl.DataFrame({"a": rng.integers(0, 3, n)})
    x = rng.normal(size=(n, 2))
    on = np.ones(n, bool)
    order = np.argsort(((x[:, None] - x[None]) ** 2).sum(2), axis=1)[:, 1:]
    depth = np.where(np.arange(n) < 10, 2, n - 1)                  # the first 10 cells list only 2 neighbours
    nl = metrics.NeighbourList(np.r_[0, np.cumsum(depth)].astype(np.int64),
                               np.concatenate([order[i, :depth[i]] for i in range(n)]).astype(np.int64))
    d = metrics.check({"name": "m", "relation": "same:a", "target": "above", "category": "biological"})
    alone = metrics.evaluate(d, t, x, on, on, 10)[0]
    both = metrics.judge([d], t, on, on, None, {"coords": metrics.Spaces(x), "lists": metrics.Spaces(nl)}, {}, 10)
    first = both.filter(pl.col("metric") == "m")
    assert alone["n"] == n and first["n"].to_list() == [n - 10, n - 10]
    assert first["category"].to_list() == ["biological"] * 2 and first["target"].to_list() == ["above"] * 2
    missing = metrics.judge([metrics.check({"name": "t", "relation": "twin:p", "target": "above",
                                            "category": "reproducibility"})],
                            t, on, on, None, {"coords": metrics.Spaces(x)}, {}, 10)
    assert missing["note"][0].startswith("not available") and missing["value"][0] is None


def test_spread_is_the_weighted_log_sd_ratio() -> None:
    """spread:split=train: exp of the train-variance-weighted mean |log(sd_judged / sd_train)| over the axes; also per
    value of a by column."""
    rng = np.random.default_rng(0)
    n = 4000
    split = np.where(np.arange(n) % 2 == 0, "train", "test")
    x = rng.normal(size=(n, 2)) * np.array([2.0, 1.0])
    x[split == "test", 0] *= 2                           # judged cells twice as spread on axis 0
    t = pl.DataFrame({"split": split, "period": np.where(np.arange(n) % 4 < 2, "early", "late")})
    d = M.check({"name": "s", "relation": "spread:split=train", "target": "equal", "category": "x", "by": ["period"]})
    rows = M.spread_rows(d, t, x, np.ones(n, bool), split == "test")
    v = {r["metric"]: r["value"] for r in rows}
    # weights sd_train^2: 4 and 1; |log| 0.693 and 0
    assert v["s"] == pytest.approx(np.exp(4 * np.log(2) / 5), rel=0.05)
    assert v["s [period early]"] == pytest.approx(v["s"], rel=0.08) and "s [period late]" in v
    with pytest.raises(AssertionError, match="no within"):
        M.check({"name": "s", "relation": "spread:split=train", "target": "equal", "category": "x",
                 "within": ["period"]})


class FakeDepartures:
    """Departures whose sums are made up: dd_N = 2, ss_N = 1 for every cell, dd_R / ss_R = 0.5 per stratum."""
    def sums(self, h, strata, log=print):
        return [np.tile([2.0, 1.0, 0.5, 1.0], (len(q), 1)) for _, q, _, _ in strata]


def test_departure_value_is_the_exp_of_the_excess() -> None:
    """departures: the two directions' sums added; rho_N = 4 / 2, rho_R = 1 / 2, value exp(2 - 0.5), per by value
    too; rho_N and rho_R as unscored rows."""
    n = 60
    t = pl.DataFrame({"unit": np.repeat(["a", "b"], n // 2), "period": np.tile(["early", "late"], n // 2)})
    x = np.random.default_rng(1).normal(size=(n, 3))
    d = M.check({"name": "dep", "relation": "departures:halves", "target": "above", "category": "x",
                 "within": ["unit"], "by": ["period"]})
    judged = np.arange(n) % 3 == 0
    sums, tb = M.departure_values(d, t, (x, x[::-1].copy()), FakeDepartures(), np.ones(n, bool), judged, 5)
    use = judged & np.isfinite(sums).all(1)
    assert use.sum() == judged.sum()
    v = {r["metric"]: r for r in M.departure_rows(d, tb, sums, use)}
    assert v["dep"]["value"] == pytest.approx(np.exp(1.5)) and v["dep"]["n"] == judged.sum()
    assert v["dep: neighbours"]["value"] == pytest.approx(2.0) and v["dep: random"]["target"] is None
    assert v["dep [period early]"]["value"] == pytest.approx(np.exp(1.5))


def test_by_reaches_every_builtin_metric_on_the_cells_table() -> None:
    from template_mc.io.settings import Benchmark
    b = Benchmark(unit="embryo", within_unit=("plate",), by=("period",))
    decls = M.builtin(b, ["halves"], ["window"], split="split")
    assert all("period" in d["by"] for d in decls if d["table"] == "cells")
    assert all(d["by"] == ["block"] for d in decls if d["table"] == "half_cells")
    names = {d["name"] for d in decls}
    assert {"halves: shared departures excess, within unit", "spread against train cells ratio"} <= names


def test_a_by_column_with_missing_values_leaves_the_overall_metric_alone() -> None:
    """A cell without a by value is in no subset, but still judged and a neighbour in the metric over all cells."""
    rng = np.random.default_rng(3)
    n = 600
    lab = rng.integers(0, 3, n)
    x = rng.normal(size=(n, 2)) + lab[:, None] * 3
    # (the ignore: numpy's stubs refuse None as a value, which at run time makes an object array)
    missing = rng.random(n) < 0.5
    early_late = np.where(rng.random(n) < 0.5, "early", "late")
    period = np.where(missing, None, early_late)  # pyright: ignore[reportCallIssue, reportArgumentType]
    t = pl.DataFrame({"lab": lab.astype(str), "period": pl.Series(list(period), dtype=pl.String)})
    pool, judged = np.ones(n, bool), np.arange(n) % 2 == 0
    plain = M.check({"name": "m", "relation": "same:lab", "target": "above", "category": "x"})
    split = {**plain, "by": ["period"]}
    a = {r["metric"]: r for r in M.evaluate(plain, t, x, pool, judged, 10)}
    b = {r["metric"]: r for r in M.evaluate(split, t, x, pool, judged, 10)}
    assert b["m"]["value"] == a["m"]["value"] and b["m"]["n"] == a["m"]["n"] == judged.sum()
    assert b["m [period early]"]["n"] + b["m [period late]"]["n"] < judged.sum()
