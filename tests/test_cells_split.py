"""Tests of making the split and fold columns (splits.py)."""
from typing import cast

import polars as pl

from template_mc.io import cells as C

from template_mc.setup import splits

from template_mc import pipeline
from template_mc.io.settings import load
import fake


def table(n_embryos=6, wells=4, cells=10, days=(9.5, 10.5)) -> pl.DataFrame:
    rows = []
    for day in days:
        for e in range(n_embryos):
            for w in range(wells):
                for c in range(cells):
                    rows.append({"day": day, "embryo": f"d{day}e{e}", "well": f"d{day}e{e}w{w}",
                                 "plate": f"p{(e + w) % 3}"})
    return pl.DataFrame(rows)


def test_groups_units_strata_and_folds() -> None:
    t = table()
    split, fold, problems = splits.assign(t, "well", 1 / 6, "embryo", 0.2, ["day"], ["day", "plate"], seed=3)
    assert problems == []
    df = t.with_columns(pl.Series("split", split.astype(str)), pl.Series("fold", fold))
    # a well never straddles splits or folds; held-out embryos are whole
    assert (df.group_by("well").agg(pl.col("split").n_unique(), pl.col("fold").n_unique())
            .select(pl.col("split").max(), pl.col("fold").max()).row(0) == (1, 1))
    held = df.filter(pl.col("split") == "holdout")
    assert held.group_by("day").agg(pl.col("embryo").n_unique())["embryo"].to_list() == [1, 1]   # one per day
    assert df.filter(pl.col("embryo").is_in(held["embryo"].unique()))["split"].unique().to_list() == ["holdout"]
    # test about 20% of each day's remaining cells
    for day in (9.5, 10.5):
        d = df.filter((pl.col("day") == day) & (pl.col("split") != "holdout"))
        assert 0.12 < cast(float, (d["split"] == "test").mean()) < 0.3  # cast: the mean of a boolean column is a float
    # every day x plate has train cells in both folds, near equal
    tr = df.filter(pl.col("split") == "train").group_by("day", "plate", "fold").len()
    per = tr.pivot(on="fold", index=["day", "plate"], values="len")
    assert per.height == 6 and (per["0"] > 0).all() and (per["1"] > 0).all()
    assert ((per["0"].cast(pl.Int64) - per["1"].cast(pl.Int64)).abs() <= 10).all()   # within one well
    # the same seed gives the same split
    assert (splits.assign(t, "well", 1 / 6, "embryo", 0.2, ["day"], ["day", "plate"], seed=3)[0] == split).all()


def test_problems_are_listed_not_fixed() -> None:
    t = table(n_embryos=1, wells=1)
    split, fold, problems = splits.assign(t, "well", 0.5, "embryo", 0.2, ["day"], ["day"])
    assert (split == "train").all()
    assert any("1 embryo(s) only, so 0 held out instead of 1" in p for p in problems)
    assert any("fewer than two groups" in p for p in problems)
    assert any("train cells in fold" in p for p in problems)          # one well: one fold only


def test_a_unit_spanning_strata_is_held_out_whole() -> None:
    """A unit with cells in two strata is held out in both (it is drawn in the stratum holding most of its cells)."""
    rows = [{"day": "a", "embryo": "e1"}] * 6 + [{"day": "b", "embryo": "e1"}] * 4
    rows += [{"day": d, "embryo": f"{d}{u}"} for d in "ab" for u in range(4) for _ in range(5)]
    t = pl.DataFrame(rows)
    for seed in range(20):
        split, _, _ = splits.assign(t, None, 0.4, "embryo", 0.0, ["day"], [], seed=seed)
        per = t.with_columns(pl.Series("split", split.astype(str))).group_by("embryo").agg(pl.col("split").n_unique())
        assert (per["split"] == 1).all()                    # no unit is split between holdout and train


def test_halves_round_up() -> None:
    """holdout x units = 0.5 holds out one unit (Python's round would give 0)."""
    t = table(n_embryos=5, wells=1, cells=2, days=(9.5,))
    split, _, problems = splits.assign(t, None, 0.1, "embryo", 0.0, ["day"], [], seed=0)
    held = t.filter(pl.Series(split == "holdout"))["embryo"].unique()
    assert held.len() == 1 and not [p for p in problems if "held out" in p]


def test_command_writes_a_new_table_that_runs(tmp_path) -> None:
    path = fake.make(tmp_path, n_cells=96)
    s = load(path)
    out = splits.run(s, tmp_path / "splits.tsv", "well", 0.0, None, 0.25, None, None, seed=1,
                          log=lambda _: None)
    new = pl.read_csv(out, separator="\t")
    old = pl.read_csv(tmp_path / "cells_mt.tsv", separator="\t")
    assert new.drop("split", "fold").equals(old.drop("split", "fold"))     # only those columns changed
    assert (tmp_path / "splits.tsv.summary.tsv").exists()
    path.write_text(path.read_text().replace('cells = "cells_mt.tsv"', 'cells = "splits.tsv"'))
    s2 = load(path)
    t = C.read(s2)                                                       # passes the table's checks
    assert set(t["split"]) == {"train", "test"}
    pipeline.run(pipeline.Context(s2, log=lambda _: None))


def test_groups_spanning_strata_stay_whole() -> None:
    """Plates spanning two days (the usual case for a plate-level group): every plate is test in both days or train
    in both, for any seed; no group is reported as spanning splits; each day still gets about the test share."""
    rows = [{"day": day, "plate": f"p{p}", "well": f"p{p}w{w}"}
            for p in range(8) for day in ("d1", "d2") for w in range(3) for _ in range(5 if day == "d1" else 3)]
    t = pl.DataFrame(rows)
    for seed in range(10):
        split, fold, problems = splits.assign(t, "plate", 0.0, None, 0.3, ["day"], ["day"], seed=seed)
        df = t.with_columns(pl.Series("split", split.astype(str)), pl.Series("fold", fold))
        per = df.group_by("plate").agg(pl.col("split").n_unique(), pl.col("fold").n_unique())
        assert (per["split"] == 1).all() and (per["fold"] == 1).all(), seed
        assert not [p for p in problems if "spans several splits" in p]
        assert set(df["split"]) == {"train", "test"}


def test_split_and_folds_are_quick_on_many_cells() -> None:
    """20,000 cells, each its own group (the default), in 4 strata: the steps work on per-group tables, so this
    takes about 0.2 s. (Steps that pass over all cells once per group grow with the square of the number of cells
    and take several seconds here.)"""
    import time
    import numpy as np
    rng = np.random.default_rng(0)
    n = 20_000
    t = pl.DataFrame({"day": rng.integers(0, 4, n), "plate": rng.integers(0, 12, n)})
    start = time.perf_counter()
    split, fold, problems = splits.assign(t, None, 0.1, None, 0.2, ["day"], ["day", "plate"], seed=0)
    assert time.perf_counter() - start < 2
    assert problems == [] and abs((split == "holdout").mean() - 0.1) < 0.01
    assert abs((split == "test").mean() - 0.18) < 0.02                  # 20% of the 90% not held out
    tr = pl.DataFrame({"day": t["day"], "plate": t["plate"], "fold": fold})
    counts = tr.filter(pl.Series(split == "train")).group_by("day", "plate", "fold").len()
    assert counts.height == 4 * 12 * 2 and cast(int, counts["len"].max()) - cast(int, counts["len"].min()) < 60  # ints


def test_holdout_by_needs_holdout() -> None:
    """--holdout-by without --holdout would be silently ignored: the command line refuses it."""
    import pytest
    from template_mc import cli
    ap = cli.parser()
    a = ap.parse_args(["split", "settings.toml", "--out", "new.tsv", "--holdout-by", "embryo"])
    with pytest.raises(SystemExit):
        cli.check_options(ap, a)
