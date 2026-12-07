"""Tests of the full reruns (benchmark.full) and of spending the holdout (holdout.py) on the fake atlas."""
import json

import polars as pl
import pytest

from template_mc.judge import benchmark

from template_mc.judge import holdout
from template_mc.io.settings import load
from test_benchmark import benchmark_settings


def setup(tmp_path):
    s = benchmark_settings(tmp_path, "")
    cells = pl.read_csv(tmp_path / "cells_mt.tsv", separator="\t")    # some test wells become holdout
    cells.with_columns(split=pl.when((pl.col("split") == "test") & pl.col("plate").str.ends_with("p3"))
                       .then(pl.lit("holdout")).otherwise(pl.col("split"))).write_csv(tmp_path / "cells_mt.tsv",
                                                                                       separator="\t")
    s.path.write_text(s.path.read_text().replace('scripts = ["mine.py", "broken.py"]\n', "") + """
[sweep]
train_fraction = 0.5
test_fraction = 0.5
[sweep.fast]
agreement_power = [0.5, 1.0]
""")
    return load(s.path)


def test_sweep_on_a_fraction_then_full_then_the_holdout_once(tmp_path) -> None:
    s = setup(tmp_path)
    out = benchmark.run(s, log=lambda _: None)
    v = pl.read_csv(out / "variants.tsv", separator="\t")
    assert v["run"].to_list() == ["default__sample0.5", "default__sample0.5__seed1",
                                  "default__sample0.5__agreement_power=0.5", "default__sample0.5__agreement_power=1"]
    # the chosen variant on all cells, with its own seed copy
    full = benchmark.full(s, ["default__sample0.5__agreement_power=1"], log=lambda _: None)
    f = pl.read_csv(full / "variants.tsv", separator="\t")
    assert f["run"].to_list() == ["default", "default__seed1", "default__agreement_power=1",
                                  "default__agreement_power=1__seed1"]
    assert (f["status"] == "judged").all()
    c = pl.read_csv(full / "categories.tsv", separator="\t")
    assert set(c["run"]) == {"default__agreement_power=1"} and (c["no_floor"] == 0).all()
    # the holdout: refused without confirmation, untouched
    with pytest.raises(SystemExit, match="Not confirmed"):
        holdout.run(s, "default__agreement_power=1", log=lambda _: None, ask=lambda _: "yes")
    assert not holdout.marker(s).exists()
    shown: list[str] = []
    out = holdout.run(s, "default__agreement_power=1", confirm=holdout.CONFIRM, log=shown.append)
    assert "What this spends" in shown[0] and "report the holdout values whatever they show" in shown[0]
    record = json.loads(holdout.marker(s).read_text())
    assert record["status"] == "done" and record["runs"] == ["default", "default__agreement_power=1"]
    assert set(record["run status"].values()) == {"judged"} and len(record["run status"]) == 4
    t = pl.read_csv(s.run.runs / "default" / "benchmarks_holdout" / "benchmarks.tsv", separator="\t")
    test = pl.read_csv(s.run.runs / "default" / "benchmarks" / "benchmarks.tsv", separator="\t")
    n = int(pl.read_csv(tmp_path / "cells_mt.tsv", separator="\t")["split"].eq("holdout").sum())
    lab = t.filter(pl.col("metric") == "group: same label ratio")
    assert lab["n"][0] == n and lab["n"][0] != test.filter(pl.col("metric") == "group: same label ratio")["n"][0]
    assert (out / "categories.tsv").exists()
    # and never again while the record exists
    with pytest.raises(SystemExit, match="already spent"):
        holdout.run(s, confirm=holdout.CONFIRM, log=lambda _: None)


def test_the_holdout_keeps_the_settings_pool(tmp_path) -> None:
    import dataclasses
    s = setup(tmp_path)
    assert s.benchmark is not None, "the settings have a [benchmark]"
    r = dataclasses.replace(s, benchmark=dataclasses.replace(s.benchmark, pool=("train",)))
    b = holdout.as_holdout(r).benchmark
    assert b is not None, "as_holdout keeps the [benchmark]"
    assert b.pool == ("train", "holdout")
    assert b.evaluate == ("holdout",)


def test_the_record_says_when_runs_failed(tmp_path, monkeypatch) -> None:
    """A run that fails is recorded in variants.tsv and the others go on; the record then says so."""
    s = setup(tmp_path)
    real = benchmark.judge

    def judge(r, log=print, tag=""):
        if r.run.name.endswith("__seed1"):
            raise RuntimeError("judging broke")
        return real(r, log, tag)
    monkeypatch.setattr(benchmark, "judge", judge)
    holdout.run(s, confirm=holdout.CONFIRM, log=lambda _: None)
    record = json.loads(holdout.marker(s).read_text())
    assert record["status"] == "finished with failures"
    assert record["run status"]["default"] == "judged" and record["run status"]["default__seed1"].startswith("failed")


def test_a_wrong_confirm_stops_at_once(tmp_path) -> None:
    """--confirm with any other text stops before anything is made or recorded, saying the text was wrong."""
    s = setup(tmp_path)
    with pytest.raises(SystemExit, match='--confirm must be exactly "spend the holdout", not \'yes\''):
        holdout.run(s, confirm="yes", log=lambda _: None, ask=lambda _: holdout.CONFIRM)
    assert not holdout.marker(s).exists()


def test_without_a_terminal_it_refuses(tmp_path, monkeypatch) -> None:
    """No terminal to type in (nohup) and no --confirm: it stops untouched and says how to go on."""
    import io
    s = setup(tmp_path)
    monkeypatch.setattr("sys.stdin", io.StringIO(""))               # not a terminal: isatty() is False
    with pytest.raises(SystemExit, match="there is no terminal.*--confirm"):
        holdout.run(s, log=lambda _: None)
    assert not holdout.marker(s).exists()


def test_variant_needs_a_sweep(tmp_path) -> None:
    s = benchmark_settings(tmp_path, "")
    with pytest.raises(AssertionError, match="these settings have no \\[sweep\\]"):
        holdout.run(s, "default__x", confirm=holdout.CONFIRM, log=lambda _: None)
    assert not holdout.marker(s).exists()


def test_the_record_says_when_judging_stopped(tmp_path, monkeypatch) -> None:
    """Judging that dies (here Ctrl-C) leaves the record, with status "stopped: ...": the holdout counts as spent."""
    s = setup(tmp_path)

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt
    monkeypatch.setattr(benchmark, "run_set", interrupted)
    with pytest.raises(KeyboardInterrupt):
        holdout.run(s, confirm=holdout.CONFIRM, log=lambda _: None)
    record = json.loads(holdout.marker(s).read_text())
    assert record["status"] == "stopped: KeyboardInterrupt()" and record["runs"] == ["default"]
    assert record["seed copies"] == ["default__seed1"]
