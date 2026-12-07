"""Tests of metric categories: scores, the per-category summary, re-filing and design warnings (benchmark.py)."""
import math

import polars as pl
import pytest

from template_mc.judge import benchmark
from template_mc.io.settings import load
from test_benchmark import benchmark_settings


def test_scores_are_higher_when_better() -> None:
    s = benchmark.metric_score
    assert s(1.0, "equal") == 0 and s(2.0, "equal") == s(0.5, "equal") == -math.log(2)
    assert s(2.0, "above") == math.log(2) and s(2.0, "below") == -math.log(2)
    assert s(None, "above") is None and s(0.0, "above") is None and s(2.0, None) is None


def test_category_table_counts_against_the_floor() -> None:
    rows = []
    def add(run, cat, metric, target, value):
        rows.append({"run": run, "benchmark": "g", "category": cat, "metric": metric, "target": target,
                     "value": value, "n": 10, "note": ""})
    # technical: m1 equal (base 1.2, seed 1.1, variant 1.0: better by log 1.2 > floor log 1.2 - log 1.1)
    #            m2 equal (base 1.0, seed 1.05, variant 1.02: within the floor)
    # biological: m3 above (base 2, seed 2.2, variant 1.5: worse)
    for run, v1, v2, v3 in (("base", 1.2, 1.0, 2.0), ("seed", 1.1, 1.05, 2.2), ("var", 1.0, 1.02, 1.5)):
        add(run, "technical", "m1", "equal", v1)
        add(run, "technical", "m2", "equal", v2)
        add(run, "biological", "m3", "above", v3)
        add(run, "biological", "m3: observed", None, 0.5)              # not scored
    t = benchmark.category_table(pl.DataFrame(rows), "base", ["seed"], ["var"])
    by = {r["category"]: r for r in t.iter_rows(named=True)}
    assert (by["technical"]["better"], by["technical"]["worse"], by["technical"]["within_floor"]) == (1, 0, 1)
    assert (by["biological"]["better"], by["biological"]["worse"], by["biological"]["metrics"]) == (0, 1, 1)
    assert by["biological"]["median_floors"] == pytest.approx(math.log(1.5 / 2) / math.log(2.2 / 2))
    no_floor = benchmark.category_table(pl.DataFrame(rows), "base", None, ["var"])
    assert no_floor.filter(pl.col("category") == "technical")["within_floor"][0] is None


def test_refiling_warnings_and_the_summaries(tmp_path) -> None:
    s = benchmark_settings(tmp_path, 'categories = {split_cells = "biological"}')
    with pytest.raises(AssertionError, match="no metrics in groups"):
        benchmark.declared(s)                                       # no split cells declared here
    s.path.write_text(s.path.read_text().replace('categories = {split_cells = "biological"}',
                                                 'categories = {labels = "my labels"}'))
    s = load(s.path)
    cats = {d["group"]: d["category"] for d in benchmark.declared(s)}
    assert cats["labels"] == "my labels" and cats["within_unit_mixing"] == "technical"
    assert cats["condition_structure"] == "biological"
    s.path.write_text(s.path.read_text().replace('scripts = ["mine.py", "broken.py"]\n', "") + """
[sweep]
[[sweep.slow.designs]]
name = "keeps plate"
keep = ["TimePoint", "plate"]
""")
    s = load(s.path)
    out = benchmark.run(s, log=lambda _: None)
    v = pl.read_csv(out / "variants.tsv", separator="\t", infer_schema_length=0)
    warn = dict(zip(v["run"], v["design warnings"].fill_null("")))
    assert warn["default__keeps plate"] == "keeps plate, which [benchmark] calls technical (within_unit)"
    assert warn["default"] == ""
    c = pl.read_csv(out / "categories.tsv", separator="\t")
    assert set(c["run"]) == {"default__keeps plate"}               # variants against the base; not the seed copy
    assert {"technical", "biological", "my labels"} <= set(c["category"])
    assert c["within_floor"].is_not_null().all()                    # the seed copy gives floors
    summary = pl.read_csv(out / "summary.tsv", separator="\t")
    assert summary.columns[:4] == ["category", "benchmark", "metric", "target"] and "floor_log" in summary.columns


def test_floors_from_several_seed_copies_and_a_runs_own() -> None:
    """Noise = sd over a run and its seed copies; a difference's floor = sqrt(noise_base^2 + noise_run^2), the run's
    noise taken equal to the base's when it has no copies of its own."""
    import numpy as np
    rows = []
    def add(run, value):
        rows.append({"run": run, "benchmark": "g", "category": "biological", "metric": "m", "target": "above",
                     "value": value, "n": 10, "note": ""})
    base = [2.0, 2.2, 1.9, 2.1]                                       # the base and three seed copies
    for name, v in zip(["base", "s1", "s2", "s3"], base):
        add(name, v)
    add("var", 2.6)
    add("own", 2.6)
    add("own_s1", 4.5)                                                # a noisy run of its own
    t = benchmark.category_table(pl.DataFrame(rows), "base", ["s1", "s2", "s3"], ["var", "own"],
                                 {"own": ["own_s1"]})
    nb = np.log(base).std(ddof=1)
    nr = np.log([2.6, 4.5]).std(ddof=1)
    d = np.log(2.6) - np.log(2.0)
    by = {r["run"]: r for r in t.iter_rows(named=True)}
    assert by["var"]["median_floors"] == pytest.approx(d / (np.sqrt(2) * nb)) and by["var"]["better"] == 1
    assert by["own"]["median_floors"] == pytest.approx(d / np.hypot(nb, nr)) and by["own"]["within_floor"] == 1
    one = benchmark.category_table(pl.DataFrame(rows), "base", ["s1"], ["var"])     # one copy: |base - seed|
    assert one["median_floors"][0] == pytest.approx(d / abs(np.log(2.2) - np.log(2.0)))


def test_noise_is_measured_on_log_value_for_equal_targets() -> None:
    """Target equal: seed values on either side of 1 (log v = +0.01 and -0.01) are noisy in log v (floor 0.02), even
    though their scores -|log v| are equal. A variant at log v = 0.012 is within that floor, not worse."""
    rows = [{"run": run, "benchmark": "g", "category": "technical", "metric": "m", "target": "equal",
             "value": math.exp(lv), "n": 10, "note": ""}
            for run, lv in (("base", 0.01), ("seed", -0.01), ("var", 0.012))]
    t = benchmark.category_table(pl.DataFrame(rows), "base", ["seed"], ["var"]).row(0, named=True)
    assert (t["better"], t["worse"], t["within_floor"]) == (0, 0, 1)
    assert t["median_floors"] == pytest.approx(-0.002 / 0.02)
    # summary.tsv's floor is on the same scale: sqrt(2) x the sd of log v over the base and its seed copy
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as d:
        benchmark.write_summaries(pl.DataFrame(rows), Path(d), "base", ["seed"], ["var"], {})
        assert pl.read_csv(Path(d) / "summary.tsv", separator="\t")["floor_log"][0] == pytest.approx(0.02, abs=1e-4)


def test_seed_copies_are_judged_runs(tmp_path) -> None:
    """A seed copy is named by its number, whatever the base's seed; its seed is the base's + that number."""
    s = benchmark_settings(tmp_path, "seed_copies = 3")
    runs = benchmark.judged_runs(s)
    assert [row["run"] for _, row in runs] == ["default", "default__seed1", "default__seed2", "default__seed3"]
    assert [r.run.seed for r, _ in runs] == [0, 1, 2, 3]
    s5 = benchmark.renamed(s, "", seed=5)
    assert [(r.run.name, r.run.seed) for r in benchmark.seed_copies(s5, 2)] == [("default__seed1", 6),
                                                                               ("default__seed2", 7)]


def rows_of(values: dict[str, dict[str, float]], target: str = "above") -> pl.DataFrame:
    """A benchmarks.tsv-like table: {run: {metric: value}}, every metric in category "c"."""
    return pl.DataFrame([{"run": run, "benchmark": "g", "category": "c", "metric": m, "target": target,
                          "value": v, "n": 10, "note": ""} for run, ms in values.items() for m, v in ms.items()])


def test_zero_floor_counts_any_difference() -> None:
    """Base and seed copy equal: the floor is exactly 0, so a tiny difference is better (or worse), and the metric is
    left out of median_floors (no division by 0)."""
    t = benchmark.category_table(rows_of({"base": {"m": 2.0}, "seed": {"m": 2.0}, "var": {"m": 2.0 * (1 + 1e-9)}}),
                                 "base", ["seed"], ["var"]).row(0, named=True)
    assert (t["better"], t["worse"], t["within_floor"], t["no_floor"]) == (1, 0, 0, 0)
    assert t["median_floors"] is None


def test_a_missing_own_seed_value_falls_back_to_the_base_noise() -> None:
    """A variant with its own seed copy whose value for a metric is missing has no noise of its own there: its floor
    is the base's noise taken twice, sqrt(2) x noise_base, as for a variant without copies."""
    import numpy as np
    values = {"base": {"m": 2.0, "k": 1.5}, "seed": {"m": 2.2, "k": 1.6}, "var": {"m": 2.6, "k": 1.5},
              "var_s1": {"k": 3.0}}                                    # its copy has no value for m
    t = benchmark.category_table(rows_of(values), "base", ["seed"], ["var"], {"var": ["var_s1"]})
    nb = abs(np.log(2.2) - np.log(2.0)) / np.sqrt(2)                   # sd of two values
    floor_m = np.sqrt(2) * nb
    nr_k = abs(np.log(3.0) - np.log(1.5)) / np.sqrt(2)
    floor_k = np.hypot(abs(np.log(1.6) - np.log(1.5)) / np.sqrt(2), nr_k)
    ratios = sorted([(np.log(2.6) - np.log(2.0)) / floor_m, 0.0 / floor_k])
    assert t["median_floors"][0] == pytest.approx(np.median(ratios))


def test_no_floor_when_the_base_copy_lacks_a_metric() -> None:
    """A metric the base's seed copy has no value for has no floor: counted in no_floor, not as better or worse."""
    values = {"base": {"m": 2.0, "k": 1.5}, "seed": {"m": 2.2}, "var": {"m": 2.1, "k": 3.0}}
    t = benchmark.category_table(rows_of(values), "base", ["seed"], ["var"]).row(0, named=True)
    assert (t["metrics"], t["no_floor"], t["better"], t["within_floor"]) == (2, 1, 0, 1)


def test_summary_runs_leave_out_other_methods_seed_copies(tmp_path) -> None:
    """write_summaries with summary_runs (collect): summary.tsv has a column per listed run only, and categories.tsv
    still uses the left-out seed copies for the floors."""
    values = {"base": {"m": 2.0}, "base__seed1": {"m": 2.2}, "other": {"m": 2.6}, "other__seed1": {"m": 2.5}}
    benchmark.write_summaries(rows_of(values), tmp_path, "base", ["base__seed1"], ["other"],
                              {"other": ["other__seed1"]}, summary_runs=["base", "other", "base__seed1"])
    summary = pl.read_csv(tmp_path / "summary.tsv", separator="\t")
    assert summary.columns[:4] == ["category", "benchmark", "metric", "target"]
    assert sorted(summary.columns[4:]) == ["base", "base__seed1", "floor_log", "other"]     # no other__seed1
    c = pl.read_csv(tmp_path / "categories.tsv", separator="\t")
    assert c["run"].to_list() == ["other"] and c["no_floor"][0] == 0


def test_no_stale_categories_when_the_base_has_no_results(tmp_path) -> None:
    """A categories.tsv from an earlier call is removed when the base has no results now (it failed)."""
    (tmp_path / "categories.tsv").write_text("run\tcategory\nold\tc\n")
    benchmark.write_summaries(rows_of({"var": {"m": 2.0}}), tmp_path, "base", [], ["var"], {}, log=lambda _: None)
    assert (tmp_path / "summary.tsv").exists() and not (tmp_path / "categories.tsv").exists()


def test_run_set_removes_stale_summaries_when_nothing_is_judged(tmp_path, monkeypatch) -> None:
    """When every run fails, run_set leaves variants.tsv only: an earlier invocation's benchmarks.tsv, summary.tsv and
    categories.tsv would otherwise look current."""
    s = benchmark_settings(tmp_path, "seed_floor = false")
    out = tmp_path / "set"
    out.mkdir()
    for f in benchmark.SUMMARIES:
        (out / f).write_text("old\n")

    def fail(r, log=print):
        raise RuntimeError("no run today")
    monkeypatch.setattr(benchmark, "ensure", fail)
    rows = benchmark.run_set(benchmark.judged_runs(s), out, log=lambda _: None)
    assert rows[0]["status"].startswith("failed") and rows[0]["role"] == benchmark.BASE
    assert sorted(p.name for p in out.iterdir()) == ["variants.tsv"]


def test_run_lists_carry_roles_and_copies(tmp_path) -> None:
    """with_seed_copies: the base, its copies, then each variant followed by its own copies, each row naming its role
    and the run it copies; Roles reads them back."""
    s = benchmark_settings(tmp_path, "seed_copies = 2")
    base = benchmark.renamed(s, "")
    v = benchmark.renamed(s, "__v", seed=4)
    runs = benchmark.with_seed_copies(base, [(v, {"run": "ignored", "tree": "t"})], 2, 1)
    rows = [row for _, row in runs]
    assert [(r["run"], r["role"], r["copy of"]) for r in rows] == [
        ("default", "base", ""), ("default__seed1", "seed floor", "default"),
        ("default__seed2", "seed floor", "default"),
        ("default__v", "variant", ""), ("default__v__seed1", "variant seed", "default__v")]
    assert rows[3]["tree"] == "t" and [r.run.seed for r, _ in runs] == [0, 1, 2, 4, 5]
    roles = benchmark.Roles.of(rows)
    assert roles == benchmark.Roles("default", ["default__seed1", "default__seed2"],
                                    {"default__v": ["default__v__seed1"]})
