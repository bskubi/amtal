"""Tests of sweeps (sweep.py) on the fake atlas: tree choices and their order, the grid's order, the tiers,
trees-only and full sweeps."""
import json
from pathlib import Path

import polars as pl
import pytest

import fake
from template_mc.judge import sweep
from template_mc.io.settings import load


def trees(section: str) -> str:
    return "[sweep.slow.trees]\n" + section + "\n"


def sweep_settings(tmp_path: Path, sweep_section: str) -> Path:
    """The fake atlas with three sources: lineage (drop_unlabeled: the lineage regions), blocks (50 kb) and away
    (drop_unlabeled: 10 kb regions that never meet the lineage regions)."""
    settings = fake.make(tmp_path, n_cells=192)
    with open(tmp_path / "lineage.bed", "w") as f:
        for c in fake.CHROMS:
            for a in range(0, fake.LENGTH, 30_000):
                f.write(f"{c}\t{a}\t{a + 10_000}\tlineage\n")
    with open(tmp_path / "away.bed", "w") as f:
        for c in fake.CHROMS:
            for a in range(10_000, fake.LENGTH, 30_000):
                f.write(f"{c}\t{a}\t{a + 10_000}\taway\n")
    (tmp_path / "blocks.bed").write_text("".join(f"{c}\t{a}\t{a + 50_000}\tb{(a // 50_000) % 3}\n"
                                                 for c in fake.CHROMS for a in range(0, fake.LENGTH, 50_000)))
    text = settings.read_text().replace('region_sets = "windows.bed"\n', "") + f"""
[tree]
order = ["lineage", "blocks"]
min_cgs = 200
[tree.sources.lineage]
drop_unlabeled = true
file = "lineage.bed"
[tree.sources.blocks]
file = "blocks.bed"
[tree.sources.away]
drop_unlabeled = true
file = "away.bed"

[sweep]
{sweep_section}
"""
    path = tmp_path / "sweep.toml"
    path.write_text(text)
    return path


def test_combinations(tmp_path) -> None:
    s = load(sweep_settings(tmp_path, trees("max_sources = 2")))
    # default priority: [tree] order (lineage, blocks), then away; sets of 1 and 2 sources: 3 + 3
    assert sweep.combinations(s) == [("lineage",), ("blocks",), ("away",), ("lineage", "blocks"),
                                     ("lineage", "away"), ("blocks", "away")]
    s = load(sweep_settings(tmp_path, trees('priority = ["away", "blocks", "lineage"]\nmin_sources = 2')))
    assert sweep.combinations(s) == [("away", "blocks"), ("away", "lineage"), ("blocks", "lineage"),
                                     ("away", "blocks", "lineage")]
    s = load(sweep_settings(tmp_path, trees('ordered = false\nsources = ["lineage", "blocks"]')))
    assert sweep.combinations(s) == [("lineage",), ("blocks",), ("lineage", "blocks"), ("blocks", "lineage")]
    assert sweep.plan_text(s).startswith("4 variants; 4 new model fits")
    with pytest.raises(AssertionError, match="min_sources"):
        load(sweep_settings(tmp_path, trees("min_sources = 3\nmax_sources = 2")))
    with pytest.raises(AssertionError, match="priority must rank"):
        load(sweep_settings(tmp_path, trees('priority = ["lineage"]')))


def test_tree_choices_start_with_the_settings_tree_then_the_farthest(tmp_path) -> None:
    s = load(sweep_settings(tmp_path, trees("max_sources = 2")))
    order = sweep.tree_choices(s)
    assert order[:2] == [("lineage", "blocks"), ("away",)]          # the settings' own tree, then nothing shared
    assert sorted(order) == sorted(sweep.combinations(s)) and len(set(order)) == len(order)
    assert sweep.tree_choices(s) == order                             # the same order every time (seed)
    assert sweep.tree_distance(("a", "b"), ("b", "a")) == 0.25 and sweep.tree_distance(("a",), ("b",)) == 1.25


def test_variants_run_every_design_and_the_fast_grid_before_the_next_slow_choice(tmp_path) -> None:
    section = trees('sources = ["lineage", "blocks"]\nmax_sources = 1') + """
[sweep.slow]
pseudogroups = [10, 12]
[[sweep.slow.designs]]
name = "plate"
keep = ["TimePoint"]
remove = ["plate"]
[[sweep.slow.designs]]
name = "none"
keep = ["TimePoint"]
[sweep.fast]
agreement_power = [0.5, 1.0]
"""
    s = load(sweep_settings(tmp_path, section))
    vs = sweep.variants(s)
    assert len(vs) == 2 * 2 * 2 * 2
    assert vs[0].tree is not None, "the trees are swept"
    first = vs[0].tree[0]          # the settings' own tree is not a choice here: the first is drawn by the seed
    assert [v.settings.run.name for v in vs[:4]] == [
        f"default__{first}__plate__pseudogroups=10__agreement_power=0.5",
        f"default__{first}__plate__pseudogroups=10__agreement_power=1",
        f"default__{first}__none__pseudogroups=10__agreement_power=0.5",
        f"default__{first}__none__pseudogroups=10__agreement_power=1"]
    assert {v.tree for v in vs[:8]} == {(first,)} and {v.tree for v in vs[8:]} == {(({"lineage", "blocks"} - {first}).pop(),)}
    assert vs[4].slow == {"pseudogroups": 12} and vs[3].slow == {"pseudogroups": 10}
    v = vs[2].settings
    assert v.design.remove == () and v.method.pseudogroups == 10 and v.method.agreement_power == 0.5
    assert vs[0].row()["remove"] == "plate"


@pytest.mark.parametrize("section, message", [
    ("[sweep.slow]\nagreement_power = [0.5]", "a fast setting: put it in \\[sweep.fast\\]"),
    ("[sweep.fast]\npseudogroups = [10]", "a slow setting: put it in \\[sweep.slow\\]"),
    ("[sweep.fast]\nbin_bp = [400]", "not a setting that can be swept here"),
    ("sources = [\"lineage\"]", "unknown settings \\['sources'\\]"),
    ("[[sweep.slow.designs]]\nname = \"x\"\nkeep = [\"plate\"]\nremove = [\"plate\"]", "both kept and removed"),
])
def test_sweep_settings_are_checked(tmp_path, section, message) -> None:
    with pytest.raises(AssertionError, match=message):
        load(sweep_settings(tmp_path, section))


def test_trees_only_sweep(tmp_path) -> None:
    s = load(sweep_settings(tmp_path, trees("min_sources = 2\nmax_sources = 2\nordered = false")))
    out = sweep.run(s, trees_only=True, genome="hg38", log=lambda _: None)
    t = pl.read_csv(out / "trees.tsv", separator="\t")
    by = {r["variant"]: r for r in t.iter_rows(named=True)}
    assert by["default__lineage+blocks"]["region_sets"] == 3
    assert by["default__lineage+away"]["region_sets"] == 0                        # drop_unlabeled sources never meet
    assert (tmp_path / "runs" / "default__blocks+away" / "tree" / "hub.txt").exists()
    # its record, for template-mc clean: trees.json, not sweep.json (a plain sweep's record)
    trees_record = json.loads((out / "trees.json").read_text())["variants"]
    assert {v["stages"]["tree"] for v in trees_record.values()} == set(t["tree_key"])
    assert not (out / "sweep.json").exists()


def test_full_sweep_shares_the_slow_stages(tmp_path) -> None:
    # both orders of the two sources (each source alone would be one tree level; lineage alone is a single region set,
    # whose region-set values carry no spread, so k-means finds one pseudogroup and the model stops)
    section = trees('sources = ["lineage", "blocks"]\nmin_sources = 2\nmax_sources = 2\nordered = false') + \
        "[sweep.fast]\nagreement_power = [0.5, 1.0]\n"
    s = load(sweep_settings(tmp_path, section))
    plan = sweep.plan_table(s)
    assert plan["new model fits"].to_list() == [1, 0, 1, 0]                  # the fast grid reuses the templates
    logs: list[str] = []
    out = sweep.run(s, log=logs.append)
    t = pl.read_csv(out / "variants.tsv", separator="\t", infer_schema_length=0)        # as written: text
    assert t["fast agreement_power"].to_list() == ["0.5", "1", "0.5", "1"]
    for name in t["run"]:
        assert (tmp_path / "runs" / name / "cells.tsv").exists()
    assert sum(x.startswith("calls: done before") for x in logs) == 3          # the calls are read once
    assert sum(x.startswith("model: done before") for x in logs) == 2          # each tree's templates made once
    assert sweep.plan_table(s)["new model fits"].sum() == 0                    # all made: nothing left to fit


def test_benchmarked_sweep_records_each_variant_and_goes_on_past_a_failure(tmp_path) -> None:
    from template_mc.judge import benchmark
    from test_benchmark import benchmark_settings
    s = benchmark_settings(tmp_path, "seed_floor = false")
    s.path.write_text(s.path.read_text().replace('scripts = ["mine.py", "broken.py"]\n', "") + """
[sweep]
[[sweep.slow.designs]]
name = "plate"
keep = ["TimePoint"]
remove = ["plate"]
[[sweep.slow.designs]]
name = "typo"
keep = ["TimePont"]
[sweep.fast]
clusters = [3, 4]
""")
    s = load(s.path)
    out = benchmark.run(s, log=lambda _: None)
    v = pl.read_csv(out / "variants.tsv", separator="\t", infer_schema_length=0)
    assert v["role"].to_list() == ["base"] + ["variant"] * 4
    status = dict(zip(v["run"], v["status"]))
    assert status["default__plate__clusters=3"] == "judged" and status["default__plate__clusters=4"] == "judged"
    assert status["default__typo__clusters=3"].startswith("failed") and "TimePont" in status["default__typo__clusters=3"]
    wide = pl.read_csv(out / "summary.tsv", separator="\t")
    assert {"default", "default__plate__clusters=3", "default__plate__clusters=4"} <= set(wide.columns)


def test_close_values_get_different_names(tmp_path) -> None:
    """Swept numbers are written in full when %g would round them, so two values never share a variant name."""
    s = load(sweep_settings(tmp_path, "[sweep.fast]\nagreement_power = [0.1234561, 0.1234564, 1.0, 0.5]"))
    names = [v.settings.run.name for v in sweep.variants(s)]
    assert names == ["default__agreement_power=0.1234561", "default__agreement_power=0.1234564",
                     "default__agreement_power=1", "default__agreement_power=0.5"]


def test_sample_tags_never_round(tmp_path) -> None:
    """Fractions are written like swept values: two fractions that %g would round alike get different names."""
    import dataclasses
    s = load(sweep_settings(tmp_path, "train_fraction = 0.5\ntest_fraction = 0.5"))
    assert sweep.sample_tag(s) == "__sample0.5"
    assert s.sweep is not None, "the settings have a [sweep]"
    tags = {sweep.sample_tag(dataclasses.replace(s, sweep=dataclasses.replace(s.sweep, train_fraction=f)))
            for f in (0.1234561, 0.1234564)}
    assert tags == {"__sample0.1234561-0.5", "__sample0.1234564-0.5"}


def test_a_design_can_unset_fit_within_and_fit_on(tmp_path) -> None:
    """A sweep design keeps [design]'s fit_within and fit_on unless it sets them; an empty text unsets them (so a
    design may then also remove the former fit_within column)."""
    s = load(sweep_settings(tmp_path, """
[[sweep.slow.designs]]
name = "inherits"
keep = ["TimePoint"]
remove = ["plate"]
[[sweep.slow.designs]]
name = "one block"
keep = ["TimePoint"]
remove = ["plate", "Prep"]
fit_within = ""
fit_on = ""
"""))
    by = {v.design.name: v.settings.design for v in sweep.variants(s) if v.design is not None}   # (every one here)
    assert (by["inherits"].fit_within, by["inherits"].fit_on) == ("Prep", "sample_type = 'embryo'")
    assert (by["one block"].fit_within, by["one block"].fit_on) == (None, None)


def test_clean_keeps_every_recorded_stage(tmp_path) -> None:
    """template-mc clean keeps the stages of run folders, plain sweeps (sweep.json), --trees-only sweeps (trees.json,
    which a plain sweep never overwrites) and trees whose browser files are in a run folder (tree_key.txt, written
    by template-mc tree alone)."""
    from template_mc import cli
    runs = tmp_path / "runs"
    for folder, name, text in (
            ("a", "run.json", {"stages": {"tree": "k1", "calls": "k2"}}),
            ("x__sweep", "sweep.json", {"variants": {"x__v": {"stages": {"model": "k3"}}}}),
            ("x__sweep", "trees.json", {"variants": {"x__t": {"sources": ["s"], "stages": {"tree": "k4"}}}}),
            ("b/tree", "tree_key.txt", {"tree": "k5", "layout": 4, "genome": None, "sizes": {}})):
        (runs / folder).mkdir(parents=True, exist_ok=True)
        (runs / folder / name).write_text(json.dumps(text) + "\n")
    assert cli.stage_keys(runs) == {"k1", "k2", "k3", "k4", "k5"}
