"""Tests of the sweep's headway atlas (atlas.py) on the fake atlas: versions, keys, values as the benchmark's
scores, seed copies as replicates, relations, figures, the page; comparisons remembered across rebuilds."""
import math

import polars as pl
import pytest

headway = pytest.importorskip("headway")
pytest.importorskip("template_mc.spec.graphspec")

from headway.atlas import Atlas  # noqa: E402

from template_mc.judge import benchmark

from template_mc.explore import atlas  # noqa: E402
from template_mc.io.settings import load  # noqa: E402
from test_benchmark import benchmark_settings  # noqa: E402

SWEEP = """
[sweep]
train_fraction = 0.5
test_fraction = 0.5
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


@pytest.fixture(scope="module")
def swept(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("atlas")
    s = benchmark_settings(tmp, "seed_copies = 1")
    text = s.path.read_text().replace('scripts = ["mine.py", "broken.py"]\n', "")
    s.path.write_text(text.replace("[outputs]\n", '[outputs]\numap = true\numap_colors = ["TimePoint"]\n') + SWEEP)
    s = load(s.path)
    benchmark.run(s, log=lambda _: None)
    logs: list[str] = []
    out = atlas.build(s, log=logs.append)
    return s, out, logs


def test_versions_keys_and_relations(swept) -> None:
    s, out, _ = swept
    at = Atlas.open(out)
    names = set(at.names)
    variants = {"default__plate__agreement_power=0.5", "default__plate__agreement_power=1",
                "default__none__agreement_power=0.5", "default__none__agreement_power=1"}
    assert names == {"default"} | variants                    # sweep names without the __sample part
    assert at.version("default__none__agreement_power=1")["keys"] == {"design": "none", "agreement_power": 1.0}
    assert at.version("default")["keys"] == {"design": "settings file", "agreement_power": 0.75}
    kinds = {r["id"]: r for r in at.relations}
    assert {m["v"] for m in kinds["sweep"]["members"]} == names and kinds["sweep"]["kind"] == "alternatives"
    assert kinds["sweep_factorial"]["factors"] == ["agreement_power", "design"]
    steps = [r for r in at.relations if r["kind"] == "step"]
    assert {r["members"][1]["v"] for r in steps} == variants   # each variant a step from the base
    assert headway.atlas.Atlas.open(out).validate() == []
    assert (out / "atlas.html").stat().st_size > 10_000


def test_values_are_the_benchmark_scores_with_seed_replicates(swept) -> None:
    s, out, _ = swept
    at = Atlas.open(out)
    (base_result,) = at.results("default")
    t = pl.read_csv(s.run.runs / "default__benchmarks" / "benchmarks.tsv", separator="\t", infer_schema_length=0)
    row = t.filter((pl.col("run") == "default__sample0.5") & (pl.col("metric") == "group: same label ratio")).row(
        0, named=True)
    seed = t.filter((pl.col("run") == "default__sample0.5__seed1") & (pl.col("metric") == "group: same label ratio")
                    ).row(0, named=True)
    key = atlas._slug("labels group: same label ratio")          # the benchmark and metric, as a key
    assert key in {m["key"] for m in at.suite(base_result["suite"])["suite"]["metrics"]}
    reps = base_result["replicates"]["sweep"][key]                       # stored per dataset and metric
    values = base_result["values"]["sweep"][key]
    assert reps == ["seed0", "seed1"]
    assert values[0] == pytest.approx(math.log(float(row["value"])))      # target above: log of the ratio
    assert values[1] == pytest.approx(math.log(float(seed["value"])))
    assert "scalability" not in base_result["values"]                     # a category, not a dataset
    assert "hours" in base_result["values"]["sweep"] and "peak_gb" in base_result["values"]["sweep"]
    assert base_result.get("figures", {}).get("sweep", {}).get("umap_timepoint")


def test_another_tools_results_are_one_more_dataset(swept, tmp_path) -> None:
    """build takes more sources of results (atlas.Source): the base run links them with the sweep, and a run that is
    no version of these settings is left out unless the source says what it is (Source.unknown)."""
    s, out, _ = swept
    folder = tmp_path / "cmp"
    folder.mkdir()
    t = pl.read_csv(s.run.runs / "default__benchmarks" / "benchmarks.tsv", separator="\t", infer_schema_length=0)
    base = t.filter(pl.col("run") == "default__sample0.5").with_columns(run=pl.lit("default"))
    other = base.with_columns(run=pl.lit("somebody_else"))
    pl.concat([base, other]).write_csv(folder / "benchmarks.tsv", separator="\t")
    logs: list[str] = []
    atlas.build(s, [atlas.Source("compared", "compared cells", "Another tool's results.", folder)], log=logs.append)
    assert any("somebody_else" in x and "left out" in x for x in logs)
    (r,) = Atlas.open(out).results("default")
    assert set(r["values"]) == {"sweep", "compared"}                      # the base run links both datasets
    atlas.build(s, log=lambda _: None)                            # the sweep's own atlas again
    (r,) = Atlas.open(out).results("default")
    assert set(r["values"]) == {"sweep"}
