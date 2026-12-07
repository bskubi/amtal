"""Tests of the label deviations (deviations.py) and their neighbour metrics on the fake atlas."""
from pathlib import Path
from typing import cast

import numpy as np
import polars as pl
import pytest

from template_mc.judge import benchmark

from template_mc.judge import deviations

from template_mc.judge import declare, metrics, report

from template_mc import pipeline
from template_mc.run_reader import ModelBins
from template_mc.io.settings import load
from test_benchmark import benchmark_settings
import fake


def label_bed(folder) -> Path:
    """The fake's 10 kb regions by what they hold: lineage (r % 3 == 0), subtype (r % 6 == 1), flat (the rest)."""
    rows = []
    for c in fake.CHROMS:
        for r in range(fake.LENGTH // 10_000):
            kind = "lineage" if r % 3 == 0 else "subtype" if r % 6 == 1 else "flat"
            rows.append(f"{c}\t{r * 10_000}\t{(r + 1) * 10_000}\t{kind}\n")
    (folder / "kinds.bed").write_text("".join(rows))
    return folder / "kinds.bed"


def small_bins() -> ModelBins:
    """Two chromosomes. chr1: CGs at 10, 20, 60, 150, 160, 300 in bins 0 (10, 20), 1 (60), 2 (150, 160), 3 (300);
    chr2: CGs at 5 (bin 4) and 50 (no bin: a window the run does not see)."""
    return ModelBins(["chr1", "chr2"], np.array([0, 0, 0, 0, 1]), np.array([10, 60, 150, 300, 5]),
                     {"chr1": np.array([10, 20, 60, 150, 160, 300]), "chr2": np.array([5, 50])},
                     np.array([0, 0, 1, 2, 2, 3, 4, -1]))


def test_a_bin_belongs_to_every_region_one_of_its_cgs_lies_in() -> None:
    """A bin belongs to a region when one of its CGs lies in it (start <= position < end), even a small region inside
    a bin that starts before the region."""
    regions = pl.DataFrame({"chrom": ["chr1", "chr1", "chr1", "chr2", "chr3"], "start": [15, 155, 61, 0, 0],
                            "end": [25, 156, 150, 100, 10]})
    region, bin_ = small_bins().region_bins(regions)
    # region 0 (15-25) holds CG 20 of bin 0, which starts at 10, before it; region 1 (155-156) holds no CG; region 2
    # (61-150) ends where CG 150 starts (end excluded); region 3 holds chr2's CG 5 (bin 4) and 50 (no bin); region 4 is
    # on a chromosome the run does not use
    assert list(zip(region.tolist(), bin_.tolist())) == [(0, 0), (3, 4)]


def test_membership_lets_a_bin_be_under_several_labels(tmp_path) -> None:
    (tmp_path / "a.bed").write_text("chr1\t0\t100\tx\nchr1\t50\t200\ty z\nchr2\t0\t10\tx\n")
    cols, indptr, indices, table = deviations.membership([str(tmp_path / "a.bed")], small_bins())
    assert cols == [("a", "x"), ("a", "y_z"), ("a", "all")]
    of = [sorted(indices[indptr[b]:indptr[b + 1]].tolist()) for b in range(5)]
    assert of == [[0, 2], [0, 1, 2], [1, 2], [], [0, 2]]
    # x: regions 0-100 (CGs 10, 20, 60) and chr2 0-10 (CG 5); y z: 50-200 (CGs 60, 150, 160)
    assert table["region_cgs"].to_list() == [4, 3, 6] and table["bins"].to_list() == [3, 2, 4]
    assert table["regions"].to_list() == [2, 1, 3]


@pytest.mark.parametrize("text, error, message", [
    ("", ValueError, "no data lines"),
    ("chr1\t0\t10\ta b\nchr1\t20\t30\ta_b\n", AssertionError, "become"),
    ("chr1\t0\t10\tall\n", AssertionError, "reserved")])
def test_bad_labels_stop(tmp_path, text: str, error: type, message: str) -> None:
    """An empty file stops (bed.read); so do two labels that become the same column name, and the label "all"."""
    (tmp_path / "bad.bed").write_text(text)
    with pytest.raises(error, match=message):
        deviations.labels_of(tmp_path / "bad.bed")


def test_deviations_follow_the_lineages(tmp_path) -> None:
    kinds = label_bed(tmp_path)
    s = benchmark_settings(tmp_path, f'deviations = ["{kinds.name}"]\ndeviations_min_calls = 10')
    benchmark.run_and_judge(pipeline.Context(s, log=lambda _: None))            # runs and judges (benchmark.judge)
    t = pl.read_csv(s.run.runs / s.run.name / "benchmarks" / "benchmarks.tsv", separator="\t")
    v = {m: x for m, x in t.select("metric", "value").iter_rows()}
    # neighbours share a cell's departure under the lineage regions far more than under the flat ones
    assert v["kinds lineage: deviation difference ratio"] < 0.5
    assert v["kinds lineage: deviation difference ratio"] < v["kinds flat: deviation difference ratio"]
    assert v["kinds: same top hypo label ratio"] > 1.2
    # the columns: lineage 1 (fake group l3, l4) is hypomethylated under the lineage regions, lineage 0 hyper
    d = pl.read_csv(s.run.runs / s.run.name / "deviations" / "deviations.tsv", separator="\t")
    cells = pl.read_csv(s.run.runs / s.run.name / "cells.tsv", separator="\t")
    j = d.join(cells.select(s.data.h5, s.data.dataset, "group"), on=[s.data.h5, s.data.dataset])
    lin1 = j["group"].is_in(["l3", "l4"])
    # (casts: the mean of a float or boolean column with rows is a float)
    lin1_mean, rest_mean = (cast(float, j.filter(rows)["dev.kinds.lineage"].mean()) for rows in (lin1, ~lin1))
    assert lin1_mean < -0.2 < 0.1 < rest_mean
    assert cast(float, (j.filter(lin1)["top_hypo.kinds"] == "lineage").mean()) > 0.9
    # n under "all" is every call under any label; the fake's labels tile the genome, so here every call of the cell
    calls = j.join(cells.select(s.data.h5, s.data.dataset, "calls"), on=[s.data.h5, s.data.dataset])
    assert (calls["n.kinds.all"] == calls["calls"]).all()
    labels = pl.read_csv(s.run.runs / s.run.name / "deviations" / "labels.tsv", separator="\t")
    assert labels.filter(pl.col("label") == "all")["cells_covered"][0] == d.height
    # declared metrics see the columns too, and --list shows the built-in ones
    assert any(dd["group"] == "deviations" for dd in benchmark.declared(load(s.path)))


def test_shuffled_copies_keep_each_labels_regions_count(tmp_path) -> None:
    """A shuffled copy has the file's regions, each label with as many of them as before, assigned anew (seed k: the
    same copy every time)."""
    kinds = label_bed(tmp_path)
    srcs = deviations.sources([str(kinds)], shuffles=2)
    assert [(x.name, x.with_all) for x in srcs] == [("kinds", True), ("kinds__shuffled1", False),
                                                     ("kinds__shuffled2", False)]
    real, one = srcs[0].intervals, srcs[1].intervals
    assert real.select("chrom", "start", "end").equals(one.select("chrom", "start", "end"))
    assert sorted(real["label"].to_list()) == sorted(one["label"].to_list())
    assert cast(float, (real["label"] != one["label"]).mean()) > 0.3     # cast: a boolean column's mean
    assert deviations.sources([str(kinds)], shuffles=1)[1].intervals.equals(one)
    cols, _, _, table = deviations.membership(srcs, small_bins())
    assert ("kinds", "all") in cols and ("kinds__shuffled1", "all") not in cols


def contrast_rows(labels: list[str], shuffles: int, values: dict[tuple[str, str | None], float]):
    """The metrics of file f and its shuffled copies (declare._deviation_metrics), and their rows for run r with the
    given values: {(metric name, by value of column period or None): value}."""
    decls = [d for k in range(shuffles + 1) for d in declare._deviation_metrics("f", labels, k)]
    rows = [{"run": "r", "category": "biological",
             **report.row(d, None if by is None else "period", by, report.VALUE, values[(d["name"], by)], 10,
                          f"target {d['target']}")}
            for d in decls for by in (None, "early") if (d["name"], by) in values]
    return decls, pl.DataFrame(rows).select("run", *report.COLUMNS)


def test_shuffle_contrasts_divide_by_the_copies_geometric_mean() -> None:
    """Over shuffled = the file's ratio / the geometric mean of its copies'; the plain and copy rows lose their
    target (context); the file's median row is the median over labels."""
    values: dict[tuple[str, str | None], float] = {
        ("f a: deviation difference ratio", None): 0.5, ("f__shuffled1 a: deviation difference ratio", None): 0.8,
              ("f__shuffled2 a: deviation difference ratio", None): 1.25, ("f b: deviation difference ratio", None): 0.9,
              ("f__shuffled1 b: deviation difference ratio", None): 0.9,
              ("f__shuffled2 b: deviation difference ratio", None): 0.9, ("f: same top hyper label ratio", None): 2.0,
              ("f__shuffled1: same top hyper label ratio", None): 1.0,
              ("f__shuffled2: same top hyper label ratio", None): 1.0}
    decls, rows = contrast_rows(["a", "b"], 2, values)
    out = report.shuffle_contrasts(rows, decls, 2)
    v = {m: x for m, x in out.select("metric", "value").iter_rows()}
    assert v["f a: deviation difference ratio over shuffled"] == pytest.approx(0.5)     # 0.8 x 1.25 = 1
    assert v["f b: deviation difference ratio over shuffled"] == pytest.approx(1.0)
    assert v["f: same top hyper label ratio over shuffled"] == pytest.approx(2.0)
    assert v["f: median label deviation difference over shuffled"] == pytest.approx(np.sqrt(0.5))
    scored = out.filter(pl.col("target").is_not_null())["metric"].to_list()
    assert all("over shuffled" in m for m in scored) and len(scored) == 4


def test_real_labels_beat_their_shuffles_on_the_fake(tmp_path) -> None:
    """On the fake atlas the lineage regions carry the lineages' departures, so the real labels' neighbours share
    them far more than shuffled labels' do."""
    kinds = label_bed(tmp_path)
    s = benchmark_settings(tmp_path, f'deviations = ["{kinds.name}"]\ndeviations_min_calls = 10\n'
                                     'deviation_shuffles = 2')
    benchmark.run_and_judge(pipeline.Context(s, log=lambda _: None))
    t = pl.read_csv(s.run.runs / s.run.name / "benchmarks" / "benchmarks.tsv", separator="\t")
    v = {m: x for m, x in t.select("metric", "value").iter_rows()}
    assert v["kinds lineage: deviation difference ratio over shuffled"] < 0.8
    assert v["kinds: median label deviation difference over shuffled"] < 1
    assert t.filter(pl.col("metric") == "kinds lineage: deviation difference ratio")["target"].is_null().all()


def test_shuffle_contrasts_per_by_value() -> None:
    """With [benchmark] by, each by row gets its own contrast and median."""
    values = {("f a: deviation difference ratio", None): 0.5, ("f__shuffled1 a: deviation difference ratio", None): 1.0,
              ("f a: deviation difference ratio", "early"): 0.25,
              ("f__shuffled1 a: deviation difference ratio", "early"): 1.0}
    decls, rows = contrast_rows(["a"], 1, values)
    out = report.shuffle_contrasts(rows, decls, 1)
    v = {m: x for m, x in out.select("metric", "value").iter_rows()}
    assert v["f a: deviation difference ratio over shuffled [period early]"] == pytest.approx(0.25)
    assert v["f: median label deviation difference over shuffled [period early]"] == pytest.approx(0.25)
    assert out.filter(pl.col("metric") == "f a: deviation difference ratio [period early]")["target"].is_null().all()
