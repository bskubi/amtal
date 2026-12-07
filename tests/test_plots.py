"""Tests of the UMAP plots (plots.py)."""
import numpy as np
import polars as pl
import pytest

from template_mc import pipeline

from template_mc.io import plots
from template_mc.io.settings import load
import fake


def test_run_writes_one_plot_per_chosen_column(tmp_path) -> None:
    path = fake.make(tmp_path, n_cells=96)
    path.write_text(path.read_text().replace("clusters = 4\n",
                                             'clusters = 4\numap = true\numap_colors = ["TimePoint", "plate", "calls:log"]\n'))
    s = load(path)
    pipeline.run(pipeline.Context(s, log=lambda _: None))
    out = s.run.runs / s.run.name / "umap"
    assert sorted(p.name for p in out.glob("*.png")) == ["umap_TimePoint.png", "umap_calls.png", "umap_plate.png"]
    calls = (out / "umap_calls_caption.txt").read_text()
    assert "holdout cells not shown" in calls and "colour: calls" in calls
    assert "colour: plate, 8 values" in (out / "umap_plate_caption.txt").read_text()


def test_many_categories_pool_the_smallest_and_holdout_is_left_out(tmp_path) -> None:
    rng = np.random.default_rng(0)
    n = 600
    t = pl.DataFrame({"umap_x": rng.normal(size=n), "umap_y": rng.normal(size=n),
                      "well": [f"w{i % 30}" for i in range(n)], "depth": rng.lognormal(8, 1.5, n),
                      "split": ["holdout" if i % 7 == 0 else "test" for i in range(n)]})
    plots.umap_panels(t, ["well", "depth"], tmp_path, "toy", "split")
    well = (tmp_path / "umap_well_caption.txt").read_text()
    assert "30 values" in well and "the 11 smallest pooled as other" in well and "(514; holdout" in well
    assert "log scale" in (tmp_path / "umap_depth_caption.txt").read_text()
    with pytest.raises(AssertionError, match="no columns"):
        plots.umap_panels(t, ["nope"], tmp_path, "toy", "split")
    with pytest.raises(AssertionError, match="no split column 'role'"):      # a named split column must exist
        plots.umap_panels(t, ["well"], tmp_path, "toy", "role")


def test_umap_colors_needs_umap(tmp_path) -> None:
    path = fake.make(tmp_path, n_cells=8)
    path.write_text(path.read_text().replace("clusters = 4\n", 'clusters = 4\numap_colors = ["plate"]\n'))
    with pytest.raises(AssertionError, match="needs umap = true"):
        load(path)


def test_kind_and_scale_can_be_chosen(tmp_path) -> None:
    from template_mc.io.settings import UmapColor, umap_color
    assert umap_color("calls:log") == UmapColor("calls", "auto", "log")
    assert umap_color("TimePoint:categorical") == UmapColor("TimePoint", "categorical", "auto")
    assert umap_color("level:linear:continuous") == UmapColor("level", "continuous", "linear")
    assert umap_color({"column": "plate", "kind": "categorical"}) == UmapColor("plate", "categorical", "auto")
    with pytest.raises(AssertionError, match="not categorical"):
        umap_color("plate:categorical:log")
    with pytest.raises(AssertionError, match="neither a kind"):
        umap_color("calls:logarithmic")
    with pytest.raises(AssertionError, match="at most one kind"):          # contradictory options, not first-wins
        umap_color("calls:log:linear")
    with pytest.raises(AssertionError, match="at most one kind"):
        umap_color("calls:continuous:categorical")
    assert umap_color("calls:auto:log") == UmapColor("calls", "auto", "log")
    rng = np.random.default_rng(0)
    n = 300
    t = pl.DataFrame({"umap_x": rng.normal(size=n), "umap_y": rng.normal(size=n),
                      "depth": rng.lognormal(8, 1.5, n), "shift": rng.normal(size=n),
                      "day": rng.choice([10.5, 9.5, 12.5], n), "well": [f"w{i % 5}" for i in range(n)]})
    plots.umap_panels(t, ["depth:linear", "shift:log", "day:continuous", "well"], tmp_path, "toy", None)
    cap = lambda c: (tmp_path / f"umap_{c}_caption.txt").read_text()            # noqa: E731
    assert "on a linear scale" in cap("depth")                                   # auto would have chosen log
    assert "on a log scale" in cap("shift") and "with a value of 0 or below cannot be placed" in cap("shift")
    assert "colour: day on a linear scale" in cap("day")
    with pytest.raises(AssertionError, match=r"columns \['day'\] named more than once"):   # one file per column
        plots.umap_panels(t, ["day", "day:continuous"], tmp_path, "toy", None)
    plots.umap_panels(t, ["day"], tmp_path, "toy", None)
    assert "3 values, one colour each, in increasing order" in cap("day")
    with pytest.raises(AssertionError, match="needs a numeric column"):
        plots.umap_panels(t, ["well:continuous"], tmp_path, "toy", None)
