"""Tests of the cell fractions ([sweep] train_fraction, test_fraction; cells.py, sweep.base)."""
import numpy as np
import polars as pl
import pytest

from template_mc.io import cells as C

from template_mc import pipeline, stages

from template_mc.judge import sweep
from template_mc.io.settings import load
import fake


def fractions(path, text: str = "train_fraction = 0.5\ntest_fraction = 0.25\n"):
    path.write_text(path.read_text() + "\n[sweep]\n" + text)
    return load(path)


def test_fractions_sample_nested_cells_and_share_the_calls(tmp_path) -> None:
    s = fractions(fake.make(tmp_path, n_cells=192))
    full, half = sweep.base(s, full=True), sweep.base(s)
    assert full.run.name == "default" and half.run.name == "default__sample0.5-0.25"
    a, b = C.read(full), C.read(half)
    assert C.USED not in a.columns                                  # all cells: the table (and keys) as before
    assert s.data.cells is not None, "the fake atlas has a cells table"
    given = pl.read_csv(s.data.cells, separator="\t")                 # the h5 paths as written (relative)
    u = C.unit_numbers(given[s.data.h5].to_list(), given[s.data.dataset].to_list())
    split = b["split"].to_numpy()
    assert np.array_equal(C.used(b), np.where(split == "train", u < 0.5, np.where(split == "test", u < 0.25, True)))
    assert np.array_equal(C.learns(b), (split == "train") & (u < 0.5))
    na, nb = pipeline.plan(full, a), pipeline.plan(half, b)
    assert na["breaks"].key == nb["breaks"].key and na["calls"].key == nb["calls"].key
    assert na["region_embedding"].key != nb["region_embedding"].key
    pipeline.run(pipeline.Context(half, log=lambda _: None))
    t = pl.read_csv(half.run.runs / half.run.name / "cells.tsv", separator="\t")
    status = t["status"].to_numpy()
    assert set(status[~C.used(b)]) == {stages.NOT_SAMPLED}
    assert (status[C.used(b)] == stages.SCORED).mean() > 0.95
    assert C.USED not in t.columns and "fractions used: train 0.5, test 0.25" in \
        (half.run.runs / half.run.name / "summary.txt").read_text()


def test_only_test_fraction_changes_keys_from_the_coefficients_on(tmp_path) -> None:
    s = fractions(fake.make(tmp_path, n_cells=96), "test_fraction = 0.5\n")
    full, part = sweep.base(s, full=True), sweep.base(s)
    assert part.run.name == "default__sample1-0.5"
    na, nb = pipeline.plan(full, C.read(full)), pipeline.plan(part, C.read(part))
    for stage in ("region_embedding", "pseudogroups", "profiles", "model"):
        assert na[stage].key == nb[stage].key
    assert na["coefficients"].key != nb["coefficients"].key


def test_fractions_belong_to_the_sweep(tmp_path) -> None:
    path = fake.make(tmp_path, n_cells=8)
    path.write_text(path.read_text().replace("[design]\n", "[design]\ntrain_fraction = 0.5\n"))
    with pytest.raises(AssertionError, match="\\[design\\]: unknown settings \\['train_fraction'\\]"):
        load(path)


def test_fraction_samples_do_not_follow_linked_data(tmp_path) -> None:
    """The cells' numbers come from the h5 paths as written in the table, so pointing a linked data folder elsewhere
    (the same files on another disk) keeps the samples; "./wells/x" and "wells/x" are the same path."""
    import os
    import shutil
    s = fractions(fake.make(tmp_path, n_cells=48))
    shutil.move(tmp_path / "wells", tmp_path / "disk_a")
    os.symlink(tmp_path / "disk_a", tmp_path / "wells")
    first = C.read(sweep.base(s))
    shutil.copytree(tmp_path / "disk_a", tmp_path / "disk_b")
    os.remove(tmp_path / "wells")
    os.symlink(tmp_path / "disk_b", tmp_path / "wells")
    second = C.read(sweep.base(s))
    assert first[s.data.h5][0] != second[s.data.h5][0]               # the resolved paths differ
    assert np.array_equal(C.used(first), C.used(second)) and not C.used(first).all()
    given = ["wells/P1p0d0w0/P1p0d0w0.h5", "./wells/P1p0d0w0/P1p0d0w0.h5", "/elsewhere/wells/P1p0d0w0/P1p0d0w0.h5"]
    u = C.unit_numbers(given, ["/CG/cell0/1"] * 3)
    assert u[0] == u[1] != u[2] and 0 <= u.min() and u.max() < 1
