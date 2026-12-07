"""Tests of judging embeddings on the same cells (judging.py) and of the checks on method folders (compare.py), on a
small reference run written by hand: a cells.tsv with cell names, splits, a label and coordinates."""
import numpy as np
import polars as pl
import pytest

from template_mc.judge import benchmark

from template_mc.judge import compare

from template_mc.judge import judging
from template_mc.io.settings import load

SETTINGS = """[data]
reference = "ref.npz"
region_sets = "sets.bed"

[run]
name = "ref"

[benchmark]
neighbours = 5
builtin_metrics = false
partitions = ["halves.bed"]

[[benchmark.metric]]
name = "label"
relation = "same:lab"
target = "above"
category = "biological"

[[benchmark.metric]]
name = "twin"
relation = "twin:halves"
target = "above"
category = "reproducibility"
"""


@pytest.fixture
def ref(tmp_path):
    """The settings and the reference run: 120 cells named 0000 ... 0119 (names that look like numbers), two labels
    that the coordinates separate, about a third of the cells test."""
    rng = np.random.default_rng(0)
    n = 120
    lab = rng.integers(0, 2, n)
    x = rng.normal(size=(n, 2)) + lab[:, None] * 2.0
    (tmp_path / "settings.toml").write_text(SETTINGS)
    (tmp_path / "halves.bed").write_text("chr1\t0\t100\t1\nchr2\t0\t100\t2\n")
    (tmp_path / "runs" / "ref").mkdir(parents=True)
    names = [f"{i:04d}" for i in range(n)]
    pl.DataFrame({"cell_id": names, "h5": "a.h5", "dataset": [f"/CG/c{i}/1" for i in range(n)],
                  "split": np.where(rng.random(n) < 0.35, "test", "train"), "lab": lab,
                  "axis1": x[:, 0], "axis2": x[:, 1]}).write_csv(tmp_path / "runs" / "ref" / "cells.tsv",
                                                                  separator="\t")
    return load(tmp_path / "settings.toml"), names, x


def coordinates(names, x) -> pl.DataFrame:
    return pl.DataFrame({"cell": names, "axis1": x[:, 0], "axis2": x[:, 1]})


def test_names_are_read_as_text(ref, tmp_path) -> None:
    """Cell names like 0012 keep their zeros in the cells table and in an embedding file, so they match."""
    s, names, x = ref
    coordinates(names, x).write_csv(tmp_path / "e.tsv", separator="\t")
    e = judging.read_file(tmp_path / "e.tsv")
    assert e["cell"].dtype == pl.String and e["cell"][12] == "0012"
    cells = judging.read_cells(s)
    assert cells["cell"][12] == "0012"
    j = judging.judge_embeddings(s, benchmark.declared(s), [judging.Embedding("file", e)], log=lambda _: None)
    assert j.counts["file"]["lost"] == 0


def test_repeated_neighbour_pairs_are_refused(tmp_path) -> None:
    (tmp_path / "lists.tsv").write_text("cell\tneighbour\na\tb\na\tc\na\tb\n")
    with pytest.raises(AssertionError, match=r"pairs listed more than once, e.g. \[\('a', 'b'\)\]"):
        judging.read_file(tmp_path / "lists.tsv")


def test_two_embeddings_named_alike_are_refused(ref) -> None:
    s, names, x = ref
    e = judging.Embedding("same", coordinates(names, x))
    with pytest.raises(AssertionError, match="two embeddings named alike"):
        judging.judge_embeddings(s, [], [e, e], log=lambda _: None)


def test_a_twin_file_missing_cells_narrows_the_twin_metric_for_all(ref) -> None:
    """Embedding a's half-2 twin file misses 10 cells; b has no twins; c has complete twins. The twin metric is "not
    available" for b (empty, not 0), and for a and c it counts the same cells: those every twin file places. The
    label metric is not narrowed."""
    s, names, x = ref
    rng = np.random.default_rng(1)
    full = coordinates(names, x)
    half1 = coordinates(names, x + rng.normal(scale=0.3, size=x.shape))
    half2 = coordinates(names, x + rng.normal(scale=0.3, size=x.shape))
    a = judging.Embedding("a", full, twins={"halves": (half1, half2[10:])})
    b = judging.Embedding("b", full)
    c = judging.Embedding("c", full, twins={"halves": (half1, half2)})
    j = judging.judge_embeddings(s, benchmark.declared(s), [a, b, c], log=lambda _: None)
    twin = j.rows.filter(pl.col("metric") == "twin")
    by = {r["run"]: r for r in twin.iter_rows(named=True)}
    test = j.judged
    assert by["b"]["value"] is None and by["b"]["note"].startswith("not available")
    assert by["a"]["n"] == by["c"]["n"] == int((test & ~np.isin(j.table["cell"].to_numpy(), names[:10])).sum())
    assert by["a"]["value"] is not None and by["c"]["value"] is not None
    label = j.rows.filter(pl.col("metric") == "label")["n"].to_list()
    assert label == [int(test.sum())] * 3
    assert j.counts["a"]["missing"] == "twin halves half 2: 10" and j.counts["b"]["missing"] == "-"
    assert int(j.record["twin:halves"].sum()) == len(names) - 10


def test_method_names_and_the_base_are_checked(ref) -> None:
    """collect: method and seed-copy names must differ, and --base must name a method, not a seed copy."""
    s, _, _ = ref
    seed = compare.MethodSpec("m__seed1", "m1.tsv")
    m = compare.MethodSpec("m", "m.tsv", seeds=(seed,))
    with pytest.raises(AssertionError, match="named alike"):
        compare.check_methods(s, [m, compare.MethodSpec("m", "other.tsv")], "m")
    with pytest.raises(AssertionError, match=r"--base 'm__seed1' is not a method"):
        compare.check_methods(s, [m], "m__seed1")
    with pytest.raises(AssertionError, match=r"not \[benchmark\] partitions"):
        compare.check_methods(s, [compare.MethodSpec("m", "m.tsv", twins=(("blocks", ("1.tsv", "2.tsv")),))], "m")
    compare.check_methods(s, [m], "m")


def test_method_folder_info_cannot_rename_the_method(tmp_path) -> None:
    with pytest.raises(AssertionError, match=r"info may not set \['name'\]"):
        compare.write_method_folder(tmp_path / "m", "m", "embedding.tsv", {"name": "other"})
