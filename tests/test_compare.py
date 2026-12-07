"""Tests of comparing embedding methods (compare.py) on the fake atlas: this run's own results given back as another
method (as neighbour lists and coordinates) reproduce its metrics exactly; random coordinates lose the biology; the
export's half-cells are the run's."""
import h5py
import numpy as np
import polars as pl
import pytest
from sklearn.neighbors import NearestNeighbors

from template_mc.method import amethyst

from template_mc.judge import benchmark

from template_mc.judge import compare

from template_mc.judge import judging

from template_mc.judge import metrics
from template_mc.io.reference import load_cgs
from template_mc.io.settings import load
from template_mc.judge.half_cells import half_cell_id
from test_benchmark import benchmark_settings


def lists(t: pl.DataFrame, names: list[str], path) -> None:
    """Complete neighbour lists (every other cell, nearest first) from coordinates."""
    axes = [c for c in t.columns if c.startswith("axis")]
    ok = pl.all_horizontal([pl.col(c).is_finite() for c in axes])
    t = t.with_columns(pl.Series("cell", names)).filter(ok)
    x = t.select(axes).to_numpy()
    idx = NearestNeighbors(n_neighbors=len(x)).fit(x).kneighbors(x, return_distance=False)
    cell = t["cell"].to_numpy()
    rows = [(cell[i], cell[j], r) for i in range(len(x)) for r, j in enumerate(idx[i][idx[i] != i])]
    pl.DataFrame(rows, schema=["cell", "neighbour", "rank"], orient="row").write_csv(path, separator="\t")


def setup(tmp_path):
    s = benchmark_settings(tmp_path, 'partitions = ["halves.bed"]\nsplit_cells = ["window", "10000"]\n'
                                     'split_cells_n = 40')
    s.path.write_text(s.path.read_text().replace('scripts = ["mine.py", "broken.py"]\n', ""))
    s = load(s.path)
    benchmark.run(s, log=lambda _: None)                     # the run, its seed copy, twins, split cells
    runs = s.run.runs
    cells = pl.read_csv(runs / "default" / "cells.tsv", separator="\t")
    ids = cells["cell_id"].to_list()
    lists(cells, ids, tmp_path / "self.tsv")
    for h in (1, 2):
        lists(pl.read_csv(runs / f"default__halves_{h}" / "cells.tsv", separator="\t"), ids, tmp_path / f"self_h{h}.tsv")
    seed = pl.read_csv(runs / "default__seed1" / "cells.tsv", separator="\t")
    seed.select(pl.Series("cell", ids), pl.col("^axis.*$")).write_csv(tmp_path / "self_seed.tsv", separator="\t")
    half = pl.read_csv(runs / "default" / "split_cells" / "half_cells.tsv", separator="\t")
    names = [half_cell_id(ids[p], b, h) for p, b, h in half.select("parent", "block", "half").iter_rows()]
    lists(half, names, tmp_path / "self_split.tsv")
    rng = np.random.default_rng(1)
    pl.DataFrame({"cell": ids, "axis1": rng.normal(size=len(ids)), "axis2": rng.normal(size=len(ids))}).write_csv(
        tmp_path / "noise.tsv", separator="\t")
    s.path.write_text(s.path.read_text() + """
[compare]
id = "cell_id"
[[compare.method]]
name = "self"
embedding = "self.tsv"
seed = "self_seed.tsv"
split_cells = "self_split.tsv"
twins = {halves = ["self_h1.tsv", "self_h2.tsv"]}
[[compare.method]]
name = "noise"
embedding = "noise.tsv"
""")
    return load(s.path)


def test_a_method_given_as_lists_reproduces_the_run_and_noise_loses(tmp_path) -> None:
    s = setup(tmp_path)
    out = compare.run(s, log=lambda _: None)
    w = pl.read_csv(out / "summary.tsv", separator="\t").filter(pl.col("target").is_not_null())
    # spread needs coordinates: a method given as neighbour lists has none (not available, not 0)
    spread = w.filter(pl.col("benchmark") == "generalization")
    assert spread.height and spread["default"].is_not_null().all() and spread["self"].is_null().all()
    both = w.filter(pl.col("default").is_not_null() & (pl.col("benchmark") != "generalization"))
    assert both.height > 20
    assert both["default"].to_list() == both["self"].to_list()        # exactly the same (no tied distances here)
    groups = set(both["benchmark"])
    assert {"held_out_genome", "split_cells", "labels", "within_unit_mixing"} <= groups
    noise = w.filter(pl.col("benchmark") == "held_out_genome")["noise"]
    assert noise.is_null().all()                                     # no twins given: not available, not 0
    lab = w.filter(pl.col("metric") == "group: same label ratio")
    assert lab["default"][0] > 2 and 0.6 < lab["noise"][0] < 1.5
    c = pl.read_csv(out / "categories.tsv", separator="\t")
    self_rows = c.filter(pl.col("run") == "self")
    assert (self_rows["better"] == 0).all() and (self_rows["worse"] == 0).all()
    bio = c.filter((pl.col("run") == "noise") & (pl.col("category") == "biological"))
    assert bio["worse"][0] >= 1 and bio["better"][0] == 0
    sim = pl.read_csv(out / "similarity.tsv", separator="\t")
    pair = sim.filter((pl.col("method_b") == "self") & (pl.col("metric") == "neighbour overlap ratio: observed"))
    assert pair["value"][0] == 1.0                                   # the same neighbours
    noise_pair = sim.filter((pl.col("method_a") == "default") & (pl.col("method_b") == "noise")
                            & (pl.col("metric") == "neighbour overlap ratio"))
    assert 0.3 < noise_pair["value"][0] < 3
    ari = sim.filter((pl.col("method_b") == "noise") & (pl.col("metric") == "cluster agreement ARI"))["value"][0]
    assert abs(ari) < 0.2
    m = pl.read_csv(out / "methods.tsv", separator="\t")
    assert m.filter(pl.col("method") == "self")["input"][0] == "neighbour lists"
    assert (m["cells lost"] == 0).all() and (m["cells judged in common"] == m["pool and judged cells"]).all()
    # the base's seed copy is judged on its twins and half-cells too, so the reproducibility metrics have floors
    long = pl.read_csv(out / "benchmarks.tsv", separator="\t")
    seed = long.filter((pl.col("run") == "default__seed1") & pl.col("target").is_not_null())
    assert seed.filter(pl.col("benchmark").is_in(["held_out_genome", "split_cells"]))["value"].is_not_null().all()
    repro = c.filter((pl.col("run") == "self") & (pl.col("category") == "reproducibility"))
    assert repro["no_floor"][0] == 0 and repro["metrics"][0] > 0
    # one judging path: the run's own values here are those its own judging wrote (benchmark.judge_folder), exactly
    own = pl.read_csv(s.run.runs / "default" / "benchmarks" / "benchmarks.tsv", separator="\t")
    here = long.filter(pl.col("run") == "default").select("metric", "value", "n")
    pair = own.select("metric", "value", "n").join(here, on="metric", suffix="_compare")
    assert pair.height == here.height > 20 and (pair["n"] == pair["n_compare"]).all()
    assert pair["value"].to_list() == pair["value_compare"].to_list()
    assert (out / "cells.tsv").exists()


def test_neighbour_lists_keep_only_listed_neighbours_in_the_stratum() -> None:
    t = pl.DataFrame({"u": ["a", "a", "a", "b", "b", "b"], "y": [0, 0, 1, 0, 1, 1]})
    # every row lists every other row, the other unit first: within units only the later entries count
    order = {0: [3, 4, 5, 1, 2], 1: [3, 4, 5, 0, 2], 2: [3, 4, 5, 0, 1],
             3: [0, 1, 2, 4, 5], 4: [0, 1, 2, 3, 5], 5: [0, 1, 2, 3, 4]}
    nl = metrics.NeighbourList(np.r_[0, np.cumsum([5] * 6)], np.concatenate([order[r] for r in range(6)]))
    on = np.ones(6, bool)
    d = metrics.check({"name": "m", "within": ["u"], "relation": "same:y", "target": "above", "k": 1,
                       "category": "biological"})
    rows = metrics.evaluate(d, t, nl, on, on, 1)
    # nearest in the unit: 0->1 (same y), 1->0 (same), 4->3 (differ), 5->3 (differ); rows 2 and 3 have no other
    # cell of their y in their unit (expected 0: left out)
    assert rows[1]["value"] == 0.5 and rows[0]["n"] == 4


def test_export_gives_the_runs_half_cells(tmp_path) -> None:
    s = setup(tmp_path)
    out = compare.export(s, tmp_path / "export", log=lambda _: None)
    readme = (out / "README.txt").read_text()
    assert "halves: two files (half 1, half 2)" in readme and (out / "partitions" / "halves.bed").exists()
    exp = pl.read_csv(out / "split_cells" / "half_cells.tsv", separator="\t")
    ours = pl.read_csv(s.run.runs / "default" / "split_cells" / "half_cells.tsv", separator="\t")
    ids = pl.read_csv(s.run.runs / "default" / "cells.tsv", separator="\t")["cell_id"].to_list()
    assert set(exp["half_cell"]) == {half_cell_id(ids[p], b, h)
                                     for p, b, h in ours.select("parent", "block", "half").iter_rows()}
    # the two halves of a cell hold exactly its calls, read back as amethyst tables
    cells = pl.read_csv(tmp_path / "cells_mt.tsv", separator="\t")
    cgs = load_cgs(s.data.reference)
    parent = exp["parent"][0]
    row = cells.filter(pl.col("cell_id") == parent).row(0, named=True)
    with h5py.File(tmp_path / row["h5"]) as f:
        whole = amethyst.cell_calls(f, row["dataset"], cgs)
    with h5py.File(out / "split_cells" / "half_cells.h5") as f:
        parts = [amethyst.cell_calls(f, f"CG/{half_cell_id(parent, 'window', h)}/1", cgs) for h in (1, 2)]
    assert len(parts[0].cg) + len(parts[1].cg) == len(whole.cg)
    assert sum(int(p.m.sum()) for p in parts) == int(whole.m.sum())


def test_method_folders_export_and_collect(tmp_path) -> None:
    """The layout the comparison harness uses: this run exported as a method folder, another method's folder written
    by hand, both collected with UMAPs and resource tables."""
    from template_mc.io.settings import load as load_settings
    s = setup(tmp_path)
    s.path.write_text(s.path.read_text().replace("[outputs]\n", '[outputs]\numap = true\numap_colors = ["TimePoint"]\n'))
    s = load_settings(s.path)
    ours = compare.export_ours(s, tmp_path / "ours", log=lambda _: None)
    m = __import__("json").loads((ours / "method.json").read_text())
    assert m["embedding"] == "embedding.tsv" and len(m["seeds"]) == 1 and "halves" in m["twins"]
    assert m["split_cells"] == "split_cells.tsv" and (ours / "resources.tsv").exists()
    assert m["seeds"][0]["twins"]["halves"] == ["seed1_twin_halves_1.tsv", "seed1_twin_halves_2.tsv"]
    assert m["seeds"][0]["split_cells"] == "seed1_split_cells.tsv" and m["cells_lost"] == 0
    other = tmp_path / "noise_method"
    other.mkdir()
    import shutil
    shutil.copy(tmp_path / "noise.tsv", other / "embedding.tsv")
    (other / "resources.tsv").write_text("step\twall_s\tcpu_s\tpeak_rss_gb\nrun\t1.5\t3.0\t0.2\n")
    compare.write_method_folder(other, "noise", "embedding.tsv", {"levers": {"dims": 2}})
    out = compare.collect(s, [compare.read_method_folder(ours), compare.read_method_folder(other)],
                          tmp_path / "collected", "default", log=lambda _: None)
    for f in ("summary.tsv", "categories.tsv", "similarity.tsv", "methods.tsv", "resources.tsv"):
        assert (out / f).exists(), f
    assert (out / "default" / "umap" / "umap_TimePoint.png").exists()
    assert (out / "noise" / "umap" / "umap_TimePoint.png").exists()
    res = pl.read_csv(out / "resources.tsv", separator="\t", infer_schema_length=0)
    assert set(res["method"]) == {"default", "noise"}
    methods = pl.read_csv(out / "methods.tsv", separator="\t")
    assert methods.filter(pl.col("method") == "noise")["levers"][0] == '{"dims": 2}'
    # a method that loses cells (3 without a row, 1 with a NaN coordinate): every method is judged without them,
    # the loss is counted, and the cells judged are recorded
    noise = pl.read_csv(other / "embedding.tsv", separator="\t")
    lossy = tmp_path / "lossy_method"
    lossy.mkdir()
    noise[3:].with_columns(pl.when(pl.int_range(pl.len()) == 0).then(None).otherwise(pl.col("axis1"))
                           .alias("axis1")).write_csv(lossy / "embedding.tsv", separator="\t")
    compare.write_method_folder(lossy, "lossy", "embedding.tsv")
    out = compare.collect(s, [compare.read_method_folder(ours), compare.read_method_folder(lossy)],
                          tmp_path / "collected_lossy", "lossy", log=lambda _: None)
    methods = pl.read_csv(out / "methods.tsv", separator="\t")
    given = methods["pool and judged cells"][0]
    lost = dict(zip(methods["method"], methods["cells lost"]))
    judged_cells = pl.read_csv(out / "cells.tsv", separator="\t").filter(pl.col("kind") == "cell")
    assert lost["default"] == 0 and lost["lossy"] == given - judged_cells["embedding"].sum()
    assert 1 <= lost["lossy"] <= 4 and (methods["cells judged in common"] == given - lost["lossy"]).all()
    long = pl.read_csv(out / "benchmarks.tsv", separator="\t").filter(pl.col("metric") == "group: same label ratio")
    assert long["n"].n_unique() == 1                                 # the same cells for both methods
    # the base named by --base is not given the reference run's clusters: random coordinates do not agree with them
    sim = pl.read_csv(out / "similarity.tsv", separator="\t")
    assert abs(sim.filter(pl.col("metric") == "cluster agreement ARI")["value"][0]) < 0.2


def test_cell_names_must_be_unique(tmp_path) -> None:
    (tmp_path / "twice.tsv").write_text("cell\taxis1\na\t1.0\nb\t2.0\na\t3.0\n")
    with pytest.raises(AssertionError, match="named more than once"):
        judging.read_file(tmp_path / "twice.tsv")


def test_coordinates_are_matched_by_name_not_by_order(tmp_path) -> None:
    (tmp_path / "c.tsv").write_text("cell\taxis1\taxis2\nc\t3.0\t30.0\na\t1.0\t10.0\nb\t2.0\t20.0\n")
    x = judging.space(judging.read_file(tmp_path / "c.tsv"), np.array(["a", "b", "c", "d"]))
    assert isinstance(x, np.ndarray), "a table of axes is read as coordinates"
    assert np.array_equal(x[:3], [[1, 10], [2, 20], [3, 30]]) and np.isnan(x[3]).all()
