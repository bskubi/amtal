"""Tests of the method's two guarantees on which cells fit what (README, "Cross-fitting"): every cell is scored on
the model of the fold it is not in, and only train cells enter any fitted quantity (region-set intercepts, the
scale's means and sds, the correction, the principal components, k-means and the profiles)."""
import numpy as np
import polars as pl
import pytest

import fake
from template_mc.method import embedding
from template_mc import run_reader
from template_mc import pipeline
from template_mc.method import templates
from template_mc.io.cells import LEARNS
from template_mc.io.settings import Design, load


@pytest.fixture(scope="module")
def run(tmp_path_factory) -> run_reader.FinishedRun:
    """The fake atlas (half 1 of its partition), run to the coefficients."""
    s = load(fake.make(tmp_path_factory.mktemp("crossfit"), n_cells=192))
    pipeline.run(pipeline.Context(s, log=lambda _: None))
    return run_reader.load(s, ("calls", "profiles", "model", "coefficients"), "test", lambda _: None)


def test_cells_are_scored_on_the_other_folds_model(run) -> None:
    """A cell's stored coefficients and level are its score on the model of the other fold, not on its own fold's."""
    rows = np.r_[np.flatnonzero(run.scored & (run.fold == 0))[:10], np.flatnonzero(run.scored & (run.fold == 1))[:10]]
    for i in rows:
        idx, m, n = run.calls.row(int(i))
        other = templates.score_cell(run.models[1 - run.fold[i]], idx, m, n)
        own = templates.score_cell(run.models[run.fold[i]], idx, m, n)
        assert other is not None and own is not None, "a scored cell has calls"
        (z_other, c_other), (z_own, _) = other, own
        assert np.allclose(run.coefficients[i], z_other, atol=1e-5) and np.isclose(run.levels[i], c_other)
        assert not np.allclose(run.coefficients[i], z_own, atol=1e-3)


def test_profiles_sum_each_folds_train_cells(run) -> None:
    """Fold f's profiles, summed over the pseudogroups, are the calls of fold f's train cells, bin by bin: no test or
    holdout cell, and no cell of the other fold, enters them."""
    split = run.cells[run.s.design.split].cast(pl.String).to_numpy()
    for f in (0, 1):
        m_sum, n_sum = np.zeros(len(run.calls.w)), np.zeros(len(run.calls.w))
        for i in np.flatnonzero((split == "train") & (run.fold == f)):
            idx, m, n = run.calls.row(int(i))
            np.add.at(m_sum, idx, m)
            np.add.at(n_sum, idx, n)
        profile_m = np.load(run.folder("profiles") / f"fold{f}_m.npy").sum(0)
        profile_n = np.load(run.folder("profiles") / f"fold{f}_n.npy").sum(0)
        assert np.array_equal(profile_m, m_sum) and np.array_equal(profile_n, n_sum)


def _cells(rng, n_cells: int) -> pl.DataFrame:
    """A design of n_cells cells: 3 timepoints x 4 plates, about 60% train cells."""
    return pl.DataFrame({"tp": rng.choice(["0", "1", "2"], n_cells), "plate": rng.choice(["p0", "p1", "p2", "p3"],
                                                                                        n_cells),
                         LEARNS: rng.random(n_cells) < 0.6})


def test_only_train_cells_are_fitted_on() -> None:
    """Changing the calls (and so the values) of every cell that is not a train cell leaves the train cells' outputs
    of region_set_values, prepare (scale and correction), pca and kmeans (grouping and names: clusters are named by
    their size among the train cells) unchanged, and the region-set intercepts too."""
    rng = np.random.default_rng(7)
    cells, sets = 300, 40
    design = _cells(rng, cells)
    learns = design[LEARNS].to_numpy()
    n = rng.poisson(20, (cells, sets)).astype(np.float64)
    m = rng.binomial(n.astype(int), rng.uniform(0.1, 0.9, sets)).astype(np.float64)
    n2 = n.copy()
    n2[~learns] = rng.poisson(40, ((~learns).sum(), sets))
    m2 = m.copy()
    m2[~learns] = rng.binomial(n2[~learns].astype(int), 0.95)
    outputs = []
    for mm, nn in ((m, n), (m2, n2)):
        x, seen, a, h = embedding.region_set_values(mm, nn, learns)
        x, _ = embedding.prepare(x, design, Design(keep=("tp",), remove=("plate",)), None, None)
        coords, _ = embedding.pca(x, 5, learns)
        groups = embedding.kmeans(coords, 4, 0, learns)
        outputs.append((x, a, h, coords, groups))
    (x1, a1, h1, c1, g1), (x2, a2, h2, c2, g2) = outputs
    assert np.array_equal(a1, a2) and np.array_equal(h1[learns], h2[learns])
    assert np.array_equal(x1[learns], x2[learns]) and not np.allclose(x1[~learns], x2[~learns])
    assert np.allclose(c1[learns], c2[learns], atol=1e-10)
    assert np.array_equal(g1[learns], g2[learns])


def test_clusters_are_named_by_their_train_cells() -> None:
    """c1 is the cluster with the most train cells, however many test cells the other cluster gets."""
    rng = np.random.default_rng(3)
    a = rng.normal(0, 0.1, (30, 2))                    # 20 train + 10 test cells
    b = rng.normal(5, 0.1, (60, 2))                    # 10 train + 50 test cells: larger over all cells
    coords = np.vstack([a, b])
    learns = np.r_[np.ones(20, bool), np.zeros(10, bool), np.ones(10, bool), np.zeros(50, bool)]
    groups = embedding.kmeans(coords, 2, 0, learns)
    assert set(groups[:30]) == {"c1"} and set(groups[30:]) == {"c2"}
