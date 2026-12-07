"""Tests of the correction (correction.py) on small planted tables."""
import numpy as np
import polars as pl
import pytest

from template_mc.method import correction
from template_mc.io.cells import LEARNS
from template_mc.io.settings import Design


def _design() -> pl.DataFrame:
    """2 blocks x 3 timepoints x 4 plates, 6 cells each, every plate holding every timepoint in its block; 4 of each
    6 cells are train cells."""
    rows = []
    for block in ("a", "b"):
        for tp in range(3):
            for plate in range(4):
                for k in range(6):
                    rows.append({"block": block, "tp": str(tp), "plate": f"{block}{plate}",
                                 "sex": str(k % 2), LEARNS: k < 4})
    return pl.DataFrame(rows)


def test_correction_removes_planted_plate_effects() -> None:
    """Values = timepoint + sex + plate effect: the correction removes the plate effects (sum 0 within a block) and
    keeps timepoint and sex."""
    d = _design()
    tp_eff = {"0": 0.0, "1": 1.0, "2": 2.0}
    plate_eff = {p: e for p, e in zip(sorted(d["plate"].unique()), [0.5, -0.2, -0.1, -0.2, 0.3, 0.3, -0.4, -0.2])}
    base = np.array([tp_eff[t] + 0.7 * (s == "1") for t, s in zip(d["tp"], d["sex"])])
    effect = np.array([plate_eff[p] for p in d["plate"]])
    x = np.stack([base + effect, 2 * base - effect], 1).astype(np.float64)
    roles = Design(keep=("tp",), remove=("plate",), fit_within="block")
    # sex differs within a timepoint x plate: the means average it out, so it stays in each cell's own departure
    out, table = correction.correct(x.copy(), d, roles)
    assert np.allclose(out[:, 0], base) and np.allclose(out[:, 1], 2 * base)
    assert table.height == 8 and table["fitting_cells"].sum() == d[LEARNS].sum()


def test_correction_stops_on_confounding() -> None:
    """A plate that holds only one timepoint cannot be told apart from it: the run stops."""
    d = pl.DataFrame({"tp": ["0", "0", "1", "1"], "plate": ["p0", "p0", "p1", "p1"], LEARNS: [True] * 4})
    roles = Design(keep=("tp",), remove=("plate",))
    with pytest.raises(AssertionError, match="cannot be told apart"):
        correction.correct(np.zeros((4, 2)), d, roles)


def _embryos_and_controls(controls_first: bool) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
    """Embryo cells: 2 timepoints x 2 plates, 3 train cells each, value = timepoint + plate effect (p1 +1, p2 -1).
    Control cells: train cells on plate p1 only, at both timepoints, 10 above the embryos (a column fit_on does not
    name among the design's factors). Returns the design, the values and the values without the plate effects."""
    rows, x, clean = [], [], []
    def add(kind: str, tp: str, plate: str) -> None:
        value = float(tp) + (10.0 if kind == "control" else 0.0)
        rows.append({"sample_type": kind, "tp": tp, "plate": plate, LEARNS: True})
        clean.append(value)
        x.append(value + (1.0 if plate == "p1" else -1.0))
    controls = [("control", tp, "p1") for tp in ("0", "1") for _ in range(2)]
    embryos = [("embryo", tp, plate) for tp in ("0", "1") for plate in ("p1", "p2") for _ in range(3)]
    for args in (controls + embryos if controls_first else embryos + controls):
        add(*args)
    return pl.DataFrame(rows), np.array(x)[:, None], np.array(clean)[:, None]


@pytest.mark.parametrize("controls_first", [True, False])
def test_fit_on_fits_on_its_cells_only_and_corrects_every_cell(controls_first: bool) -> None:
    """fit_on on a column that is not a design factor: the fit uses only the embryo cells, whichever cells come first
    in the table (the controls on p1 would give a plate effect of 3 instead of 1 if they entered the means), and
    every cell, controls included, has its plate's effect removed."""
    d, x, clean = _embryos_and_controls(controls_first)
    roles = Design(keep=("tp",), remove=("plate",), fit_on="sample_type = 'embryo'")
    out, table = correction.correct(x.copy(), d, roles)
    assert np.allclose(out, clean)
    effect = {lv: r for lv, r in zip(table["level"], table["rms"])}
    assert np.isclose(effect["p1"], 1.0) and np.isclose(effect["p2"], 1.0)
    fitting = dict(zip(table["level"], table["fitting_cells"]))
    assert fitting == {"p1": 6, "p2": 6}                     # the 4 controls on p1 are corrected, not fitted on


def test_block_without_train_cells_is_not_corrected() -> None:
    """A block holding only test and holdout cells is not fitted on them: its cells keep their values, and the effects
    table lists its levels with no fitting cells. The other block is corrected as usual."""
    d = _design().with_columns(pl.when(pl.col("block") == "b").then(False).otherwise(pl.col(LEARNS)).alias(LEARNS))
    effect = np.where(d["plate"].is_in(["a0", "b0"]).to_numpy(), 1.0, -1 / 3)    # sums to 0 over each block's plates
    base = d["tp"].cast(pl.Float64).to_numpy()
    x = (base + effect)[:, None]
    out, table = correction.correct(x.copy(), d, Design(keep=("tp",), remove=("plate",), fit_within="block"))
    in_b = (d["block"] == "b").to_numpy()
    assert np.allclose(out[~in_b, 0], base[~in_b]) and np.array_equal(out[in_b], x[in_b])
    b_rows = table.filter(pl.col("block") == "b")
    assert b_rows.height == 4 and (b_rows["fitting_cells"] == 0).all() and (b_rows["rms"] == 0).all()


def test_rows_that_are_not_train_cells_never_change_the_correction() -> None:
    """Adding cells that are not train cells (as split_cells adds half-cells), in fitted blocks and in a block of their
    own, leaves every other cell's corrected values exactly as they were."""
    rng = np.random.default_rng(3)
    d = _design()
    x = rng.normal(size=(d.height, 3))
    roles = Design(keep=("tp",), remove=("plate",), fit_within="block")
    alone, _ = correction.correct(x.copy(), d, roles)
    extra = pl.concat([d.sample(20, seed=1), d.sample(5, seed=2).with_columns(block=pl.lit("c"))]).with_columns(
        pl.lit(False).alias(LEARNS))
    together, _ = correction.correct(np.vstack([x, rng.normal(size=(extra.height, 3)) + 50]),
                                     pl.concat([d, extra]), roles)
    assert np.array_equal(together[:d.height], alone)


# ---- against an independent least-squares fit ------------------------------------------------------------------------
KEPT, REMOVED = ("tp", "sex"), ("plate", "batch")


def _unbalanced_design(rng) -> pl.DataFrame:
    """2 blocks; kept tp (3 levels) and sex (2); removed plate (4 per block) and batch (2). Each combination holds 0
    to 5 cells (about a fifth of the combinations are missing), so the design is unbalanced. Of the cells, about 70%
    are train cells and 85% embryos (fit_on); the others are corrected but not fitted on."""
    rows = []
    for block in ("A", "B"):
        for tp in "012":
            for sex in "FM":
                for plate in range(4):
                    for batch in "xy":
                        for _ in range(rng.choice([0, 1, 2, 3, 4, 5], p=[0.2, 0.2, 0.15, 0.15, 0.15, 0.15])):
                            rows.append({"block": block, "tp": tp, "sex": sex, "plate": f"{block}{plate}",
                                         "batch": batch, "kind": "embryo" if rng.random() < 0.85 else "control",
                                         LEARNS: bool(rng.random() < 0.7)})
    return pl.DataFrame(rows)


def _expected(x: np.ndarray, d: pl.DataFrame) -> np.ndarray:
    """The correction worked out independently: per block, the fitting cells' combination means fitted by lstsq with
    treatment coding (one column per level of tp, then a column per level but the first of sex, plate and batch);
    each removed factor's effects are its coefficients (0 for its first level) centred over its levels in the
    block. Every cell has the effects of its block's plate and batch subtracted (0 for levels without fitting
    cells)."""
    out = x.copy()
    fits = (d[LEARNS] & (d["kind"] == "embryo")).to_numpy()
    for block in d["block"].unique().to_list():
        here = (d["block"] == block).to_numpy()
        sub = d.filter(pl.Series(fits & here))
        y = x[fits & here]
        key = list(sub.select(*KEPT, *REMOVED).iter_rows())               # each fitting cell's combination
        combos = pl.DataFrame(sorted(set(key)), schema=[*KEPT, *REMOVED], orient="row")
        means = np.array([y[[k == row for k in key]].mean(0) for row in combos.iter_rows()])
        levels = {f: sorted(sub[f].unique().to_list()) for f in (*KEPT, *REMOVED)}
        columns, where = [], {}
        for k, f in enumerate((*KEPT, *REMOVED)):
            for lv in (levels[f] if k == 0 else levels[f][1:]):
                where[(f, lv)] = len(columns)
                columns.append((combos[f] == lv).cast(pl.Float64).to_numpy())
        coef = np.linalg.lstsq(np.stack(columns, 1), means, rcond=None)[0]
        for f in REMOVED:
            tau = np.array([coef[where[(f, lv)]] if (f, lv) in where else np.zeros(x.shape[1]) for lv in levels[f]])
            gamma = dict(zip(levels[f], tau - tau.mean(0)))
            values = d[f].to_list()
            for i in np.flatnonzero(here):
                out[i] -= gamma.get(values[i], 0.0)
    return out


def test_unbalanced_design_matches_an_independent_least_squares_fit() -> None:
    """Two kept and two removed factors, unbalanced, with non-fitting cells: the corrected values equal the
    independent fit's, and applying one Correction to two parts of the table gives parts that sum to the corrected
    table (the effects are linear in the values)."""
    rng = np.random.default_rng(5)
    d = _unbalanced_design(rng)
    x = rng.normal(size=(d.height, 3))
    roles = Design(keep=KEPT, remove=REMOVED, fit_within="block", fit_on="kind = 'embryo'")
    out, table = correction.correct(x.copy(), d, roles)
    assert np.allclose(out, _expected(x, d), atol=1e-12)
    assert set(table["term"]) == set(REMOVED)
    part = rng.normal(size=x.shape)
    fit = correction.fit(d, roles)
    one, _ = fit.apply(part.copy())
    two, _ = fit.apply(x - part)
    assert np.allclose(one + two, out, atol=1e-12)


def test_a_level_with_only_non_fitting_cells_is_not_corrected() -> None:
    """A plate holding only control cells (failing fit_on) has no fitting cells: its effect is 0, its cells keep their
    values, and the effects table lists it with fitting_cells = 0 and rms = 0."""
    d, x, clean = _embryos_and_controls(controls_first=False)
    extra = pl.DataFrame({"sample_type": ["control"] * 3, "tp": ["0", "1", "1"], "plate": ["p3"] * 3,
                          LEARNS: [True] * 3})
    d2 = pl.concat([d, extra])
    x2 = np.vstack([x, [[5.0], [6.0], [7.0]]])
    out, table = correction.correct(x2.copy(), d2, Design(keep=("tp",), remove=("plate",),
                                                          fit_on="sample_type = 'embryo'"))
    assert np.allclose(out[:d.height], clean) and np.array_equal(out[d.height:], x2[d.height:])
    p3 = table.filter(pl.col("level") == "p3").row(0, named=True)
    assert p3["cells"] == 3 and p3["fitting_cells"] == 0 and p3["rms"] == 0


def test_null_design_values() -> None:
    """A cell with a null removed value or a null block is not corrected (and not fitted on); a cell with a null
    kept value is not fitted on but is corrected for its plate. The other cells' results are those without these
    cells."""
    d = _design()
    roles = Design(keep=("tp",), remove=("plate",), fit_within="block")
    x = np.random.default_rng(6).normal(size=(d.height, 2))
    alone, _ = correction.correct(x.copy(), d, roles)
    nulls = d.head(3).with_columns(
        plate=pl.Series([None, "a0", "a0"], dtype=pl.String), block=pl.Series(["a", None, "a"], dtype=pl.String),
        tp=pl.Series(["0", "0", None], dtype=pl.String), **{LEARNS: pl.lit(True)})
    extra = np.full((3, 2), 100.0)
    out, table = correction.correct(np.vstack([x, extra]), pl.concat([d, nulls]), roles)
    assert np.allclose(out[:d.height], alone)
    assert np.array_equal(out[d.height:d.height + 2], extra[:2])            # null plate, null block: uncorrected
    a0 = alone[0] - x[0]                                                    # minus a0's effect (cell 0 is on a0)
    assert d["plate"][0] == "a0" and np.allclose(out[-1], extra[2] + a0)    # null tp: corrected for a0 only
    assert table.filter(pl.col("level").is_null() | pl.col("block").is_null()).height == 0
