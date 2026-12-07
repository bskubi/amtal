"""Making the split and fold columns of a cells table (cells.py says what they mean).

    template-mc split SETTINGS --out NEW_CELLS.tsv [--group well] [--holdout 0.1 [--holdout-by embryo]]
        [--test 0.2] [--stratify TimePoint ...] [--balance plate ...] [--seed 0]

Reads the cells table the settings name ([data] cells) and writes a new table at --out, the same rows and columns plus
the split and fold columns ([design] split, fold; replaced if the table has them). The settings' table is never
changed: point [data] cells at the new one to use it.

Terms
  group      --group: a column whose cells share technical noise (a well, a plate, a sequencing library). All cells
             of a group get the same split and the same fold, so no group's noise is learned on one side and judged
             on the other (the one exception: a group that shares cells with a held-out unit, see unit; the checks
             list it). Default: each cell is its own group
  stratum    --stratify: columns of the biology every split should cover (default: [design] keep). Holdout and test
             cells are drawn within each stratum, so every timepoint (say) has train, test and holdout cells
  home       a unit's or group's home stratum: the stratum holding most of its cells (a tie goes to the stratum that
             sorts first). A unit or group spanning strata (a plate holding several timepoints) is drawn in its home
             stratum only, and then every one of its cells is marked, in whatever stratum
  unit       --holdout-by: a column whose whole values are held out (an embryo, an organoid, a donor), when the
             holdout should test unseen units. Default: the groups are the units. A unit is always held out whole,
             in every stratum it has cells in. A group that is not inside one unit (a plate across embryos) can
             then be partly held out
  balance    --balance: columns whose every combination should have train cells in both folds (default: [design]
             keep and remove; cells.py requires train cells in both folds, and the correction fits each
             combination's effect from both)

Values. A missing value is its own value, the same as an empty text (a TSV file cannot tell them apart).

Steps (all draws by --seed), each on a table of units or groups (one row each), so the time grows linearly with the
number of cells
  holdout    in each stratum, floor(holdout x units + 0.5) of the units at home there (halves round up) are drawn at
             random, and every cell of a drawn unit is held out. A stratum's last unit is never drawn, so that every
             stratum keeps train cells (a unit spanning strata can still empty another stratum: the checks say so)
  test       in each stratum, among the groups at home there (counting only their cells not held out), groups in
             random order are made test until they hold the test share of those groups' cells. The first group
             drawn is always taken, whatever its size; a later group is skipped when it would bring the test cells
             above 1.5 x the share. At least one group stays train. Every cell of a drawn group (not held out)
             becomes test, in whatever stratum
  train      the rest
  fold       in each combination of the balance columns, groups in random order, each to the fold that so far has
             fewer of that combination's cells of its split (test and holdout groups the same way, by their own
             cells), so the folds are near equal in every combination. A group spanning several combinations goes
             with the one holding most of its cells (a tie: the one that sorts first), and with the split of its
             first cell in the table
Then the checks: no group spans splits; every balance combination with train cells has them in both folds; every
stratum has train cells. Problems are listed, not fixed. Writes <out>.summary.tsv: cells per stratum, split and fold.
"""
import math
from pathlib import Path

import numpy as np
import polars as pl

from template_mc.io.settings import Settings


def _codes(t: pl.DataFrame, cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Each row's combination of the columns' values as (code per row, the combinations' texts): the codes number the
    texts in sorted order, so sorting codes sorts by text. A combination's text is its values joined by the unit
    separator, a missing value as an empty text; one combination "" for no columns."""
    if not cols:
        return np.zeros(t.height, np.int64), np.array([""], dtype=object)
    text = t.select(pl.concat_str([pl.col(c).cast(pl.String).fill_null("") for c in cols],
                                  separator="\x1f")).to_series().to_numpy()
    names, code = np.unique(text, return_inverse=True)
    return code.astype(np.int64), names


def _shown(text: str) -> str:
    """A combination's text as messages show it: values joined by " / "."""
    return text.replace("\x1f", " / ")


def _homes(cells: pl.DataFrame, by: str) -> pl.DataFrame:
    """One row per value of the column by (a unit or a group code): its home stratum (home; module docstring) and its
    number of cells (cells), sorted by home and then by the value."""
    per = cells.group_by(by, "stratum").len()
    return (per.sort([by, "len", "stratum"], descending=[False, True, False])
            .group_by(by, maintain_order=True)
            .agg(pl.col("stratum").first().alias("home"), pl.col("len").sum().alias("cells"))
            .sort("home", by))


def _holdout_units(cells: pl.DataFrame, holdout: float, what: str, strata: np.ndarray, rng: np.random.Generator,
                   problems: list[str]) -> np.ndarray:
    """The unit codes held out (the holdout step of the module docstring)."""
    chosen = []
    for (st,), part in _homes(cells, "unit").partition_by("home", as_dict=True, maintain_order=True).items():
        units = part["unit"].to_numpy()                          # in sorted order of their texts
        want = math.floor(holdout * len(units) + 0.5)            # halves round up
        k = min(want, len(units) - 1)
        if k < want:
            problems.append(f"stratum {_shown(str(strata[st]))!r}: {len(units)} {what}(s) only, so {k} held out "
                            f"instead of {want} (a stratum's last unit is never held out)")
        if k:
            chosen.extend(rng.choice(units, k, replace=False))
    return np.array(chosen, np.int64)


def _test_groups(cells: pl.DataFrame, train: np.ndarray, test: float, strata: np.ndarray, rng: np.random.Generator,
                 problems: list[str]) -> np.ndarray:
    """The group codes made test (the test step of the module docstring); train: the rows not held out."""
    chosen = []
    homes = _homes(cells.filter(pl.Series(train)), "group")       # counted over each group's cells not held out
    for (st,), part in homes.partition_by("home", as_dict=True, maintain_order=True).items():
        groups, counts = part["group"].to_numpy(), part["cells"].to_numpy()
        if len(groups) < 2:
            problems.append(f"stratum {_shown(str(strata[st]))!r}: fewer than two groups (not held out) have their "
                            "home here, so none of them is made test")
            continue
        target, taken, left = test * counts.sum(), 0, counts.sum()
        for k in rng.permutation(len(groups)):
            if taken >= target or (taken > 0 and taken + counts[k] > 1.5 * target):
                continue
            if left - counts[k] <= 0:                            # at least one group stays train
                break
            chosen.append(groups[k])
            taken += counts[k]
            left -= counts[k]
    return np.array(chosen, np.int64)


def _folds(cells: pl.DataFrame, split: np.ndarray, n_groups: int, rng: np.random.Generator) -> np.ndarray:
    """Each group's fold, indexed by group code (the fold step of the module docstring)."""
    t = cells.with_columns(split=pl.Series(split.astype(str)))
    # each group's combination (the one holding most of its cells), its first cell's split and its size
    combo = (t.group_by("group", "combo").len().sort(["group", "len", "combo"], descending=[False, True, False])
             .group_by("group", maintain_order=True).agg(pl.col("combo").first()))
    first = t.group_by("group", maintain_order=True).agg(pl.col("split").first(), pl.len().alias("size"))
    per = first.join(combo, on="group").sort("group")
    assert per.height == n_groups and (per["group"].to_numpy() == np.arange(n_groups)).all()
    combos, splits, sizes = per["combo"].to_list(), per["split"].to_list(), per["size"].to_list()
    fold = np.full(n_groups, -1, np.int64)
    filled: dict[tuple, list[int]] = {}            # (combination, split) -> cells so far in fold 0, in fold 1
    for k in rng.permutation(n_groups):
        c = filled.setdefault((combos[k], splits[k]), [0, 0])
        f = 0 if c[0] < c[1] else 1 if c[1] < c[0] else int(rng.integers(2))
        fold[k] = f
        c[f] += sizes[k]
    return fold


def assign(t: pl.DataFrame, group: str | None, holdout: float, holdout_by: str | None, test: float,
           stratify: list[str], balance: list[str], seed: int = 0) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """(split per row, fold per row, problems) for the table t (module docstring)."""
    rng = np.random.default_rng(seed)
    n = t.height
    for c in [x for x in (group, holdout_by, *stratify, *balance) if x]:
        assert c in t.columns, f"split: no column {c!r} in the cells table"
    assert 0 <= holdout < 1 and 0 <= test < 1 and holdout + test < 1, "split: holdout and test fractions in [0, 1)"
    if group:
        g, group_names = _codes(t, [group])
    else:                                                       # each cell its own group
        g, group_names = np.arange(n, dtype=np.int64), np.arange(n).astype(str)
    unit, unit_names = _codes(t, [holdout_by]) if holdout_by else (g, group_names)
    stratum, strata = _codes(t, stratify)
    combo, combos = _codes(t, balance)
    cells = pl.DataFrame({"group": g, "unit": unit, "stratum": stratum, "combo": combo})
    split = np.full(n, "train", dtype=object)
    problems: list[str] = []

    if holdout > 0:
        held = _holdout_units(cells, holdout, holdout_by or "group", strata, rng, problems)
        split[np.isin(unit, held)] = "holdout"
    if test > 0:
        train = split == "train"
        split[train & np.isin(g, _test_groups(cells, train, test, strata, rng, problems))] = "test"
    # a group straddles splits only where a held-out unit takes part of it
    spans = (cells.with_columns(split=pl.Series(split.astype(str))).group_by("group").agg(pl.col("split").n_unique())
             .filter(pl.col("split") > 1).sort("group"))
    for k in spans["group"].to_list():
        problems.append(f"group {group_names[k]!r} spans several splits (part of it lies in a held-out "
                        f"{holdout_by or 'group'})")
    fold = _folds(cells, split, len(group_names), rng)[g]

    # checks
    learn = split == "train"
    per_combo = (pl.DataFrame({"combo": combo[learn], "fold": fold[learn]}).group_by("combo")
                 .agg(pl.col("fold").unique().sort()).sort("combo"))
    for k, folds in per_combo.iter_rows():
        if folds != [0, 1]:
            problems.append(f"balance combination {_shown(str(combos[k]))!r}: train cells in fold {folds} only (its "
                            "train cells come from one group, or only from groups filed under another combination)")
    for k in sorted(set(np.unique(stratum)) - set(np.unique(stratum[learn]))):
        problems.append(f"stratum {_shown(str(strata[k]))!r}: no train cells")
    return split, fold, problems


def run(s: Settings, out: Path, group: str | None, holdout: float, holdout_by: str | None, test: float,
        stratify: list[str] | None, balance: list[str] | None, seed: int = 0, log=print) -> Path:
    """The settings' cells table with new split and fold columns at out (module docstring)."""
    assert s.data.cells is not None, f"{s.path}: [data] cells is required"
    out = Path(out)
    assert out.resolve() != Path(s.data.cells).resolve(), \
        "split: --out must be a new file; the settings' cells table is never changed"
    t = pl.read_csv(s.data.cells, separator="\t", infer_schema_length=100_000)
    d = s.design
    stratify = list(d.keep) if stratify is None else stratify
    balance = list(dict.fromkeys([*d.keep, *d.remove])) if balance is None else balance
    split, fold, problems = assign(t, group, holdout, holdout_by, test, stratify, balance, seed)
    replaced = [c for c in (d.split, d.fold) if c in t.columns]
    t = t.with_columns(pl.Series(d.split, split.astype(str)), pl.Series(d.fold, fold))
    t.write_csv(out, separator="\t")
    summary = (t.group_by([*stratify, d.split, d.fold]).len("cells")
               .sort([*stratify, d.split, d.fold]))
    summary.write_csv(Path(str(out) + ".summary.tsv"), separator="\t")
    counts = t[d.split].value_counts().sort(d.split)
    log("split: " + ", ".join(f"{a} {b:,}" for a, b in counts.iter_rows())
        + f" cells; groups by {group or 'cell'}; strata {stratify or 'none'}; folds balanced in {balance or 'all'}"
        + (f"; replaced columns {replaced}" if replaced else ""))
    for p in problems:
        log(f"split: problem: {p}")
    log(f"split: wrote {out} and {out}.summary.tsv; point [data] cells at it to use it")
    return out
