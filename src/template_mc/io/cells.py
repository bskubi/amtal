"""The cells table: one row per cell, with where its calls are and what the experiment's design says about it.

Columns the settings name ([data], [design]; settings.py):
  h5           the path of the h5 file holding the cell's calls (relative paths: to the cells table's folder)
  dataset      the path of the cell's calls within that file, e.g. /CG/<cell name>/1: a table with columns chr,
               pos (0-based unless [data] position_base = 1), c (methylated reads) and t (unmethylated reads), as
               amethyst writes them
  split        train, test or holdout. Train cells are the cells the method learns from: everything it fits is
               fitted on them (the correction on those that also satisfy fit_on) and applied to every cell. Test
               and holdout cells are embedded but never fitted on (test: set aside for judging the embedding;
               holdout: set aside untouched)
  fold         0 or 1: the half of the cells the cell is in. Each fold's train cells make their own pseudogroup
               profiles, from which the templates' per-bin values (bin intercepts and loadings) are fitted, and
               every cell gets its coefficients from the other fold's values. The directions of the templates, which
               of them are kept, and the pseudogroups themselves come from both folds' train cells (templates.py,
               Cross-fitting). The folds are made outside template-mC; cells that share technical noise (e.g. one
               well's) belong in the same fold, and every combination of kept and removed factors should have train
               cells in both
  the columns of the kept and removed factors and of fit_within (correction.py)
A cell is identified by its h5 file and dataset together; no two rows may name the same pair. Every column is
carried through to the run's cells.tsv, which adds the run's results (RESULT_COLUMNS), so the table may not already
have columns of those names.

Fractions ([sweep] train_fraction, test_fraction, given to the sweep's runs as settings.Fractions; default 1): a run
can use only part of the train and test cells. Each cell gets a fixed number u in [0, 1) from a hash of its h5 path,
as written in the table (unit_numbers), and its dataset, and is used when u < the fraction of its split. The samples
are therefore nested (a 25% sample lies inside the 50% sample), the same for every seed and every run, and
independent of the table's order and of where the data lie: moving the project, or pointing a linked data folder
elsewhere, keeps them (rewriting the h5 paths in the table does not). Train cells not used do not learn; train and
test cells not used are not embedded (status "not sampled"). Holdout cells are always embedded. The breaks of the
adaptive windows are pooled over all train cells whatever the fractions, so the calls cache is shared.
"""
import hashlib
import os
import re
from collections.abc import Sequence

import numpy as np
import polars as pl
from numpy.typing import NDArray

from template_mc.io.settings import Settings

LEARNS = "_learns"        # the column the reader adds: whether the cell is a train cell the method learns from
USED = "_used"            # added only when a fraction is below 1: whether the cell is embedded at all
SPLITS = ("train", "test", "holdout")
ID = "cell_id"          # the optional column naming each cell (names)
# the columns a run adds to the cells table in its cells.tsv (run_folder.write_cells_table): t<k> are the coefficients,
# axis<k> the embedding's axes
RESULT_COLUMNS = ("status", "calls", "covered_bins", "level", "pseudogroup", "cluster", "umap_x", "umap_y")
RESULT_PATTERN = re.compile(r"(t|axis)\d+")


def read(settings: Settings) -> pl.DataFrame:
    """The cells table, checked, with h5 paths made absolute, fold as an integer, and the columns the method adds:
    _learns (whether the cell is a train cell the method learns from) and, when a fraction is below 1, _used
    (whether the cell is embedded at all)."""
    d, g, fractions = settings.data, settings.design, settings.fractions
    assert d.cells is not None, \
        f"{settings.path}: [data] cells is required to run (template-mc tree needs only the tree)"
    # identifying columns as written (a cell id 0012 keeps its zeros; 1.10 stays 1.10): the cell_id column, h5,
    # dataset, split and fold, read as text; fold is made an integer below
    ids = {ID, d.h5, d.dataset, g.split, g.fold}
    header = pl.read_csv(d.cells, separator="\t", n_rows=0).columns
    t = pl.read_csv(d.cells, separator="\t", infer_schema_length=100_000,
                    schema_overrides={c: pl.String for c in ids if c in header})
    taken = [c for c in t.columns if c in RESULT_COLUMNS or RESULT_PATTERN.fullmatch(c) or c in (LEARNS, USED)]
    assert not taken, f"{d.cells}: columns {taken} have the names of columns a run adds; rename them"
    needed = [d.h5, d.dataset, g.split, g.fold, *g.keep, *g.remove,
              *([g.fit_within] if g.fit_within else [])]
    missing = sorted({c for c in needed if c not in t.columns})
    assert not missing, f"{d.cells}: missing columns {missing}"
    here = d.cells.parent
    written = t[d.h5].cast(pl.String).to_list()           # the h5 paths as the table gives them
    t = t.with_columns(pl.Series(d.h5, [str((here / p).resolve()) for p in written]),
                       pl.col(d.dataset).cast(pl.String))
    dup = t.filter(pl.struct(d.h5, d.dataset).is_duplicated())
    assert dup.height == 0, f"two rows name the same cell: {dup[d.h5][0]} {dup[d.dataset][0]}"
    bad = t.filter(~pl.col(g.split).cast(pl.String).is_in(list(SPLITS)).fill_null(False))
    assert bad.height == 0, (f"{d.cells}: column {g.split} must be one of {', '.join(SPLITS)} for every cell "
                             f"({bad.height:,} are not)")
    t = t.with_columns((pl.col(g.split) == "train").alias(LEARNS))
    if fractions.train < 1 or fractions.test < 1:
        u = unit_numbers(written, t[d.dataset].to_list())
        split = t[g.split].cast(pl.String).to_numpy()
        used = np.where(split == "train", u < fractions.train, np.where(split == "test", u < fractions.test, True))
        t = t.with_columns(pl.Series(USED, used), (pl.col(LEARNS) & pl.Series(used)).alias(LEARNS))
    assert t[LEARNS].any(), "no train cells"
    bad = t.filter(~pl.col(g.fold).cast(pl.String).is_in(["0", "1"]).fill_null(False))
    assert bad.height == 0, f"{d.cells}: column {g.fold} must be 0 or 1 for every cell ({bad.height:,} are not)"
    t = t.with_columns(pl.col(g.fold).cast(pl.String).cast(pl.Int64))
    for f in (0, 1):
        assert (t[LEARNS] & (t[g.fold] == f)).any(), f"no train cells in fold {f}"
    return t


def names(settings: Settings, t: pl.DataFrame) -> pl.Series:
    """Each cell's name (a column cell), for tables that list cells: the cells table's cell_id column, else
    <h5>::<dataset>."""
    if ID in t.columns:
        return t[ID].cast(pl.String).alias("cell")
    d = settings.data
    return t.select(pl.concat_str([pl.col(d.h5).cast(pl.String), pl.col(d.dataset).cast(pl.String)],
                                  separator="::").alias("cell")).to_series()


def fingerprint(t: pl.DataFrame) -> str:
    """A short hash of the table's contents: its column names and values, in order."""
    h = hashlib.sha1()
    for c in t.columns:
        h.update(c.encode() + b"\0")
        h.update(t[c].cast(pl.String).fill_null("\0").str.join("\n").item().encode() + b"\0")
    return h.hexdigest()[:16]


def unit_numbers(h5: Sequence[str], datasets: Sequence[str]) -> NDArray[np.float64]:
    """Each cell's fixed number in [0, 1) (Fractions, module docstring): the first 13 hex digits of the SHA-1 hash of
    its h5 path and dataset, divided by 16^13. h5: the paths exactly as written in the cells table (relative paths
    stay relative), only tidied as text (os.path.normpath: "./wells/a.h5" is "wells/a.h5"); links are not followed,
    so the numbers do not depend on where the data lie."""
    out = np.empty(len(h5))
    for k, (f, ds) in enumerate(zip(h5, datasets)):
        out[k] = int(hashlib.sha1(f"{os.path.normpath(f)}\0{ds}".encode()).hexdigest()[:13], 16) / 16 ** 13
    return out


def design_columns(settings: Settings) -> list[str]:
    """The columns of the cells table the method's stages read: the cell (h5, dataset), its split, fold, the design's
    kept and removed factors and fit_within, the columns fit_on's condition names, and _learns."""
    d, g = settings.data, settings.design
    named = [d.h5, d.dataset, g.split, g.fold, *g.keep, *g.remove, *([g.fit_within] if g.fit_within else [])]
    if g.fit_on:
        named += pl.sql_expr(g.fit_on).meta.root_names()
    return list(dict.fromkeys([*named, LEARNS]))


def design_fingerprint(t: pl.DataFrame, settings: Settings) -> str:
    """The fingerprint of the design for the stage keys: the design columns only (design_columns), so a column added
    for another purpose (a label for the benchmark) remakes no stage. The _used column is left out: which cells are
    embedded matters only from the coefficients on, whose key has it."""
    return fingerprint(t.select(design_columns(settings)))


def used(t: pl.DataFrame) -> NDArray[np.bool_]:
    """Whether each cell is embedded (all of them unless a fraction is below 1)."""
    return t[USED].to_numpy() if USED in t.columns else np.ones(t.height, bool)


def learns(t: pl.DataFrame) -> NDArray[np.bool_]:
    """Whether each cell is a train cell the method learns from."""
    return t[LEARNS].to_numpy()
