"""template-mc check: everything a run will need, checked before anything long starts.

    template-mc check SETTINGS

Each check prints one line, OK, NOTE, WARN or FAIL, and the command ends with a count of each; it exits with status 1
if anything failed. It writes nothing: it only reads the settings, the cells table, a sample of the h5 files, the
reference and the tree's source files.

  settings     the file loads (every setting known and of the right type)
  files        the reference, the cells table, the region sets (a tree's source files, [data] region_sets, or the
               default genome blocks) and the [benchmark] files exist
  cells        the cells table reads (columns, split and fold values, no repeated cell); counts by split and fold
  h5 files     every h5 file exists; for a sample of cells (SAMPLE, spread over the files), the calls dataset exists,
               has the columns chr, pos, c and t, and its positions land on reference CGs (at least [data]
               min_reference_match); and which position base fits: the share of positions exactly on a CG's C
               counting from 0 and from 1 (cache.py accepts a call on the C or one after, so a base that is off by
               one can still pass its check)
  design       the correction can be fitted (removed factors told apart from kept ones in every fit_within block),
               and which combinations of kept and removed factors lack train cells in a fold
  sizes        pseudogroups and [outputs] clusters at most the train cells
  tree         each source's labels and the share of reference CGs they cover; WARN for a source covering under
               1% of CGs or with more than 1,000 labels (most then end up pooled into "other")
  benchmark    the roles, given or inferred (settings.infer_roles), name columns of the cells table; the judged
               split has cells; where the design and the roles disagree (benchmark.design_warnings)
  disk         free space where the store goes
"""
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
import polars as pl

SAMPLE = 40                  # cells read from the h5 files
SMALL_SOURCE = 0.01          # a tree source labelling fewer than this share of the reference's CGs: WARN
MANY_LABELS = 1000           # a tree source with more labels than this: WARN
BASE_MARGIN = 0.2            # the other position base fits better by at least this share of positions: FAIL


@dataclass
class Report:
    lines: list[tuple[str, str]] = field(default_factory=list)
    say: Callable[[str], object] = print

    def add(self, level: str, text: str) -> None:
        self.lines.append((level, text))
        self.say(f"{level:4s}  {text}")

    def count(self, level: str) -> int:
        return sum(1 for x, _ in self.lines if x == level)


def run(path: Path, say=print) -> Report:
    """Every check (module docstring), in order; a failure that makes later checks meaningless ends the run."""
    from template_mc.io.settings import load
    r = Report(say=say)
    try:
        s = load(path)
    except (AssertionError, ValueError, TypeError, KeyError, OSError) as e:
        r.add("FAIL", f"settings: {e}")
        return _end(r)
    r.add("OK", f"settings: {path} loads")
    if not _files(s, r):
        return _end(r)
    t = _cells(s, r)
    if t is None:
        return _end(r)
    _h5(s, t, r)
    _design(s, t, r)
    _sizes(s, t, r)
    _region_sets(s, r)
    _benchmark(s, t, r)
    _disk(s, r)
    return _end(r)


def _end(r: Report) -> Report:
    r.say(f"\n{r.count('FAIL')} failed, {r.count('WARN')} warnings, {r.count('NOTE')} notes, {r.count('OK')} ok")
    return r


def _files(s, r: Report) -> bool:
    from template_mc.judge import benchmark
    ok = True
    named = {"[data] reference": s.data.reference, "[data] cells": s.data.cells}
    if s.data.region_sets is not None:
        named["[data] region_sets"] = s.data.region_sets
    if s.tree is not None:
        named |= {f"[tree.sources.{n}] file": src.file for n, src in s.tree.sources.items()}
    if s.benchmark is not None:
        b = s.benchmark
        for k in ("partitions", "regions_should", "regions_shouldnt", "regions", "deviations", "scripts"):
            named |= {f"[benchmark] {k} {Path(x).name}": Path(x) for x in getattr(b, k)}
    missing = [f"{k}: {p}" for k, p in named.items() if p is None or not Path(p).exists()]
    for m in missing:
        r.add("FAIL", f"files: missing {m}")
        ok = False
    if not missing:
        r.add("OK", f"files: all {len(named)} named files exist")
    if s.benchmark is not None:
        try:
            benchmark.region_names(s)
        except AssertionError as e:
            r.add("FAIL", f"files: {e}")
    return ok and s.data.cells is not None


def _cells(s, r: Report) -> pl.DataFrame | None:
    from template_mc.io import cells
    try:
        t = cells.read(s)
    except (AssertionError, pl.exceptions.PolarsError, OSError) as e:
        r.add("FAIL", f"cells: {e}")
        return None
    split = dict(t[s.design.split].value_counts().iter_rows())
    fold = dict(t.filter(pl.col(cells.LEARNS))[s.design.fold].value_counts().iter_rows())
    r.add("OK", f"cells: {t.height:,} cells; by split " + ", ".join(f"{k} {v:,}" for k, v in sorted(split.items()))
          + "; train cells by fold " + ", ".join(f"{k}: {v:,}" for k, v in sorted(fold.items())))
    return t


def _h5(s, t: pl.DataFrame, r: Report) -> None:
    from template_mc.method import amethyst
    from template_mc.method.cache import check_reference_match
    from template_mc.io.reference import load_cgs
    d = s.data
    files = t[d.h5].unique().to_list()
    missing = [f for f in files if not Path(f).exists()]
    if missing:
        r.add("FAIL", f"h5 files: {len(missing):,} of {len(files):,} missing, e.g. {missing[:3]}")
        return
    r.add("OK", f"h5 files: all {len(files):,} exist")
    cgs = load_cgs(d.reference, d.chromosomes)
    # a sample spread over the files: one cell from each of SAMPLE files first
    t = t.with_row_index("_row").sample(fraction=1.0, shuffle=True, seed=0)
    pick = t.unique(d.h5, keep="first", maintain_order=True).head(SAMPLE)
    if pick.height < SAMPLE:
        pick = pl.concat([pick, t.filter(~pl.col("_row").is_in(pick["_row"].implode())).head(SAMPLE - pick.height)])
    bad, rows, matched = [], 0, 0
    exact = {0: [0, 0], 1: [0, 0]}                 # base: [positions, exactly on a CG's C]
    for f, ds in pick.select(d.h5, d.dataset).iter_rows():
        try:
            with h5py.File(f, "r") as h:
                if ds not in h:
                    bad.append(f"{f}: no dataset {ds}")
                    continue
                node = h[ds]
                if not isinstance(node, h5py.Dataset):        # a group (or type) by that name holds no calls
                    bad.append(f"{f}: {ds} is not a dataset")
                    continue
                names = node.dtype.names or ()
                if not {"chr", "pos", "c", "t"} <= set(names):
                    bad.append(f"{f}:{ds} has columns {names}, not chr, pos, c, t")
                    continue
                calls = amethyst.cell_calls(h, ds, cgs, d.position_base)
                rows, matched = rows + calls.rows, matched + calls.matched
                table = node[()]
        except OSError as e:
            bad.append(f"{f}: {e}")
            continue
        add_exact(exact, table, cgs)
    for b_ in bad[:5]:
        r.add("FAIL", f"h5 calls: {b_}")
    if len(bad) > 5:
        r.add("FAIL", f"h5 calls: {len(bad) - 5} more sampled cells unreadable")
    if rows == 0:
        r.add("FAIL", "h5 calls: no sampled cell has calls on the reference's chromosomes (chromosome names?)")
        return
    try:
        share = check_reference_match(matched, rows, d.min_reference_match, f"{pick.height} sampled cells")
        r.add("OK", f"h5 calls: {pick.height} sampled cells, {share:.1%} of their rows on a reference CG "
                    f"(minimum {d.min_reference_match:.0%})")
    except AssertionError as e:
        r.add("FAIL", f"h5 calls: {e}")
    on = {b_: x[1] / max(x[0], 1) for b_, x in exact.items()}
    best = max(on, key=lambda b_: on[b_])
    text = f"position base: exactly on a CG's C counting from 0: {on[0]:.1%}, from 1: {on[1]:.1%}"
    if best != d.position_base and on[best] - on[d.position_base] >= BASE_MARGIN:
        r.add("FAIL", f"{text}; the settings say {d.position_base}: set [data] position_base = {best}")
    else:
        r.add("OK", f"{text}; position_base = {d.position_base}")


def add_exact(exact: dict[int, list[int]], table: np.ndarray, cgs) -> None:
    """Adds one calls table's positions to exact ({base: [positions, exactly on a reference CG's C]}), counting the
    table's positions from 0 and from 1."""
    chrom, pos = table["chr"].astype("U"), table["pos"].astype(np.int64)
    for c, ref in cgs.items():
        at = pos[chrom == c]
        if not len(at) or not len(ref):
            continue
        for base in (0, 1):
            i = np.clip(np.searchsorted(ref, at - base), 0, len(ref) - 1)
            exact[base][0] += len(at)
            exact[base][1] += int((ref[i] == at - base).sum())


def _design(s, t: pl.DataFrame, r: Report) -> None:
    from template_mc.io import cells
    from template_mc.method import correction
    g = s.design
    try:
        correction.fit(t, g)
        r.add("OK", f"design: keep {list(g.keep)}, remove {list(g.remove)}"
                    + (f", fit_within {g.fit_within}" if g.fit_within else "") + ": the correction can be fitted")
    except (AssertionError, ValueError, np.linalg.LinAlgError) as e:
        r.add("FAIL", f"design: {e}")
    factors = [*g.keep, *g.remove]
    if not factors:
        return
    train = t.filter(pl.col(cells.LEARNS))
    folds = train.group_by(factors).agg(pl.col(g.fold).n_unique().alias("folds"), pl.len().alias("cells"))
    one = folds.filter(pl.col("folds") < 2)
    if one.height:
        example = ", ".join(f"{k}={v}" for k, v in one.row(0, named=True).items() if k in factors)
        r.add("WARN", f"design: {one.height} of {folds.height} combinations of kept and removed factors have train "
                      f"cells in one fold only (e.g. {example}): their cells are scored on a model fitted without "
                      f"cells like them")
    else:
        r.add("OK", f"design: all {folds.height} combinations of kept and removed factors have train cells in both "
                    f"folds")


def _sizes(s, t: pl.DataFrame, r: Report) -> None:
    from template_mc.io import cells
    train = int(t[cells.LEARNS].sum())
    for name, k in (("[method] pseudogroups", s.method.pseudogroups), ("[outputs] clusters", s.outputs.clusters)):
        if k > train:
            r.add("FAIL", f"sizes: {name} = {k}, but only {train:,} train cells")
    if s.method.pseudogroups <= train and s.outputs.clusters <= train:
        r.add("OK", f"sizes: {s.method.pseudogroups} pseudogroups and {s.outputs.clusters} clusters from "
                    f"{train:,} train cells")


def _region_sets(s, r: Report) -> None:
    from template_mc.io.reference import labels_of_cgs, load_cgs, read_intervals
    if s.tree is None and s.data.region_sets is None:
        cgs = load_cgs(s.data.reference, s.data.chromosomes)
        n = sum(int(p[-1]) // s.data.blocks_bp + 1 for p in cgs.values() if len(p))
        r.add("NOTE", f"region sets: none given, so genome blocks of {s.data.blocks_bp:,} bp (about {n:,} region "
                      f"sets); a [tree] or [data] region_sets can follow once the first run works")
        return
    cgs = load_cgs(s.data.reference, s.data.chromosomes)
    total = sum(len(p) for p in cgs.values())
    files = ({f"[tree.sources.{n}]": src.file for n, src in s.tree.sources.items()} if s.tree is not None
             else {"[data] region_sets": s.data.region_sets})
    for where, f in files.items():
        try:
            names, of_cg = labels_of_cgs(cgs, read_intervals(f))
        except (ValueError, AssertionError) as e:
            r.add("FAIL", f"region sets: {where}: {e}")
            continue
        covered = sum(int((v >= 0).sum()) for v in of_cg.values())
        text = f"region sets: {where}: {len(names):,} labels on {covered / total:.1%} of the reference's CGs"
        if covered == 0:
            r.add("FAIL", f"{text} (chromosome names, or the wrong genome?)")
        elif covered / total < SMALL_SOURCE or len(names) > MANY_LABELS:
            why = ("few CGs: as a source that keeps unlabeled CGs it splits off little; with drop_unlabeled it keeps "
                   "little" if covered / total < SMALL_SOURCE else
                   "many labels: most will be too small for min_cgs and pooled into \"other\"; consider "
                   "template-mc-regions cluster or relabel")
            r.add("WARN", f"{text}: {why}")
        else:
            r.add("OK", text)


def _benchmark(s, t: pl.DataFrame, r: Report) -> None:
    from template_mc.judge import benchmark
    b = s.benchmark
    if b is None:
        r.add("NOTE", "benchmark: no [benchmark] section (template-mc run makes the embedding without judging it)")
        return
    for line in benchmark.roles_report(s):
        r.add("NOTE", line.strip())
    try:
        n = len(benchmark.declared(s))
        r.add("OK", f"benchmark: {n} metrics ({len(b.metrics)} declared in [[benchmark.metric]])")
    except (AssertionError, ValueError, KeyError) as e:
        r.add("FAIL", f"benchmark metrics: {e}")
    if not b.unit:
        r.add("WARN", "benchmark: no unit (the biological replicate, e.g. embryo, organoid, donor): most built-in "
                      "metrics need one")
    columns = set(t.columns)
    run_columns = {"calls", "level", "cluster"}           # added by the run
    needed = [x for x in (b.unit, *b.condition, *b.within_unit, *b.between_unit, *b.labels, *b.by) if x]
    needed += [x for x in b.covariates if x not in run_columns]
    missing = sorted({x for x in needed if x not in columns})
    if missing:
        r.add("FAIL", f"benchmark: the cells table has no columns {missing}")
    judged = t.filter(pl.col(s.design.split).is_in(list(b.evaluate))).height
    if judged == 0:
        r.add("FAIL", f"benchmark: no cells with split {list(b.evaluate)} to judge")
    else:
        r.add("OK", f"benchmark: {judged:,} cells judged (split {list(b.evaluate)})")
    for w in benchmark.design_warnings(s):
        r.add("WARN", f"benchmark: the design {w}")


def _disk(s, r: Report) -> None:
    p = Path(s.run.store)
    while not p.exists() and p != p.parent:
        p = p.parent
    free = shutil.disk_usage(p).free / 1e9
    r.add("NOTE", f"disk: {free:,.0f} GB free at {p} (the store: {s.run.store})")
