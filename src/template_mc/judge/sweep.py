"""Sweeps: a grid of alternatives to the settings, each a full run judged by the same [benchmark] metrics.

    template-mc sweep SETTINGS --plan          every variant in the order it will run, and which need new slow stages
    template-mc sweep SETTINGS                 every variant, run and judged in that order (with a [benchmark]: the
                                               base run and its seed copies first; benchmark.run)
    template-mc sweep SETTINGS --trees-only    only the tree choices' trees and their browser files, no embedding

The alternatives ([sweep] in the settings), in two tiers by what a value costs:
  slow   hours per value at full scale: a tree remakes the tree stage and every stage after it, a design and
         region_set_pcs the region-set embedding (its correction and components) onward, pseudogroups the
         pseudogroups onward, max_templates and agreement_min the model onward, ridge the coefficients onward
           trees     [sweep.slow.trees]: combinations of the feature tree's sources
           designs   [[sweep.slow.designs]]: named choices of kept and removed factors. Each is declared as a whole,
                     for a reason: there is no grid over keep and remove separately. fit_within and fit_on keep
                     [design]'s unless the design sets them; an empty text ("") unsets them for that design
           settings  [sweep.slow]: lists of values for pseudogroups, region_set_pcs, max_templates, agreement_min,
                     ridge
  fast   only the embedding and its clusters are remade: seconds to minutes per value
           settings  [sweep.fast]: lists of values for agreement_power, clusters
Every combination is a variant (the full grid). Settings not swept keep their values from the settings file.

The order. Slow choices are the cost, so each one is followed by the whole fast grid before the next slow choice:
  for each tree choice                 (outermost: the most expensive to change, and the most different)
    for each combination of slow settings
      for each design                  (every design is tried on a tree before the next tree)
        for each combination of fast settings
The tree choices are ordered to cover the space early: first the settings' own [tree] order (if it is a choice),
then each time the choice farthest from all those already chosen (distance: 1 - shared sources / all sources of the
two, plus 0.25 x the share of positions holding different sources, so the same sources in another order are close
but not equal); ties are broken at random by [sweep] seed. A sweep stopped part way has tried the most varied trees.

A variant is named <name>[__sample<f>]__<part>__<part>..., one part per swept tier: the tree's sources joined by +,
the design's name, and setting=value for the swept slow and fast settings (a number written as short as it can be
without losing digits: settings.short_number: 1, 0.5, 0.1234561; variant names must differ). __sample<f> is there
when the sweep uses a fraction of the cells (below). Variants share the store: a stage two variants share
(the same tree, the same templates under another agreement_power) is made once, and a variant already made is not
run again. So a sweep can be stopped and restarted, and extending a grid runs only the new variants.

Fractions of the cells ([sweep] train_fraction, test_fraction; default 1): every sweep run, the base and its seed
copies included, uses that fixed, nested sample of the cells (cells.py), so a sweep is quicker and its runs are
compared on the same cells. Their names carry __sample<f>, so they never take the place of runs on all cells.

    template-mc sweep SETTINGS --full NAME [NAME ...]
reruns the named variants (as variants.tsv names them) on all cells, each with its own seed copies, together with
the base on all cells and its seed copies, and judges them: runs/<name>__full/. A variant's floor there combines its own
seed noise and the base's (benchmark.category_table). The holdout cells are judged only on all cells, once
(holdout.py).

Outputs (benchmark.run, with a [benchmark]): runs/<name>__benchmarks/ (benchmarks.tsv, summary.tsv, categories.tsv,
variants.tsv), written after every run. Without one: runs/<name>__sweep/variants.tsv and sweep.json (each variant's
stage keys). --trees-only writes runs/<name>__sweep/trees.tsv and trees.json (each tree's key), a file of its own, so
a later plain sweep does not overwrite it; template-mc clean keeps the stages both files name.
"""
import dataclasses
import itertools
import json
from pathlib import Path

import numpy as np
import polars as pl

from template_mc import pipeline, run_folder
from template_mc.io.store import Store
from template_mc.io.settings import OUTPUT_SETTINGS, Fractions, Settings, SweepDesign, short_number


# ---- the tree choices -----------------------------------------------------------------------------------------------
def tree_sources_and_priority(s: Settings) -> tuple[list[str], list[str]]:
    """(the sources the tree choices combine, their priority order: the order they take in a combination)."""
    assert s.tree is not None and s.sweep is not None and s.sweep.trees is not None, \
        f"{s.path}: needs [tree] and [sweep.slow.trees]"
    tr = s.sweep.trees
    sources = list(tr.sources or s.tree.sources)
    if tr.priority is not None:
        priority = [x for x in tr.priority if x in sources]
    else:
        priority = [x for x in s.tree.order if x in sources] + [x for x in s.tree.sources
                                                                 if x in sources and x not in s.tree.order]
    return sources, priority


def combinations(s: Settings) -> list[tuple[str, ...]]:
    """Every tree choice's source order, fewest sources first (before ordering: tree_choices)."""
    sources, priority = tree_sources_and_priority(s)
    assert s.sweep is not None and s.sweep.trees is not None, f"{s.path}: needs [sweep.slow.trees]"  # (checked there)
    tr = s.sweep.trees
    top = tr.max_sources if tr.max_sources is not None else len(sources)
    out = []
    for k in range(tr.min_sources, top + 1):
        for subset in itertools.combinations(priority, k):          # in priority order
            out.extend(itertools.permutations(subset) if not tr.ordered else [subset])
    return out


def tree_distance(a: tuple[str, ...], b: tuple[str, ...]) -> float:
    """1 - shared / all sources, plus 0.25 x the share of positions holding different sources."""
    sa, sb = set(a), set(b)
    jaccard = 1 - len(sa & sb) / len(sa | sb)
    n = max(len(a), len(b))
    order = sum(1 for k in range(n) if k >= len(a) or k >= len(b) or a[k] != b[k]) / n
    return jaccard + 0.25 * order


def tree_choices(s: Settings) -> list[tuple[str, ...]]:
    """The tree choices in the order they are tried (module docstring)."""
    rest = combinations(s)
    assert rest, f"{s.path}: [sweep.slow.trees] gives no combinations of sources"
    assert s.tree is not None and s.sweep is not None, f"{s.path}: needs [tree] and [sweep.slow.trees]"  # (checked)
    rng = np.random.default_rng(s.sweep.seed)
    own = tuple(s.tree.order)
    chosen = [own] if own in rest else [rest[int(rng.integers(len(rest)))]]
    rest = [c for c in rest if c != chosen[0]]
    while rest:
        d = np.array([min(tree_distance(c, x) for x in chosen) for c in rest])
        ties = np.flatnonzero(np.isclose(d, d.max()))
        pick = rest[int(ties[rng.integers(len(ties))])]
        chosen.append(pick)
        rest.remove(pick)
    return chosen


# ---- the variants ---------------------------------------------------------------------------------------------------
def _grid(pairs: tuple[tuple[str, tuple], ...]) -> list[dict]:
    """Every combination of the swept settings' values, as {setting: value}; one empty combination for none."""
    if not pairs:
        return [{}]
    names = [k for k, _ in pairs]
    return [dict(zip(names, values)) for values in itertools.product(*(v for _, v in pairs))]


@dataclasses.dataclass(frozen=True)
class Variant:
    """One variant: its settings (named as the module docstring says) and the choices that made it."""
    settings: Settings
    tree: tuple[str, ...] | None
    design: SweepDesign | None
    slow: dict
    fast: dict

    def row(self) -> dict:
        """What the variant sets, one column per swept part (for variants.tsv)."""
        out = {"run": self.settings.run.name}
        if self.tree is not None:
            out["tree"] = " > ".join(self.tree)
        if self.design is not None:
            out |= {"design": self.design.name, "keep": ", ".join(self.design.keep),
                    "remove": ", ".join(self.design.remove)}
        out |= {f"slow {k}": short_number(v) for k, v in self.slow.items()}
        out |= {f"fast {k}": short_number(v) for k, v in self.fast.items()}
        return out


def sample_tag(s: Settings) -> str:
    """The part of a sweep run's name that says it uses a fraction of the cells: __sample<train>[-<test>]."""
    sw = s.sweep
    if sw is None or (sw.train_fraction == 1 and sw.test_fraction == 1):
        return ""
    if sw.train_fraction == sw.test_fraction:
        return f"__sample{short_number(sw.train_fraction)}"
    return f"__sample{short_number(sw.train_fraction)}-{short_number(sw.test_fraction)}"


def base(s: Settings, full: bool = False) -> Settings:
    """The settings every variant starts from: the settings file's, at the sweep's fractions of the cells (named
    <name>__sample<f>), or with full on all cells (named <name>)."""
    sw = s.sweep
    tr, te = (1.0, 1.0) if full or sw is None else (sw.train_fraction, sw.test_fraction)
    return dataclasses.replace(s, fractions=Fractions(tr, te),
                               run=dataclasses.replace(s.run, name=s.run.name + ("" if full else sample_tag(s))),
                               sweep=None)


def make(s: Settings, tree: tuple[str, ...] | None, design: SweepDesign | None, slow: dict, fast: dict) -> Variant:
    """A variant of s (the base: base()), its fractions kept."""
    parts = []
    t, d, m = s.tree, s.design, s.method
    if tree is not None:
        assert t is not None, f"{s.path}: a sweep over trees needs [tree]"
        t = dataclasses.replace(t, order=tuple(tree))
        parts.append("+".join(tree))
    if design is not None:
        # fit_within, fit_on: not given (None) keeps [design]'s; "" unsets it; any other text replaces it
        d = dataclasses.replace(d, keep=design.keep, remove=design.remove,
                                fit_within=d.fit_within if design.fit_within is None else (design.fit_within or None),
                                fit_on=d.fit_on if design.fit_on is None else (design.fit_on or None))
        parts.append(design.name)
    for k, v in {**slow, **fast}.items():
        parts.append(f"{k}={short_number(v)}")
    out_fast = {k: v for k, v in fast.items() if k in OUTPUT_SETTINGS}       # [outputs] clusters
    m = dataclasses.replace(m, **slow, **{k: v for k, v in fast.items() if k not in OUTPUT_SETTINGS})
    name = "__".join([s.run.name, *parts])
    v = dataclasses.replace(s, tree=t, design=d, method=m, outputs=dataclasses.replace(s.outputs, **out_fast),
                            sweep=None,
                            run=dataclasses.replace(s.run, name=name))
    return Variant(v, tree, design, slow, fast)


def variants(s: Settings, full: bool = False) -> list[Variant]:
    """Every variant, in the order they run (module docstring); at the sweep's fractions, or with full on all
    cells."""
    sw = s.sweep
    assert sw is not None
    b0 = base(s, full)
    trees = tree_choices(s) if sw.trees is not None else [None]
    designs = list(sw.designs) or [None]
    out = []
    for tree in trees:
        for slow in _grid(sw.slow):
            for design in designs:
                for fast in _grid(sw.fast):
                    out.append(make(b0, tree, design, slow, fast))
    names = [v.settings.run.name for v in out]
    repeated = sorted({n for n in names if names.count(n) > 1})
    assert not repeated, f"{s.path}: [sweep] gives several variants named alike: {repeated[:3]}"
    return out


def find(s: Settings, names: list[str]) -> list[Variant]:
    """The named variants on all cells: names as the sweep ran them (<name>__sample<f>__...) or as on all cells."""
    sampled, full = variants(s), variants(s, full=True)
    by = {v.settings.run.name: f for v, f in zip(sampled, full)} | {f.settings.run.name: f for f in full}
    missing = [n for n in names if n not in by]
    assert not missing, (f"sweep --full: no variants {missing}; the variants are listed in variants.tsv "
                         f"(e.g. {sampled[0].settings.run.name})")
    return [by[n] for n in names]


# ---- the plan -------------------------------------------------------------------------------------------------------
SLOW_STAGES = ("tree", "region_embedding", "pseudogroups", "profiles", "model", "coefficients")


def plan_table(s: Settings) -> pl.DataFrame:
    """Every variant in order, with the slow stages it needs that neither the store nor an earlier variant (or its
    partition twins) has made."""
    from template_mc.judge import benchmark
    from template_mc.io import cells as C
    store = Store(s.run.store)
    made: set[str] = set()
    rows = []
    for k, v in enumerate(variants(s), 1):
        runs = [v.settings]
        if v.settings.benchmark is not None:
            runs += [x for pair in benchmark.twins_of(v.settings).values() for x in pair]
        new: dict[str, int] = {}
        for r in runs:
            nodes = pipeline.plan(r, C.read(r))
            for name in SLOW_STAGES:
                if name in nodes and nodes[name].key not in made and not store.done(nodes[name].key):
                    made.add(nodes[name].key)
                    new[name] = new.get(name, 0) + 1
        rows.append({"order": k, **v.row(),
                     "new slow stages": ", ".join(f"{n} x{c}" if c > 1 else n for n, c in new.items()) or "-",
                     "new model fits": new.get("model", 0)})
    return pl.DataFrame(rows)


def plan_text(s: Settings) -> str:
    """--plan's text: the counts of variants, new model fits and swept values, then plan_table."""
    t = plan_table(s)
    fits = int(t["new model fits"].sum())
    sw = s.sweep
    assert sw is not None, f"{s.path}: needs [sweep]"
    head = [f"{t.height} variants; {fits} new model fits (the slow part; partition twins included)",
            f"slow: trees {len(tree_choices(s)) if sw.trees else 'not swept'}, "
            f"designs {len(sw.designs) or 'not swept'}, "
            + (", ".join(f"{k} {list(map(short_number, v))}" for k, v in sw.slow) or "no slow settings"),
            "fast: " + (", ".join(f"{k} {list(map(short_number, v))}" for k, v in sw.fast) or "no fast settings")]
    with pl.Config(tbl_rows=10_000, tbl_cols=50, fmt_str_lengths=60, tbl_width_chars=250):
        return "\n".join(head) + "\n" + str(t.drop("run"))


# ---- running --------------------------------------------------------------------------------------------------------
def run(s: Settings, trees_only: bool = False, genome: str | None = None, log=print, browser: bool = True) -> Path:
    """Every variant (module docstring); returns the summary folder."""
    if trees_only:
        return _trees_only(s, genome, log, browser)
    if s.benchmark is not None:
        from template_mc.judge import benchmark
        return benchmark.run(s, log=log)
    out = s.run.runs / f"{s.run.name}__sweep"
    out.mkdir(parents=True, exist_ok=True)
    rows, keys = [], {}
    vs = variants(s)
    for i, v in enumerate(vs, 1):
        log(f"sweep {i}/{len(vs)}: {v.settings.run.name}")
        nodes = pipeline.run(pipeline.Context(v.settings, log=log))
        rows.append(v.row())
        keys[v.settings.run.name] = {"stages": {name: n.key for name, n in nodes.items()}}
        pl.DataFrame(rows).write_csv(out / "variants.tsv", separator="\t")
        (out / "sweep.json").write_text(json.dumps({"settings_file": str(s.path), "variants": keys}, indent=1) + "\n")
    log(f"sweep: {out / 'variants.tsv'}")
    return out


def _trees_only(s: Settings, genome: str | None, log, browser: bool) -> Path:
    """Only the tree choices' trees (and browser files): runs/<name>__sweep/trees.tsv, and trees.json with each
    tree's key for template-mc clean."""
    choices = tree_choices(s)
    out = s.run.runs / f"{s.run.name}__sweep"
    out.mkdir(parents=True, exist_ok=True)
    rows, keys = [], {}
    for i, tree in enumerate(choices, 1):
        v = make(base(s, full=True), tree, None, {}, {}).settings
        log(f"sweep {i}/{len(choices)}: tree {' > '.join(tree)}")
        stage = pipeline.build_tree(v, log=log)
        node = pipeline.tree_node(v)
        leaves = pl.read_csv(stage / "leaves.tsv", separator="\t")
        if leaves.height and browser:
            run_folder.export_tree(v, node, stage, v.run.runs / v.run.name / "tree", genome=genome or v.data.genome,
                                 log=log)
        rows.append({"variant": v.run.name, "sources": " > ".join(tree), "n_sources": len(tree),
                     "region_sets": leaves.height,
                     "cgs_in_region_sets": int(leaves["cgs"].sum()) if leaves.height else 0, "tree_key": node.key})
        keys[v.run.name] = {"sources": list(tree), "stages": {"tree": node.key}}
        pl.DataFrame(rows).write_csv(out / "trees.tsv", separator="\t")
        (out / "trees.json").write_text(json.dumps({"settings_file": str(s.path), "variants": keys}, indent=1) + "\n")
    return out
