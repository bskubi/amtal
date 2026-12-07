"""Benchmarks: every run judged the same way, by the neighbour metrics of the metric engine (metrics.py), made from
the experiment's design roles and declared in [benchmark], plus your own scripts if you have any.

    template-mc run SETTINGS                  with a [benchmark]: the run, then judge (its partition twins made where
                                              missing, then every metric)
    template-mc benchmark SETTINGS            the judged runs below, each made where missing and judged, in order
    template-mc benchmark SETTINGS --list     the metric engine's description and the metrics these settings judge by

Design roles ([benchmark] in the settings; the schema that fits MOMA, organoids, PBMC alike)
  unit          the biological replicate (embryo, organoid, donor)
  condition     the biology units sharing it should match (timepoint; line and day)
  within_unit   technical factors that vary inside one unit (plate, well, sequencing run)
  between_unit  technical factors that separate whole units (prep)
  covariates    per-cell nuisance values (calls, level: columns of the run's cells.tsv)
  labels        optional independent cell labels
  evaluate      the split values whose cells are judged (test); pool: those that can be neighbours (train, test);
                holdout cells are never either

The judged runs (judged_runs; with_seed_copies builds every list of runs judged together)
  the base run   the settings as given
  seed copies    with seed_floor: the base run with [run] seed + 1 ... + seed_copies, named <name>__seed<k> (k = the
                 copy's number, 1 ... seed_copies). How a metric moves between a run and its seed copies is its noise,
                 from which each difference between runs gets a floor (category_table)
  sweep variants every [sweep] variant, if the settings have one, in the sweep's order (sweep.py)
  twins          for each of [benchmark] partitions (genome partition BEDs: template-mc-regions partition): every
                 judged run again on each half of the partition ([run] partition, half), named <run>__<partition>_1
                 and _2. They are inputs of the held_out_genome metrics, not judged themselves. judge makes them, and
                 template-mc run calls judge, so a run with a [benchmark] is always judged in full
All are ordinary runs sharing the store, so stages they share are made once, and a run whose folder is already up to
date (its run.json lists exactly the stages its settings plan) is not run again.

Judging one run (judge_folder), into <run>/benchmarks/ (benchmarks_holdout/ for the holdout, holdout.py):
  1. the roles' columns are checked in the run's cells.tsv (check_roles)
  2. your own scripts ([benchmark] scripts), if any: each gets context.json and writes <script>.tsv (the contract:
     judge/user_scripts.py); a script that fails is recorded as a row with an empty value and the others still run
  3. the engine's inputs: split cells ([benchmark] split_cells; half_cells.py), region embeddings
     ([benchmark] regions_should, regions_shouldnt, regions; attribute.region_embeddings) and deviations
     ([benchmark] deviations; deviations.py), as far as the metrics need them
  4. every metric on the run (judging.judge_run)
  Writes benchmarks.tsv (the metrics' rows, then the scripts' rows) and cells.tsv (the cells judged). Steps 2 to 4
  are in the checkpoint store, each made once per key (stored): judging a run again finds them, and a changed BED
  file, script, twin or cells table makes what depends on it again. judged.json lists the store keys used.

Outputs of template-mc benchmark, rewritten after every run: runs/<name>__benchmarks/. A summary that cannot be
written yet (no run judged so far; categories.tsv while the base is not judged) is removed rather than left from an
earlier invocation, so every file there is this invocation's
  benchmarks.tsv   run, benchmark, category, metric, target, value, n, note: every judged run's rows
  summary.tsv      one row per metric (by category), one column per run, and with seed copies floor_log
                   (write_summaries)
  categories.tsv   per variant and category: metrics better, worse and within the floor against the base run
                   (category_table)
  variants.tsv     one row per run: what it sets, design warnings, and whether it was judged or failed

Categories (declare.CATEGORIES): every metric has one. Built-in metrics take theirs from the role they are made from
(technical: within_unit_mixing, replicate_units, nuisance, sensitivity of shouldn't regions; biological:
condition_structure, labels, deviations, sensitivity of should regions; reproducibility: held_out_genome,
split_cells); [benchmark] categories re-files a group; declared metrics name theirs; script rows may carry a category
column (default "other"). Categories come from the roles, never from a run's kept and removed factors, so every
variant of a sweep is judged by the same metrics in the same categories. A design that keeps a factor the roles call
technical, or removes one they call biology, is reported (design_warnings), not re-filed.
"""
import dataclasses
import json
import subprocess
import sys
import traceback
from pathlib import Path

import polars as pl

from template_mc.io import cells as C
from template_mc.io import bed
from template_mc.judge import judging
from template_mc.judge import declare, report
from template_mc import pipeline
from template_mc.judge.report import COLUMNS, SCHEMA
from template_mc.io.settings import Settings
from template_mc.io.store import Node, Store, file_fingerprint
from template_mc.util.resources import Monitor

SCRIPT_COLUMNS = ["benchmark", "metric", "value", "n", "note"]     # required of a script; category and target optional


# ---- what a run is judged by ----------------------------------------------------------------------------------------
def declared(s: Settings) -> list[dict]:
    """The metrics a run is judged by: those made from the roles (unless builtin_metrics = false), then the
    declared ones, each with its category ([benchmark] categories re-files a group)."""
    from template_mc.judge.deviations import declared_labels
    b = s.benchmark
    assert b is not None
    made = (declare.builtin(b, list(partition_names(s)), list(b.split_cells), list(region_names(s, "should")),
                            list(region_names(s, "shouldnt")), declared_labels(list(b.deviations)),
                            b.deviation_shuffles, s.design.split)
            if b.builtin_metrics else [])
    out = made + [declare.check(dict(m)) for m in b.metrics]
    refile = dict(b.categories)
    unknown = sorted(set(refile) - {d["group"] for d in out})
    assert not unknown, f"[benchmark] categories: no metrics in groups {unknown}"
    for d in out:
        d["category"] = refile.get(d["group"], d["category"])
    return out


def roles_report(s: Settings) -> list[str]:
    """The benchmark's roles, each marked given or inferred (settings.infer_roles), and its genome partitions."""
    b = s.benchmark
    assert b is not None
    out = [f"benchmark roles: unit {b.unit or '(none)'}"]
    for r in ("condition", "within_unit", "between_unit"):
        out.append(f"  {r}: {list(getattr(b, r)) or '(none)'}" + ("  (inferred)" if r in b.inferred else ""))
    parts = list(b.partitions) + [f"{m} (genome_halves)" for m in b.genome_halves]
    out.append(f"  genome partitions: {parts or '(none)'}")
    return out


def design_warnings(s: Settings) -> list[str]:
    """Where a run's design and its [benchmark] roles disagree: a kept factor the benchmark calls technical (its
    metrics will penalise what the design keeps), or a removed one it calls biology."""
    b, d = s.benchmark, s.design
    assert b is not None, f"{s.path}: needs [benchmark]"
    out = [f"keeps {c}, which [benchmark] calls technical ({role})" for c in d.keep
           for role, cols in (("within_unit", b.within_unit), ("between_unit", b.between_unit)) if c in cols]
    out += [f"removes {c}, which [benchmark] calls biology ({role})" for c in d.remove
            for role, cols in (("condition", b.condition), ("labels", b.labels)) if c in cols]
    return out


def scripts(s: Settings) -> list[tuple[str, Path]]:
    """(name, path) of the user's own scripts."""
    assert s.benchmark is not None
    out = []
    for x in s.benchmark.scripts:
        p = Path(x)
        assert p.exists(), f"[benchmark] scripts: {p} does not exist"
        out.append((p.stem, p))
    return out


def partition_names(s: Settings) -> dict[str, Path]:
    """{name: path} of the [benchmark] partitions: the files given, then one per genome_halves method (made by
    genome_halves_file the first time)."""
    if not s.benchmark:
        return {}
    files = [*s.benchmark.partitions, *(genome_halves_file(s, m) for m in s.benchmark.genome_halves)]
    return bed.file_names(files, "[benchmark] partitions and genome_halves")


def genome_halves_file(s: Settings, method: str) -> Path:
    """The partition of the run's reference by method (size, cgs or blocks; partition.build), as
    <runs>/genome_halves/<method>.bed, named <method> in the metrics. Made once: a file already there is kept, so
    the twins' stage keys (which hold its fingerprint) stay valid; delete it to remake it."""
    from template_mc.io import partition
    path = s.run.runs / "genome_halves" / f"{method}.bed"
    if not path.exists():
        rows = partition.build(method, s.data.reference, s.data.chromosomes, s.data.chrom_sizes)
        table = pl.DataFrame(rows, schema={"chrom": pl.String, "start": pl.Int64, "end": pl.Int64,
                                           "label": pl.String}, orient="row")
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        bed.write(part, table, bed.provenance("template-mC, [benchmark] genome_halves", extra=[f"partition by {method}"],
                                              inputs={"reference": s.data.reference}))
        part.replace(path)
    return path


def region_names(s: Settings, which: str = "all") -> dict[str, Path]:
    """{name: path} of the [benchmark] region files: should, shouldnt, more ([benchmark] regions), or all of them in
    that order (where files overlap, the first listed wins in the region embeddings)."""
    b = s.benchmark
    assert b is not None, f"{s.path}: needs [benchmark]"
    lists = {"should": b.regions_should, "shouldnt": b.regions_shouldnt, "more": b.regions}
    return bed.file_names([p for k in (["should", "shouldnt", "more"] if which == "all" else [which])
                           for p in lists[k]], "[benchmark] region files")


# ---- the judged runs ------------------------------------------------------------------------------------------------
def renamed(s: Settings, suffix: str, **run) -> Settings:
    """The settings with suffix added to the run's name and the given [run] settings changed; no [sweep]."""
    return dataclasses.replace(s, run=dataclasses.replace(s.run, name=f"{s.run.name}{suffix}", **run), sweep=None)


def twins_of(r: Settings) -> dict[str, tuple[Settings, Settings]]:
    """{partition name: (the run on half 1, the run on half 2)}; none for a run that is itself on one half. Twins are
    plain runs (no [benchmark]): only their cells.tsv is read."""
    if r.run.partition is not None:
        return {}

    def half(name: str, path: Path, h: int) -> Settings:
        return dataclasses.replace(renamed(r, f"__{name}_{h}", partition=path, half=h), benchmark=None)
    return {name: (half(name, path, 1), half(name, path, 2)) for name, path in partition_names(r).items()}


def seed_copies(r: Settings, n: int = 1) -> list[Settings]:
    """The run again with [run] seed + 1 ... seed + n, the k-th named <name>__seed<k>."""
    return [renamed(r, f"__seed{k}", seed=r.run.seed + k) for k in range(1, n + 1)]


# The roles of the runs judged together (variants.tsv's column role). run_set reads the base, its seed copies and
# each variant's own seed copies from these roles.
BASE, SEED_FLOOR, VARIANT, VARIANT_SEED = "base", "seed floor", "variant", "variant seed"


def with_seed_copies(base: Settings, variants: list[tuple[Settings, dict]], base_copies: int,
                     own_copies: int) -> list[tuple[Settings, dict]]:
    """The runs judged together, in the order they run, each with its row of variants.tsv: the base run, its
    base_copies seed copies, then each variant (with what it sets, its row) followed by its own_copies seed copies.
    Every row has run, role (BASE, SEED_FLOOR, VARIANT, VARIANT_SEED), "copy of" (the run a seed copy copies; empty
    for the others) and "design warnings" (design_warnings)."""
    runs = [(base, {"run": base.run.name, "role": BASE, "copy of": ""})]
    runs += [(r, {"run": r.run.name, "role": SEED_FLOOR, "copy of": base.run.name})
             for r in seed_copies(base, base_copies)]
    for v, row in variants:
        runs.append((v, {**row, "run": v.run.name, "role": VARIANT, "copy of": ""}))
        runs += [(r, {"run": r.run.name, "role": VARIANT_SEED, "copy of": v.run.name})
                 for r in seed_copies(v, own_copies)]
    return [(r, {**row, "design warnings": "; ".join(design_warnings(r))}) for r, row in runs]


def judged_runs(s: Settings) -> list[tuple[Settings, dict]]:
    """Every judged run of template-mc benchmark with what it sets (variants.tsv), in the order they run: the base
    run, its seed copies (with seed_floor), then the [sweep] variants in the sweep's order (sweep.variants), without
    seed copies of their own. With a [sweep], all at the sweep's fractions of the cells (sweep.base). Each is judged
    with its twins (judge)."""
    from template_mc.judge import sweep
    b = s.benchmark
    assert b is not None
    variants = [(v.settings, v.row()) for v in sweep.variants(s)] if s.sweep is not None else []
    return with_seed_copies(sweep.base(s), variants, b.seed_copies if b.seed_floor else 0, 0)


def full_runs(s: Settings, names: list[str]) -> list[tuple[Settings, dict]]:
    """The runs of sweep --full and of the holdout: the base on all cells, then the named [sweep] variants on all
    cells (sweep.find; none for no names), each with [benchmark] seed_copies seed copies of its own."""
    from template_mc.judge import sweep
    assert s.benchmark is not None
    assert not names or s.sweep is not None, f"{s.path}: variants {names} name [sweep] variants: there is no [sweep]"
    variants = [(v.settings, v.row()) for v in sweep.find(s, names)] if names else []
    n = s.benchmark.seed_copies
    return with_seed_copies(sweep.base(s, full=True), variants, n, n)


def up_to_date(s: Settings) -> bool:
    """Whether the run folder exists, its run.json lists exactly the stages the settings plan, and its cells.tsv was
    written from the cells table as it is now (stage keys see only the design columns, but cells.tsv carries every
    column, which judging reads: a changed label or benchmark column must rewrite it)."""
    folder = s.run.runs / s.run.name
    if not (folder / "run.json").exists() or not (folder / "cells.tsv").exists():
        return False
    cells = C.read(s)
    planned = {name: n.key for name, n in pipeline.plan(s, cells).items()}
    record = json.loads((folder / "run.json").read_text())
    return record["stages"] == planned and record.get("cells_table") == C.fingerprint(cells)


def run_and_judge(ctx: pipeline.Context) -> dict:
    """template-mc run: the run (pipeline.run) and, with a [benchmark], its judging (judge). Declared metrics are read
    first, so a mistake in one stops before the run starts. Returns the stages' nodes."""
    if ctx.s.benchmark is None:
        return pipeline.run(ctx)
    declared(ctx.s)
    return pipeline.run(ctx, judge=lambda s, log: judge(s, log=log))


def ensure(s: Settings, log=print) -> Path:
    """The run folder, made (or brought up to date) if needed."""
    if up_to_date(s):
        log(f"benchmark: {s.run.name} up to date")
    else:
        log(f"benchmark: running {s.run.name}")
        pipeline.run(pipeline.Context(s, log=log))
    return s.run.runs / s.run.name


# ---- judging one run ------------------------------------------------------------------------------------------------
def judge(s: Settings, log=print, tag: str = "") -> pl.DataFrame:
    """A finished run judged as its [benchmark] says: its partitions' twins made where missing, then judge_folder.
    template-mc run calls this, so every run with a [benchmark] is judged the same way."""
    twins = {name: (ensure(a, log), ensure(b, log)) for name, (a, b) in twins_of(s).items()}
    return judge_folder(s, s.run.runs / s.run.name, twins, log, tag)


def check_roles(s: Settings, folder: Path) -> None:
    """Every column a [benchmark] role names (unit, condition, within_unit, between_unit, covariates, labels) is a
    column of the run's cells.tsv."""
    b = s.benchmark
    assert b is not None, f"{s.path}: needs [benchmark]"
    header = pl.read_csv(folder / "cells.tsv", separator="\t", n_rows=0).columns
    needed = [x for x in (b.unit, *b.condition, *b.within_unit, *b.between_unit, *b.covariates, *b.labels, *b.by)
              if x]
    missing = [x for x in needed if x not in header]
    assert not missing, f"[benchmark]: {folder}/cells.tsv has no columns {missing}"


def context(s: Settings, folder: Path, twins: dict[str, tuple[Path, Path]]) -> dict:
    """context.json for the user's scripts (the contract: judge/user_scripts.py)."""
    b = s.benchmark
    assert b is not None, f"{s.path}: needs [benchmark]"
    header = pl.read_csv(folder / "cells.tsv", separator="\t", n_rows=1).columns
    return {"run": str(folder), "cells": str(folder / "cells.tsv"),
            "axes": [c for c in header if c.startswith("axis")],
            "id_columns": [s.data.h5, s.data.dataset], "split": s.design.split, "unit": b.unit,
            "condition": list(b.condition), "within_unit": list(b.within_unit),
            "between_unit": list(b.between_unit), "covariates": list(b.covariates), "labels": list(b.labels),
            "evaluate": list(b.evaluate), "pool": list(b.pool), "neighbours": b.neighbours,
            "twins": {p: {"1": str(one / "cells.tsv"), "2": str(two / "cells.tsv")}
                      for p, (one, two) in twins.items()} or None}


def run_scripts(s: Settings, folder: Path, out: Path, twins: dict[str, tuple[Path, Path]],
                log=print) -> list[pl.DataFrame]:
    """The user's own scripts on one run: each run as SCRIPT out/context.json out/<script>.tsv; their rows (category
    "other" where a script gives none), or one row with an empty value saying why a script failed."""
    found = scripts(s)
    if not found:
        return []
    (out / "context.json").write_text(json.dumps(context(s, folder, twins), indent=1) + "\n")
    tables = []
    for name, path in found:
        target = out / f"{name}.tsv"
        command = [sys.executable, str(path)] if path.suffix == ".py" else [str(path)]
        done = subprocess.run([*command, str(out / "context.json"), str(target)], capture_output=True, text=True)
        problem = None
        if done.returncode != 0:
            problem = f"failed (exit {done.returncode}): {(done.stderr.strip().splitlines() or [''])[-1]}"
        elif not target.exists():
            problem = "wrote no output"
        else:
            t = pl.read_csv(target, separator="\t", infer_schema_length=0)
            if set(SCRIPT_COLUMNS) - set(t.columns):
                problem = f"output lacks columns {sorted(set(SCRIPT_COLUMNS) - set(t.columns))}"
            else:
                t = t.with_columns(*(pl.lit(None, pl.String).alias(c) for c in COLUMNS if c not in t.columns))
                t = t.with_columns(pl.col("category").fill_null("other"))
                tables.append(t.select(COLUMNS).with_columns(pl.col("value").cast(pl.Float64, strict=False),
                                                             pl.col("n").cast(pl.Int64, strict=False)))
        if problem:
            log(f"benchmark: {folder.name}: {name} {problem}\n{done.stderr[-2000:]}")
            tables.append(pl.DataFrame([{"benchmark": name, "category": "other", "metric": "(script)", "n": 0,
                                         "note": problem}], schema=SCHEMA).select(COLUMNS))
    return tables


# The judging goes through the checkpoint store like the method's stages (io/store.py): each of these is made once
# per key and found again by every later judging of a run that shares it.
#   split_cells   half_cells.py, from the run's stages up to the embedding
#   regions       the run decomposed by region file (attribute.py), from the same stages and the clusters
#   deviations    deviations.py, from the stages up to the coefficients: runs that share their templates (a sweep's
#                 fast variants) share them
#   judged        the metric rows, the scripts' rows and the record of the cells, from all of the above, the twins'
#                 embeddings, the [benchmark] settings and the cells table
JUDGING_VERSION = 1          # raised when a change to the judging code changes what it writes


def stored(s: Settings, name: str, settings: dict, inputs: dict[str, str | None], make, log=print) -> Path:
    """A step of the judging in the store: made by make(folder) unless the store holds its key (its name, settings
    and the keys of what it is made from); returns its folder."""
    store = Store(s.run.store)
    node = Node(name, JUDGING_VERSION, settings, {}, {k: v for k, v in inputs.items() if v is not None})
    if store.done(node.key):
        log(f"benchmark: {s.run.name}: {name} done before ({node.key})")
    else:
        out = store.start(node)
        with Monitor() as m:
            make(out)
        store.finish(node, out, m.result)
    return store.folder(node.key)


def link_files(made: Path, into: Path) -> None:
    """Links every file of a store folder (but its node.json and done) into a folder of the run, so the run folder
    shows the judging's files where they have always been."""
    into.mkdir(parents=True, exist_ok=True)
    for f in made.iterdir():
        if f.name not in ("node.json", "done"):
            link = into / f.name
            if link.is_symlink() or link.is_file():
                link.unlink()
            link.symlink_to(f)


def file_data(files) -> dict:
    """The fingerprints of files, by path."""
    return {str(f): file_fingerprint(Path(f)) for f in files}


def engine_inputs(s: Settings, folder: Path, decls: list[dict], tag: str = "", log=print) -> dict[str, Path | None]:
    """The split cells, the run's decomposition by region file and the deviations, as far as the metrics need them:
    {name: its store folder, None where not asked for or failed}, each linked into the run folder. One that fails is
    logged and left out: its metrics are then "not available"."""
    b = s.benchmark
    assert b is not None, f"{s.path}: needs [benchmark]"
    stages = json.loads((folder / "run.json").read_text())["stages"]
    got: dict[str, Path | None] = {"split_cells": None, "regions": None, "deviations": None}

    def of(*names: str) -> dict[str, str | None]:
        return {n: stages.get(n) for n in names}

    def attempt(name: str, settings: dict, inputs: dict, make, into: Path) -> None:
        try:
            made = stored(s, name, settings, inputs, make, log)
            link_files(made, into)
            got[name] = made
        except Exception as e:
            log(f"benchmark: {folder.name}: {name.replace('_', ' ')} failed: {e!r}\n{failure(e)}")

    if b.split_cells:
        from template_mc.judge import half_cells
        blocks = tuple(str(x) for x in b.split_cells)
        attempt("split_cells", {"blocks": blocks, "cells": b.split_cells_n, "evaluate": b.evaluate,
                                "split": s.design.split},
                of("breaks", "calls", "profiles", "model", "coefficients", "embedding"),
                lambda out: half_cells.run(s, blocks, b.split_cells_n, log=log, out=out), folder / f"split_cells{tag}")
    files = [str(f) for f in region_names(s).values()]
    if files and any(declare.parse_relation(d["relation"]).kind == "region" for d in decls):
        from template_mc.judge import attribute
        attempt("regions", {"files": file_data(files), "pool": b.pool},
                of("calls", "profiles", "model", "coefficients", "embedding", "clusters"),
                lambda out: attribute.decompose(s, files, by="file", out=out, log=log),
                folder / "attribution" / "regions")
    if b.deviations:
        from template_mc.judge import deviations
        attempt("deviations", {"files": file_data(b.deviations), "min_calls": b.deviations_min_calls,
                               "shuffles": b.deviation_shuffles}, of("calls", "profiles", "model", "coefficients"),
                lambda out: deviations.run(s, list(b.deviations), b.deviations_min_calls, log=log,
                                           shuffles=b.deviation_shuffles, out=out), folder / "deviations")
    return got


def judge_folder(s: Settings, folder: Path, twins: dict[str, tuple[Path, Path]] | None = None, log=print,
                 tag: str = "") -> pl.DataFrame:
    """One finished run folder judged (module docstring, "Judging one run"); twins: {partition: (run folder on half
    1, on half 2)}. tag "_holdout" names the holdout's folders (holdout.py). The judging is in the store (stored:
    made once per key); <folder>/benchmarks<tag>/ links its files, and holds judged.json, the store keys the judging
    uses (template-mc clean keeps them). Returns benchmarks.tsv."""
    from template_mc.judge import attribute, half_cells
    b = s.benchmark
    assert b is not None, f"{s.path}: needs [benchmark]"
    twins = twins or {}
    check_roles(s, folder)
    decls = declared(s)
    got = engine_inputs(s, folder, decls, tag, log)
    record = json.loads((folder / "run.json").read_text())

    def embedding_of(run: Path) -> str:
        return json.loads((run / "run.json").read_text())["stages"]["embedding"]

    def make(out: Path) -> None:
        tables = run_scripts(s, folder, out, twins, log)
        split = got["split_cells"]
        judged = judging.judge_run(s, decls, twins, attribute.region_embeddings(s, got["regions"]) if got["regions"]
                                   else None, split / "half_cells.tsv" if split else None,
                                   got["deviations"] / "deviations.tsv" if got["deviations"] else None, log)
        judged.record.write_csv(out / "cells.tsv", separator="\t")
        pl.concat([judged.rows, *tables], how="vertical_relaxed").write_csv(out / "benchmarks.tsv", separator="\t")
        log(f"benchmark: {folder.name}: {judged.rows.height} metric rows, {len(tables)} script tables")

    settings = {"benchmark": dataclasses.asdict(b), "split": s.design.split, "cells": record.get("cells_table"),
                "scripts": file_data(p for _, p in scripts(s)),
                "twins": {p: [embedding_of(one), embedding_of(two)] for p, (one, two) in twins.items()}}
    made = stored(s, "judged", settings, {**record["stages"], **{k: v.name if v else None for k, v in got.items()}},
                  make, log)
    out = folder / f"benchmarks{tag}"
    link_files(made, out)
    keys = {name: path.name for name, path in {**got, "judged": made}.items() if path is not None}
    (out / "judged.json").write_text(json.dumps({"stages": keys}, indent=1) + "\n")
    table = pl.read_csv(out / "benchmarks.tsv", separator="\t", schema_overrides=SCHEMA)
    if got["split_cells"] is not None:
        half_cells.plot(table.filter(pl.col("benchmark") == "split_cells"), folder / f"split_cells{tag}", s.run.name)
    return table


# ---- judging a set of runs ------------------------------------------------------------------------------------------
def run(s: Settings, log=print) -> Path:
    """Every judged run (judged_runs) made if needed and judged, in order: runs/<name>__benchmarks (run_set)."""
    assert s.benchmark is not None, f"{s.path}: no [benchmark] section"
    declared(s)                                     # a mistake in a declared metric stops before any run
    for line in roles_report(s):
        log(line)
    out = s.run.runs / f"{s.run.name}__benchmarks"
    run_set(judged_runs(s), out, log)
    return out


@dataclasses.dataclass(frozen=True)
class Roles:
    """Who is who in a list of runs judged together (with_seed_copies' rows): the base run's name, its seed copies,
    and each variant's own seed copies {variant: [copies]}."""
    base: str
    seeds: list[str]
    own_seeds: dict[str, list[str]]

    @staticmethod
    def of(rows: list[dict]) -> "Roles":
        """The roles read from with_seed_copies' rows (their role and "copy of" columns)."""
        bases = [r["run"] for r in rows if r["role"] == BASE]
        assert len(bases) == 1, f"runs judged together need one base run, not {bases}"
        own: dict[str, list[str]] = {}
        for r in rows:
            if r["role"] == VARIANT_SEED:
                own.setdefault(r["copy of"], []).append(r["run"])
        return Roles(bases[0], [r["run"] for r in rows if r["role"] == SEED_FLOOR], own)


def failure(e: BaseException) -> str:
    """An exception with its traceback, including the traceback of a worker process it came from (a worker's error
    reaches the main process without its file name: only the traceback text keeps it)."""
    return "".join(traceback.format_exception(e)).rstrip()


def run_set(runs: list[tuple[Settings, dict]], out: Path, log=print, judge_as=None, tag: str = "") -> list[dict]:
    """Runs (with_seed_copies' list) made if needed and judged in order, the summaries in out rewritten after each
    (_write): variants.tsv, benchmarks.tsv, summary.tsv, categories.tsv (each run of role VARIANT against the base,
    with the floors from the base's seed copies and the variant's own: Roles). judge_as: how each run's settings are
    changed for judging (the holdout's evaluate and pool), with tag naming the folders its judging writes
    (benchmarks<tag>, split_cells<tag>). A run that fails is recorded and the others go on. Returns variants.tsv's
    rows (status "judged" or "failed: ...")."""
    out.mkdir(parents=True, exist_ok=True)
    roles = Roles.of([row for _, row in runs])
    collected, described = [], []
    for k, (r, row) in enumerate(runs, 1):
        log(f"benchmark {k}/{len(runs)}: {r.run.name}")
        if row.get("design warnings"):
            log(f"benchmark: {r.run.name}: its design {row['design warnings']}")
        try:
            ensure(r, log)
            j = judge_as(r) if judge_as else r
            collected.append(judge(j, log, tag).with_columns(run=pl.lit(r.run.name)))
            described.append({**row, "status": "judged"})
        except Exception as e:                       # e.g. a tree with no region sets: recorded, the rest go on
            log(f"benchmark: {r.run.name} failed: {e!r}\n{failure(e)}")
            described.append({**row, "status": f"failed: {e!r}"[:300]})
        _write(out, collected, described, roles, log)
    log(f"benchmark: {len(collected)} of {len(runs)} runs judged; {out / 'summary.tsv'}")
    return described


SUMMARIES = ("benchmarks.tsv", "summary.tsv", "categories.tsv")   # run_set's tables made from the judged runs


def _write(out: Path, collected: list[pl.DataFrame], described: list[dict], roles: Roles, log=print) -> None:
    """variants.tsv, and from the runs judged so far benchmarks.tsv, summary.tsv and categories.tsv. With no run
    judged so far, those three are removed (an earlier invocation's would look current)."""
    pl.DataFrame(described).write_csv(out / "variants.tsv", separator="\t")
    if not collected:
        removed = [f for f in SUMMARIES if (out / f).exists()]
        for f in removed:
            (out / f).unlink()
        if removed:
            log(f"benchmark: no run judged yet: removed the earlier {', '.join(removed)} from {out}")
        return
    long = pl.concat(collected, how="vertical_relaxed").select("run", *COLUMNS)
    long.write_csv(out / "benchmarks.tsv", separator="\t")
    variants = [r["run"] for r in described if r["status"] == "judged" and r.get("role") == VARIANT]
    report.write_summaries(long, out, roles.base, roles.seeds, variants, roles.own_seeds, log=log)


def full(s: Settings, names: list[str], log=print) -> Path:
    """The named sweep variants on all cells, each with its own seed copies, with the base on all cells and its seed
    copies (full_runs): runs/<name>__full/ (run_set)."""
    assert s.benchmark is not None and s.sweep is not None, f"{s.path}: --full needs [sweep] and [benchmark]"
    out = s.run.runs / f"{s.run.name}__full"
    run_set(full_runs(s, names), out, log)
    return out
