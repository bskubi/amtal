"""Comparing embedding methods: other methods' results judged by exactly the metrics this run is judged by
([benchmark]), on the same cells, plus how similar the embeddings are. The judging itself is judging.py's, the same
functions that judge a single template-mc run (benchmark.judge_folder), so a run is judged the same way by template-mC
run, benchmark and collect.

    template-mc compare SETTINGS --export DIR   what another method needs to make every labelled file below (the
                                                half-cells to embed, the partitions and region files, the cells)
    template-mc compare SETTINGS                the comparison: this run exported as a method folder, then collect
    template-mc export SETTINGS                 this run as a method folder (export_ours)
    template-mc collect SETTINGS DIR ... --base NAME --out OUT   any method folders judged together (collect)

Terms (judging.py defines the reference run, placed, lost, and the two file forms: neighbour lists, coordinates)
  method          one embedding method's results, given as files, each labelled by what it is:
                    embedding     its embedding of the cells (required)
                    twins         per [benchmark] partition: its embeddings of the cells made from half 1 and from
                                  half 2 of the genome (the partition BED's halves): the held-out-genome metrics
                    regions       per [benchmark] region file: its embedding from those regions alone: the
                                  sensitivity metrics. This run's own region embedding places each cell by its exact
                                  part of the position from those regions (attribute.py); another method can only be
                                  rerun on the regions, so the two are close but not the same
                    split_cells   its embedding of the exported half-cells (--export): the split-cell metrics
                  A metric whose files are missing is reported as not available for that method, never as 0.
  seed copy       the same method run again with another random seed, with its own labelled files (any of the
                  above): its noise (benchmark.category_table). Named <method>__seed<k>, k = 1, 2, ... the copy's
                  number (the same names benchmark.seed_copies gives this run's copies)
  method folder   a folder holding a method's files and method.json naming them (relative to the folder), its seed
                  copies' files, its levers and anything else to report; resources.tsv holds its costs.
                  export_ours writes this run as one; the embedcompare harness writes others
  base            the method the others are compared with (collect --base; compare: this run). It must be a method,
                  not a seed copy

Outputs of collect (and compare, in <runs>/<name>__compare/):
  benchmarks.tsv   every method's and seed copy's metric rows (run = the method's name)
  summary.tsv      one row per metric, one column per method (and the base's seed copies), floor_log (the base's;
                   benchmark.write_summaries)
  categories.tsv   per method and category: metrics better, worse, within the floor, against the base
                   (benchmark.category_table: a method with seed copies has its own noise, else the base's)
  similarity.tsv   per pair of methods: neighbour overlap ratio (the share of a cell's k neighbours in one that are
                   among its k in the other, over chance), over all cells and by each condition column, label column
                   and this run's clusters; and, for two coordinate embeddings, the agreement of their clusters (ARI,
                   AMI): the reference run's own clusters for it, k-means with [outputs] clusters (fitted on the pool
                   cells) for the others. Agreement is not quality: two methods can agree because they share a bias
  methods.tsv      per method: its input kind, its cells embedded and lost, the cells judged in common, cells missing
                   from its other files, median listed neighbours, seed copies, labels given, metrics available
  cells.tsv        the cells and half-cells judged: per cell, whether it is in the shared set of each kind of file
  resources.tsv    every method's resources.tsv, with a column method
  <method>/umap/   each coordinate method's UMAP, coloured like the run's ([outputs] umap_colors)
"""
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import numpy as np
import polars as pl
from numpy.typing import NDArray

from template_mc.judge import benchmark

from template_mc.judge import metrics
from template_mc.judge.judging import Embedding, Judged, judge_embeddings, read_cells, read_file, run_embedding
from template_mc.judge.metrics import NeighbourList
from template_mc.io.settings import Settings


# ---- method folders: one method's files, labelled (ours by export_ours, others by hand or by the harness) ------------
@dataclass
class MethodSpec:
    """One method's results: embedding (required), twins ((partition, (half 1, half 2)), ...), regions ((file,
    path), ...), split_cells, its seed copies (each a MethodSpec named <name>__seed<k>, without copies of its own);
    info (levers, resources, cell counts, versions) is carried into methods.tsv. Paths are embedding files (module
    docstring)."""
    name: str
    embedding: str
    twins: tuple[tuple[str, tuple[str, str]], ...] = ()
    regions: tuple[tuple[str, str], ...] = ()
    split_cells: str | None = None
    seeds: tuple["MethodSpec", ...] = ()
    info: dict = field(default_factory=dict)


FILE_KEYS = ("embedding", "twins", "regions", "split_cells")


def _spec(name: str, files: dict, folder: Path) -> MethodSpec:
    """A MethodSpec from method.json's file entries (paths relative to folder)."""
    def path(x: str) -> str:
        return str((folder / x).resolve())
    return MethodSpec(name, path(files["embedding"]),
                      twins=tuple((p, (path(v[0]), path(v[1]))) for p, v in files.get("twins", {}).items()),
                      regions=tuple((r, path(v)) for r, v in files.get("regions", {}).items()),
                      split_cells=path(files["split_cells"]) if files.get("split_cells") else None)


def read_method_folder(folder: Path) -> MethodSpec:
    """A method folder: method.json naming its files (relative to the folder), its seed copies (each a file name, its
    embedding, or a table of file entries like the method's own) and what it records."""
    folder = Path(folder)
    m = json.loads((folder / "method.json").read_text())
    spec = _spec(m["name"], m, folder)
    seeds = tuple(_spec(f"{m['name']}__seed{k}", x if isinstance(x, dict) else {"embedding": x}, folder)
                  for k, x in enumerate(m.get("seeds", []), 1))
    info = {k: v for k, v in m.items() if k not in ("name", "seeds", *FILE_KEYS)}
    if (folder / "resources.tsv").exists():
        info["resources_file"] = str(folder / "resources.tsv")
    spec.seeds, spec.info = seeds, info
    return spec


def write_method_folder(folder: Path, name: str, embedding: str, info: dict | None = None, seeds=(), twins=None,
                        regions=None, split_cells: str | None = None) -> Path:
    """method.json for files already in folder (names relative to it). seeds: one entry per seed copy, a file name
    (its embedding) or a dict with the keys embedding, twins, regions, split_cells."""
    folder.mkdir(parents=True, exist_ok=True)
    record = {"name": name, "embedding": embedding, "seeds": list(seeds), "twins": twins or {},
              "regions": regions or {}, "split_cells": split_cells}
    clash = sorted(set(info or {}) & set(record))
    assert not clash, f"method folder {name!r}: info may not set {clash} (they name the method and its files)"
    record |= info or {}
    (folder / "method.json").write_text(json.dumps(record, indent=1, default=str) + "\n")
    return folder


def read_embedding(m: MethodSpec) -> Embedding:
    """A method's (or seed copy's) files, read."""
    return Embedding(m.name, read_file(m.embedding),
                     {p: (read_file(a), read_file(b)) for p, (a, b) in m.twins},
                     {r: read_file(x) for r, x in m.regions},
                     read_file(m.split_cells) if m.split_cells else None)


def specs_from_settings(s: Settings) -> list[MethodSpec]:
    """[[compare.method]] entries as method specs (their seed files: seed copies with an embedding only)."""
    c = s.compare
    return [MethodSpec(m.name, m.embedding, m.twins, m.regions, m.split_cells,
                       tuple(MethodSpec(f"{m.name}__seed{k}", x) for k, x in enumerate(m.seed, 1)))
            for m in (c.methods if c else ())]


# ---- this run as a method folder ------------------------------------------------------------------------------------
def existing_twins(r: Settings) -> dict[str, tuple[Path, Path]]:
    """{partition: (run folder on half 1, on half 2)} for the run's partition twins whose cells.tsv both exist."""
    out = {}
    for p, (one, two) in benchmark.twins_of(r).items():
        folders = (one.run.runs / one.run.name, two.run.runs / two.run.name)
        if all((f / "cells.tsv").exists() for f in folders):
            out[p] = folders
    return out


def _region_arrays(r: Settings, log) -> dict[str, NDArray]:
    """The run's region embeddings (attribute.region_embeddings) for the [benchmark] region files; none if there are
    no region files or they cannot be made."""
    if r.benchmark is None or not benchmark.region_names(r):
        return {}
    from template_mc.judge import attribute
    try:
        return attribute.region_embeddings(r, [str(p) for p in benchmark.region_names(r).values()], log=log)
    except Exception as e:
        log(f"export: {r.run.name}: no region embeddings: {e!r}")
        return {}


def _write_files(e: Embedding, out: Path, prefix: str) -> dict:
    """An Embedding's tables as files in out, named <prefix>embedding.tsv, <prefix>twin_<partition>_<half>.tsv,
    <prefix>region_<file>.tsv and <prefix>split_cells.tsv; returns their method.json entries."""
    def write(t: pl.DataFrame, name: str) -> str:
        t.write_csv(out / f"{prefix}{name}", separator="\t")
        return f"{prefix}{name}"
    return {"embedding": write(e.embedding, "embedding.tsv"),
            "twins": {p: [write(t, f"twin_{p}_{h}.tsv") for h, t in ((1, a), (2, b))] for p, (a, b) in e.twins.items()},
            "regions": {r: write(t, f"region_{r}.tsv") for r, t in e.regions.items()},
            "split_cells": write(e.split, "split_cells.tsv") if e.split is not None else None}


def export_ours(s: Settings, out: Path, log=print) -> Path:
    """This run as a method folder: embedding.tsv (cell + axes, the cells with finite axes), its partition twins,
    region embeddings (attribution) and half-cells (split_cells/half_cells.tsv), as far as they exist; the same for
    each of its seed copies ([benchmark] seed_copies, if seed_floor; files seed<k>_*.tsv); resources.tsv
    (pipeline.write_resources); and in method.json the cells given (rows of cells.tsv), embedded and lost."""
    folder = s.run.runs / s.run.name
    assert (folder / "cells.tsv").exists(), f"export: run {s.run.name} is not finished"
    out.mkdir(parents=True, exist_ok=True)
    b = s.benchmark

    def embedding_of(r: Settings) -> Embedding:
        half = r.run.runs / r.run.name / "split_cells" / "half_cells.tsv"
        return run_embedding(r, existing_twins(r), _region_arrays(r, log), half if half.exists() else None)

    ours = embedding_of(s)
    files = _write_files(ours, out, "")
    seeds = []
    copies = benchmark.seed_copies(s, b.seed_copies) if b is not None and b.seed_floor else []
    for k, c in enumerate(copies, 1):
        if (c.run.runs / c.run.name / "cells.tsv").exists():
            seeds.append(_write_files(embedding_of(c), out, f"seed{k}_"))
        else:
            log(f"export: no seed copy {c.run.name} (template-mc benchmark makes it)")
    if (folder / "resources.tsv").exists():
        shutil.copy(folder / "resources.tsv", out / "resources.tsv")
    given = read_cells(s).height
    info = {"method": "template-mC", "run": s.run.name, "settings": str(s.path), "cells_given": given,
            "cells_embedded": ours.embedding.height, "cells_lost": given - ours.embedding.height}
    write_method_folder(out, s.run.name, files["embedding"], info, seeds, files["twins"], files["regions"],
                        files["split_cells"])
    log(f"export: {s.run.name} as a method folder in {out}")
    return out


# ---- the export for other methods -----------------------------------------------------------------------------------
def export(s: Settings, out: Path, log=print) -> Path:
    """What another method needs (module docstring), with a README.txt naming the files to return."""
    from template_mc.judge import half_cells
    assert s.benchmark is not None, f"{s.path}: compare needs a [benchmark]"
    b = s.benchmark
    out.mkdir(parents=True, exist_ok=True)
    cells = read_cells(s)
    cells.select("cell", s.data.h5, s.data.dataset, s.design.split).write_csv(out / "cells.tsv", separator="\t")
    lines = [f"Files for comparing another embedding method with template-mc run {s.run.name}.", "",
             "Return each as a tab-separated file, either neighbour lists (columns cell, neighbour, optionally rank;",
             "nearest first; 100 to 200 neighbours per cell) or coordinates (a column cell and numeric columns).",
             "Cells are named as in cells.tsv (column cell). Embed every cell of cells.tsv;",
             f"only {', '.join(b.pool)} cells are compared ({', '.join(b.evaluate)} judged).", "",
             "  embedding     your method on the cells (required)",
             "  seed          the same with other random seeds, one file each (optional: your method's own noise)"]
    parts = benchmark.partition_names(s)
    if parts:
        (out / "partitions").mkdir(exist_ok=True)
        lines.append("  twins         per partition in partitions/: your method run twice, on the CGs of the regions "
                     "labelled 1 and on those labelled 2:")
        for name, p in parts.items():
            shutil.copy(p, out / "partitions" / p.name)
            lines.append(f"                  {name}: two files (half 1, half 2)")
    regs = benchmark.region_names(s)
    if regs:
        (out / "regions").mkdir(exist_ok=True)
        lines.append("  regions       per BED file in regions/: your method on the CGs of that file's regions alone:")
        for name, p in regs.items():
            shutil.copy(p, out / "regions" / p.name)
            lines.append(f"                  {name}")
    if b.split_cells:
        half_cells.export(s, out / "split_cells", tuple(str(x) for x in b.split_cells), b.split_cells_n, log=log)
        lines += ["  split_cells   your method on the half-cells in split_cells/half_cells.h5 (amethyst layout,",
                  "                listed in split_cells/half_cells.tsv), in one embedding together with the cells;",
                  "                return the half-cells' neighbours among the half-cells (or their coordinates)"]
    lines += ["", "Then in the settings:", "  [[compare.method]]", '  name = "..."', '  embedding = "..."',
              '  seed = "..."', '  split_cells = "..."', '  twins = {<partition> = ["<half 1>", "<half 2>"]}',
              '  regions = {<region file> = "..."}']
    (out / "README.txt").write_text("\n".join(lines) + "\n")
    log(f"compare: export in {out}")
    return out


# ---- collect: method folders judged together ------------------------------------------------------------------------
def check_methods(s: Settings, methods: list[MethodSpec], base: str) -> None:
    """Method and seed-copy names unique, the base one of the methods (not a seed copy: the summaries compare
    methods with the base, and the base's seed copies give its floors), every twin and region label a [benchmark]
    partition or region file."""
    names = [m.name for m in methods] + [c.name for m in methods for c in m.seeds]
    assert len(set(names)) == len(names), f"collect: two methods or seed copies named alike: {names}"
    methods_named = [m.name for m in methods]
    assert base in methods_named, (f"collect: --base {base!r} is not a method; it must be one of {methods_named} "
                                   "(a seed copy cannot be the base)")
    parts, regs = set(benchmark.partition_names(s)), set(benchmark.region_names(s))
    for m in [*methods, *(c for m in methods for c in m.seeds)]:
        bad = [p for p, _ in m.twins if p not in parts] + [r for r, _ in m.regions if r not in regs]
        assert not bad, f"method {m.name!r}: {bad} are not [benchmark] partitions or region files"


def collect(s: Settings, methods: list[MethodSpec], out: Path, base: str, log=print) -> Path:
    """Every method and its seed copies judged by the [benchmark] metrics on the same cells (judge_embeddings), with
    the reference run's annotations; base names the method the others are compared with. Writes the outputs listed
    in the module docstring into out."""
    assert s.benchmark is not None, f"{s.path}: collecting needs a [benchmark]"
    check_methods(s, methods, base)
    folder = s.run.runs / s.run.name
    deviations = folder / "deviations" / "deviations.tsv"
    half_cells = folder / "split_cells" / "half_cells.tsv"
    embeddings = [read_embedding(x) for m in methods for x in (m, *m.seeds)]
    j = judge_embeddings(s, benchmark.declared(s), embeddings,
                         deviations if s.benchmark.deviations and deviations.exists() else None,
                         half_cells if s.benchmark.split_cells and half_cells.exists() else None, log)
    write_outputs(s, methods, base, j, out, log)
    log(f"collect: wrote {out}")
    return out


def write_outputs(s: Settings, methods: list[MethodSpec], base: str, j: Judged, out: Path, log) -> None:
    """collect's tables, cells.tsv, resources.tsv and UMAPs (module docstring)."""
    assert s.benchmark is not None, f"{s.path}: collecting needs a [benchmark]"
    out.mkdir(parents=True, exist_ok=True)
    j.rows.write_csv(out / "benchmarks.tsv", separator="\t")
    j.record.write_csv(out / "cells.tsv", separator="\t")
    own = {m.name: [c.name for c in m.seeds] for m in methods if m.seeds}
    base_seeds = own.pop(base, [])
    benchmark.write_summaries(j.rows, out, base, base_seeds, [m.name for m in methods if m.name != base], own,
                              summary_runs=[m.name for m in methods] + base_seeds)
    names = [m.name for m in methods]
    similarity(s, j.table, {n: j.spaces[n] for n in names}, j.pool, j.judged, s.benchmark.neighbours).write_csv(
        out / "similarity.tsv", separator="\t", float_precision=4)
    mrows, resources = [], []
    for m in methods:
        emb = j.spaces[m.name].embedding
        r = j.rows.filter((pl.col("run") == m.name) & pl.col("target").is_not_null())
        c = j.counts[m.name]
        mrows.append({"method": m.name, "input": "neighbour lists" if isinstance(emb, NeighbourList) else "coordinates",
                      "pool and judged cells": c["embedded"] + c["lost"], "cells embedded": c["embedded"],
                      "cells lost": c["lost"], "cells judged in common": j.table.height,
                      "cells missing from other files": c["missing"],
                      "median listed neighbours": _median_listed(emb, j.pool),
                      "seed copies": len(m.seeds), "twins": ", ".join(j.spaces[m.name].twins) or "-",
                      "regions": ", ".join(j.spaces[m.name].regions) or "-",
                      "split cells": j.spaces[m.name].split is not None,
                      "metrics available": int(r["value"].is_not_null().sum()), "metrics": r.height,
                      "levers": json.dumps(m.info.get("levers", {}), sort_keys=True)})
        rf = m.info.get("resources_file")
        if rf and Path(rf).exists():
            resources.append(pl.read_csv(rf, separator="\t", infer_schema_length=0).with_columns(method=pl.lit(m.name)))
        _umaps(s, j.table, m.name, emb, out / m.name, log)
    pl.DataFrame(mrows).write_csv(out / "methods.tsv", separator="\t")
    if resources:
        pl.concat(resources, how="diagonal_relaxed").write_csv(out / "resources.tsv", separator="\t")


def _median_listed(emb: metrics.Space, pool: NDArray[np.bool_]) -> float | None:
    """Neighbour lists: for each pool cell, how many of its listed neighbours are among the cells judged in common
    (the cell itself not counted); the median of that over the pool cells. None for coordinates."""
    if not isinstance(emb, NeighbourList):
        return None
    rows = np.repeat(np.arange(len(emb.indptr) - 1), emb.depth())
    others = np.bincount(rows[emb.idx != rows], minlength=len(emb.indptr) - 1)
    return float(np.median(others[pool])) if pool.any() else None


def _umaps(s: Settings, table: pl.DataFrame, name: str, emb, out: Path, log) -> None:
    """The method's UMAP coloured like the run's ([outputs] umap_colors, and the reference run's clusters)."""
    if isinstance(emb, NeighbourList) or not s.outputs.umap_colors:
        return
    from template_mc.io import plots
    from template_mc.pipeline import umap_layout
    try:
        xy = umap_layout(emb, s.run.seed)
    except ImportError:
        log(f"collect: no umap-learn installed: no UMAP plots for {name}")
        return
    t = table.with_columns(xy["umap_x"], xy["umap_y"])
    colors = [c for c in s.outputs.umap_colors if c.column in t.columns]
    plots.umap_panels(t, colors, out / "umap", name, s.design.split, s.run.seed)


def similarity(s: Settings, table: pl.DataFrame, spaces: dict[str, metrics.Spaces], pool, judged,
               k: int) -> pl.DataFrame:
    """Per pair of methods: neighbour overlap ratio, over all cells and by condition, label and this run's cluster;
    ARI and AMI of the two methods' clusters for two coordinate embeddings: the reference run (the method named like
    it) has its own cluster column, the others k-means clusters (module docstring)."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score
    b = s.benchmark
    assert b is not None, f"{s.path}: comparing methods needs a [benchmark]"
    by = [x for x in (*b.condition, *b.labels, "cluster") if x in table.columns]
    names = list(spaces)
    clusters = {}
    for name in names:
        x = spaces[name].embedding
        if name == s.run.name and "cluster" in table.columns:
            clusters[name] = table["cluster"].cast(pl.String).to_numpy()
        elif not isinstance(x, NeighbourList):
            fin = np.isfinite(x).all(1)
            # sklearn is untyped: pyright takes n_init's type (str) from its default "auto"
            km = KMeans(s.outputs.clusters, n_init=3,  # pyright: ignore[reportArgumentType]
                        random_state=s.run.seed).fit(x[fin & pool])
            lab = np.full(len(x), "", dtype=object)
            # cast: predict returns one integer label per row (pyright's inference of sklearn adds a tuple)
            lab[fin] = cast(NDArray[np.integer], km.predict(x[fin])).astype(str)
            clusters[name] = lab
    d = metrics.check({"name": "neighbour overlap ratio", "group": "similarity", "category": "similarity",
                       "relation": "twin:pair", "target": "above", "by": by})
    rows = []
    for i, a in enumerate(names):
        for bname in names[i + 1:]:
            for r in metrics.evaluate(d, table, None, pool, judged, k, (spaces[a].embedding, spaces[bname].embedding)):
                rows.append({"method_a": a, "method_b": bname, "metric": r["metric"], "value": r["value"],
                             "n": r["n"]})
            if a in clusters and bname in clusters:
                both = (clusters[a] != "") & (clusters[bname] != "")
                ca, cb = clusters[a][both].astype(str), clusters[bname][both].astype(str)
                rows.append({"method_a": a, "method_b": bname, "metric": "cluster agreement ARI",
                             "value": float(adjusted_rand_score(ca, cb)), "n": int(both.sum())})
                rows.append({"method_a": a, "method_b": bname, "metric": "cluster agreement AMI",
                             "value": float(adjusted_mutual_info_score(ca, cb)), "n": int(both.sum())})
    return pl.DataFrame(rows, schema={"method_a": pl.String, "method_b": pl.String, "metric": pl.String,
                                      "value": pl.Float64, "n": pl.Int64})


# ---- compare: this run against the [[compare.method]] entries -------------------------------------------------------
def run(s: Settings, log=print) -> Path:
    """The comparison of [[compare.method]] entries with this run (module docstring). This run and its existing seed
    copies are judged first when their judging is missing or out of date (benchmark.judged_up_to_date), which also
    makes their twins and half-cells; then this run is exported as a method folder (runs/<name>/method) and
    collected with the others. Returns runs/<name>__compare."""
    b, c = s.benchmark, s.compare
    assert b is not None, f"{s.path}: compare needs a [benchmark]"
    assert c is not None and c.methods, f"{s.path}: no [[compare.method]]"
    copies = benchmark.seed_copies(s, b.seed_copies) if b.seed_floor else []
    for r in [s, *(x for x in copies if (x.run.runs / x.run.name / "cells.tsv").exists())]:
        if not benchmark.judged_up_to_date(r):
            log(f"compare: judging {r.run.name} first")
            benchmark.judge(r, log=log)
    ours = read_method_folder(export_ours(s, s.run.runs / s.run.name / "method", log=log))
    return collect(s, [ours, *specs_from_settings(s)], s.run.runs / f"{s.run.name}__compare", s.run.name, log)
