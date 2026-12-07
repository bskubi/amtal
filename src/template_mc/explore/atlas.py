"""A headway atlas of a sweep: every judged run as a version of the method, its benchmark results, how the versions
relate, and the other methods compared, explored in one page (headway, https://github.com/bskubi/headway, 0.13 or
later).

    template-mc atlas SETTINGS [--compare DIR ...] [--out DIR]

Made after `template-mc sweep` (and after `sweep --full`, `holdout` and `compare`) when headway is installed, and by
this command at any time; it is rebuilt from scratch from the results on disk, so it always shows what is there.

What goes in
  versions   every judged run of the method, named by its settings: the base run (the settings file's [run] name)
             and each sweep variant (its sweep name without the __sample<f> part, which only says which cells it
             used). Each version is built from the method's headway spec with that run's own settings
             (template_mc.spec.graphspec.spec(settings)), and labelled with keys: the swept parts of its settings (tree,
             design, and each swept [method] setting). Every other method from a comparison is a version too, built
             from its own spec (embedcompare.methods.<kind>_graphspec.spec(levers)), with its levers as keys
  suite      one headway suite made from the [benchmark] metrics (suite()): one headway metric per benchmark metric,
             in its category (technical, biological, reproducibility, ...); plus a scalability category (run time and
             peak memory); one figure per [outputs] umap_colors column
  datasets   which cells a result was judged on, one per source of results:
               sweep      the sweep's runs (runs/<name>__benchmarks): test cells, at the sweep's fractions
               full       the chosen variants on all cells (runs/<name>__full)
               holdout    the holdout's judging (runs/<name>__holdout), marked held out
               compared   a comparison with other methods (runs/<name>__compare, or an embedcompare results
                          folder): the cells every compared method embedded
             The base run is in every dataset it was judged in, which is what links the sweep and a comparison
  values     a metric's value is its score, the number the category summaries compare (benchmark.metric_score):
             for a target "above" the log of its ratio, for "below" minus it, for "equal" minus its absolute value;
             so for every metric higher is better and 0 is "no structure" (ratio 1). The ratios themselves are in each
             source's summary.tsv
  replicates a run and its seed copies are one version's replicates: seed<k> for the copy with seed k, so versions'
             values pair by seed
  relations  each sweep variant is a step from the base run (a variant of its settings); the sweep is an
             "alternatives" relation (the base and its variants), and, when two or more settings were swept, a
             "factorial" over them; the compared methods are an "alternatives" relation with the base run as base
  objectives per dataset (versions are ranked only where they were judged on the same cells): each category's mean
             rank among the versions shown, the mean rank of the categories, their Pareto layer and Kemeny ranking
             (headway's rank rules: see its guide)

Writes <runs>/<name>__atlas/ (the atlas folder: headway's format) and in it atlas.html (the page). The comparison
folders given are remembered (<runs>/<name>__atlas_comparisons.json) and included in every later rebuild while they
exist.
"""
import hashlib
import importlib
import json
import math
import re
import shutil
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import polars as pl

from template_mc.judge import benchmark

from template_mc.judge import sweep
from template_mc.io.settings import Settings

SEED_COPY = re.compile(r"^(?P<run>.+)__seed(?P<seed>\d+)$")
SCALABILITY = (("hours", "run time (hours)", "Wall time of every step that made the run, summed (a stage reused "
                "from an earlier run counts with the cost recorded when it was made)."),
               ("peak_gb", "peak memory (GB)", "The largest memory any one step of the run used (PSS summed over "
                "its processes)."))


# ---- the sources of results ------------------------------------------------------------------------------------------
@dataclass
class Source:
    """One folder of judged results, as one headway dataset."""
    dataset: str                 # the dataset key: sweep, full, holdout, compared, compared_2, ...
    name: str
    desc: str
    folder: Path                 # holds benchmarks.tsv
    heldout: bool = False
    kind: str = "runs"           # runs: template-mC runs (resources and plots in runs/<run>/); collect: a comparison
    methods: Path | None = None  # collect: the method folders (embedcompare <out>/methods), if any


def sources(s: Settings, compare: Sequence[Path] = ()) -> list[Source]:
    """The folders of results there are (module docstring)."""
    runs, name = s.run.runs, s.run.name
    sw = s.sweep
    share = (f"at the sweep's fractions (train {sw.train_fraction:g}, test {sw.test_fraction:g})"
             if sw is not None and (sw.train_fraction < 1 or sw.test_fraction < 1) else "all cells")
    out = []
    for key, folder, title, desc, held in (
            ("sweep", runs / f"{name}__benchmarks", "sweep", f"The sweep's runs judged on their test cells, {share}.",
             False),
            ("full", runs / f"{name}__full", "chosen variants, all cells",
             "The variants chosen with `sweep --full`, and the base run, on all cells, each with its own seed copies.",
             False),
            ("holdout", runs / f"{name}__holdout", "holdout cells",
             "The holdout cells, judged once for the base run and the chosen variant (template-mc holdout).", True)):
        if (folder / "benchmarks.tsv").exists():
            out.append(Source(key, title, desc, folder, held))
    found = [(runs / f"{name}__compare").resolve()] if (runs / f"{name}__compare" / "benchmarks.tsv").exists() else []
    folders = list(dict.fromkeys([*found, *[Path(x).resolve() for x in compare]]))   # each folder once
    for k, d in enumerate(folders):
        results = d / "results" if (d / "results" / "benchmarks.tsv").exists() else d
        assert (results / "benchmarks.tsv").exists(), f"atlas: no comparison results (benchmarks.tsv) in {d}"
        methods = next((p for p in (results.parent / "methods", results / "methods") if p.is_dir()), None)
        out.append(Source("compared" if k == 0 else f"compared_{k + 1}", "compared cells" if k == 0 else
                          f"compared cells ({d.name})", "The base run and other methods, judged on the cells every "
                          f"compared method embedded ({results}).", results, kind="collect", methods=methods))
    return out


# ---- the suite ------------------------------------------------------------------------------------------------------
def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower()[:60] or "m"


@dataclass
class SuiteMap:
    suite: object
    keys: dict[tuple[str, str], str] = field(default_factory=dict)      # (benchmark, metric) -> headway metric key


def suite(s: Settings, metric_rows: pl.DataFrame, dataset_list: list[Source]):
    """The headway suite (module docstring) for these metrics: rows (benchmark, metric, category, target)."""
    from headway import Suite
    rows = metric_rows.unique(["benchmark", "metric"], maintain_order=True).sort(["category", "benchmark", "metric"])
    signature = json.dumps([list(r) for r in rows.select("benchmark", "metric", "category", "target").iter_rows()])
    version = hashlib.sha1(signature.encode()).hexdigest()[:8]
    B = Suite("template-mc benchmark", "The [benchmark] metrics of template-mC (metrics.py, judging.py), each "
              "given as its score: higher is better, 0 is a ratio of 1 (no structure).", version=version)
    i = B.index("i", "i", "cell", "a judged cell")
    r = B.index("r", "r", "axis", "a dimension of the embedding")
    x = B.symbol("x", "x_{ir}", "embedding", "The method's coordinates of each cell (or its neighbour lists).",
                 dims=(i, r), role="input")
    a = B.symbol("a", "a_i", "annotations", "Each cell's design values, labels, calls and the other columns the "
                 "metrics use (judging.annotation_table).", dims=(i,), role="input")
    for src in dataset_list:
        B.dataset(src.dataset, src.name, src.desc, heldout=src.heldout, source=str(src.folder))
    out = SuiteMap(B)
    taken: set[str] = set()
    by_category: dict[str, list[str]] = {}
    for group, metric, category, target in rows.select("benchmark", "metric", "category", "target").iter_rows():
        key = base = _slug(f"{group} {metric}")
        n = 2
        while key in taken:
            key, n = f"{base}_{n}", n + 1
        taken.add(key)
        out.keys[(group, metric)] = key
        score = {"equal": r"-\left|\log \rho\right|", "above": r"\log \rho", "below": r"-\log \rho"}[target]
        B.metric(key, rf"\mathrm{{s}}_{{{len(taken)}}}", f"{metric} ({group})",
                 f"Benchmark {group}, metric {metric!r} (target {target}): the score of its ratio rho "
                 f"(observed over expected among each judged cell's nearest neighbours).",
                 equation=rf"s = {score},\quad \rho = \frac{{\sum_i O_i}}{{\sum_i E_i}}", inputs=[x, a],
                 better="higher", code="template_mc.judge.metrics:judge", category=category)
        by_category.setdefault(category, []).append(key)
    for key, name, desc in SCALABILITY:
        B.metric(key, rf"\mathrm{{{key}}}", name, desc, inputs=[x], better="lower", category="scalability",
                 code="template_mc.util.resources:Monitor")
    by_category["scalability"] = [k for k, _, _ in SCALABILITY]
    for c, keys in by_category.items():
        B.category(c, c, f"The {c} metrics.", metrics=keys)
    # objectives rank versions within one dataset: only there were they judged on the same cells (a sweep variant
    # has no result on the compared cells, another method none on the sweep's), and a version missing a dataset an
    # objective spans would get no score
    cats = list(by_category)
    for src in dataset_list:
        d, on = src.dataset, f" on {src.name}"
        for c in cats:
            B.objective(f"{c}_{d}", f"{c}{on}", f"The mean rank of the {c} metrics among the versions shown, on the "
                        f"{src.name}.", categories=[c], how="rank", datasets=[d])
        B.objective(f"overall_{d}", f"overall{on}", "The mean rank of the categories.", categories=cats, how="rank",
                    datasets=[d])
        B.objective(f"pareto_{d}", f"Pareto layer{on}", "The versions' Pareto layer over the categories.",
                    categories=cats, how="pareto", datasets=[d])
        B.objective(f"kemeny_{d}", f"Kemeny ranking{on}", "The Kemeny ranking over the categories.",
                    categories=cats, how="kemeny", datasets=[d])
    for c in s.outputs.umap_colors:
        B.figure(_slug(f"umap {c.column}"), f"UMAP: {c.column}", f"The embedding's UMAP coloured by {c.column} "
                 "(plots.py).", code="template_mc.io.plots:umap_panels")
    return out


# ---- reading one source ---------------------------------------------------------------------------------------------
def _version_of(run: str, s: Settings, src: Source) -> tuple[str, str]:
    """(version name, replicate id) of a judged run's name."""
    seed = s.run.seed
    m = SEED_COPY.match(run)
    if m:
        run, seed = m["run"], s.run.seed + int(m["seed"])   # copy k runs with seed + k (benchmark.seed_copies)
    tag = sweep.sample_tag(s) if s.sweep is not None else ""
    if src.kind == "runs" and tag and run.startswith(s.run.name + tag):
        run = s.run.name + run[len(s.run.name + tag):]
    return run, f"seed{seed}"


def _resources(src: Source, s: Settings) -> dict[str, dict[str, float]]:
    """{run: {"hours", "peak_gb"}} of the source's runs."""
    out = {}
    if src.kind == "runs":
        for run in pl.read_csv(src.folder / "benchmarks.tsv", separator="\t", infer_schema_length=0)["run"].unique():
            f = s.run.runs / run / "resources.tsv"
            if f.exists():
                t = pl.read_csv(f, separator="\t", infer_schema_length=0)
                out[run] = _cost(t)
    elif (src.folder / "resources.tsv").exists():
        t = pl.read_csv(src.folder / "resources.tsv", separator="\t", infer_schema_length=0)
        for (method,), g in t.group_by(["method"], maintain_order=True):
            out[str(method)] = _cost(g)
    return out


def _cost(t: pl.DataFrame) -> dict[str, float]:
    if "counted" in t.columns:
        t = t.filter(pl.col("counted").fill_null("yes") != "no")
    wall = t["wall_s"].cast(pl.Float64, strict=False).drop_nulls()
    peak = t["peak_rss_gb"].cast(pl.Float64, strict=False).drop_nulls()
    return {"hours": float(wall.sum()) / 3600 if len(wall) else math.nan,
            "peak_gb": float(cast(float, peak.max())) if len(peak) else math.nan}   # cast: a float column's max


def _figures(src: Source, s: Settings, run: str, version: str) -> dict[str, dict]:
    folder = s.run.runs / run / "umap" if src.kind == "runs" else src.folder / version / "umap"
    out = {}
    for c in s.outputs.umap_colors:
        safe = "".join(ch if ch.isalnum() or ch in "_-." else "_" for ch in c.column)
        f = folder / f"umap_{safe}.png"
        if f.exists():
            out[_slug(f"umap {c.column}")] = {"image": str(f), "replicate": f"seed{s.run.seed}"}
    return out


# ---- building -------------------------------------------------------------------------------------------------------
@dataclass
class VersionData:
    name: str
    kind: str = "template-mC"            # or a compared method's kind
    keys: dict = field(default_factory=dict)
    levers: dict = field(default_factory=dict)
    settings: Settings | None = None
    values: dict = field(default_factory=dict)       # dataset -> metric -> {replicate: value}
    figures: dict = field(default_factory=dict)      # dataset -> figure -> image
    sweep_variant: bool = False


def _swept_keys(s: Settings) -> tuple[dict[str, dict], dict]:
    """({version name: keys} of every sweep variant, the base run's keys for the same parts)."""
    if s.sweep is None:
        return {}, {}
    out, base = {}, {}
    for v in sweep.variants(s, full=True):
        keys = {}
        if v.tree is not None:
            assert s.tree is not None, f"{s.path}: a sweep over trees needs [tree]"     # (sweep checks it first)
            keys["tree"] = "+".join(v.tree)
            base["tree"] = "+".join(s.tree.order)
        if v.design is not None:
            keys["design"] = v.design.name
            base["design"] = "settings file"
        for k, value in {**v.slow, **v.fast}.items():
            keys[k] = value
            base[k] = getattr(s.method, k)
        out[v.settings.run.name] = (keys, v.settings)
    return out, base


def gather(s: Settings, srcs: list[Source], log=print) -> tuple[dict[str, VersionData], pl.DataFrame]:
    """Every version's values, keys and figures from the sources, and the metrics there are."""
    swept, base_keys = _swept_keys(s)
    versions: dict[str, VersionData] = {s.run.name: VersionData(s.run.name, keys=base_keys, settings=s)}
    for name, (keys, vs) in swept.items():
        versions[name] = VersionData(name, keys=keys, settings=vs, sweep_variant=True)
    metric_rows = []
    for src in srcs:
        t = pl.read_csv(src.folder / "benchmarks.tsv", separator="\t", infer_schema_length=0)
        t = t.filter(pl.col("target").is_not_null() & (pl.col("target") != "") & (pl.col("metric") != "(script)"))
        metric_rows.append(t.select("benchmark", "metric", "category", "target"))
        cost = _resources(src, s)
        for run in t["run"].unique(maintain_order=True).to_list():
            vname, rep = _version_of(run, s, src)
            if vname not in versions:
                if src.kind != "collect":
                    log(f"atlas: run {run} matches no version of these settings; left out")
                    continue
                found = _compared_method(vname, src, log)
                if found is None:
                    continue
                versions[vname] = found
            v = versions[vname]
            vals = v.values.setdefault(src.dataset, {})
            for group, metric, target, value in t.filter(pl.col("run") == run).select(
                    "benchmark", "metric", "target", "value").iter_rows():
                x = float(value) if value not in (None, "") else math.nan
                sc = benchmark.metric_score(x, target) if math.isfinite(x) else None
                vals.setdefault((group, metric), {})[rep] = sc
            for k in ("hours", "peak_gb"):
                c = cost.get(run, {}).get(k, math.nan)
                vals.setdefault(("scalability", k), {})[rep] = c if math.isfinite(c) else None
            if not SEED_COPY.match(run):
                v.figures.setdefault(src.dataset, {}).update(_figures(src, s, run, vname))
    rows = (pl.concat(metric_rows) if metric_rows else
            pl.DataFrame(schema={"benchmark": pl.String, "metric": pl.String, "category": pl.String,
                                 "target": pl.String}))
    # metrics with a value somewhere: one with none (impossible in this design, e.g. other units of the same prep
    # where each prep has one unit) would only make every objective over it incomplete
    used = {k for v in versions.values() for d in v.values.values() for k, per in d.items()
            if any(x is not None for x in per.values())}
    return {k: v for k, v in versions.items() if v.values}, rows.filter(
        pl.struct("benchmark", "metric").map_elements(lambda r: (r["benchmark"], r["metric"]) in used,
                                                      return_dtype=pl.Boolean))


def _compared_method(name: str, src: Source, log) -> VersionData | None:
    """A compared method's version: its kind and levers from its method folder (embedcompare's method.json)."""
    folder = src.methods / name if src.methods else None
    if folder is None or not (folder / "method.json").exists():
        log(f"atlas: compared method {name}: no method folder with method.json (an embedcompare run's methods/); "
            "left out, as it has no spec to build its version from")
        return None
    m = json.loads((folder / "method.json").read_text())
    kind = m.get("method", "")
    levers = dict(m.get("levers", {}))
    keys = {"method": kind, **{k: v for k, v in m.get("levers_set", {}).items()
                               if isinstance(v, (str, int, float, bool))}}
    return VersionData(name, kind=kind, keys=keys, levers=levers)


def _results_entry(v: VersionData, sm: SuiteMap) -> dict:
    values, replicates = {}, {}
    for dataset, metrics in v.values.items():
        reps = sorted({r for m in metrics.values() for r in m}, key=lambda r: int(r[4:]))
        replicates[dataset] = reps
        out = {}
        for (group, metric), per in metrics.items():
            key = metric if group == "scalability" else sm.keys.get((group, metric))
            if key is None:
                continue
            vals = [per.get(r) for r in reps]
            if any(x is not None for x in vals):
                out[key] = [x if x is not None else math.nan for x in vals]
        values[dataset] = out
    entry = {"suite": sm.suite, "values": values, "replicates": replicates, "run": {"made by": "template-mc atlas"}}
    if v.figures:
        entry["figures"] = v.figures
    return entry


def _spec(v: VersionData):
    """The version's headway spec: template-mC's with its settings, or a compared method's with its levers."""
    if v.kind == "template-mC":
        from template_mc.spec import graphspec
        return graphspec.spec(v.settings)
    module = importlib.import_module(f"embedcompare.methods.{v.kind}_graphspec")
    return module.spec(v.levers)


def build(s: Settings, compare: Sequence[Path] = (), out: Path | None = None, log=print) -> Path:
    """The atlas and its page (module docstring); returns the atlas folder."""
    import headway
    from headway.atlas import Atlas
    compare = remembered_comparisons(s, list(compare))
    srcs = sources(s, compare)
    assert srcs, f"atlas: no judged results under {s.run.runs} for {s.run.name} (run template-mc sweep first)"
    versions, metric_rows = gather(s, srcs, log)
    sm = suite(s, metric_rows, srcs)
    out = Path(out) if out else s.run.runs / f"{s.run.name}__atlas"
    if out.exists():
        shutil.rmtree(out)                       # rebuilt from the results on disk
    base = s.run.name
    order = [base] + [n for n in versions if n != base]
    for k, name in enumerate(order):
        v = versions[name]
        try:
            spec = _spec(v)
        except ImportError as e:
            log(f"atlas: {name}: its spec cannot be loaded ({e}); left out")
            continue
        parents = [base] if v.sweep_variant else []
        why = ("a sweep variant of the base run's settings: " + ", ".join(f"{a} = {b}" for a, b in v.keys.items())
               if v.sweep_variant else "")
        headway.build(spec, out=None, json=None, name=name, results=[_results_entry(v, sm)], keys=v.keys or None,
                      atlas=str(out), parents=parents, why=why, verify=(k == 0))
        log(f"atlas: version {name} ({k + 1} of {len(order)})")
    at = Atlas.open(out)
    names = set(at.names)
    variants = [n for n in versions if versions[n].sweep_variant and n in names]
    if variants:
        r = at.relate("alternatives", variants, base=base, rid="sweep", label="the sweep's variants of the settings")
        swept = sorted({k for n in variants for k in versions[n].keys})
        if len(swept) >= 2:
            levels = {json.dumps({k: versions[n].keys.get(k) for k in swept}, sort_keys=True) for n in variants}
            if len(levels) == len(variants):
                at.relate("factorial", variants, rid="sweep_factorial", factors=swept,
                          label="the sweep as a factorial over its swept settings")
        at.set_view("sweep", {"kind": "graph", "query": f"relation:{r['id']}"})
    compared = [n for n in versions if versions[n].kind != "template-mC" and n in names]
    if compared:
        at.relate("alternatives", compared, base=base, rid="methods", label="other methods compared with template-mC")
        at.set_view("methods", {"kind": "stack", "path": [base, *compared], "baseline": base})
    headway.atlas_page(str(out), str(out / "atlas.html"))
    log(f"atlas: {len(names)} versions; page {out / 'atlas.html'}")
    return out


def remembered_comparisons(s: Settings, given: list[Path]) -> list[Path]:
    """The comparison folders to include: those given now and every one given before that still exists. They are kept
    in <runs>/<name>__atlas_comparisons.json (beside the atlas, which is remade from scratch), so a later rebuild (after
    another sweep, say) keeps a comparison made by the embedcompare harness elsewhere."""
    record = s.run.runs / f"{s.run.name}__atlas_comparisons.json"
    before = [Path(x) for x in json.loads(record.read_text())] if record.exists() else []
    out = []
    for d in [*before, *[Path(x).resolve() for x in given]]:
        has_results = (d / "benchmarks.tsv").exists() or (d / "results" / "benchmarks.tsv").exists()
        if has_results and d not in out:
            out.append(d)
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps([str(d) for d in out], indent=1) + "\n")
    return out


def build_if_possible(s: Settings, compare: Sequence[Path] = (), log=print) -> Path | None:
    """build, when headway (and the method's spec) can be imported; otherwise a log line and nothing."""
    try:
        import headway  # noqa: F401
        from template_mc.spec import graphspec  # noqa: F401
    except ImportError as e:
        log(f"atlas: not made ({e}); install headway to make it, then run template-mc atlas SETTINGS")
        return None
    return build(s, compare, log=log)
