"""Metric declarations: every neighbour metric is one computation (metrics.py), declared in the settings.

For each judged cell: its k nearest pool cells inside its stratum. Observed = the mean of a relation between the cell
and those neighbours; expected = the mean of the same relation between the cell and every other pool cell of the
stratum (what random neighbours would give). The metric's value is sum(observed) / sum(expected) over the judged
cells, and its target says what a good embedding gives:
  equal   about 1: the embedding ignores what the relation measures (technical factors, nuisance values)
  above   above 1: neighbours share it (biology, reproducibility)
  below   below 1
Pool cells are the cells that can be neighbours ([benchmark] pool, default train and test); judged cells are those a
value is computed for ([benchmark] evaluate, default test). Cells whose expected value is 0 (e.g. a unit with one
plate, a condition with one unit) carry no information and are left out; so are cells missing any column the metric
uses.

A metric ([[benchmark.metric]] in the settings):
  name      the metric's name in the tables
  category  required: technical, biological, reproducibility, or a name of your own (the summaries count better and
            worse metrics per category: benchmark.py)
  group     the benchmark column of its rows (default "declared")
  within    the stratum, a list: columns of the cells table (cells.tsv) whose values a cell's neighbours must share,
            e.g. ["organoid", "cluster"]; "col/width" bins a number (floor(col / width)), e.g. "level/0.05", and a
            cell whose value is missing, NaN or infinite is in no bin (left out); default none
  relation  what is counted for a cell i and a neighbour j:
              same:c / differ:c        the cells' values of column c are equal / differ
              A & B & ...              all of these (same and differ only; e.g. "differ:organoid & same:prep")
              close:c, close:log10:c   |c_i - c_j| (a number; target equal: below 1 means the embedding tracks c)
              partner:c                the other half-cell of the same parent (table "half_cells"; same as same:c)
              twin:P                   the overlap of two neighbour sets: the cell's neighbours are found in the
                                       embedding made from half 1 of genome partition P and looked up among its
                                       neighbours in the embedding made from half 2 (the full embedding is not used).
                                       evaluate() also takes any two embeddings of the same cells as the pair
              departures:P             shared departures (departures.py): the cell's neighbours are found in the
                                       embedding made from one half of genome partition P, and the cell's
                                       methylation departures on the other half are compared with theirs (rho = sum
                                       over shared bins of D_i D_j over the sum of S_i S_j); both directions. Not a
                                       ratio of sums: value exp(rho_N - rho_R), the excess over random cells of the
                                       stratum (departure_rows). Label-free biology on genome the embedding never saw
              spread:c=v               not a neighbour metric: the judged cells' spread along each embedding axis
                                       against that of the pool cells with c = v (e.g. "spread:split=train"):
                                       exp of the variance-weighted mean of |log(sd_judged / sd_v)| over the axes,
                                       1 when judged cells sit like those cells (target equal). within must be empty
              region:R                 the same, the cell's neighbours found in the full embedding and looked up
                                       among its neighbours when every cell is placed by the regions of BED file R
                                       alone (for an amtal run, its exact part of the position: attribute.py);
                                       R one of [benchmark] regions_should, regions_shouldnt, regions (by file name)
  target    equal, above or below
  by        optional list of columns: the metric also for each of their values, over the judged cells having it
  table     "cells" (default: the run's cells.tsv, with the deviation columns when [benchmark] deviations is set:
            dev.<file>.<label>, nbin.<file>.<label> = floor(log2 of the cell's calls under the label),
            top_hypo.<file>, top_hyper.<file>; deviations.py) or "half_cells" (split cells: each parent cell's two
            halves, judged and compared among half-cells only, like with like)
  k         neighbours, a positive integer (default [benchmark] neighbours). A stratum with k or fewer other pool
            cells gives each judged cell all of them as neighbours (_stratum_k)
The rows a metric gives are described in report.py. A metric whose inputs the run lacks (no twin runs for a
partition, no region embedding, no half-cells) is reported as "not available" with an empty value, never as 0; a
metric that fails is recorded as failed and the others go on.

Built-in metrics are made from the [benchmark] roles (builtin()), unless builtin_metrics = false; declared metrics
are added. See docs/benchmarks.md.
"""
import re
from collections.abc import Sequence
from dataclasses import dataclass

TARGETS = ("equal", "above", "below")
KEYS = {"name", "group", "category", "within", "relation", "target", "by", "table", "k"}
DEVIATION = "deviation"       # set by builtin() on a deviation metric, never declared: (file, what, shuffled copy)
# The built-in groups' categories (docs/benchmarks.md, "Metric categories"). The group "sensitivity" is not here: its category
# depends on the file (biological for regions_should, technical for regions_shouldnt) and is set in builtin().
# [benchmark] categories re-files a group.
CATEGORIES = {"within_unit_mixing": "technical", "replicate_units": "technical", "nuisance": "technical",
              "condition_structure": "biological", "labels": "biological", "deviations": "biological",
              "held_out_genome": "reproducibility", "split_cells": "reproducibility",
              "shared_departures": "biological", "generalization": "reproducibility"}


@dataclass(frozen=True)
class Relation:
    """A metric's relation, parsed (module docstring)."""
    kind: str                                   # "indicator" (same/differ/partner), "close", "twin", "region",
    #                                             "departures" or "spread"
    same: tuple[str, ...] = ()                  # indicator: columns that must be equal
    differ: tuple[str, ...] = ()                # indicator: columns that must differ
    column: str = ""                            # close, spread: the column; twin, departures: the partition;
    #                                             region: the region file
    log10: bool = False                         # close: compare log10 of the column
    value: str = ""                             # spread: the value of column that names the reference cells

    def columns(self) -> list[str]:
        """The cells-table columns the relation reads."""
        return [*self.same, *self.differ, *([self.column] if self.kind in ("close", "spread") else [])]


def parse_relation(text: str) -> Relation:
    """A relation written as in the module docstring ("same:a & differ:b", "close:log10:calls", "twin:halves"),
    parsed; stops with a message for any other form."""
    parts = [p.strip() for p in text.split("&")]
    if len(parts) == 1 and parts[0].startswith("close:"):
        rest = parts[0].removeprefix("close:")
        if rest.startswith("log10:"):
            return Relation("close", column=rest.removeprefix("log10:"), log10=True)
        return Relation("close", column=rest)
    if len(parts) == 1 and parts[0].startswith("twin:"):
        return Relation("twin", column=parts[0].removeprefix("twin:"))
    if len(parts) == 1 and parts[0].startswith("region:"):
        return Relation("region", column=parts[0].removeprefix("region:"))
    if len(parts) == 1 and parts[0].startswith("departures:"):
        return Relation("departures", column=parts[0].removeprefix("departures:"))
    if len(parts) == 1 and parts[0].startswith("spread:"):
        col, eq, val = parts[0].removeprefix("spread:").partition("=")
        assert eq and col and val, f"metric relation {text!r}: spread:<column>=<value>, e.g. spread:split=train"
        return Relation("spread", column=col.strip(), value=val.strip())
    same, differ = [], []
    for p in parts:
        m = re.fullmatch(r"(same|differ|partner):(.+)", p)
        assert m, f"metric relation {text!r}: each part is same:<column>, differ:<column> or partner:<column> " \
                  "(close:, twin:, region:, departures: and spread: stand alone)"
        (differ if m.group(1) == "differ" else same).append(m.group(2).strip())
    return Relation("indicator", tuple(same), tuple(differ))


def check(decl: dict) -> dict:
    """A declared metric, checked and filled with defaults (module docstring). Each key must have its type: within
    and by lists of column names (a single text would be read as its letters), name, relation, category, group,
    target and table texts, k a positive integer."""
    unknown = set(decl) - KEYS - {DEVIATION}
    assert not unknown, f"[[benchmark.metric]] {decl.get('name')!r}: unknown keys {sorted(unknown)}"
    assert "name" in decl and "relation" in decl and "target" in decl, \
        f"[[benchmark.metric]]: name, relation and target are required ({decl})"
    where = f"[[benchmark.metric]] {decl['name']!r}"
    for key in ("name", "relation", "target", "category", "group", "table"):
        assert key not in decl or isinstance(decl[key], str), f"{where}: {key} is a text, not {decl[key]!r}"
    assert decl.get("category"), (f"{where}: a category is required (technical, biological, reproducibility, or a "
                                  "name of your own)")
    assert decl["target"] in TARGETS, f"{where}: target one of {TARGETS}"
    rel = parse_relation(decl["relation"])
    assert rel.kind != "spread" or not decl.get("within"), f"{where}: a spread metric has no within"
    out = {"group": "declared", "within": [], "by": [], "table": "cells", "k": None, **decl}
    for key in ("within", "by"):
        assert isinstance(out[key], (list, tuple)) and all(isinstance(c, str) for c in out[key]), \
            f"{where}: {key} is a list of column names, e.g. [{out[key]!r}], not {out[key]!r}"
        out[key] = list(out[key])
    k = out["k"]
    assert k is None or (isinstance(k, int) and not isinstance(k, bool) and k > 0), \
        f"{where}: k is a positive integer, not {k!r}"
    assert out["table"] in ("cells", "half_cells"), f"{where}: table cells or half_cells"
    return out


# ---- the built-in metrics, from the design roles ---------------------------------------------------------------------
SHUFFLED = "__shuffled"           # a deviations file's shuffled copies are named <file>__shuffled<k> (deviations.py)


def shuffled_name(file: str, k: int) -> str:
    """The name of file's k-th shuffled copy (deviations.py, Shuffled labels)."""
    return f"{file}{SHUFFLED}{k}"


def _deviation_metrics(file: str, labels: Sequence[str], copy: int) -> list[dict]:
    """A deviations file's metrics (copy 0), or those of its copy-th shuffled copy: per label, how much neighbours'
    deviations differ, over random cells, among cells at a similar depth under it; per file, how often neighbours
    share the top hypo and top hyper label, among cells at a similar depth under the file's "all" (a shuffled copy
    uses its file's). Each carries DEVIATION = (the file, the label or "top hypo" / "top hyper", copy), which
    report.shuffle_contrasts pairs a file's metrics with its copies' by."""
    f = shuffled_name(file, copy) if copy else file
    out = [{"group": "deviations", "name": f"{f} {lab}: deviation difference ratio", "within": [f"nbin.{f}.{lab}"],
            "relation": f"close:dev.{f}.{lab}", "target": "below", DEVIATION: (file, lab, copy)} for lab in labels]
    out += [{"group": "deviations", "name": f"{f}: same top {kind} label ratio", "within": [f"nbin.{file}.all"],
             "relation": f"same:top_{kind}.{f}", "target": "above", DEVIATION: (file, f"top {kind}", copy)}
            for kind in ("hypo", "hyper")]
    return out


def builtin(b, partitions: Sequence[str], split_blocks: Sequence[str], should: Sequence[str] = (),
            shouldnt: Sequence[str] = (), deviations: dict[str, list[str]] | None = None,
            shuffles: int = 0, split: str | None = None) -> list[dict]:
    """The metrics made from the [benchmark] roles (b: settings.Benchmark): the integration, biology, reproducibility,
    nuisance, split-cell, shared-departure, spread and deviation metrics (docs/benchmarks.md). deviations: {file
    name: its labels} (deviations.declared_labels); shuffles: the shuffled copies of each ([benchmark]
    deviation_shuffles), whose metrics are made too and compared with the file's by report.shuffle_contrasts; split: the
    split column ([design] split), for the spread of judged cells against train cells. Every metric on the cells
    table is also given for each value of [benchmark] by (e.g. a period column: early and late cells)."""
    out = []
    unit, state = b.unit, (b.labels[0] if b.labels else "cluster")
    if unit:
        for f in b.within_unit:            # within_unit_mixing
            out.append({"group": "within_unit_mixing", "name": f"{f}: mixing ratio", "within": [unit],
                        "relation": f"differ:{f}", "target": "equal"})
        for within, suffix in ((list(b.condition), ""), (list(b.condition) + [state], f" within state ({state})")):
            out.append({"group": "replicate_units", "name": f"other units, all: ratio{suffix}", "within": within,
                        "relation": f"differ:{unit}", "target": "equal"})
            for f in b.between_unit:
                out.append({"group": "replicate_units", "name": f"other units, same {f}: ratio{suffix}",
                            "within": within, "relation": f"differ:{unit} & same:{f}", "target": "equal"})
                out.append({"group": "replicate_units", "name": f"other units, other {f}: ratio{suffix}",
                            "within": within, "relation": f"differ:{unit} & differ:{f}", "target": "equal"})
    if b.condition:                        # condition_structure
        out.append({"group": "condition_structure", "name": "same all condition columns ratio",
                    "relation": " & ".join(f"same:{c}" for c in b.condition), "target": "above"})
        if len(b.condition) > 1:
            for c in b.condition:
                out.append({"group": "condition_structure", "name": f"same {c} ratio", "relation": f"same:{c}",
                            "target": "above"})
    for col in b.labels:                   # labels
        out.append({"group": "labels", "name": f"{col}: same label ratio", "relation": f"same:{col}",
                    "target": "above"})
    for cov in b.covariates:               # nuisance: neighbours as alike in the covariate as random cells
        rel = f"close:log10:{cov}" if cov == "calls" else f"close:{cov}"
        for within, label in (([unit] if unit else [], "within unit"),
                              (([unit] if unit else []) + [state], f"within unit and state ({state})")):
            out.append({"group": "nuisance", "name": f"{cov}: neighbour difference ratio, {label}", "within": within,
                        "relation": rel, "target": "equal"})
    for p in partitions:                   # shared departures: neighbours from one half, departures on the other
        out.append({"group": "shared_departures", "name": f"{p}: shared departures excess, {'within unit' if unit else 'all pool cells'}",
                    "within": [unit] if unit else [], "relation": f"departures:{p}", "target": "above"})
    if split:                              # generalization: judged cells spread like train cells
        out.append({"group": "generalization", "name": "spread against train cells ratio",
                    "relation": f"spread:{split}=train", "target": "equal"})
    for p in partitions:                   # held_out_genome
        out.append({"group": "held_out_genome", "name": f"{p}: twin neighbour overlap ratio, all pool cells",
                    "relation": f"twin:{p}", "target": "above"})
        if unit:
            out.append({"group": "held_out_genome", "name": f"{p}: twin neighbour overlap ratio, within unit",
                        "within": [unit], "relation": f"twin:{p}", "target": "above"})
    region_strata = [([], "all pool cells")] + ([([unit], "within unit")] if unit else [])
    for names, target, kind in ((should, "above", "should"), (shouldnt, "equal", "shouldnt")):   # sensitivity
        for r in names:
            for within, label in region_strata:
                out.append({"group": "sensitivity", "name": f"{kind} {r}: neighbour recovery ratio, {label}",
                            "within": within, "relation": f"region:{r}", "target": target,
                            "category": "biological" if kind == "should" else "technical"})
    if split_blocks:                       # split cells: halves of one cell among half-cells
        u = [unit] if unit else []
        for within, label in ((["block"], "all"), (["block", *u, "cluster"], "unit, cluster"),
                              (["block", *u, "cluster", "parent_level/0.05"], "unit, cluster, level")):
            out.append({"group": "split_cells", "name": f"partner ratio, {label}", "within": within,
                        "relation": "partner:parent", "target": "above", "table": "half_cells", "by": ["block"]})
    for f, labels in (deviations or {}).items():   # deviations (deviations.py), and their shuffled copies
        for copy in range(shuffles + 1):
            out += _deviation_metrics(f, labels, copy)
    for d in out:
        d.setdefault("category", CATEGORIES.get(d["group"]))
        if d.get("table", "cells") == "cells":          # [benchmark] by: each metric also per value of these columns
            d["by"] = [*d.get("by", []), *[c for c in getattr(b, "by", ()) if c not in d.get("by", [])]]
    return [check(d) for d in out]
