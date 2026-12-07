"""The method's notation and computation graph, for headway (not imported by the method itself).

    headway check template_mc.spec.graphspec              the graph against the code; the equations against the code
    headway build template_mc.spec.graphspec -o template_mc.html

spec(s) builds the graph for one run's settings (template_mc.io.settings.Settings): every declared setting has the run's
value, and the design (kept and removed factors, fit_within, fit_on) and the feature tree's sources are described
from it. spec() uses the settings' defaults; G = spec() is what `headway check template_mc.spec.graphspec` reads. A sweep
variant built as its own headway version (keys such as {"pseudogroups": 10}) is then checked against its own values.

Symbols follow the README ("The method"). A quantity with one copy per fold carries the fold as a superscript,
b^(f)_j; the README's A_0 and A_1 are A^(0) and A^(1). Cell i is in fold f_i and is scored with the model of fold
1 - f_i. Settings are named as in the settings file: the spec's setting keys are the setting names
(pseudogroups, agreement_min, ..., bp, delta, ...).
"""
import dataclasses
from typing import Any

import numpy as np
from numpy.typing import NDArray

from headway import Headway
from template_mc.io.settings import Data, Design, Method, Outputs, Run, Settings, Tree, Windows

MT = "template_mc"
LOGISTIC = {r"\sigma": r"the logistic function, $\sigma(x) = 1 / (1 + e^{-x})$; logit is its inverse"}


def _default(cls: type, name: str) -> Any:
    """A dataclass field's default."""
    return {f.name: f.default for f in dataclasses.fields(cls)}[name]


def _text(values: Any) -> str | None:
    """A design setting as one text value (None when unset or empty), so that it can be a symbol's value."""
    if values is None:
        return None
    if isinstance(values, (tuple, list)):
        return ", ".join(values) if values else None
    return str(values)


def _sources_text(tree: Tree | None) -> str:
    """The tree's sources in split order, as a sentence, from the settings."""
    if tree is None:
        return "This run gives no [tree] section."
    parts = []
    for name in tree.order:
        src = tree.sources[name]
        parts.append(f"{name} ({'drop_unlabeled' if src.drop_unlabeled else 'keeps unlabeled'}: {src.file.name})")
    return "This run's sources, in split order: " + "; ".join(parts) + f"; min_cgs {tree.min_cgs}."


def spec(s: Settings | None = None) -> Headway:
    """The computation graph of a run with settings s (None: the settings' defaults)."""
    method = s.method if s is not None else Method()
    outputs = s.outputs if s is not None else Outputs()
    win = s.windows if s is not None else Windows()
    design = s.design if s is not None else Design()
    tree = s.tree if s is not None else None
    seed_value = s.run.seed if s is not None else _default(Run, "seed")
    base_value = s.data.position_base if s is not None else _default(Data, "position_base")
    region_sets_value = (str(s.data.region_sets) if s is not None and s.data.region_sets is not None else None)

    G = Headway("template-mC", "Single cells embedded from their sparse CG methylation calls: region sets give "
                "pseudogroups of cells, the pseudogroups' profiles give genome-wide templates (cross-fitted by fold), "
                "and every cell is placed by its coefficients on the templates.")

    # ---- indices ----
    i = G.index("i", "i", "cell", "a row of the cells table (train, test or holdout); the final embedding has the "
                "scored cells only", varies=True)
    c = G.index("c", "c", "CG", "a reference CG, from the reference genome")
    o = G.index("omega", r"\omega", "window", "a window of the calls cache: a stretch of CGs spanning less than "
                "`bp`, never crossing a break")
    j = G.index("j", "j", "bin", "the model's unit: a window, or with bin_bp a tile of windows pooled by their start")
    r = G.index("r", "r", "region set", "a set of genomic regions whose calls are pooled; a leaf of the feature tree "
                "or a label of the region-set table", varies=True)
    e = G.index("e", "e", "principal component", "a component of the region-set embedding", varies=True)
    g = G.index("g", "g", "pseudogroup", "a k-means cluster of cells in the region-set embedding")
    k = G.index("k", "k", "template", "a learned direction; the kept ones (fold agreement at least agreement_min) are "
                "the templates", varies=True)
    f = G.index("f", "f", "fold", "one of two halves of the cells, 0 or 1, given in the cells table")
    src = G.index("s", "s", "tree source", "a source of the feature tree: one labelled BED file")

    # ---- settings (named as in the settings file; values from the run's settings) ----
    SM, SW, SO = f"{MT}.io.settings:Method", f"{MT}.io.settings:Windows", f"{MT}.io.settings:Outputs"
    G_ = G.setting("pseudogroups", "G", "pseudogroups", "the number of k-means clusters of the region-set embedding",
                   value=method.pseudogroups, code=f"{SM}.pseudogroups")
    rho_min = G.setting("agreement_min", r"\rho_{\min}", "agreement minimum", "the fold agreement a template needs "
                        "to be kept", value=method.agreement_min, code=f"{SM}.agreement_min")
    p_pow = G.setting("agreement_power", "p", "agreement power", "each axis of the embedding is multiplied by its "
                      "template's agreement to this power", value=method.agreement_power,
                      code=f"{SM}.agreement_power")
    lam = G.setting("ridge", r"\lambda", "ridge", "how strongly coefficients are shrunk toward zero",
                    value=method.ridge, code=f"{SM}.ridge")
    B = G.setting("bin_bp", "B", "bin size (bp)", "unset: the bins are the cache's windows; else windows pooled by "
                  "their start into tiles of B bp", value=method.bin_bp, code=f"{SM}.bin_bp")
    E = G.setting("region_set_pcs", "E", "region-set components", "principal components of the region-set embedding",
                  value=method.region_set_pcs, code=f"{SM}.region_set_pcs")
    Kmax = G.setting("max_templates", r"K_{\max}", "most templates", "the most directions learned",
                     value=method.max_templates, code=f"{SM}.max_templates")
    C_ = G.setting("clusters", "C", "clusters", "the number of k-means clusters of the final embedding",
                   value=outputs.clusters, code=f"{SO}.clusters")
    bp = G.setting("bp", r"\Delta", "tile size (bp)", "windows are bp tiles restarted at breaks", value=win.bp,
                   code=f"{SW}.bp")
    delta = G.setting("delta", r"\delta", "break size", "the least difference in pooled level between the dense "
                      "runs either side of a break", value=win.delta, code=f"{SW}.delta")
    dense = G.setting("dense", r"n_{\mathrm{d}}", "dense run CGs", "the fewest CGs of a dense run", value=win.dense,
                      code=f"{SW}.dense")
    dense_bp = G.setting("dense_bp", r"\Delta_{\mathrm{d}}", "dense run span (bp)", "a dense run's CGs lie within "
                         "this many bp of the gap; also the least distance between breaks", value=win.dense_bp,
                         code=f"{SW}.dense_bp")
    min_calls = G.setting("min_calls", r"n_{\min}", "dense run calls", "pooled calls a dense run needs",
                          value=win.min_calls, code=f"{SW}.min_calls")
    pool_cells = G.setting("cells", r"N_{\mathrm{pool}}", "cells pooled for the breaks", "[windows] cells: train "
                           "cells pooled for the levels (not [data] cells, the cells table)", value=win.cells,
                           code=f"{SW}.cells")
    order = G.setting("order", r"\mathcal{O}", "tree order", "[tree] order: the sources, in the order the tree "
                      "splits by them (required with a [tree] section)",
                      value=_text(tree.order) if tree is not None else None, code=f"{MT}.io.settings:Tree.order")
    min_cgs = G.setting("min_cgs", r"n_{\mathrm{CG}}", "fewest CGs of a node", "[tree] min_cgs (required with a "
                        "[tree] section)", value=tree.min_cgs if tree is not None else None,
                        code=f"{MT}.io.settings:Tree.min_cgs")
    seed = G.setting("seed", r"\mathrm{seed}", "seed", "[run] seed: the seed of the k-means steps", value=seed_value,
                     code=f"{MT}.io.settings:Run.seed")
    base = G.setting("position_base", r"o", "position base", "[data] position_base: 0 if the h5 positions count "
                     "from 0, 1 if from 1", value=base_value, code=f"{MT}.io.settings:Data.position_base")

    # ---- constants fixed in the code (anchored on their values) ----
    TP, EM = f"{MT}.method.templates", f"{MT}.method.embedding"
    KB = G.constant("K_B", "K_B", "bin-intercept pseudocounts", "pseudocounts of the starting values and of the "
                    "prior on $b_j$", value=20.0, code=f"{TP}:BASELINE_PSEUDO#= 20.0")
    KR = G.constant("K_R", "K_R", "residual pseudocounts", value=5.0, code=f"{TP}:RESIDUAL_PSEUDO#= 5.0")
    share = G.constant("learn_share", r"\theta", "learned share", "at most this share of the pseudogroups' number "
                       "of directions is learned", value=0.5, code=f"{TP}:LEARN_SHARE#= 0.5")
    Cb = G.constant("C_bound", r"C_{\max}", "level bound", "levels are kept within $\\pm C_{\\max}$ (logit scale)",
                    value=15.0, code=f"{TP}:C_BOUND#= 15.0")
    rounds = G.constant("rounds", r"n_{\mathrm{rounds}}", "intercept rounds", "rounds of alternating Newton steps",
                        value=6, code=f"{TP}:INTERCEPT_ROUNDS#= 6")
    newton = G.constant("newton", r"n_{\mathrm{Newton}}", "Newton steps per round", value=3,
                        code=f"{TP}:NEWTON_STEPS#= 3")
    Kx = G.constant("K_x", "K_x", "region-set value pseudocounts", value=5.0, code=f"{EM}:REGION_SET_PSEUDO#= 5.0")
    Ka = G.constant("K_a", "K_a", "region-set intercept pseudocounts", "pseudocounts of the prior on $a_r$",
                    value=20.0, code=f"{EM}:INTERCEPT_PSEUDO#= 20.0")
    gamma = G.constant("clip_sd", r"\zeta", "clip", "scaled values are clipped at $\\pm\\zeta$", value=10.0,
                       code=f"{EM}:CLIP_SD#= 10.0")
    eps = G.constant("constant_sd", r"\epsilon", "constant column", "a column with standard deviation at most "
                     "$\\epsilon$ over the train cells is set to 0", value=1e-8, code=f"{EM}:CONSTANT_SD#= 1e-8")
    inits = G.constant("kmeans_inits", r"n_{\mathrm{init}}", "k-means starts", value=10,
                       code=f"{EM}:KMEANS_INITS#= 10")
    exact = G.constant("exact_columns", r"n_{\mathrm{exact}}", "exact PCA limit", "up to this many region sets the "
                       "components are exact; above, ARPACK's iterative solver", value=5000,
                       code=f"{EM}:EXACT_COLUMNS#= 5_000")

    # ---- inputs ----
    SD = f"{MT}.io.settings:Design"
    reads = G.symbol("reads", r"\mu_{i\cdot},\ \tau_{i\cdot}", "h5 reads", "each cell's h5 table: per position, "
                     "methylated reads (c) and unmethylated reads (t), no strand", dims=(i,), role="input",
                     code=f"{MT}.calls.amethyst:cell_calls")
    pos = G.symbol("pos", r"\mathrm{pos}_c", "reference CGs", "the position of every CG of the reference genome, on "
                   "the chromosomes used", dims=(c,), role="input", code=f"{MT}.io.reference:load_cgs")
    D = G.symbol("D", r"\mathcal{D}", "cells table", "one row per cell: its h5 file and dataset, split, fold and "
                 "design columns, read as categories", dims=(i,), role="input", code=f"{MT}.io.cells:read")
    ell = G.symbol("train", r"\ell_i", "train cell", "1 if cell $i$ is a train cell the method learns from (split = "
                   "train, and inside a sweep's train_fraction); test and holdout cells are embedded, never fitted on",
                   dims=(i,), role="input", code=[f"{MT}.io.cells:learns", f"{MT}.io.cells:read#== \"train\").alias(LEARNS)"])
    fi = G.symbol("fold", "f_i", "fold of a cell", "0 or 1, from the cells table's fold column ([design] fold); "
                  "cells sharing technical noise (a well) should share a fold", dims=(i,), role="input",
                  code=f"{SD}.fold")
    keep = G.symbol("keep", r"\mathcal{K}_{\mathrm{keep}}", "kept factors", "[design] keep: biological columns of "
                    "the cells table, protected from the correction"
                    + (f" (this run: {_text(design.keep)})" if design.keep else " (none in this run)"),
                    role="input", value=_text(design.keep), code=f"{SD}.keep")
    remove = G.symbol("remove", r"\mathcal{K}_{\mathrm{remove}}", "removed factors", "[design] remove: technical "
                      "columns of the cells table whose effects are subtracted"
                      + (f" (this run: {_text(design.remove)})" if design.remove else " (none in this run: no "
                         "correction)"), role="input", value=_text(design.remove), code=f"{SD}.remove")
    within = G.symbol("fit_within", r"\mathcal{B}", "fit within", "[design] fit_within: a column whose values are "
                      "blocks corrected separately"
                      + (f" (this run: {design.fit_within})" if design.fit_within else " (unset: one block)"),
                      role="input", value=design.fit_within, code=f"{SD}.fit_within")
    fit_on = G.symbol("fit_on", r"\mathcal{F}", "fit on", "[design] fit_on: an SQL condition choosing which train "
                      "cells the correction learns from"
                      + (f" (this run: {design.fit_on})" if design.fit_on else " (unset: all train cells)"),
                      role="input", value=design.fit_on, code=f"{SD}.fit_on")
    region_sets = G.symbol("region_sets", r"\mathcal{R}", "region-set table", "[data] region_sets: a BED file whose "
                           "4th column names each region's set; given instead of a [tree] section (with neither, the region sets "
                           "are genome blocks of [data] blocks_bp)",
                           role="input", value=region_sets_value, code=f"{MT}.io.settings:Data.region_sets")
    sources = G.symbol("sources", r"\mathcal{S}", "tree sources", "[tree.sources.NAME]: per source, one labelled BED "
                       "file without overlaps (several files are combined beforehand by template-mc-regions combine), "
                       "and whether the source drops unlabeled CGs (drop_unlabeled). " + _sources_text(tree),
                       role="input", value=_text(list(tree.order)) if tree is not None else None,
                       code=f"{MT}.io.settings:Source")

    # ================= stage: tree =================
    T = "tree"
    G.group(T, "tree", "The feature tree: region sets from labelled partitions of the genome's CGs. Built only with "
            "a [tree] section; otherwise the region sets come from [data] region_sets. " + _sources_text(tree))
    lab = G.symbol("lab", r"\lambda_{s}(c)", "source label of a CG", "the label source $s$ gives CG $c$, or none",
                   dims=(c,), per=src)
    G.op("source_labels", "source labels",
         r"\lambda_s(c) = \text{the label of the interval of source } s\text{'s file holding } c"
         r"\text{ (none if no interval holds it)}",
         "Each CG takes the label of the interval of the source's file holding it. Several files are combined into "
         "a source's one file beforehand (template-mc-regions combine).",
         inputs=[pos, sources], outputs=[lab], code=[f"{MT}.method.tree:source_labels", f"{MT}.io.reference:labels_of_cgs"],
         group=T, per=src, condition="region_sets is None")
    leaf = G.symbol("leaf", r"\mathrm{leaf}(c)", "leaf of a CG", "the tree leaf (region set) holding CG $c$, or "
                    "none if the tree dropped it", dims=(c,))
    G.op("split_tree", "split the tree",
         r"\text{node} \to \begin{cases} \text{children: labels with } \ge n_{\mathrm{CG}} \text{ CGs; the rest pooled "
         r"into ``other'' (if } \ge n_{\mathrm{CG}}\text{) or into the largest} & \text{source keeping unlabeled CGs} \\ "
         r"\text{children: labels} \ne \text{none with } \ge n_{\mathrm{CG}} \text{ CGs; the rest dropped} & "
         r"\text{drop\_unlabeled source} \end{cases}",
         "Starting from all CGs, each node is split by the next source in the order. A source keeping unlabeled CGs "
         "leaves a node in which no label reaches min_cgs as it is, and later such sources leave it too (it is "
         "frozen); a drop_unlabeled source still splits a frozen node. Every leaf is a region set.",
         inputs=[lab, order, min_cgs, sources], outputs=[leaf],
         code=[f"{MT}.method.tree:split_tree", f"{MT}.method.tree:build", f"{MT}.stages:tree"], group=T,
         condition="region_sets is None")

    # ================= stage: breaks =================
    BR = "breaks"
    G.group(BR, "breaks", "Places where methylation changes sharply, from pooled levels over sampled train cells, so "
            "that no window mixes CGs on both sides of such a change.")
    y = G.symbol("y", "y_{ic}", "call", "cell $i$'s call at CG $c$: 1 methylated, 0 not, absent where not covered",
                 dims=(i, c))
    G.op("read_calls", "read calls",
         r"y_{ic} = \begin{cases} 1 & \mu_{ic} = \tau_{ic} > 0 \\ 0 & \mu_{ic} = 0 < \tau_{ic} \\ \text{no call} & "
         r"0 < \mu_{ic} < \tau_{ic} \text{ or } \tau_{ic} = 0 \end{cases}",
         "A cell's h5 rows on both strands of a CG are taken together: a row at position $\\mathrm{pos}_c$ is the "
         "+ strand C, one at $\\mathrm{pos}_c + 1$ the − strand C; a row on neither is not a call. A CG whose reads "
         "disagree is left out.",
         inputs=[reads, pos, base], outputs=[y], code=[f"{MT}.calls.amethyst:cell_calls", f"{MT}.calls.amethyst:binary"],
         group=BR, where={r"\mu_{ic},\ \tau_{ic}": "methylated reads and all reads at CG $c$, both strands together "
                          "(positions shifted by the position base $o$)"})
    S = G.symbol("S", r"\mathcal{P}", "pooled cells", "the train cells whose calls are pooled for the breaks",
                 dims=(i,))
    G.op("breaks_sample", "cells pooled",
         r"\mathcal{P} = \text{a uniform draw of } \min(N_{\mathrm{pool}}, \textstyle\sum_i [\mathrm{split}_i = "
         r"\mathrm{train}]) \text{ train cells, seed } 0",
         "Up to [windows] cells train cells, drawn with a fixed seed (not [run] seed), so every run of the same cells "
         "table has the same windows. All train cells are eligible, whatever a sweep's fractions, so runs on "
         "fractions share the windows and the calls cache.",
         inputs=[D, pool_cells], outputs=[S], code=[f"{MT}.method.windows:sample_rows", f"{MT}.stages:breaks_sample"], group=BR)
    Mc = G.symbol("Mc", r"M_c,\ N_c", "pooled calls", "methylated calls and calls at CG $c$ over the pooled cells",
                  dims=(c,))
    G.op("pooled", "pooled levels", r"M_c = \sum_{i \in \mathcal{P}} y_{ic}, \qquad N_c = \sum_{i \in \mathcal{P}} "
         r"[y_{ic} \text{ is a call}]", "The pooled level of each CG is $M_c / N_c$.",
         inputs=[y, S], outputs=[Mc], code=f"{MT}.calls.amethyst:pooled", group=BR)
    brk = G.symbol("breaks", r"\beta_c", "break", "1 if the gap between CG $c$ and the next CG is a break",
                   dims=(c,))
    G.op("breaks", "breaks",
         r"\begin{aligned} &\mathcal{L}_c = \{c' \le c : \mathrm{pos}_c - \mathrm{pos}_{c'} < \Delta_{\mathrm{d}}\}, "
         r"\quad \mathcal{R}_c = \{c' \ge c{+}1 : \mathrm{pos}_{c'} - \mathrm{pos}_{c+1} < \Delta_{\mathrm{d}}\} \\ "
         r"&u_c = \begin{cases} \Big|\frac{\sum_{\mathcal{L}_c} M}{\sum_{\mathcal{L}_c} N} - "
         r"\frac{\sum_{\mathcal{R}_c} M}{\sum_{\mathcal{R}_c} N}\Big| & |\mathcal{L}_c|, |\mathcal{R}_c| \ge "
         r"n_{\mathrm{d}} \text{ and } \sum_{\mathcal{L}_c} N, \sum_{\mathcal{R}_c} N \ge n_{\min} \\ 0 & "
         r"\text{otherwise} \end{cases} \\ &\beta_c = 1 \iff u_c \ge \delta \text{ and no stronger break's midpoint "
         r"lies within } \Delta_{\mathrm{d}} \text{ of this gap's} \end{aligned}",
         "At every gap between adjacent CGs, the dense runs on either side are compared; a gap whose runs differ in "
         "pooled level by at least delta is a break. Of breaks closer than dense_bp (by their midpoints), only the "
         "strongest is kept, taken strongest first.",
         inputs=[Mc, pos, delta, dense, dense_bp, min_calls], outputs=[brk],
         code=[f"{MT}.method.windows:find_breaks", f"{MT}.method.windows:break_scores", f"{MT}.method.windows:pick_breaks"], group=BR,
         where={r"\mathcal{L}_c,\ \mathcal{R}_c": "the CGs left and right of the gap within dense_bp of the CG next "
                "to it (on the same chromosome)", "u_c": "the gap's score"})

    # ================= stage: calls =================
    CA = "calls"
    G.group(CA, "calls cache", "Every cell's calls counted per adaptive window, read from the h5 files once per "
            "cells table: later stages and other settings never read the h5 files again.")
    om = G.symbol("om", r"\omega(c),\ w_\omega", "windows", "each CG's window and each window's reference CGs",
                  dims=(c,))
    G.op("windows", "adaptive windows",
         r"\omega(c) = \big(\mathrm{seg}(c),\ \lfloor (\mathrm{pos}_c - \mathrm{pos}_{\mathrm{first}(\mathrm{seg}(c))})"
         r" / \Delta \rfloor\big) \text{ numbered along the chromosome}, \qquad w_\omega = \#\{c : \omega(c) = "
         r"\omega\}",
         "Per chromosome, the CGs between breaks form segments, and each segment is tiled in bp tiles counted from "
         "its first CG: no window crosses a break, and each spans less than bp. The breaks do not depend on bp.",
         inputs=[pos, brk, bp], outputs=[om],
         code=[f"{MT}.method.windows:window_bins", f"{MT}.method.windows:adaptive_windows", f"{MT}.stages:Breaks.windows"],
         group=CA, where={r"\mathrm{seg}(c)": "the segment of CG $c$: the number of breaks before it on its "
                          "chromosome", r"\mathrm{first}(\cdot)": "a segment's first CG"})
    m_io = G.symbol("m_io", r"m_{i\omega},\ n_{i\omega}", "calls per window", "methylated calls and calls of cell "
                    "$i$ in window $\\omega$: the calls cache", dims=(i, o))
    G.op("calls_cache", "count per window",
         r"m_{i\omega} = \sum_{c:\, \omega(c) = \omega} y_{ic}, \qquad n_{i\omega} = \#\{c \text{ covered}: "
         r"\omega(c) = \omega\}",
         "Every cell of the cells table, every chromosome used, whatever part of the genome or share of the cells a "
         "run uses. Stored as compressed rows.",
         inputs=[y, om], outputs=[m_io], code=[f"{MT}.calls.cache:_cell", f"{MT}.calls.cache:build", f"{MT}.stages:calls"],
         group=CA)

    # ================= stage: region_counts =================
    RC = "region_counts"
    G.group(RC, "region counts", "The region sets snapped to whole windows, and every cell's calls per region set "
            "summed from the calls cache (on one half of a genome partition, that half's windows only).")
    rc = G.symbol("rc", "r(c)", "region set of a CG", "numbered in region-set order: by each set's first interval in "
                  "the table sorted by chromosome name as text, then start; none for CGs in no set", dims=(c,))
    G.op("region_labels", "region set of each CG",
         r"r(c) = \begin{cases} \mathrm{leaf}(c) & \text{with a [tree] section} \\ \text{the label of the interval "
         r"of } \mathcal{R} \text{ holding } c & \text{otherwise} \end{cases}",
         "The region-set table is the tree's leaves written as a BED file, [data] region_sets, or with neither, "
         "genome blocks of [data] blocks_bp; either way each reference CG takes the label of the interval holding it.",
         inputs=[leaf, region_sets, pos], outputs=[rc],
         code=[f"{MT}.stages:region_counts", f"{MT}.io.reference:labels_of_cgs", f"{MT}.io.reference:read_intervals"],
         group=RC)
    ro = G.symbol("ro", r"r(\omega)", "region set of a window", "none if the window is not snapped to a set",
                  dims=(o,))
    G.op("snap", "snap to windows",
         r"r(\omega) = \begin{cases} \operatorname{argmax}_r\, n_{\omega r} \text{ (ties: the smaller } r) & 2 "
         r"\sum_r n_{\omega r} \ge w_\omega \\ \text{none} & \text{otherwise} \end{cases}, \qquad n_{\omega r} = "
         r"\#\{c : \omega(c) = \omega,\ r(c) = r\}",
         "A region set is a set of CGs and the cache counts windows, so each window goes to the region set holding "
         "most of its CGs, if region-set CGs are at least half of the window's CGs. A region set's snapped CGs are "
         "the CGs of its windows.",
         inputs=[om, rc], outputs=[ro], code=[f"{MT}.method.windows:snap", f"{MT}.method.windows:snap_windows"], group=RC,
         where={r"n_{\omega r}": "the CGs of window $\\omega$ in region set $r$"})
    m_ir = G.symbol("m_ir", r"m_{ir},\ n_{ir}", "calls per region set", "methylated calls and calls of cell $i$ in "
                    "region set $r$", dims=(i, r))
    G.op("region_counts", "count per region set",
         r"m_{ir} = \sum_{\omega:\, r(\omega) = r} m_{i\omega}, \qquad n_{ir} = \sum_{\omega:\, r(\omega) = r} "
         r"n_{i\omega}",
         "Sums over the snapped windows, so a new region-set table or feature tree costs no pass over the h5 files. "
         "A run on one half of a genome partition ([run] partition, half) counts only the windows starting in that "
         "half.",
         inputs=[m_io, ro], outputs=[m_ir],
         code=[f"{MT}.method.windows:count_snapped", f"{MT}.stages:region_counts#counted = "], group=RC)

    # ================= stage: region_embedding =================
    RE = "region_embedding"
    G.group(RE, "region-set embedding", "Each cell's methylation in every region set relative to its own level, "
            "prepared (scaled, the removed factors subtracted) and reduced to its leading principal components.")
    a_r = G.symbol("a_r", "a_r", "region-set intercept", "a region set's methylation level (logit), fitted on the "
                   "train cells; region sets without a train cell's call are dropped", dims=(r,))
    G.op("region_intercepts", "region-set intercepts",
         r"m_{ir} \sim \operatorname{Binomial}\big(n_{ir},\ \sigma(a_r + d_i)\big) \text{ over train cells}, \quad "
         r"a_r \sim \mathcal{N}\big(\operatorname{logit} p_0,\ 4 / K_a\big), \quad \textstyle\sum_{i:\,\ell_i} d_i = 0",
         "The region-set intercepts are fitted together with the train cells' intercepts (the same alternating Newton "
         "fit as the model's bin and pseudogroup intercepts, with region sets as rows and train cells as columns). The "
         "prior stands for $K_a$ pseudocounts at the train cells' overall fraction $p_0$. Region sets in which no "
         "train cell has a call are dropped.",
         inputs=[m_ir, ell, Ka, rounds, newton], outputs=[a_r],
         code=[f"{EM}:region_set_values", f"{TP}:fit_intercepts"], group=RE,
         where={"d_i": "train cell $i$'s intercept, used only in this fit", "p_0": "the train cells' overall "
                "methylated fraction, $\\sum m / \\sum n$", **LOGISTIC})
    h_i = G.symbol("h_i", "h_i", "region-set level", "a cell's overall methylation relative to the region-set "
                   "intercepts (logit); not the level $c_i$ of the coefficients", dims=(i,))
    G.op("region_level", "region-set level",
         r"\sum_r n_{ir}\, \sigma(a_r + h_i) = \sum_r m_{ir}, \qquad |h_i| \le C_{\max}; \quad h_i = 0 \text{ for a "
         r"cell without calls}",
         "Every cell's level, train or not, with the $a_r$ fixed: 30 Newton steps from 0.",
         inputs=[m_ir, a_r, Cb], outputs=[h_i], code=f"{EM}:cell_intercepts", group=RE, where=LOGISTIC)
    x_ir = G.symbol("x_ir", "x_{ir}", "region-set values", dims=(i, r))
    G.op("region_values", "region-set values",
         r"x_{ir} = \frac{m_{ir} + K_x\, q_{ir}}{n_{ir} + K_x} - q_{ir}, \qquad q_{ir} = \sigma(a_r + h_i)",
         "The cell's fraction in the region set, shrunk toward its expected value $q_{ir}$ by $K_x$ pseudocounts, "
         "minus that value. The cell's level is removed on the logit scale and its pattern kept on the fraction "
         "scale, so a cell's level barely moves region sets that are unmethylated everywhere.",
         inputs=[m_ir, a_r, h_i, Kx], outputs=[x_ir], code=f"{EM}:region_set_values", group=RE, where=LOGISTIC)

    def prepare(stage: str, x: Any, col: Any, v: str, agreement: Any = None, final: bool = False) -> Any:
        """The preparation of a table (embedding.prepare): scale, (weigh,) correct. Returns the prepared table."""
        cl = col.tex
        xs = G.symbol(f"{v}_scaled_{stage}", rf"\tilde {v}_{{i{cl}}}", "scaled values", dims=(i, col))
        G.op(f"scale_{stage}", "scale",
             rf"\tilde {v}_{{i{cl}}} = \begin{{cases}} \operatorname{{clip}}_{{\pm\zeta}}\!\left(\frac{{{x.tex} - "
             rf"\mu_{cl}}}{{\mathrm{{sd}}_{cl}}}\right) & \mathrm{{sd}}_{cl} > \epsilon \\ 0 & \text{{otherwise}} "
             rf"\end{{cases}}",
             "Each column centred and divided by its standard deviation over the train cells, then clipped, so every "
             "column counts equally and a few extreme cells cannot dominate one; a column with no spread over the "
             "train cells is set to 0." + (" Only the scored cells (status scored) are prepared." if final else ""),
             inputs=[x, ell, gamma, eps], outputs=[xs], code=[f"{EM}:scale", f"{EM}:train_mean_sd"], group=stage,
             where={rf"\mu_{cl}": f"the mean of ${x.tex}$ over the train cells",
                    rf"\mathrm{{sd}}_{cl}": f"the standard deviation of ${x.tex}$ over the train cells (divisor "
                                           "the number of train cells)"})
        cur = xs
        if agreement is not None:
            xw = G.symbol(f"{v}_weighed", rf"\check {v}_{{i{cl}}}", "weighed values", dims=(i, col))
            G.op("weigh", "weigh by fold agreement",
                 rf"\check {v}_{{i{cl}}} = \tilde {v}_{{i{cl}}}\, \max(\rho_{cl}, 0)^{{p}}",
                 "Each axis multiplied by its template's fold agreement to the power agreement_power, so templates "
                 "both folds show clearly weigh more in distances between cells.",
                 inputs=[xs, agreement, p_pow], outputs=[xw], code=[f"{EM}:weigh", f"{EM}:agreement_weight"],
                 group=stage)
            cur = xw
        out = G.symbol(f"{v}_corrected_{stage}", rf"\hat {v}_{{i{cl}}}",
                       "final embedding" if final else "corrected values",
                       "the method's embedding: one axis per kept template (cells.tsv axis1 … axisK)" if final else "",
                       dims=(i, col), role="output" if final else "value")
        G.op(f"correct_{stage}", "subtract removed factors",
             rf"\begin{{aligned}} &\hat {v}_{{i{cl}}} = {cur.tex} - \sum_{{F \in \mathcal{{K}}_{{\mathrm{{remove}}}}}}"
             rf" \gamma_{{F,\, b(i),\, F(i),\, {cl}}} \\ &\bar y_{{u{cl}}} = \sum_{{F \in "
             rf"\mathcal{{K}}_{{\mathrm{{keep}}}}}} \beta_{{F,\, F(u),\, {cl}}} + \sum_{{F \in "
             rf"\mathcal{{K}}_{{\mathrm{{remove}}}}}} \gamma_{{F,\, b,\, F(u),\, {cl}}} + \varepsilon_{{u{cl}}} "
             rf"\text{{ by least squares over block }} b\text{{'s combinations }} u \end{{aligned}}",
             "Within each block (fit_within), the means of the fitting cells sharing each combination of kept and "
             "removed levels are fitted, unweighted (each combination counts once), as kept effects plus removed "
             "effects; every cell, fitting or not, has its removed levels' effects subtracted. A block or level "
             "without fitting cells gets no effect, so its cells are not corrected. The run stops if a removed "
             "factor cannot be told apart from the kept ones (the design matrix is not of full rank).",
             inputs=[cur, D, ell, keep, remove, within, fit_on], outputs=[out],
             code=[f"{MT}.method.correction:correct", f"{MT}.method.correction:Correction.apply", f"{MT}.method.correction:BlockFit.effects",
                   f"{MT}.method.correction:BlockFit", f"{MT}.method.correction:fitting_cells", f"{EM}:prepare"],
             group=stage,
             where={"b(i),\\ b": "cell $i$'s block (a value of fit_within; one block if unset), a block",
                    "u": "a combination of kept and removed levels within a block holding at least one fitting cell",
                    rf"\bar y_{{u{cl}}}": f"the mean of ${cur.tex}$ over combination $u$'s fitting cells: train cells "
                                         "that satisfy fit_on and have a value in every design column",
                    r"F(i),\ F(u)": "the level of factor $F$ of cell $i$, of combination $u$",
                    r"\beta": "the kept effects: the first kept factor one per level (in place of an intercept), "
                              "the others summing to 0 over their levels",
                    r"\gamma": "the removed effects, summing to 0 over each factor's levels in the block; 0 for a "
                               "level or block without fitting cells"})
        return out

    xhat = prepare(RE, x_ir, r, "x")
    eta = G.symbol("eta", r"\eta_{ie}", "region-set embedding", "each cell's coordinates on the first $E$ principal "
                   "components", dims=(i, e))
    G.op("pca_region", "principal components",
         r"\eta_{ie} = \big(\hat x_{i\cdot} - \bar{\hat x}\big)^{\!\top} u_e, \qquad e = 1, \dots, E",
         "Fitted on the train cells, applied to every cell. Exact eigenvectors of the train cells' covariance up to "
         "$n_{\\mathrm{exact}}$ region sets; above that, ARPACK's iterative solution for the leading ones.",
         inputs=[xhat, ell, E, exact], outputs=[eta], code=[f"{EM}:pca", f"{MT}.stages:region_embedding"],
         group=RE, where={r"\bar{\hat x}": "the mean of $\\hat x_{i\\cdot}$ over the train cells",
                          "u_e": "eigenvector $e$ of the train cells' covariance of $\\hat x$, largest first"})

    # ================= stage: pseudogroups =================
    PG = "pseudogroups"
    G.group(PG, "pseudogroups", "Groups of similar cells, whose calls are pooled so that each bin has enough calls "
            "to learn templates from.")
    g_i = G.symbol("g_i", "g_i", "pseudogroup of a cell", "cells.tsv pseudogroup", dims=(i,), role="output")
    G.op("pseudogroups", "k-means",
         r"g_i = \operatorname{argmin}_{q \in 1..G} \lVert \eta_{i\cdot} - \mu_q \rVert",
         "K-means fitted on the train cells ($n_{\\mathrm{init}}$ starts, the best kept, seeded by [run] seed) and "
         "applied to every cell; named c1, c2, … by their size among the train cells, largest first.",
         inputs=[eta, ell, G_, seed, inits], outputs=[g_i],
         code=[f"{EM}:kmeans", f"{MT}.stages:pseudogroups"], group=PG,
         where={r"\mu_q": "centre $q$, fitted on the train cells"})

    # ================= stage: profiles =================
    PR = "profiles"
    G.group(PR, "profiles", "Per fold, each pseudogroup's train cells' calls summed per bin.")
    jb = G.symbol("jb", r"j(\omega),\ w_j", "model bins", "each window's bin and each bin's reference CGs ($w_j \\ge "
                  "1$)", dims=(o,))
    G.op("model_bins", "model bins",
         r"j(\omega) = \begin{cases} \omega & B \text{ unset} \\ \big(\mathrm{chrom}_\omega,\ \lfloor "
         r"\mathrm{start}_\omega / B \rfloor\big) & \text{otherwise} \end{cases}, \qquad w_j = "
         r"\sum_{\omega:\, j(\omega) = j} w_\omega",
         "The model's bins: the cache's windows one to one, or with bin_bp windows pooled by their start into tiles. "
         "On one half of a genome partition, only the windows starting in that half; bins are numbered along the "
         "chromosomes.",
         inputs=[om, B], outputs=[jb], code=[f"{MT}.calls.cache:Calls", f"{MT}.method.windows:model_bins",
                                             f"{MT}.stages:kept_windows"], group=PR,
         where={r"\mathrm{chrom}_\omega,\ \mathrm{start}_\omega": "the window's chromosome and the position of its "
                "first CG"})
    m_ij = G.symbol("m_ij", r"m_{ij},\ n_{ij}", "calls per bin", "methylated calls and calls of cell $i$ in bin $j$",
                    dims=(i, j))
    G.op("cell_bins", "count per bin",
         r"m_{ij} = \sum_{\omega:\, j(\omega) = j} m_{i\omega}, \qquad n_{ij} = \sum_{\omega:\, j(\omega) = j} "
         r"n_{i\omega}", "A cell's calls in the model's bins, read from the calls cache.",
         inputs=[m_io, jb], outputs=[m_ij], code=f"{MT}.calls.cache:Calls.row", group=PR)
    m_jg = G.symbol("m_jg", r"m^{(f)}_{jg},\ n^{(f)}_{jg}", "profiles", "pseudogroup $g$'s methylated calls and calls "
                    "in bin $j$, over fold $f$'s train cells", dims=(j, g), per=f)
    G.op("profiles", "pool pseudogroups",
         r"m^{(f)}_{jg} = \sum_{i:\, \ell_i,\, f_i = f,\, g_i = g} m_{ij}, \qquad n^{(f)}_{jg} = \sum_{i:\, \ell_i,\, "
         r"f_i = f,\, g_i = g} n_{ij}",
         "Pooling a pseudogroup's cells gives each bin enough calls to estimate its methylation there. Each fold pools "
         "only its own train cells, so each fold's per-bin values are learned without the other fold's cells. "
         "Pseudogroups are columns, the one with most train cells first; a pseudogroup without train cells has none.",
         inputs=[m_ij, g_i, ell, fi], outputs=[m_jg],
         code=[f"{MT}.stages:profiles", f"{MT}.method.profiles:pooled", f"{MT}.stages:_sum_pseudogroup"], group=PR, per=f)

    # ================= stage: model =================
    MO = "model"
    G.group(MO, "model", "The templates, learned from the two folds' profiles. Cross-fitting (README): what comes "
            "from the other fold only is a cell's bin intercepts $b_j$ and loading values $L_{jk}$, fitted from the "
            "other fold's profiles. What uses both folds: the directions $V$ and which templates are kept (from "
            "$A^{(0)\\top} A^{(0)} + A^{(1)\\top} A^{(1)}$ and the agreement), and the pseudogroups, clustered on all "
            "train cells. A train cell's own calls therefore enter its model through the directions, the kept set and "
            "its pseudogroup's membership, though not through the per-bin values it is scored with. Test and holdout "
            "cells enter no part of the model.")
    b_j = G.symbol("b_j", r"b^{(f)}_j", "bin intercept", "a bin's methylation level (logit), all pseudogroups "
                   "together; stored as fold<f>_intercepts.npy", dims=(j,), per=f, role="output")
    d_g = G.symbol("d_g", r"d^{(f)}_g", "pseudogroup intercept", "a pseudogroup's overall level (logit) relative to "
                   "the others; centred", dims=(g,), per=f)
    G.op("intercepts", "bin and pseudogroup intercepts",
         r"m^{(f)}_{jg} \sim \operatorname{Binomial}\big(n^{(f)}_{jg},\ \sigma(b^{(f)}_j + d^{(f)}_g)\big), \quad "
         r"b^{(f)}_j \sim \mathcal{N}\big(\operatorname{logit} p^{(f)}_0,\ 4 / K_B\big), \quad \textstyle\sum_g "
         r"d^{(f)}_g = 0",
         "What a pseudogroup's fraction in a bin would be if pseudogroups differed only in their overall level: a "
         "pseudogroup that is only more methylated everywhere is absorbed by its $d_g$ and leaves no residuals. The "
         "prior's variance $4/K_B$ is the inverse curvature of $K_B$ pseudocounts at $p_0$ taken at $q = 0.5$. "
         "Started at $b_j = \\operatorname{logit}((\\sum_g m_{jg} + K_B p_0)/(\\sum_g n_{jg} + K_B))$, $d = 0$; "
         "$n_{\\mathrm{rounds}}$ rounds of $n_{\\mathrm{Newton}}$ Newton steps on $d$ (then centred), then on $b$.",
         inputs=[m_jg, KB, rounds, newton], outputs=[b_j, d_g],
         code=[f"{TP}:fit_intercepts", f"{TP}:_b_steps", f"{TP}:_d_terms"], group=MO, per=f,
         where={r"p^{(f)}_0": "fold $f$'s overall methylated fraction, $\\sum_{jg} m_{jg} / \\sum_{jg} n_{jg}$",
                **LOGISTIC})
    R = G.symbol("R", r"R^{(f)}_{jg}", "residuals", dims=(j, g), per=f)
    G.op("residuals", "residuals",
         r"R^{(f)}_{jg} = \frac{m^{(f)}_{jg} + K_R\, q^{(f)}_{jg}}{n^{(f)}_{jg} + K_R} - q^{(f)}_{jg}, \qquad "
         r"q^{(f)}_{jg} = \sigma(b^{(f)}_j + d^{(f)}_g)",
         "How much more (or less) methylated pseudogroup $g$ is in bin $j$ than its level and the bin's predict, "
         "shrunk toward 0 by $K_R$ pseudocounts when it has few calls there.",
         inputs=[m_jg, b_j, d_g, KR], outputs=[R], code=f"{TP}:_residuals", group=MO, per=f, where=LOGISTIC)
    Rc = G.symbol("Rc", r"\tilde R^{(f)}_{jg}", "centred residuals", dims=(j, g), per=f)
    A = G.symbol("A", r"A^{(f)}", "weighted centred residuals", "bins × pseudogroups", dims=(j, g), per=f)
    G.op("centre", "centre and weigh",
         r"\tilde R^{(f)}_{jg} = R^{(f)}_{jg} - \frac{\sum_{j'} w_{j'} R^{(f)}_{j'g}}{\sum_{j'} w_{j'}}, \qquad "
         r"A^{(f)} = \operatorname{diag}(\sqrt{w})\, \tilde R^{(f)}",
         "Each pseudogroup's $w$-weighted mean residual over the bins is subtracted, so that a direction describes "
         "which bins differ between pseudogroups rather than a pseudogroup's overall level; weighing rows by "
         "$\\sqrt{w_j}$ makes each reference CG count once in $A^\\top A$.",
         inputs=[R, jb], outputs=[Rc, A],
         code=[f"{TP}:_centre_part", f"{TP}:_gram_part", f"{TP}:fit#centre = sum"], group=MO, per=f)
    V = G.symbol("V", r"V_{gk},\ \Lambda_k", "directions", "eigenvectors (columns $v_k$) and eigenvalues, largest "
                 "first", dims=(g, k))
    vshare = G.symbol("variance_share", r"\Lambda_k / \textstyle\sum \Lambda", "variance share", "templates.tsv "
                      "variance_share", dims=(k,), role="output")
    G.op("directions", "directions",
         r"V,\ \Lambda = \text{the top } K \text{ eigenvectors and eigenvalues of } A^{(0)\top} A^{(0)} + "
         r"A^{(1)\top} A^{(1)}, \qquad K = \min\big(K_{\max},\ \max(1, \lfloor \theta G' \rfloor),\ G' - 1\big)",
         "Both folds together. Each direction is a weighting of the pseudogroups. At most $G' - 1$: the bin "
         "intercepts leave each bin's residuals summing to about 0 over the pseudogroups, so the last direction "
         "holds little. The variance share divides each eigenvalue (negative ones taken as 0) by the sum of all.",
         inputs=[A, Kmax, share], outputs=[V, vshare],
         code=[f"{TP}:fit#gram = sum..vk = v[:, :K]", f"{TP}:fit#K = min(max_templates"], group=MO,
         where={"G'": "the number of pseudogroups with train cells (the profiles' columns)"})
    rho = G.symbol("rho", r"\rho_k", "fold agreement", "templates.tsv agreement: near 1 for a pattern both folds "
                   "show, near 0 for one fold's noise", dims=(k,), role="output")
    kept = G.symbol("kept", r"\mathcal{T}", "kept templates", "the kept directions: the templates", dims=(k,))
    scores = G.symbol("pg_scores", r"V_{gk} \sqrt{\Lambda_k}", "pseudogroup scores", "the kept columns of $V$, each "
                      "times the square root of its eigenvalue", dims=(g, k), role="output")
    G.op("agreement", "fold agreement",
         r"\rho_k = \frac{\langle A^{(0)} v_k,\ A^{(1)} v_k \rangle}{\lVert A^{(0)} v_k \rVert\, \lVert A^{(1)} v_k "
         r"\rVert}, \qquad \mathcal{T} = \{k : \rho_k \ge \rho_{\min}\} \cup \{\operatorname{argmax}_k \rho_k\}",
         "Each fold's weighted residuals projected on the direction separately and compared over the bins (the "
         "cosine). Directions reaching agreement_min are kept, and the most agreeing one always.",
         inputs=[A, V, rho_min], outputs=[rho, kept, scores],
         code=f"{TP}:fit#dot, sq0, sq1 = ..\"pseudogroup_scores\"", group=MO)
    L = G.symbol("L", r"L^{(f)}_{jk}", "loadings", "a template's value per bin, on the fraction scale; stored as "
                 "fold<f>_loadings.npy", dims=(j, k), per=f, role="output")
    G.op("loadings", "loadings",
         r"L^{(f)}_{jk} = \sum_g \tilde R^{(f)}_{jg}\, V_{gk}, \qquad k \in \mathcal{T}",
         "Each kept direction as a value per bin, from that fold's own centred residuals (without $\\sqrt{w}$). A "
         "fold's model is its loadings and its bin intercepts $b^{(f)}_j$.",
         inputs=[Rc, V, kept], outputs=[L], code=[f"{TP}:_loadings_part", f"{TP}:fit#step 6 per fold"], group=MO,
         per=f)

    # ================= stage: coefficients =================
    CO = "coefficients"
    G.group(CO, "coefficients", "Every cell, train, test or holdout, placed on the model of the fold it is not in: "
            "the other fold's bin intercepts and loadings.")
    P = G.symbol("P", r"P^{(f)}_k", "ridge penalty", "$\\lambda s_k^2$, the same for every cell scored on fold $f$'s "
                 "model", dims=(k,), per=f)
    G.op("ridge_penalty", "ridge penalty",
         r"P^{(f)}_k = \lambda\, \big(s^{(f)}_k\big)^2, \qquad \big(s^{(f)}_k\big)^2 = \frac{1}{J} \sum_j "
         r"\big(L^{(f)}_{jk} - \bar L^{(f)}_k\big)^2",
         "The penalty has the same size relative to each template's own scale: the usual ridge on standardized "
         "predictors.", inputs=[L, lam], outputs=[P], code=[f"{TP}:ridge_penalty", f"{TP}:model"], group=CO,
         per=f, where={"J": "the number of bins", r"\bar L^{(f)}_k": "the mean of template $k$'s loadings over "
                       "all bins"})
    c_i = G.symbol("c_i", "c_i", "level", "a cell's overall methylation relative to the bin intercepts of the model "
                   "it is scored on (logit); cells.tsv level", dims=(i,), role="output")
    G.op("level", "level",
         r"\sum_j n_{ij}\, \sigma\big(b^{(1-f_i)}_j + c_i\big) = \sum_j m_{ij}, \qquad |c_i| \le C_{\max}",
         "Over the bins the cell covers; Newton steps from 0 (at most 30, stopping once a step is below "
         "$10^{-10}$).", inputs=[m_ij, b_j, fi, Cb], outputs=[c_i], code=f"{TP}:cell_level", group=CO, per=i,
         where={r"b^{(1-f_i)}_j": "the bin intercepts of the fold cell $i$ is not in", **LOGISTIC})
    z = G.symbol("z", "z_{ik}", "coefficients", "cell $i$'s weight on kept template $k$; cells.tsv t1 … tK; none "
                 "for a cell without calls in the run's bins", dims=(i, k), role="output")
    status = G.symbol("status", r"\mathrm{status}_i", "status", "scored, no calls, or not sampled (a sweep's "
                      "fraction leaves the cell out)", dims=(i,), role="output")
    G.op("coefficients", "coefficients",
         r"\begin{aligned} z_{i\cdot} &= \operatorname{argmin}_{z} \sum_j n_{ij} \Big(\frac{m_{ij}}{n_{ij}} - "
         r"\sigma\big(b^{(1-f_i)}_j + c_i\big) - \sum_k z_k L^{(1-f_i)}_{jk}\Big)^2 + \sum_k P^{(1-f_i)}_k z_k^2 \\ "
         r"&= \big(L^\top N_i L + \operatorname{diag}(P)\big)^{-1} L^\top N_i\, \xi_i \end{aligned}",
         "A weighted ridge regression without intercept of the cell's departures from its level-shifted intercepts on "
         "the other fold's loadings, over the bins it covers ($P_k = \\lambda s_k^2$, so the penalty is the README's "
         "$\\lambda \\sum_k s_k^2 z_{ik}^2$). Solved from the normal equations by Cholesky (the matrix is positive "
         "definite when every $P_k > 0$); otherwise as ordinary least squares with one extra row $\\sqrt{P_k}$ per "
         "template.",
         inputs=[m_ij, b_j, L, P, c_i, fi], outputs=[z, status],
         code=[f"{TP}:coefficients", f"{TP}:ridge_solve", f"{TP}:score_cell", f"{MT}.stages:_score"], group=CO,
         per=i,
         where={r"L,\ P": "the other fold's loadings (over the cell's covered bins) and penalty",
                "N_i": "$\\operatorname{diag}(n_{ij})$ over the covered bins",
                r"\xi_i": "the vector $m_{ij}/n_{ij} - \\sigma(b^{(1-f_i)}_j + c_i)$ over the covered bins",
                **LOGISTIC})

    # ================= stage: embedding =================
    EMB = "embedding"
    G.group(EMB, "embedding", "The prepared coefficients are the final embedding: one axis per kept template, no "
            "PCA.")
    zhat = prepare(EMB, z, k, "z", agreement=rho, final=True)

    # ================= stage: clusters =================
    CL = "clusters"
    G.group(CL, "clusters", "K-means clusters of the final embedding.")
    kappa = G.symbol("cluster", r"\kappa_i", "cluster", "cells.tsv cluster; empty for cells without an embedding",
                     dims=(i,), role="output")
    G.op("clusters", "k-means",
         r"\kappa_i = \operatorname{argmin}_{q \in 1..C} \lVert \hat z_{i\cdot} - \mu_q \rVert",
         "Fitted on the train cells, applied to every embedded cell, named c1, c2, … by their size among the train "
         "cells, largest first (so test and holdout cells never rename a cluster).",
         inputs=[zhat, ell, C_, seed, inits], outputs=[kappa],
         code=[f"{EM}:kmeans", f"{MT}.stages:clusters"], group=CL,
         where={r"\mu_q": "centre $q$, fitted on the train cells"})

    _register_checks(G)
    return G


# ---- equations checked against the code ------------------------------------------------------------------------------
def _close(x: Any, y: Any, what: str, tol: float = 1e-6) -> None:
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    assert x.shape == y.shape, f"{what}: shapes {x.shape} and {y.shape}"
    err = float(np.max(np.abs(x - y), initial=0))
    assert err <= tol * max(1.0, float(np.max(np.abs(y), initial=0))), f"{what}: off by {err:.3g}"


def _sigmoid(x: NDArray) -> NDArray[np.float64]:
    return 1 / (1 + np.exp(-np.asarray(x, np.float64)))


def check_read_calls() -> None:
    """y_ic as written (all reads methylated: 1; none: 0; mixed: no call), against amethyst.binary."""
    from template_mc.calls import amethyst
    rng = np.random.default_rng(0)
    cg = rng.integers(0, 15, 60)
    n = rng.integers(0, 3, 60)
    m = rng.binomial(n, rng.choice([0.0, 1.0, 0.5], 60))
    got_cg, got_y = amethyst.binary(cg, m, n)
    expected = {}
    for x in np.unique(cg):
        mu, tau = m[cg == x].sum(), n[cg == x].sum()
        if tau > 0 and mu == tau:
            expected[int(x)] = 1
        elif tau > 0 and mu == 0:
            expected[int(x)] = 0
    assert dict(zip(got_cg.tolist(), got_y.tolist())) == expected, "y_ic"


def check_breaks() -> None:
    """u_c and the strongest-first choice of breaks as written, against windows.break_scores and pick_breaks."""
    from template_mc.method import windows
    rng = np.random.default_rng(1)
    pos = np.sort(rng.choice(3000, 80, replace=False)).astype(np.int64)
    level = np.where(pos < 1500, 0.9, 0.1)
    N = rng.integers(0, 15, 80)
    M = rng.binomial(N, level)
    dense, dense_bp, min_calls, delta = 3, 100, 30, 0.3
    u = np.zeros(79)
    for c in range(79):
        left = [x for x in range(c + 1) if pos[c] - pos[x] < dense_bp]
        right = [x for x in range(c + 1, 80) if pos[x] - pos[c + 1] < dense_bp]
        ln, rn = N[left].sum(), N[right].sum()
        if len(left) >= dense and len(right) >= dense and ln >= min_calls and rn >= min_calls:
            u[c] = abs(M[left].sum() / ln - M[right].sum() / rn)
    score = windows.break_scores(pos, M, N, dense, dense_bp, min_calls)[0]
    _close(score, u, "u_c")
    chosen: list[int] = []
    for c in sorted(np.flatnonzero(u >= delta), key=lambda x: -u[x]):
        mid = (pos[c] + pos[c + 1]) / 2
        if all(abs(mid - (pos[x] + pos[x + 1]) / 2) >= dense_bp for x in chosen):
            chosen.append(int(c))
    assert windows.pick_breaks(pos, score, delta, dense_bp).tolist() == sorted(chosen), "beta_c"


def check_windows() -> None:
    """omega(c) as written (segment between breaks, then bp tile from the segment's first CG), against
    windows.adaptive_windows."""
    from template_mc.method import windows
    rng = np.random.default_rng(2)
    pos = np.sort(rng.choice(5000, 120, replace=False)).astype(np.int64)
    breaks = np.sort(rng.choice(119, 6, replace=False)).astype(np.int64)
    seg = np.array([int((breaks < c).sum()) for c in range(120)])
    first = {s: int(np.flatnonzero(seg == s)[0]) for s in np.unique(seg)}
    keys = [(int(seg[c]), int((pos[c] - pos[first[seg[c]]]) // 200)) for c in range(120)]
    number = {key: n for n, key in enumerate(sorted(set(keys)))}
    assert windows.adaptive_windows(pos, breaks, 200).tolist() == [number[x] for x in keys], "omega(c)"


def check_snap() -> None:
    """r(omega) as written (the set with most CGs, ties the smaller number, if sets hold at least half the window's
    CGs), against windows.snap_windows."""
    from template_mc.method import windows
    rng = np.random.default_rng(3)
    window = np.sort(rng.integers(0, 25, 200))
    label = np.where(rng.random(200) < 0.6, rng.integers(0, 4, 200), -1)
    expected = []
    for w in range(25):
        on = window == w
        counts = np.bincount(label[on & (label >= 0)], minlength=4)
        expected.append(int(np.argmax(counts)) if on.any() and 2 * counts.sum() >= on.sum() else -1)
    assert windows.snap_windows(window, label, 25).tolist() == expected, "r(omega)"


def check_region_counts() -> None:
    """m_ir, n_ir as sums over the snapped windows, against windows.count_snapped."""
    from template_mc.method import windows
    rng = np.random.default_rng(4)
    dense_m = rng.integers(0, 3, (9, 30))
    dense_n = dense_m + rng.integers(0, 3, (9, 30))
    window_set = rng.integers(-1, 5, 30)
    indptr, index, m, n = [0], [], [], []
    for x in range(9):
        on = np.flatnonzero(dense_n[x] > 0)
        index += on.tolist()
        m += dense_m[x, on].tolist()
        n += dense_n[x, on].tolist()
        indptr.append(len(index))
    got_m, got_n = windows.count_snapped(np.array(indptr), np.array(index), np.array(m), np.array(n), window_set, 5,
                                         log=lambda _: None, chunk=4)
    for rr in range(5):
        _close(got_m[:, rr], dense_m[:, window_set == rr].sum(1), "m_ir")
        _close(got_n[:, rr], dense_n[:, window_set == rr].sum(1), "n_ir")


def check_region_values() -> None:
    """h_i solves its equation and x_ir is as written, from the code's own a_r; region sets without train calls are
    dropped (embedding.region_set_values)."""
    from template_mc.method import embedding
    rng = np.random.default_rng(5)
    n = rng.integers(0, 6, (30, 8)).astype(np.float64)
    learns = rng.random(30) < 0.7
    n[learns, 3] = 0                                           # region set 3: no train cell's call
    n[0] = 0                                                   # a cell without calls
    m = rng.binomial(n.astype(int), rng.uniform(0.2, 0.8, 8)).astype(np.float64)
    x, seen, a, h = embedding.region_set_values(m, n, learns)
    assert seen.tolist() == [rr != 3 for rr in range(8)], "dropped region sets"
    ms, ns = m[:, seen], n[:, seen]
    has = ns.sum(1) > 0
    q = _sigmoid(a[None, :] + h[:, None])
    _close((ns * q).sum(1)[has], ms.sum(1)[has], "h_i equation", 1e-6)
    assert h[0] == 0, "h_i of a cell without calls"
    _close(x, (ms + 5 * q) / (ns + 5) - q, "x_ir", 1e-5)


def check_scale() -> None:
    """The scaled values as written (train mean and sd, clip, constant columns 0), against embedding.scale."""
    from template_mc.method import embedding
    rng = np.random.default_rng(6)
    x = rng.normal(size=(40, 5)) * [1, 1, 1, 1, 0]
    x[3, 1] = 200.0                                            # clipped
    learns = rng.random(40) < 0.6
    mu, sd = x[learns].mean(0), x[learns].std(0)
    expected = np.where(sd > 1e-8, np.clip((x - mu) / np.where(sd > 1e-8, sd, 1), -10, 10), 0)
    _close(embedding.scale(x.copy(), learns), expected, "scaled values")


def check_weigh() -> None:
    """The agreement weight max(rho_k, 0)^p, against embedding.weigh."""
    from template_mc.method import embedding
    rng = np.random.default_rng(7)
    x = rng.normal(size=(6, 4))
    rho = np.array([0.9, 0.2, -0.1, 0.5])
    _close(embedding.weigh(x.copy(), rho, 0.75), x * np.maximum(rho, 0) ** 0.75, "weighed values")


def check_correction() -> None:
    """The removed effects by least squares on combination means (unweighted; first kept factor one per level, the
    removed factor summing to 0), fitted per block on fitting cells and subtracted from every cell, against
    correction.correct."""
    import polars as pl
    from template_mc.method import correction
    from template_mc.io.cells import LEARNS
    rng = np.random.default_rng(8)
    n = 120
    t = rng.integers(0, 3, n)
    p = rng.integers(0, 3, n)
    block = rng.integers(0, 2, n)
    learns = rng.random(n) < 0.7
    X = rng.normal(size=(n, 3)) + p[:, None] * 0.5
    design = pl.DataFrame({LEARNS: learns, "t": [f"t{v}" for v in t], "p": [f"p{v}" for v in p],
                           "b": [f"b{v}" for v in block]})
    roles = Design(keep=("t",), remove=("p",), fit_within="b")
    expected = X.copy()
    for bb in range(2):
        fit = learns & (block == bb)
        combos = sorted({(t[x], p[x]) for x in np.flatnonzero(fit)})
        means = np.array([X[fit & (t == a) & (p == q)].mean(0) for a, q in combos])
        levels = sorted({q for _, q in combos})
        kept_cols = np.array([[a == v for v in range(3)] for a, _ in combos], np.float64)
        removed_cols = np.array([[int(q == v) - int(q == levels[-1]) for v in levels[:-1]] for _, q in combos], np.float64)
        coef = np.linalg.lstsq(np.hstack([kept_cols, removed_cols]), means, rcond=None)[0][3:]
        effect = dict(zip(levels, [*coef, -coef.sum(0)]))
        for x in np.flatnonzero(block == bb):
            expected[x] -= effect.get(p[x], 0)
    got, _ = correction.correct(X.copy(), design, roles)
    _close(got, expected, "corrected values", 1e-8)


def check_model() -> None:
    """The intercepts' estimating equations, and the residuals, centring, directions, fold agreement, kept set and
    loadings written out densely, against templates.fit run in chunks of 7 bins (so the chunking is tested too)."""
    from template_mc.method import templates
    from template_mc.util.workers import Workers
    rng = np.random.default_rng(9)
    n_bins, groups, kmax, rmin = 50, 7, 4, 0.15
    w = rng.integers(1, 5, n_bins).astype(np.float64)
    level = rng.uniform(0.1, 0.9, (n_bins, 1))
    pattern = rng.normal(0, 0.15, (n_bins, 1)) * rng.normal(size=(1, groups))
    profiles = []
    for _ in range(2):
        nn = rng.integers(5, 60, (n_bins, groups))
        mm = rng.binomial(nn, np.clip(level + pattern, 0.02, 0.98))
        profiles.append((mm.astype(np.uint32), nn.astype(np.uint32)))
    chunk = templates.CHUNK
    templates.CHUNK = 7
    try:
        fitted = templates.fit(profiles, w, rmin, kmax, workers=1)
        with Workers(1, {"tables": profiles}) as pool:
            bd = [templates.fit_intercepts(pool, ff, n_bins, groups, templates.BASELINE_PSEUDO) for ff in (0, 1)]
    finally:
        templates.CHUNK = chunk
    As, Rcs = [], []
    for ff, (mm, nn) in enumerate(profiles):
        b, d = bd[ff]
        mf, nf = mm.astype(np.float64), nn.astype(np.float64)
        p0 = mf.sum() / nf.sum()
        q = _sigmoid(b[:, None] + d[None, :])
        # the intercepts: the prior-penalized binomial estimating equations for b, and sum_j n q = sum_j m for d
        grad_b = (nf * q - mf).sum(1) + 20 / 4 * (b - np.log(p0 / (1 - p0)))
        _close(grad_b / nf.sum(1), np.zeros(n_bins), "b_j equation", 1e-3)
        _close(((nf * q).sum(0) - mf.sum(0)) / nf.sum(0), np.zeros(groups), "d_g equation", 1e-3)
        _close(d.sum(), 0.0, "sum of d_g", 1e-9)
        _close(fitted[f"fold{ff}_intercepts"], b, f"b_j fold {ff}", 1e-12)
        R = (mf + 5 * q) / (nf + 5) - q
        Rc = R - (w[:, None] * R).sum(0) / w.sum()
        Rcs.append(Rc)
        As.append(np.sqrt(w)[:, None] * Rc)
    s2, vecs = np.linalg.eigh(As[0].T @ As[0] + As[1].T @ As[1])
    s2, vecs = np.clip(s2[::-1], 0, None), vecs[:, ::-1]
    K = min(kmax, groups - 1, max(1, int(groups * 0.5)))
    V = vecs[:, :K]
    _close(fitted["variance_share"], s2[:K] / s2.sum(), "variance share")
    proj = [a @ V for a in As]
    rho = (proj[0] * proj[1]).sum(0) / np.sqrt((proj[0] ** 2).sum(0) * (proj[1] ** 2).sum(0))
    _close(fitted["agreement_all"], rho, "rho_k")
    kept = rho >= rmin
    kept[np.argmax(rho)] = True
    assert fitted["kept"].tolist() == kept.tolist(), "kept templates"
    for ff in range(2):
        L = Rcs[ff] @ V[:, kept]
        got = fitted[f"fold{ff}_loadings"].astype(np.float64)
        sign = np.sign((got * L).sum(0))                     # an eigenvector's sign is arbitrary
        _close(got * sign, L, f"L_jk fold {ff}", 1e-5)


def check_coefficients() -> None:
    """P_k = ridge x var_j L_jk; c_i solves its equation; z_i is the closed-form ridge solution
    (L'NL + diag P)^-1 L'N xi (templates.ridge_penalty, templates.coefficients)."""
    from template_mc.method import templates
    rng = np.random.default_rng(10)
    L = rng.normal(0, 0.1, (200, 3))
    b = rng.normal(0.5, 1, 200)
    n = rng.integers(1, 4, 200).astype(np.float64)
    m = rng.binomial(n.astype(int), np.clip(_sigmoid(b + 0.3) + L @ [0.5, -0.3, 0.2], 0.01, 0.99)).astype(np.float64)
    P = templates.ridge_penalty(L, 2.0)
    _close(P, 2.0 * L.var(0), "P_k")
    z, c = templates.coefficients(m, n, b, L, P)
    q = _sigmoid(b + c)
    _close((n * q).sum(), m.sum(), "c_i equation", 1e-8)
    xi = m / n - q
    _close(z, np.linalg.solve(L.T @ (n[:, None] * L) + np.diag(P), L.T @ (n * xi)), "z_i", 1e-8)


def check_kmeans_names() -> None:
    """Clusters named c1, c2, ... by their size among the train cells, largest first (embedding.kmeans)."""
    from template_mc.method import embedding
    rng = np.random.default_rng(11)
    coords = np.vstack([rng.normal(cc, 0.1, (sz, 2)) for cc, sz in ((0, 30), (3, 10), (6, 20))])
    learns = rng.random(len(coords)) < 0.8
    names = embedding.kmeans(coords, 3, 0, learns)
    sizes = [int((names[learns] == f"c{q}").sum()) for q in (1, 2, 3)]
    assert sizes == sorted(sizes, reverse=True), f"cluster names by size: {sizes}"


def _register_checks(G: Headway) -> None:
    G.verify("read_calls")(check_read_calls)
    G.verify("breaks")(check_breaks)
    G.verify("windows")(check_windows)
    G.verify("snap")(check_snap)
    G.verify("region_counts")(check_region_counts)
    G.verify("region_level", "region_values")(check_region_values)
    G.verify("scale_region_embedding", "scale_embedding")(check_scale)
    G.verify("weigh")(check_weigh)
    G.verify("correct_region_embedding", "correct_embedding")(check_correction)
    G.verify("intercepts", "residuals", "centre", "directions", "agreement", "loadings")(check_model)
    G.verify("ridge_penalty", "level", "coefficients")(check_coefficients)
    G.verify("pseudogroups", "clusters")(check_kmeans_names)


G = spec()
