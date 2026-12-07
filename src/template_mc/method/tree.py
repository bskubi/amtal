"""The feature tree (stage tree): region sets from labelled BED files (one per source) of the genome's CGs.

Inputs ([tree] in the settings)
  source      one labelled BED file without overlapping intervals (several files are combined into one beforehand by
              template-mc-regions combine, regions/combine.py); each reference CG takes the label of the interval
              holding it, or none. Labels are written <source name>:<label>; none is shared
  order       the sources in split order, one per level of the tree
  min_cgs     the fewest CGs a node may have

Building: starting from all CGs, each node is split by the next source.
  drop_unlabeled = false (the default)
                  every label (none counts as a label) with at least min_cgs CGs in the node becomes a child, the
                  largest first; the other labels are pooled into one child "other (...)" if together they have
                  min_cgs, otherwise added to the largest child ("+ minor"). A node in which no label reaches min_cgs
                  is not split by this source or any later such source (it is frozen)
  drop_unlabeled = true
                  every leaf must carry exactly one of the source's labels: CGs labelled none are dropped, every
                  label with at least min_cgs CGs in the node becomes a child, and the others are dropped with their
                  CGs (no pooling); a node with no such label is dropped. A frozen node is still split by a later
                  drop_unlabeled source, and the children it gets there stay frozen: later sources without
                  drop_unlabeled leave them as they are
Every leaf (a node at the last level) is a region set.

Outputs (the stage folder): cg_labels.parquet (per CG: chromosome, position, each source's label code, its leaf or
-1 if dropped), labels.tsv (source, code, label), nodes.tsv, leaves.tsv (leaf, node, path of labels, CGs, segments),
composition.tsv (per leaf, every source's labels and their CGs), region_sets.bed (runs of adjacent CGs in one leaf,
from the first CG's C to the last CG's G: chromosome, start, end, region set "leaf<k>").
"""
import numpy as np
import polars as pl
from numpy.typing import NDArray

from template_mc.io.reference import PerCG, labels_of_cgs
from template_mc.io.settings import Tree

NONE = -1


def source_labels(cgs: PerCG, name: str, intervals: pl.DataFrame) -> tuple[list[str], NDArray[np.int64]]:
    """(labels, each CG's label code over the chromosomes of cgs concatenated, -1 for none): the label of the
    interval holding each CG, prefixed by the source's name. intervals: the source's file as reference.read_intervals
    reads it (chrom, start, end, label; sorted, without overlaps)."""
    names, of_cg = labels_of_cgs(cgs, intervals)
    return [f"{name}:{x}" for x in names], np.concatenate([of_cg[c] for c in cgs])


def split_tree(codes: NDArray[np.int64], n: NDArray[np.int64], labels: list[list[str]], drop_unlabeled: list[bool],
               min_cgs: int, sources: list[str]) -> tuple[pl.DataFrame, NDArray[np.int64]]:
    """The tree over distinct label combinations: codes (combinations x levels, -1 none), n (CGs of each). Returns
    (nodes, each combination's node at every level, -1 where dropped)."""
    levels = codes.shape[1]
    assign = np.full((len(n), levels), -1, np.int64)
    nodes = [{"id": 0, "parent": -1, "depth": 0, "source": "", "label": "all CGs", "cgs": int(n.sum())}]

    def name(level: int, v: int) -> str:
        return "none" if v == NONE else labels[level][v]

    def child(rows: NDArray[np.int64], level: int, parent: int, label: str) -> int:
        node = len(nodes)
        nodes.append({"id": node, "parent": parent, "depth": level + 1, "source": sources[level], "label": label,
                      "cgs": int(n[rows].sum())})
        assign[rows, level] = node
        return node

    def split(rows: NDArray[np.int64], level: int, parent: int, frozen: bool) -> None:
        if level == levels:
            return
        here = codes[rows, level]
        kinds, inverse = np.unique(here, return_inverse=True)
        sizes = np.bincount(inverse, weights=n[rows])
        by_size = np.argsort(-sizes, kind="stable")
        if drop_unlabeled[level]:
            for i in by_size:
                if kinds[i] != NONE and sizes[i] >= min_cgs:
                    sub = rows[here == kinds[i]]
                    split(sub, level + 1, child(sub, level, parent, name(level, int(kinds[i]))), frozen)
            return                                      # everything else at this level is dropped
        big = [int(kinds[i]) for i in by_size if sizes[i] >= min_cgs]
        if frozen or not big:                           # not split: the node carries on as it is
            assign[rows, level] = parent
            split(rows, level + 1, parent, True)
            return
        small = [int(k) for k in kinds if int(k) not in big]                  # in code order
        # the children: (label, the codes it holds); the large labels, then the small ones pooled or added
        children = [(name(level, v), [v]) for v in big]
        if small and sizes[np.isin(kinds, small)].sum() >= min_cgs:
            shown = [name(level, v) for v in small[:4]]
            children.append(("other (" + ", ".join(shown) + ("…" if len(small) > 4 else "") + ")", small))
        elif small:
            children[0] = (children[0][0] + " (+ minor)", [big[0], *small])
        for label, members in children:
            sub = rows[np.isin(here, members)]
            split(sub, level + 1, child(sub, level, parent, label), False)

    split(np.arange(len(n)), 0, 0, False)
    return pl.DataFrame(nodes), assign


def build(cgs: PerCG, tree: Tree, intervals: dict[str, pl.DataFrame]) -> dict[str, pl.DataFrame]:
    """The tree's tables (module docstring). intervals: each source's labelled intervals, by source name
    (reference.read_intervals of its file)."""
    all_sources = list(tree.sources)
    labels, codes = {}, {}
    for s in all_sources:
        labels[s], codes[s] = source_labels(cgs, s, intervals[s])
    order = list(tree.order)
    matrix = np.stack([codes[s] for s in order], 1)
    # the distinct combinations of the order's labels: each combination's codes, its CG count, and each CG's
    # combination
    combos, inverse, counts = np.unique(matrix, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    nodes, assign = split_tree(combos, counts, [labels[s] for s in order],
                               [tree.sources[s].drop_unlabeled for s in order], tree.min_cgs, order)
    leaf_node = assign[:, -1]
    leaf_ids = np.unique(leaf_node[leaf_node >= 0])
    leaf_of_node = {int(v): i for i, v in enumerate(leaf_ids)}
    leaf_of_combo = np.array([leaf_of_node.get(int(v), -1) for v in leaf_node], np.int64)
    leaf = leaf_of_combo[inverse]
    chrom = np.concatenate([np.full(len(p), c) for c, p in cgs.items()])
    pos = np.concatenate(list(cgs.values()))
    cg_table = pl.DataFrame({"chrom": chrom, "pos": pos, **{s: codes[s] for s in all_sources}, "leaf": leaf})
    # region sets: runs of adjacent CGs in one leaf (a dropped CG or another leaf ends a run)
    run_start = np.flatnonzero(np.r_[True, (leaf[1:] != leaf[:-1]) | (chrom[1:] != chrom[:-1])])
    run_end = np.r_[run_start[1:], len(leaf)] - 1
    keep = leaf[run_start] >= 0
    segments = pl.DataFrame({"chrom": chrom[run_start][keep], "start": pos[run_start][keep],
                             "end": pos[run_end][keep] + 2, "leaf": leaf[run_start][keep]})
    region_sets = segments.select("chrom", "start", "end", label=pl.format("leaf{}", "leaf"))
    # the leaves: path of labels from the root
    parent = dict(zip(nodes["id"].to_list(), nodes["parent"].to_list()))
    label = dict(zip(nodes["id"].to_list(), nodes["label"].to_list()))

    def path(node: int) -> str:
        out = []
        while node > 0:
            out.append(label[node])
            node = parent[node]
        return " > ".join(reversed(out))
    per_leaf = np.bincount(leaf[leaf >= 0], minlength=len(leaf_ids))
    per_leaf_segments = np.bincount(segments["leaf"].to_numpy(), minlength=len(leaf_ids))
    leaves = pl.DataFrame({"leaf": np.arange(len(leaf_ids)), "node": leaf_ids,
                           "path": [path(int(v)) for v in leaf_ids], "cgs": per_leaf, "segments": per_leaf_segments})
    composition = (cg_table.filter(pl.col("leaf") >= 0).unpivot(index="leaf", on=all_sources, variable_name="source",
                                                                 value_name="code")
                   .group_by("leaf", "source", "code").len("cgs").sort("leaf", "source", "code"))
    label_table = pl.concat([pl.DataFrame({"source": s, "code": np.arange(-1, len(labels[s])),
                                           "label": ["none", *labels[s]]}) for s in all_sources])
    composition = composition.join(label_table, on=["source", "code"], how="left").select(
        "leaf", "source", "label", "cgs")
    return {"cg_labels": cg_table, "labels": label_table, "nodes": nodes, "leaves": leaves,
            "composition": composition, "region_sets": region_sets}


def genome_blocks(cgs: PerCG, bp: int) -> pl.DataFrame:
    """The default region sets of a run without a tree or a region-set table: each chromosome cut into blocks of bp
    from 0 to its last CG, each block a region set named <chromosome>:<start in Mb>Mb (in kb below 1 Mb blocks)."""
    unit, scale = ("Mb", 1e6) if bp >= 1_000_000 else ("kb", 1e3)
    rows = []
    for c, pos in cgs.items():
        if len(pos):
            for start in range(0, int(pos[-1]) + 2, bp):
                rows.append((c, start, start + bp, f"{c}:{start / scale:g}{unit}"))
    return pl.DataFrame(rows, schema={"chrom": pl.String, "start": pl.Int64, "end": pl.Int64, "label": pl.String},
                        orient="row")
