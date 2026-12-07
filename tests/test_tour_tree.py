"""A tour of the feature tree (method/tree.py, stage tree): region sets made by splitting the genome's CGs by one
labelled source after another. Start it with TestLens's "Start tour"; under plain pytest it checks that every step
still happens (it is skipped if the testlens_tour package is not installed)."""
from pathlib import Path

import numpy as np
import pytest

from template_mc.io.reference import read_intervals
from template_mc.io.settings import Source, Tree
from template_mc.method import tree

tour_package = pytest.importorskip("testlens_tour")
chart = tour_package.chart

FLOW = """
flowchart LR
  sources[labelled BED files: one per source] --> labels[each CG's label in each source]
  labels --> combos[distinct label combinations] --> split[split by each source in order]
  split --> leaves[leaves: the region sets] --> bed[region_sets.bed]
"""

POS = np.arange(100) * 100                       # one chromosome of 100 CGs, 100 bp apart


def write_source(path: Path, runs: list[tuple[int, int, str]]) -> Path:
    """A labelled BED file: each run (first CG, last CG, label) as one interval from the first CG's C to the last
    CG's G."""
    path.write_text("".join(f"chr1\t{POS[a]}\t{POS[b] + 2}\t{label}\n" for a, b, label in runs))
    return path


def draw_leaves(v):
    """Each CG's leaf along the chromosome, and the sources' labels above it (matplotlib, for plot=)."""
    import matplotlib.pyplot as plt
    table = v.returned["cg_labels"]
    pos = table["pos"].to_numpy()
    fig, axes = plt.subplots(3, 1, figsize=(6, 2.2), sharex=True)
    for ax, column in zip(axes, ["celltype", "state", "leaf"]):
        codes = table[column].to_numpy()
        ax.scatter(pos, np.zeros(len(codes)), c=np.where(codes < 0, np.nan, codes), cmap="tab10", s=12,
                   marker="s", vmin=0, vmax=9)
        ax.scatter(pos[codes < 0], np.zeros((codes < 0).sum()), c="lightgrey", s=12, marker="s")
        ax.set_yticks([0], [column])
    axes[-1].set_xlabel("position (bp); grey: none (or dropped, for leaf)")
    fig.tight_layout()
    return fig


@pytest.mark.example
def test_tour_of_the_feature_tree(tour, tmp_path):
    celltype = write_source(tmp_path / "celltype.bed", [(0, 39, "neuron"), (40, 69, "glia"), (70, 74, "rare")])
    state = write_source(tmp_path / "state.bed", [(0, 19, "open"), (20, 39, "closed"), (40, 44, "open"),
                                                 (45, 69, "closed"), (80, 94, "open")])
    settings = Tree(order=("celltype", "state"), min_cgs=10,
                    sources={"celltype": Source("celltype", celltype),
                             "state": Source("state", state, drop_unlabeled=True)})

    tour.intro("The feature tree makes the region sets. Each source is one labelled BED file, and the tree splits the "
               "genome's CGs by one source after another ([tree] order). Here one chromosome has 100 CGs. Source "
               "celltype labels CGs 0-39 neuron, 40-69 glia and 70-74 rare; CGs 75-99 have no label. Source state "
               "labels some CGs open or closed, and has drop_unlabeled = true. A node needs at least min_cgs = 10 "
               "CGs.")
    tour.diagram("flow", FLOW)
    tour.when(tree.source_labels, returns=True, at="flow:labels", show=["returned"],
              say="Each CG takes the label of the source's interval that holds it, or none (-1). Labels are written "
                  "<source>:<label>. These are celltype's labels and every CG's label number.")
    tour.when(tree.build, sets="combos", at="flow:combos", show=["combos", "counts"],
              say="Many CGs share the same labels in every source, so the tree is built on the distinct combinations "
                  "(celltype, state), with each one's number of CGs, not on single CGs.")
    tour.when(tree.split_tree, returns=True, at="flow:split", show=["returned"],
              say="The nodes, level by level. Split by celltype (an ordinary source): every label with at least 10 "
                  "CGs becomes a child, the largest first. none counts as a label: CGs 75-99 make a node of their own. "
                  "rare, with 5 CGs, is too small for a node of its own, and the small labels together are too few "
                  "to pool into an 'other' node, so they join the largest child: 'neuron (+ minor)'. Split by state "
                  "(drop_unlabeled): every leaf must carry one of its labels, so CGs it leaves unlabelled are dropped, "
                  "and so are labels with fewer than 10 CGs in a node (glia's 5 open CGs).")
    tour.when(tree.build, sets="pos", at="flow:leaves",
              chart=chart.track(x="pos", color="leaf", title="each CG's leaf (-1: dropped)"),
              say="Every leaf, a node at the last level, is a region set. Each CG gets its leaf, or -1 if it was "
                  "dropped.")
    tour.when(tree.build, returns=True, at="flow:bed", plot=draw_leaves,
              say="The stage writes these tables: leaves.tsv (each leaf's path of labels, CGs and segments) and "
                  "region_sets.bed, the runs of adjacent CGs in one leaf, which the region_counts stage counts "
                  "every cell's calls in.")

    out = tree.build({"chr1": POS}, settings, {k: read_intervals(v.file) for k, v in settings.sources.items()})
    leaves = out["leaves"]
    assert leaves["path"].to_list() == ["celltype:neuron (+ minor) > state:open",
                                        "celltype:neuron (+ minor) > state:closed",
                                        "celltype:glia > state:closed", "none > state:open"]
    assert leaves["cgs"].to_list() == [20, 20, 25, 15]
    assert (out["cg_labels"]["leaf"] == -1).sum() == 20       # CGs 40-44, 70-79 and 95-99 dropped
