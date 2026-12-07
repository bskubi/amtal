"""A tour of the combine builder (regions/combine.py, template-mc-regions combine): several labelled BED files joined
into one tree source, file by file, by the rules first and combine. Start it with TestLens's "Start tour"; under plain
pytest it checks that every step still happens (it is skipped if the testlens_tour package is not installed)."""
from pathlib import Path

import numpy as np
import pytest

from template_mc.regions import combine

tour_package = pytest.importorskip("testlens_tour")
chart = tour_package.chart

POS = np.arange(12) * 100                      # one chromosome of 12 CGs, 100 bp apart
CGS = {"chr1": POS}


def write_bed(path: Path, runs: list[tuple[int, int, str]]) -> Path:
    """A labelled BED file: each run (first CG, last CG, label) as one interval from the first CG's C to the last
    CG's G."""
    path.write_text("".join(f"chr1\t{POS[a]}\t{POS[b] + 2}\t{label}\n" for a, b, label in runs))
    return path


def show_labels(labels, codes) -> str:
    """Each CG's label, as text (for the narration's checks below)."""
    return " | ".join("none" if c < 0 else labels[c] for c in codes)


@pytest.mark.example
def test_tour_of_combining_sources(tour, tmp_path):
    # three files labelling the same 12 CGs: two cell-type peak sets and a stage annotation
    ziffra = write_bed(tmp_path / "ziffra.bed", [(0, 3, "RG"), (6, 7, "IPC")])
    stage = write_bed(tmp_path / "stage.bed", [(2, 5, "early"), (8, 9, "late")])
    marks = write_bed(tmp_path / "marks.bed", [(0, 5, "K27ac"), (6, 11, "K27me3")])
    files = (combine.Partition(ziffra, "ziffra"), combine.Partition(stage, "stage", "first"),
             combine.Partition(marks, "marks", "combine"))

    tour.intro("A tree source reads exactly one labelled BED file; combine is where several are joined into one. "
               "Each reference CG takes the label of the interval holding it in each file (or none), and the files "
               "are joined left to right, each after the first by its rule. Here 12 CGs and three files: ziffra "
               "labels CGs 0-3 RG and 6-7 IPC; stage labels CGs 2-5 early and 8-9 late (rule first); marks labels "
               "CGs 0-5 K27ac and 6-11 K27me3 (rule combine).")
    # (the steps are on of_cg, not on named or new: those are set by lines with a list comprehension, which the
    # debugger can stop inside of before the variable is stored)
    tour.when(combine.combine, sets="of_cg", show=["names", "of_cg"],
              say="The first file, {p.name}: of_cg gives every CG's label in it, as a number into names, -1 "
                  "for none. Labels are written <file's name>:<label>. The first file's labels are where every CG "
                  "starts.")
    tour.when(combine.combine, sets="of_cg", show=["labels", "current", "names", "of_cg"],
              say="The second file, {p.name}, joins by rule {p.rule}: a CG still without a label (-1 in current) "
                  "takes this file's label; every other CG keeps its own. So CGs 2-3, labelled RG by ziffra, will stay "
                  "RG although stage calls them early; CGs 4-5 and 8-9, which ziffra left unlabelled, will become "
                  "stage:early and stage:late. A later file only fills gaps: the files are a priority order.")
    tour.when(combine.combine, sets="of_cg", show=["labels", "current", "names", "of_cg"],
              say="current now holds the result of rule first: ziffra's labels where it had one, stage's in the gaps, "
                  "and none (-1) for CGs 10-11. The third file, {p.name}, joins by rule {p.rule}: every CG gets the "
                  "pair of its label so far and this file's, 'a & b'. A CG labelled on one side only gets none for "
                  "the other ('none & marks:K27me3'); only a CG labelled on neither side would stay none.")
    tour.when(combine.combine, returns=True, show=["returned"],
              say="The labels are the pairs that occur, so the result is still one label per CG: a partition of the "
                  "genome's CGs, as a tree source must be. The builder writes it as regions.bed (runs of adjacent "
                  "CGs with one label), labels.tsv (each label's CGs and share) and summary.txt. regions.bed is what a [tree.sources.NAME] file "
                  "points at.")

    labels, codes = combine.combine(CGS, files)
    assert show_labels(labels, codes) == " | ".join(
        ["ziffra:RG & marks:K27ac"] * 4 + ["stage:early & marks:K27ac"] * 2 + ["ziffra:IPC & marks:K27me3"] * 2
        + ["stage:late & marks:K27me3"] * 2 + ["none & marks:K27me3"] * 2)
