"""A tour of reading a cell's calls (method/amethyst.py, method/cache.py, stage calls): an h5 table's rows matched to
the reference CGs on either strand, turned into one binary call per CG, and counted per window. Start it with
TestLens's "Start tour"; under plain pytest it checks that every step still happens (it is skipped if the
testlens_tour package is not installed)."""
import h5py
import numpy as np
import pytest

from template_mc.method import amethyst, cache

tour_package = pytest.importorskip("testlens_tour")
chart = tour_package.chart

FLOW = """
flowchart LR
  h5[the cell's h5 table: chr, pos, c, t] --> match[rows matched to reference CGs]
  match --> calls[one binary call per CG] --> check[rows on a reference CG: the reference check]
  calls --> windows[calls counted per window: the calls cache]
"""

REFERENCE = {"chr1": np.array([10, 20, 30, 40, 50])}     # the reference CGs' positions (0-based, the C of + strand)

ROWS = [                                                 # chr, pos, c (methylated reads), t (unmethylated reads)
    ("chr1", 10, 2, 0),     # + strand C of the CG at 10
    ("chr1", 11, 1, 0),     # - strand C of the same CG (one base later): together, methylated
    ("chr1", 20, 1, 1),     # the CG at 20, one read each way: the reads disagree
    ("chr1", 31, 0, 3),     # - strand C of the CG at 30: unmethylated
    ("chr1", 45, 1, 0),     # no CG here (a SNP in the cell's genome, or another genome build)
    ("chr1", 50, 0, 0),     # the CG at 50 with no reads
    ("chrM", 5, 4, 0),      # a chromosome the run does not use
]


def write_cell(path) -> None:
    """One cell's table as amethyst writes it: /CG/<cell>/1 with columns chr, pos, c, t."""
    table = np.array([(c.encode(), p, m, u) for c, p, m, u in ROWS],
                     dtype=[("chr", "S5"), ("pos", "i8"), ("c", "i4"), ("t", "i4")])
    with h5py.File(path, "w") as h5:
        h5["CG/cell1/1"] = table


@pytest.mark.example
def test_tour_of_reading_a_cell(tour, tmp_path):
    write_cell(tmp_path / "well.h5")

    tour.intro("Every run starts from the cells' h5 files. Each cell has a table of rows: chromosome, position, "
               "methylated reads c and unmethylated reads t. The rows carry no strand. Here one made-up cell has 7 "
               "rows, against a reference of 5 CGs on chr1 at positions 10, 20, 30, 40 and 50. Each row shows one "
               "case the reader handles.")
    tour.diagram("flow", FLOW)
    tour.when(amethyst.cell_calls, sets="t", at="flow:h5", show=["chrom", "pos", "c", "t"],
              say="The table is read by column name. Positions count from 0 (base = {base}); with [data] "
                  "position_base = 1 they would be shifted down by 1 first.")
    tour.when(amethyst.cell_calls, sets="ok", at="flow:match", show=["at", "i", "ok"],
              say="For the rows on {name}: i is the last reference CG at or before each row, and a row is on it if it "
                  "sits at the CG's C (the + strand) or one base later (the C of the - strand, read on the other "
                  "strand). The row at 45 is on no CG: it is not a call. Rows on chromosomes the reference lacks "
                  "(chrM) are not looked at.")
    tour.when(amethyst.binary, returns=True, at="flow:calls", show=["returned"],
              say="A CG's rows on both strands are pooled into one binary call: methylated (1) if every read is, "
                  "unmethylated (0) if none is. The CG at 20 has one read each way, so it is dropped; the CG at 50 "
                  "has no reads. The calls are the CGs numbered 0 and 2 (positions 10 and 30).")
    tour.when(amethyst.cell_calls, returns=True, at="flow:check", show=["returned"],
              say="The cell's calls, and its rows: {returned.rows} on the chromosomes used, {returned.matched} of "
                  "them on a reference CG.")
    tour.when(amethyst.cell_calls, returns=True, at="flow:check", show=["returned"],
              say="The same table read as if its positions counted from 1 (base = 1, a wrong [data] position_base): "
                  "only {returned.matched} of {returned.rows} rows land on a reference CG. Here the calls even come "
                  "out the same, since a row one base off still often sits on a CG or the base after it; only the "
                  "share gives the mistake away. The calls stage adds up "
                  "this share over every cell and stops if it is below [data] min_reference_match (0.9): the usual "
                  "signs of a wrong reference genome or a wrong position base.")
    tour.when(cache._cell, returns=True, at="flow:windows", show=["returned"],
              say="The calls cache counts each cell's calls per adaptive window (test_tour_windows.py), here two "
                  "windows: CGs 10 and 20, then CGs 30, 40 and 50. The cell has 1 call (methylated) in window 0 and 1 "
                  "(unmethylated) in window 1. These counts, read once from the h5 files, are all the later stages "
                  "use.")

    with h5py.File(tmp_path / "well.h5") as h5:
        calls = amethyst.cell_calls(h5, "CG/cell1/1", REFERENCE)
        wrong_base = amethyst.cell_calls(h5, "CG/cell1/1", REFERENCE, base=1)
    assert calls.cg.tolist() == [0, 2] and calls.m.tolist() == [1, 0]
    assert (calls.rows, calls.matched) == (6, 5)
    assert wrong_base.matched < calls.matched
    assert wrong_base.cg.tolist() == calls.cg.tolist()          # as the tour says: the calls alone would not show it
    window_of = {"chr1": np.array([0, 0, 1, 1, 1])}
    windows, m, n, rows, matched = cache._cell((window_of, ["chr1"], np.uint8), 0, calls)
    assert windows.tolist() == [0, 1] and m.tolist() == [1, 0] and n.tolist() == [1, 1]
