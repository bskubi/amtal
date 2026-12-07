"""Tests of BED reading by the specification and of provenance in written BED files (bed.py)."""
import gzip
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from template_mc.io import bed
from template_mc.io.reference import read_intervals

SPEC = """browser position chr1:1-1000
track name=test description="a test" visibility=2
# made by: someone
#no space after the hash

chr1\t0\t100\tP1\t0\t+
chr1\t100\t250\tlabel with spaces # and a hash
# a comment between data lines
chr2\t5\t5\t"quoted"
"""


@pytest.fixture(params=["line by line", "polars"])
def reader(request, monkeypatch) -> str:
    """Every reading test twice: as small files are read (line by line), and with every file counted as large, so
    that polars reads it when it can (bed._read_fast) and hands it back to the line-by-line reader when it cannot."""
    if request.param == "polars":
        monkeypatch.setattr(bed, "FAST_BYTES", 0)
    return request.param


def test_reads_by_the_spec(tmp_path, reader) -> None:
    for name, write in (("a.bed", Path.write_text), ("a.bed.gz", None)):
        path = tmp_path / name
        if write:
            write(path, SPEC)
        else:
            with gzip.open(path, "wt") as f:
                f.write(SPEC)
        b = bed.read(path)
        assert b.intervals.rows() == [("chr1", 0, 100, "P1"), ("chr1", 100, 250, "label with spaces # and a hash"),
                                      ("chr2", 5, 5, '"quoted"')]
        assert b.comments == ["made by: someone", "no space after the hash", "a comment between data lines"]
    assert read_intervals(tmp_path / "a.bed").height == 3              # the tree's reader skips the same lines


@pytest.mark.parametrize("line, message", [
    ("chr1 0 100 P1", "separated by tabs"),
    ("chr1\t0\t100", "needs 4 fields"),
    ("chr1\tzero\t100\tP1", "must be integers"),
    ("chr1\t-1\t100\tP1", "0 <= start <= end"),
    ("chr1\t200\t100\tP1", "0 <= start <= end"),
    ("chr1\t0\t100\t", "empty label"),                  # a stray tab at the end of a 3-field line
    ("chr1\t0\t100\t  \t0\t+", "empty label"),
])
def test_rejects_bad_lines(tmp_path, line, message, reader) -> None:
    (tmp_path / "bad.bed").write_text(f"track name=x\n{line}\n")
    with pytest.raises(ValueError, match=message):
        bed.read(tmp_path / "bad.bed")


def test_write_and_provenance_chain(tmp_path) -> None:
    """genes-like output -> relabel-like -> filter-like: the last file holds the whole history."""
    np.savez(tmp_path / "ref.npz", chr1=np.arange(0, 100, 10))
    first = bed.provenance("step one", inputs={"reference": tmp_path / "ref.npz"}, extra=["labels: genes"])
    runs = bed.cg_runs(np.array(["chr1"] * 4, dtype=object), np.array([0, 10, 20, 30]), np.array([0, 0, -1, 1]),
                       ["gA", "gB"])
    assert runs.rows() == [("chr1", 0, 12, "gA"), ("chr1", 30, 32, "gB")]
    bed.write(tmp_path / "one.bed", runs, first)
    bed.write(tmp_path / "two.bed", runs, bed.provenance("step two", inputs={"bed": tmp_path / "one.bed"}))
    bed.write(tmp_path / "three.bed", runs, bed.provenance("step three", inputs={"bed": tmp_path / "two.bed"}))
    b = bed.read(tmp_path / "three.bed")
    assert b.intervals.rows() == runs.rows()
    made = [c for c in b.comments if "made by:" in c]
    assert made == ["made by: step three (template-mC 0.1.0)",
                    "input bed > made by: step two (template-mC 0.1.0)",
                    "input bed > input bed > made by: step one (template-mC 0.1.0)"]
    assert any(c.startswith("input bed > input bed > input reference: ") and "(sha1 " in c for c in b.comments)
    assert "input bed > input bed > labels: genes" in b.comments
    assert all(line.startswith("# ") for line in (tmp_path / "three.bed").read_text().splitlines()[:len(b.comments)])


def test_write_gzipped(tmp_path) -> None:
    """A path ending in .gz is written gzipped, so bed.read (which picks gzip by the suffix) reads it back."""
    runs = bed.cg_runs(np.array(["chr1"] * 3, dtype=object), np.array([0, 10, 20]), np.array([0, 0, 1]), ["a", "b"])
    bed.write(tmp_path / "p.bed.gz", runs, ["made by: a test"])
    with gzip.open(tmp_path / "p.bed.gz", "rt") as f:
        assert f.readline() == "# made by: a test\n"
    b = bed.read(tmp_path / "p.bed.gz")
    assert b.intervals.rows() == runs.rows() and b.comments == ["made by: a test"]


def test_merge() -> None:
    """Overlapping or touching intervals merge within a group and a chromosome, never across them."""
    iv = pl.DataFrame({"chrom": ["chr1", "chr1", "chr1", "chr1", "chr2"], "start": [0, 50, 100, 30, 0],
                       "end": [60, 100, 120, 40, 10], "label": ["a", "a", "a", "b", "a"]})
    assert bed.merge(iv, ["label"]).rows() == [("a", "chr1", 0, 120), ("a", "chr2", 0, 10), ("b", "chr1", 30, 40)]
    assert bed.merge(iv, []).rows() == [("chr1", 0, 120), ("chr2", 0, 10)]


def test_merge_nested_intervals() -> None:
    """Intervals nested in an earlier one merge into it: [10, 20) and [30, 40) lie inside [0, 100). The interval just
    before [30, 40) ends at 20, so only the largest end so far (100) shows that [30, 40) is covered; [100, 110)
    touches it and joins too, and [111, 120) does not."""
    iv = pl.DataFrame({"chrom": ["chr1"] * 5, "start": [0, 10, 30, 100, 111], "end": [100, 20, 40, 110, 120]})
    assert bed.merge(iv, []).rows() == [("chr1", 0, 110), ("chr1", 111, 120)]


def test_track_line_between_data_lines(tmp_path, reader) -> None:
    (tmp_path / "a.bed").write_text("chr1\t0\t10\tx\ntrack name=second\nbrowser hide all\nchr1\t20\t30\ty\n")
    assert bed.read(tmp_path / "a.bed").intervals.rows() == [("chr1", 0, 10, "x"), ("chr1", 20, 30, "y")]


CLEAN = """# made by: someone
track name=peaks

chr1\t0\t100\tP1\t0\t+\t1\t2
chr1\t100\t250\tP2\r
\r
chr2\t5\t5\tlabel with spaces
"""


def test_polars_reads_a_clean_file_as_the_line_by_line_reader(tmp_path, monkeypatch) -> None:
    """A file polars can read (header lines, empty lines, extra fields, Windows line ends; plain and gzipped) gives
    the same table and comments both ways, and polars does read it; so does read_ranges (3 fields)."""
    for name in ("a.bed", "a.bed.gz"):
        path = tmp_path / name
        with (gzip.open(path, "wt", newline="") if name.endswith(".gz") else open(path, "w", newline="")) as f:
            f.write(CLEAN)
        slow = bed.read(path)
        assert bed._read_fast(path, 4) is not None
        monkeypatch.setattr(bed, "FAST_BYTES", 0)
        fast = bed.read(path)
        assert fast.intervals.equals(slow.intervals) and fast.comments == slow.comments == ["made by: someone"]
        assert fast.intervals.rows()[1] == ("chr1", 100, 250, "P2")
        assert bed.read_ranges(path).equals(slow.intervals.drop("label"))
        monkeypatch.undo()


def test_file_names() -> None:
    """A region file's name drops .gz, then .bed; two files with the same name stop."""
    assert bed.file_name("a/markers.bed.gz") == "markers" and bed.file_name("markers.bed") == "markers"
    assert bed.file_name("x.tsv") == "x.tsv"
    assert list(bed.file_names(["a/m.bed", "b/n.bed.gz"], "test")) == ["m", "n"]
    with pytest.raises(AssertionError, match="have the same name 'markers'"):
        bed.file_names(["a/markers.bed", "b/markers.bed.gz"], "test")


def test_write_selects_columns_by_name(tmp_path) -> None:
    """bed.write writes chrom, start, end, label whatever the table's column order."""
    iv = pl.DataFrame({"label": ["x"], "chrom": ["chr1"], "start": [0], "end": [10]})
    bed.write(tmp_path / "a.bed", iv, [])
    assert (tmp_path / "a.bed").read_text() == "chr1\t0\t10\tx\n"


def test_browser_short_strips_prefixes_where_labels_begin() -> None:
    """A partition's prefix "<name>:" is removed at the start of a label and after a space or "(", not inside a
    word."""
    from template_mc.io.browser import short
    assert short("e:a & ccre:dELS", ["e", "ccre"]) == "a&dELS"
    assert short("other (e:a, e:b)", ["e"]) == "other(a,b)"
    assert short("blocks:chr1:0Mb", ["blocks"]) == "chr1:0Mb"
    assert short("x_state:E7", ["state", "e"]) == "x_state:E7"
