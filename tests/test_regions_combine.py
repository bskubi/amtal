"""Tests of the combine builder (regions/combine.py): several labelled BED files joined into the one file a tree
source reads."""
import numpy as np
import pytest

from template_mc.io import bed
from template_mc.method import tree as T
from template_mc.regions import combine as C
from template_mc.io.reference import read_intervals


def _files(tmp_path) -> dict:
    cgs = {"chr1": np.array([10, 20, 30, 40, 50], np.int64)}
    # (the ignore: numpy's stubs read the **kwargs of savez as its allow_pickle)
    np.savez(tmp_path / "ref.npz", **cgs)  # pyright: ignore[reportArgumentType]
    (tmp_path / "a.bed").write_text("chr1\t5\t25\tA\n")
    (tmp_path / "b.bed").write_text("chr1\t15\t45\tB\n")
    return cgs


def test_first_and_combine(tmp_path) -> None:
    """first: a later file fills only CGs with no label yet; combine: the pair of labels, "none" on the side that
    has no label, and none only where neither file labels the CG."""
    cgs = _files(tmp_path)
    first = (C.Partition(tmp_path / "a.bed", "a"), C.Partition(tmp_path / "b.bed", "b", "first"))
    labels, codes = C.combine(cgs, first)
    assert [labels[c] if c >= 0 else "none" for c in codes] == ["a:A", "a:A", "b:B", "b:B", "none"]
    both = (C.Partition(tmp_path / "a.bed", "a"), C.Partition(tmp_path / "b.bed", "b", "combine"))
    labels, codes = C.combine(cgs, both)
    assert [labels[c] if c >= 0 else "none" for c in codes] == ["a:A & none", "a:A & b:B", "none & b:B",
                                                                 "none & b:B", "none"]


def test_built_file_gives_a_source_the_combined_labels(tmp_path) -> None:
    """The builder's regions.bed, read by a tree source, gives every CG its combined label again (prefixed by the
    source's name); labels.tsv counts them; old rule names stop with the new ones."""
    cgs = _files(tmp_path)
    (tmp_path / "combine.toml").write_text('reference = "ref.npz"\nout = "out"\npartitions = '
                                           '[{file = "a.bed"}, {file = "b.bed", rule = "combine"}]\n')
    s = C.load(tmp_path / "combine.toml")
    out = C.build(s, say=lambda x: None)
    labels, codes = T.source_labels(cgs, "cell", read_intervals(s.out / "regions.bed"))
    assert [labels[c] if c >= 0 else "none" for c in codes] == ["cell:a:A & none", "cell:a:A & b:B",
                                                                 "cell:none & b:B", "cell:none & b:B", "none"]
    assert dict(out["labels"].select("label", "cgs").iter_rows()) == {"none & b:B": 2, "a:A & none": 1,
                                                                      "a:A & b:B": 1}
    assert bed.read_comments(s.out / "regions.bed")[0].startswith("made by: template-mc-regions combine")
    (tmp_path / "old.toml").write_text('reference = "ref.npz"\nout = "out"\npartitions = '
                                       '[{file = "a.bed"}, {file = "b.bed", rule = "union"}]\n')
    with pytest.raises(AssertionError, match="use 'first'"):
        C.load(tmp_path / "old.toml")
