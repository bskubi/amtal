"""Tests of the cluster builder (regions/cluster.py) on synthetic peak sets with known overlap patterns."""
import dataclasses

import numpy as np
import polars as pl
import pytest

from template_mc.io import bed as bedfile
from template_mc.io.reference import labels_of_cgs, read_intervals
from template_mc.regions import cluster as C

# five overlap patterns, each over its own regions (200 bp, 1 kb apart): (sets, number of regions)
PATTERNS = [(("A",), 40), (("B",), 30), (("A", "B"), 20), (("D",), 60), (("A", "B", "C", "D"), 10)]


def _write(tmp_path, folder: bool = False) -> dict:
    """Peak files A-D on chr1 and chr2 (CGs every 10 bp), each region carrying one pattern; returns where each
    pattern's regions start."""
    cgs = {"chr1": np.arange(5, 400_000, 10, dtype=np.int64), "chr2": np.arange(5, 400_000, 10, dtype=np.int64)}
    # (the ignore: numpy's stubs read the **kwargs of savez as its allow_pickle)
    np.savez(tmp_path / "ref.npz", **cgs)  # pyright: ignore[reportArgumentType]
    peaks = {k: [] for k in "ABCD"}
    starts, pos = {}, 1000
    for sets, n in PATTERNS:
        starts[sets] = []
        for i in range(n):
            chrom = "chr1" if i % 2 == 0 else "chr2"
            for k in sets:
                peaks[k].append(f"{chrom}\t{pos}\t{pos + 200}\tpeak\t0\t.")      # narrowPeak-like extra fields
            starts[sets].append((chrom, pos))
            pos += 1000
    where = tmp_path / "peaks" if folder else tmp_path
    where.mkdir(exist_ok=True)
    for k, lines in peaks.items():
        (where / f"{k}.narrowPeak").write_text("\n".join(lines) + "\n")
    return starts


def _settings(tmp_path, body: str) -> C.Settings:
    path = tmp_path / "cluster.toml"
    path.write_text(f'reference = "ref.npz"\nout = "out"\nclusters = 5\nseed = 0\n{body}')
    return C.load(path)


def test_each_overlap_pattern_is_one_cluster(tmp_path) -> None:
    """With as many clusters as patterns, the tiles of one pattern share a label and different patterns differ;
    labels are ordered by CGs; the output is a partition the tree reads back, labelling the peaks' CGs only."""
    starts = _write(tmp_path)
    s = _settings(tmp_path, 'files = ["A.narrowPeak", "B.narrowPeak", "C.narrowPeak", "D.narrowPeak"]\n')
    out = C.build(s, say=lambda x: None)
    tiles = out["regions"]
    assert tiles.height == sum(n for _, n in PATTERNS)
    label_at = {(c, st): lab for c, st, lab in tiles.select("chrom", "start", "label").iter_rows()}
    per_pattern = {sets: {label_at[x] for x in xs} for sets, xs in starts.items()}
    assert all(len(v) == 1 for v in per_pattern.values())
    assert len({next(iter(v)) for v in per_pattern.values()}) == len(PATTERNS)
    assert per_pattern[("D",)] == {"c1"} and per_pattern[("A",)] == {"c2"}          # most CGs first
    table = out["clusters"]
    assert table["cgs"].to_list() == sorted(table["cgs"].to_list(), reverse=True)
    both = table.filter(pl.col("cluster") == next(iter(per_pattern[("A", "B")])))
    assert both["leading_sets"][0].startswith(("A 1.00", "B 1.00")) and both["sets_per_tile"][0] == 2
    # the tree reads it: no overlaps, every labelled CG inside a peak
    regions = read_intervals(s.out / "regions.bed")
    cgs = {c: v for c, v in np.load(tmp_path / "ref.npz").items()}
    names, codes = labels_of_cgs(cgs, regions)
    assert sum(int((v >= 0).sum()) for v in codes.values()) == tiles["cgs"].sum() == 160 * 20
    assert (s.out / "summary.txt").exists() and (s.out / "settings.toml").exists()
    assert bedfile.read_comments(s.out / "regions.bed")[0].startswith("made by: template-mc-regions cluster")


def test_folder_labelled_files_and_bins(tmp_path) -> None:
    """A folder of peak files gives the same clusters; a labelled file's labels are sets of their own; bins tile
    the peaks at tile_bp."""
    _write(tmp_path, folder=True)
    a = C.build(_settings(tmp_path, 'folder = "peaks"\n'), say=lambda x: None)["regions"]
    # the same four sets as one labelled BED file
    lines = []
    for k in "ABCD":
        for line in (tmp_path / "peaks" / f"{k}.narrowPeak").read_text().splitlines():
            c, st, en, *_ = line.split("\t")
            lines.append(f"{c}\t{st}\t{en}\t{k}")
    (tmp_path / "sets.bed").write_text("\n".join(lines) + "\n")
    s = _settings(tmp_path, 'labelled_files = ["sets.bed"]\n')
    assert list(C.peak_sets(s)) == ["sets:A", "sets:B", "sets:C", "sets:D"]
    b = C.build(s, say=lambda x: None)["regions"]
    assert a["label"].to_list() == b["label"].to_list()
    s = _settings(tmp_path, 'labelled_files = ["sets.bed"]\ntiles = "bins"\ntile_bp = 100\n'.replace("out", "out2"))
    bins = C.build(s, say=lambda x: None)["regions"]
    assert bins.height == 2 * a.height and ((bins["end"] - bins["start"]) == 100).all()


def test_overlap_bp_matches_counting_each_bp() -> None:
    """A tile's bp shared with the (merged) peaks, against a bp-by-bp count."""
    rng = np.random.default_rng(0)
    starts = np.sort(rng.integers(0, 5000, 60))
    peaks = pl.DataFrame({"chrom": "chr1", "start": starts, "end": starts + rng.integers(1, 300, 60)})
    t0 = np.sort(rng.integers(0, 5200, 40))
    tiles = pl.DataFrame({"chrom": "chr1", "start": t0, "end": t0 + rng.integers(1, 400, 40)})
    covered = np.zeros(6000, bool)
    for s, e in peaks.select("start", "end").iter_rows():
        covered[s:e] = True
    expect = [int(covered[s:e].sum()) for s, e in tiles.select("start", "end").iter_rows()]
    assert C.overlap_bp(tiles, peaks).tolist() == expect


def test_min_overlap_and_too_few_patterns(tmp_path) -> None:
    """Asking for more clusters than overlap patterns stops with a message, as does a min_overlap_bp no tile
    reaches; one peak set is refused."""
    _write(tmp_path)
    s = _settings(tmp_path, 'files = ["A.narrowPeak", "B.narrowPeak", "C.narrowPeak", "D.narrowPeak"]\n')
    with pytest.raises(AssertionError, match="only 5 distinct overlap patterns for 6 clusters"):
        C.build(dataclasses.replace(s, clusters=6), say=lambda x: None)
    # every tile is a 200 bp peak: with min_overlap_bp 201 no tile overlaps any set
    with pytest.raises(AssertionError, match="only 0 distinct"):
        C.build(dataclasses.replace(s, min_overlap_bp=201), say=lambda x: None)
    with pytest.raises(AssertionError, match="at least 2"):
        C.peak_sets(_settings(tmp_path, 'files = ["A.narrowPeak"]\n'))
