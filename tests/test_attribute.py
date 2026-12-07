"""Tests of attribution and the sensitivity benchmark (attribute.py) on the fake atlas."""
import gzip

import numpy as np
import polars as pl
import pytest

from template_mc.judge import attribute

from template_mc import pipeline
from template_mc.io.settings import load
from test_benchmark import benchmark_settings
import fake


def region_beds(folder) -> tuple:
    """The fake's 10 kb regions: informative (lineage: r % 3 == 0; subtype: r % 6 == 1) and uninformative (the rest).
    The informative file is gzipped (informative.bed.gz): its name is still "informative"."""
    should, shouldnt = [], []
    for c in fake.CHROMS:
        for r in range(fake.LENGTH // 10_000):
            row = f"{c}\t{r * 10_000}\t{(r + 1) * 10_000}\tr{r}\n"
            (should if r % 3 == 0 or r % 6 == 1 else shouldnt).append(row)
    with gzip.open(folder / "informative.bed.gz", "wt") as f:
        f.write("".join(should))
    (folder / "flat.bed").write_text("".join(shouldnt))
    return folder / "informative.bed.gz", folder / "flat.bed"


def test_attribution_is_exact_and_finds_the_informative_regions(tmp_path) -> None:
    s = benchmark_settings(tmp_path)
    ctx = pipeline.Context(s, log=lambda _: None)
    pipeline.run(ctx)
    res = attribute.decompose(s, ["chromosomes"], log=lambda _: None)
    assert res["z_error"] < 1e-4                                   # chunks sum to the coefficients
    assert (res["x_error"] <= 1e-3).all()                          # and to the coordinates (no cell clipped here)
    ds = res["dataset"]
    assert abs(ds["observed_share"].sum() - 1) < 1e-6 and abs(ds["expected_share"].sum() - 1) < 1e-6
    cells = pl.read_parquet(res["folder"] / "cells.parquet")
    shares = cells.select(res["names"]).to_numpy()
    assert np.allclose(shares.sum(1), 1, atol=1e-4)
    # sensitivity (neighbour metrics, region relation): the regions that tell cells apart recover the neighbours;
    # the flat ones place cells no better than random. The gzipped file's metrics exist under its name "informative"
    from template_mc.judge import benchmark
    good, flat = region_beds(tmp_path)
    s.path.write_text(s.path.read_text() + f'regions_should = ["{good.name}"]\nregions_shouldnt = ["{flat.name}"]\n')
    t = benchmark.judge(load(s.path), log=lambda _: None)
    v = {m: x for m, x in t.select("metric", "value").iter_rows()}
    assert v["should informative: neighbour recovery ratio, all pool cells"] > 3
    assert 0.5 < v["shouldnt flat: neighbour recovery ratio, all pool cells"] < 2
    assert v["should informative: neighbour recovery ratio, within unit"] > \
        v["shouldnt flat: neighbour recovery ratio, within unit"]


def test_chunks_of_bins_by_cg_overlap_first_listed_wins(tmp_path) -> None:
    """A bin goes to the chunk of the first listed region holding one of its CGs (not the region holding its start);
    bins in no region are "other"; tiles go by the bin's start."""
    from test_deviations import small_bins
    bins = small_bins()                    # chr1 bins 0 (CGs 10, 20), 1 (60), 2 (150, 160), 3 (300); chr2 bin 4 (5)
    (tmp_path / "a.bed").write_text("chr1\t15\t65\tx\n")                  # CG 20 (bin 0) and CG 60 (bin 1)
    (tmp_path / "b.bed").write_text("chr1\t0\t30\ty\nchr1\t155\t400\ty\n")   # bin 0 again (a wins), bins 2 and 3
    names, chunk = attribute.chunks_of_bins([str(tmp_path / "a.bed"), str(tmp_path / "b.bed")], "label", bins)
    assert names == ["x", "y", "other"] and chunk.tolist() == [0, 0, 1, 1, 2]
    # by file: a gzipped file is named without .bed.gz, as the benchmark names it
    with gzip.open(tmp_path / "b.bed.gz", "wt") as f:
        f.write((tmp_path / "b.bed").read_text())
    names, chunk = attribute.chunks_of_bins([str(tmp_path / "a.bed"), str(tmp_path / "b.bed.gz")], "file", bins)
    assert names == ["a", "b", "other"] and chunk.tolist() == [0, 0, 1, 1, 2]
    with pytest.raises(AssertionError, match="same name"):            # b.bed and b.bed.gz are both "b"
        attribute.chunks_of_bins([str(tmp_path / "b.bed"), str(tmp_path / "b.bed.gz")], "file", bins)
    names, chunk = attribute.chunks_of_bins(["100"], "label", bins)
    assert names == ["chr1:0Mb", "chr1:0.0001Mb", "chr1:0.0003Mb", "chr2:0Mb", "other"]
    assert chunk.tolist() == [0, 0, 1, 2, 3]
