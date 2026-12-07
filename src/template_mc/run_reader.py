"""A finished run, as the tools that work on one read it (attribute.py, deviations.py, half_cells.py).

    run = run_reader.load(settings, ("calls", "model", "coefficients"), "attribute", log)

load plans the run's stages from the settings (pipeline.plan) and stops unless the named stages are in the store.
The run then gives, each read when first used:
  cells          the cells table as cells.read gives it (rows in table order; every per-cell array below follows it)
  calls          the calls cache, read as the model's bins (cache.Calls, on the run's part of the genome)
  models         per fold, the model cells are scored on (templates.Model): models[1 - fold[i]] is cell i's
  fold           each cell's fold
  coefficients   each cell's coefficients (NaN when it has none), levels its level c, scored whether it has them
  agreement      the kept templates' fold agreement
  cache_windows  the calls cache's windows (windows.WindowBins: each reference CG's window, ...)
  bins           the model's bins and the reference CGs in them (ModelBins), for matching BED regions to bins

Regions and bins. A model bin belongs to a region when at least one of the bin's reference CGs lies in the region
(start <= CG position < end, BED coordinates). A bin (spanning less than [windows] bp, or less than [method] bin_bp
when that is set) can therefore belong to several regions, and its calls at CGs just outside a region are counted
with it. Regions on chromosomes the run does not use, or in the half of a genome partition the run does not see,
hold no bins.
"""
import functools
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl
from numpy.typing import NDArray

from template_mc.method import cache

from template_mc import pipeline

from template_mc.method import templates

from template_mc.method import windows
from template_mc.util.numerics import ranges
from template_mc.io.reference import PerCG
from template_mc.io.settings import Settings


class ModelBins(NamedTuple):
    """The model's bins of a run and the reference CGs in them."""
    chromosomes: list[str]          # the chromosomes, in the calls cache's order
    chrom: NDArray[np.int64]        # each bin's chromosome, as its index in chromosomes
    start: NDArray[np.int64]        # each bin's start
    cg_position: PerCG              # {chromosome: its reference CGs' positions, increasing}
    cg_bin: NDArray[np.int64]       # each reference CG's bin (CGs numbered along cg_position's chromosomes), -1: none

    def region_cgs(self, intervals: pl.DataFrame) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """(region, CG) pairs: every reference CG lying in each region (row of intervals: chrom, start, end), CGs
        numbered as in cg_bin; sorted by region."""
        chrom = intervals["chrom"].cast(pl.String).to_numpy()
        start, end = intervals["start"].to_numpy(), intervals["end"].to_numpy()
        regions, cgs = [], []
        first = 0                                       # the number of the chromosome's first CG
        for c, pos in self.cg_position.items():
            on = np.flatnonzero(chrom == c)
            lo, hi = np.searchsorted(pos, start[on], "left"), np.searchsorted(pos, end[on], "left")
            regions.append(np.repeat(on, hi - lo))
            cgs.append(first + ranges(lo, hi - lo))
            first += len(pos)
        region, cg = np.concatenate([np.zeros(0, np.int64), *regions]), np.concatenate([np.zeros(0, np.int64), *cgs])
        order = np.argsort(region, kind="stable")
        return region[order], cg[order]

    def region_bins(self, intervals: pl.DataFrame) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """(region, bin) pairs, each once, sorted: the bins belonging to each region (module docstring)."""
        region, cg = self.region_cgs(intervals)
        bin_ = self.cg_bin[cg]
        pairs = np.unique(np.stack([region[bin_ >= 0], bin_[bin_ >= 0]], 1).reshape(-1, 2), axis=0)
        return pairs[:, 0], pairs[:, 1]


class FinishedRun:
    """A finished run's stages and what the tools read from them (module docstring)."""

    def __init__(self, s: Settings, log=print):
        self.s = s
        self.ctx = pipeline.Context(s, log=log)
        self.cells = self.ctx.cells
        self.nodes = pipeline.plan(s, self.cells)

    def folder(self, stage: str) -> Path:
        return self.ctx.store.folder(self.nodes[stage].key)

    @functools.cached_property
    def calls(self) -> cache.Calls:
        folder = self.folder("calls")
        return pipeline.model_calls(self.s, folder)

    @functools.cached_property
    def models(self) -> list[templates.Model]:
        return templates.load_models(self.folder("model"), self.s.method.ridge)

    @functools.cached_property
    def fold(self) -> NDArray[np.int64]:
        return np.load(self.folder("profiles") / "folds.npy")

    @functools.cached_property
    def coefficients(self) -> NDArray[np.float32]:
        return np.load(self.folder("coefficients") / "coefficients.npy")

    @functools.cached_property
    def levels(self) -> NDArray[np.float64]:
        return np.load(self.folder("coefficients") / "levels.npy")

    @functools.cached_property
    def scored(self) -> NDArray[np.bool_]:
        return np.load(self.folder("coefficients") / "status.npy") == pipeline.SCORED

    @functools.cached_property
    def agreement(self) -> NDArray[np.float64]:
        md = self.folder("model")
        return np.load(md / "agreement_all.npy")[np.load(md / "kept.npy")]

    @functools.cached_property
    def cache_windows(self) -> windows.WindowBins:
        return pipeline.cache_windows(self.s, self.ctx.cgs, self.folder("breaks"))

    @functools.cached_property
    def bins(self) -> ModelBins:
        cg_window = np.concatenate([self.cache_windows.of_cg[c] for c in self.ctx.cgs])
        return ModelBins(self.calls.chromosomes, np.asarray(self.calls.bin_chrom), np.asarray(self.calls.bin_start),
                         self.ctx.cgs, self.calls.model_bin[cg_window])


def load(s: Settings, needs: tuple[str, ...], tool: str, log=print) -> FinishedRun:
    """The run of the settings, after checking that the stages `needs` are finished (`tool` names the caller in the
    message)."""
    run = FinishedRun(s, log)
    for stage in needs:
        assert run.ctx.store.done(run.nodes[stage].key), f"{tool}: stage {stage} of run {s.run.name} is not finished"
    return run
