"""A finished run, as the tools that work on one read it (attribute.py, deviations.py, half_cells.py).

    run = run_reader.load(settings, ("calls", "model", "coefficients"), "attribute", log)

load plans the run's stages from the settings (pipeline.plan) and stops unless the named stages are in the store.
The run then gives, each read when first used (from the stages' Records: stages.py):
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

from template_mc.calls import cache

from template_mc import pipeline, stages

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
    def model(self) -> stages.Templates:
        return stages.Templates.open(self.folder("model"))

    @functools.cached_property
    def scores(self) -> stages.Coefficients:
        return stages.Coefficients.open(self.folder("coefficients"))

    @functools.cached_property
    def embedding(self) -> stages.Embedding:
        return stages.Embedding.open(self.folder("embedding"))

    @functools.cached_property
    def clusters(self) -> NDArray[np.str_]:
        return np.asarray(stages.Clusters.open(self.folder("clusters")).clusters).astype(str)

    @functools.cached_property
    def calls(self) -> cache.Calls:
        return stages.CallsCache.open(self.folder("calls")).bins(self.s.run.partition, self.s.run.half,
                                                                 self.s.method.bin_bp)

    @functools.cached_property
    def models(self) -> list[templates.Model]:
        return self.model.models(self.s.method.ridge)

    @functools.cached_property
    def fold(self) -> NDArray[np.int64]:
        return np.asarray(stages.Profiles.open(self.folder("profiles")).folds)

    @functools.cached_property
    def coefficients(self) -> NDArray[np.float32]:
        return np.asarray(self.scores.coefficients)

    @functools.cached_property
    def levels(self) -> NDArray[np.float64]:
        return np.asarray(self.scores.levels)

    @functools.cached_property
    def scored(self) -> NDArray[np.bool_]:
        return np.asarray(self.scores.scored)

    @functools.cached_property
    def agreement(self) -> NDArray[np.float64]:
        return np.asarray(self.model.agreement)

    @functools.cached_property
    def cache_windows(self) -> windows.WindowBins:
        return stages.Breaks.open(self.folder("breaks")).windows(self.ctx.cgs, self.s.windows.bp)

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
