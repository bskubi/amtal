"""Builder combine: several labelled BED files joined into one labelled partition of the genome's CGs, for one source
of the feature tree. A tree source reads exactly one file; this is where files are combined.

    template-mc-regions combine SETTINGS

Each reference CG takes the label of the interval holding it in each file (or none). The files are joined left to
right, each after the first by its rule:
  first    where the CG has no label yet, it takes this file's label; elsewhere it keeps its own. A later file only
           fills gaps, never subdivides: the files are a priority order, and each CG keeps the label of the first file
           that labels it
  combine  every CG gets the combination of its label so far and this file's: "a:RG & b:npc". A CG labelled on only
           one side gets "none" for the other ("a:RG & none"); only a CG labelled on neither side stays none
Labels are written <file's name>:<label>. Every file must be a partition itself: no overlapping intervals.

Settings (TOML; paths relative to the settings file):

    reference = "hg38_cgs.npz"       # the run's reference (FASTA or .npz)
    chromosomes = []                 # default: every chr<number> or <number> of the reference
    out = "celltype"                 # the output folder
    partitions = [{file = "ziffra.bed", name = "ziffra"},                    # name: default the file's name up to
                  {file = "stage_atac.bed", name = "stage", rule = "first"}]  # the first "."; rule: first (default)
                                                                              # or combine, ignored for the first file

Outputs (in out):
  regions.bed    every labelled CG as runs of adjacent reference CGs with one label, from the first CG's C to the last
                 CG's G (no overlaps: a tree source's file; reading it back gives every CG its label again)
  labels.tsv     per label: its CGs and their share of the reference's CGs, largest first
  summary.txt    the inputs, labels and CGs labelled (also printed)
  settings.toml  a copy of the settings
"""
import dataclasses
import shutil
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from template_mc.io import bed as bedfile
from template_mc.io.reference import PerCG, labels_of_cgs, load_cgs, read_intervals
from template_mc.io.settings import read_section

RULES = ("first", "combine")
NONE = -1


@dataclass(frozen=True)
class Partition:
    """One labelled BED file to combine. Not to be confused with a genome partition ([run] partition)."""
    file: Path
    name: str                          # its labels' prefix (default: the file's name up to the first ".")
    rule: str = "first"                # how it joins the files before it: first or combine (ignored for the first)


@dataclass(frozen=True)
class Settings:
    reference: Path
    out: Path
    partitions: tuple[Partition, ...]
    chromosomes: tuple[str, ...] | None = None
    path: Path | None = None           # the settings file (not a setting)


def load(path: Path) -> Settings:
    """The builder's settings file, read (settings.read_section) and checked."""
    path = Path(path)
    here = path.resolve().parent
    where = f"{path} partitions"

    def partition(item: Any) -> Partition:
        assert isinstance(item, dict) and "file" in item, f"{where}: each partition is a table with a file"
        item = {"name": Path(str(item["file"])).name.split(".")[0], **item}
        old = {"union": "first", "intersect": "combine"}.get(item.get("rule"))
        assert old is None, f"{where} rule = {item['rule']!r}: the rules are now named first and combine; use {old!r}"
        p = read_section(item, Partition, where, here)
        assert p.rule in RULES, f"{where} rule: first or combine"
        return p

    def partitions(value: Any) -> tuple[Partition, ...]:
        assert isinstance(value, list) and value, f"{where}: a list of one or more files"
        return tuple(partition(x) for x in value)
    s = read_section(tomllib.loads(path.read_text()), Settings, str(path), here, internal=("path",),
                     convert={"partitions": partitions})
    names = [p.name for p in s.partitions]
    assert len(set(names)) == len(names), f"{where}: two partitions with the same name"
    return dataclasses.replace(s, path=path, chromosomes=s.chromosomes or None)     # [] means the default


def combine(cgs: PerCG, partitions: tuple[Partition, ...]) -> tuple[list[str], NDArray[np.int64]]:
    """(labels, each CG's label code over the chromosomes of cgs concatenated, -1 for none): the files joined left to
    right by their rules (module docstring)."""
    labels: list[str] = []
    current = None
    for p in partitions:
        names, of_cg = labels_of_cgs(cgs, read_intervals(p.file))
        new = np.concatenate([of_cg[c] for c in cgs])
        named = [f"{p.name}:{x}" for x in names]
        if current is None:
            labels, current = named, new
        elif p.rule == "first":
            current = np.where(current == NONE, np.where(new == NONE, NONE, new + len(labels)), current)
            labels = labels + named
        else:                                               # combine: the pair of labels, none on either side
            pairs, current = np.unique(np.stack([current, new], 1), axis=0, return_inverse=True)
            current = current.reshape(-1)
            if (pairs[0] == NONE).all():                    # the pair (none, none) stays none
                current, pairs = current - 1, pairs[1:]
            labels = [f"{labels[a] if a != NONE else 'none'} & {named[b] if b != NONE else 'none'}"
                      for a, b in pairs]
    assert current is not None
    return labels, current


def build(s: Settings, say=print) -> dict:
    """Runs the builder (the module docstring's outputs); returns the labels table."""
    cgs = load_cgs(s.reference, s.chromosomes)
    n = sum(len(x) for x in cgs.values())
    labels, code = combine(cgs, s.partitions)
    chrom = np.concatenate([np.full(len(v), c, dtype=object) for c, v in cgs.items()])
    pos = np.concatenate(list(cgs.values()))
    runs = bedfile.cg_runs(chrom, pos, code, labels)
    counts = np.bincount(code[code >= 0], minlength=len(labels))
    table = (pl.DataFrame({"label": labels, "cgs": counts}).filter(pl.col("cgs") > 0)
             .with_columns(share=pl.col("cgs") / n).sort("cgs", descending=True))
    labelled = int((code >= 0).sum())
    report = [f"partitions: " + ", ".join(f"{p.name} ({'first file' if k == 0 else p.rule})"
                                          for k, p in enumerate(s.partitions)),
              f"labels: {table.height:,}; CGs labelled: {labelled:,} of {n:,} ({labelled / n:.2%}); "
              f"intervals: {runs.height:,}"]
    s.out.mkdir(parents=True, exist_ok=True)
    bedfile.write(s.out / "regions.bed", runs,
                  bedfile.provenance("template-mc-regions combine", s,
                                     {**{f"partition {p.name}": p.file for p in s.partitions},
                                      "reference": s.reference}))
    table.write_csv(s.out / "labels.tsv", separator="\t")
    (s.out / "summary.txt").write_text("\n".join(report) + "\n")
    if s.path is not None:
        shutil.copyfile(s.path, s.out / "settings.toml")
    for line in report:
        say(line)
    say(f"wrote {s.out}")
    return {"labels": table, "regions": runs}
