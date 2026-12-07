"""Builder filter: a new BED file with only some of an input BED file's regions, chosen by label: those whose label is
named (action = "keep") or those whose label is not (action = "exclude"). Regions and labels are written unchanged.

    template-mc-regions filter SETTINGS

For example, keep only some gene programs of a relabelled genes.bed, or exclude a catch-all label such as "other".

Settings (TOML; paths relative to the settings file):

    bed = "programs/regions.bed"   # the input: chromosome, start, end, label (more columns are ignored)
    out = "programs_immune"        # the output folder
    action = "keep"                # keep: only the named labels; exclude: every label but the named ones
    labels = ["T", "B"]            # the label names, and/or:
    labels_file = ""               # a file of label names: one per line, or with labels_column a tab-separated
    labels_column = ""             # table with a header, using that column
    reference = ""                 # optional: the run's reference (FASTA or .npz), to count each label's CGs
    chromosomes = []               # optional, with reference: default every chr<number> or <number> of the reference

A named label missing from the input is reported (with how many would match ignoring case), and the run stops if
none of the named labels is in the input, or if no region is left (nothing is written then). CG counts merge each
label's overlapping intervals first, so an input with overlaps (gene spans, say) counts every CG once per label.

Outputs (in out):
  regions.bed    the kept regions, in input order
  labels.tsv     every input label: kept or not, intervals, bp, and CGs if a reference is given
  summary.txt    what was named, found, kept and removed (also printed)
  settings.toml  a copy of the settings
"""
import dataclasses
import shutil
import tomllib
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from template_mc.io import bed as bedfile
from template_mc.io.reference import load_cgs
from template_mc.regions.coverage import count_cgs
from template_mc.io.settings import read_section


@dataclass(frozen=True)
class Settings:
    bed: Path
    out: Path
    action: str = "keep"
    labels: tuple[str, ...] = ()
    labels_file: Path | None = None
    labels_column: str = ""
    reference: Path | None = None
    chromosomes: tuple[str, ...] | None = None
    path: Path | None = None           # the settings file (not a setting)


def load(path: Path) -> Settings:
    """The builder's settings file, read (settings.read_section) and checked."""
    path = Path(path)
    s = read_section(tomllib.loads(path.read_text()), Settings, str(path), path.resolve().parent, internal=("path",))
    s = dataclasses.replace(s, path=path, chromosomes=s.chromosomes or None)     # [] means the default
    assert s.action in ("keep", "exclude"), f"{path}: action is keep or exclude"
    assert s.labels or s.labels_file, f"{path}: name the labels with labels and/or labels_file"
    assert not s.labels_column or s.labels_file, f"{path}: labels_column needs labels_file"
    assert s.chromosomes is None or s.reference, f"{path}: chromosomes needs a reference"
    return s


def named_labels(s: Settings) -> list[str]:
    """The labels of labels and labels_file, in order, each once."""
    names = list(s.labels)
    if s.labels_file and s.labels_column:
        table = pl.read_csv(s.labels_file, separator="\t", infer_schema=False)
        assert s.labels_column in table.columns, \
            f"{s.labels_file}: no column {s.labels_column!r} (columns: {table.columns})"
        names += table[s.labels_column].drop_nulls().str.strip_chars().to_list()
    elif s.labels_file:
        names += [x.strip() for x in Path(s.labels_file).read_text().splitlines()]
    return list(dict.fromkeys(x for x in names if x))


def cgs_per_label(intervals: pl.DataFrame, cgs: dict) -> pl.DataFrame:
    """label, cgs: the reference CGs inside each label's intervals (overlapping intervals of one label merged)."""
    merged = bedfile.merge(intervals.filter(pl.col("chrom").is_in(list(cgs))), ["label"])
    return (merged.with_columns(cgs=pl.Series(count_cgs(merged, cgs))).group_by("label").agg(pl.col("cgs").sum()))


def build(s: Settings, say=print) -> dict:
    """Runs the builder (the module docstring's outputs); returns the kept regions and the labels table."""
    report: list[str] = []
    bed = bedfile.read(s.bed).intervals
    present = bed["label"].unique(maintain_order=True).to_list()
    report.append(f"input: {bed.height:,} intervals, {len(present):,} labels, "
                  f"{int((bed['end'] - bed['start']).sum()):,} bp")
    named = named_labels(s)
    have = set(present)
    missing = [x for x in named if x not in have]
    report.append(f"named labels ({s.action}): {len(named):,}; in the input: {len(named) - len(missing):,}"
                  + (f" (not found, e.g. {', '.join(missing[:5])})" if missing else ""))
    if missing:
        lower = {x.lower() for x in have}
        report.append(f"  {sum(x.lower() in lower for x in missing):,} of the missing would match ignoring case")
    if len(missing) == len(named):
        raise SystemExit("\n".join(report) + "\nnone of the named labels is in the input BED")

    chosen = bed["label"].is_in(named)
    kept = bed.filter(chosen if s.action == "keep" else ~chosen)
    if kept.height == 0:                                  # e.g. exclude naming every label of the input
        raise SystemExit("\n".join(report) + f"\nno region is left ({s.action} {len(named) - len(missing):,} of the "
                         f"input's {len(present):,} labels); nothing is written")
    labels = (bed.group_by("label", maintain_order=True)
              .agg(intervals=pl.len(), bp=(pl.col("end") - pl.col("start")).sum())
              .with_columns(kept=pl.col("label").is_in(kept["label"].unique().implode()))
              .select("label", "kept", "intervals", "bp"))
    if s.reference:
        cgs = load_cgs(s.reference, s.chromosomes)
        labels = labels.join(cgs_per_label(bed, cgs), on="label", how="left").with_columns(pl.col("cgs").fill_null(0))
        n = sum(len(x) for x in cgs.values())

        def covered(intervals: pl.DataFrame) -> int:          # CGs in any of the intervals, each counted once
            union = bedfile.merge(intervals.filter(pl.col("chrom").is_in(list(cgs))), [])
            return int(count_cgs(union, cgs).sum())
        k = covered(kept)
        report.append(f"CGs in kept regions: {k:,} of {covered(bed):,} labelled in the input "
                      f"({k / n:.2%} of {n:,} reference CGs)")
    report.append(f"output: {kept.height:,} of {bed.height:,} intervals, {int(labels['kept'].sum()):,} of "
                  f"{labels.height:,} labels, {int((kept['end'] - kept['start']).sum()):,} bp")

    s.out.mkdir(parents=True, exist_ok=True)
    bedfile.write(s.out / "regions.bed", kept,
                  bedfile.provenance("template-mc-regions filter", s,
                                     {"bed": s.bed, "labels_file": s.labels_file, "reference": s.reference}))
    labels.sort("kept", "bp", descending=True).write_csv(s.out / "labels.tsv", separator="\t")
    (s.out / "summary.txt").write_text("\n".join(report) + "\n")
    if s.path is not None:
        shutil.copyfile(s.path, s.out / "settings.toml")
    for line in report:
        say(line)
    say(f"wrote {s.out}")
    return {"regions": kept, "labels": labels}
