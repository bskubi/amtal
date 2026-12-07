"""Builder relabel: a new BED file with the regions of an input BED file, labelled through a mapping from input labels
to output labels.

    template-mc-regions relabel SETTINGS

Gene sets and programs are made with it: the genes builder links CGs to genes (genes.bed, labelled by gene), and
relabel turns gene labels into set or program labels with your gene -> program table. The CGs and their genes stay
exactly as genes.bed has them; only the labels change.

Terms
  input label    the 4th column of the input BED
  output label   what the mapping gives an input label
  mapping        a tab-separated table with a header, one row per input label and output label

Steps
  1. Every input interval takes the output label of its input label. An input label the mapping gives several output
     labels is handled by `several`; one the mapping lacks by `unmapped`.
  2. Intervals with the same output label that overlap or touch are merged. The input may have overlaps (gene spans,
     for example); they are kept only where intervals of different output labels overlap, and `overlaps` decides:
     error, or drop (the overlapping bases lose their label; the rest of each interval keeps it).
  3. The result has no overlaps, so a tree source can read it as its file.

Settings (TOML; paths relative to the settings file):

    bed = "genes.bed"              # the input: chromosome, start, end, label (more columns are ignored)
    mapping = "programs.tsv"       # input label -> output label
    out = "relabelled/programs"    # the output folder
    from_column = ""               # the mapping's input-label column; "" is its first column
    to_column = ""                 # its output-label column; "" is its second column
    several = "error"              # an input label with several output labels: error, first (table order), drop
    unmapped = "drop"              # input labels not in the mapping: drop, keep (their own label), or label
    unmapped_label = "other"       # the label for unmapped = "label"
    overlaps = "error"             # different output labels overlapping after merging: error or drop
    reference = ""                 # optional: the run's reference (FASTA or .npz), to count each label's CGs
    chromosomes = []               # optional, with reference: default every chr<number> or <number> of the reference

Outputs (in out):
  regions.bed    the relabelled regions, sorted, without overlaps
  labels.tsv     every output label: input labels mapped to it and present in the input, intervals, bp, and CGs if a
                 reference is given
  summary.txt    what each step kept, mapped, merged and dropped (also printed)
  settings.toml  a copy of the settings
"""
import dataclasses
import shutil
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from template_mc.io import bed as bedfile
from template_mc.io.reference import labels_of_cgs, load_cgs
from template_mc.io.settings import read_section


@dataclass(frozen=True)
class Settings:
    bed: Path
    mapping: Path
    out: Path
    from_column: str = ""
    to_column: str = ""
    several: str = "error"
    unmapped: str = "drop"
    unmapped_label: str = "other"
    overlaps: str = "error"
    reference: Path | None = None
    chromosomes: tuple[str, ...] | None = None
    path: Path | None = None           # the settings file (not a setting)


def load(path: Path) -> Settings:
    """The builder's settings file, read (settings.read_section) and checked."""
    path = Path(path)
    s = read_section(tomllib.loads(path.read_text()), Settings, str(path), path.resolve().parent, internal=("path",))
    s = dataclasses.replace(s, path=path, chromosomes=s.chromosomes or None)     # [] means the default
    assert s.several in ("error", "first", "drop"), f"{path}: several is error, first or drop"
    assert s.unmapped in ("drop", "keep", "label"), f"{path}: unmapped is drop, keep or label"
    assert s.overlaps in ("error", "drop"), f"{path}: overlaps is error or drop"
    assert s.chromosomes is None or s.reference, f"{path}: chromosomes needs a reference"
    return s


def mapping(s: Settings, report: list[str]) -> pl.DataFrame:
    """input, output: one row per input label, after `several`."""
    table = pl.read_csv(s.mapping, separator="\t", infer_schema=False)
    assert table.width >= 2, f"{s.mapping}: needs two columns (input label, output label)"
    a, b = s.from_column or table.columns[0], s.to_column or table.columns[1]
    for c in (a, b):
        assert c in table.columns, f"{s.mapping}: no column {c!r} (columns: {table.columns})"
    m = (table.select(input=pl.col(a).str.strip_chars(), output=pl.col(b).str.strip_chars()).drop_nulls()
         .filter((pl.col("input") != "") & (pl.col("output") != "")).unique(maintain_order=True))
    report.append(f"mapping: {m.height:,} pairs, {m['input'].n_unique():,} input labels -> "
                  f"{m['output'].n_unique():,} output labels")
    several = m.group_by("input", maintain_order=True).agg(pl.col("output")).filter(pl.col("output").list.len() > 1)
    if several.height:
        example = ", ".join(f"{k} ({', '.join(v[:3])})" for k, v in several.head(3).iter_rows())
        if s.several == "error":
            raise SystemExit("\n".join(report) + f"\n{several.height:,} input labels have several output labels, "
                             f"e.g. {example}; set several to first or drop")
        m = (m.filter(~pl.col("input").is_in(several["input"].implode())) if s.several == "drop"
             else m.unique("input", keep="first", maintain_order=True))
        report.append(f"  {several.height:,} input labels with several output labels ({s.several}), e.g. {example}")
    return m


def merge_same(bed: pl.DataFrame) -> pl.DataFrame:
    """Overlapping or touching intervals with the same label merged: chrom, start, end, label, sorted."""
    return bedfile.merge(bed, ["label"]).select("chrom", "start", "end", "label").sort("chrom", "start", "end")


def single_cover(bed: pl.DataFrame, labels: list[str]) -> tuple[pl.DataFrame, int]:
    """The bases held by exactly one interval, with its label, touching pieces of one label joined; and the bp held
    by more than one. bed: merged per label, so overlaps are between different labels."""
    code = {x: i for i, x in enumerate(labels)}
    pieces, dropped = [], 0
    for (chrom,), d in bed.group_by("chrom", maintain_order=True):
        a, b = d["start"].to_numpy(), d["end"].to_numpy()
        label_code = np.array([code[x] for x in d["label"]], np.int64)
        # every start and end, sorted: the pieces between neighbouring edges are covered by a fixed set of intervals
        edges, at = np.unique(np.concatenate([a, b]), return_inverse=True)
        n = len(a)
        # per piece: the intervals covering it (+1 at a start, -1 at an end, summed so far) and the sum of their
        # label codes (the label code itself where one interval covers it); bincount's weights give floats, so they
        # are rounded back to integers
        count = np.rint(np.cumsum(np.bincount(at, np.r_[np.ones(n), -np.ones(n)], len(edges)))[:-1]).astype(np.int64)
        total = np.rint(np.cumsum(np.bincount(at, np.r_[label_code, -label_code].astype(float),
                                              len(edges)))[:-1]).astype(np.int64)
        width = np.diff(edges)
        dropped += int(width[count > 1].sum())
        one = count == 1
        pieces.append(pl.DataFrame({"chrom": chrom, "start": edges[:-1][one], "end": edges[1:][one],
                                    "label": np.array(labels, dtype=object)[total[one]]},
                                   schema={"chrom": pl.String, "start": pl.Int64, "end": pl.Int64,
                                           "label": pl.String}))
    return merge_same(pl.concat(pieces)), dropped


def build(s: Settings, say=print) -> dict:
    """Runs the builder (the module docstring's steps and outputs); returns the regions and the labels table."""
    report: list[str] = []
    bed = bedfile.read(s.bed).intervals
    report.append(f"input: {bed.height:,} intervals, {bed['label'].n_unique():,} labels, "
                  f"{int((bed['end'] - bed['start']).sum()):,} bp")
    m = mapping(s, report)
    present = set(bed["label"])
    found = m.filter(pl.col("input").is_in(list(present)))
    report.append(f"  mapping input labels found in the input: {found['input'].n_unique():,} of "
                  f"{m['input'].n_unique():,}" + ("" if found.height == m.height else
                  f" (not found, e.g. {', '.join(m.filter(~pl.col('input').is_in(list(present)))['input'].head(5))})"))
    if found.height < m.height / 2:
        missing = [x for x in m["input"].unique() if x not in present]
        lower = {x.lower() for x in present}
        bare = {x.split(".")[0] for x in present}
        case, version = sum(x.lower() in lower for x in missing), sum(x.split(".")[0] in bare for x in missing)
        report.append(f"  WARNING: most mapping input labels are not in the input; {case:,} would match ignoring "
                      f"case, {version:,} without a version suffix (check the columns, the gene label of genes.bed "
                      "and the species)")
    if found.height == 0:
        raise SystemExit("\n".join(report) + "\nno input label of the mapping is in the input BED")
    bed = bed.join(m, left_on="label", right_on="input", how="left")
    unmapped = bed.filter(pl.col("output").is_null())
    report.append(f"  input intervals mapped: {bed.height - unmapped.height:,} of {bed.height:,}; unmapped: "
                  f"{unmapped.height:,} intervals of {unmapped['label'].n_unique():,} labels ({s.unmapped}"
                  + (f" as {s.unmapped_label!r}" if s.unmapped == "label" else "") + ")"
                  + (f", e.g. {', '.join(unmapped['label'].unique(maintain_order=True).head(5))}"
                     if unmapped.height else ""))
    fill = {"drop": None, "keep": pl.col("label"), "label": pl.lit(s.unmapped_label)}[s.unmapped]
    sources = bed.with_columns(output=pl.coalesce("output", fill) if fill is not None else pl.col("output"))
    sources = sources.filter(pl.col("output").is_not_null())
    relabelled = sources.select("chrom", "start", "end", label=pl.col("output"))

    merged = merge_same(relabelled)
    report.append(f"merged overlapping or touching intervals of one output label: {relabelled.height:,} -> "
                  f"{merged.height:,} intervals")
    overlap = merged.filter(pl.col("start") < pl.col("end").cum_max().shift(1).over("chrom"))
    if overlap.height:
        example = overlap.row(0)
        if s.overlaps == "error":
            raise SystemExit("\n".join(report) + f"\n{overlap.height:,} intervals overlap intervals of another "
                             f"output label, e.g. {example}; set overlaps = \"drop\" to leave the overlapping bases "
                             "unlabelled")
        before = int((merged["end"] - merged["start"]).sum())
        merged, dropped = single_cover(merged, sorted(set(merged["label"])))
        report.append(f"  different output labels overlapped on {dropped:,} bp ({dropped / before:.3%} of the "
                      f"labelled bp): dropped; {merged.height:,} intervals remain")

    labels = (merged.group_by("label").agg(intervals=pl.len(), bp=(pl.col("end") - pl.col("start")).sum())
              .join(sources.group_by(label=pl.col("output")).agg(input_labels=pl.col("label").n_unique()),
                    on="label", how="left")
              .select("label", "input_labels", "intervals", "bp"))
    if s.reference:
        cgs = load_cgs(s.reference, s.chromosomes)
        names, of_cg = labels_of_cgs(cgs, merged.filter(pl.col("chrom").is_in(list(cgs))))
        counts = np.bincount(np.concatenate([x[x >= 0] for x in of_cg.values()]), minlength=len(names))
        labels = labels.join(pl.DataFrame({"label": names, "cgs": counts}), on="label", how="left").with_columns(
            pl.col("cgs").fill_null(0))
        n = sum(len(x) for x in cgs.values())
        report.append(f"CGs labelled: {int(counts.sum()):,} of {n:,} ({counts.sum() / n:.2%}) on {len(cgs)} "
                      "chromosomes")
    labels = labels.sort("cgs" if s.reference else "bp", descending=True)
    report.append(f"output: {merged.height:,} intervals, {labels.height:,} labels, "
                  f"{int((merged['end'] - merged['start']).sum()):,} bp")

    s.out.mkdir(parents=True, exist_ok=True)
    bedfile.write(s.out / "regions.bed", merged.sort("chrom", "start"),
                  bedfile.provenance("template-mc-regions relabel", s,
                                     {"bed": s.bed, "mapping": s.mapping, "reference": s.reference}))
    labels.write_csv(s.out / "labels.tsv", separator="\t")
    (s.out / "summary.txt").write_text("\n".join(report) + "\n")
    if s.path is not None:
        shutil.copyfile(s.path, s.out / "settings.toml")
    for line in report:
        say(line)
    say(f"wrote {s.out}")
    return {"regions": merged, "labels": labels}
