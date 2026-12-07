"""The reference CGs, chromosome sizes, and labelled intervals.

Terms
  reference CGs   {chromosome: sorted 0-based positions of the C of every CG on the + strand}, from a genome FASTA
                  (every C followed by a G, either case) or a saved .npz of the same (template-mc-regions reference)
  chromosomes     by default every chromosome named chr<number> or <number> (autosomes in UCSC or Ensembl naming;
                  sex chromosomes are left out because their calls depend on the cell's sex), in numeric order; any
                  other naming (e.g. 2L, 2R, NC_000001.11) needs [data] chromosomes, the list to use, in order
  chromosome sizes   each chromosome's length in bp: from a sizes file (UCSC .chrom.sizes), a FASTA, or an .npz made
                  by template-mc-regions reference (which stores them)
  intervals       a BED file (bed.py): chromosome, start (0-based), end (excluded), label; no two intervals may
                  overlap. A CG takes the label of the interval holding the position of its C, or none
"""
import gzip
import re
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from template_mc.io import bed
type PerCG = dict[str, NDArray[np.int64]]       # {chromosome: one integer per reference CG}

SIZES_KEY, NAMES_KEY = "__chrom_sizes__", "__chrom_names__"     # chromosome lengths in a saved .npz (write_npz)


def number(chromosome: str) -> int | None:
    """The number of chr<number> or <number>, else None."""
    m = re.fullmatch(r"(?:chr)?(\d+)", chromosome)
    return int(m.group(1)) if m else None


def default_chromosomes(names) -> list[str]:
    """Every chromosome named chr<number> or <number>, in numeric order (the default chromosomes)."""
    return sorted((c for c in names if number(c) is not None), key=lambda c: number(c) or 0)


# ---- FASTA and .npz files --------------------------------------------------------------------------------------------
def _fasta_records(path: Path, keep: Callable[[str], bool]) -> Iterator[tuple[str, list[bytes]]]:
    """(name, sequence lines) of every record of a FASTA (.fa or .fa.gz) whose name `keep` accepts."""
    name, lines = None, []
    with (gzip.open if str(path).endswith(".gz") else open)(path, "rb") as f:
        for line in f:
            if line.startswith(b">"):
                if name is not None and keep(name):
                    yield name, lines
                name, lines = line[1:].split()[0].decode(), []
            elif name is not None and keep(name):
                lines.append(line.rstrip())
    if name is not None and keep(name):
        yield name, lines


def fasta_cgs_and_sizes(path: Path, keep: Callable[[str], bool] = lambda name: True) -> tuple[PerCG, dict[str, int]]:
    """Every C followed by a G on the + strand, per record of a FASTA whose name `keep` accepts, and every such
    record's length."""
    cgs: PerCG = {}
    sizes: dict[str, int] = {}
    for name, lines in _fasta_records(path, keep):
        b = np.frombuffer(b"".join(lines).upper(), np.uint8)
        cgs[name] = np.flatnonzero((b[:-1] == ord("C")) & (b[1:] == ord("G"))).astype(np.int64)
        sizes[name] = len(b)
    return cgs, sizes


def write_npz(cgs: PerCG, sizes: dict[str, int], out: Path) -> None:
    """A reference .npz: one array of CG positions per chromosome, and the chromosomes' lengths (reserved keys)."""
    names = list(cgs)
    np.savez(out, **cgs, **{NAMES_KEY: np.array(names), SIZES_KEY: np.array([sizes[c] for c in names], np.int64)})


def read_chrom_sizes(path: Path) -> dict[str, int]:
    """A chromosome sizes file: name and length per line, tab-separated (UCSC .chrom.sizes); more columns ignored."""
    sizes = {}
    for line in Path(path).read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            name, length = line.split("\t")[:2]
            sizes[name] = int(length)
    assert sizes, f"{path}: no chromosome sizes"
    return sizes


def chrom_sizes(path: Path) -> dict[str, int] | None:
    """The chromosome lengths of a reference: from a FASTA (read in full, about a minute for a mammalian genome), or
    from an .npz written by write_npz (None for an .npz without them)."""
    path = Path(path)
    if path.suffix == ".npz":
        z = np.load(path)
        if SIZES_KEY not in z.files:
            return None
        return {str(c): int(n) for c, n in zip(z[NAMES_KEY], z[SIZES_KEY])}
    return {name: sum(len(x) for x in lines) for name, lines in _fasta_records(path, lambda name: True)}


def load_cgs(path: Path, chromosomes: Sequence[str] | None = None) -> PerCG:
    """The reference CGs of the chosen chromosomes (default: every chr<number>, in numeric order). Only the chosen
    chromosomes are read: an .npz reads each array when asked for it, and a FASTA's other records are not parsed
    when the chromosomes are given."""
    path = Path(path)
    if path.suffix == ".npz":
        z = np.load(path)
        records = [c for c in z.files if not c.startswith("__")]
        wanted = set(default_chromosomes(records) if chromosomes is None else chromosomes)
        everything = {c: z[c].astype(np.int64) for c in records if c in wanted}
    elif chromosomes is not None:
        records = None
        everything = fasta_cgs_and_sizes(path, set(chromosomes).__contains__)[0]
    else:
        everything = fasta_cgs_and_sizes(path)[0]
        records = list(everything)
    if chromosomes is None:
        assert records is not None, "the reference's records are listed whenever no chromosomes are given"
        chromosomes = default_chromosomes(everything)
        assert chromosomes, (f"{path}: no chromosome is named chr<number> or <number>; give the chromosomes to use, "
                             f"in order, as [data] chromosomes (or --chromosomes). Records: "
                             f"{sorted(records)[:20]}{' ...' if len(records) > 20 else ''}")
    missing = [c for c in chromosomes if c not in everything]
    assert not missing, f"{path}: no chromosomes {missing}"
    return {c: everything[c] for c in chromosomes}


# ---- labelled intervals ----------------------------------------------------------------------------------------------
def read_intervals(path: Path) -> pl.DataFrame:
    """chrom, start, end, label of a BED file (bed.py: comment, track and browser lines skipped; a 4th field is
    required), sorted by chromosome name (as text) and start, checked for overlaps."""
    intervals = bed.read(path).intervals.sort("chrom", "start")
    overlap = intervals.filter(pl.col("start") < pl.col("end").shift(1).over("chrom"))
    assert overlap.height == 0, f"{path}: intervals overlap, e.g. {overlap.row(0)}"
    return intervals


def labels_of_cgs(cgs: PerCG, intervals: pl.DataFrame) -> tuple[list[str], PerCG]:
    """(the labels; {chromosome: each CG's label number, its index in the labels, -1 for none}). intervals: sorted
    and without overlaps (read_intervals). The labels are numbered in the order of their first interval in
    `intervals`, so for read_intervals' table: by chromosome name as text (chr10 before chr2), then start. This order
    breaks ties when region sets are snapped to windows (windows.py)."""
    names = intervals["label"].unique(maintain_order=True).to_list()
    code = intervals["label"].replace_strict(names, range(len(names)), return_dtype=pl.Int64).to_numpy()
    out: PerCG = {}
    for c, p in cgs.items():
        on = (intervals["chrom"] == c).to_numpy()
        out[c] = np.full(len(p), -1, np.int64)
        if on.any():
            starts, ends, lab = intervals["start"].to_numpy()[on], intervals["end"].to_numpy()[on], code[on]
            i = np.searchsorted(starts, p, side="right") - 1         # the last interval starting at or before
            inside = (i >= 0) & (p < ends[np.maximum(i, 0)])
            out[c] = np.where(inside, lab[np.maximum(i, 0)], -1)
    return names, out
