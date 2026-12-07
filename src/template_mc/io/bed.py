"""BED files: reading by the BED specification (GA4GH BED v1.0), and writing with provenance.

Reading
  - plain or gzipped (.gz). A file of 64 MB or more (FAST_BYTES) is read by polars when it follows every rule below
    and has no comment, track or browser line after its data; anything else is read line by line, which names the
    line that breaks a rule. Both give the same table
  - lines that are empty, start with "#" (comments), or start with "track" or "browser" (UCSC header lines) are not
    data. They are accepted anywhere in the file; the "#" lines are kept as the file's header (its provenance)
  - data lines: fields separated by tabs; field 1 the chromosome, 2 the start (0-based), 3 the end (excluded), 4 the
    name, here the label. More fields are allowed and ignored. Starts and ends must be integers with
    0 <= start <= end. The label must not be empty or only spaces (e.g. a line ending in a stray tab). A "#" later
    in a line is part of the field, not a comment
  - a file with no data lines is refused

A region file's name (file_name): its file name without the .gz and .bed endings, so markers.bed.gz and markers.bed
are both "markers". The benchmark, attribution and deviations all name a region file this way, and refuse two files
with the same name (file_names).

Writing (write): the provenance lines first, each starting with "# ", then the data lines, tab-separated; nothing else.
A path ending in .gz is written gzipped.

Provenance (provenance): what made the file, as "# key: value" lines:
    # made by: template-mc-regions relabel (template-mC 0.1.0)
    # date: 2026-11-19T15:02:11Z
    # command: template-mc-regions relabel relabel.toml
    # setting several: first
    # input bed: /path/genes.bed (sha1 4f1c2a9e0b7d)
    # input bed > made by: template-mc-regions genes (template-mC 0.1.0)
    # input bed > ...
An input that is itself a BED file with provenance has its lines repeated after "input <name> > ", so a chain of
builders keeps the whole history in its last file.
"""
import dataclasses
import gzip
import hashlib
import io
import shlex
import sys
from datetime import datetime, timezone
from collections.abc import Mapping
from pathlib import Path
from typing import Literal, TextIO

import numpy as np
import polars as pl
from numpy.typing import NDArray

import template_mc


@dataclasses.dataclass(frozen=True)
class Bed:
    intervals: pl.DataFrame          # chrom, start, end, label
    comments: list[str]              # the "#" lines, without the "#" and one following space


def _open(path: Path, mode: Literal["rt", "wt"]) -> TextIO:
    """A text file, gzipped if its name ends in .gz."""
    if str(path).endswith(".gz"):
        return gzip.open(path, mode)
    return open(path, mode)


def _lines(path: Path) -> list[str]:
    with _open(path, "rt") as f:
        return f.read().splitlines()


def read(path: Path) -> Bed:
    """The intervals (in file order) and the comment lines of a BED file with at least 4 fields."""
    return _read(Path(path), labelled=True)


def read_ranges(path: Path) -> pl.DataFrame:
    """The intervals of a BED file with at least 3 fields (a peak file: narrowPeak, broadPeak or plain BED3), by the
    same rules as read: chrom, start, end. The other fields are ignored."""
    return _read(Path(path), labelled=False).intervals


FAST_BYTES = 64 << 20        # files at least this large (on disk) are read by polars when they can be (_read_fast)


def _read(path: Path, labelled: bool) -> Bed:
    """read (labelled: 4 fields, the 4th the label) or read_ranges (3 fields). A large file is read by polars
    (_read_fast) unless it holds anything that file reading must explain; then, as every smaller file, line by line,
    which checks every rule and names the line that breaks one."""
    need = 4 if labelled else 3
    if path.stat().st_size >= FAST_BYTES:
        fast = _read_fast(path, need)
        if fast is not None:
            return fast
    data, comments = [], []
    for k, line in enumerate(_lines(path), 1):
        if not line.strip():
            continue
        if line.startswith("#"):
            comments.append(line[2:] if line.startswith("# ") else line[1:])
            continue
        if line.split(maxsplit=1)[0] in ("track", "browser"):    # UCSC header lines: "track name=...", "browser ..."
            continue
        fields = line.split("\t")
        if len(fields) < need:
            hint = " (BED fields are separated by tabs)" if len(line.split()) >= need else ""
            what = "chromosome, start, end, label" if labelled else "chromosome, start, end"
            raise ValueError(f"{path}:{k}: needs {need} fields ({what}){hint}: {line[:80]!r}")
        data.append("\t".join(fields[:need]))
    if not data:
        raise ValueError(f"{path}: no data lines")
    table = pl.read_csv(io.StringIO("\n".join(data)), separator="\t", has_header=False, quote_char=None,
                        new_columns=["chrom", "start", "end", "label"][:need], infer_schema=False)
    try:
        table = table.with_columns(pl.col("start", "end").str.strip_chars().cast(pl.Int64))
    except pl.exceptions.InvalidOperationError:
        bad = table.filter(pl.col("start").str.strip_chars().cast(pl.Int64, strict=False).is_null()
                           | pl.col("end").str.strip_chars().cast(pl.Int64, strict=False).is_null())
        raise ValueError(f"{path}: start and end must be integers, e.g. {bad.row(0)}") from None
    bad = table.filter((pl.col("start") < 0) | (pl.col("end") < pl.col("start")))
    if bad.height:
        raise ValueError(f"{path}: needs 0 <= start <= end, e.g. {bad.row(0)}")
    if not labelled:
        return Bed(table, comments)
    # an empty fourth field is read as null (or as spaces): a region without a label
    bad = table.filter(pl.col("label").is_null() | (pl.col("label").str.strip_chars() == ""))
    if bad.height:
        raise ValueError(f"{path}: empty label (4th field), e.g. {bad.row(0)}")
    return Bed(table, comments)


def _header(path: Path) -> tuple[int, list[str]] | None:
    """(the lines before the first data line, the comments among them), read line by line without keeping the rest;
    None if a comment, track or browser line comes after the data has begun (the line-by-line reader keeps those)."""
    skip, comments, data = 0, [], False
    with (gzip.open if str(path).endswith(".gz") else open)(path, "rb") as f:
        for line in f:
            first = line.split(maxsplit=1)
            other = line.startswith(b"#") or (bool(first) and first[0] in (b"track", b"browser"))
            if other and data:
                return None
            if not data:
                if line.startswith(b"#"):
                    text = line.decode().rstrip("\r\n")
                    comments.append(text[2:] if text.startswith("# ") else text[1:])
                elif line.strip() and not other:
                    data = True
                    continue
                skip += 1
    return skip, comments


def _read_fast(path: Path, need: int) -> Bed | None:
    """A large BED file read by polars: only its first `need` fields are parsed, without a line-by-line copy in
    memory. None (the caller reads it line by line) when anything breaks the rules: too few fields on a line, a
    start or end that is not an integer, start > end, an empty label, or a comment, track or browser line after the
    data; also when polars itself cannot read it."""
    header = _header(path)
    if header is None:
        return None
    skip, comments = header
    try:
        # start and end parsed as integers straight away (a field that is not one sends the file line by line)
        table = pl.read_csv(path, separator="\t", has_header=False, quote_char=None, infer_schema=False,
                            truncate_ragged_lines=True, skip_lines=skip, columns=list(range(need)),
                            schema_overrides={"column_1": pl.Int64, "column_2": pl.Int64})
    except (pl.exceptions.PolarsError, ValueError):
        return None
    if table.width < need:
        return None
    names = ["chrom", "start", "end", "label"][:need]
    table = table.rename(dict(zip(table.columns, names)))
    if need == 4:                      # Windows line ends, as splitlines (with 3 fields, "\r" makes end no integer)
        table = table.with_columns(pl.col("label").str.strip_chars_end("\r"))
    table = table.filter(~pl.all_horizontal(pl.all().is_null()))          # empty lines
    if table.null_count().sum_horizontal().item():                         # a line with too few fields
        return None
    if table.filter((pl.col("start") < 0) | (pl.col("end") < pl.col("start"))).height:
        return None
    if need == 4 and (table["label"].str.strip_chars() == "").any():
        return None
    return Bed(table, comments)


def file_name(path: str | Path) -> str:
    """A region file's name (module docstring): its file name without .gz, then without .bed."""
    return Path(path).name.removesuffix(".gz").removesuffix(".bed")


def file_names(paths, what: str) -> dict[str, Path]:
    """{name: path} of region files, in the order given; stops when two files get the same name (e.g. a/markers.bed
    and b/markers.bed.gz). what: where the files were listed, for the message."""
    names: dict[str, Path] = {}
    for p in paths:
        name = file_name(p)
        assert name not in names, f"{what}: {names[name]} and {p} have the same name {name!r}; rename one"
        names[name] = Path(p)
    return names


def file_sha1(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _flat(settings, prefix: str = "") -> list[tuple[str, str]]:
    """(name, value) of every field of a settings dataclass, nested ones as section.name."""
    out = []
    for f in dataclasses.fields(settings):
        if f.name == "path":
            continue
        v = getattr(settings, f.name)
        if dataclasses.is_dataclass(v):
            out += _flat(v, f"{prefix}{f.name}.")
        else:
            v = list(v) if isinstance(v, tuple) else v
            out.append((prefix + f.name, "" if v is None else str(v)))
    return out


def provenance(tool: str, settings=None, inputs: Mapping[str, Path | None] | None = None,
               extra: list[str] | None = None) -> list[str]:
    """The provenance lines (without "# ") of a file made now by tool, with these settings (a dataclass) and inputs
    ({name: path}); the comments of BED inputs are nested under them."""
    lines = [f"made by: {tool} (template-mC {template_mc.__version__})",
             f"date: {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}",
             f"command: {shlex.join([Path(sys.argv[0]).name, *sys.argv[1:]])}"]
    lines += extra or []
    if settings is not None:
        lines += [f"setting {k}: {v}" for k, v in _flat(settings)]
    for name, path in (inputs or {}).items():
        if path is None:
            continue
        lines.append(f"input {name}: {path} (sha1 {file_sha1(path)[:12]})")
        if _is_bed(path):
            lines += [f"input {name} > {c}" for c in read_comments(path)]
    return lines


def _is_bed(path: Path) -> bool:
    return Path(path).name.removesuffix(".gz").endswith(".bed")


def read_comments(path: Path) -> list[str]:
    """A BED file's "#" lines (without "#" and one space), wherever they are."""
    return [x[2:] if x.startswith("# ") else x[1:] for x in _lines(Path(path)) if x.startswith("#")]


def write(path: Path, intervals: pl.DataFrame, lines: list[str]) -> int:
    """Writes the provenance lines, then the intervals' columns chrom, start, end and label (selected by name, so a
    table without them fails here); returns the number of intervals."""
    body = intervals.select("chrom", "start", "end", "label").write_csv(separator="\t", include_header=False,
                                                                        quote_style="never")
    with _open(path, "wt") as f:          # the text is written by this file object, so a .gz file is compressed
        f.write("".join(f"# {line}\n" for line in lines) + body)
    return intervals.height


def merge(intervals: pl.DataFrame, by: list[str]) -> pl.DataFrame:
    """Overlapping or touching intervals merged within each group of the columns `by` and each chromosome: columns
    *by, chrom, start, end, sorted by them."""
    keys = list(dict.fromkeys([*by, "chrom"]))
    return (intervals.sort(*keys, "start")
            # the largest end so far in the group, before this interval: a start beyond it begins a new merged run
            .with_columns(reach=pl.col("end").cum_max().shift(1).over(keys))
            .with_columns(run=(pl.col("reach").is_null() | (pl.col("start") > pl.col("reach"))).cum_sum())
            .group_by("run").agg(*[pl.col(k).first() for k in keys], start=pl.col("start").min(),
                                 end=pl.col("end").max())
            .select(*keys, "start", "end").sort(*keys, "start"))


def cg_runs(chrom: NDArray, pos: NDArray[np.int64], code: NDArray[np.int64], names: list[str]) -> pl.DataFrame:
    """Per-CG labels as intervals: runs of adjacent reference CGs (in reference order) with one label code (>= 0),
    from the first CG's C to the last CG's G (end excluded). chrom, pos: every reference CG; code: its label's index
    in names, -1 for none. No unlabelled or differently labelled CG lies inside an interval, so reading the file back
    (reference.labels_of_cgs) gives every CG its label again."""
    new = np.ones(len(code), bool)
    new[1:] = (code[1:] != code[:-1]) | (chrom[1:] != chrom[:-1])
    first = np.flatnonzero(new)
    last = np.append(first[1:] - 1, len(code) - 1)
    keep = code[first] >= 0
    return pl.DataFrame({"chrom": chrom[first[keep]].tolist(), "start": pos[first[keep]], "end": pos[last[keep]] + 2,
                         "label": np.array(names, dtype=object)[code[first[keep]]].tolist() if keep.any() else []},
                        schema={"chrom": pl.String, "start": pl.Int64, "end": pl.Int64, "label": pl.String})
