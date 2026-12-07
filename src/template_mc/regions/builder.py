"""What every region builder does the same way: reading its settings file, and writing its tables, summary and a
copy of the settings beside its regions.bed."""
import dataclasses
import shutil
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import polars as pl

from template_mc.io.settings import read_section


def read_settings[T](path: Path, cls: type[T], convert: dict[str, Callable[[Any], Any]] | None = None) -> T:
    """A builder's settings file as an instance of its Settings dataclass (settings.read_section; paths are relative
    to the file's folder). The dataclass has the fields path (the settings file, filled in here) and, where the
    builder takes them, reference and chromosomes ([] means the default; chromosomes needs a reference)."""
    path = Path(path)
    s: Any = read_section(tomllib.loads(path.read_text()), cls, str(path), path.resolve().parent,  # pyright: ignore
                          internal=("path",), convert=convert)
    s = dataclasses.replace(s, path=path, chromosomes=s.chromosomes or None)
    assert s.chromosomes is None or s.reference, f"{path}: chromosomes needs a reference"
    return s


def finish(s: Any, report: list[str], say, tables: dict[str, pl.DataFrame]) -> None:
    """The end of a build, in the builder's out folder: each table as <name>.tsv, the report as summary.txt (and
    said line by line), and the settings file copied as settings.toml."""
    for name, table in tables.items():
        table.write_csv(s.out / f"{name}.tsv", separator="\t")
    (s.out / "summary.txt").write_text("\n".join(report) + "\n")
    if s.path is not None:
        shutil.copyfile(s.path, s.out / "settings.toml")
    for line in report:
        say(line)
    say(f"wrote {s.out}")
