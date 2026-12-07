"""The checkpoint store: every stage's outputs in a folder named by its key, so a stage already done with the same
settings and inputs is never redone, and runs that agree up to a stage share its outputs.

    <store>/<stage>/<key>/      a stage's outputs, with node.json (what it is and what it cost) and done (it finished)

Three things live here, none of which knows the method:
  Stage    a stage as it is declared (stage(), on the function that makes it): its name, the stages it reads, the
           settings and data that change its output, and the Record class of its outputs
  Node     a stage as planned for one run: its key, a short hash of its name, its version (raised when a code change
           changes its output), its settings and data, and its inputs' keys. Changing one setting changes the key of
           its stage and of every stage after it, nothing before. A file's fingerprint (file_fingerprint) is its
           resolved path, size and modification time, so moving a project, or copying input files without keeping
           their modification times (cp without -p), changes the keys of the stages that read them
  Record   a stage's outputs as named files in its folder, read back by attribute
  Store    the folder itself

A stage writes into <key>.part/ and renames it when finished, so a folder without `done` never looks finished; an
interrupted stage is made again from the start. A store has one writer at a time: two runs that share a store must
not make stages at the same time, and template-mc clean must not run while a run does.
"""
import hashlib
import json
import os
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

import numpy as np
import polars as pl

from template_mc.io.settings import Settings

MAP_ABOVE = 64 << 20         # Record: an array file larger than this (bytes) is memory-mapped, not read


def file_fingerprint(path: Path) -> dict[str, Any]:
    """What identifies a file's version without reading it: its path, size and modification time."""
    st = Path(path).stat()
    return {"path": str(Path(path).resolve()), "size": st.st_size, "mtime_ns": st.st_mtime_ns}


# ---- a stage's outputs -----------------------------------------------------------------------------------------------
class Record:
    """A stage's outputs: one file per field in the stage's folder, named after the field. A subclass lists the
    fields (name: type); by its value an array is <field>.npy, a table <field>.tsv, and a dict of arrays <field>.npz.

        class Pseudogroups(Record):
            pseudogroups: NDArray[np.str_]

        Pseudogroups(pseudogroups=names).save(folder)         # the stage that makes it (or returned by it)
        Pseudogroups.open(folder).pseudogroups                # a later stage: read when first asked for

    Arrays larger than MAP_ABOVE come back memory-mapped (read-only). A stage may also write files of its own into
    the folder (large tables it fills in place, files in another format); `path` is the folder."""
    path: Path

    def __init__(self, **values: Any):
        unknown = sorted(set(values) - set(self.fields()))
        assert not unknown, f"{type(self).__name__} has no fields {unknown}"
        self.__dict__.update(values)

    @classmethod
    def fields(cls) -> list[str]:
        return [name for c in reversed(cls.__mro__) for name in vars(c).get("__annotations__", {}) if name != "path"]

    @classmethod
    def open(cls, folder: Path) -> Self:
        """The record of a finished stage's folder; each field is read when first used."""
        out = cls.__new__(cls)
        out.__dict__["path"] = Path(folder)
        return out

    def __getattr__(self, name: str) -> Any:                # only reached for a field not read yet
        if name.startswith("_") or name not in self.fields() or "path" not in self.__dict__:
            raise AttributeError(f"{type(self).__name__} has no {name!r}")
        stem = self.path / name
        if stem.with_suffix(".npy").exists():
            f = stem.with_suffix(".npy")
            value: Any = np.load(f, mmap_mode="r" if f.stat().st_size > MAP_ABOVE else None)
        elif stem.with_suffix(".npz").exists():
            with np.load(stem.with_suffix(".npz")) as z:
                value = {k: z[k] for k in z.files}
        else:
            assert stem.with_suffix(".tsv").exists(), f"{self.path}: no file for {name!r}"
            value = pl.read_csv(stem.with_suffix(".tsv"), separator="\t", infer_schema_length=100_000)
        self.__dict__[name] = value
        return value

    def save(self, folder: Path) -> None:
        """Writes the fields that have values into folder."""
        for name in self.fields():
            if name not in self.__dict__:
                continue
            value = self.__dict__[name]
            if isinstance(value, pl.DataFrame):
                value.write_csv(folder / f"{name}.tsv", separator="\t")
            elif isinstance(value, dict):
                np.savez(folder / f"{name}.npz", **value)
            else:
                np.save(folder / f"{name}.npy", np.asarray(value))
        self.__dict__["path"] = Path(folder)


# ---- a stage, declared and planned -----------------------------------------------------------------------------------
@dataclass(frozen=True)
class Stage:
    """A stage as declared (stage()). Its function is called as fn(env, p, out, **inputs): env, what every stage
    shares (the cells, the reference CGs, the workers, the log); p, its settings and options by name (p.seed);
    out, the folder to write into; inputs, the Record of each stage it reads, by stage name. It returns its Record
    (saved for it) or None when it wrote its files itself."""
    name: str
    fn: Callable
    makes: type[Record]
    version: int
    reads: tuple[str, ...]
    settings: Callable[[Settings], dict]        # the settings that change its output: in its key, and given as p
    data: Callable[[Settings, Any], dict]       # the fingerprints of the files and cells-table columns it reads
    options: Callable[[Settings], dict]         # settings it needs that do not change its output (given as p too)
    when: Callable[[Settings], bool]            # whether a run with these settings has the stage


def stage(registry: dict[str, Stage], makes: type[Record], *, version: int = 1, reads: tuple[str, ...] = (),
          settings: Callable[[Settings], dict] = lambda s: {}, data: Callable[[Settings, Any], dict] = lambda s, t: {},
          options: Callable[[Settings], dict] = lambda s: {}, when: Callable[[Settings], bool] = lambda s: True):
    """Declares the function below it as a stage, named after it, and adds it to registry (in order)."""
    def declare(fn: Callable) -> Callable:
        registry[fn.__name__] = Stage(fn.__name__, fn, makes, version, reads, settings, data, options, when)
        return fn
    return declare


@dataclass(frozen=True)
class Node:
    """A stage as planned for one run: what changes its output (its settings, and the fingerprints of the files and
    cells-table columns it reads) and the keys of the stages it reads."""
    stage: str
    version: int
    settings: dict[str, Any]
    data: dict[str, Any] = field(default_factory=dict)
    inputs: dict[str, str] = field(default_factory=dict)       # input name -> its key

    @property
    def key(self) -> str:
        text = json.dumps([self.stage, self.version, self.settings, self.data, self.inputs], sort_keys=True,
                          default=str)
        return f"{self.stage}-{hashlib.sha1(text.encode()).hexdigest()[:10]}"

    @classmethod
    def of(cls, st: Stage, s: Settings, table: Any, earlier: dict[str, "Node"]) -> "Node":
        """The stage for a run with settings s and cells table `table`, given the nodes of the stages before it (a
        stage it reads that the run does not have is left out)."""
        return cls(st.name, st.version, st.settings(s), st.data(s, table),
                   {r: earlier[r].key for r in st.reads if r in earlier})


class Store:
    """The checkpoint store's folder (module docstring)."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def folder(self, key: str) -> Path:
        return self.root / key.split("-")[0] / key

    def done(self, key: str) -> bool:
        return (self.folder(key) / "done").exists()

    def start(self, node: Node) -> Path:
        """An empty folder to write the stage's outputs into (finish moves it into place)."""
        part = self.folder(node.key).with_name(node.key + ".part")
        if part.exists():
            shutil.rmtree(part)                      # left by an interrupted run: redone from the start
        part.mkdir(parents=True)
        return part

    def finish(self, node: Node, part: Path, resources: dict | None = None) -> None:
        """Moves the stage's outputs into place; node.json records what it is and, given, what it cost
        (resources.Monitor: wall time, CPU time, peak memory)."""
        record = {"stage": node.stage, "key": node.key, "settings": node.settings, "data": node.data,
                  "inputs": node.inputs}
        if resources:
            record["resources"] = resources
        (part / "node.json").write_text(json.dumps(record, indent=1, default=str) + "\n")
        (part / "done").write_text("")
        final = self.folder(node.key)
        if final.exists():
            shutil.rmtree(final)
        os.replace(part, final)

    def resources(self, key: str) -> dict | None:
        """What a finished stage cost when it was made (None if not recorded)."""
        f = self.folder(key) / "node.json"
        return json.loads(f.read_text()).get("resources") if f.exists() else None

    def clean(self, keep: set[str]) -> list[str]:
        """Removes every stage folder whose key is not in `keep`, and every unfinished <key>.part folder whatever its
        key (an unfinished stage is always made again from the start, so its folder is never used); returns the
        removed folders' names. Files that are not stage folders are left alone."""
        removed = []
        if not self.root.exists():
            return removed
        for stage in self.root.iterdir():
            if not stage.is_dir():
                continue
            for f in stage.iterdir():
                if f.is_dir() and (f.name.endswith(".part") or f.name not in keep):
                    shutil.rmtree(f)
                    removed.append(f.name)
        return removed
