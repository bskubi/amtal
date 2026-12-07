"""The checkpoint store: every stage's outputs in a folder named by its key, so a stage already done with the same
settings and inputs is never redone, and runs that agree up to a stage share its outputs.

A stage's key is a short hash of its name, its version (VERSIONS, raised when a code change changes its output), its
own settings, its inputs' keys and the fingerprints of the files it reads (pipeline.plan says what enters each).
Changing one setting changes the key of its stage and of every stage after it, nothing before. A file's fingerprint
is its resolved path, size and modification time, so moving a project, or copying input files without keeping their
modification times (cp without -p), changes the keys of the stages that read them and remakes those stages.

    <store>/<stage>/<key>/      a stage's outputs, with node.json (what it is and what it cost) and done (it finished)

A stage writes into <key>.part/ and renames it when finished, so a folder without `done` never looks finished; an
interrupted stage is made again from the start. A store has one writer at a time: two runs that share a store must
not make stages at the same time, and template-mc clean must not run while a run does.
"""
import hashlib
import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

VERSIONS = {"tree": 1, "breaks": 1, "calls": 1, "region_counts": 1, "region_embedding": 3, "pseudogroups": 2,
            "profiles": 1, "model": 2, "coefficients": 3, "embedding": 2, "clusters": 2}


def file_fingerprint(path: Path) -> dict[str, Any]:
    """What identifies a file's version without reading it: its path, size and modification time."""
    st = Path(path).stat()
    return {"path": str(Path(path).resolve()), "size": st.st_size, "mtime_ns": st.st_mtime_ns}


@dataclass(frozen=True)
class Node:
    """A stage as planned: its name, the settings and file fingerprints that change its output, and the keys of the
    stages it reads (pipeline.plan)."""
    stage: str
    settings: dict[str, Any]
    inputs: dict[str, str] = field(default_factory=dict)       # input name -> its key

    @property
    def key(self) -> str:
        text = json.dumps([self.stage, VERSIONS[self.stage], self.settings, self.inputs], sort_keys=True,
                          default=str)
        return f"{self.stage}-{hashlib.sha1(text.encode()).hexdigest()[:10]}"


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
        record = {"stage": node.stage, "key": node.key, "settings": node.settings, "inputs": node.inputs}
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
