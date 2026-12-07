"""The package's layers (ARCHITECTURE.md): a module may import from its own layer or lower ones, never higher, so
each layer can be read without the ones above it. Every import counts, including those inside functions."""
import ast
import re
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "src" / "template_mc"
LAYERS = {                      # top-level name under template_mc -> layer
    "util": 0,
    "io": 1, "regions": 1,      # reading and writing; the region builders only read and write files
    "method": 2,                # the maths
    "calls": 3,                 # the cells' calls: h5 tables read, the calls cache
    "stages": 4, "pipeline": 4, "run_folder": 4, "run_reader": 4, "spec": 4,
    "judge": 5,
    "explore": 6, "setup": 6,
    "cli": 7,
}
# method/ is the maths: it reads no files and knows no stages. From the package it may import its own modules,
# util.numerics, and these names only (plain records, a column name, pure helpers):
METHOD_MAY_IMPORT = {"template_mc.io.settings": {"Design", "Tree"}, "template_mc.io.cells": {"LEARNS"},
                     "template_mc.io.reference": {"PerCG", "labels_of_cgs"}}
# ... and, until the passes over bins and cells share one helper, the worker pool in these two modules
METHOD_USES_WORKERS = {"templates.py", "embedding.py"}
METHOD_NOT = {"h5py", "pathlib", "os", "shutil", "json", "tomllib"}    # no files, no folders


def layer_of(module: str) -> int:
    """The layer of a dotted module path under template_mc (e.g. template_mc.judge.metrics -> 4)."""
    top = module.split(".")[1] if module.startswith("template_mc.") else module
    assert top in LAYERS, f"{module}: no layer for {top!r}; add it to LAYERS and ARCHITECTURE.md"
    return LAYERS[top]


def imports(path: Path) -> list[str]:
    """The template_mc modules a file imports (from X import y: X.y when y is a module, else X)."""
    out = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("template_mc"):
            if node.module == "template_mc":
                out += [f"template_mc.{a.name}" for a in node.names]
            else:
                out.append(node.module)
        elif isinstance(node, ast.Import):
            out += [a.name for a in node.names if a.name.startswith("template_mc.")]
    return out


def test_every_module_has_a_layer_and_imports_none_above_it() -> None:
    upward = []
    for path in PKG.rglob("*.py"):
        rel = path.relative_to(PKG).with_suffix("")
        if rel.parts == ("__init__",):
            continue
        name = "template_mc." + ".".join(p for p in rel.parts if p != "__init__")
        mine = layer_of(name)
        for imported in imports(path):
            if imported != "template_mc" and layer_of(imported) > mine:
                upward.append(f"{name} (layer {mine}) imports {imported} (layer {layer_of(imported)})")
    assert not upward, "\n".join(upward)


def test_architecture_lists_every_module() -> None:
    """ARCHITECTURE.md's module table names every module of the package, and no module that is gone."""
    text = (PKG.parents[1] / "ARCHITECTURE.md").read_text()
    listed = set(re.findall(r"^\| `([\w/]+\.py)` \|", text, re.M))
    actual = {str(p.relative_to(PKG)) for p in PKG.rglob("*.py") if p.name != "__init__.py"}
    assert listed == actual, f"missing: {sorted(actual - listed)}; gone: {sorted(listed - actual)}"


def test_method_is_maths_only() -> None:
    """method/ imports no file or folder modules and, from the package, only its own modules, util.numerics and the
    few names of METHOD_MAY_IMPORT."""
    bad = []
    for path in (PKG / "method").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import) else
                     [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            for name in names:
                if name.split(".")[0] in METHOD_NOT:
                    bad.append(f"{path.name} imports {name}")
                if not name.startswith("template_mc") or name.startswith(("template_mc.method", "template_mc.util.numerics")):
                    continue
                if name == "template_mc.util.workers" or (name == "template_mc.util" and path.name in METHOD_USES_WORKERS):
                    if path.name not in METHOD_USES_WORKERS:
                        bad.append(f"{path.name} imports the worker pool")
                    continue
                imported = {a.name for a in node.names} if isinstance(node, ast.ImportFrom) else set()
                if not imported or not imported <= METHOD_MAY_IMPORT.get(name, set()):
                    bad.append(f"{path.name} imports {sorted(imported) or name} from {name}")
    assert not bad, "\n".join(bad)
