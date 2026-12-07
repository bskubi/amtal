"""The package's layers (ARCHITECTURE.md): a module may import from its own layer or lower ones, never higher, so
each layer can be read without the ones above it. Every import counts, including those inside functions."""
import ast
import re
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "src" / "template_mc"
LAYERS = {                      # top-level name under template_mc -> layer
    "util": 0,
    "io": 1, "regions": 1,      # reading and writing; the region builders only read and write files
    "method": 2,
    "pipeline": 3, "run_reader": 3, "spec": 3,
    "judge": 4,
    "explore": 5, "setup": 5,
    "cli": 6,
}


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
