"""A run: its stages planned from the settings, each made unless the store already holds it, then its run folder.

    ctx = Context(settings)          # the settings, the store, the cells table
    nodes = plan(ctx.s, ctx.cells)   # every stage's key (store.Node), in order
    run(ctx)                         # each stage not yet in the store made, then the run folder written

The stages themselves, with what each reads and which settings change it, are declared in stages.py; this module
only plans and makes them, and knows nothing of what they compute. A stage's key (plan) holds exactly what changes
its output: its settings, the keys of the stages it reads, and fingerprints of the files and cells-table columns it
reads. run_folder.py writes the run folder (<runs>/<name>/) from the finished stages.
"""
import time
from collections.abc import Callable
from pathlib import Path

import polars as pl

from template_mc import run_folder
from template_mc.io.settings import Settings
from template_mc.io.store import Node, Record
from template_mc.stages import STAGES, Context, settings_of
from template_mc.util.resources import Monitor

__all__ = ["Context", "plan", "tree_node", "make_stage", "build_tree", "status", "check_sizes", "run", "outputs"]


def plan(s: Settings, table: pl.DataFrame | None) -> dict[str, Node]:
    """Every stage's node for a run with settings s, by stage name, in the stages' order. table: the cells table as
    cells.read gives it (None plans only the stages before the first that reads it: the tree)."""
    nodes: dict[str, Node] = {}
    for name, st in STAGES.items():
        if st.when(s):
            if table is None and name != "tree":
                break
            nodes[name] = Node.of(st, s, table, nodes)
    return nodes


def tree_node(s: Settings) -> Node:
    """The tree stage's node: its key depends on the tree settings, its sources' files and the reference CGs, never
    on the cells, so template-mc tree and template-mc run share it."""
    assert s.tree is not None, f"{s.path}: no [tree] section"
    return plan(s, None)["tree"]


def outputs[R: Record](ctx: Context, nodes: dict[str, Node], name: str, kind: type[R]) -> R:
    """A finished stage's outputs, as its Record (kind: the Record class its declaration names)."""
    assert STAGES[name].makes is kind, f"stage {name} makes {STAGES[name].makes.__name__}, not {kind.__name__}"
    return kind.open(ctx.store.folder(nodes[name].key))


def make_stage(ctx: Context, name: str, node: Node) -> dict | None:
    """One stage, unless the store holds it: made into the store; returns what it cost (resources.Monitor), or None
    if it was made before. Its function gets the Records of the stages it reads and its own settings (stages.py)."""
    if ctx.store.done(node.key):
        ctx.log(f"{name}: done before ({node.key})")
        return None
    st = STAGES[name]
    inputs = {r: STAGES[r].makes.open(ctx.store.folder(key)) for r, key in node.inputs.items()}
    out = ctx.store.start(node)
    with Monitor() as m:
        made = st.fn(ctx, settings_of(st, ctx.s), out, **inputs)
        if made is not None:
            made.save(out)
    ctx.store.finish(node, out, m.result)
    ctx.log(f"{name}: done in {m.result['wall_s']:.0f} s, peak {m.result['peak_rss_gb']} GB ({node.key})")
    return m.result


def build_tree(s: Settings, log=print) -> Path:
    """The tree stage alone (template-mc tree): made into the store unless made before; returns its folder."""
    ctx = Context(s, log=log, read_cells=False)
    node = tree_node(s)
    make_stage(ctx, "tree", node)
    return ctx.store.folder(node.key)


def status(ctx: Context) -> dict[str, tuple[str, bool]]:
    """Each stage's key and whether the store holds it."""
    return {name: (n.key, ctx.store.done(n.key)) for name, n in plan(ctx.s, ctx.cells).items()}


def check_sizes(ctx: Context) -> None:
    """Stops before any stage when k-means could not run: the pseudogroups and the clusters are fitted on the train
    cells the method learns from, so neither number may exceed them."""
    method, train = ctx.s.method, int(ctx.learns.sum())
    for name, k in (("pseudogroups", method.pseudogroups), ("clusters", ctx.s.outputs.clusters)):
        assert k <= train, (f"[method] {name} = {k}, but the run has only {train:,} train cells to fit them on; "
                            f"set {name} to at most that")


def run(ctx: Context, judge: Callable[[Settings, Callable], object] | None = None) -> dict[str, Node]:
    """Every stage not yet in the store, in order; then the run folder, the tree's browser files and, given judge
    (benchmark.run_and_judge passes benchmark.judge), the judging, timed into resources.tsv. The pipeline itself
    never imports the judging code. Returns the stages' nodes."""
    nodes = plan(ctx.s, ctx.cells)
    check_sizes(ctx)
    start = time.time()
    made: dict[str, dict] = {}                         # stage -> what it cost, for the stages made now
    for name, node in nodes.items():
        cost = make_stage(ctx, name, node)
        if cost is not None:
            made[name] = cost
    run_folder.write_run(ctx, nodes)
    run_folder.write_resources(ctx, nodes, made)
    if "tree" in nodes:
        run_folder.export_tree(ctx.s, nodes["tree"], ctx.store.folder(nodes["tree"].key),
                               ctx.s.run.runs / ctx.s.run.name / "tree", genome=ctx.s.data.genome, log=ctx.log)
    if judge is not None:                           # judged as the settings say: every metric, partition twins too
        with Monitor() as m:
            judge(ctx.s, ctx.log)
        run_folder.write_resources(ctx, nodes, made, {"judge": m.result})
    ctx.log(f"run {ctx.s.run.name}: {time.time() - start:.0f} s")
    return nodes
