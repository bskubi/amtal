"""The command line: template-mC COMMAND SETTINGS [options]. Every command reads the settings file first.

    template-mc init --metadata META --h5 COL (--barcode COL | --dataset COL) --reference REF --out FOLDER
                                   a new project: its cells table and a commented settings file (init.py)
    template-mc check SETTINGS     everything a run needs, checked before anything long starts (check.py)
    template-mc run SETTINGS       every stage not yet in the store, then the run folder (pipeline.py)
    template-mc status SETTINGS    each stage's key and whether it is done
    template-mc clean SETTINGS     removes the store folders that nothing in the settings' runs folder refers to
                                   (stage_keys)
    template-mc tree SETTINGS      only the feature tree (the same stage the run uses), and its genome-browser files
                                   (browser.py) in runs/<name>/tree, or --out; needs no cells table
    template-mc plot SETTINGS      UMAP plots of a finished run, one per [outputs] umap_colors column (or --columns)
    template-mc split SETTINGS --out NEW.tsv   a copy of the cells table with split and fold made by rules: groups
                                   kept whole, units held out, strata covered, folds balanced (splits.py)
    template-mc sweep SETTINGS     every [sweep] variant (slow choices, each with the whole fast grid), run and
                                   judged in order (sweep.py): --plan lists them and the new model fits they need,
                                   --trees-only builds only the tree choices' trees, --full VARIANT ... reruns those
                                   variants on all cells, each with its seed copies
    template-mc benchmark SETTINGS every judged run (base, seed copies, sweep variants; each with its partition
                                   twins) made if missing, then judged by the same metrics ([benchmark];
                                   benchmark.py); --list lists the metrics
    template-mc split-cells SETTINGS   test cells split into half-cells, and how close the halves land
                                   (half_cells.py; on a finished run)
    template-mc attribute SETTINGS --chunks ...   which chunks of the genome each cell's place comes from
                                   (attribute.py; on a finished run)
    template-mc holdout SETTINGS   the holdout cells judged once, on all cells (holdout.py): asks to confirm, and
                                   <runs>/HOLDOUT_SPENT.json blocks it from running again
    template-mc export SETTINGS    this run as a method folder (embedding, seed copies, twins, region embeddings,
                                   half-cells, resources), the layout other methods' results use (compare.py)
    template-mc collect SETTINGS DIR ... --base NAME --out OUT   method folders judged by the same metrics on the
                                   same cells: benchmarks, categories, similarity, resources, UMAPs (compare.collect)
    template-mc compare SETTINGS   other embedding methods ([compare]) judged by the same metrics on the same cells,
                                   and their similarity (compare.py); --export DIR: what another method needs
    template-mc atlas SETTINGS     the sweep's headway atlas: every judged run and compared method in one page
                                   (atlas.py); also remade after sweep, benchmark, holdout and compare
    template-mc leiden SETTINGS    Leiden clustering of one chosen embedding over the [leiden] grid: labels, a
                                   summary per combination, UMAPs (leiden.py); --embedding METHOD_FOLDER for another

Each command is a function cmd_<name>(settings, args, log), registered with its parser in main.
"""
import argparse
import json
import time
from pathlib import Path

import polars as pl

from template_mc import pipeline
from template_mc.io.settings import Settings, load


# ---- the commands ----------------------------------------------------------------------------------------------------
def cmd_run(s: Settings, a: argparse.Namespace, log) -> None:
    from template_mc.judge import benchmark
    benchmark.run_and_judge(pipeline.Context(s, log=log))


def cmd_status(s: Settings, a: argparse.Namespace, log) -> None:
    for name, (key, done) in pipeline.status(pipeline.Context(s, log=log)).items():
        print(f"{name:18s} {key:28s} {'done' if done else 'to do'}")


def stage_keys(runs: Path) -> set[str]:
    """The store keys something in the runs folder refers to, which clean keeps: every run folder's stages
    (<run>/run.json), every plain sweep's variants (<name>__sweep/sweep.json), every --trees-only sweep's trees
    (<name>__sweep/trees.json) and every tree whose browser files are in a run folder (<run>/tree/tree_key.txt,
    written by template-mc tree and by --trees-only; a tree exported with tree --out elsewhere is not seen)."""
    keep = set()
    for f in runs.glob("*/run.json"):
        keep |= set(json.loads(f.read_text())["stages"].values())
    for f in [*runs.glob("*/sweep.json"), *runs.glob("*/trees.json")]:
        for v in json.loads(f.read_text())["variants"].values():
            keep |= set(v["stages"].values())
    for f in runs.glob("*/tree/tree_key.txt"):
        keep.add(json.loads(f.read_text())["tree"])
    return keep


def cmd_clean(s: Settings, a: argparse.Namespace, log) -> None:
    keep = stage_keys(s.run.runs)
    removed = pipeline.Store(s.run.store).clean(keep)
    log(f"removed {len(removed)} store folders; kept {len(keep)} referred to by the runs folder")


def cmd_tree(s: Settings, a: argparse.Namespace, log) -> None:
    stage = pipeline.build_tree(s, log=log)
    out = a.out or s.run.runs / s.run.name / "tree"
    pipeline.export_tree(s, pipeline.tree_node(s), stage, out, genome=a.genome or s.data.genome,
                         chrom_sizes_file=a.chrom_sizes, log=log)


def cmd_plot(s: Settings, a: argparse.Namespace, log) -> None:
    from template_mc.io import plots
    folder = s.run.runs / s.run.name
    columns = a.columns or list(s.outputs.umap_colors)
    assert columns, "plot: name columns with --columns or [outputs] umap_colors"
    table = pl.read_csv(folder / "cells.tsv", separator="\t", infer_schema_length=100_000)
    for p in plots.umap_panels(table, columns, a.out or folder / "umap", s.run.name, s.design.split, s.run.seed):
        log(f"wrote {p}")


def cmd_split(s: Settings, a: argparse.Namespace, log) -> None:
    from template_mc.setup import splits
    splits.run(s, a.out, a.group, a.holdout, a.holdout_by, a.test, a.stratify, a.balance, a.seed, log=log)


def cmd_sweep(s: Settings, a: argparse.Namespace, log) -> None:
    from template_mc.judge import sweep
    if a.plan:
        print(sweep.plan_text(s))
    elif a.full:
        from template_mc.judge import benchmark
        benchmark.full(s, a.full, log=log)
        refresh_atlas(s, log)
    else:
        sweep.run(s, trees_only=a.trees_only, genome=a.genome, log=log, browser=not a.no_browser)
        if not a.trees_only and s.benchmark is not None:
            refresh_atlas(s, log)


def cmd_benchmark(s: Settings, a: argparse.Namespace, log) -> None:
    from template_mc.judge import benchmark
    from template_mc.judge import metrics
    if not a.list:
        benchmark.run(s, log=log)
        refresh_atlas(s, log)
        return
    print(metrics.__doc__)
    print("The metrics these settings judge by (category [group] name):")
    for d in sorted(benchmark.declared(s), key=lambda d: d["category"]):
        within = ", ".join(d["within"]) or "-"
        print(f"  {d['category']} [{d['group']}] {d['name']}: within {within}; relation {d['relation']}; "
              f"target {d['target']}" + (f"; table {d['table']}" if d["table"] != "cells" else ""))


def cmd_split_cells(s: Settings, a: argparse.Namespace, log) -> None:
    from template_mc.judge import half_cells
    b = s.benchmark
    blocks = tuple(a.blocks or (b.split_cells if b and b.split_cells else half_cells.DEFAULT_BLOCKS))
    n = a.cells if a.cells is not None else (b.split_cells_n if b else 5000)
    half = half_cells.run(s, blocks, n, a.seed, log=log)
    table = half_cells.judge(s, half, log=log)
    with pl.Config(tbl_rows=200, fmt_str_lengths=80):
        print(table.filter(~table["metric"].str.ends_with("observed")).drop("note"))


def cmd_attribute(s: Settings, a: argparse.Namespace, log) -> None:
    from template_mc.judge import attribute
    res = attribute.decompose(s, a.chunks, a.by, a.out, log=log)
    print(res["dataset"].sort("observed_share", descending=True))


def cmd_holdout(s: Settings, a: argparse.Namespace, log) -> None:
    from template_mc.judge import holdout
    holdout.run(s, a.variant, a.confirm, log=log)
    refresh_atlas(s, log)


def cmd_export(s: Settings, a: argparse.Namespace, log) -> None:
    from template_mc.judge import compare
    compare.export_ours(s, a.out or s.run.runs / s.run.name / "method", log=log)


def cmd_collect(s: Settings, a: argparse.Namespace, log) -> None:
    from template_mc.judge import compare
    compare.collect(s, [compare.read_method_folder(f) for f in a.folders], a.out, a.base, log=log)


def cmd_compare(s: Settings, a: argparse.Namespace, log) -> None:
    from template_mc.judge import compare
    if a.export:
        compare.export(s, a.export, log=log)
    else:
        compare.run(s, log=log)
        refresh_atlas(s, log)


def cmd_atlas(s: Settings, a: argparse.Namespace, log) -> None:
    from template_mc.explore import atlas
    atlas.build(s, a.compare or [], a.out, log=log)


def refresh_atlas(s: Settings, log) -> None:
    """After a command that judged runs: the sweep's headway atlas made again from every result on disk
    (atlas.py), when headway is installed. A failure to make it is reported and does not fail the command."""
    from template_mc.explore import atlas
    try:
        atlas.build_if_possible(s, log=log)
    except Exception as e:                       # the judging itself is done and on disk
        log(f"atlas: not made: {e!r}; run template-mc atlas SETTINGS to see why")


def cmd_leiden(s: Settings, a: argparse.Namespace, log) -> None:
    from template_mc.explore import leiden
    leiden.run(s, a.embedding, a.out, log=log)


# ---- the parser ------------------------------------------------------------------------------------------------------
def parser() -> argparse.ArgumentParser:
    """The argument parser: one subcommand per command, each with its function as `run`."""
    ap = argparse.ArgumentParser(prog="template-mc", description=(__doc__ or "").split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def command(name: str, run, text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=text, description=text)
        p.add_argument("settings", type=Path)
        p.set_defaults(run=run)
        return p

    from template_mc.setup import init as init_module
    p = sub.add_parser("init", help="a new project's cells table and settings file, from a metadata table and the h5 "
                                    "files (init.py)", description=(init_module.__doc__ or "").split("\n\n")[0])
    init_module.add_arguments(p)
    command("check", None, "check everything a run needs before starting it: files, cells table, a sample of h5 "
                           "files, the position base, the design, region sets and benchmark roles (check.py)")
    command("run", cmd_run, "every stage not yet in the store, then the run folder")
    command("status", cmd_status, "each stage's key and whether it is done")
    command("clean", cmd_clean, "remove the store folders that nothing in this settings file's runs folder refers "
                                "to: run folders, sweep records, trees in run folders (run folders elsewhere that "
                                "share the store are not seen)")
    p = command("tree", cmd_tree, "build only the feature tree and write it for genome browsers")
    p.add_argument("--out", type=Path, help="folder for the browser files (default: runs/<name>/tree)")
    p.add_argument("--genome", help="genome name for the track hub and IGV session, e.g. hg38 or mm10 "
                                    "(default: [data] genome)")
    p.add_argument("--chrom-sizes", type=Path,
                   help="chromosome sizes (two columns) for the bigBeds (default: [data] chrom_sizes, else the "
                        "reference's sizes, else each chromosome's last CG + 2)")
    p = command("plot", cmd_plot, "UMAP plots of a finished run, one per cells.tsv column (plots.py)")
    p.add_argument("--columns", nargs="+", help="cells.tsv columns to colour by, each optionally with :continuous "
                                                "or :categorical and :linear or :log, e.g. calls:log (default: "
                                                "[outputs] umap_colors)")
    p.add_argument("--out", type=Path, help="folder (default: runs/<name>/umap)")
    p = command("split", cmd_split, "write a copy of the cells table with split and fold columns (splits.py)")
    p.add_argument("--out", type=Path, required=True, help="the new cells table (the settings' is never changed)")
    p.add_argument("--group", help="a column whose cells always share split and fold (e.g. well); default: each "
                                   "cell alone")
    p.add_argument("--holdout", type=float, default=0.0, help="the share of units (or groups) held out")
    p.add_argument("--holdout-by", help="hold out whole values of this column (e.g. embryo, donor)")
    p.add_argument("--test", type=float, default=0.0, help="the share of each stratum's cells in test groups")
    p.add_argument("--stratify", nargs="*", help="columns every split should cover (default: [design] keep; the "
                                                 "option with no columns: no strata)")
    p.add_argument("--balance", nargs="*", help="columns whose every combination needs train cells in both folds "
                                                "(default: [design] keep and remove; the option with no columns: "
                                                "balanced over all cells only)")
    p.add_argument("--seed", type=int, default=0)
    p = command("sweep", cmd_sweep, "every [sweep] variant, run and judged in order (sweep.py)")
    p.add_argument("--plan", action="store_true",
                   help="list the variants in order, with the new slow stages each needs")
    p.add_argument("--trees-only", action="store_true", help="build only each tree choice's tree and browser files")
    p.add_argument("--genome", help="with --trees-only: genome name for the browser files (default: [data] genome)")
    p.add_argument("--no-browser", action="store_true", help="with --trees-only: no browser files, only the trees")
    p.add_argument("--full", nargs="+", metavar="VARIANT", help="rerun these variants (as variants.tsv names them) on "
                                                                "all cells, each with a seed copy, against the base")
    p = command("benchmark", cmd_benchmark, "judge every run the same way ([benchmark] in the settings)")
    p.add_argument("--list", action="store_true", help="list the metrics these settings judge by, and how they work")
    p = command("split-cells", cmd_split_cells, "split test cells into half-cells and judge how close the halves "
                                                "land (half_cells.py; on a finished run)")
    p.add_argument("--blocks", nargs="+", default=None, help="cg, window and/or bp sizes (default: [benchmark] "
                                                               "split_cells, else cg window 1000 10000 100000)")
    p.add_argument("--cells", type=int, default=None, help="test cells split (default: [benchmark] split_cells_n, "
                                                           "else 5000)")
    p.add_argument("--seed", type=int, default=0)
    p = command("attribute", cmd_attribute, "which chunks of the genome each cell's place comes from (attribute.py; "
                                            "on a finished run)")
    p.add_argument("--chunks", nargs="+", required=True, help="chromosomes, a tile size in bp, or BED files")
    p.add_argument("--by", choices=["label", "file"], default="label", help="BED chunks: one per label or per file")
    p.add_argument("--out", type=Path)
    p = command("holdout", cmd_holdout, "judge the holdout cells once, on all cells, for the base and a chosen "
                                        "variant (holdout.py); asks for confirmation and records that it was spent")
    p.add_argument("--variant", help="the chosen [sweep] variant (default: the base only)")
    p.add_argument("--confirm", help='"spend the holdout", for running without a terminal to type it in')
    p = command("export", cmd_export, "this run as a method folder: embedding, seed copies, twins, region "
                                      "embeddings, half-cells, resources (compare.export_ours)")
    p.add_argument("--out", type=Path, help="default: runs/<name>/method")
    p = command("collect", cmd_collect, "judge method folders on the same cells and compare them (compare.collect)")
    p.add_argument("folders", nargs="+", type=Path, help="method folders (method.json + files)")
    p.add_argument("--base", required=True, help="the method the others are compared with (its name)")
    p.add_argument("--out", type=Path, required=True)
    p = command("compare", cmd_compare, "other embedding methods judged by the same metrics ([compare]; compare.py)")
    p.add_argument("--export", type=Path, help="write what another method needs into this folder, and stop")
    p = command("atlas", cmd_atlas, "the sweep's headway atlas: every judged run and compared method, with their "
                                    "results, in one page (atlas.py)")
    p.add_argument("--compare", nargs="+", type=Path, help="comparison results to include: embedcompare output "
                                                           "folders (or their results/), beside runs/<name>__compare")
    p.add_argument("--out", type=Path, help="default: runs/<name>__atlas")
    p = command("leiden", cmd_leiden, "Leiden clustering of one chosen embedding over the [leiden] grid (leiden.py)")
    p.add_argument("--embedding", type=Path, help="a method folder (default: this run's, runs/<name>/method)")
    p.add_argument("--out", type=Path, help="default: runs/<name>/leiden")
    return ap


def check_options(ap: argparse.ArgumentParser, a: argparse.Namespace) -> None:
    """Rejects option combinations that would be silently ignored."""
    if a.cmd == "split" and a.holdout_by and not a.holdout:
        ap.error("split: --holdout-by goes with --holdout (the share of units held out)")
    if a.cmd == "sweep":
        if (a.genome or a.no_browser) and not a.trees_only:
            ap.error("sweep: --genome and --no-browser go with --trees-only")
        if sum(bool(x) for x in (a.plan, a.full, a.trees_only)) > 1:
            ap.error("sweep: --plan, --full and --trees-only are separate tasks; give one")


def main() -> None:
    ap = parser()
    a = ap.parse_args()
    if a.cmd == "init":                      # no settings file yet
        from template_mc.setup import init as init_module
        init_module.main(a)
        return
    if a.cmd == "check":                     # reads the settings itself, so a file that does not load is reported
        from template_mc.setup import check
        raise SystemExit(1 if check.run(a.settings).count("FAIL") else 0)
    check_options(ap, a)
    settings = load(a.settings)
    start = time.time()

    def log(text: str) -> None:
        print(f"[{time.time() - start:7.0f} s] {text}", flush=True)

    a.run(settings, a, log)


if __name__ == "__main__":
    main()
