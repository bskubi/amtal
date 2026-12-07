"""The holdout: judging the final choice once, on cells no decision has seen.

    template-mc holdout SETTINGS [--variant NAME] [--confirm "spend the holdout"]

Every other command judges test cells, and a sweep chooses among many variants by those judgements; the winner's
test-cell values are therefore biased upward (it won partly by luck). The holdout cells have been embedded by every
run but never judged. Judging them once, for the base and the chosen variant, gives values no choice was fitted to.
That works once: as soon as holdout results are seen, any further change made because of them makes the holdout cells
one more set of cells the choice was fitted to.

So the holdout is spent deliberately:
  - only on all cells: the base and the variant (a [sweep] variant, as variants.tsv or --full names it; without
    --variant only the base) on all cells, each with its seed copies ([benchmark] seed_copies; made if missing):
    the same runs as sweep --full (benchmark.full_runs)
  - only after confirmation: the consequences are printed, and the command goes on only when "spend the holdout" is
    typed (or given as --confirm, which must then be exactly that text). Without a terminal and without --confirm it
    stops untouched
  - only once: <runs>/HOLDOUT_SPENT.json records when, by which settings and for which runs it was spent, before
    any result exists; while it exists, the command refuses. Deleting it is your decision; the file says what doing
    so means. When the judging ends, the record gets each run's status and the outcome: "done" when every run was
    judged, "finished with failures" otherwise, or "stopped: <error>" if the judging itself stopped.

Judging the holdout: every [benchmark] metric with evaluate = holdout and pool = the settings' pool plus holdout,
written to each run's benchmarks_holdout/ (and split_cells_holdout/: half-cells of holdout cells), never over its
test-cell results; runs/<name>__holdout/ has summary.tsv, categories.tsv (the variant against the base, each run's
noise from its seed copies' holdout values) and variants.tsv.
"""
import dataclasses
import json
import sys
import time
from pathlib import Path

import polars as pl

from template_mc.judge import benchmark

from template_mc.io import cells as C
from template_mc.io.settings import Settings

CONFIRM = "spend the holdout"
MARKER = "HOLDOUT_SPENT.json"


def marker(s: Settings) -> Path:
    """The record that the holdout was spent: <runs>/HOLDOUT_SPENT.json."""
    return s.run.runs / MARKER


def consequences(s: Settings, runs: list[str], holdout_cells: int) -> str:
    """The text printed before asking for confirmation: what spending the holdout means."""
    return "\n".join([
        f"You are about to judge the {holdout_cells:,} holdout cells, once, for: {', '.join(runs)}.",
        "",
        "What this spends:",
        "  - The holdout cells are the only cells no decision has been fitted to. After you see their results,",
        "    they no longer are: if any result here changes what you do next (another variant, another setting,",
        "    a second look), the holdout becomes one more set of cells the choice was fitted to, and nothing",
        "    unbiased is left to judge the final choice with.",
        "  - Run this only when the choice is final, and report the holdout values whatever they show.",
        f"  - {marker(s)} records that the holdout was spent (when, by which settings, for which runs).",
        "    This command refuses to run while it exists. You can delete it; doing so does not unspend the holdout,",
        "    it only removes the record.",
        "",
        "The runs are made on all cells (each with its seed copies, for the floors) if they are not already.",
    ])


def as_holdout(r: Settings) -> Settings:
    """A run's settings for judging the holdout: the holdout cells judged, and the pool as the settings' [benchmark]
    pool plus the holdout cells. So the holdout cells join the pool: a holdout cell's neighbours can be other holdout
    cells, as a test cell's can be test cells."""
    assert r.benchmark is not None, f"{r.path}: the holdout is judged by [benchmark]: there is none"
    return dataclasses.replace(r, benchmark=dataclasses.replace(
        r.benchmark, evaluate=("holdout",), pool=tuple(dict.fromkeys([*r.benchmark.pool, "holdout"]))))


def run(s: Settings, variant: str | None = None, confirm: str | None = None, log=print, ask=None) -> Path:
    """The holdout's judging (module docstring); returns runs/<name>__holdout. confirm: the --confirm text (None:
    not given); ask: reads the typed answer (default input; tests pass their own)."""
    assert s.benchmark is not None, f"{s.path}: the holdout is judged by [benchmark]: there is none"
    m = marker(s)
    if m.exists():
        raise SystemExit(f"The holdout was already spent ({m}):\n{m.read_text()}\n"
                         "This command will not judge it again. If you decide to anyway, delete that file first; "
                         "deleting it removes the record, not the fact that the holdout has been seen.")
    if confirm is not None and confirm != CONFIRM:
        raise SystemExit(f'--confirm must be exactly "{CONFIRM}", not {confirm!r}: the holdout was not touched.')
    assert variant is None or s.sweep is not None, \
        f"--variant {variant!r} names a [sweep] variant: these settings have no [sweep]"
    # the runs, in the order they are judged: the base on all cells, its seed copies, then the variant and its own
    order = benchmark.full_runs(s, [variant] if variant is not None else [])
    base = order[0][0]
    names = [row["run"] for _, row in order if row["role"] in (benchmark.BASE, benchmark.VARIANT)]
    seeds = [row["run"] for _, row in order if row["role"] in (benchmark.SEED_FLOOR, benchmark.VARIANT_SEED)]
    cells = C.read(base)
    holdout_cells = int((cells[s.design.split].cast(pl.String) == "holdout").sum())
    assert holdout_cells > 0, f"{s.data.cells}: no holdout cells"
    log(consequences(s, names, holdout_cells))
    if confirm is None:
        if ask is None and not sys.stdin.isatty():
            raise SystemExit(f'Not confirmed: there is no terminal to type the confirmation in. To go on, run again '
                             f'with --confirm "{CONFIRM}". The holdout was not touched.')
        answer = (ask or input)(f'Type "{CONFIRM}" to go on (anything else stops): ')
        if answer.strip() != CONFIRM:
            raise SystemExit("Not confirmed: the holdout was not touched.")
    record = {"spent": time.strftime("%Y-%m-%d %H:%M:%S"), "settings": str(s.path), "cells table": str(s.data.cells),
              "holdout cells": holdout_cells, "runs": names, "seed copies": seeds,
              "status": "started", "results": str(s.run.runs / f"{s.run.name}__holdout"),
              "note": "Written by template-mc holdout. Deleting this file removes the record, not the fact that "
                      "the holdout results have been seen."}
    m.parent.mkdir(parents=True, exist_ok=True)
    m.write_text(json.dumps(record, indent=1) + "\n")         # spent from here on, whatever happens next

    try:
        described = benchmark.run_set(order, s.run.runs / f"{s.run.name}__holdout", log, judge_as=as_holdout,
                                      tag="_holdout")
    except BaseException as e:                                 # the record says the judging stopped, and why
        record["status"] = f"stopped: {e!r}"[:300]
        m.write_text(json.dumps(record, indent=1) + "\n")
        raise
    record["run status"] = {row["run"]: row["status"] for row in described}
    record["status"] = ("done" if all(row["status"] == "judged" for row in described)
                        else "finished with failures")
    m.write_text(json.dumps(record, indent=1) + "\n")
    return s.run.runs / f"{s.run.name}__holdout"
