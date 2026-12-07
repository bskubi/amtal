"""A tour of a run (pipeline.py, io/store.py): the stages planned with keys, made into the checkpoint store, the run
folder written; then a second run with one setting changed, which remakes only the stages that setting reaches.
Start it with TestLens's "Start tour"; under plain pytest it checks that every step still happens (it is skipped if
the testlens_tour package is not installed)."""
import dataclasses

import pytest

import fake
from template_mc import pipeline, run_folder
from template_mc.io.settings import load

tour_package = pytest.importorskip("testlens_tour")
chart = tour_package.chart

FLOW = """
flowchart LR
  settings[settings file and cells table] --> plan[plan: every stage's key]
  plan --> store{already in the store?}
  store -->|no| make[make it into the store]
  store -->|yes| reuse[reuse it]
  make --> folder[the run folder]
  reuse --> folder
"""


@pytest.mark.example
def test_tour_of_a_run(tour, tmp_path):
    settings = load(fake.make(tmp_path, n_cells=96))       # tests/fake.py: a small fake atlas on disk
    settings = dataclasses.replace(settings, run=dataclasses.replace(settings.run, workers=1))
    stricter = dataclasses.replace(settings, method=dataclasses.replace(settings.method, agreement_min=0.5),
                                   run=dataclasses.replace(settings.run, name="strict"))

    tour.intro("template-mc run SETTINGS goes through the method's stages in order: breaks, calls, region_counts, "
               "region_embedding, pseudogroups, profiles, model, coefficients, embedding, clusters (ARCHITECTURE.md "
               "lists what each makes). Every stage's output is kept in the checkpoint store, a folder per stage "
               "named by its key, so a later run with other settings reuses every stage they do not reach. Here a "
               "small fake atlas (96 cells, tests/fake.py) is run twice: once as it is, then with a stricter "
               "agreement_min.")
    tour.diagram("flow", FLOW)
    tour.when(pipeline.plan, returns=True, at="flow:plan",
              say="plan gives every stage a node: the settings that change its output (agreement_min and "
                  "max_templates for model), fingerprints of the files it reads, and the keys of the stages it reads "
                  "from. The key is a hash of all that, e.g. {returned[model].key} for model. A stage's key changes "
                  "when anything it depends on changes, including an earlier stage's key.")
    tour.when(pipeline.make_stage, sets="out", at="flow:make", show=["name", "out"],
              say="make_stage looks up the key in the store. The store is empty, so stage {name} is made. It writes "
                  "into <key>.part/ (out), which is renamed to <key>/, with a file 'done' in it, only once the stage "
                  "has finished; so a stage interrupted half way never looks finished, and is made again from the "
                  "start next time. node.json beside its outputs records its settings, inputs and what it cost.")
    tour.when(run_folder.write_run, returns=True, at="flow:folder", show=["returned"],
              say="After the last stage, the run folder runs/<name>/ is written: cells.tsv (the cells table plus every "
                  "cell's results: status, calls, level, axis1, axis2, ..., cluster), templates.tsv, region_sets.tsv, summary.txt, run.json (the "
                  "settings and every stage's key) and stages/, links into the store.")
    tour.when(pipeline.plan, returns=True, at="flow:plan",
              say="Second run, with agreement_min 0.5. The stages before model keep their keys (profiles: "
                  "{returned[profiles].key}, as before); model's key is new ({returned[model].key}), and so is the key "
                  "of every stage that reads from model.")
    tour.when(pipeline.make_stage, returns=True, at="flow:reuse", show=["name", "returned"],
              say="Stage {name} is in the store already: it is reused (make_stage returns None, nothing made), and the "
                  "log says 'done before'. So are calls, region_counts, region_embedding, pseudogroups and profiles.")
    tour.when(pipeline.make_stage, sets="out", at="flow:make", show=["name"],
              say="The first stage the change reaches, {name}, is made, and after it coefficients, embedding and "
                  "clusters. A sweep of a late setting therefore costs only its late stages.")

    logs: list[str] = []
    first = pipeline.run(pipeline.Context(settings, log=logs.append))
    second = pipeline.run(pipeline.Context(stricter, log=logs.append))
    for name in ("breaks", "calls", "region_counts", "region_embedding", "pseudogroups", "profiles"):
        assert first[name].key == second[name].key and f"{name}: done before ({first[name].key})" in logs
    for name in ("model", "coefficients", "embedding", "clusters"):
        assert first[name].key != second[name].key
    assert (tmp_path / "runs" / "strict" / "cells.tsv").exists()
