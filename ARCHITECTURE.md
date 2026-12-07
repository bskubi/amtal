# template-mC: how the code is organised

The README explains what template-mC does and every setting. This page is the map of the code: the layers it is built in, how data flows through a run, where each stage lives, and one line per module. Start here to find your way around; open a module's own docstring for the details.

## Layers

The package `src/template_mc/` is built in layers. A module may import from its own layer or a lower one, never a higher one, so each layer can be read and understood without the layers above it. `tests/test_layers.py` checks every import (including those inside functions) and fails if one points upward.

| layer | folder | what it holds |
|---|---|---|
| 0 | `util/` | shared machinery: worker processes, resource monitoring, small numerical helpers |
| 1 | `io/`, `regions/` | reading and writing: settings, the cells table, BED files, reference CGs, genome partitions, the checkpoint store, plots and genome-browser files; the region builders, which only read and write files. Nothing here knows the method |
| 2 | `method/` | the method's steps: calls from h5 files, adaptive windows and the calls cache, the feature tree, the template step, the embeddings and the technical correction |
| 3 | `pipeline.py`, `run_reader.py`, `spec/` | a run: the stages planned, keyed, made and written to the run folder; reading a finished run back; the method's computation graph for headway |
| 4 | `judge/` | judging embeddings: the metric engine, benchmarks, label deviations, shared departures, half-cells, comparisons with other methods, the holdout, attribution and sweeps |
| 5 | `explore/`, `setup/` | looking at results (the headway atlas of a sweep, Leiden clustering); setting a project up (init, check, the split and fold columns) |
| 6 | `cli.py` | the `template-mc` command line |

The rule's two consequences worth knowing: the method (layers 0–3) runs without any judging code, so `pipeline.run` never judges by itself (`template-mc run` calls `judge/benchmark.py`'s `run_and_judge`, which hands the pipeline the judging step to time); and `io/settings.py` only reads and checks the settings file, leaving metric declarations to be read by the metric engine when a benchmark starts.

## A run, from settings to results

```
settings.toml ──► io/settings ──► Settings (frozen dataclasses, one per section)
cells table   ──► io/cells    ──► the cells: h5 file and dataset, split, fold, design columns
                                   │
                    pipeline.plan: every stage's key from the settings and input fingerprints
                                   │  (io/store: a stage whose key is already in the store is reused)
   ┌──────────────────────────────┴───────────────────────────────────────────────────────────────┐
   tree ─► breaks ─► calls ─► region_counts ─► region_embedding ─► pseudogroups ─► profiles ─►      │
   model ─► coefficients ─► embedding ─► clusters                                                  │
   └──────────────────────────────┬───────────────────────────────────────────────────────────────┘
                                   ▼
            run folder runs/<name>/: cells.tsv (every cell's results), templates, summary, run.json
                                   │
            judge/benchmark (with [benchmark]): twins on genome halves, metrics, judged tables
                                   ▼
            runs/<name>/benchmarks/, runs/<name>__benchmarks/ (several runs), explore/atlas
```

## The stages

Each stage is one function `run_<stage>` in `pipeline.py` (listed in `STAGES`), which calls the method module that does the work. Its outputs go to the store folder named by its key.

| stage | method module | what it makes |
|---|---|---|
| tree | `method/tree.py` | the feature tree's region sets, from the `[tree]` sources (only with a `[tree]`) |
| breaks | `method/windows.py` | the adaptive windows: where the 200 bp tiling restarts at sharp methylation changes |
| calls | `method/cache.py`, `method/amethyst.py` | every cell's calls read from its h5 file once, counted per window (the calls cache) |
| region_counts | `method/windows.py` | the region sets snapped to the windows; every cell's calls per region set |
| region_embedding | `method/embedding.py`, `method/correction.py` | region-set values prepared and corrected; their principal components |
| pseudogroups | `method/embedding.py` | k-means of the train cells in the region-set embedding: the pseudogroups |
| profiles | `pipeline.py` | per fold, each pseudogroup's pooled calls per bin |
| model | `method/templates.py` | the templates learned from the two folds' profiles; their fold agreement |
| coefficients | `method/templates.py` | every cell's coefficients on the other fold's templates (cross-fitted) |
| embedding | `method/embedding.py`, `method/correction.py` | the coefficients corrected and weighted by agreement: the final embedding |
| clusters | `method/embedding.py` | k-means of the final embedding (`[outputs] clusters`) |

To watch a stage work rather than read it, take its tour (README, "Tours of the code"): `tests/test_tour_*.py` walk through the calls, windows, tree, region sets, correction, template model, scoring, final embedding, a whole run, the metric engine and the combine and cluster builders, each on a small made-up example under the debugger.

## Modules

| module | what it does |
|---|---|
| `util/numerics.py` | small numerical helpers (logistic, index of first occurrences) |
| `util/workers.py` | worker processes for the stages that go through cells or bins in parallel |
| `util/resources.py` | wall time, CPU time and peak memory of a block of work, over every process it starts |
| `io/settings.py` | the settings file read into frozen dataclasses, one per section, checked; benchmark roles inferred |
| `io/cells.py` | the cells table: where each cell's calls are and what the design says about it |
| `io/bed.py` | BED files read by the specification and written with provenance |
| `io/reference.py` | the reference CGs, chromosome sizes, and labelled intervals mapped to CGs |
| `io/partition.py` | genome partitions into two halves: made (`template-mc-regions partition`) and read by runs |
| `io/store.py` | the checkpoint store: each stage's outputs in a folder named by its key |
| `io/plots.py` | UMAP plots of a run's cells |
| `io/browser.py` | the feature tree written for genome browsers (bigBed tracks, track hub, IGV session) |
| `regions/cli.py` | the `template-mc-regions` command line |
| `regions/genes.py` | builder genes: every CG linked to one gene |
| `regions/relabel.py` | builder relabel: new labels through a mapping table |
| `regions/filter.py` | builder filter: keep or exclude regions by label |
| `regions/combine.py` | builder combine: several labelled files joined into one tree source file |
| `regions/cluster.py` | builder cluster: genome tiles clustered by which peak sets they overlap |
| `regions/markers.py` | builder markers: marker genes' bodies labelled by cell type, for the deviation benchmarks |
| `regions/annotation.py` | reading a GTF or GFF3 gene annotation |
| `regions/coverage.py` | command coverage: how many reference CGs BED files cover |
| `regions/reference_npz.py` | command reference: a FASTA's CGs saved as the `.npz` reference |
| `method/amethyst.py` | one cell's calls read from its h5 table and matched to reference CGs |
| `method/windows.py` | adaptive windows (stage breaks) and region sets snapped to them |
| `method/cache.py` | the calls cache: every cell's calls per window, read once |
| `method/tree.py` | the feature tree: region sets from the sources' labels |
| `method/templates.py` | the template step: templates from the pseudogroups' profiles, and each cell's coefficients |
| `method/embedding.py` | the region-set embedding and pseudogroups, the final embedding and its clusters |
| `method/correction.py` | removing technical effects while keeping biological ones (`[design]`) |
| `pipeline.py` | a run: stages planned and keyed from the settings, made unless stored, then the run folder |
| `run_reader.py` | a finished run read back, for the tools that work on one |
| `spec/graphspec.py` | the method's notation and computation graph for headway (never imported by the method) |
| `judge/metrics.py` | the metric engine: every neighbour metric is one computation, declared or built in |
| `judge/judging.py` | the one path by which every embedding is judged on the same cells |
| `judge/benchmark.py` | benchmarks: runs made if needed and judged by the metrics and your scripts; summaries and floors |
| `judge/user_scripts.py` | the contract for your own benchmark scripts |
| `judge/deviations.py` | label deviations: each cell's departure under each labelled region set |
| `judge/departures.py` | shared departures across the halves of a genome partition |
| `judge/half_cells.py` | split cells: two half-cells of one cell embedded and compared |
| `judge/attribute.py` | which parts of the genome each cell's place comes from; region embeddings |
| `judge/compare.py` | other embedding methods judged by the same metrics on the same cells |
| `judge/holdout.py` | the holdout cells judged once, after the final choice |
| `judge/sweep.py` | sweeps: a grid of alternatives, each a full run judged the same way |
| `explore/atlas.py` | the headway atlas of a sweep: every judged run as a version of the method |
| `explore/leiden.py` | Leiden clustering of one chosen embedding over a parameter grid |
| `setup/init.py` | a new project's cells table and commented settings from a metadata table |
| `setup/check.py` | everything a run needs, checked before anything long starts |
| `setup/splits.py` | the split and fold columns of a cells table |
| `cli.py` | the `template-mc` command line: one function per command |

`tests/test_layers.py` also checks that every module of the package is listed in this table.
