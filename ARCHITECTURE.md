# template-mC: how the code is organised

The README explains what template-mC does and every setting. This page is the map of the code: the layers it is built in, how data flows through a run, where each stage lives, and one line per module. Start here to find your way around; open a module's own docstring for the details.

## Layers

The package `src/template_mc/` is built in layers. A module may import from its own layer or a lower one, never a higher one, so each layer can be read and understood without the layers above it. `tests/test_layers.py` checks every import (including those inside functions) and fails if one points upward.

| layer | folder | what it holds |
|---|---|---|
| 0 | `util/` | shared machinery: worker processes, resource monitoring, small numerical helpers |
| 1 | `io/`, `regions/` | reading and writing: settings, the cells table, BED files, reference CGs, genome partitions, the checkpoint store, plots and genome-browser files; the region builders, which only read and write files. Nothing here knows the method |
| 2 | `method/` | the maths: adaptive windows, the feature tree, pseudogroup profiles, the template step, the embeddings and the technical correction |
| 3 | `calls/` | the cells' calls: h5 tables matched to the reference CGs, and the calls cache they are counted into |
| 4 | `stages.py`, `pipeline.py`, `run_folder.py`, `run_reader.py`, `spec/` | a run: the stages declared, then planned, keyed and made, and the run folder written; reading a finished run back; the method's computation graph for headway |
| 5 | `judge/` | judging a run: the metric engine, benchmarks, label deviations, shared departures, half-cells, the holdout, attribution and sweeps |
| 6 | `explore/`, `setup/` | looking at results (the headway atlas of a sweep, Leiden clustering); setting a project up (init, check, the split and fold columns) |
| 7 | `cli.py` | the `template-mc` command line |

Three things are kept apart on purpose:

- **The maths** is in `method/`. Its functions take arrays and tables and return arrays and tables. They read no files and know no stages: `tests/test_layers.py` allows `method/` to import, from the package, only its own modules, `util/numerics.py`, and a few plain names (the `[design]` and `[tree]` records, the reference CGs' type). Two modules still use the worker pool for their passes over bins.
- **The stages** are in `stages.py`: one short function per stage, in the order they run. Each is declared once, with the stages it reads and the settings that change its output. Those settings are all the function sees of the settings file, so a stage cannot depend on a setting its key does not hold. Its outputs are a `Record`: a class listing the stage's files by name, which later stages and the tools read by attribute instead of by file name.
- **The bookkeeping** is in `pipeline.py` (plan the keys, make each stage unless the store holds it) and `io/store.py` (the store, `Stage`, `Node`, `Record`). Neither knows what a stage computes. `run_folder.py` writes the run folder from the finished stages.

Two more consequences of the layers: the method (layers 0–4) runs without any judging code, so `pipeline.run` never judges by itself (`template-mc run` calls `judge/benchmark.py`'s `run_and_judge`, which hands the pipeline the judging step to time); and `io/settings.py` only reads and checks the settings file, leaving metric declarations to be read by the metric engine when a benchmark starts.

## A run, from settings to results

```
settings.toml ──► io/settings ──► Settings (frozen dataclasses, one per section)
cells table   ──► io/cells    ──► the cells: h5 file and dataset, split, fold, design columns
                                   │
                    pipeline.plan: every stage's key from its declared settings and data
                                   │  (io/store: a stage whose key is already in the store is reused)
   ┌──────────────────────────────┴───────────────────────────────────────────────────────────────┐
   tree ─► breaks ─► calls ─► region_counts ─► region_embedding ─► pseudogroups ─► profiles ─►      │
   model ─► coefficients ─► embedding ─► clusters                                    (stages.py)   │
   └──────────────────────────────┬───────────────────────────────────────────────────────────────┘
                                   ▼
            run_folder: runs/<name>/ with cells.tsv (every cell's results), templates, summary, run.json
                                   │
            judge/benchmark (with [benchmark]): twins on genome halves, metrics, judged tables
                                   ▼
            runs/<name>/benchmarks/, runs/<name>__benchmarks/ (several runs), explore/atlas
```

## The stages

Each stage is one function in `stages.py`, named after the stage, which calls the module that does the work. Its outputs go to the store folder named by its key, and are read back through its `Record` class.

| stage | does the work | its Record | what it makes |
|---|---|---|---|
| tree | `method/tree.py` | `TreeTables` | the feature tree's region sets, from the `[tree]` sources (only with a `[tree]`) |
| breaks | `calls/amethyst.py`, `method/windows.py` | `Breaks` | the adaptive windows: where the 200 bp tiling restarts at sharp methylation changes |
| calls | `calls/amethyst.py`, `calls/cache.py` | `CallsCache` | every cell's calls read from its h5 file once, counted per window (the calls cache) |
| region_counts | `method/windows.py` | `RegionCounts` | the region sets snapped to the windows; every cell's calls per region set |
| region_embedding | `method/embedding.py`, `method/correction.py` | `RegionEmbedding` | region-set values prepared and corrected; their principal components |
| pseudogroups | `method/embedding.py` | `Pseudogroups` | k-means of the train cells in the region-set embedding: the pseudogroups |
| profiles | `method/profiles.py` | `Profiles` | per fold, each pseudogroup's pooled calls per bin |
| model | `method/templates.py` | `Templates` | the templates learned from the two folds' profiles; their fold agreement |
| coefficients | `method/templates.py` | `Coefficients` | every cell's coefficients on the other fold's templates (cross-fitted) |
| embedding | `method/embedding.py`, `method/correction.py` | `Embedding` | the coefficients corrected and weighted by agreement: the final embedding |
| clusters | `method/embedding.py` | `Clusters` | k-means of the final embedding (`[outputs] clusters`) |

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
| `io/store.py` | the checkpoint store: each stage's outputs in a folder named by its key; how a stage is declared (`Stage`), planned (`Node`) and its outputs read (`Record`) |
| `io/plots.py` | UMAP plots of a run's cells |
| `io/browser.py` | the feature tree written for genome browsers (bigBed tracks, track hub, IGV session) |
| `regions/cli.py` | the `template-mc-regions` command line |
| `regions/builder.py` | what every builder does the same way: reading its settings, writing its tables and summary |
| `regions/genes.py` | builder genes: every CG linked to one gene |
| `regions/relabel.py` | builder relabel: new labels through a mapping table |
| `regions/filter.py` | builder filter: keep or exclude regions by label |
| `regions/combine.py` | builder combine: several labelled files joined into one tree source file |
| `regions/cluster.py` | builder cluster: genome tiles clustered by which peak sets they overlap |
| `regions/markers.py` | builder markers: marker genes' bodies labelled by cell type, for the deviation benchmarks |
| `regions/annotation.py` | reading a GTF or GFF3 gene annotation |
| `regions/coverage.py` | command coverage: how many reference CGs BED files cover |
| `regions/reference_npz.py` | command reference: a FASTA's CGs saved as the `.npz` reference |
| `method/windows.py` | adaptive windows, region sets snapped to them, and the model's bins |
| `method/tree.py` | the feature tree: region sets from the sources' labels |
| `method/profiles.py` | pseudogroup profiles: each pseudogroup's pooled calls per bin |
| `method/templates.py` | the template step: templates from the pseudogroups' profiles, and each cell's coefficients |
| `method/embedding.py` | the region-set embedding and pseudogroups, the final embedding and its clusters |
| `method/correction.py` | removing technical effects while keeping biological ones (`[design]`) |
| `calls/amethyst.py` | one cell's calls read from its h5 table and matched to reference CGs; passes over many cells' h5 files |
| `calls/cache.py` | the calls cache: every cell's calls per window, read once |
| `stages.py` | the method's stages, each declared once: what it reads, the settings that change it, its outputs |
| `pipeline.py` | a run: the stages planned and keyed, made unless stored, then the run folder |
| `run_folder.py` | the run folder written from the finished stages; the tree's browser files |
| `run_reader.py` | a finished run read back, for the tools that work on one |
| `spec/graphspec.py` | the method's notation and computation graph for headway (never imported by the method) |
| `judge/declare.py` | metric declarations: how a metric is written, and the built-in metrics made from the roles |
| `judge/metrics.py` | the metric engine: every neighbour metric is one computation |
| `judge/report.py` | what the judging reports: a metric's rows, deviations against shuffled labels, summaries and floors |
| `judge/judging.py` | the one path from a finished run's files to the metric engine |
| `judge/benchmark.py` | benchmarks: the judged runs made if needed and judged by the metrics and your scripts |
| `judge/user_scripts.py` | the contract for your own benchmark scripts |
| `judge/deviations.py` | label deviations: each cell's departure under each labelled region set |
| `judge/departures.py` | shared departures across the halves of a genome partition |
| `judge/half_cells.py` | split cells: two half-cells of one cell embedded and compared |
| `judge/attribute.py` | which parts of the genome each cell's place comes from; region embeddings |
| `judge/holdout.py` | the holdout cells judged once, after the final choice |
| `judge/sweep.py` | sweeps: a grid of alternatives, each a full run judged the same way |
| `explore/atlas.py` | the headway atlas of a sweep: every judged run as a version of the method |
| `explore/leiden.py` | Leiden clustering of one chosen embedding over a parameter grid |
| `setup/init.py` | a new project's cells table and commented settings from a metadata table |
| `setup/check.py` | everything a run needs, checked before anything long starts |
| `setup/splits.py` | the split and fold columns of a cells table |
| `cli.py` | the `template-mc` command line: one function per command |

`tests/test_layers.py` also checks that every module of the package is listed in this table.
