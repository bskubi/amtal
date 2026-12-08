# Stages

A run is made of the stages below. The table says what each stage makes and which settings cause it to be made again, so you can tell what a change of settings will cost.

Each stage is one short function in `src/amtal/stages.py`, declared with the stages it reads and the settings that change its output. Reading that file top to bottom is reading the method as it runs.

| stage | what it makes | redone when |
|---|---|---|
| tree | the feature tree's leaves as the region-set table (with a `[tree]` section) | its sources, files, order, min_cgs |
| breaks | the adaptive windows: pooled levels over up to 20,000 training cells (one pass over their h5 files), and the breaks | `[windows]` except `bp`, the training cells and their h5 files, the reference, `position_base` |
| calls | every cell's calls on every chromosome, as cells × windows | the cells' h5 files or datasets, the reference, `position_base`, `[windows] bp`, the breaks |
| region_counts | the region sets snapped to the windows, and every cell's calls per region set, summed from the calls cache (on one half of a genome partition, that half's windows only) | the region-set table, `[run] partition` and `half` |
| region_embedding | region-set values, prepared, and their principal components | the design (which includes the train cells sampled by a sweep's `train_fraction`), region_set_pcs |
| pseudogroups | k-means of the region-set embedding | pseudogroups, seed |
| profiles | per fold, each pseudogroup's train cells' calls per bin | bin_bp, the design, `[run] partition` and `half` |
| model | templates, with loadings and bin intercepts per fold, agreement and pseudogroup scores | agreement_min, max_templates |
| coefficients | every cell's coefficients on the other fold's templates | ridge, bin_bp, `[run] partition` and `half`, the cells sampled (the sweep's fractions) |
| embedding | the prepared coefficients, which are the final embedding | agreement_power, design |
| clusters | k-means of the final embedding | clusters, seed |

A stage is also redone when any stage before it is.

Two runs that share a store should not make stages at the same time, and `amtal clean` should not run while a run does.

Details:

- "The design" means the `[design]` settings and the cells table's columns they name, together with the h5 file, dataset, split and fold columns and the columns `fit_on` names. Other columns of the cells table can change without remaking any stage.
- The breaks and the calls cache also follow the h5 files themselves (their size and modification time).
- The calls cache holds every cell and every chromosome, whatever the run uses. The h5 files are therefore read once per cells table, plus once more for the breaks' sample of training cells.
- Region sets are counted from the cache, so a new region-set table or feature tree costs no pass over the h5 files.
- A stage writes into a temporary folder and moves it into place when it finishes, so an interrupted stage is made again from the start.
