# Outputs

Each run writes a run folder, `<runs>/<name>/`. Its `cells.tsv` holds the embedding. The folder holds the following.

- `cells.tsv` is the cells table as read (h5 paths made absolute), with these columns added for each cell:
  - its status: `scored`; `no calls`, when it has no calls in the run's bins; or `not sampled`, when a sweep's fraction leaves it out
  - its calls and covered bins on the run's part of the genome
  - its level, which is its overall methylation on the logit scale, relative to the bin intercepts of the model it was scored on
  - its pseudogroup and its cluster
  - its coefficients `t1…tK` and its embedding axes `axis1…axisK` (and `umap_x`, `umap_y`)

  This is the table to load in R (`data.table::fread`). The cells table may not already have columns of these names.
- `umap/` (with `umap_colors`) holds one UMAP plot per chosen column, `umap_<column>.png`, with its caption in `umap_<column>_caption.txt`. Holdout cells are not drawn. Each entry chooses how its column is coloured:
  - **kind**:
    - `continuous`: a colour scale from the 1st to the 99th percentile; the column must be numeric.
    - `categorical`: one colour per value. Numbers come in increasing order, so timepoints read in time order; other values come largest group first. Past 20 values, the rest are pooled as grey "other".
    - `auto` (the default): continuous for a numeric column with more than 20 values, otherwise categorical.
  - **scale**, for continuous colours only: `linear` or `log`. The default, `auto`, picks log when every value is positive and they span more than a hundredfold, as calls do. On a log scale, cells with a value of 0 or below cannot be placed, so they are drawn as missing and the caption counts them.

  You write an entry as a name, `"plate"`, or with options in any order, `"calls:log"`, `"TimePoint:categorical"`, `"level:continuous:linear"`, with at most one kind and one scale. Each column may be named once, since its plot is `umap_<column>.png`. In the settings an entry can also be a table, `{column = "plate", kind = "categorical"}`. `amtal plot SETTINGS --columns calls:log TimePoint:categorical` takes the same strings.
- `templates.tsv` gives every learned template's fold agreement, its share of the profiles' variation, whether it was kept and its name (`t1…`).
- `region_sets.tsv` lists the region sets and whether any train cell had calls in them.
- `summary.txt` and `run.json` (the settings and every stage's key).
- `resources.tsv` gives, per stage, its wall time, CPU time and peak memory, summed over the main process and its workers (`src/amtal/util/resources.py`), plus the judging step. For a stage made in an earlier run, the figures are the ones recorded when it was made (in the stage's `node.json`). Details:
  - Memory is sampled every 20 ms in a stage's first second, every 100 ms until 10 s and every 0.5 s after. A peak shorter than that gap can be missed.
  - Peak memory is PSS, which includes the pages of memory-mapped files (the calls cache). For the stages that read the cache it is therefore above what the stage strictly needs.
  - CPU time includes workers that exited between samples (counted through the process that waited for them).
- `stages/<stage>` links to each stage's folder in the store, which holds every intermediate as NumPy arrays and Parquet and TSV tables. Each folder's `node.json` says what made it. Among the intermediates are:
  - the model's loadings and bin intercepts per fold: `fold<f>_loadings.npy` (bins × templates) and `fold<f>_intercepts.npy`, with `profiles/bins.npz` naming the bins
  - the pseudogroup scores
  - the correction's fitted effects, `effects.tsv` (block, term, level, cells, fitting_cells, rms)
  - the tree's tables: `cg_labels.parquet`, `nodes.tsv`, `leaves.tsv`, `composition.tsv`, `region_sets.bed`
