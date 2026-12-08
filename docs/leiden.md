# Leiden clustering of the chosen embedding

Once you have chosen an embedding, `amtal leiden` clusters it with Leiden over a grid of parameters. It writes labels for every combination, together with a summary to choose from. Nothing is chosen automatically.

```
amtal leiden SETTINGS                          # this run's embedding
amtal leiden SETTINGS --embedding TABLE        # another embedding of the same cells: a table with a column cell and numeric columns
```

Install it with the `leiden` extra (`".[leiden]"`). It uses Python's `leidenalg` and `igraph`, so no R is needed.

You set the grid in an optional `[leiden]` section:

```toml
[leiden]                         # the defaults
n_neighbors = [15, 30]
weighting = ["umap"]             # umap (UMAP's fuzzy simplicial set, as scanpy) or jaccard (shared neighbours, as PhenoGraph)
resolution = [0.25, 0.5, 1.0, 2.0]
objective = ["modularity"]       # modularity (RBConfiguration) or cpm
seeds = 3                        # partitions per combination
n_iterations = -1                # negative: until no improvement
```

- **Cells.** Only the reference run's pool and judged cells (`[benchmark] pool` and `evaluate`) that the embedding places are clustered. Without a `[benchmark]`, that is every cell whose split is not holdout. Holdout cells are never clustered.
- **The grid.** Each list may hold a value only once, and resolutions must be above 0. Combination names write the resolution as short as it can be without losing digits (`1`, `0.5`, `0.1234561`).
- **Resolution.** One grid serves both objectives, but their scales differ.
  - For modularity, 1 is classic modularity.
  - CPM's resolution is an edge-weight density a cluster must exceed. With edge weights of at most 1, values near 1 give tiny clusters.
  - Give CPM its own, much smaller values (for example 0.001 to 0.1) in a separate call.
- **Graph.** The graph joins each cell to its k nearest cells in the embedding. The neighbours are exact up to 20,000 cells and approximate (pynndescent) above. Edges are weighted by UMAP's fuzzy simplicial set or by shared neighbours. Each graph is built once and reused for every resolution, objective and seed.
- **Summary** (`summary.tsv`), one row per combination:
  - the median number of clusters over seeds;
  - the smallest and median cluster size, and the share of cells in clusters of fewer than 10 cells (seed 0);
  - seed agreement: the mean ARI over pairs of seeds;
  - the objective's value;
  - ARI and AMI against each `[benchmark]` label and condition column;
  - time and peak memory.

  `graphs.tsv` holds each graph's edges, time and memory.
- **Outputs** in `runs/<name>/leiden/` (or `--out`):
  - `labels.parquet`: column `cell`, then one column per combination and seed, named `k<k>_<weighting>_<objective>_r<resolution>_s<seed>`;
  - `summary.tsv`, `graphs.tsv`;
  - `summary.png`, with its caption: clusters and seed agreement against resolution, one line per neighbour count, weighting and objective. Every line is drawn. Colours repeat after 20, with another line style;
  - `umap/`: the embedding's UMAP coloured by seed 0 of each combination.
