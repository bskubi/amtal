# Tours of the code

A tour walks you through one part of the code on a small made-up example, step by step. Take a tour when you want to see what a stage does to real values before you read or change its code.

To run a tour, open a tour file in VS Code and click **Start tour** above its test. Tours are run by the [TestLens](https://github.com/bskubi/testlens) extension. The debugger stops at each step, and a panel beside the code says what is happening. The panel shows the values at that moment and, for some steps, a diagram, chart or figure.

The tours below are in reading order, following a run's data.

| tour | what it walks through |
|---|---|
| `tests/test_tour_calls.py` | a cell's h5 rows matched to reference CGs on either strand, one binary call per CG, the reference check, counts per window |
| `tests/test_tour_windows.py` | adaptive windows: breaks where methylation changes sharply, and tiles restarted at each |
| `tests/test_tour_tree.py` | the feature tree: CGs split by one source after another, small labels pooled or dropped, leaves as region sets |
| `tests/test_tour_region_sets.py` | region-set values with each cell's level taken out, principal components, k-means into pseudogroups |
| `tests/test_tour_correction.py` | plate effects fitted together with the timepoint's and subtracted; test cells corrected but never fitted on |
| `tests/test_tour_templates.py` | the template step's model: intercepts, residuals, directions, fold agreement, loadings; a pattern seen in one fold only is dropped |
| `tests/test_tour_scoring.py` | one cell's level and coefficients on the other fold's templates (cross-fitting) |
| `tests/test_tour_embedding.py` | the final embedding: scaling, agreement weights, clusters |
| `tests/test_tour_run.py` | a whole run: stage keys, the checkpoint store, the run folder, and a second run reusing every stage a setting does not reach |
| `tests/test_tour_metrics.py` | the metric engine: observed against expected neighbours, for a plate metric and a genome-halves twin metric |
| `tests/test_tour_combine.py` | the combine builder's rules first and combine |
| `tests/test_tour_cluster.py` | the cluster builder: tiles, overlap patterns, TF-IDF, LSI and k-means |

Details:

- A tour is a test. Under plain pytest it is an ordinary test that also fails if one of its steps no longer happens, so its narration cannot quietly go out of date.
- A tour needs the `testlens_tour` package in the environment (`pip install -e /path/to/testlens/python`). Without it the tours are skipped.
