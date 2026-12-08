# The atlas: a sweep in headway

After a sweep, the atlas puts every judged run on one page, `runs/<name>__atlas/atlas.html`. Use it to compare the runs' settings and benchmark results side by side.

```
amtal atlas SETTINGS   # made again from every result on disk
```

The atlas is made with [headway](https://github.com/bskubi/headway), which shows a method as a computation graph and compares versions of it with their benchmark results. In a headway **atlas**, every judged run is a version of the method. The page shows each version, its results, and how the versions relate.

When headway is installed, AMTAL also remakes the atlas after `amtal sweep` (and `sweep --full`), `benchmark` and `holdout`. A failure to make it is reported and does not fail the command that ran first.

What the page holds:

- **Versions.** Every judged run of the method is a version, named by its settings. The base run is named as `[run] name`. Each sweep variant is named by its sweep name without the `__sample<f>` part.
  - Each version is built from the method's headway spec with that run's own settings, so versions differ where their settings do. The spec is `amtal.spec.graphspec`, which describes the stages, their equations and their code.
  - A version's **keys** are the swept parts of its settings: `tree`, `design`, and each swept `[method]` setting.
  - Every other method from a comparison is a version too, built from its own spec in embedcompare, with its levers as keys.
- **The suite.** There is one headway metric per `[benchmark]` metric, in its category (technical, biological, reproducibility, and any of your own). A **scalability** category is added, with two metrics:
  - run time, in hours: the wall time of every step that made the run;
  - peak memory, in GB.

  There is one figure per `[outputs] umap_colors` column.
- **Values.** A metric's value is its score, the number the category summaries compare. For every metric higher is better, and 0 means a ratio of 1 (no structure). The score depends on the metric's target:
  - `above`: the log of its ratio;
  - `below`: minus the log of its ratio;
  - `equal`: minus the absolute value of the log of its ratio.

  The ratios themselves are in each source's `summary.tsv`. Metrics with no value for any run (impossible in the design) are left out.
- **Datasets** say which cells a result was judged on, one per source of results:
  - `sweep`: test cells, at the sweep's fractions;
  - `full`: the variants chosen with `--full`, on all cells;
  - `holdout`: held out, shown only when asked for.

  The base run appears in every source it was judged in.
- **Replicates.** A run and its seed copies are one version's replicates, `seed<k>`, so versions' values pair by seed.
- **Relations:**
  - each sweep variant is a step from the base run;
  - the sweep is an `alternatives` relation, and a `factorial` over the swept settings when two or more were swept.
- **Objectives.** There is one set per dataset, because versions are ranked only where they were judged on the same cells. A set holds:
  - each category's mean rank among the versions shown;
  - the mean rank of the categories;
  - their Pareto layer;
  - their Kemeny ranking.

  headway's guide explains what each ranking rule gives up.
- **Other methods.** The comparison harness (embedcompare, a separate package) adds the methods it ran as further versions, judged on the cells every compared method embedded.
