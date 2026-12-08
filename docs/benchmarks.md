# Benchmarks

Benchmarks judge every run the same way, so that you can compare runs with different settings. You describe the experiment's design in an optional `[benchmark]` section, in roles that fit different experiments alike. AMTAL makes the metrics from the roles, and you can declare more.

| role | meaning | MOMA | organoids |
|---|---|---|---|
| `unit` | the biological replicate | embryo | organoid |
| `condition` | the biology that units sharing it should match | timepoint | day (and line, if lines should differ) |
| `within_unit` | technical factors that vary inside one unit | plate, well | Tn5 row, sequencing run |
| `between_unit` | technical factors that separate whole units | prep | prep (= protocol) |
| `covariates` | per-cell nuisance values, columns of the run's `cells.tsv` (default `calls`, `level`) | | |
| `labels` | optional independent cell labels | | |

A `[benchmark]` section can be just `unit = "embryo"`, because **roles you leave out are inferred** from the design and the cells table when the settings load:

- `condition` is `[design] keep`.
- Each technical column of the design (`[design] remove`, `fit_within`, and the fold) goes to `within_unit` if it varies inside a unit, or to `between_unit` if it is constant inside every unit.
- A role you give is kept as given.
- Columns that are not in the design (a well, a sequencing run) are never inferred: name them yourself.

`amtal check` and the start of `amtal benchmark` list every role and mark the inferred ones.

Three more settings choose the cells and the neighbours:

- `evaluate` names the split values whose cells are judged (default `test`).
- `pool` names the split values whose cells can be neighbours (default `train`, `test`). The split is the column `[design] split` names. Holdout cells are never judged and never neighbours.
- `neighbours` sets k (default 30).

Every role's column must be in the run's `cells.tsv` (covariates included). Judging stops with the missing ones named. All `[benchmark]` settings are listed in [`[benchmark]` settings](#benchmark-settings).

```
amtal run SETTINGS                  # with a [benchmark]: the run, then every metric (partition twins included)
amtal benchmark SETTINGS            # also the seed copies and the [sweep] variants
amtal benchmark SETTINGS --list     # the metrics these settings judge by
```

**The judged runs** are the base run, every `[sweep]` variant, and the base run's seed copies.

- **Seed copies.** With `seed_floor = true` (the default), the base run is made again with `[run] seed` + 1 up to + `seed_copies` (default 1). The k-th copy is named `<name>__seed<k>`, whatever the base's seed: with `seed = 5`, `<name>__seed1` has seed 6. `compare` names other methods' seed copies the same way. How much a metric moves when only the seed changes gives its floor. A difference between runs smaller than the floor should not be believed ("Floors" in [Metric categories](#metric-categories)).
- **Twins.** For each partition in `[benchmark] partitions` (a list of partition BEDs, see [Genome partitions](genome-partitions.md)), every judged run is also made on each half (`<run>__<partition>_1`, `_2`). These twins are inputs of the held-out-genome metrics, not judged themselves.

All are ordinary runs sharing the store, so shared stages are made once. A run whose folder is up to date is not run again.

**Every run judged the same way.** The metrics and their inputs live in the settings' `[benchmark]` section. So `amtal run` judges every run it makes with all of them, partition twins included (it makes them if missing). `amtal benchmark` adds the seed copies and the `[sweep]` variants. One set of functions judges a run, whether `amtal run`, `benchmark` or `collect` asks (`src/amtal/judge/judging.py`).

The run's own judging and its column in a comparison give the same values, unless another method gives fewer cells a value: it loses cells, its neighbour lists are too short inside a stratum, or its twin, region or split-cell files miss cells (see "Same cells for all" in embedcompare's README). Each metric's `n` shows when this happened.

## The metric engine

This section says how a metric is computed and how to declare your own. Read it when a row of `benchmarks.tsv` needs explaining.

Almost every metric is one computation (`src/amtal/judge/metrics.py`). For each judged cell, the engine finds its k nearest pool cells inside its **stratum**. Then:

- **Observed** is the mean of a **relation** between the cell and those neighbours.
- **Expected** is the mean of the same relation between the cell and every other pool cell of the stratum, which is what random neighbours would give.
- **The metric** is the sum of observed over the sum of expected, over the judged cells.
- **The target** says what a good embedding gives: `equal` (about 1: the embedding ignores what the relation measures), `above` or `below`.

Cells whose expected value is 0 (a unit with one plate, a condition with one unit) carry no information and are left out. No significance test is made. With thousands of cells any real deviation is significant, so a metric is read against its seed floor instead.

| part | how it is given |
|---|---|
| stratum (`within`) | a list of columns of `cells.tsv` whose values a cell's neighbours must share, e.g. `["organoid", "cluster"]`; `"col/width"` bins a number, e.g. `"level/0.05"` (a cell whose value is missing, NaN or infinite is in no bin and is left out) |
| relation | `same:c`, `differ:c`, and conjunctions of them (`differ:organoid & same:prep`); `close:c` or `close:log10:c` (the difference in a number); `partner:c` (the other half of the same split cell); `twin:P`: a cell's neighbours in the run on half 1 of partition P are also its neighbours in the run on half 2 (the full embedding is not used); `region:R`: a cell's neighbours in the full embedding are also its neighbours when cells are placed by the regions of BED file R alone; `departures:P`: a cell's neighbours from one half of partition P share its methylation departures on the other half (see "Shared departures" below); `spread:c=v`: not a neighbour metric, the judged cells' spread along the axes against that of the pool cells with c = v (see "Spread against train cells" below) |
| target | `equal`, `above` or `below` |
| `by` | an optional list of columns: the metric also for each of their values |
| `k` | the number of neighbours (default `[benchmark] neighbours`); a stratum with no more than k other pool cells gives each cell all of them |
| `table` | `cells` (the run's cells) or `half_cells` (split cells, compared among half-cells only) |

Each metric gives two rows: the ratio, and its mean observed value (for example the share of neighbours at another plate). `n` is the number of judged cells counted.

**The built-in metrics** are made from the roles. `builtin_metrics = false` turns them off.

| category | group | metric | stratum | relation | target |
|---|---|---|---|---|---|
| technical | `within_unit_mixing` | each within-unit factor | unit | `differ:<factor>` | equal |
| technical | `replicate_units` | all other units; and for each between-unit factor, other units in the same and in another batch; each also within state | condition (+ state) | `differ:<unit>`, `differ:<unit> & same:<f>`, `differ:<unit> & differ:<f>` | equal |
| technical | `nuisance` | each covariate | unit; unit and state | `close:<covariate>` (`calls` on a log scale) | equal (below 1: neighbours are more alike in it than random cells) |
| technical | `sensitivity` | each `regions_shouldnt` file | none; unit | `region:<file>` | equal |
| biological | `condition_structure` | all condition columns together, and each alone when there is more than one | none | `same:<condition>` | above (a guard, not a score to maximise) |
| biological | `labels` | each label column | none | `same:<label>` | above |
| biological | `deviations` | each label of each `deviations` file; and per file, the top hypo and top hyper label | the cell's depth under the label (`nbin`) | `close:dev.<file>.<label>`; `same:top_hypo.<file>`, `same:top_hyper.<file>` | below; above |
| biological | `sensitivity` | each `regions_should` file | none; unit | `region:<file>` | above |
| biological | `shared_departures` | each partition | unit (none without one) | `departures:<partition>` | above |
| reproducibility | `held_out_genome` | each partition | none; unit | `twin:<partition>` | above |
| reproducibility | `split_cells` | per block and over all | block; + unit and cluster; + parent's level bin | `partner:parent` | above |
| reproducibility | `generalization` | the judged cells' spread against the train cells' | none | `spread:<split>=train` | equal |

State is the first label column, or else the run's clusters. The clusters make it partly circular, because they come from the judged embedding.

**Declaring your own.** You can declare any number of metrics. Each needs a category, and `within` and `by` are lists, even of one column:

```
[[benchmark.metric]]
name = "cross-line integration"
category = "technical"
within = ["day", "cluster"]
relation = "differ:organoid & differ:line"
target = "equal"
by = ["day"]
```

**Each metric per subset of cells** (`[benchmark] by`, a list of columns of the run's `cells.tsv`). Every built-in metric on the cells table is also given for each value of each column, over the judged cells having that value. The row is named `<metric> [<column> <value>]`. For example `by = ["period"]` with a period column of `early` and `late` gives every metric for early and for late cells.

- Neighbours are still found among all pool cells of the stratum. The subset changes which cells are judged, not the embedding.
- A cell with no value in the column (missing, or a non-finite number) is in no subset. It still counts in the metric over all cells, as a judged cell and as a neighbour.
- The split-cell metrics keep their own `by` (the block).
- With `deviation_shuffles`, each subset's deviation metrics are read against the same subset's shuffled ones.
- Subset rows keep their target, so they are scored as metrics of their own. With a column of two values, `categories.tsv` and the atlas count each built-in metric three times (all cells and each subset).

**Shared departures** (`departures:<partition>`, group `shared_departures`; `src/amtal/judge/departures.py`). This metric asks whether the cells an embedding puts next to each other share methylation structure on genome the embedding never saw. It needs no labels.

A partition's two twin runs each see one half of the genome. A cell's neighbours are found in the embedding made from one half, and its methylation is compared with theirs on the other half. Then the halves swap.

In the twin run on the other half, for each bin b the cell covers ($n_{ib}$ calls, $m_{ib}$ methylated), $q_{ib} = \sigma(b_b + c_i)$ is what an average cell at the cell's level gives there. It is the bin's intercept in the model of the fold the cell is not in, plus the cell's level. The cell's **departure** is $D_{ib} = m_{ib} - n_{ib} q_{ib}$ and its typical size is $S_{ib} = n_{ib}\sqrt{q_{ib}(1 - q_{ib})}$.

Two cells share structure where they depart the same way at the same bins, so $\sum_b D_{ib} D_{jb}$ is positive. It is read against $\sum_b S_{ib} S_{jb}$, its size if every departure were typical and the same way, which also grows with the bins the two cells share. Over the judged cells,

$$\rho_N = \frac{\sum_i \sum_{j \in N(i)} \sum_b D_{ib} D_{jb}}{\sum_i \sum_{j \in N(i)} \sum_b S_{ib} S_{jb}}, \qquad \rho_R = \frac{\sum_i \operatorname{mean}_{j \in R(i)} \sum_b D_{ib} D_{jb}}{\sum_i \operatorname{mean}_{j \in R(i)} \sum_b S_{ib} S_{jb}},$$

with $N(i)$ the cell's neighbours and $R(i)$ every other pool cell of its stratum (by default its unit).

The value is $\exp(\rho_N - \rho_R)$: the excess of the neighbours over random cells of the unit, which share the unit's day, its embryo and anything common to its cells. It is 1 when neighbours share no more than that, and above 1 for cell state. Example: $\rho_N = 0.040$ and $\rho_R = 0.025$ give $\exp(0.015) = 1.0151$.

Details:

- **Why the excess, not a ratio.** $\rho_R$ can be about 0 in a unit of many cell states that share little on average. Taking the exponential puts the excess itself on the log scale the scores and floors read (log value = excess).
- **Unscored rows.** Two unscored rows, `: neighbours` and `: random`, give $\rho_N$ and $\rho_R$.
- **Unscored cells.** Cells a twin run did not score count on neither side.
- **Other methods.** Other methods judged by `compare` are judged with their own twin embeddings against the departures of this run's twins.
- **Origin.** This is the ladder's held-out-chromosome yardstick ("between"), with AMTAL's model in place of its reference.

**Spread against train cells** (`spread:<column>=<value>`, group `generalization`). Overfitting shows as cells the method learned from sitting differently from cells it did not: the judged (test) cells spread wider or narrower along the embedding's axes than the train cells. For each axis r, with $\mathrm{sd}_{\mathrm{judged},r}$ and $\mathrm{sd}_{\mathrm{train},r}$ the standard deviations of the two sets of cells,

$$\mathrm{spread} = \exp\Big(\frac{\sum_r w_r \left|\log \frac{\mathrm{sd}_{\mathrm{judged},r}}{\mathrm{sd}_{\mathrm{train},r}}\right|}{\sum_r w_r}\Big), \qquad w_r = \mathrm{sd}_{\mathrm{train},r}^2,$$

so axes along which the train cells barely spread count little. It is 1 when test cells sit like train cells and grows with any difference (target equal). Example: two axes with train sds 2 and 1, test cells twice as spread on the first only: $\exp(4 \log 2 / 5) = 1.74$.

It is not a neighbour metric. It has no stratum (`within` must be empty) and one row per subset, and an embedding given as neighbour lists has no value.

## Metric categories

This section explains how runs are compared: the categories the metrics are filed under, the score each metric value becomes, and the floors that say which differences to believe. It also describes the optional judging inputs (split cells, sensitivity, deviations, your own scripts) and the output files.

Every metric has a category, so that runs can be compared as "better on technical, worse on biological":

- **technical**: whether the embedding ignores what it should. Batches mix, units of the same condition mix, nuisance values don't shape neighbourhoods, and regions that shouldn't matter don't. Better means closer to 1.
- **biological**: whether the embedding keeps what it should. Conditions, labels, label deviations, and regions that should matter. Better means further above 1, or below 1 for deviation differences.
- **reproducibility**: whether the same cell lands in the same place from independent data. This covers held-out genome halves and split cells. It is kept apart from biology because an embedding can reproduce batch structure faithfully too.

Where a metric's category comes from:

- **Built-in metrics** take their category from the role they are made from (the table of built-in metrics in [The metric engine](#the-metric-engine)). The categories come from the `[benchmark]` roles, never from a run's kept and removed factors. Keep and remove are among the things a sweep varies, and categories that moved with them would judge each variant by different metrics.
- **To re-file a built-in group** if you disagree with its default, use `[benchmark] categories = {split_cells = "biological"}`.
- **Declared metrics** must name a category: one of the three, or a name of your own (e.g. `"doublets"`).
- **A script's rows** may carry `category` and `target` columns. Without a category they are filed as `other`. Rows without a target are listed in `summary.tsv` but not counted in `categories.tsv`.

**The comparison.** Each metric value becomes a score where higher is better:
- target equal: −|log ratio|;
- target above: log ratio;
- target below: −log ratio.

For each variant, a metric's score is compared with the base run's: the **difference** is score(variant) − score(base), in score units. It is read against the metric's floor. Above the floor is better, below minus the floor is worse, and anything between is within the floor.

**Floors.**
- **A run's noise** in a metric is the standard deviation of log ratio (the signed log of the metric's value, log v) over the run and its seed copies, whatever the target. It is not measured on the score: for target equal the score −|log v| folds values around 1, so two seed values on either side of 1 (log v = +0.01 and −0.01) have equal scores and would give a noise of about 0, although log v moved by 0.02. Since a change in −|log v| is never larger than the change in log v, noise measured on log v never makes a floor too small for a difference in score.
- **The floor of a difference** between two runs is √(noise_base² + noise_variant²), because the difference carries the noise of both.
- **When the variant has no seed copies** of its own, its noise is taken to equal the base's, so the floor is √2 × noise_base. With one seed copy that is exactly |log v(base) − log v(seed copy)|.
- **When the variant has its own copies,** as with `--full` and the holdout, its own noise is used. A variant whose settings make it noisier then gets a wider floor.
- A floor below 10⁻¹² (values equal up to rounding) is taken as exactly 0.

Worked example (target equal): the base gives v = e^0.01, its seed copy e^−0.01 and a variant e^0.012. The noise is the standard deviation of (0.01, −0.01), 0.0141, so the floor is √2 × 0.0141 = 0.02. The difference is −0.012 − (−0.01) = −0.002, within the floor.

One seed copy gives one random draw of the noise. If that draw lands near 0, almost every metric looks better or worse. `seed_copies = 3` costs two more base runs and gives a steadier floor. A metric with no floor (fewer than two of the base's values) is counted in `no_floor`.

`categories.tsv` has, for every variant and category:
- `metrics`: the count;
- `better`, `worse`, `within_floor`, `no_floor`;
- `median_floors`: the median of difference ÷ floor over the metrics whose floor is above 0;
- `median_difference`: the median difference in score units (log ratio).

These are counts and medians over metrics, not a weighted score: no hidden weighting decides the headline. Without a seed floor (`seed_floor = false`), better and worse are by sign alone.

`summary.tsv`'s `floor_log` column is on the same scale: √2 × the base's noise in log v. To read two of its columns a and b against it, compare |log a − log b| with `floor_log`, not a − b.

**Design warnings.** AMTAL reports a design that keeps a factor the roles call technical (in `within_unit` or `between_unit`), or removes one they call biology (in `condition` or `labels`). The warning goes to the log and the `design warnings` column of `variants.tsv`. Either choice can be deliberate, but the benchmark will penalise what such a design keeps (or rewards what it removes), and the comparison should say so.

**Split cells** (`[benchmark] split_cells = [blocks]`, or `amtal split-cells SETTINGS` on a finished run; `src/amtal/judge/half_cells.py`). This measures how reproducibly the method places one cell. It needs no labels, but strata need many half-cells, so split thousands of cells.

A sample of test cells (`split_cells_n`, default 5000) is each split into two half-cells that share no measurement. Both halves are embedded with the model the parent cell was scored on and prepared exactly as the run prepares its cells, with the parent's design values. The engine then asks how often a half's nearest half-cells include its partner, over the chance of that. It compares half-cells only with half-cells, so that both sides carry the same half-depth noise.

- **Block.** A cell's calls are split by block, so that neighbouring CGs, which come from the same read and molecule and are strongly correlated, never land in both halves. A block is `cg` (each CG alone), `window` (each cache window), or a number of bp (genome tiles of that size). Each block goes to one half at random. `cg` blocks give halves that are not independent: read them as a ceiling. The values level off once blocks exceed the range over which neighbouring CGs stay correlated; read the plateau.
- **The run is unchanged.** Half-cells are not train cells, so they change neither the scaling nor the correction's fit. The run's own cells keep their coordinates (checked), and the half-cells' calls are checked to be exactly the parent's calls in the calls cache, split without loss.
- **Outputs.** A plot of the partner ratio by block is in `runs/<name>/split_cells/`, with `half_cells.tsv`.

**Sensitivity** (`[benchmark] regions_should` and `regions_shouldnt`, lists of BED files). This checks that the embedding draws on the regions it should, and not on those it should not.

For each file, every cell is also placed by that file's regions alone: its exact part of its position, from attribution ([Attribution: which DNA a cell's place comes from](attribution.md)). The `region:<file>` relation asks how often a cell's neighbours in the full embedding are also its neighbours in that region embedding, over the chance of that.

- "Should" files want this above 1: the neighbourhoods are recoverable from those regions.
- "Shouldnt" files want it about 1: their part of the position carries no neighbour structure.
- More files for your own `region:` metrics go in `regions`.

Choosing the files: use "should" regions that did not build the tree, or the recovery is partly built in. Be sure a "shouldnt" region carries no biology the question cares about (unmappable regions are safe; sex chromosomes depend on the question).

**Deviations** (`[benchmark] deviations`, a list of BED files whose fourth column is a label; `src/amtal/judge/deviations.py`). This asks whether a cell's neighbours share its hypomethylation or hypermethylation under labelled sets of regions. Examples are cell-type marker regions, or the gene bodies of each cell type's genes (methylated where the genes are active, and not among the tree's features).

A single region holds too few of one cell's calls to judge, so all regions with one label are pooled. A bin is under label L when one of its reference CGs lies in a region labelled L. So a bin can be under several labels, and a small region inside a window still has that window's calls (all of them, including calls at its CGs just outside the region). For each cell and label L, over the bins under L:

- **n** is the cell's calls under L, and **O** its methylated calls there.
- **E** is the sum, over those calls, of $\sigma(b_j + c)$: the bin intercept of the model the cell was scored on, shifted by the cell's level $c$. This is what an average cell at this cell's level would give. A label that is methylated in every cell, like gene bodies in general, therefore has no deviation.
- **dev** = (O − E) / n: above 0 is hyper, below 0 is hypo. It, z and the depth are empty when n is below `deviations_min_calls` (default 20).
- **z** = (O − E) / √(Σ q(1 − q)): the same deviation in binomial standard errors.
- **top hypo** and **top hyper** are the labels with the lowest and highest z among those the cell covers; they are empty when the cell has a z under fewer than 2 labels. They are chosen by z, not by dev, so that noise does not favour small labels.

The metrics:

- **Each label:** how much a cell's dev differs from its neighbours', over random cells. Below 1 means neighbours share the departure. It covers hypo and hyper alike.
- **Each file:** how often neighbours share the cell's top hypo label, and its top hyper label, over random cells.

The stratum is the cell's depth under the label (floor(log₂ n)). Neighbours are thus the nearest cells that cover the label at a similar depth, and cells without a value are left out. Without the stratum, an embedding that grouped cells by depth would score as if it shared biology, since deep cells' devs are less noisy and so closer together.

**Against shuffled labels.** Some of what a label's metric shows comes from the kind of regions rather than from the label. Gene bodies as a whole vary with stage and lineage, so neighbours can share a departure under any large set of gene bodies.

So each file also gets `deviation_shuffles` shuffled copies (default 3), `<file>__shuffled1` and so on. A copy has the same regions with the label column permuted over them, so each label keeps its number of regions but gets other regions of the file. The permutation's seed is the copy's number, so every run and every compared method uses the same copies.

Each metric of the file is then read as its ratio over shuffled labels: the file's value divided by the geometric mean of the copies' values, with the file's target. Example: a label's ratio is 0.50 and its two copies give 0.80 and 1.25 (geometric mean 1.0), so its ratio over shuffled is 0.50.

- A label's **deviation difference ratio over shuffled** below 1 means neighbours share the cell's departure under the real label more than under a label of the same size made of other regions of the file.
- The **same top label ratio over shuffled** above 1 means the real top labels are shared more than shuffled ones.
- One more row per file, **median label deviation difference over shuffled**, is the median over its labels (its n counts labels).

Only these rows are scored. The plain and shuffled rows stay in `benchmarks.tsv` without a target, as context. With `deviation_shuffles = 0` the plain rows are scored instead.

Reading deviations:

- **Deviations are relative.** The level is fitted from all of a cell's bins, so the departures sum to 0 over the genome. A label strongly hypomethylated in a lineage makes everything else look slightly hyper in it, and a label with no biology of its own can then track that lineage. Read a label's metric next to the others in its file.
- **Per-cell values** are in `runs/<name>/deviations/deviations.tsv`. Beside it, `labels.tsv` gives each label's regions, the reference CGs in them, its bins, the reference CGs of those bins, covered cells and median calls over the scored cells, cells with no call under the label included. A label with 0 bins, usually from chromosome names unlike the reference's, is also named in the log.
- **In your own metrics.** The per-cell values can also be used in your own `[[benchmark.metric]]` declarations, e.g. `relation = "close:dev.gene_bodies.neuron"` with `by = ["cluster"]`.
- **Gene bodies by cell type.** To label gene bodies by cell type from an RNA analysis's marker genes, use `amtal-regions markers` ([`markers`: cell types' marker genes as gene bodies](region-builders.md#markers-cell-types-marker-genes-as-gene-bodies)). A gene that marks several cell types then has each label.

**Your own scripts.** Anything the engine cannot express can be a script (`[benchmark] scripts`, paths), run as `SCRIPT CONTEXT.json OUT.tsv`; its rows join the metrics'.

**The contract.** A script is run as `SCRIPT CONTEXT.json OUT.tsv`. A `.py` file runs with AMTAL's Python, and anything else must be executable.

- `CONTEXT.json` holds:
  - the run folder and its `cells.tsv`;
  - the embedding's column names;
  - the cells' identifying columns;
  - the roles;
  - `evaluate`, `pool` and `neighbours`;
  - the partition twins' `cells.tsv` files, if made (`{partition: {"1": ..., "2": ...}}`).
- `OUT.tsv` has a header and the columns `benchmark`, `metric`, `value`, `n` (cells judged) and `note`.
- A script that does not apply writes a row with an empty value and a note saying why.
- A script that fails is recorded as a row with an empty value, and the other scripts still run.

`[benchmark] scripts` lists your scripts to run, as paths; by default none.

**Outputs.**
- Each judged run gets `benchmarks/`, holding:
  - `benchmarks.tsv`: the metrics' rows, then the scripts';
  - `cells.tsv`: the cells judged. Per cell, it says whether the run embedded it and whether it is in the cells of each partition's twin metrics and each region file's metrics;
  - `judged.json`: the store keys of the judging;
  - with scripts, `context.json` and one table per script.
- `runs/<name>__benchmarks/benchmarks.tsv` has every run's metrics. Besides a row's name (`metric`), four columns say what the row is, so that scripts need not take names apart:
  - `base`: the metric's own name;
  - `stat`: `value` for the metric's value, or `observed`, `neighbours`, `random` for the unscored rows beside it;
  - `by` and `by_value`: the `[benchmark] by` column and value the row is restricted to (empty over all cells).
- `runs/<name>__benchmarks/summary.tsv` has one row per metric (category, group, name, target), one column per run, and the `floor_log` column ("Floors" above).
- `runs/<name>__benchmarks/categories.tsv` counts each variant's metrics better, worse and within the floor, per category.
- `runs/<name>__benchmarks/variants.tsv` has one row per run: what it sets, its role (base, seed floor, variant, variant seed) and the run a seed copy copies, design warnings, and whether it was judged or failed.

The four files are rewritten after every run. A file that cannot be written yet is removed rather than left from an earlier call: `benchmarks.tsv` and `summary.tsv` until a run has been judged, `categories.tsv` while the base run has no results (for example when it failed).

**The judging is kept in the store**, like the stages. The split cells, the run's decomposition by region file, the deviations and the judged tables are each made once per key, and the run folder links to them (`benchmarks/`, `split_cells/`, `deviations/`, `attribution/regions/`). Judging a run again finds them.

- What a step depends on is in its key. So a changed BED file, script, `[benchmark]` setting, twin run or cells table makes it again, and nothing else.
- The deviations depend only on the stages up to the coefficients, so a sweep's variants that share their templates share them.
- A script that reads other files than its `context.json` names is not made again when those change. Change the script, or run `amtal clean` after removing the run's `benchmarks/judged.json`.

## `[benchmark]` settings

Every setting of the `[benchmark]` section, for reference. Only `unit` is needed to start; the rest have defaults or are inferred.

| setting | default | what it sets |
|---|---|---|
| `unit` | none | the column of the biological replicate (the roles table above) |
| `condition` | none | the columns of the biology units sharing it should match; left out: inferred as `[design] keep` |
| `within_unit` | none | the columns of technical factors that vary inside one unit; left out: inferred, the design's technical columns that vary inside a unit |
| `between_unit` | none | the columns of technical factors that separate whole units; left out: inferred, the design's technical columns constant inside every unit |
| `covariates` | `calls`, `level` | per-cell nuisance values, columns of the run's `cells.tsv` |
| `labels` | none | columns of independent cell labels |
| `by` | none | columns of the run's `cells.tsv`: every built-in metric on the cells table also for each of their values (e.g. a period column) |
| `evaluate` | `test` | the split values whose cells are judged |
| `pool` | `train`, `test` | the split values whose cells can be neighbours (never `holdout`) |
| `neighbours` | 30 | k, the neighbours each judged cell gets |
| `builtin_metrics` | true | whether the metrics made from the roles are judged |
| `seed_floor` | true | whether `amtal benchmark` also runs the base run's seed copies, for the floors |
| `seed_copies` | 1 | the number of seed copies of the base run (and, with `--full` and the holdout, of each variant) |
| `partitions` | none | genome partition BEDs: every judged run is also made on each half (the held-out-genome metrics) |
| `genome_halves` | none | partitions made from the reference, by `size`, `cgs` or `blocks` (see [Genome partitions](genome-partitions.md)), used like files in `partitions`; e.g. `["size"]` |
| `split_cells` | none | the blocks of the split-cell metrics, e.g. `["window", "10000"]`; none: not run |
| `split_cells_n` | 5000 | the test cells split into half-cells |
| `regions_should` | none | BED files the embedding should draw on (sensitivity) |
| `regions_shouldnt` | none | BED files the embedding should not draw on (sensitivity) |
| `regions` | none | more BED files, for your own `region:<file>` metrics |
| `deviations` | none | labelled BED files for the deviation metrics |
| `deviations_min_calls` | 20 | fewer calls under a label: the cell has no deviation there |
| `deviation_shuffles` | 3 | shuffled-label copies of each deviations file; its metrics are scored as their ratio over these (0: none, the plain metrics are scored) |
| `scripts` | none | your own benchmark scripts, as paths |
| `categories` | none | re-files a built-in group, e.g. `{split_cells = "biological"}` |

Declared metrics are `[[benchmark.metric]]` tables ("Declaring your own" in [The metric engine](#the-metric-engine)).
