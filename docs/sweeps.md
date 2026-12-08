# Sweeps

A sweep tries alternatives to your settings, each as a full run judged by the same `[benchmark]` metrics. You declare each alternative yourself in an optional `[sweep]` section:

```toml
[sweep]
seed = 0                                         # breaks ties in the order trees are tried
train_fraction = 0.25                            # every sweep run uses this share of the train cells (default 1)
test_fraction = 0.5                              # and of the test cells

[sweep.slow]                                     # SLOW
pseudogroups = [200, 300, 500]

[sweep.slow.trees]                               # SLOW
sources = ["stage", "brain", "ccre", "blocks"]   # the sources to combine (default: every [tree.sources] source)
priority = ["stage", "brain", "ccre", "blocks"]  # their order in a combination (default: [tree] order, then the rest)
ordered = true                                   # false: every order of each combination is a choice of its own
min_sources = 1
max_sources = 3                                  # default: all the swept sources

[[sweep.slow.designs]]                           # SLOW, one table per design
name = "plate"
keep = ["TimePoint"]
remove = ["plate"]                               # fit_within, fit_on: default [design]'s; "" unsets them

[[sweep.slow.designs]]
name = "plate+prep"
keep = ["TimePoint"]
remove = ["plate", "prep"]

[sweep.fast]                                     # FAST
agreement_power = [0.5, 0.75, 1.0]
clusters = [50, 100]
```

The commands:

```
amtal sweep SETTINGS --plan          # every variant in order, and the new model fits each needs; runs nothing
amtal sweep SETTINGS                 # every variant, run and judged in order (on the sweep's fractions)
amtal sweep SETTINGS --full VARIANT  # a chosen variant on all cells, with seed copies, against the base
amtal sweep SETTINGS --trees-only    # only the tree choices' trees and browser files (--no-browser: trees only)
```

**Two tiers.** The alternatives fall in two tiers by what a value costs. A setting in the wrong tier is an error that names the right one.

- **Slow**: each value costs hours at full scale.
  - **Trees** (`[sweep.slow.trees]`): combinations of the feature tree's sources.
  - **Designs** (`[[sweep.slow.designs]]`): named choices of kept and removed factors. Each design is declared whole, for a reason you can state. There is no grid over keep and remove separately.
  - **Slow settings** (`[sweep.slow]`): lists of values for `pseudogroups`, `region_set_pcs`, `max_templates`, `agreement_min`, `ridge`.
- **Fast**: only the embedding and its clusters are remade, in seconds to minutes.
  - **Fast settings** (`[sweep.fast]`): lists of values for `agreement_power` (`[method]`) and `clusters` (`[outputs]`).

What each slow value remakes:

- a tree: the tree and every stage after it;
- a design or `region_set_pcs`: the region-set embedding onward;
- `pseudogroups`: the pseudogroups onward;
- `max_templates` or `agreement_min`: the model onward;
- `ridge`: the coefficients onward.

**How a sweep runs.**

- **The grid.** Every combination of the declared alternatives is a variant. Anything not swept keeps its value from the settings file.
- **The order.** The slow choices are the cost, so each is followed by the whole fast grid before the next slow choice is made:
  - for each tree choice,
  - for each combination of slow settings,
  - for each design (every design is tried on a tree before the sweep moves to another tree),
  - every combination of fast settings.
- **Sharing.** Variants share the store. Any stage two variants share is made once: the calls, a tree, or the templates under several values of `agreement_power`. A variant already made is not run again. So you can stop and restart a sweep, and extending the grid runs only the new variants. `--plan` counts the model fits still to make, partition twins included, so you see the cost before starting.
- **Judging.** With a `[benchmark]`, `amtal sweep` runs `amtal benchmark`: the base run and its seed copies first, then every variant in order, each judged in full (partition twins too).
- **A failed variant.** A variant that fails is recorded and the sweep goes on. Examples are a design naming a missing column, or a tree whose drop_unlabeled sources never meet.

**Outputs.** `runs/<name>__benchmarks/` holds:

- `categories.tsv`: per variant and category, the metrics better, worse and within the floor against the base run (see [Metric categories](benchmarks.md#metric-categories));
- `summary.tsv`: one row per metric (with its category and target), one column per run, and `floor_log`;
- `benchmarks.tsv`: every row;
- `variants.tsv`: one row per run, with what it sets and whether it was judged or failed.

All four are rewritten after every run, so you can read a sweep part way. Without a `[benchmark]`, `runs/<name>__sweep/variants.tsv` lists the variants run.

**A fraction of the cells.** `train_fraction` and `test_fraction` make every sweep run use a fixed sample of the cells. The base and its seed copies use the same sample, so all of them are compared on the same cells.

- Each cell gets a number between 0 and 1 from a hash of its h5 file and dataset. The cell is used when that number is below its split's fraction. A 25% sample therefore lies inside the 50% sample, and the sample is the same for every seed.
- Train cells outside the sample neither learn nor are embedded. Test cells outside it are not embedded (status `not sampled`). Holdout cells are always embedded.
- Sweep runs on a fraction are named `<name>__sample<train>[-<test>]__…`, so they never replace runs on all cells.
- The adaptive windows always come from all train cells, so every run shares the calls cache.
- Changing only the test fraction reuses everything up to the coefficients.

**The choice on all cells.** `amtal sweep SETTINGS --full VARIANT …` reruns the named variants (as `variants.tsv` names them) on all cells. Some settings interact with the number of cells, so confirm a winner on a fraction here.

- Each variant gets its own `seed_copies`, and the base on all cells runs with its seed copies alongside.
- Results go to `runs/<name>__full/`.
- A variant's floor here uses its own noise as well as the base's (see "Floors" under [Benchmarks](benchmarks.md)).

Details:

- **Which tree next.** The settings' own `[tree] order` comes first, if it is one of the choices. After that, each next tree is the one farthest from all those already tried. The distance between two trees is 1 − (shared sources ÷ all sources of the two), plus 0.25 × the share of positions holding different sources. So the same sources in another order are close, but not equal. Ties are broken at random by `[sweep] seed`. A sweep stopped part way has tried the most varied trees.
- **Names.** A variant is named `<name>__<tree>__<design>__<setting>=<value>…`, with one part per swept tier. When the sweep uses a fraction of the cells, `__sample<f>` follows `<name>`. For example: `moma__stage+brain__plate__pseudogroups=300__agreement_power=0.75`. A number is written as short as it can be without losing digits (`1`, `0.5`, `0.1234561`). Two variants with the same name stop the sweep.
- **Cleaning.** `amtal clean` keeps the stages and the judging of:
  - every run folder;
  - every plain sweep (`runs/<name>__sweep/sweep.json`);
  - the trees of `--trees-only` sweeps (`runs/<name>__sweep/trees.json`, a file of its own so a later plain sweep does not overwrite it);
  - every tree whose browser files are in a run folder (`runs/<name>/tree/tree_key.txt`, written by `amtal tree`).

  A tree exported with `amtal tree --out` elsewhere is not seen.
