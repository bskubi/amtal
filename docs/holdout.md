# The holdout: judging the final choice once

Run this once, at the end, to get benchmark values for your final choice that no choice was fitted to. You can skip it until a sweep has chosen a variant.

```
amtal holdout SETTINGS --variant VARIANT      # or without --variant: the base only
```

Every other command judges test cells, and a sweep chooses among many variants by those judgements. The winner's test-cell values are therefore biased upward, since it won partly by luck. Holdout cells are embedded by every run but never judged. Judging them once, for the base and the chosen variant, gives values that no choice was fitted to.

That only works once. As soon as holdout results are seen, any further change made because of them turns the holdout into one more set of cells the choice was fitted to.

Report the holdout values whatever they show.

How the command works:

- **All cells only.** The base and the chosen variant run on all cells, each with its seed copies (`seed_copies`) for the floors. Any that are missing are made. These are the same runs as `sweep --full` makes. Name a variant as `variants.tsv` or `--full` names it. `--variant` needs a `[sweep]`.
- **Confirmed.** The command prints what spending the holdout means and goes on only when you type `spend the holdout`.
  - Without a terminal, for example under nohup, pass it as `--confirm "spend the holdout"`.
  - Without a terminal and without `--confirm`, the command stops, untouched.
  - Any other `--confirm` text stops it at once, untouched, saying the text must be exactly that.
- **Once.** `<runs>/HOLDOUT_SPENT.json` records when the holdout was spent, by which settings and for which runs. While it exists, the command refuses to run. You can delete it. That removes the record, not the fact that the results have been seen.
  - The file is written before any result exists.
  - When the judging ends, the file gets each run's status and the outcome: `done` when every run was judged, `finished with failures` otherwise, or `stopped: <error>`.
- **Judged like the test cells.** Every `[benchmark]` metric runs with `evaluate = holdout` and the settings' `pool` plus `holdout` (by default `train, test, holdout`).
  - Results go to each run's `benchmarks_holdout/`, never over its test-cell results.
  - Half-cells of holdout cells go to `split_cells_holdout/`.
  - `runs/<name>__holdout/` holds `summary.tsv`, `categories.tsv` (the variant against the base) and `variants.tsv`.
