# Describing your experiment

Single-cell methylation data usually carries technical differences between batches (plates, libraries, sequencing runs) on top of the biology you want to see. AMTAL removes the technical differences you name and keeps the biological ones you name. You name them in `[design]` by pointing to columns of the cells table.

- `remove` names the technical factors to remove, for example `plate`.
- `keep` names the biological factors that must not be removed along with them, for example `timepoint`, genotype or treatment.
- `fit_within` (optional) names a column for sets of batches that are completely separate, for example two experiments with different samples and plates. Each set is corrected on its own.
- `fit_on` (optional) says which train cells the correction learns from, for example `"sample_type = 'embryo'"` to leave out control cells that are unlike the samples. It is checked cell by cell, so it can name any column. Every cell is still corrected.
- `fold` names the column giving each cell's fold, 0 or 1. You make it before the run. Cells that share technical noise beyond the plate, such as the cells of one well, should be in the same fold. Each combination of kept and removed factors (each timepoint on each plate) should have train cells in both folds. Alternating wells between the folds within each timepoint on each plate does both.

**How the correction works.** The correction learns only from **fitting cells**: train cells that satisfy `fit_on` and have a value in every design column. It averages the fitting cells that share every kept and removed factor, for example each timepoint on each plate, and each such combination counts once in the fit, however many cells it has. It then asks how much of each average is explained by biology (the kept factors) and how much by the plate (the removed factors), within each `fit_within` block separately. It subtracts the plate part from every cell on that plate: train, test and holdout cells, and cells that fail `fit_on`.

The correction only works if the design lets biology and plate be told apart, so timepoints (the kept factors) must be spread across plates. The ideal is every plate holding samples of every timepoint. The correction fails when groups of plates and groups of timepoints never meet. For example, if all early samples are on plates 1 and 2 and all late samples on plates 3 and 4, the difference between those plates and the difference between early and late are the same thing to the method. The run then stops and says so, rather than silently removing biology.

**Cells left uncorrected.** Some cells cannot be corrected without fitting on cells the method must not learn from. AMTAL leaves them as they are:

- A block (a `fit_within` value) with no fitting cells is not corrected at all, rather than fitted on its test or holdout cells. An example is a prep whose cells are all holdout.
- A plate with no fitting cells in its block has no fitted effect, so its cells are not corrected for the plate. An example is a plate of control cells only.

The run's `effects.tsv` (in the region_embedding and embedding stages) shows which cells these are. Each block, removed factor and level has a row with its cells, its fitting cells and the size of its effect. A row with 0 fitting cells marks cells left uncorrected.

## Making the split and folds

`amtal split` writes a copy of the cells table with the `split` and `fold` columns made by rules you state. It never changes the settings' own table. To use the new table, point `[data] cells` at it.

```
amtal split SETTINGS --out cells_split.tsv --group well --holdout 0.1 --holdout-by embryo --test 0.2
```

| option | meaning | default |
|---|---|---|
| `--group` | a column whose cells share technical noise (a well, a plate, a library). All cells of a group get the same split and fold, even when the group spans strata (a plate holding several timepoints). The one exception is a group that shares cells with a held-out unit (a plate across embryos when whole embryos are held out): the checks list it | each cell alone |
| `--holdout`, `--holdout-by` | the share of whole units held out (embryos, organoids, donors), or of groups if no unit column is given. A unit is always held out whole | no holdout |
| `--test` | the share of each stratum's cells (not held out) put in test groups | no test cells |
| `--stratify` | columns every split should cover: holdout and test cells are drawn within each of their combinations (the option with no columns: no strata) | `[design] keep` |
| `--balance` | columns whose every combination needs train cells in both folds (the option with no columns: the folds are balanced over all cells only) | `[design] keep` and `remove` |
| `--seed` | the random draws | 0 |

A missing value in any of these columns counts as one value of its own (an empty field in the TSV file).

`<out>.summary.tsv` counts the cells per stratum, split and fold.

**How the split is made.** Each unit and each group has a **home stratum**: the stratum that holds most of its cells. A tie goes to the stratum whose values sort first. The steps:

1. **Holdout.** Within each stratum, ⌊share × units + 0.5⌋ of the units at home there are drawn at random. A half rounds up, so 5 units at a share of 0.1 give 1. Every cell of a drawn unit is held out, in whichever stratum it is. A stratum's last unit is never drawn. A unit spanning strata can still leave another stratum without train cells, and the checks report it.
2. **Test.** Within each stratum, the groups at home there are taken in random order and made test until they hold the test share of those groups' cells (cells not held out). The first group is always taken, whatever its size. A later one is skipped if it would bring the test cells above 1.5 × the share. At least one group stays train. Every cell of a drawn group becomes test, in whichever stratum it is, so a plate spanning two timepoints is test in both or train in both.
3. **Folds.** Within each balance combination, groups are taken in random order, and each goes to the fold that so far has fewer of that combination's cells of its split. A group spanning several combinations goes with the one holding most of its cells. The folds come out within one group's size of equal.
4. **Checks.** No group may span splits, every balance combination needs train cells in both folds, and every stratum needs train cells. Problems are printed and not fixed. A single-well plate, for example, can only be in one fold.

Each step works on a table with one row per unit or group, so the time grows in proportion to the number of cells (about 0.2 s for 20,000 cells, each its own group).
