# Terms

These terms are specific to AMTAL. You do not need to read the list first: come back to it when a word is unclear. Each term is defined before any term that uses it.

- **Call.** A cell's measurement at one CG, 1 if methylated and 0 if not. A cell's reads at a CG on both strands are taken together, and a CG whose reads disagree is left out.
- **Cells table.** A table with one row per cell, giving where its calls are (an h5 file and the dataset within it) and what the experiment's design says about it (its sample, plate, timepoint and so on). The design columns are categorical. Every distinct value is its own category, so a number such as a timepoint of 9.5 is a label, not a quantity, and the method fits no trends across values.
- **Split.** A column of the cells table that gives each cell one of three roles, `train`, `test` or `holdout`. Train cells are the cells the method learns from. Everything it fits is fitted on them and applied to every cell. Test and holdout cells are embedded but never fitted on. The two labels mark cells set aside for judging the embedding (test) and cells set aside untouched (holdout). You choose the assignment, for example by sample, so that whole samples are held out. Every cell is embedded, whatever its split (unless a sweep's fraction leaves it out; see [Sweeps](sweeps.md)).
- **Kept and removed factors.** Columns of the cells table that describe the experiment's design. Removed factors are technical, such as the plate, and their effects are subtracted. Kept factors are biological, such as the timepoint, and are protected from that subtraction. See [Describing your experiment](experiment.md).
- **Window.** The unit the calls cache counts calls in: a stretch of the genome holding at least one CG and spanning less than 200 bp. By default windows are adaptive: the 200 bp tiling restarted at breaks, places where methylation changes sharply, so that no window mixes CGs on both sides of such a change (see [Adaptive windows](adaptive-windows.md)).
- **Bin.** The model's unit: a window of the calls cache, one to one, unless `bin_bp` is set (a multiple of `[windows] bp`), in which case windows are pooled by their start into tiles of that size.
- **Region set.** A set of genomic regions, not necessarily next to each other, whose calls are pooled. Region sets are given as a BED file whose 4th column names the set, or built by the feature tree from labelled BED files (see [The feature tree](feature-tree.md)).
- **Source file (of the feature tree).** The labelled BED file, without overlapping intervals, that one source of the feature tree reads (`[tree.sources.NAME] file`). Its labels split the CGs into groups. Several such files are combined into one beforehand with the region builder `combine`.
- **Genome partition.** A BED file that puts regions of the genome into two halves, 1 and 2 (`[run] partition`, `[benchmark] partitions`; see [Genome partitions](genome-partitions.md)). It is unrelated to the partitions the region builder `combine` joins, despite the shared word.
- **Region-set embedding.** Each cell's methylation in every region set, relative to its own overall level, with the removed factors subtracted and reduced to its leading principal components.
- **Pseudogroup.** A k-means cluster of cells in the region-set embedding.
- **Profile.** A pseudogroup's train cells' calls summed per bin.
- **Template.** A genome-wide methylation pattern over the bins, learned from the pseudogroups' profiles. Each template is a way in which pseudogroups differ from each other.
- **Loadings.** A template's values, one per bin.
- **Fold.** One of two halves of the cells, given as 0 or 1 in a column of the cells table. Each fold's train cells make their own pseudogroup profiles, from which the template values per bin are fitted, and each cell is placed using the values of the fold it is not in. This cross-fitting covers the per-bin values only: which templates exist and are kept is decided from both folds together, and the pseudogroups are clustered on all train cells (see [The method](method.md), Cross-fitting).
- **Fold agreement.** How alike the two folds learn a template, measured as the cosine of their two versions of it. Only templates whose agreement reaches a set minimum are kept.
- **Coefficient.** A cell's weight on a kept template, meaning how strongly the cell shows that pattern.
- **Embedding.** Each cell's coefficients, scaled, weighted by their templates' fold agreement and with the removed factors subtracted. It has one axis per kept template.
- **Stage.** One step of a run, such as finding the pseudogroups.
- **Store.** The folder holding every stage's outputs, shared by all runs.
- **Key.** A short hash of a stage's settings and inputs, naming that stage's folder in the store. A stage whose key is already in the store is not run again.
