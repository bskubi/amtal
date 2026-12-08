# AMTAL

AMTAL embeds single cells from their sparse CG methylation calls. You give it a table of cells and the files holding their calls. It gives back a table with every cell's place in an embedding, ready for clustering and plotting.

It works in four steps:

1. **Region sets.** It groups the genome's CGs into region sets. You can give these as a table, or let a feature tree build them from labelled BED files.
2. **Pseudogroups.** It groups cells into pseudogroups by their methylation in those region sets.
3. **Templates.** It learns genome-wide methylation templates from the pseudogroups' profiles.
4. **Coefficients.** It places every cell by its coefficients on the templates.

Every stage is saved in a checkpoint store, so a second run with other settings redoes only the stages those settings reach.

The name stands for Annotation-guided Methylation Template Axes for Left-out cells:

- The annotations are the labelled regions the feature tree is built from.
- The template axes are the methylation templates, on which a cell's coefficients are its coordinates.
- The cells are left out because each cell is placed on template values fitted from the other fold of cells, not from its own.

## Where to look

| you want to | read |
|---|---|
| run AMTAL on your own cells for the first time | [Install](#install), [Getting started](#getting-started) |
| tell it which differences are technical and which are biology | [Describing your experiment](#describing-your-experiment) |
| build region sets from annotations | [The feature tree](#the-feature-tree), [Region builders](#region-builders-amtal-regions) |
| compare settings and judge the embeddings | [Sweeps](#sweeps), [Benchmarks](#benchmarks), [The atlas](#the-atlas-a-sweep-in-headway) |
| cluster the embedding you chose | [Leiden clustering](#leiden-clustering-of-the-chosen-embedding) |
| look up a command, a setting or an output file | [Use](#use), [Settings](#settings), [Outputs](#outputs) |
| look up a word | [Terms](#terms) |
| follow the maths | [The method](#the-method), [The method's headway](#the-methods-headway) |
| read the code | [ARCHITECTURE.md](ARCHITECTURE.md) (its layers, the stages and one line per module), [Stages](#stages), [Tours of the code](#tours-of-the-code) |

## Install

With conda or mamba, from this folder:

```
mamba env create -f environment.yml
mamba activate amtal
```

This makes an environment named `amtal` with Python 3.12 and AMTAL installed in editable mode with every optional part.

With uv instead:

```
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[test]"
```

Or into an environment of your own: `mamba create -n amtal python=3.12`, then `python -m pip install -e ".[test]"` in that environment.

AMTAL needs Python 3.12 or 3.13. A dependency, `pybigtools` (the genome-browser files), has no build for Python 3.14 or later yet. pip refuses newer versions with a message rather than trying to compile it.

The optional parts, if you install with pip or uv:

- Add `umap` to the extras (`".[test,umap]"`) for a UMAP layout in the outputs (`[outputs] umap = true`) and its plots (`umap_colors`).
- Add `headway` (`".[test,umap,headway]"`, headway 0.13 or later) for the sweep's atlas and the method's headway. See [The method's headway](#the-methods-headway) and [The atlas](#the-atlas-a-sweep-in-headway).

## Getting started

Three commands take you from a metadata table to a first embedding. The metadata table has one row per cell: its h5 file, its barcode in that file, and whatever is known about it.

```
amtal init --metadata cells_meta.tsv --h5 path --barcode barcode --reference hg38_cgs.npz \
    --out myproject --unit organoid --keep day --remove prep --group well
amtal check myproject/settings.toml
amtal benchmark myproject/settings.toml
```

What each command does:

1. `init` sets up the project. It finds each cell's calls table in its h5 file, works out the position base, makes the split and fold columns, and writes `myproject/cells.tsv` and a commented `myproject/settings.toml`.
2. `check` reads everything a run needs and reports every problem at once.
3. `benchmark` makes the run and judges it.

You need nothing else for a first run. Without region sets of your own, AMTAL uses the default genome blocks. Without benchmark roles beyond the unit, it infers the rest. Once the first run works, add a feature tree ([The feature tree](#the-feature-tree), [Region builders](#region-builders-amtal-regions)) and compare.

Details of `init`:

- It looks for the calls table at amethyst's `/CG/<barcode>/1`, or in the other layouts it lists.
- In the example, the split puts 20% of each day's cells in test, keeps every well whole, and balances the folds over day and prep.

The options of `init`:

| option | meaning |
|---|---|
| `--metadata` | the metadata table (TSV, or CSV by a `.csv` name); every column is carried into the cells table |
| `--h5` | its column with each cell's h5 file (relative paths: from the metadata table's folder) |
| `--barcode` or `--dataset` | its column with each cell's name in the h5 file, or with the path of its calls table there |
| `--reference` | the reference genome (FASTA or `.npz`) |
| `--out` | the project folder (an existing `settings.toml` or `cells.tsv` is kept unless `--force`) |
| `--unit` | the biological replicate column, for the benchmark |
| `--keep`, `--remove` | the columns the correction keeps (biology) and removes (technical) |
| `--group` | a column whose cells always share split and fold, such as a well |
| `--test`, `--holdout`, `--holdout-by`, `--seed` | the test share (default 0.2), the held-out share of units (default 0) and the column held out whole (default the unit), as `amtal split` |

## Use

Every command takes the settings file. Start with `check`.

```
amtal init ...              # a new project's cells table and settings (see [Getting started](#getting-started))
amtal check SETTINGS        # everything a run needs, checked before anything long starts (start here)
amtal run SETTINGS          # every stage not yet in the store, then the run folder
amtal status SETTINGS       # each stage's key and whether it is done
amtal clean SETTINGS        # remove store folders that nothing in the settings' runs folder refers to
amtal tree SETTINGS         # only the feature tree, written for genome browsers (no cells table needed)
amtal plot SETTINGS         # UMAP plots of a finished run: [outputs] umap_colors, or --columns c1 c2 ...
amtal split SETTINGS --out NEW.tsv   # a copy of the cells table with split and fold made by rules
amtal sweep SETTINGS        # every [sweep] variant, run and judged; --plan, --trees-only, --full VARIANT
amtal benchmark SETTINGS    # every judged run made if missing, then judged ([benchmark]); --list
amtal split-cells SETTINGS  # test cells split into half-cells: how close the halves land (finished run)
amtal attribute SETTINGS --chunks ...   # which chunks of the genome each cell's place comes from
amtal holdout SETTINGS      # the holdout cells judged once, on all cells, after confirmation
amtal atlas SETTINGS        # the sweep's headway atlas: every judged run in one page
amtal leiden SETTINGS       # Leiden clustering of the chosen embedding over the [leiden] grid
```

`AMTAL COMMAND --help` lists a command's options. `src/amtal/cli.py` has one short function per command. The settings file is described under [Settings](#settings).

### The inputs a run reads

**The cells table** has one row per cell. It gives:

- the path of the h5 file holding the cell's calls;
- the path of its calls within that file (its dataset, for example amethyst's `/CG/<name>/1`);
- its split and its fold;
- the columns named by the kept and removed factors.

The design columns are read as categories, whatever their type. A cell is identified by its h5 file and dataset together, and no two rows may name the same pair. Every column is carried through to the outputs as given.

**Reading calls.** Each dataset is a table with columns `chr`, `pos`, `c` (methylated reads) and `t` (unmethylated reads). AMTAL reads them by column name, as amethyst writes them. Positions count from 0 unless you set `position_base` to 1.

The table has no strand. A row at position s is the + strand C of the CG at s or the − strand C of the CG at s − 1. A row on neither is not a call.

The calls stage stops with an error if fewer than `min_reference_match` (90% by default) of the rows land on a reference CG. That points to a wrong reference, or to positions counted from the other base.

Details:

- The share is checked after the first chunk of cells (at least 256) as well as over all cells, so a wrong reference stops the stage within minutes.
- The setting is not part of the calls stage's key. Raising it later does not re-check a calls cache that was already made.

## Terms

These terms are specific to AMTAL. You do not need to read the list first: come back to it when a word is unclear. Each term is defined before any term that uses it.

- **Call.** A cell's measurement at one CG, 1 if methylated and 0 if not. A cell's reads at a CG on both strands are taken together, and a CG whose reads disagree is left out.
- **Cells table.** A table with one row per cell, giving where its calls are (an h5 file and the dataset within it) and what the experiment's design says about it (its sample, plate, timepoint and so on). The design columns are categorical. Every distinct value is its own category, so a number such as a timepoint of 9.5 is a label, not a quantity, and the method fits no trends across values.
- **Split.** A column of the cells table that gives each cell one of three roles, `train`, `test` or `holdout`. Train cells are the cells the method learns from. Everything it fits is fitted on them and applied to every cell. Test and holdout cells are embedded but never fitted on. The two labels mark cells set aside for judging the embedding (test) and cells set aside untouched (holdout). You choose the assignment, for example by sample, so that whole samples are held out. Every cell is embedded, whatever its split (unless a sweep's fraction leaves it out; see [Sweeps](#sweeps)).
- **Kept and removed factors.** Columns of the cells table that describe the experiment's design. Removed factors are technical, such as the plate, and their effects are subtracted. Kept factors are biological, such as the timepoint, and are protected from that subtraction. See [Describing your experiment](#describing-your-experiment).
- **Window.** The unit the calls cache counts calls in: a stretch of the genome holding at least one CG and spanning less than 200 bp. By default windows are adaptive: the 200 bp tiling restarted at breaks, places where methylation changes sharply, so that no window mixes CGs on both sides of such a change (see [Adaptive windows](#adaptive-windows)).
- **Bin.** The model's unit: a window of the calls cache, one to one, unless `bin_bp` is set (a multiple of `[windows] bp`), in which case windows are pooled by their start into tiles of that size.
- **Region set.** A set of genomic regions, not necessarily next to each other, whose calls are pooled. Region sets are given as a BED file whose 4th column names the set, or built by the feature tree from labelled BED files (see [The feature tree](#the-feature-tree)).
- **Source file (of the feature tree).** The labelled BED file, without overlapping intervals, that one source of the feature tree reads (`[tree.sources.NAME] file`). Its labels split the CGs into groups. Several such files are combined into one beforehand with the region builder `combine`.
- **Genome partition.** A BED file that puts regions of the genome into two halves, 1 and 2 (`[run] partition`, `[benchmark] partitions`; see [Genome partitions](#genome-partitions)). It is unrelated to the partitions the region builder `combine` joins, despite the shared word.
- **Region-set embedding.** Each cell's methylation in every region set, relative to its own overall level, with the removed factors subtracted and reduced to its leading principal components.
- **Pseudogroup.** A k-means cluster of cells in the region-set embedding.
- **Profile.** A pseudogroup's train cells' calls summed per bin.
- **Template.** A genome-wide methylation pattern over the bins, learned from the pseudogroups' profiles. Each template is a way in which pseudogroups differ from each other.
- **Loadings.** A template's values, one per bin.
- **Fold.** One of two halves of the cells, given as 0 or 1 in a column of the cells table. Each fold's train cells make their own pseudogroup profiles, from which the template values per bin are fitted, and each cell is placed using the values of the fold it is not in. This cross-fitting covers the per-bin values only: which templates exist and are kept is decided from both folds together, and the pseudogroups are clustered on all train cells (see [The method](#the-method), Cross-fitting).
- **Fold agreement.** How alike the two folds learn a template, measured as the cosine of their two versions of it. Only templates whose agreement reaches a set minimum are kept.
- **Coefficient.** A cell's weight on a kept template, meaning how strongly the cell shows that pattern.
- **Embedding.** Each cell's coefficients, scaled, weighted by their templates' fold agreement and with the removed factors subtracted. It has one axis per kept template.
- **Stage.** One step of a run, such as finding the pseudogroups.
- **Store.** The folder holding every stage's outputs, shared by all runs.
- **Key.** A short hash of a stage's settings and inputs, naming that stage's folder in the store. A stage whose key is already in the store is not run again.

## Settings

A run is described by one TOML settings file. Its sections are `[data]`, `[design]`, `[method]`, `[tree]`, `[windows]` and `[run]` (below), and the optional `[sweep]`, `[benchmark]` and `[leiden]` (described in their own chapters). `examples/settings.toml` is an example, and `src/amtal/io/settings.py` holds every setting as a field of one dataclass per section.

Every section is read by the same rules:

- A setting the section does not have is an error, so a misspelled setting never passes unnoticed. So is a missing required setting, and a section that does not exist.
- Each value must have the setting's type. A setting that takes a list needs a list, even for one item (`keep = ["timepoint"]`, never `keep = "timepoint"`). Integers must be integers, true/false settings `true` or `false`. A section must be a table (`[sweep]` with settings under it), never a plain value (`sweep = 3`).
- Paths are relative to the settings file's folder.
- An empty text (`""`) leaves a setting whose default is none unset, as if it were not given.
- Names that become folder names (`[run] name`, sweep design names, tree source names) must be non-empty and contain no `/` (and not be `.` or `..`).

### `[data]`, the inputs

These settings say where your data is: the cells table, the reference genome and, if you have them, region sets. Only `reference` is required by every command.

| setting | default | what it sets |
|---|---|---|
| `cells` | (required by every command but `tree`) | the cells table, a tab-separated file |
| `reference` | (required) | the reference genome the reads were aligned to, as a FASTA file (plain or gzipped) or an `.npz` of CG positions per chromosome |
| `genome` | none | the genome's name, such as `hg38`, for the tree's browser files (track hub and IGV session); no stage uses it |
| `h5` | `h5` | the cells table's column giving each cell's h5 file |
| `dataset` | `dataset` | the cells table's column giving the path of each cell's calls within its h5 file |
| `region_sets` | none | a BED file of region sets, whose 4th column names each region's set. Give this or a `[tree]` section, or neither: then the region sets are genome blocks (`blocks_bp`) |
| `blocks_bp` | 1000000 | with neither `region_sets` nor a `[tree]`: the region sets are each chromosome cut into blocks of this many bp (about 2,700 for hg38 at 1 Mb), named by position (`chr1:0Mb`, `chr1:1Mb`, …). A first run needs no region sets of its own; a tree can follow |
| `chromosomes` | every chromosome named `chr<number>` or `<number>`, in numeric order | the chromosomes used, in order. Required for any other naming (for example `2L` or `NC_000001.11`): without it, the run stops and lists the reference's records |
| `chrom_sizes` | the reference's sizes | a chromosome sizes file (UCSC `.chrom.sizes`: name and length per line), for the tree's browser files. Without it the sizes come from the reference: a FASTA (read again for them, about a minute for a mammalian genome) or an `.npz` made by `amtal-regions reference`, which stores them; an `.npz` without sizes gives each chromosome's last CG + 2 |
| `min_reference_match` | 0.9 | the share of h5 rows that must land on a reference CG (see "Reading calls") |
| `position_base` | 0 | 0 if the positions in the h5 tables count from 0, 1 if they count from 1 |

### `[design]`, the experiment

These settings name columns of the cells table. [Describing your experiment](#describing-your-experiment) explains how to choose them.

| setting | default | what it sets |
|---|---|---|
| `split` | `split` | the column giving each cell's split |
| `fold` | `fold` | the column giving each cell's fold |
| `remove` | none | the columns of the removed factors, as a list |
| `keep` | none | the columns of the kept factors, as a list |
| `fit_within` | none | a column whose values are separate sets of batches, each corrected on its own |
| `fit_on` | all train cells | an SQL condition on the cells table choosing which train cells the correction learns from. Every cell is still corrected |

### `[method]`, the free settings of the method

These are the method's own choices: how many pseudogroups and templates it uses, and how it keeps, shrinks and weights them.

| setting | default | what it sets |
|---|---|---|
| `region_set_pcs` | 30 | the number of principal components in the region-set embedding |
| `pseudogroups` | 300 | the number of pseudogroups |
| `bin_bp` | none | unset: the bins are the cache's windows. A positive number (a multiple of `[windows] bp`): windows pooled by their start into tiles of that many bp |
| `max_templates` | 400 | the most templates learned (at most half the number of pseudogroups are learned in any case) |
| `agreement_min` | 0.15 | the fold agreement a template needs to be kept |
| `ridge` | 1.0 | how strongly coefficients are shrunk toward zero when a cell's calls say little about them |
| `agreement_power` | 0.75 | how strongly each axis of the embedding is weighted by its template's fold agreement (each axis is multiplied by the agreement to this power) |

### `[outputs]`, what is made from the finished embedding

These settings choose what AMTAL makes from the finished embedding: clusters and UMAP plots. None of them is part of the embedding. Changing them remakes only the clusters stage and the run folder. The benchmarks also use the clusters as the cells' state when `[benchmark] labels` is empty.

| setting | default | what it sets |
|---|---|---|
| `clusters` | 100 | the number of k-means clusters of the embedding |
| `umap` | false | whether to add a UMAP layout to the outputs (needs the `umap` extra) |
| `umap_colors` | none | `cells.tsv` columns to plot the UMAP by, one plot each (needs `umap = true`): metadata such as `TimePoint`, `plate` or `prep`, or the run's own `calls`, `level`, `cluster`. Each entry can set its colouring (see Outputs, `umap/`) |

### `[tree]`, the feature tree (instead of `[data] region_sets`)

Give a `[tree]` section when you want AMTAL to build the region sets from labelled BED files, instead of giving `[data] region_sets`. [The feature tree](#the-feature-tree) explains what the tree does. An example with three sources:

```toml
[tree]
order = ["celltype", "brain", "blocks"]
min_cgs = 1000

[tree.sources.celltype]
file = "celltype/regions.bed"      # made by amtal-regions combine from several files
drop_unlabeled = true

[tree.sources.brain]
file = "fetal_brain_states.bed"

[tree.sources.blocks]
file = "blocks.bed"
```

| setting | default | what it sets |
|---|---|---|
| `order` | (required) | the sources, by name, in the order the tree splits by them |
| `min_cgs` | (required) | the fewest CGs a node of the tree may have |

Each source is a subsection `[tree.sources.NAME]` with two settings:

- `file` is one labelled BED file without overlapping intervals.
- `drop_unlabeled` is true or false, and false by default.

The source's labels are written `NAME:label`. To build a source from several files, first combine them into one with the region builder `combine` ([Region builders](#region-builders-amtal-regions)), then give its `regions.bed`.

### `[windows]`, the calls cache's windows

These settings shape the windows of the calls cache ([Adaptive windows](#adaptive-windows)). They are the settings tested on the MOMA data, and they are best left as they are.

| setting | default | what it sets |
|---|---|---|
| `delta` | 0.3 | a break: the dense runs on either side differ in pooled level by at least this |
| `bp` | 200 | the tile size: windows are `bp` tiles restarted at breaks, so each spans less than `bp`. The breaks do not depend on it, so runs that differ only in `bp` share the breaks stage but each builds its own calls cache |
| `dense`, `dense_bp` | 3, 100 | a dense run: at least `dense` CGs within `dense_bp` bp of the gap. No two breaks are closer than `dense_bp` |
| `min_calls` | 30 | pooled calls a dense run needs |
| `cells` | 20000 | training cells pooled for the levels (drawn with a fixed seed, so every run of a cells table has the same windows) |

### `[run]`, where and how

These settings say where a run's files go and how it runs: its folders, its name, its seed and its number of worker processes.

| setting | default | what it sets |
|---|---|---|
| `store` | `store` | the store's folder, shared by every run that names it |
| `runs` | `runs` | the folder holding the run folders |
| `name` | `default` | the run's name and its run folder's name (non-empty, without `/`) |
| `seed` | 0 | the seed of the k-means steps |
| `partition`, `half` | none | with both, the run sees only one half (1 or 2) of a partition BED (see [Genome partitions](#genome-partitions)); without, the whole genome |
| `workers` | 1 | the number of processes reading h5 files and fitting cells. The two passes over the h5 files read at least 128 cells per worker at a time, so that every worker has work; their memory grows with the number of workers |

## Describing your experiment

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

### Making the split and folds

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

## Checking a setup

`amtal check SETTINGS` finds a setup's problems before anything long starts. It reads the settings, the cells table, a sample of the h5 files, the reference and the region-set files, and reports every problem it finds in one pass. It writes nothing. Each line of its report is OK, NOTE, WARN or FAIL. The command exits with status 1 if anything failed.

| check | what it looks at |
|---|---|
| settings | the file loads: every setting known and of the right type |
| files | the reference, the cells table, the region sets (a tree's source files or `[data] region_sets`) and the `[benchmark]` files exist |
| cells | the cells table reads (columns, split and fold values, no repeated cell); cells by split and train cells by fold |
| h5 files | every h5 file exists; for 40 sampled cells, spread over the files, the calls dataset exists with columns `chr`, `pos`, `c`, `t`, and at least `min_reference_match` of their rows land on reference CGs |
| position base | the share of positions exactly on a CG's C counting from 0 and from 1; FAIL, naming the value to set, when the other base fits better by 20 points or more (the run's own check accepts a call on the C or one after, so a base that is off by one can pass it) |
| design | the correction can be fitted (removed factors can be told apart from kept ones); WARN for combinations of kept and removed factors with train cells in one fold only |
| sizes | `pseudogroups` and `[outputs] clusters` are at most the train cells |
| region sets | per source (or region-set file): its labels and the share of the reference's CGs they cover; WARN under 1% of CGs or over 1,000 labels; a NOTE when the default genome blocks are used |
| benchmark | every role, given or inferred; FAIL for role columns missing from the cells table or no cells to judge; WARN where the design and the roles disagree |
| disk | free space where the store goes |

## Stages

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


## Outputs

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

## The method

This section is the formal statement of the method. Read it when you need to know exactly what a number in the outputs means; you can run AMTAL without it. The steps, in order:

1. **Region-set values:** each cell's methylation in every region set, with the cell's own level removed.
2. **Preparing a table:** the values are scaled and clipped, and the removed factors are subtracted.
3. **Pseudogroups:** k-means clusters of the prepared values' leading principal components.
4. **Templates:** per fold, the patterns in which the pseudogroups differ over the bins, kept where the two folds agree.
5. **Coefficients:** each cell is fitted on the model of the fold it is not in.
6. **The final embedding:** the coefficients, prepared like the region-set values.

Symbols: $\sigma(x) = 1/(1 + e^{-x})$ is the logistic function and logit its inverse. $m$ counts methylated calls and $n$ calls.

**Region-set values.** For cell $i$ and region set $r$, with $m_{ir}$ methylated calls of $n_{ir}$, let $q_{ir} = \sigma(a_r + h_i)$, where $a_r$ is the region-set intercept and $h_i$ the cell's region-set level. The value is
$$x_{ir} = \frac{m_{ir} + 5\,q_{ir}}{n_{ir} + 5} - q_{ir}.$$
The cell's level is removed on the logit scale and its pattern kept on the fraction scale.

- **Fitting.** The $a_r$ are fitted together with the train cells' intercepts on the train cells. The fit uses the binomial likelihood, with a normal prior on each $a_r$ that stands for 20 pseudocounts at the train cells' overall fraction. Each cell's $h_i$ is then fitted with the $a_r$ fixed.
- **Not the `level` column.** $h_i$ is not the cell's level $c_i$ of "Coefficients" below, the `level` column of cells.tsv. $c_i$ is fitted against a model's bin intercepts, $h_i$ against the region-set intercepts. $h_i$ is stored only in the region_embedding stage, as `cell_levels.npy`.

**Preparing a table** (both embeddings). Three steps:

1. Each column is centered, divided by its standard deviation over the train cells and clipped at ±10. A column with no spread over the train cells is set to 0.
2. For the final embedding, each column is then multiplied by $\max(\rho_k, 0)^{p}$, where $\rho_k$ is the template's fold agreement ("Templates" below) and $p$ is `agreement_power`.
3. Last, the removed factors are subtracted ("How the correction works" in [Describing your experiment](#describing-your-experiment)). Within each block (`fit_within`), the means of the fitting cells sharing each combination of kept and removed values are fitted by least squares, unweighted, as kept terms plus removed terms. Every cell has its removed terms' effects subtracted. The run stops if a removed term cannot be told apart from the kept ones.

**Pseudogroups** are the k-means clusters (10 starts, seeded) of the first `region_set_pcs` principal components of the prepared region-set values. The principal components are exact up to 5,000 region sets; above that, AMTAL uses scikit-learn's iterative ARPACK solver.

**Templates.** Within each fold, let $m_{jg}$ and $n_{jg}$ be the calls of pseudogroup $g$ in bin $j$ (summed over the fold's train cells), and $w_j$ the bin's reference CGs. A bin has at least 1 reference CG, because a window is made of CGs, and a `bin_bp` tile of whole windows.

1. **Intercepts.** Bin and pseudogroup intercepts are fitted as $\operatorname{logit} q_{jg} = b_j + d_g$, by binomial likelihood with a normal prior on each $b_j$. The prior has mean $\operatorname{logit} p_0$ ($p_0$ the fold's overall fraction) and variance $4/20$, the inverse of the curvature of 20 pseudocounts at $p_0$ taken at $q = 0.5$ ($20 \times 0.5 \times 0.5 = 20/4$). The $d_g$ are centered.
2. **Residuals.** The residuals are $R_{jg} = (m_{jg} + 5 q_{jg})/(n_{jg} + 5) - q_{jg}$. The centred residuals $\tilde R_{jg} = R_{jg} - \sum_{j'} w_{j'} R_{j'g} / \sum_{j'} w_{j'}$ have each pseudogroup's $w$-weighted mean over the bins subtracted. Then $A = \operatorname{diag}(\sqrt{w})\,\tilde R$, one per fold: $A_0$, $A_1$.
3. **Directions.** The directions $V$ are the eigenvectors of $A_0^\top A_0 + A_1^\top A_1$ (both folds), largest first. There are up to `max_templates` of them, at most half the number of pseudogroups $G$, and at most $G - 1$. The last limit is there because the bin intercepts leave each bin's residuals summing to about 0 over the pseudogroups, so the last direction holds little.
4. **Fold agreement.** Direction $k$'s fold agreement $\rho_k$ is the cosine of $A_0 v_k$ and $A_1 v_k$ ($v_k$ the $k$-th column of $V$). Directions with $\rho_k$ of at least `agreement_min` are kept, and the most agreeing one always. The kept directions are the templates.
5. **Loadings.** Each fold's loadings are $L = \tilde R\,V_{\text{kept}}$, with that fold's centred residuals. A fold's model is its loadings and its bin intercepts $b_j$.

**Coefficients.** Cell $i$ is fitted on the model of the fold it is not in, over the bins it covers. Its level $c_i$ solves $\sum_j n_{ij}\,\sigma(b_j + c_i) = \sum_j m_{ij}$, and its coefficients $z_i$ minimize
$$\sum_j n_{ij}\Big(\frac{m_{ij}}{n_{ij}} - \sigma(b_j + c_i) - \sum_k z_{ik} L_{jk}\Big)^2 + \lambda \sum_k s_k^2 z_{ik}^2,$$
where $s_k$ is the standard deviation of template $k$'s loadings over all bins and $\lambda$ is `ridge`.

**Cross-fitting.** This paragraph says which cells' calls enter which part of a cell's model.

- **From the other fold only:** a cell's bin intercepts $b_j$ and loading values $L_{jk}$, fitted from the other fold's profiles.
- **From both folds:** the directions $V$ and which templates are kept (from $A_0^\top A_0 + A_1^\top A_1$ and the agreement), and the pseudogroups, clustered on all train cells.
- **A train cell's own calls** therefore enter its model through the directions, the kept set and its pseudogroup's membership, though not through the per-bin values it is scored with. They can also enter the window breaks, which are placed from the pooled calls of up to 20,000 train cells of both folds (one cell's share is about 1/20,000).
- **Test and holdout cells** enter no part of the model.

**The final embedding** is the prepared coefficients, one axis per kept template (no PCA).

**Clusters** are the final embedding's k-means clusters, fitted on the train cells and applied to every cell. They are named `c1`, `c2`, … by their size among the train cells, largest first, so test and holdout cells never rename a cluster.

## Adaptive windows

This section explains what the windows of the calls cache are and why AMTAL uses them. You need it to understand the `[windows]` settings or the snapping files of the region_counts stage.

The calls cache counts each cell's calls per window rather than per CG, which keeps it small. The windows are the 200 bp tiling of the genome, restarted at breaks.

Why windows are adaptive: on the MOMA data, region sets and templates on adaptive windows did as well as exact CG-level region sets on plain 200 bp bins (the within-lineage neighbour score was 1.2% higher, within noise). Snapping region sets to plain 200 bp tiles did 2% worse. Adaptive windows keep that quality and let any region-set table be counted from the cache, so a new feature tree, or every variant of a sweep, needs no pass over the h5 files.

AMTAL makes the windows in four steps:

1. **Pooled levels.** Up to 20,000 training cells' calls are pooled per CG: methylated calls over calls.
2. **Breaks.** At every gap between adjacent CGs, AMTAL compares the two dense runs either side. A dense run is the CGs within 100 bp on one side, if there are at least 3 and they have at least 30 pooled calls. If the two runs' levels differ by at least 0.3, the gap is a break. Of breaks closer than 100 bp, only the strongest is kept.
3. **Windows.** On each chromosome, 200 bp tiles are counted from the first CG of each stretch between breaks, so no window crosses a break.
4. **Snapping.** A region set is a set of CGs, and windows are what the cache counts. So each window goes to the region set holding most of its CGs, if region-set CGs are at least half of the window's CGs. Otherwise it goes to none. A region set's counts are then sums over its windows.

Details:

- **Ties in snapping.** When two region sets hold equally many of a window's CGs, the window goes to the one that comes first in the region-set order. That order is the order of each set's first interval in the region-set table sorted by chromosome name as text (so `chr10` comes before `chr2`) and then by start. `names.tsv` and the run's `region_sets.tsv` list the sets in the same order.
- **Snapping files.** The region_counts stage writes `snapped.tsv` (each region set's CGs before and after), `snapping.tsv` (region-set CGs kept, moved to another set, dropped, and other CGs added) and `region_sets_snapped.bed`.

## The feature tree

The feature tree builds the region sets from labelled BED files, one file per source. Use it when you have annotations of the genome and want region sets that combine them. Every leaf of the tree is a region set.

Each source is one labelled BED file without overlapping intervals. Every CG takes the label of the interval holding it, or none. A source made of several files (cell-type peaks with stage regions filling the gaps, say) is built beforehand by the region builder `combine`, which also explains its two rules, `first` and `combine`. Keeping that step outside the tree means you can look at its result, count it and reuse it before any tree is built.

The tree splits CGs by the sources in `order`. What a source does at a node depends on its `drop_unlabeled` setting:

- **A source that keeps unlabeled CGs** (`drop_unlabeled = false`, the default) makes a child of every label with at least `min_cgs` CGs in the node. "none" counts as a label. It pools the rest into "other" or into the largest child. A node it cannot split stays as it is, and later such sources leave that node too (it is frozen).
- **A source with `drop_unlabeled = true`** keeps only its labels with at least `min_cgs` CGs in the node, dropping the CGs labelled "none" and the rest. It still splits a frozen node, and the children it makes stay frozen for later sources that keep unlabeled CGs.

### Building and viewing the tree before a run

Use `amtal tree` to look at the tree in a genome browser before you prepare the cells or start a run.

```
amtal tree SETTINGS [--out DIR] [--genome hg38] [--chrom-sizes FILE]
```

This builds only the tree stage from the run's settings file and writes it for genome browsers. The command needs `[data] reference` and `[tree]`, but no cells table. It is the same stage, with the same key, that `amtal run` uses, so a later run reuses it instead of building it again. Every run also writes the same browser files into its run folder, under `runs/<name>/tree/`.

The browser files go to `runs/<name>/tree/`, or to `--out`. Labels in the tracks are short. The sources' name prefixes are removed (`ccre:dELS` becomes `dELS`), and spaces are joined up, because UCSC needs each BED name to be one word.

| file | contents |
|---|---|
| `tracks/level<k>_<source>.bb` | one track per level of the tree. Each item is labelled only by that level's label, and adjacent CGs with the same label form one item, so the track shows where each label lies in the genome. It covers the region sets' CGs at the nodes that level split; a level that split nothing gets no track |
| `tracks/region_sets.bb` | the region sets, each item named by its labels in order and then its name, for example `7_Enh\|dELS\|chr1:0Mb\|leaf12` (`leaf<k>` as in `region_sets.bed`). Items are coloured by their first-level label |
| `bed/*.bed.gz` | the same tracks as gzipped BED9, each with a track line and provenance comments |
| `all_tracks.bed.gz` | every track in one file, one track line each. In UCSC, upload it once under My Data > Custom Tracks; IGV Desktop also opens it |
| `hub.txt` | a UCSC track hub for the bigBeds, written when a genome name is given (`--genome` or `[data] genome`). Put the folder on a web server and give the address of `hub.txt` to UCSC (My Data > Track Hubs), Ensembl (Custom tracks), IGV (File > Load from URL) or JBrowse 2. Replace its placeholder email line with a contact address |
| `igv_session.xml` | every track, for IGV Desktop (File > Open Session). It is not a track. In IGV-Web, select `tracks/*.bb` with Tracks > Local File instead |
| `tree.txt` | the tree as an indented outline: each node's full label, CGs in region sets, share, and region set |
| `chrom.sizes` | the chromosome sizes in the bigBeds: `--chrom-sizes`, else `[data] chrom_sizes`, else the reference's sizes, else each chromosome's last CG + 2 |

For large trees, prefer the bigBeds: through the hub, or as local files in IGV. A UCSC upload of `all_tracks.bed.gz` sends every item.

## Genome partitions

A genome partition lets you embed the same cells twice, from two halves of the genome that share no bin. The two embeddings are independent measurements of the same cells, which the `held_out_genome` benchmark compares. You need this section when you set `[benchmark] genome_halves` or `partitions`, or `[run] partition`.

A partition is a BED file whose fourth column puts each region in half 1 or half 2, so every region's label must be 1 or 2. Parts of the genome that no region covers are in neither half. A run on one half (`[run] partition = FILE`, `half = 1` or `2`) sees only the cache bins whose start lies in that half, and two runs on the two halves share no bin.

The simplest way to get one is `[benchmark] genome_halves = ["size"]`. AMTAL makes the partition from the reference the first time it is needed and keeps it, so the twins' stages stay valid. The file is `<runs>/genome_halves/size.bed`, and the partition is named `size` in the metrics. `cgs` and `blocks` work the same way. Delete the file to remake it.

You can also write your own partition, or make one up front:

```
amtal-regions partition --by size --reference REF.npz --out size.bed
amtal-regions partition --by blocks --block-bp 10000000 --reference REF.npz --out blocks10mb.bed
```

| `--by` | halves | `--file` |
|---|---|---|
| `size` | whole chromosomes ranked by length, from the largest: ranks 1, 3, 5, … are half 1, ranks 2, 4, 6, … half 2 (`--chrom-sizes`, else the reference's sizes, else each chromosome's last CG + 2) | not used |
| `cgs` | whole chromosomes ranked the same way by number of CGs | optional: a FASTA to count them in; default the reference's CGs |
| `genes` | whole chromosomes ranked by bp covered by genes (each gene from its first to its last exon, overlapping genes merged) | a GTF or GFF3; names that differ only by a `chr` prefix are matched |
| `table` | whole chromosomes as a table assigns them | one chromosome per line: its name and its half (`1`, `odd` or `first`; `2`, `even` or `second`), tab-separated |
| `blocks` | tiles of `--block-bp` (default 10 Mb) along every chromosome, alternating halves along the genome | not used |

Choosing between them:

- **Whole-chromosome partitions** keep long-range structure on one side.
- **Blocks** give both halves every chromosome, so a structure confined to a few chromosomes (or a copy-number change) shows on both.
- **`cgs` and `genes`** balance the halves where `size` does not: chromosomes differ a lot in CG and gene density for their size (chr19, chr17 and chr22 dense; chr4, chr13 and chr18 sparse).

Details:

- **Shared CGs at boundaries.** A window (at most `[windows] bp` long) that starts just before a boundary between halves keeps its CGs past the boundary. With many boundaries (`blocks`) the halves therefore share a few CGs at each one. With whole chromosomes (`size`) they share none.
- **Chromosome lengths.** A whole chromosome's region runs from 0 to its length. The `size` row says where the length comes from, for every method.
- **Shared stages.** Runs on either half of a partition, and a run on the whole genome, share one calls cache and one breaks stage. Each counts its region sets from the cache over its own windows. A window belongs to the half that holds its first CG.

## Benchmarks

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
- **Twins.** For each partition in `[benchmark] partitions` (a list of partition BEDs, see [Genome partitions](#genome-partitions)), every judged run is also made on each half (`<run>__<partition>_1`, `_2`). These twins are inputs of the held-out-genome metrics, not judged themselves.

All are ordinary runs sharing the store, so shared stages are made once. A run whose folder is up to date is not run again.

**Every run judged the same way.** The metrics and their inputs live in the settings' `[benchmark]` section. So `amtal run` judges every run it makes with all of them, partition twins included (it makes them if missing). `amtal benchmark` adds the seed copies and the `[sweep]` variants. One set of functions judges a run, whether `amtal run`, `benchmark` or `collect` asks (`src/amtal/judge/judging.py`).

The run's own judging and its column in a comparison give the same values, unless another method gives fewer cells a value: it loses cells, its neighbour lists are too short inside a stratum, or its twin, region or split-cell files miss cells (see "Same cells for all" in embedcompare's README). Each metric's `n` shows when this happened.

### The metric engine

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

### Metric categories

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

For each file, every cell is also placed by that file's regions alone: its exact part of its position, from attribution ([Attribution: which DNA a cell's place comes from](#attribution-which-dna-a-cells-place-comes-from)). The `region:<file>` relation asks how often a cell's neighbours in the full embedding are also its neighbours in that region embedding, over the chance of that.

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
- **Gene bodies by cell type.** To label gene bodies by cell type from an RNA analysis's marker genes, use `amtal-regions markers` ([`markers`: cell types' marker genes as gene bodies](#markers-cell-types-marker-genes-as-gene-bodies)). A gene that marks several cell types then has each label.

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

### `[benchmark]` settings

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
| `genome_halves` | none | partitions made from the reference, by `size`, `cgs` or `blocks` (see [Genome partitions](#genome-partitions)), used like files in `partitions`; e.g. `["size"]` |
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

## The method's headway

Open `headway/AMTAL.html` in a browser to see the whole method as one diagram. Read it when you want to know what each stage computes without reading the code.

The page is a computation graph drawn by [headway](https://github.com/bskubi/headway) (0.13 or later). Each stage is a step, shown with:

- its equation;
- its inputs and outputs;
- its settings at their defaults;
- the code it points to.

The page describes the method, not a run, so it carries no results. A sweep's results go in its atlas (see [The atlas: a sweep in headway](#the-atlas-a-sweep-in-headway)).

Build the page again after you change the method or its spec. This needs the `headway` extra.

```
bash headway/build.sh
```

Details:

- The page is built from `amtal.spec.graphspec`, the same spec the atlas builds each run's version from.
- Before the build, `headway check` checks the spec against the code. Every code reference must resolve and every equation check must pass.
- `headway/AMTAL.json` is the same version as the page. Keep it to compare with a later version, using `headway build ... --compare headway/AMTAL.json` or `headway diff`.
- The page loads its maths and graph libraries from CDNs.
- The page's ✎ links open the spec on the machine that built it.

## Tours of the code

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

## The atlas: a sweep in headway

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

## The holdout: judging the final choice once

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

## Leiden clustering of the chosen embedding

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

## Attribution: which DNA a cell's place comes from

Attribution tells you which parts of the genome put a cell, a cluster or the whole dataset where it is in the embedding. Run it on a finished run. Two uses:

- to find a cell type or organoid placed by one chromosome or region (a copy-number change, a pileup);
- to see which kinds of DNA a cell type's position rests on (a BED of feature classes).

`amtal attribute SETTINGS --chunks chromosomes | <bp> | BED... [--by label|file]` on a finished run.

**Chunks.** You choose how the genome is cut into chunks:

- chromosomes;
- genome tiles of a given size. A bin goes to the tile holding its start;
- the regions of BED files, with one chunk per label or one per file. A file's chunk is named as in [BED files](#bed-files): `markers.bed.gz` is `markers`.

With BED files, a bin belongs to a region when one of its reference CGs lies in it. A bin touching regions of several chunks goes to the first region listed (files in the order given). Bins in no chunk form the chunk `other`.

**What is reported.** Each share sums to 1 over the chunks.

| share | meaning |
|---|---|
| cell | how much of the cell's departure from the centre of the embedding each chunk makes |
| cluster | which chunks put a cluster where it is (its mean position) |
| dataset | which chunks the embedding's spread is built from |
| expected | a chunk's share of the calls: what it would get if the embedding drew on all data equally |
| enrichment | observed / expected |

**Outputs** in `runs/<name>/attribution/<chunks>/`:

- `dataset.tsv`, `clusters.tsv`, `cells.parquet`;
- `check.txt`: the decomposition against the run. It is exact except for cells the preparation clipped at 10 sd;
- a heatmap of enrichment by cluster and chunk.

**Why the split is exact.** A cell's coefficients are a ridge regression of its calls' departures from its model's bin intercepts (shifted by its level) on the loadings. They therefore split exactly into one part per chunk of the genome, and so do the cell's coordinates. The preparation and the correction are linear too. The run's correction is set up once and applied to every chunk.

**One subtlety: the level.** The cell's level is fitted from all its bins, so a chunk that lowers it (lineage regions unmethylated in this cell) makes every other bin look relatively methylated. Charging those departures to the bins where they appear would credit uninformative DNA with the lineage signal. Each bin's departure is therefore split into two parts:

- its departure from the intercepts themselves, which stays with its chunk;
- the level step, which is charged to the chunks in proportion to how much each set the level.

The parts still sum exactly to the cell's coefficients. On the fake atlas of the tests (tests/fake.py) this gives regions without signal a share of about 0 and the informative regions about all of it.

## Sweeps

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

- `categories.tsv`: per variant and category, the metrics better, worse and within the floor against the base run (see [Metric categories](#metric-categories));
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
- A variant's floor here uses its own noise as well as the base's (see "Floors" under [Benchmarks](#benchmarks)).

Details:

- **Which tree next.** The settings' own `[tree] order` comes first, if it is one of the choices. After that, each next tree is the one farthest from all those already tried. The distance between two trees is 1 − (shared sources ÷ all sources of the two), plus 0.25 × the share of positions holding different sources. So the same sources in another order are close, but not equal. Ties are broken at random by `[sweep] seed`. A sweep stopped part way has tried the most varied trees.
- **Names.** A variant is named `<name>__<tree>__<design>__<setting>=<value>…`, with one part per swept tier. When the sweep uses a fraction of the cells, `__sample<f>` follows `<name>`. For example: `moma__stage+brain__plate__pseudogroups=300__agreement_power=0.75`. A number is written as short as it can be without losing digits (`1`, `0.5`, `0.1234561`). Two variants with the same name stop the sweep.
- **Cleaning.** `amtal clean` keeps the stages and the judging of:
  - every run folder;
  - every plain sweep (`runs/<name>__sweep/sweep.json`);
  - the trees of `--trees-only` sweeps (`runs/<name>__sweep/trees.json`, a file of its own so a later plain sweep does not overwrite it);
  - every tree whose browser files are in a run folder (`runs/<name>/tree/tree_key.txt`, written by `amtal tree`).

  A tree exported with `amtal tree --out` elsewhere is not seen.

## BED files

AMTAL reads every BED file by the same rules, whether it holds region sets, a tree source or a builder's input. Read this section when a BED file is rejected, or when you want to know where a file AMTAL wrote came from.

The rules follow the GA4GH BED v1.0 specification (`src/amtal/io/bed.py`):

- Files may be plain or gzipped (`.gz`).
- Data lines have tab-separated fields: chromosome, start (0-based), end (excluded) and name. AMTAL reads the name as the label. Further fields are allowed and ignored.
- Lines that are empty, start with `#` (comments), or start with `track` or `browser` (UCSC header lines) are not data. They are accepted anywhere in the file. A `#` later in a line is part of its field, not a comment.

What stops a run:

- A start or end that is not an integer, or that breaks 0 ≤ start ≤ end.
- A line with fewer than four tab-separated fields. The message gives the line number. If the line has four fields separated by spaces, the message says that BED fields are separated by tabs.
- A label that is empty or only spaces. This includes a line that ends in a stray tab after the end (`chr1⇥0⇥100⇥`).
- A file with no data lines.

**File names.** In some places AMTAL names a BED file: the benchmark's region files and partitions, attribution's `--by file` chunks, and deviation columns. The name is the file name without `.gz`, then without `.bed`, so `markers.bed.gz` and `markers.bed` are both `markers`. Two files with the same name in one list stop the run.

**Provenance.** Every BED file AMTAL writes begins with `#` lines that record what made it:

- the tool and AMTAL version;
- the date (UTC) and the command;
- every setting, defaults included;
- every input file, with the first 12 characters of its SHA-1 checksum.

The builders' outputs and the tree's `region_sets.bed` all carry these lines.

When an input is itself a BED file with provenance lines, they are copied in after `input <name> > `. A chain of builders, such as `genes` → `relabel` → `filter`, therefore keeps its whole history in its last file:

```
# made by: amtal-regions filter (AMTAL 0.1.0)
# setting labels: ['T', 'B']
# input bed: .../programs/regions.bed (sha1 09e67dc0982b)
# input bed > made by: amtal-regions relabel (AMTAL 0.1.0)
# input bed > input mapping: .../programs.tsv (sha1 597d3b30f5dd)
# input bed > input bed > made by: amtal-regions genes (AMTAL 0.1.0)
# input bed > input bed > setting features.use: ['tss', 'exon', 'intron']
```

## Region builders (`amtal-regions`)

Region builders are separate tools that you run before AMTAL. Each turns another kind of data into a labelled BED file: a BED file whose fourth column labels each region. Use one when you have gene annotations, marker genes or peak files and want region sets, a tree source or benchmark regions from them.

You run every builder the same way, with its own settings file:

```
amtal-regions BUILDER SETTINGS
amtal-regions --help              # lists the builders
```

Pick the builder by what you have and what you need:

| builder | input | output |
|---|---|---|
| `genes` | a gene annotation (GTF or GFF3) | CGs labelled by the one gene each is linked to (CG → gene) |
| `relabel` | a BED file and a table mapping its labels to new labels | the same regions with the new labels, without overlaps |
| `markers` | cell types' marker genes (Seurat, scanpy, GMT or a table) and a gene annotation | the marker genes' bodies labelled by cell type, for `[benchmark] deviations`; a gene in several cell types has each label (regions may overlap) |
| `filter` | a BED file and a list of label names | only the regions with those labels (`keep`), or only the others (`exclude`) |
| `combine` | several labelled BED files, each with a rule (`first` or `combine`) | one labelled BED file without overlaps: the one file a tree source reads |
| `cluster` | peak files (ChIP, ATAC; any number, or a labelled BED file whose labels are peak sets) and a reference genome | the genome's tiles labelled by clusters of which peak sets they overlap, without overlaps: a file a tree source can read, needing no hand-chosen labels |
| `reference` | a genome FASTA | the `.npz` of CG positions and chromosome lengths that AMTAL reads as a reference (takes arguments, not a settings file) |
| `coverage` | one or more BED files and a reference genome | a table of how many reference CGs each file, and each label, covers (takes arguments, not a settings file) |
| `partition` | a reference genome (and a FASTA, GTF or table, for some methods) | a partition BED: the genome in two halves by chromosome size, CGs, gene coverage, a table, or blocks (see [Genome partitions](#genome-partitions); takes arguments) |

What you can do with a builder's file:

- A tree source can name it like any other partition, provided it has no overlaps.
- It can also serve as `[data] region_sets`.
- `markers` is the exception. Its regions may overlap, so its file is for the deviation benchmarks (`[benchmark] deviations`), not the tree.
- The `partition` command is different again. It makes a genome partition into two halves (see [Genome partitions](#genome-partitions)).

Details:

- The code is in `src/amtal/regions/`, one module per builder (`genes.py`, `relabel.py`, `markers.py`, `filter.py`, `combine.py`, `cluster.py`).
- `reference_npz.py` is the `reference` command, `coverage.py` is the `coverage` command, and `annotation.py` reads GTF and GFF3 files.
- The `partition` command is `src/amtal/io/partition.py`, beside the runs that read partitions.
- BED files are read and written by `src/amtal/io/bed.py`, which also turns per-CG labels into BED intervals.

### Gene sets and programs from RNA data: two steps

Read this if you have a table of genes and their sets (RNA markers, expression programs, …) and want the sets as a tree source. You make a gene-set partition in two separate steps:

```
amtal-regions genes genes.toml          # out = "genes/tss_exon_intron"
amtal-regions relabel programs.toml     # bed = "genes/tss_exon_intron/genes.bed", mapping = "programs.tsv"
```

1. **CG → gene** (`genes`). Each CG is linked to one gene, which decides which gene a CG belongs to. The output, `genes.bed`, labels CGs by gene and knows nothing about sets.
2. **Gene → set** (`relabel`). Your table of genes and sets replaces each gene label in `genes.bed` with that gene's set. This is only a relabelling. Which CGs belong to which gene stays exactly as step 1 made it.

Because the steps are separate, you can relabel one `genes.bed` by several gene-set tables, and apply one gene-set table to `genes.bed` files linked in different ways.

### `genes`: CG → gene

Use `genes` to link each reference CG to one gene. It writes the CGs labelled by gene, which is the input of [`relabel`](#relabel-new-labels-for-a-bed-files-regions).

```
amtal-regions genes SETTINGS
```

`examples/genes.toml` is an example, and `src/amtal/regions/genes.py` describes every setting.

#### Terms

These terms say where in a gene a CG can lie and how the builder chooses one gene per CG. The settings below use them.

- **Feature.** A part of a gene where a CG can lie. The five features are:
  - **TSS**: within a window around a transcription start site. The window runs from `tss_upstream` bp upstream to `tss_downstream` bp downstream on the gene's strand, both ends included. Every kept transcript's start is a TSS.
  - **exon**: in an exon of a kept transcript.
  - **intron**: within a kept transcript's span and in none of the gene's exons.
  - **gene body**: exon or intron, not told apart. It cannot be used together with exon or intron.
  - **distal**: the nearest TSS is at most `distal_max` bp away.
- **Linking.** Each CG takes the first feature in your `use` list that holds it, and that feature's gene:
  - for TSS, the gene of the nearest TSS whose window holds the CG;
  - for exon, intron and gene body, the shortest gene holding the CG, where a gene's length is the span of its kept transcripts;
  - for distal, the gene of the nearest TSS.

  A CG that no listed feature holds is not linked. Ties are broken as follows. Of two TSSs at the same distance, the one at the lower position wins. Of two genes with the same span, the one that starts later wins, then the later `gene_id`.
- **A gene's chromosome.** A gene lies on the chromosome of its first line in the annotation. Exons of its transcripts on other chromosomes are dropped, and `summary.txt` says how many. This matters because UCSC GTFs use the gene symbol as `gene_id`, so copies on alt contigs or other chromosomes share one id, and PAR genes can share one on chrX and chrY. Without this rule, a gene's span and introns would join coordinates of two chromosomes.
- **Contested CG.** A linked CG that more than one gene holds by the feature that linked it. The linking rule decides which gene it gets, so the number of contested CGs shows how much that rule matters.
- **Gene label.** How `genes.bed` names a gene (`[genes] label`). It is the gene's `gene_name` (its `gene_id` as written, where it has no name), or its `gene_id` without an Ensembl version suffix. A relabel mapping must name genes the same way.

#### Settings

Three settings are required: the reference, the annotation and the output folder. The rest choose which genes exist and which features link CGs to them.

| setting | default | what it sets |
|---|---|---|
| `reference`, `annotation`, `out` | (required) | the run's reference genome, the GTF or GFF3 file and the output folder |
| `chromosomes` | every chr<number> or <number> | the chromosomes labelled |
| `chromosome_names` | none | a two-column table mapping the annotation's chromosome names to the reference's, for example RefSeq's `NC_000001.11` to `chr1` |
| `[genes] label` | `gene_name` | the gene label: `gene_name` or `gene_id` |
| `[genes] biotypes` | `["protein_coding"]` | the genes CGs can link to; `[]` keeps every biotype. An annotation without a biotype attribute (UCSC GTFs, for example) needs `[]`: otherwise no gene is kept, and the builder stops and says so |
| `[genes] transcript_tag` | `""` | keep only transcripts with this tag (`Ensembl_canonical`, `MANE_Select`, `basic`, …); genes left without one are dropped |
| `[genes] only` | none | a file of genes; only these exist for linking. It is read as one gene per line, or with `only_column` as a tab-separated table with a header, using that column |
| `[features] use` | `["tss", "exon", "intron"]` | the features, in priority order |
| `[features] tss_upstream`, `tss_downstream` | 5000, 1000 | the TSS window |
| `[features] distal_max` | 1000000 | the farthest a distal CG may be from its TSS |

`[genes] only` is the one place where a gene-set table can affect linking. With `only = "programs.tsv"` and `only_column = "gene"`, CGs link only among the genes the table names. A CG next to a gene with no program then goes to the nearest gene that has one, instead of staying unlabelled after relabelling.

#### Outputs

The builder writes these files into `out`. `genes.bed` is the one the next step reads.

| file | contents |
|---|---|
| `genes.bed` | CGs labelled by gene label: the input of `relabel` |
| `features.bed` | the same CGs labelled by feature |
| `cgs.parquet` | every reference CG with its gene id, gene name, gene label, feature and whether it is contested |
| `genes.tsv` | every kept gene with its label, span, number of transcripts, CGs, contested CGs and CGs per feature |
| `summary.txt` | what each step kept and dropped (including exons off their gene's chromosome), and what each feature held before and after the priority order (also printed). When a filter leaves no gene, the builder stops with this report and the reason |
| `settings.toml` | a copy of the settings |

Both BED files label exactly the same CGs, as runs of adjacent reference CGs with one label, from the first CG's C to the last CG's G.

To split each set by feature, you have two options:

- use the relabelled `genes.bed` and `features.bed` as two tree sources at separate levels, or
- join them into one source file with the builder `combine` and its rule `combine`.

#### Investigating a choice

Use this procedure to see what one choice does to the embedding, such as the TSS window or the gene-set table. Each choice belongs to one step:

- **Linking choices** are made in `genes`: the features and their order, the TSS window, canonical transcripts or all of them, and which genes exist.
- **Grouping choices** are made in `relabel`: the gene-set table, which sets it includes, and genes in several sets.

To test one choice:

1. Write one settings file per variant, each with its own `out`, changing only that step.
2. Run each and compare their `summary.txt` and their per-gene or per-label tables. These show which CGs the choice moves before any embedding is made.
3. Point otherwise identical AMTAL runs at each resulting BED file, giving each run its own `[run] name`.

The calls are read once and shared through the store. Each run therefore repeats only the stages from the tree onward, and the difference between the embeddings is the effect of that one choice.

### `relabel`: new labels for a BED file's regions

Use `relabel` to give the regions of a BED file new labels through a mapping table. Its main use is the gene → set step, where the input is `genes.bed` from `genes` and the mapping is your table of genes and their sets or programs. It works on any labelled BED file, though, such as gene spans labelled by gene name.

```
amtal-regions relabel SETTINGS
```

`examples/relabel.toml` is an example, and `src/amtal/regions/relabel.py` describes every setting.

#### Terms

The steps below use three terms.

- **Input label.** The 4th column of the input BED file.
- **Output label.** The label the mapping gives an input label.
- **Mapping.** A tab-separated table with a header. By default, its first column holds the input labels and its second the output labels. `from_column` and `to_column` choose other columns by name.

#### Steps

The builder works in three steps, and a setting decides each case the mapping leaves open.

1. Each input interval takes the output label of its input label.
   - If the mapping gives an input label several output labels, `several` decides: `error` (the default), `first` (in table order) or `drop`.
   - If the mapping lacks an input label, `unmapped` decides: `drop` (the default), `keep` (the interval keeps its input label) or `label` (the interval takes `unmapped_label`).
2. Intervals with the same output label that overlap or touch are merged into one.
3. The input may have overlaps, as gene spans do. After step 2, overlaps remain only where intervals with different output labels overlap, and `overlaps` decides:
   - `error` (the default) stops the run.
   - `drop` leaves the overlapping bases unlabelled, and the rest of each interval keeps its label.

The output has no overlaps, so a tree source can read it as its file.

#### Outputs

The builder writes these files into the output folder.

| file | contents |
|---|---|
| `regions.bed` | the relabelled regions, sorted |
| `labels.tsv` | every output label with the number of its input labels present in the input, its intervals and bp, and its CGs if `reference` is set |
| `summary.txt` | how many input labels the mapping found, how many intervals were mapped and merged, and the bp dropped as overlaps (also printed). If most of the mapping's labels are missing from the input, it says how many would match ignoring case or a version suffix |
| `settings.toml` | a copy of the settings |

### `markers`: cell types' marker genes as gene bodies

Use `markers` when you have the marker genes of a single-cell RNA analysis and want regions for the deviation benchmarks (`[benchmark] deviations`). Each cell type's label covers the gene bodies of its marker genes.

```
amtal-regions markers SETTINGS
```

`examples/markers.toml` is an example, and `src/amtal/regions/markers.py` describes every setting.

The premise is that gene-body CG methylation is higher where a gene is expressed, so a cell should be hypermethylated under its own type's label. The relation is real but moderate, so expect modest per-cell differences. Methylation at non-CG sites behaves differently in neurons, and AMTAL reads CG only.

#### Terms

These terms name the parts of a marker file and how its genes become regions.

- **Set.** A cell type, cluster or other group with marker genes. Its name becomes the regions' label.
- **Marker.** A gene of a set: a row of a marker table that passes the selection, or a gene on a GMT line.
- **Name.** A marker's gene as the marker file writes it.
- **Gene label.** How the annotation names a gene (`[names] match`): its `gene_name`, or its `gene_id` without an Ensembl version.
- **Gene body.** A kept gene's span, less `skip_tss_bp` bp at the TSS end. The span runs from the first base of its first exon to the last base of its last exon over its kept transcripts, as `genes` computes it. The start of a gene is little methylated whether or not the gene is expressed, so leaving it out (for example 2,000 bp) can sharpen the label. The default, 0, keeps the whole span.

#### Marker files

You can give the marker file as it comes from Seurat, scanpy or a gene-set collection. `format = "auto"` (the default) recognises the file by its name and columns, in this order:

| format | recognised by | where it comes from | markers |
|---|---|---|---|
| `gmt` | a name ending in `.gmt` or `.gmt.gz` | MSigDB (e.g. its C8 cell-type signatures), Enrichr libraries, marker databases | every gene on a set's line (name, description, genes; tab-separated) |
| `seurat` | columns `cluster`, `gene`, `p_val_adj` and `avg_log2FC` | Seurat's `FindAllMarkers`, written with `write.csv` | adjusted p ≤ `max_padj` (0.05) and log2 fold change ≥ `min_log2fc` (1). A Seurat 3 table's `avg_logFC` (natural log) is divided by ln 2 |
| `scanpy` | columns `group`, `names`, `pvals_adj` and `logfoldchanges` | `sc.get.rank_genes_groups_df(adata, group=None).to_csv(...)` | as for `seurat` |
| `table` | any other table | decoupler/OmniPath (`source`, `target`, `weight`), CellMarker, PanglaoDB, your own lists | every row; with `weight_column`, rows with weight ≥ `min_weight` |

A table has a header. It is comma-separated if its name ends in `.csv` or `.csv.gz`, otherwise tab-separated. For `table`, `set_column` and `gene_column` choose the columns (by default the first and second).

Three settings then narrow the selection:

- `sets` keeps only the named sets.
- `top` keeps each set's best markers by log2 fold change (`seurat`, `scanpy`) or weight. They are counted among the markers matched to genes, so a name missing from the annotation takes no place.
- A set with fewer than `min_genes` (5) matched genes is dropped.

A gene can be a marker of several sets. Its body then has each of their labels, so the regions overlap. The deviation benchmarks allow overlapping labels.

#### Matching names to genes

A marker file's gene names must be matched to the annotation's genes. The builder does this in two steps:

1. If `[names] mapping` is given, each name it lists is replaced by its gene label or labels. The mapping is a tab-separated table with a header: a marker-file name, then an annotation gene label. This covers names that differ from the annotation's, such as an older symbol, or an Ensembl id when matching by `gene_name`. Names the table does not list are kept as written.
2. Each name is matched to the kept genes with that gene label, ignoring case if `ignore_case = true`. A label with several genes (loci) gives every one of them.

`unmatched.tsv` says why each unmatched marker was left out:

- not in the annotation, on the chromosomes used;
- in it but not kept (`[genes] biotypes`, `transcript_tag`);
- its body empty after `skip_tss_bp`.

If most names are unmatched, `summary.txt` says how many would match ignoring case or without a version suffix. Mouse gene names written in capitals are one common cause, and Ensembl ids with `match = "gene_name"` another.

#### Outputs

The builder writes these files into the output folder:

| file | contents |
|---|---|
| `regions.bed` | the gene bodies labelled by set: one interval per set and run of overlapping or touching bodies of its genes. Intervals of different sets may overlap |
| `markers.tsv` | every matched marker: set, name, gene label, gene_id, chromosome, strand, body start and end, and the log2 fold change and adjusted p, or the weight, where the file has them |
| `unmatched.tsv` | every selected marker left out, with the reason |
| `labels.tsv` | per set: genes, intervals, bp and reference CGs in its regions |
| `summary.txt` | what each step read, selected, matched and dropped (also printed) |
| `settings.toml` | a copy of the settings |

Then list `regions.bed` in the run's `[benchmark] deviations`.

### `filter`: keep or exclude regions by label

Use `filter` to write a BED file with only some of the input's regions, chosen by label. For example, it can keep only some gene programs of a relabelled `genes.bed`, or exclude a catch-all label such as "other".

```
amtal-regions filter SETTINGS
```

`examples/filter.toml` is an example, and `src/amtal/regions/filter.py` describes every setting.

With `action = "keep"` it keeps the regions whose label is named. With `action = "exclude"` it keeps every other region. Regions and labels are written unchanged.

| setting | default | what it sets |
|---|---|---|
| `bed`, `out` | (required) | the input BED file and the output folder |
| `action` | `keep` | `keep` the named labels, or `exclude` them |
| `labels` | `[]` | label names, given in the settings |
| `labels_file` | none | a file of label names, one per line; with `labels_column`, a tab-separated table with a header, using that column. Names from `labels` and `labels_file` are combined |
| `reference`, `chromosomes` | none | optional: the run's reference, to count each label's CGs |

The builder writes these files into `out`:

| file | contents |
|---|---|
| `regions.bed` | the kept regions, in input order |
| `labels.tsv` | every input label, whether it was kept, its intervals and bp, and its CGs if `reference` is set |
| `summary.txt` | the labels named, found, kept and removed (also printed) |
| `settings.toml` | a copy of the settings |

Details:

- A named label missing from the input is reported in the summary, with how many of the missing would match ignoring case.
- The run stops if none of the named labels is in the input, or if no region is left (for example, `exclude` naming every label). Nothing is written then.

### `combine`: several labelled files into one source file

A tree source reads exactly one labelled BED file. Use `combine` when a source's labels come from several files: it makes that one file from them.

```
amtal-regions combine celltype.toml
```

```toml
reference = "hg38_cgs.npz"       # the run's reference (FASTA or .npz)
chromosomes = []                 # default: every chr<number> or <number>
out = "celltype"
partitions = [{file = "ziffra_peaks.bed", name = "ziffra"},
              {file = "stage_atac.bed", name = "stage", rule = "first"}]
```

`combine` joins the files left to right, each file after the first by its rule:

- `first`: a CG keeps the label of the first file that labels it. A later file labels only CGs with no label yet. It fills gaps and never subdivides.
- `combine`: every CG gets the combination of its labels, such as `ziffra:RG & stage:npc`. A CG labelled by only one side gets "none" for the other (`ziffra:RG & none`). Only a CG labelled by neither stays none.

For example, take Ziffra peaks first and stage regions second:

- A CG in an RG peak and an npc stage region is `ziffra:RG` under `first` and `ziffra:RG & stage:npc` under `combine`.
- A CG in the stage region alone is `stage:npc` under `first` and `none & stage:npc` under `combine`.

The settings of each file:

- Each file must have no overlapping intervals.
- `name` prefixes the file's labels. It defaults to the file's name up to its first `.`.
- `rule` is `first` (the default) or `combine`, and is ignored for the first file.

The outputs, in `out`:
- `regions.bed`: every labelled CG, as runs of adjacent reference CGs with one label (from the first CG's C to the last CG's G), so reading it back gives every CG its label again. Give it as the source's `file`. The tree adds the source's name in front (`celltype:ziffra:RG`).
- `labels.tsv`: each label's CGs and their share of the reference's CGs, largest first.
- `summary.txt`: the files and rules, labels, and CGs labelled.

### `cluster`: region labels from peak files

Use `cluster` when you have peak files (ChIP, ATAC) and no labels of your own for a tree source. Choosing a tree source's labels by hand is the hard part of a feature tree. A few coarse labels may cover little of the genome, while crossing many peak files with each other (or with biotypes) gives tens of thousands of labels too small to use. `cluster` replaces that choice.

```
amtal-regions cluster cluster.toml
```

```toml
labelled_files = ["ziffra.bed", "stage.bed"]   # labelled BED files: each label one peak set, named <file>:<label>
files = []                       # peak files (BED, narrowPeak, broadPeak; .gz too), each one peak set
folder = ""                      # every peak file in a folder, each one peak set
reference = "hg38_cgs.npz"       # the run's reference (FASTA or .npz)
chromosomes = []                 # default: every chr<number> or <number>
out = "clusters"
tiles = "peaks"                  # peaks: the union of all peaks, merged; bins: the tile_bp bins any peak touches
tile_bp = 500                    # bins only
min_overlap_bp = 1               # bp a tile must share with a set's peaks to count as overlapping it
components = 30                  # SVD components (at most peak sets - 1)
drop_first = true                # leave out component 1
clusters = 30                    # k-means clusters: the number of labels
seed = 0
```

You give it the peak files. It cuts the genome into tiles, records which peak sets each tile overlaps, and clusters the tiles by that pattern into a few dozen labels. Each label is a recurring pattern of overlap ("in RG peaks only", "in both upper- and deep-layer neuron peaks", "in distal enhancers and no cell type's peaks"), and the report says which.

Outputs, in `out`:
- `regions.bed`: the tiles labelled by cluster, without overlaps, ready to be a tree source's file.
- `clusters.tsv`: per cluster, its tiles, overlap patterns, bp, CGs and their share of the reference's CGs, the mean number of sets its tiles overlap, and its **leading sets**. The leading sets are the sets overlapping at least a quarter of its tiles, by enrichment (their share of the cluster's tiles over their share of all tiles), written as `set share (x enrichment)`.
- `cluster_sets.tsv`: every cluster and set: share and enrichment.
- `sets.tsv`: per set, its peaks, bp (merged), tiles overlapping it, and CGs in its peaks.
- `summary.txt`: the counts above, and a warning when one cluster holds more than half of the tiles' CGs.

**The method.** The method is single-cell ATAC's standard one, latent semantic indexing (as Signac's `RunTFIDF` and `RunSVD`), with tiles in the place of cells and peak sets in the place of peaks. Tiles hold at least one CG. The rest of the genome is in no tile, so a tree source reading the output sees it as "none". Let $X_{tf} = 1$ when tile $t$ shares at least `min_overlap_bp` bp with peak set $f$, with $n$ tiles and $F$ sets. Then

$$
M_{tf} = \log\Big(1 + 10^4\,\frac{X_{tf}}{\sum_{f'} X_{tf'}}\cdot\frac{n}{\sum_{t'} X_{t'f}}\Big)
$$

The first factor shares a tile's weight among the sets it overlaps. The second (the IDF) weighs a set found at few tiles more than one found at many. Without it, a broad set (constitutive peaks, a large cell type) pulls most tiles into one vague cluster. Our own first clustering of the genome by peak activity (featuretree's MOPA-style modules, plain k-means on 0/1 activity) made a catch-all module of 269,000 cCREs that absorbed 40–65% of most of MOPA's published cell-type modules.

The rest of the method, in order:

- The tiles' coordinates are the first `components` columns of $M$'s singular value decomposition ($U S$), each scaled to mean 0 and sd 1 over the tiles.
- With `drop_first`, component 1 is left out. In LSI it follows how many sets a tile overlaps rather than which, and `summary.txt` gives its correlation with that count.
- k-means (10 starts, seeded) clusters the coordinates. Tiles with the same overlap pattern have the same coordinates, so the distinct patterns are clustered, each weighted by its number of tiles. This gives the same answer as clustering every tile.
- The labels are `c1`, `c2`, …, by CGs, largest first.

**What clustering cannot split.** Tiles with one overlap pattern always share a cluster. Suppose a million tiles overlap only one broad set (ENCODE's distal enhancers, say) and no other. They are one cluster however many clusters are asked for, because the peak sets do not tell them apart. More clusters help only where there are more patterns to separate.

**Example: the brain organoids.** The inputs were two labelled files:

- Ziffra et al. 2021's cell-type-specific peaks (11 types, as one labelled file, keeping the peaks specific to several types), and
- the organoid stage ATAC regions (5 stages).

Together they gave 16 sets, 233,019 tiles with 1.65 M CGs (5.9% of hg38's autosomal CGs) and 641 overlap patterns. With 20 clusters, each single cell type and each stage became a cluster (leading set at share 1.00, enrichment 6–100×). The peaks shared by related types formed their own clusters: deep- and upper-layer neurons, the interneuron and MGE types, astrocyte/oligodendrocyte precursors with radial glia. The largest cluster held 12% of the tiles' CGs.

Adding ENCODE's cCRE types (8 more sets, 1.88 M tiles, 34% of CGs) kept every one of those clusters and added one per cCRE type. The largest was distal enhancers outside every cell type's peaks (one pattern), and it held 41% of the tiles' CGs.

### `reference`: a genome's CGs, saved once

Use `reference` once per genome to save its CG positions as an `.npz`, so that later commands do not read the FASTA again. Reading the FASTA takes about a minute for hg38, while the `.npz` loads in seconds.

```
amtal-regions reference hg38.fa.gz --out hg38_cgs.npz [--chromosomes chr1 chr2 ...] [--all-records]
```

Use the `.npz` wherever AMTAL takes a reference:

- `[data] reference` in the settings of a run or a tree (`amtal tree`), and
- `coverage --reference`.

Details:

- **Records kept.** By default, every record whose name has no `_`: the primary chromosomes, without alt, random, unplaced or decoy contigs. `--all-records` keeps all of them, and `--chromosomes` names exactly the records to keep. A run still uses only the autosomes unless `[data] chromosomes` says otherwise.
- **CGs.** For each record, the 0-based position of the C of every CG on the + strand, the same positions AMTAL finds when it reads the FASTA itself.
- **Lengths.** The `.npz` also stores each record's length, under reserved keys, and a `.chrom.sizes` file is written beside it. That way `coverage` can report genome shares, and the tree's bigBeds get exact chromosome sizes, without the FASTA.
- **Switching references.** A run gives the same results with the FASTA or its `.npz`, but stage keys follow the reference file. Switching from one to the other therefore rebuilds the stages, including the calls cache.

### `coverage`: how many CGs a BED file covers

Use `coverage` to see how much of a reference genome's CGs one or more BED files cover, in total and, with `--by-label`, per label. It takes arguments rather than a settings file:

```
amtal-regions coverage A.bed [B.bed ...] --reference REF [--by-label] [--per-cell 0.01] [--out table.tsv]
```

It prints one row per file, or per label, with these columns:

| column | meaning |
|---|---|
| `regions`, `median_bp` | intervals on the chosen chromosomes, and their median width |
| `bp`, `genome_pct` | bases covered (merged), and their share of the genome |
| `cgs`, `cgs_pct` | reference CGs covered, and their share of all reference CGs |
| `cgs_per_kb`, `density_vs_genome` | CGs per 1,000 bp covered, relative to the genome average (1 = average) |
| `calls_per_cell` | with `--per-cell f`: cgs × f, the calls a cell that measures a share f of all CGs would have there |

How it counts:

- `--reference` is the run's reference, a FASTA file or an `.npz` of CG positions.
- The chromosomes are every chr<number> or <number> by default, as in an amtal run. `--chromosomes` chooses others. Intervals on other chromosomes are counted and reported.
- A CG is covered when its C lies inside an interval. Overlapping intervals are merged before counting, within a file for its total and within a label for that label's row, so nothing is counted twice.
- Genome bp, used for `genome_pct` and `density_vs_genome`, comes from `--chrom-sizes`, else the FASTA, else an `.npz` made by `amtal-regions reference` (which stores the sizes). With an `.npz` without stored sizes and no `--chrom-sizes`, those two columns are left empty.
