# Settings

A run is described by one TOML settings file. Its sections are `[data]`, `[design]`, `[method]`, `[tree]`, `[windows]` and `[run]` (below), and the optional `[sweep]`, `[benchmark]` and `[leiden]` (described in their own chapters). `examples/settings.toml` is an example, and `src/amtal/io/settings.py` holds every setting as a field of one dataclass per section.

Every section is read by the same rules:

- A setting the section does not have is an error, so a misspelled setting never passes unnoticed. So is a missing required setting, and a section that does not exist.
- Each value must have the setting's type. A setting that takes a list needs a list, even for one item (`keep = ["timepoint"]`, never `keep = "timepoint"`). Integers must be integers, true/false settings `true` or `false`. A section must be a table (`[sweep]` with settings under it), never a plain value (`sweep = 3`).
- Paths are relative to the settings file's folder.
- An empty text (`""`) leaves a setting whose default is none unset, as if it were not given.
- Names that become folder names (`[run] name`, sweep design names, tree source names) must be non-empty and contain no `/` (and not be `.` or `..`).

## `[data]`, the inputs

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

## `[design]`, the experiment

These settings name columns of the cells table. [Describing your experiment](experiment.md) explains how to choose them.

| setting | default | what it sets |
|---|---|---|
| `split` | `split` | the column giving each cell's split |
| `fold` | `fold` | the column giving each cell's fold |
| `remove` | none | the columns of the removed factors, as a list |
| `keep` | none | the columns of the kept factors, as a list |
| `fit_within` | none | a column whose values are separate sets of batches, each corrected on its own |
| `fit_on` | all train cells | an SQL condition on the cells table choosing which train cells the correction learns from. Every cell is still corrected |

## `[method]`, the free settings of the method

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

## `[outputs]`, what is made from the finished embedding

These settings choose what AMTAL makes from the finished embedding: clusters and UMAP plots. None of them is part of the embedding. Changing them remakes only the clusters stage and the run folder. The benchmarks also use the clusters as the cells' state when `[benchmark] labels` is empty.

| setting | default | what it sets |
|---|---|---|
| `clusters` | 100 | the number of k-means clusters of the embedding |
| `umap` | false | whether to add a UMAP layout to the outputs (needs the `umap` extra) |
| `umap_colors` | none | `cells.tsv` columns to plot the UMAP by, one plot each (needs `umap = true`): metadata such as `TimePoint`, `plate` or `prep`, or the run's own `calls`, `level`, `cluster`. Each entry can set its colouring (see Outputs, `umap/`) |

## `[tree]`, the feature tree (instead of `[data] region_sets`)

Give a `[tree]` section when you want AMTAL to build the region sets from labelled BED files, instead of giving `[data] region_sets`. [The feature tree](feature-tree.md) explains what the tree does. An example with three sources:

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

The source's labels are written `NAME:label`. To build a source from several files, first combine them into one with the region builder `combine` ([Region builders](region-builders.md)), then give its `regions.bed`.

## `[windows]`, the calls cache's windows

These settings shape the windows of the calls cache ([Adaptive windows](adaptive-windows.md)). They are the settings tested on the MOMA data, and they are best left as they are.

| setting | default | what it sets |
|---|---|---|
| `delta` | 0.3 | a break: the dense runs on either side differ in pooled level by at least this |
| `bp` | 200 | the tile size: windows are `bp` tiles restarted at breaks, so each spans less than `bp`. The breaks do not depend on it, so runs that differ only in `bp` share the breaks stage but each builds its own calls cache |
| `dense`, `dense_bp` | 3, 100 | a dense run: at least `dense` CGs within `dense_bp` bp of the gap. No two breaks are closer than `dense_bp` |
| `min_calls` | 30 | pooled calls a dense run needs |
| `cells` | 20000 | training cells pooled for the levels (drawn with a fixed seed, so every run of a cells table has the same windows) |

## `[run]`, where and how

These settings say where a run's files go and how it runs: its folders, its name, its seed and its number of worker processes.

| setting | default | what it sets |
|---|---|---|
| `store` | `store` | the store's folder, shared by every run that names it |
| `runs` | `runs` | the folder holding the run folders |
| `name` | `default` | the run's name and its run folder's name (non-empty, without `/`) |
| `seed` | 0 | the seed of the k-means steps |
| `partition`, `half` | none | with both, the run sees only one half (1 or 2) of a partition BED (see [Genome partitions](genome-partitions.md)); without, the whole genome |
| `workers` | 1 | the number of processes reading h5 files and fitting cells. The two passes over the h5 files read at least 128 cells per worker at a time, so that every worker has work; their memory grows with the number of workers |
