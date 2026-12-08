# Region builders (`amtal-regions`)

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
| `partition` | a reference genome (and a FASTA, GTF or table, for some methods) | a partition BED: the genome in two halves by chromosome size, CGs, gene coverage, a table, or blocks (see [Genome partitions](genome-partitions.md); takes arguments) |

What you can do with a builder's file:

- A tree source can name it like any other partition, provided it has no overlaps.
- It can also serve as `[data] region_sets`.
- `markers` is the exception. Its regions may overlap, so its file is for the deviation benchmarks (`[benchmark] deviations`), not the tree.
- The `partition` command is different again. It makes a genome partition into two halves (see [Genome partitions](genome-partitions.md)).

Details:

- The code is in `src/amtal/regions/`, one module per builder (`genes.py`, `relabel.py`, `markers.py`, `filter.py`, `combine.py`, `cluster.py`).
- `reference_npz.py` is the `reference` command, `coverage.py` is the `coverage` command, and `annotation.py` reads GTF and GFF3 files.
- The `partition` command is `src/amtal/io/partition.py`, beside the runs that read partitions.
- BED files are read and written by `src/amtal/io/bed.py`, which also turns per-CG labels into BED intervals.

## Gene sets and programs from RNA data: two steps

Read this if you have a table of genes and their sets (RNA markers, expression programs, …) and want the sets as a tree source. You make a gene-set partition in two separate steps:

```
amtal-regions genes genes.toml          # out = "genes/tss_exon_intron"
amtal-regions relabel programs.toml     # bed = "genes/tss_exon_intron/genes.bed", mapping = "programs.tsv"
```

1. **CG → gene** (`genes`). Each CG is linked to one gene, which decides which gene a CG belongs to. The output, `genes.bed`, labels CGs by gene and knows nothing about sets.
2. **Gene → set** (`relabel`). Your table of genes and sets replaces each gene label in `genes.bed` with that gene's set. This is only a relabelling. Which CGs belong to which gene stays exactly as step 1 made it.

Because the steps are separate, you can relabel one `genes.bed` by several gene-set tables, and apply one gene-set table to `genes.bed` files linked in different ways.

## `genes`: CG → gene

Use `genes` to link each reference CG to one gene. It writes the CGs labelled by gene, which is the input of [`relabel`](#relabel-new-labels-for-a-bed-files-regions).

```
amtal-regions genes SETTINGS
```

`examples/genes.toml` is an example, and `src/amtal/regions/genes.py` describes every setting.

### Terms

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

### Settings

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

### Outputs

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

### Investigating a choice

Use this procedure to see what one choice does to the embedding, such as the TSS window or the gene-set table. Each choice belongs to one step:

- **Linking choices** are made in `genes`: the features and their order, the TSS window, canonical transcripts or all of them, and which genes exist.
- **Grouping choices** are made in `relabel`: the gene-set table, which sets it includes, and genes in several sets.

To test one choice:

1. Write one settings file per variant, each with its own `out`, changing only that step.
2. Run each and compare their `summary.txt` and their per-gene or per-label tables. These show which CGs the choice moves before any embedding is made.
3. Point otherwise identical AMTAL runs at each resulting BED file, giving each run its own `[run] name`.

The calls are read once and shared through the store. Each run therefore repeats only the stages from the tree onward, and the difference between the embeddings is the effect of that one choice.

## `relabel`: new labels for a BED file's regions

Use `relabel` to give the regions of a BED file new labels through a mapping table. Its main use is the gene → set step, where the input is `genes.bed` from `genes` and the mapping is your table of genes and their sets or programs. It works on any labelled BED file, though, such as gene spans labelled by gene name.

```
amtal-regions relabel SETTINGS
```

`examples/relabel.toml` is an example, and `src/amtal/regions/relabel.py` describes every setting.

### Terms

The steps below use three terms.

- **Input label.** The 4th column of the input BED file.
- **Output label.** The label the mapping gives an input label.
- **Mapping.** A tab-separated table with a header. By default, its first column holds the input labels and its second the output labels. `from_column` and `to_column` choose other columns by name.

### Steps

The builder works in three steps, and a setting decides each case the mapping leaves open.

1. Each input interval takes the output label of its input label.
   - If the mapping gives an input label several output labels, `several` decides: `error` (the default), `first` (in table order) or `drop`.
   - If the mapping lacks an input label, `unmapped` decides: `drop` (the default), `keep` (the interval keeps its input label) or `label` (the interval takes `unmapped_label`).
2. Intervals with the same output label that overlap or touch are merged into one.
3. The input may have overlaps, as gene spans do. After step 2, overlaps remain only where intervals with different output labels overlap, and `overlaps` decides:
   - `error` (the default) stops the run.
   - `drop` leaves the overlapping bases unlabelled, and the rest of each interval keeps its label.

The output has no overlaps, so a tree source can read it as its file.

### Outputs

The builder writes these files into the output folder.

| file | contents |
|---|---|
| `regions.bed` | the relabelled regions, sorted |
| `labels.tsv` | every output label with the number of its input labels present in the input, its intervals and bp, and its CGs if `reference` is set |
| `summary.txt` | how many input labels the mapping found, how many intervals were mapped and merged, and the bp dropped as overlaps (also printed). If most of the mapping's labels are missing from the input, it says how many would match ignoring case or a version suffix |
| `settings.toml` | a copy of the settings |

## `markers`: cell types' marker genes as gene bodies

Use `markers` when you have the marker genes of a single-cell RNA analysis and want regions for the deviation benchmarks (`[benchmark] deviations`). Each cell type's label covers the gene bodies of its marker genes.

```
amtal-regions markers SETTINGS
```

`examples/markers.toml` is an example, and `src/amtal/regions/markers.py` describes every setting.

The premise is that gene-body CG methylation is higher where a gene is expressed, so a cell should be hypermethylated under its own type's label. The relation is real but moderate, so expect modest per-cell differences. Methylation at non-CG sites behaves differently in neurons, and AMTAL reads CG only.

### Terms

These terms name the parts of a marker file and how its genes become regions.

- **Set.** A cell type, cluster or other group with marker genes. Its name becomes the regions' label.
- **Marker.** A gene of a set: a row of a marker table that passes the selection, or a gene on a GMT line.
- **Name.** A marker's gene as the marker file writes it.
- **Gene label.** How the annotation names a gene (`[names] match`): its `gene_name`, or its `gene_id` without an Ensembl version.
- **Gene body.** A kept gene's span, less `skip_tss_bp` bp at the TSS end. The span runs from the first base of its first exon to the last base of its last exon over its kept transcripts, as `genes` computes it. The start of a gene is little methylated whether or not the gene is expressed, so leaving it out (for example 2,000 bp) can sharpen the label. The default, 0, keeps the whole span.

### Marker files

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

### Matching names to genes

A marker file's gene names must be matched to the annotation's genes. The builder does this in two steps:

1. If `[names] mapping` is given, each name it lists is replaced by its gene label or labels. The mapping is a tab-separated table with a header: a marker-file name, then an annotation gene label. This covers names that differ from the annotation's, such as an older symbol, or an Ensembl id when matching by `gene_name`. Names the table does not list are kept as written.
2. Each name is matched to the kept genes with that gene label, ignoring case if `ignore_case = true`. A label with several genes (loci) gives every one of them.

`unmatched.tsv` says why each unmatched marker was left out:

- not in the annotation, on the chromosomes used;
- in it but not kept (`[genes] biotypes`, `transcript_tag`);
- its body empty after `skip_tss_bp`.

If most names are unmatched, `summary.txt` says how many would match ignoring case or without a version suffix. Mouse gene names written in capitals are one common cause, and Ensembl ids with `match = "gene_name"` another.

### Outputs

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

## `filter`: keep or exclude regions by label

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

## `combine`: several labelled files into one source file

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

## `cluster`: region labels from peak files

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

- The tiles' coordinates are the first `components` columns of the singular value decomposition of $M$ ($U S$), each scaled to mean 0 and sd 1 over the tiles.
- With `drop_first`, component 1 is left out. In LSI it follows how many sets a tile overlaps rather than which, and `summary.txt` gives its correlation with that count.
- k-means (10 starts, seeded) clusters the coordinates. Tiles with the same overlap pattern have the same coordinates, so the distinct patterns are clustered, each weighted by its number of tiles. This gives the same answer as clustering every tile.
- The labels are `c1`, `c2`, …, by CGs, largest first.

**What clustering cannot split.** Tiles with one overlap pattern always share a cluster. Suppose a million tiles overlap only one broad set (ENCODE's distal enhancers, say) and no other. They are one cluster however many clusters are asked for, because the peak sets do not tell them apart. More clusters help only where there are more patterns to separate.

**Example: the brain organoids.** The inputs were two labelled files:

- Ziffra et al. 2021's cell-type-specific peaks (11 types, as one labelled file, keeping the peaks specific to several types), and
- the organoid stage ATAC regions (5 stages).

Together they gave 16 sets, 233,019 tiles with 1.65 M CGs (5.9% of hg38's autosomal CGs) and 641 overlap patterns. With 20 clusters, each single cell type and each stage became a cluster (leading set at share 1.00, enrichment 6–100×). The peaks shared by related types formed their own clusters: deep- and upper-layer neurons, the interneuron and MGE types, astrocyte/oligodendrocyte precursors with radial glia. The largest cluster held 12% of the tiles' CGs.

Adding ENCODE's cCRE types (8 more sets, 1.88 M tiles, 34% of CGs) kept every one of those clusters and added one per cCRE type. The largest was distal enhancers outside every cell type's peaks (one pattern), and it held 41% of the tiles' CGs.

## `reference`: a genome's CGs, saved once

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

## `coverage`: how many CGs a BED file covers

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
