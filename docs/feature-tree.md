# The feature tree

The feature tree builds the region sets from labelled BED files, one file per source. Use it when you have annotations of the genome and want region sets that combine them. Every leaf of the tree is a region set.

Each source is one labelled BED file without overlapping intervals. Every CG takes the label of the interval holding it, or none. A source made of several files (cell-type peaks with stage regions filling the gaps, say) is built beforehand by the region builder `combine`, which also explains its two rules, `first` and `combine`. Keeping that step outside the tree means you can look at its result, count it and reuse it before any tree is built.

The tree splits CGs by the sources in `order`. What a source does at a node depends on its `drop_unlabeled` setting:

- **A source that keeps unlabeled CGs** (`drop_unlabeled = false`, the default) makes a child of every label with at least `min_cgs` CGs in the node. "none" counts as a label. It pools the rest into "other" or into the largest child. A node it cannot split stays as it is, and later such sources leave that node too (it is frozen).
- **A source with `drop_unlabeled = true`** keeps only its labels with at least `min_cgs` CGs in the node, dropping the CGs labelled "none" and the rest. It still splits a frozen node, and the children it makes stay frozen for later sources that keep unlabeled CGs.

## Building and viewing the tree before a run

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
