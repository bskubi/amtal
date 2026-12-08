# Getting started

This page takes you from your own data to a first embedding. It assumes AMTAL is installed and its environment is active ([Install](install.md)).

## What you need

- **The cells' calls, in h5 files.** Each cell's calls are a table in an h5 file, as amethyst writes them ([Commands](commands.md#the-inputs-a-run-reads) describes the table).
- **A metadata table.** It has one row per cell: its h5 file, its barcode in that file, and whatever is known about it, such as its sample, plate and timepoint. A TSV or CSV file.
- **The reference genome** the reads were aligned to, as a FASTA file.

## 1. Save the reference's CG positions

```
amtal-regions reference hg38.fa.gz --out hg38_cgs.npz
```

You do this once per genome. It saves the genome's CG positions as an `.npz` file, which later commands load in seconds ([`reference`](region-builders.md#reference-a-genomes-cgs-saved-once)). You can also give the FASTA file itself wherever a reference is asked for.

## 2. Set up the project, check it and run it

Three commands take you from the metadata table to a first embedding:

```
amtal init --metadata cells_meta.tsv --h5 path --barcode barcode --reference hg38_cgs.npz \
    --out myproject --unit organoid --keep day --remove prep --group well
amtal check myproject/settings.toml
amtal benchmark myproject/settings.toml
```

The names after the options of `init` are columns of the example's metadata table. Replace them with your own:

- `path` and `barcode` hold each cell's h5 file and its barcode in that file.
- `organoid` is the biological replicate.
- `day` is biology to keep, and `prep` is a technical difference to remove ([Describing your experiment](experiment.md)).
- `well` groups cells that must share a split and fold.

What each command does:

1. `init` sets up the project. It finds each cell's calls table in its h5 file, works out the position base, makes the split and fold columns, and writes `myproject/cells.tsv` and a commented `myproject/settings.toml`.
2. `check` reads everything a run needs and reports every problem at once.
3. `benchmark` makes the run and judges it.

The results are in a run folder under `myproject/runs` ([Outputs](outputs.md)). Its `cells.tsv` holds every cell's embedding.

You need nothing else for a first run. Without region sets of your own, AMTAL uses the default genome blocks. Without benchmark roles beyond the unit, it infers the rest. Once the first run works, add a feature tree ([The feature tree](feature-tree.md), [Region builders](region-builders.md)) and compare.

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
