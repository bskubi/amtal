# Commands

Every command takes the settings file. Start with `check`.

```
amtal init ...              # a new project's cells table and settings (see [Getting started](getting-started.md))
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

`AMTAL COMMAND --help` lists a command's options. `src/amtal/cli.py` has one short function per command. The settings file is described under [Settings](settings.md).

## The inputs a run reads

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
