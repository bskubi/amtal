# Adaptive windows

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
