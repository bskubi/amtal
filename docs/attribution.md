# Attribution: which DNA a cell's place comes from

Attribution tells you which parts of the genome put a cell, a cluster or the whole dataset where it is in the embedding. Run it on a finished run. Two uses:

- to find a cell type or organoid placed by one chromosome or region (a copy-number change, a pileup);
- to see which kinds of DNA a cell type's position rests on (a BED of feature classes).

`amtal attribute SETTINGS --chunks chromosomes | <bp> | BED... [--by label|file]` on a finished run.

**Chunks.** You choose how the genome is cut into chunks:

- chromosomes;
- genome tiles of a given size. A bin goes to the tile holding its start;
- the regions of BED files, with one chunk per label or one per file. A file's chunk is named as in [BED files](bed-files.md): `markers.bed.gz` is `markers`.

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
