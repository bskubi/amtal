# Genome partitions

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
