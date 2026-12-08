# BED files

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
