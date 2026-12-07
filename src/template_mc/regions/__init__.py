"""Region builders: tools, separate from the feature tree and the embedding, that turn other kinds of data into
labelled BED files: BED files whose fourth column labels each region. Such a file, with no overlaps, can be the one
file a [tree] source reads (combine joins several into one); it can also be the BED file of [data] region_sets (each
label a region set).
(The partition command below makes something else: a genome partition into two halves for held-out runs.)

    template-mc-regions COMMAND ...          (cli.py)

Builders, each run on its own settings file (a module with load(path) -> settings and build(settings, say=print),
registered in cli.BUILDERS):
  genes      CG -> gene: every CG linked to one gene through a gene annotation, written labelled by gene (genes.py)
  relabel    a BED file's regions with new labels through a mapping table (relabel.py)
  filter     a BED file's regions with chosen labels only, kept or excluded by name (filter.py)
  combine    several labelled BED files joined into one partition by the rules first and combine (combine.py)
  cluster    peak files -> genome tiles labelled by clusters of the peak sets they overlap (cluster.py)
Gene sets from RNA data are the first two in turn: genes (CG -> gene), then relabel (gene -> set or program).
Commands that take arguments instead (a module with HELP, add_arguments(parser) and main(args), in cli.COMMANDS):
  reference  a genome FASTA's CGs saved as the reference .npz (reference_npz.py)
  coverage   how many reference CGs BED files cover (coverage.py)
  partition  a genome partition into two halves (template_mc/partition.py, beside the runs that read partitions)
Shared helpers: annotation.py (GTF/GFF3 reader); template_mc/bed.py (BED reading and writing, cg_runs: per-CG
labels as BED intervals, merge: overlapping intervals merged); template_mc/settings.py (read_section: a settings
table read into a dataclass).
"""
