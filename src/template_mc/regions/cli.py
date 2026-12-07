"""The region tools' command line.

    template-mc-regions BUILDER SETTINGS    runs one builder on its settings file
    template-mc-regions reference FASTA ... a FASTA's CGs as the reference .npz (reference --help)
    template-mc-regions coverage BED ...    CG coverage of BED files (its arguments: coverage --help)
    template-mc-regions partition --by ...  a genome partition into two halves (partition --help)
    template-mc-regions --help              lists the commands
"""
import argparse
from pathlib import Path

from template_mc.io import partition
from template_mc.regions import cluster, combine, coverage, genes, markers, reference_npz, relabel
from template_mc.regions import filter as region_filter

BUILDERS = {
    "genes": (genes, "CG -> gene: a BED file labelled by gene, from a GTF/GFF3 annotation (group genes into "
                     "sets or programs with relabel)"),
    "relabel": (relabel, "a BED file's regions with new labels from an input label -> output label table "
                         "(e.g. gene -> program on genes' genes.bed)"),
    "markers": (markers, "cell types' marker genes (Seurat, scanpy, GMT or a table) as gene bodies labelled by cell "
                         "type, for the deviation benchmarks; a gene can have several labels"),
    "filter": (region_filter, "a BED file's regions with chosen labels only: keep the named labels or exclude them"),
    "combine": (combine, "several labelled BED files joined into one partition (rules first and combine), the one "
                         "file a tree source reads"),
    "cluster": (cluster, "peak files (ChIP, ATAC) -> genome tiles labelled by clusters of which peak sets they "
                         "overlap (TF-IDF, SVD, k-means), a partition for a tree source"),
}
# commands that take arguments instead of a settings file: each module has HELP, add_arguments(parser) and main(args)
COMMANDS = {"reference": reference_npz, "coverage": coverage, "partition": partition}


def main() -> None:
    ap = argparse.ArgumentParser(prog="template-mc-regions",
                                 description="Build labelled BED files for the feature tree from other kinds of data.")
    sub = ap.add_subparsers(dest="builder", required=True, metavar="COMMAND")
    for name, (_, text) in BUILDERS.items():
        sub.add_parser(name, help=text).add_argument("settings", type=Path)
    for name, module in COMMANDS.items():
        module.add_arguments(sub.add_parser(name, help=module.HELP, description=module.HELP))
    a = ap.parse_args()
    if a.builder in COMMANDS:
        COMMANDS[a.builder].main(a)
        return
    module = BUILDERS[a.builder][0]
    module.build(module.load(a.settings))


if __name__ == "__main__":
    main()
