"""Command reference: a genome FASTA's CG positions saved as the .npz template-mC reads as a reference.

    template-mc-regions reference FASTA --out REF.npz [--chromosomes chr1 chr2 ...] [--all-records]

Reading a FASTA takes a minute or more for a mammalian genome; the .npz loads in seconds. Use it wherever template-mC
takes a reference: [data] reference in a run's or tree's settings, and coverage --reference. A run gives the same
results with the FASTA or its .npz (the same CGs), but stage keys follow the reference file, so switching from one
to the other rebuilds the stages.

What is kept
  records       by default every record whose name has no "_" (the primary chromosomes; alt, random, Un and decoy
                contigs left out); --all-records keeps all; --chromosomes names exactly the records to keep
  CGs           per record, the 0-based position of the C of every C followed by a G on the + strand (either case)
  lengths       every kept record's length, stored in the .npz too (reserved keys __chrom_names__ and
                __chrom_sizes__), so coverage and the tree's browser files know the genome's size without the FASTA
Also writes REF.chrom.sizes (two columns) beside the .npz, for browser tools that ask for one.
"""
import argparse
from pathlib import Path

from template_mc.io.reference import fasta_cgs_and_sizes, write_npz

HELP = "a genome FASTA's CG positions (and chromosome lengths) as the .npz template-mC reads as a reference"


def add_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("fasta", type=Path, metavar="FASTA", help="the genome FASTA (.fa, .fa.gz)")
    ap.add_argument("--out", type=Path, required=True, help="the .npz to write")
    ap.add_argument("--chromosomes", nargs="+", help="exactly these records (default: names without '_')")
    ap.add_argument("--all-records", action="store_true", help="every record, alt and unplaced contigs included")


def main(a: argparse.Namespace) -> None:
    if a.chromosomes:
        wanted = set(a.chromosomes)
        keep = wanted.__contains__
    elif a.all_records:
        keep = lambda name: True                                   # noqa: E731
    else:
        keep = lambda name: "_" not in name                        # noqa: E731
    print(f"reading {a.fasta}")
    cgs, sizes = fasta_cgs_and_sizes(a.fasta, keep)
    if a.chromosomes:
        missing = sorted(set(a.chromosomes) - set(cgs))
        assert not missing, f"{a.fasta}: no records {missing}"
    assert cgs, f"{a.fasta}: no records kept"
    out = a.out if a.out.suffix == ".npz" else a.out.with_suffix(".npz")
    write_npz(cgs, sizes, out)
    sizes_file = out.with_suffix(".chrom.sizes")
    sizes_file.write_text("".join(f"{c}\t{sizes[c]}\n" for c in cgs))
    n, bp = sum(len(p) for p in cgs.values()), sum(sizes.values())
    print(f"{len(cgs)} records, {bp:,} bp, {n:,} CGs ({1000 * n / bp:.2f} per kb)")
    print("records: " + ", ".join(list(cgs)[:30]) + (" ..." if len(cgs) > 30 else ""))
    print(f"wrote {out} and {sizes_file}")
