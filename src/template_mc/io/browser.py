"""The feature tree for genome browsers (IGV, UCSC, Ensembl, JBrowse, WashU): one track per level of the tree, each
item labelled by that level's own label, and one track of the region sets labelled by their labels in order. Made
from the tree stage's own tables (cg_labels.parquet, nodes.tsv, leaves.tsv), so it works on any finished tree stage.

Terms
  level         the split by the k-th source of [tree] order (k = 1 .. the number of sources)
  short label   a node's label without its source's name prefix ("ccre:dELS" -> "dELS"), written for browsers:
                "x (+ minor)" -> "x+minor", "other (a, b, c…)" -> "other(a,b,c...)", "a & b" -> "a&b", other spaces
                -> "_" (BED names are single printable words for UCSC); at most 255 characters
  level track   the CGs of the region sets that the level's source split, each labelled by the short label of its
                node at that level; adjacent CGs with one label form one item (from the first CG's C to the last CG's
                G), so an item is a stretch of the genome with that label. A node the level did not split (frozen) is
                not in the level's track, and a level that split nothing has no track. CGs in no region set are in no
                track and end items
  region sets   every region set's CGs as items named by the short labels of its path, "|"-separated, then the
                region set's name: "7_Enh|dELS|chr1:0Mb|leaf12" (leaf<k> as in region_sets.bed)
  colour        in a level track, one colour per short label; in the region-set track, the colour of the region set's
                first-level label

Outputs (in the output folder)
  tree.txt                      the tree as an indented outline: each node's label, CGs and share
  tracks/level<k>_<source>.bb   the level tracks as bigBed (BED9, indexed): for any browser, locally or from a URL;
                                in <source>, characters other than letters, digits and _ become _ (UCSC track names)
  tracks/region_sets.bb         the region-set track as bigBed
  bed/<same names>.bed.gz       the same tracks as gzipped BED9, each with a track line and provenance "#" lines
  all_tracks.bed.gz             every track in one file, one track line each: upload it once to UCSC (My Data >
                                Custom Tracks > file) or load it in IGV
  hub.txt                       a UCSC track hub (one-file form) for the bigBeds: put this folder on a web server
                                and give the address of hub.txt to UCSC (Track Hubs), Ensembl (Custom tracks), IGV
                                (File > Load from URL) or JBrowse; needs --genome. Its email line is a placeholder
  igv_session.xml               every track, for IGV Desktop (File > Open Session); IGV-Web: load tracks/*.bb with
                                Tracks > Local File instead
  chrom.sizes                   the chromosome sizes in the bigBeds, for the chromosomes the tree covers: as
                                given (run_folder.export_tree says from where), else each chromosome's last CG + 2
"""
import gzip
import re
from collections.abc import Sequence
from pathlib import Path
from xml.sax.saxutils import quoteattr

import numpy as np
import polars as pl
import pybigtools

from template_mc.io import bed
LAYOUT = 4                  # version of the browser files' layout: part of the up-to-date stamp (run_folder.export_tree),
                            # so raise it whenever export changes what it writes
PALETTE = ["31,119,180", "255,127,14", "44,160,44", "214,39,40", "148,103,189", "140,86,75", "227,119,194",
           "127,127,127", "188,189,34", "23,190,207", "174,199,232", "255,187,120", "152,223,138", "255,152,150",
           "197,176,213", "196,156,148", "247,182,210", "199,199,199", "219,219,141", "158,218,229"]
AUTOSQL = '''table bed9
"Browser extensible data, 9 fields: a feature tree track"
(
    string chrom;      "Reference sequence chromosome or scaffold"
    uint   chromStart; "Start position in chromosome"
    uint   chromEnd;   "End position in chromosome"
    string name;       "The label"
    uint   score;      "Not used (0)"
    char[1] strand;    "Not used (.)"
    uint   thickStart; "Same as chromStart"
    uint   thickEnd;   "Same as chromEnd"
    uint   reserved;   "itemRgb: the colour of the label"
)
'''


def short(label: str, prefixes: list[str]) -> str:
    """A node label for browsers (see the top)."""
    # a prefix "<partition>:" is removed only where a label begins: at the start, or after a space or "(" (labels
    # are joined as "a & b", "other (a, b)"). So with a partition named "e", the label "x_state:E7" stays as it is
    for p in sorted(prefixes, key=len, reverse=True):
        label = re.sub(rf"(?:^|(?<=[\s(])){re.escape(p)}:", "", label)
    label = label.replace(" (+ minor)", "+minor").replace("…", "...")
    m = re.fullmatch(r"other \((.*)\)", label)
    if m:
        label = "other(" + m.group(1).replace(", ", ",") + ")"
    label = label.replace(" & ", "&").replace(" ", "_")
    label = "".join(ch if 32 < ord(ch) < 127 else "_" for ch in label)
    return label[:255]


def outline(nodes: pl.DataFrame, leaves: pl.DataFrame) -> str:
    """The tree as indented text: label, CGs, share of the region sets' CGs, and the region set of each leaf."""
    total = int(leaves["cgs"].sum())
    leaf_of = dict(zip(leaves["node"].to_list(), leaves["leaf"].to_list()))
    cgs_of = dict(zip(leaves["node"].to_list(), leaves["cgs"].to_list()))
    children: dict[int, list[int]] = {}
    for i, p in zip(nodes["id"].to_list(), nodes["parent"].to_list()):
        children.setdefault(p, []).append(i)
    rows = {r["id"]: r for r in nodes.iter_rows(named=True)}
    kept: dict[int, int] = {}                       # CGs of each node that end in a region set

    def count(i: int) -> int:
        """A node's kept CGs: its own if it is a leaf (a region set), plus its children's."""
        kept[i] = cgs_of.get(i, 0) + sum(count(c) for c in children.get(i, []))
        return kept[i]
    count(0)
    lines = [f"{'node':60s} {'CGs':>12s} {'share':>7s}  region set",
             f"{'all CGs in region sets':60s} {total:>12,} {'100%':>7s}"]

    def walk(i: int, depth: int) -> None:
        for c in children.get(i, []):
            r = rows[c]
            name = "  " * depth + r["label"]
            share = kept[c] / max(total, 1)
            tag = f"leaf{leaf_of[c]}" if c in leaf_of else ""
            lines.append(f"{name[:60]:60s} {kept[c]:>12,} {share:>7.2%}  {tag}")
            walk(c, depth + 1)
    walk(0, 0)
    return "\n".join(lines) + "\n"


def _write_bed_gz(path: Path, runs: pl.DataFrame, comments: list[str], track: str) -> str:
    """Writes one track as gzipped BED9; returns its text from the track line on (for all_tracks.bed.gz)."""
    body = track + "\n" + runs.write_csv(separator="\t", include_header=False, quote_style="never")
    with gzip.open(path, "wt") as f:           # polars would write past the gzip layer if given the file
        f.write("".join(f"# {c}\n" for c in comments) + body)
    return body


def _write_bb(path: Path, runs: pl.DataFrame, sizes: dict[str, int]) -> None:
    rest = runs.select(pl.concat_str(["label", "score", "strand", "thickStart", "thickEnd", "itemRgb"],
                                     separator="\t"))[:, 0].to_list()
    pybigtools.open(str(path), "w").write(
        sizes, zip(runs["chrom"].to_list(), runs["start"].to_list(), runs["end"].to_list(), rest), autosql=AUTOSQL)


def _bed9(runs: pl.DataFrame, colour_of: dict[str, str]) -> pl.DataFrame:
    return runs.with_columns(score=pl.lit(0), strand=pl.lit("."), thickStart=pl.col("start"), thickEnd=pl.col("end"),
                             itemRgb=pl.col("label").replace_strict(colour_of))


def export(stage: Path, out: Path, sources: list[str], prefixes: list[str], provenance: list[str],
           genome: str | None = None, chrom_sizes: dict[str, int] | None = None, log=print) -> list[Path]:
    """Writes the browser files of a finished tree stage folder into out (see the top); returns the bigBed paths.
    sources: [tree] order; prefixes: the sources' names (stripped from labels); chrom_sizes: the chromosome sizes
    (None: each chromosome's last CG + 2)."""
    (out / "tracks").mkdir(parents=True, exist_ok=True)
    (out / "bed").mkdir(exist_ok=True)
    nodes = pl.read_csv(stage / "nodes.tsv", separator="\t")
    leaves = pl.read_csv(stage / "leaves.tsv", separator="\t")
    cg = pl.read_parquet(stage / "cg_labels.parquet", columns=["chrom", "pos", "leaf"]).with_columns(
        pl.col("chrom").cast(pl.String))
    (out / "tree.txt").write_text(outline(nodes, leaves))

    parent = dict(zip(nodes["id"].to_list(), nodes["parent"].to_list()))
    depth = dict(zip(nodes["id"].to_list(), nodes["depth"].to_list()))
    label = {i: short(x, prefixes) for i, x in zip(nodes["id"].to_list(), nodes["label"].to_list())}
    chains = []                                     # each region set's nodes from the root's child down
    for v in leaves["node"].to_list():
        chain = []
        while v > 0:
            chain.append(v)
            v = parent[v]
        chains.append(chain[::-1])

    covered = set(cg["chrom"].unique())
    if chrom_sizes is None:
        chrom_sizes = dict(cg.group_by("chrom").agg(pl.col("pos").max() + 2).iter_rows())
    missing = sorted(covered - set(chrom_sizes))
    assert not missing, f"the chromosome sizes lack chromosomes of the tree: {missing[:5]}"
    sizes = {c: int(n) for c, n in chrom_sizes.items() if c in covered}
    (out / "chrom.sizes").write_text("".join(f"{c}\t{n}\n" for c, n in sorted(sizes.items())))
    # every CG, so CGs in no region set end items; lexicographic chromosome order, as bigBed needs
    on = cg.sort("chrom", "pos")
    chrom, pos, leaf = on["chrom"].to_numpy().astype(object), on["pos"].to_numpy(), on["leaf"].to_numpy()

    def per_cg(names_of_leaf: Sequence[str | None]) -> tuple[np.ndarray, list[str]]:
        """Each CG's label code from its region set's label (None: not in the track), and the labels."""
        uniq = sorted({x for x in names_of_leaf if x is not None})
        index = {x: i for i, x in enumerate(uniq)}
        code_of_leaf = np.array([index[x] if x is not None else -1 for x in names_of_leaf] + [-1], np.int64)
        return code_of_leaf[np.where(leaf >= 0, leaf, len(names_of_leaf))], uniq

    tracks = []                                     # (stem, title, description, runs)
    for k in range(1, len(sources) + 1):
        at = [next((label[v] for v in ch if depth[v] == k), None) for ch in chains]
        code, uniq = per_cg(at)
        colour = {x: PALETTE[i % len(PALETTE)] for i, x in enumerate(uniq)}
        runs = _bed9(bed.cg_runs(chrom, pos, code, uniq), colour)
        if runs.height == 0:
            log(f"browser: level {k} ({sources[k - 1]}) split no region set's node: no track")
            continue
        # the file stem is also the hub's track name, in which UCSC allows only letters, digits and _
        stem = re.sub(r"\W", "_", f"level{k}_{sources[k - 1]}", flags=re.ASCII)
        tracks.append((stem, f"tree L{k} {sources[k - 1]}",
                       f"feature tree level {k}: the labels of source {sources[k - 1]} where it split; "
                       f"{len(uniq):,} labels", runs))
    first = [label[ch[0]] if ch else "" for ch in chains]          # each region set's first-level label
    first_colour = {x: PALETTE[i % len(PALETTE)] for i, x in enumerate(sorted(set(first)))}
    joint = ["|".join(label[v] for v in ch)[:240] + f"|leaf{i}" for i, ch in enumerate(chains)]
    code, uniq = per_cg(joint)
    colour = {joint[i]: first_colour[first[i]] for i in range(len(chains))}
    runs = _bed9(bed.cg_runs(chrom, pos, code, uniq), colour)
    tracks.append(("region_sets", "tree region sets",
                   f"feature tree region sets: labels in order ({' > '.join(sources)}), then the region set; "
                   f"{len(uniq):,} region sets", runs))

    written, everything = [], []
    for stem, title, description, runs in tracks:
        track = (f'track name="{title}" description="{description}" itemRgb="On" visibility="pack"')
        everything.append(_write_bed_gz(out / "bed" / f"{stem}.bed.gz", runs,
                                        provenance + [f"track: {description}"], track))
        _write_bb(out / "tracks" / f"{stem}.bb", runs, sizes)
        written.append(out / "tracks" / f"{stem}.bb")
        log(f"browser: {stem}: {runs.height:,} items")
    with gzip.open(out / "all_tracks.bed.gz", "wt") as f:
        f.write("".join(f"# {c}\n" for c in provenance) + "".join(everything))

    resources = "\n".join(f"        <Resource path={quoteattr(f'tracks/{stem}.bb')} name={quoteattr(title)}/>"
                          for stem, title, _, _ in tracks)
    (out / "igv_session.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<Session{f" genome={quoteattr(genome)}" if genome else ""} version="8">\n'
        f"    <Resources>\n{resources}\n    </Resources>\n</Session>\n")
    hub = out / "hub.txt"
    if genome:
        stanzas = [f"track {stem}\nshortLabel {title[:17]}\nlongLabel {description[:76]}\ntype bigBed 9\n"
                   f"bigDataUrl tracks/{stem}.bb\nitemRgb on\nvisibility pack\npriority {i + 1}\n"
                   for i, (stem, title, description, _) in enumerate(tracks)]
        hub.write_text("hub template_mc_feature_tree\nshortLabel feature tree\n"
                       f"longLabel template-mC feature tree ({' > '.join(sources)})\nuseOneFile on\n"
                       "email replace-with-a-contact-address\n\n"
                       f"genome {genome}\n\n" + "\n".join(stanzas))
    elif hub.exists():
        hub.unlink()
    else:
        log("browser: no hub.txt (it needs --genome, e.g. hg38)")
    return written
