"""A run's settings file (TOML), read into frozen dataclasses: one per section.

README.md ("Settings", "Sweeps", "Benchmarks", "Comparing embedding methods", "Leiden clustering") lists every
setting with its default and meaning; the dataclasses below hold the same settings, each with a short comment. A
minimal settings file:

    [data]
    cells = "cells.tsv"            # the cells table (cells.py)
    reference = "mm10.fa"          # the reference genome (FASTA, plain or gzipped) or an .npz of CG positions
    region_sets = "sets.bed"       # the region-set table, unless a [tree] section builds it

    [design]                       # what the columns of the cells table mean (cells.py, correction.py)
    keep = ["timepoint"]
    remove = ["plate"]

    [run]
    workers = 8

How a file is read (read_section, the same for every section):
  - a setting that is not a field of the section's dataclass is an error, so a misspelled setting never passes
    unnoticed; so is a missing required setting (a field without a default)
  - each value must have the field's type: a list for a tuple field (["timepoint"], never "timepoint"), whose
    items have the item type; an integer for an int field; a number for a float field; true or false for a bool
  - lists become tuples, because the dataclasses are frozen: no code can change the settings after loading
  - paths (Path fields) are relative to the settings file's folder and are stored resolved
  - an empty text leaves an optional setting (one whose default is none) unset, path or text alike
Then each section's own function checks what the types cannot say (allowed values, settings that go together), and
load checks what spans sections. Names that become folder or file names (the run's name, sweep design names, tree
source names, compared methods' names) must be non-empty, without "/", and not "." or ".." (check_name).
"""
import dataclasses
import tomllib
import types
import typing
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl

if TYPE_CHECKING:                     # the protocol every dataclass meets (it exists only for type checkers)
    from _typeshed import DataclassInstance


# ---- the sections ----------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Data:
    """[data]: the inputs."""
    reference: Path                    # the reference genome: FASTA (.fa, .fa.gz) or .npz of CG positions
    cells: Path | None = None          # the cells table; needed by every command but template-mc tree
    genome: str | None = None          # the genome's name for browsers (hub.txt, IGV session), e.g. hg38
    chrom_sizes: Path | None = None    # chromosome lengths (UCSC .chrom.sizes) for the tree's browser files
    h5: str = "h5"                     # the cells table's column with each cell's h5 file
    dataset: str = "dataset"           # its column with the path of the cell's calls in that file
    region_sets: Path | None = None    # the region-set table (BED), unless a [tree] builds it
    blocks_bp: int = 1_000_000         # with neither region_sets nor a [tree]: the region sets are blocks of this size
    chromosomes: tuple[str, ...] | None = None   # the chromosomes used, in order (default: every chromosome named
    #                                              chr<number> or <number>, in numeric order)
    min_reference_match: float = 0.9   # the share of h5 rows that must land on a reference CG (cache.py)
    position_base: int = 0             # 0 if the h5 tables' positions count from 0, 1 if from 1


@dataclass(frozen=True)
class Design:
    """[design]: what the columns of the cells table mean (cells.py, correction.py)."""
    split: str = "split"               # each cell's role: train, test or holdout
    keep: tuple[str, ...] = ()         # the kept (biological) factors: fitted, left in
    remove: tuple[str, ...] = ()       # the removed (technical) factors: fitted, subtracted
    fit_within: str | None = None      # a separate fit per value of this column
    fit_on: str | None = None          # an SQL condition on the cells: which train cells the fit learns from
    fold: str = "fold"                 # each cell's fold, 0 or 1


@dataclass(frozen=True)
class Fractions:
    """The share of the train and of the test cells a run uses (cells.py). Not a section of the settings file: the
    sweep sets it for its runs from [sweep] train_fraction and test_fraction (sweep.base); otherwise every cell."""
    train: float = 1.0
    test: float = 1.0


@dataclass(frozen=True)
class Source:
    """[tree.sources.NAME]: a source of the feature tree (tree.py): one labelled BED file without overlaps. Several
    files are combined into one beforehand (template-mc-regions combine)."""
    name: str                          # NAME, from the section's title; its labels' prefix
    file: Path                         # its labelled BED file (a partition: no overlapping intervals)
    drop_unlabeled: bool = False       # true: CGs without one of its labels are dropped; every leaf below holds one


@dataclass(frozen=True)
class Tree:
    """[tree]: the feature tree (tree.py), instead of [data] region_sets."""
    order: tuple[str, ...]             # the sources, in the order the tree splits by them
    min_cgs: int                       # the fewest CGs a node may have
    sources: dict[str, Source] = field(default_factory=dict)


COLOR_KINDS, COLOR_SCALES = ("auto", "continuous", "categorical"), ("auto", "linear", "log")


@dataclass(frozen=True)
class UmapColor:
    """One UMAP plot (plots.py): the cells.tsv column it is coloured by, as a colour scale (continuous) or one colour
    per value (categorical), and for a colour scale linear or log; auto: chosen from the column's values."""
    column: str
    kind: str = "auto"
    scale: str = "auto"


@dataclass(frozen=True)
class Method:
    """[method]: the free settings of the method (templates.py, embedding.py)."""
    pseudogroups: int = 300            # k-means clusters of the region-set embedding
    agreement_min: float = 0.15        # the fold agreement a template needs to be kept
    agreement_power: float = 0.75      # each embedding axis is multiplied by its agreement to this power
    ridge: float = 1.0                 # how strongly coefficients are shrunk toward zero
    bin_bp: int | None = None          # None: the model's bins are the cache's windows; else windows pooled into tiles
    region_set_pcs: int = 30           # principal components of the region-set embedding
    max_templates: int = 400           # the most templates learned


@dataclass(frozen=True)
class Outputs:
    """[outputs]: what is made from the finished embedding, for looking at it and judging it. None of it is part of
    the embedding: changing these remakes only the clusters stage and the run folder (pipeline.py)."""
    clusters: int = 100                # k-means clusters of the final embedding (the benchmarks' state without labels)
    umap: bool = False                 # add a UMAP layout to the run's cells.tsv
    umap_colors: tuple[UmapColor, ...] = ()   # cells.tsv columns: one UMAP plot coloured by each (plots.py)


@dataclass(frozen=True)
class Windows:
    """[windows]: the adaptive windows, the calls cache's bins (windows.py)."""
    bp: int = 200                      # the tile size: every window spans less than this
    delta: float = 0.3                 # a break: the dense runs either side differ in pooled level by this much
    dense: int = 3                     # CGs a dense run needs
    dense_bp: int = 100                # within this many bp of the gap; also the least distance between breaks
    min_calls: int = 30                # pooled calls a dense run needs
    cells: int = 20_000                # train cells pooled for the levels


@dataclass(frozen=True)
class Run:
    """[run]: where the outputs go and how the run is made."""
    store: Path                        # the checkpoint store (store.py), shared by runs (default: "store")
    runs: Path                         # the folder of run folders (default: "runs")
    name: str = "default"              # the run's name: its folder is <runs>/<name>
    seed: int = 0                      # the seed of the k-means steps
    partition: Path | None = None      # a genome partition (partition.py): with half, the run sees only that half
    half: int | None = None            # 1 or 2
    workers: int = 1                   # processes reading h5 files and fitting cells


OUTPUT_SETTINGS = ("clusters",)       # the swept settings that are [outputs] settings, not [method] ones
SLOW_SETTINGS = ("pseudogroups", "region_set_pcs", "max_templates", "agreement_min", "ridge")
# [method] settings a sweep can try in [sweep.slow]: region_set_pcs remakes the region-set embedding and everything
# after it, pseudogroups the pseudogroups onward, max_templates and agreement_min the model onward, ridge the
# coefficients onward
FAST_SETTINGS = ("agreement_power", "clusters")
# settings a sweep can try in [sweep.fast]: they remake only the final embedding and its clusters ([method]
# agreement_power, [outputs] clusters)


@dataclass(frozen=True)
class SweepTrees:
    """[sweep.slow.trees]: combinations of the tree's sources to try (sweep.py)."""
    sources: tuple[str, ...] | None = None      # the sources combined (default: every [tree.sources] source)
    priority: tuple[str, ...] | None = None     # their order within a combination (default: [tree] order, then the
    #                                             other sources as declared)
    ordered: bool = True                        # false: every order of each combination is a choice of its own
    min_sources: int = 1
    max_sources: int | None = None              # default: all the swept sources


@dataclass(frozen=True)
class SweepDesign:
    """[[sweep.slow.designs]]: a named choice of kept and removed factors. fit_within and fit_on: None (not given)
    keeps [design]'s; an empty text "" unsets it for this design; any other text replaces it."""
    name: str
    keep: tuple[str, ...] = ()
    remove: tuple[str, ...] = ()
    fit_within: str | None = None
    fit_on: str | None = None


@dataclass(frozen=True)
class Sweep:
    """[sweep]: the alternatives to try (sweep.py): slow choices (trees, designs, slow [method] settings), and for
    each, every combination of the fast ones."""
    seed: int = 0                               # breaks ties in the order trees are tried
    train_fraction: float = 1.0                 # the share of train cells every sweep run uses (cells.py)
    test_fraction: float = 1.0                  # the share of test cells every sweep run embeds and judges
    trees: SweepTrees | None = None
    designs: tuple[SweepDesign, ...] = ()
    slow: tuple[tuple[str, tuple], ...] = ()    # ([method] setting, its values), SLOW_SETTINGS only
    fast: tuple[tuple[str, tuple], ...] = ()    # ([method] or [outputs] setting, its values), FAST_SETTINGS only


@dataclass(frozen=True)
class Benchmark:
    """[benchmark]: the experiment's design roles, from which the metrics that judge every run the same way are made,
    the declared metrics and the user's scripts (benchmark.py, metrics.py). File settings hold resolved paths as
    text."""
    unit: str | None = None                     # the biological replicate (embryo, organoid, donor)
    condition: tuple[str, ...] = ()             # the biology units sharing it should match (timepoint; line, day)
    within_unit: tuple[str, ...] = ()           # technical factors that vary inside one unit (plate, well, run)
    between_unit: tuple[str, ...] = ()          # technical factors that separate whole units (prep)
    covariates: tuple[str, ...] = ("calls", "level")    # per-cell nuisance values (columns of the run's cells.tsv)
    labels: tuple[str, ...] = ()                # optional independent cell labels
    by: tuple[str, ...] = ()                    # columns: every built-in metric on the cells also per value of each
    #                                             (e.g. a period column, early and late), over the judged cells having it
    evaluate: tuple[str, ...] = ("test",)       # the split values whose cells are judged
    pool: tuple[str, ...] = ("train", "test")   # the split values whose cells can be neighbours (never holdout)
    neighbours: int = 30
    scripts: tuple[str, ...] = ()               # your own benchmark scripts (the contract: judge/user_scripts.py)
    metrics: tuple[dict, ...] = ()              # declared neighbour metrics ([[benchmark.metric]]; metrics.py)
    builtin_metrics: bool = True                # also the metrics made from the roles (metrics.builtin)
    seed_floor: bool = True                     # also run the base run's seed copies: each metric's floor
    seed_copies: int = 1                        # seed copies <name>__seed<k> with seed + k, k = 1 ... n: a run's
    #                                             noise is the sd of log(value) over it and its copies
    #                                             (benchmark.category_table)
    partitions: tuple[str, ...] = ()            # genome partitions (partition.py): each judged run is also made on
    #                                             each half of each, and the halves compared (held_out_genome)
    split_cells: tuple[str, ...] = ()           # blocks for the split-cells benchmark (half_cells.py), e.g.
    #                                             ["cg", "window", "1000", "10000", "100000"]; empty: not run
    split_cells_n: int = 5000                   # test cells split
    regions_should: tuple[str, ...] = ()        # BED files the embedding should draw on (built-in region metrics)
    regions_shouldnt: tuple[str, ...] = ()      # BED files the embedding should not draw on (the same)
    regions: tuple[str, ...] = ()               # more BED files, for declared region:<name> metrics
    deviations: tuple[str, ...] = ()            # labelled BED files: each cell's departure under each label
    #                                             (deviations.py), compared among neighbours (built-in metrics)
    deviations_min_calls: int = 20              # fewer calls under a label: the cell has no value there
    deviation_shuffles: int = 3                 # shuffled-label copies of each deviations file, the null its
    #                                             metrics are read against (deviations.py; 0: none)
    categories: tuple[tuple[str, str], ...] = ()   # (group, category): re-files a built-in group's metrics
    genome_halves: tuple[str, ...] = ()         # partitions made from the reference (size, cgs, blocks), each like a
    #                                             [benchmark] partitions file (benchmark.partition_names)
    inferred: tuple[str, ...] = ()              # not a setting: the roles left out and inferred (infer_roles)


@dataclass(frozen=True)
class CompareMethod:
    """[[compare.method]]: another embedding method's results (compare.py): files of neighbour lists or
    coordinates, each labelled by what it is. Files are resolved paths as text."""
    name: str
    embedding: str                                    # its embedding of the cells (required)
    seed: tuple[str, ...] = ()                        # the same method with other seeds: its own noise
    twins: tuple[tuple[str, tuple[str, str]], ...] = ()   # (partition name, (half 1, half 2)): held-out genome
    regions: tuple[tuple[str, str], ...] = ()         # (region file name, embedding from those regions alone)
    split_cells: str | None = None                    # its embedding of the exported half-cells


@dataclass(frozen=True)
class Compare:
    """[compare]: other embedding methods judged by the same [benchmark] metrics as this run (compare.py)."""
    id: str = "cell_id"                               # the cells-table column the other methods' files name cells by
    methods: tuple[CompareMethod, ...] = ()


@dataclass(frozen=True)
class Leiden:
    """[leiden]: the Leiden clustering grid run on one chosen embedding (leiden.py)."""
    n_neighbors: tuple[int, ...] = (15, 30)
    weighting: tuple[str, ...] = ("umap",)          # umap (fuzzy simplicial set, scanpy's) or jaccard (PhenoGraph's)
    resolution: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0)
    objective: tuple[str, ...] = ("modularity",)    # modularity (RBConfiguration) or cpm
    seeds: int = 3                                  # partitions per combination, seeds 0 .. seeds - 1
    n_iterations: int = -1                          # Leiden iterations; negative: until no improvement


@dataclass(frozen=True)
class Settings:
    path: Path                                      # the settings file
    data: Data
    design: Design
    method: Method
    run: Run
    outputs: Outputs = field(default_factory=Outputs)
    tree: Tree | None = None
    sweep: Sweep | None = None
    benchmark: Benchmark | None = None
    windows: Windows = field(default_factory=Windows)
    compare: Compare | None = None
    leiden: Leiden = field(default_factory=Leiden)
    fractions: Fractions = field(default_factory=Fractions)    # set by the sweep, never by the settings file


# ---- reading one section ---------------------------------------------------------------------------------------------
def read_section[T: DataclassInstance](table: Any, cls: type[T], where: str, here: Path,
                    convert: dict[str, Callable[[Any], Any]] | None = None, internal: tuple[str, ...] = ()) -> T:
    """A settings table as an instance of the dataclass cls (the module docstring says how). where: the section's
    name for messages, e.g. "[data]"; here: the folder relative paths start from. convert: per setting, a function
    that reads its value instead of the type-based reading (for values that are tables or need their own checks).
    internal: fields the code fills in, which the file may not set."""
    assert isinstance(table, dict), f"{where}: a table of settings, not {table!r}"
    fields = {f.name: f for f in dataclasses.fields(cls) if f.name not in internal}
    unknown = sorted(set(table) - set(fields))
    assert not unknown, f"{where}: unknown settings {unknown} (the settings are {', '.join(fields)})"
    missing = [name for name, f in fields.items() if name not in table
               and f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING]
    assert not missing, f"{where}: {', '.join(missing)} required"
    hints = typing.get_type_hints(cls)
    convert = convert or {}
    values = {name: convert[name](value) if name in convert else read_value(value, hints[name], f"{where} {name}", here)
              for name, value in table.items()}
    return cls(**values)


def read_value(value: Any, kind: Any, where: str, here: Path) -> Any:
    """One setting's value read as the type `kind` (the module docstring says how)."""
    if isinstance(kind, types.UnionType):              # X | None: TOML has no "none", so the value is an X
        if value == "":                                # an empty text: unset
            return None
        (kind,) = [k for k in typing.get_args(kind) if k is not type(None)]
    if typing.get_origin(kind) is tuple:               # tuple[X, ...]: a list of X
        assert isinstance(value, list), f"{where}: a list, e.g. [{value!r}], not {value!r}"
        (item, _) = typing.get_args(kind)
        return tuple(read_value(v, item, where, here) for v in value)
    if kind is Path:
        assert isinstance(value, str) and value, f"{where}: a path, not {value!r}"
        return (here / value).resolve()
    if kind is bool:
        assert isinstance(value, bool), f"{where}: true or false, not {value!r}"
        return value
    if kind is int:
        assert isinstance(value, int) and not isinstance(value, bool), f"{where}: an integer, not {value!r}"
        return value
    if kind is float:
        assert isinstance(value, (int, float)) and not isinstance(value, bool), f"{where}: a number, not {value!r}"
        return float(value)
    if kind is str:
        assert isinstance(value, str), f"{where}: text, not {value!r}"
        return value
    raise TypeError(f"{where}: no reader for settings of type {kind}")


def _paths_as_text(where: str, here: Path) -> Callable[[Any], tuple[str, ...]]:
    """A converter for a list of file paths kept as text (the [benchmark] files)."""
    return lambda value: tuple(str(p) for p in read_value(value, tuple[Path, ...], where, here))


def check_name(name: str, where: str) -> str:
    """A name that becomes a folder or file name (the run's, a sweep design's, a tree source's, a compared
    method's): non-empty, without "/", and not "." or ".." (which would name the runs folder itself or its
    parent)."""
    assert name and "/" not in name and name not in (".", ".."), \
        f'{where}: {name!r} cannot name a folder: give a non-empty name without "/" (and not "." or "..")'
    return name


def short_number(x: Any) -> str:
    """A number as written in names (sweep variants, sample tags, Leiden combinations) and variants.tsv: an int as
    written; a float in %g form (1, 0.5) when that keeps its value exactly, else repr (0.1234561), so that two
    different values never share a name; anything else by str."""
    if isinstance(x, float):
        return f"{x:g}" if float(f"{x:g}") == x else repr(x)
    return str(x)


# ---- the sections' own checks ----------------------------------------------------------------------------------------
def check_design(keep: tuple[str, ...], remove: tuple[str, ...], fit_within: str | None, where: str) -> None:
    """A design's columns: none both kept and removed, and fit_within neither (each block's cells all share its
    value, so it can only be fitted as the blocks themselves)."""
    both = sorted(set(keep) & set(remove))
    assert not both, f"{where}: {both} both kept and removed"
    assert not fit_within or (fit_within not in keep and fit_within not in remove), \
        f"{where} fit_within {fit_within!r} is also kept or removed: a block's cells all share it, so leave it out"


def _data(table: dict, here: Path) -> Data:
    data = read_section(table, Data, "[data]", here)
    assert data.position_base in (0, 1), "[data] position_base: 0 or 1"
    assert data.chromosomes != (), "[data] chromosomes: a list of one or more; leave it out for the default"
    assert data.blocks_bp > 0, "[data] blocks_bp: a positive number of bp"
    return data


def _design(table: dict, here: Path) -> Design:
    design = read_section(table, Design, "[design]", here)
    check_design(design.keep, design.remove, design.fit_within, "[design]")
    return design


def umap_color(item: Any, where: str = "[outputs] umap_colors") -> UmapColor:
    """An entry of umap_colors: a column name; "column:kind:scale" (either part optional, in any order, e.g.
    "calls:log", "TimePoint:categorical"); or a table {column, kind, scale}."""
    if isinstance(item, dict):
        bad = set(item) - {"column", "kind", "scale"}
        assert not bad and "column" in item, f"{where}: a table needs column (and optionally kind, scale): {item}"
        c = UmapColor(str(item["column"]), str(item.get("kind", "auto")), str(item.get("scale", "auto")))
    else:
        column, *opts = str(item).split(":")
        kinds = [o for o in opts if o in COLOR_KINDS]
        scales = [o for o in opts if o in COLOR_SCALES]          # "auto" is both: as a kind and as a scale
        bad = [o for o in opts if o not in COLOR_KINDS + COLOR_SCALES]
        assert not bad, f"{where} {item!r}: {bad} are neither a kind {COLOR_KINDS} nor a scale {COLOR_SCALES}"
        kinds_only = [o for o in kinds if o != "auto"]
        scales_only = [o for o in scales if o != "auto"]
        assert len(kinds_only) <= 1 and len(scales_only) <= 1, \
            f"{where} {item!r}: give at most one kind {COLOR_KINDS} and one scale {COLOR_SCALES}"
        c = UmapColor(column, (kinds_only or ["auto"])[0], (scales_only or ["auto"])[0])
    assert c.kind in COLOR_KINDS, f"{where} {c.column}: kind one of {COLOR_KINDS}"
    assert c.scale in COLOR_SCALES, f"{where} {c.column}: scale one of {COLOR_SCALES}"
    assert not (c.kind == "categorical" and c.scale != "auto"), \
        f"{where} {c.column}: a scale (linear, log) is for continuous colours, not categorical"
    return c


MOVED_TO_OUTPUTS = ("clusters", "umap", "umap_colors")      # [method] settings that are now in [outputs]


def _method(table: dict, here: Path) -> Method:
    moved = [k for k in MOVED_TO_OUTPUTS if k in table]
    assert not moved, (f"[method] {', '.join(moved)}: these are not part of the embedding and are now set in "
                       f"[outputs]; move them there")
    method = read_section(table, Method, "[method]", here)
    assert method.bin_bp is None or method.bin_bp > 0, "[method] bin_bp: a positive number of bp"
    return method


def _outputs(table: dict, here: Path) -> Outputs:
    def colors(value: Any) -> tuple[UmapColor, ...]:
        assert isinstance(value, list), "[outputs] umap_colors: a list"
        return tuple(umap_color(x) for x in value)
    outputs = read_section(table, Outputs, "[outputs]", here, convert={"umap_colors": colors})
    assert outputs.clusters >= 1, "[outputs] clusters: at least 1"
    assert outputs.umap or not outputs.umap_colors, "[outputs] umap_colors needs umap = true"
    return outputs


def _windows(table: dict, here: Path) -> Windows:
    windows = read_section(table, Windows, "[windows]", here)
    assert windows.bp > 0, "[windows] bp: a positive number of bp"
    return windows


def _run(table: dict, here: Path) -> Run:
    table = {"store": "store", "runs": "runs", **table}
    run = read_section(table, Run, "[run]", here)
    check_name(run.name, "[run] name")
    assert (run.partition is None) == (run.half is None), "[run] partition and half go together"
    assert run.half in (None, 1, 2), "[run] half: 1 or 2"
    return run


def _tree(table: dict, here: Path) -> Tree:
    def source(name: str, item: Any) -> Source:
        check_name(name, f"[tree.sources.{name}]")
        assert isinstance(item, dict) and "name" not in item, \
            f"[tree.sources.{name}]: a table of file and drop_unlabeled (its name is the table's title)"
        assert "strict" not in item, f"[tree.sources.{name}] strict: now named drop_unlabeled"
        if "partitions" in item:
            files = item["partitions"] if isinstance(item["partitions"], list) else []
            one = (f'; with one file, write file = "{files[0]["file"]}"'
                   if len(files) == 1 and isinstance(files[0], dict) and "file" in files[0] else "")
            raise AssertionError(f"[tree.sources.{name}] partitions: a source now reads one labelled BED file "
                                 f"(file = ...). Combine several files into one first with template-mc-regions "
                                 f"combine (the same partitions and rules), and give its regions.bed{one}")
        return read_section({**item, "name": name}, Source, f"[tree.sources.{name}]", here)

    def sources(value: Any) -> dict[str, Source]:
        assert isinstance(value, dict), "[tree] sources: one [tree.sources.NAME] table per source"
        return {name: source(name, item) for name, item in value.items()}
    tree = read_section(table, Tree, "[tree]", here, convert={"sources": sources})
    missing = [o for o in tree.order if o not in tree.sources]
    assert not missing, f"[tree] order: no source {missing}"
    return tree


def _sweep(table: dict, here: Path, tree: Tree | None, design: Design) -> Sweep:
    def trees(value: Any) -> SweepTrees:
        assert tree is not None, "[sweep.slow.trees] combines the [tree] sources: it needs a [tree]"
        t = read_section(value, SweepTrees, "[sweep.slow.trees]", here)
        swept = t.sources or tuple(tree.sources)
        unknown = [x for x in (*swept, *(t.priority or ())) if x not in tree.sources]
        assert not unknown, f"[sweep.slow.trees]: no [tree.sources] {sorted(set(unknown))}"
        assert len(set(swept)) == len(swept), "[sweep.slow.trees] sources: each source once"
        if t.priority is not None:
            assert len(set(t.priority)) == len(t.priority), "[sweep.slow.trees] priority: each source once"
            missing = [x for x in swept if x not in t.priority]
            assert not missing, f"[sweep.slow.trees] priority must rank every swept source; missing {missing}"
        top = t.max_sources if t.max_sources is not None else len(swept)
        assert 1 <= t.min_sources <= top <= len(swept), (f"[sweep.slow.trees]: need 1 <= min_sources "
                                                         f"({t.min_sources}) <= max_sources ({top}) <= "
                                                         f"sources ({len(swept)})")
        return t

    def one_design(value: Any) -> SweepDesign:
        def kept_text(where: str) -> Callable[[Any], str]:      # "" stays "": it unsets [design]'s value
            return lambda v: read_value(v, str, f"[[sweep.slow.designs]] {where}", here)
        d = read_section(value, SweepDesign, "[[sweep.slow.designs]]", here,
                         convert={"fit_within": kept_text("fit_within"), "fit_on": kept_text("fit_on")})
        check_name(d.name, "[[sweep.slow.designs]] name")
        fit_within = design.fit_within if d.fit_within is None else (d.fit_within or None)
        check_design(d.keep, d.remove, fit_within, f"[[sweep.slow.designs]] {d.name!r}:")
        return d

    def values(tier: str, setting: str, value: Any) -> tuple[str, tuple]:
        """A swept [method] setting's values, each of the setting's type."""
        other_tier = "fast" if tier == "slow" else "slow"
        allowed, other = (SLOW_SETTINGS, FAST_SETTINGS) if tier == "slow" else (FAST_SETTINGS, SLOW_SETTINGS)
        assert setting not in other, f"[sweep.{tier}] {setting}: a {other_tier} setting: put it in [sweep.{other_tier}]"
        assert setting in allowed, f"[sweep.{tier}] {setting}: not a setting that can be swept here ({allowed})"
        assert isinstance(value, list) and value, f"[sweep.{tier}] {setting}: a list of values"
        kind = typing.get_type_hints(Outputs if setting in OUTPUT_SETTINGS else Method)[setting]
        return setting, read_value(value, tuple[kind, ...], f"[sweep.{tier}] {setting}", here)

    table = dict(table)
    slow_table, fast_table = table.pop("slow", {}), table.pop("fast", {})
    for name, t in (("[sweep.slow]", slow_table), ("[sweep.fast]", fast_table)):
        assert isinstance(t, dict), f"{name}: a table of settings, not {t!r}"
    slow_table, fast_table = dict(slow_table), dict(fast_table)
    sweep = read_section(table, Sweep, "[sweep]", here, internal=("trees", "designs", "slow", "fast"))
    assert 0 < sweep.train_fraction <= 1 and 0 < sweep.test_fraction <= 1, \
        "[sweep] train_fraction, test_fraction: in (0, 1]"
    sweep_trees = trees(slow_table.pop("trees")) if "trees" in slow_table else None
    designs = slow_table.pop("designs", [])
    assert isinstance(designs, list), "[[sweep.slow.designs]]: one table per design"
    designs = tuple(one_design(d) for d in designs)
    names = [d.name for d in designs]
    assert len(set(names)) == len(names), "[[sweep.slow.designs]]: two designs with the same name"
    return dataclasses.replace(
        sweep, trees=sweep_trees, designs=designs,
        slow=tuple(values("slow", k, v) for k, v in slow_table.items()),
        fast=tuple(values("fast", k, v) for k, v in fast_table.items()))


def _benchmark(table: dict, here: Path) -> Benchmark:
    def categories(value: Any) -> tuple[tuple[str, str], ...]:
        assert isinstance(value, dict), '[benchmark] categories: a table, e.g. {split_cells = "biological"}'
        return tuple((k, read_value(v, str, f"[benchmark] categories {k}", here)) for k, v in value.items())
    table = dict(table)
    declared = table.pop("metric", [])               # [[benchmark.metric]]: a list of tables
    assert isinstance(declared, list), "[[benchmark.metric]]: one table per metric"
    files = ("scripts", "regions_should", "regions_shouldnt", "regions", "partitions", "deviations")
    convert = {k: _paths_as_text(f"[benchmark] {k}", here) for k in files} | {"categories": categories}
    b = read_section(table, Benchmark, "[benchmark]", here, convert=convert, internal=("metrics", "inferred"))
    made = ("size", "cgs", "blocks")                 # the partition methods (partition.py) that need only the reference
    bad = [x for x in b.genome_halves if x not in made]
    assert not bad, (f"[benchmark] genome_halves {bad}: one of {made} (for partitions by genes or a table, make "
                     f"the file with template-mc-regions partition and list it in partitions)")
    b = dataclasses.replace(b, inferred=tuple(r for r in ROLES if r not in table))
    # [[benchmark.metric]] tables are kept as written; metrics.check reads them (benchmark.declared), before any
    # run starts (benchmark.run_and_judge, benchmark.run, template-mc check)
    assert all(isinstance(m, dict) for m in declared), "[[benchmark.metric]]: each metric is a table"
    b = dataclasses.replace(b, metrics=tuple(dict(m) for m in declared))
    assert b.seed_copies >= 1, "[benchmark] seed_copies: at least 1"
    assert b.deviation_shuffles >= 0, "[benchmark] deviation_shuffles: 0 or more"
    assert "holdout" not in b.pool and "holdout" not in b.evaluate, \
        "[benchmark]: holdout cells are never judged or used as neighbours"
    return b


ROLES = ("condition", "within_unit", "between_unit")   # the [benchmark] roles inferred when left out (infer_roles)


def infer_roles(b: Benchmark, data: Data, design: Design) -> Benchmark:
    """The roles left out of [benchmark] (b.inferred), filled from the design and the cells table:
      condition      [design] keep (without the unit)
      within_unit    the technical columns ([design] remove, fit_within, and the fold) that vary inside a unit
      between_unit   those constant inside every unit (they separate whole units)
    Without a unit or a readable cells table, the technical roles stay empty. Roles given in [benchmark] are kept."""
    if not b.inferred:
        return b
    values: dict[str, tuple[str, ...]] = {}
    if "condition" in b.inferred:
        values["condition"] = tuple(c for c in design.keep if c != b.unit)
    tech = [r for r in ("within_unit", "between_unit") if r in b.inferred]
    if tech:
        within, between = [], []
        if b.unit and data.cells is not None and data.cells.exists():
            header = pl.read_csv(data.cells, separator="\t", n_rows=0).columns
            candidates = [c for c in dict.fromkeys([*design.remove, *((design.fit_within,) if design.fit_within else ()),
                                                    design.fold])
                          if c in header and c != b.unit and c not in values.get("condition", b.condition)]
            if b.unit in header and candidates:
                t = pl.read_csv(data.cells, separator="\t", columns=[b.unit, *candidates], infer_schema=False)
                spread = t.group_by(b.unit).agg(pl.col(candidates).drop_nulls().n_unique()).select(
                    pl.col(candidates).max())
                for c in candidates:
                    (within if spread[c][0] > 1 else between).append(c)
        values |= {"within_unit": tuple(within), "between_unit": tuple(between)}
        values = {k: v for k, v in values.items() if k in b.inferred}
    return dataclasses.replace(b, **values)


def _compare(table: dict, here: Path) -> Compare:
    def path(value: Any, where: str) -> str:
        return str(read_value(value, Path, where, here))

    def method(item: Any) -> CompareMethod:
        where = f"[[compare.method]] {item.get('name', '') if isinstance(item, dict) else ''}".rstrip()

        def seed(value: Any) -> tuple[str, ...]:      # one file, or a list of them
            assert isinstance(value, (str, list)), f"{where} seed: a file or a list of files, not {value!r}"
            return tuple(path(x, f"{where} seed") for x in ([value] if isinstance(value, str) else value))

        def twins(value: Any) -> tuple[tuple[str, tuple[str, str]], ...]:
            assert isinstance(value, dict) and all(isinstance(v, list) and len(v) == 2 for v in value.values()), \
                f"{where} twins: per partition a list of two files (half 1, half 2)"
            return tuple((str(k), (path(v[0], f"{where} twins"), path(v[1], f"{where} twins")))
                         for k, v in value.items())

        def regions(value: Any) -> tuple[tuple[str, str], ...]:
            assert isinstance(value, dict), f"{where} regions: a table of region file name = embedding file"
            return tuple((str(k), path(v, f"{where} regions")) for k, v in value.items())
        return read_section(item, CompareMethod, where, here, convert={
            "embedding": lambda v: path(v, f"{where} embedding"), "seed": seed, "twins": twins,
            "regions": regions, "split_cells": lambda v: path(v, f"{where} split_cells")})

    table = dict(table)
    methods = table.pop("method", [])
    assert isinstance(methods, list), "[[compare.method]]: one table per method"
    compare = read_section(table, Compare, "[compare]", here, internal=("methods",))
    methods = tuple(method(m) for m in methods)
    for m in methods:
        check_name(m.name, "[[compare.method]] name")
    names = [m.name for m in methods]
    assert len(set(names)) == len(names), "[[compare.method]]: two methods with the same name"
    return dataclasses.replace(compare, methods=methods)


def _leiden(table: dict, here: Path) -> Leiden:
    leiden = read_section(table, Leiden, "[leiden]", here)
    assert set(leiden.weighting) <= {"umap", "jaccard"}, "[leiden] weighting: umap or jaccard"
    assert set(leiden.objective) <= {"modularity", "cpm"}, "[leiden] objective: modularity or cpm"
    assert leiden.seeds >= 1 and all(k >= 2 for k in leiden.n_neighbors), "[leiden] seeds >= 1, n_neighbors >= 2"
    assert all(r > 0 for r in leiden.resolution), "[leiden] resolution: positive numbers"
    for name in ("n_neighbors", "weighting", "resolution", "objective"):
        values = getattr(leiden, name)
        assert len(set(values)) == len(values), \
            f"[leiden] {name}: each value once ({list(values)}: two equal values would give one combination twice)"
    return leiden


SECTIONS = ("data", "design", "method", "outputs", "tree", "windows", "run", "sweep", "benchmark", "compare",
            "leiden")


def load(path: str | Path) -> Settings:
    """The settings file at path, read and checked."""
    path = Path(path).resolve()
    raw = tomllib.loads(path.read_text())
    here = path.parent
    unknown = sorted(set(raw) - set(SECTIONS))
    assert not unknown, f"{path}: unknown sections {unknown} (the sections are {', '.join(SECTIONS)})"
    for name, table in raw.items():
        assert isinstance(table, dict), f"[{name}]: a section (a table of settings), not {table!r}"
    data = _data(raw.get("data", {}), here)
    design = _design(raw.get("design", {}), here)
    method = _method(raw.get("method", {}), here)
    tree = _tree(raw["tree"], here) if "tree" in raw else None
    windows = _windows(raw.get("windows", {}), here)
    # the checks that span sections
    assert tree is None or data.region_sets is None, \
        "give the region sets as [data] region_sets or as a [tree], not both (neither: genome blocks of [data] blocks_bp)"
    assert method.bin_bp is None or method.bin_bp % windows.bp == 0, \
        "[method] bin_bp: a multiple of [windows] bp (the model's bins pool whole windows)"
    return Settings(
        path=path, data=data, design=design, method=method, run=_run(raw.get("run", {}), here),
        outputs=_outputs(raw.get("outputs", {}), here), tree=tree,
        sweep=_sweep(raw["sweep"], here, tree, design) if "sweep" in raw else None,
        benchmark=infer_roles(_benchmark(raw["benchmark"], here), data, design) if "benchmark" in raw else None,
        windows=windows, compare=_compare(raw["compare"], here) if "compare" in raw else None,
        leiden=_leiden(raw.get("leiden", {}), here))
