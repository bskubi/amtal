"""Tests of reading the settings file (settings.py): every section goes through one reader that rejects unknown
settings and values of the wrong type, converts lists to tuples and resolves paths; then each section's own checks."""
from pathlib import Path

import pytest

import fake
from template_mc.regions import filter as region_filter
from template_mc.io.settings import load

TREE = """
[tree]
order = ["blocks"]
min_cgs = 200
[tree.sources.blocks]
drop_unlabeled = true
file = "blocks.bed"
"""


@pytest.fixture
def settings(tmp_path) -> Path:
    """The fake atlas's settings file (no cells are read here)."""
    return fake.make(tmp_path, n_cells=8)


def changed(path: Path, old: str, new: str) -> Path:
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new))
    return path


def test_reads_types_lists_and_paths(settings) -> None:
    s = load(settings)
    assert s.design.keep == ("TimePoint",) and isinstance(s.design.keep, tuple)
    assert s.data.reference == settings.parent / "cpgs.npz" and s.run.store == settings.parent / "store"
    assert s.windows.bp == 200 and s.fractions.train == 1.0


@pytest.mark.parametrize("old, new, message", [
    ('keep = ["TimePoint"]', 'keep = "TimePoint"', r"\[design\] keep: a list"),
    ('workers = 2', 'workers = 2.5', r"\[run\] workers: an integer"),
    ('reference = "cpgs.npz"', 'reference = "cpgs.npz"\nchromosomes = "chr1"', r"\[data\] chromosomes: a list"),
    ('reference = "cpgs.npz"', 'reference = "cpgs.npz"\nchromosomes = []', r"\[data\] chromosomes: a list of one"),
    ('[outputs]\n', '[outputs]\numap = "yes"\n', r"\[outputs\] umap: true or false"),
    ('[method]\n', '[method]\nclusters = 10\n', r"\[method\] clusters: .* now set in \[outputs\]"),
    ('remove = ["plate"]', 'remove = ["plate", "TimePoint"]', r"\['TimePoint'\] both kept and removed"),
    ('remove = ["plate"]', 'remove = ["plate", "Prep"]', "fit_within 'Prep' is also kept or removed"),
    ('[run]\n', '[run]\nchromosomes = "all"\n', r"\[run\]: unknown settings \['chromosomes'\]"),
    ('[run]\n', '[windows]\nkind = "grid"\n[run]\n', r"\[windows\]: unknown settings \['kind'\]"),
    ('[run]\n', '[windows]\nbp = -5\n[run]\n', r"\[windows\] bp: a positive number"),
    ('[run]\n', '[runs]\nname = "x"\n[run]\n', r"unknown sections \['runs'\]"),
    ('[run]\n', '[tree]\norder = ["b"]\nmin_cgs = 10\n[tree.sources.b]\nfile = "windows.bed"\n[run]\n',
     "not both"),
    ('[run]\n', '[benchmark]\npartitions = "halves.bed"\n[run]\n', r"\[benchmark\] partitions: a list"),
    ('[run]\n', '[benchmark]\ncondition = "TimePoint"\n[run]\n', r"\[benchmark\] condition: a list"),
    ('[run]\n', '[sweep.slow]\npseudogroups = [200.7]\n[run]\n', r"\[sweep.slow\] pseudogroups: an integer"),
    ('[run]\n', '[leiden]\nn_neighbors = 15\n[run]\n', r"\[leiden\] n_neighbors: a list"),
    # values the types allow but the method cannot use
    ('[method]\n', '[method]\nbin_bp = 0\n', r"\[method\] bin_bp: a positive number"),
    ('[method]\n', '[method]\nbin_bp = -200\n', r"\[method\] bin_bp: a positive number"),
    ('[run]\n', '[leiden]\nresolution = [1, 1.0]\n[run]\n', r"\[leiden\] resolution: each value once"),
    ('[run]\n', '[leiden]\nn_neighbors = [15, 15]\n[run]\n', r"\[leiden\] n_neighbors: each value once"),
    ('[run]\n', '[leiden]\nresolution = [0.0, 1.0]\n[run]\n', r"\[leiden\] resolution: positive"),
    # names that become folder names
    ('[run]\n', '[run]\nname = ""\n', r"\[run\] name: '' cannot name a folder"),
    ('[run]\n', '[run]\nname = "a/b"\n', r"\[run\] name: 'a/b' cannot name a folder"),
    ('[run]\n', '[run]\nname = ".."\n', r"\[run\] name: '..' cannot name a folder"),
    ('[run]\n', '[sweep]\n[[sweep.slow.designs]]\nname = "plate/prep"\n[run]\n',
     r"\[\[sweep.slow.designs\]\] name: 'plate/prep' cannot name a folder"),
    ('[run]\n', '[compare]\n[[compare.method]]\nname = ""\nembedding = "x.tsv"\n[run]\n',
     r"\[\[compare.method\]\] name: '' cannot name a folder"),
    # a section, or a table inside one, given as a plain value
    ('[data]\n', 'sweep = 3\n[data]\n', r"\[sweep\]: a section \(a table of settings\), not 3"),
    ('[data]\n', 'benchmark = 3\n[data]\n', r"\[benchmark\]: a section"),
    ('[data]\n', 'compare = 3\n[data]\n', r"\[compare\]: a section"),
    ('[run]\n', '[sweep]\nslow = 3\n[run]\n', r"\[sweep.slow\]: a table of settings, not 3"),
    ('[run]\n', '[compare]\n[[compare.method]]\nname = "m"\nembedding = "x.tsv"\nseed = 3\n[run]\n',
     r"seed: a file or a list of files, not 3"),
    ('[run]\n', '[benchmark]\ncategories = {labels = 3}\n[run]\n', r"\[benchmark\] categories labels: text"),
])
def test_wrong_settings_stop(settings, old, new, message) -> None:
    with pytest.raises(AssertionError, match=message):
        load(changed(settings, old, new))


@pytest.mark.parametrize("old, new, message", [
    ("min_cgs = 200", "min_cg = 200", r"\[tree\]: unknown settings \['min_cg'\]"),
    ("min_cgs = 200\n", "", r"\[tree\]: min_cgs required"),
    ("drop_unlabeled = true", "drop_unlabled = true", r"\[tree.sources.blocks\]: unknown settings \['drop_unlabled'\]"),
    ("drop_unlabeled = true", "strict = true", r"\[tree.sources.blocks\] strict: now named drop_unlabeled"),
    ('file = "blocks.bed"', 'fil = "blocks.bed"', r"\[tree.sources.blocks\]: unknown settings \['fil'\]"),
    ('file = "blocks.bed"', 'partitions = [{file = "blocks.bed", name = "b"}]',
     r'a source now reads one labelled BED file .* template-mc-regions combine .*write file = "blocks.bed"'),
    ('order = ["blocks"]', 'order = ["block"]', r"no source \['block'\]"),
])
def test_tree_settings_are_checked(settings, old, new, message) -> None:
    (settings.parent / "blocks.bed").write_text("chr1\t0\t1000\tA\n")
    changed(settings, 'region_sets = "windows.bed"\n', "")
    settings.write_text(settings.read_text() + TREE)
    s = load(settings)
    assert s.tree is not None, "the settings have a [tree]"
    assert s.tree.sources["blocks"].drop_unlabeled and s.tree.sources["blocks"].file.name == "blocks.bed"
    with pytest.raises(AssertionError, match=message):
        load(changed(settings, old, new))


def test_empty_text_unsets_an_optional_setting(settings) -> None:
    """An empty text leaves an optional setting (default none) unset, for text settings as for paths."""
    s = load(changed(settings, "fit_within = \"Prep\"", "fit_within = \"\""))
    assert s.design.fit_within is None
    s = load(changed(settings, "[data]\n", "[data]\ngenome = \"\"\n"))
    assert s.data.genome is None


def test_tree_source_names_are_folder_names(settings) -> None:
    (settings.parent / "blocks.bed").write_text("chr1\t0\t1000\tA\n")
    changed(settings, 'region_sets = "windows.bed"\n', "")
    settings.write_text(settings.read_text() + TREE.replace('order = ["blocks"]', 'order = ["a/b"]')
                        .replace("[tree.sources.blocks]", '[tree.sources."a/b"]'))
    with pytest.raises(AssertionError, match=r"\[tree.sources.a/b\]: 'a/b' cannot name a folder"):
        load(settings)


def test_builder_settings_reject_path(tmp_path) -> None:
    """A builder's settings file cannot set `path` (the settings file itself), nor unknown settings."""
    (tmp_path / "in.bed").write_text("chr1\t0\t100\tP1\n")
    path = tmp_path / "filter.toml"
    path.write_text('bed = "in.bed"\nout = "out"\nlabels = ["P1"]\npath = "x"\n')
    with pytest.raises(AssertionError, match=r"unknown settings \['path'\]"):
        region_filter.load(path)
    path.write_text('bed = "in.bed"\nout = "out"\nlabels = "P1"\n')
    with pytest.raises(AssertionError, match="labels: a list"):
        region_filter.load(path)
    path.write_text('bed = "in.bed"\nout = "out"\nlabels = ["P1"]\nreference = ""\nchromosomes = []\n')
    s = region_filter.load(path)
    assert s.reference is None and s.chromosomes is None and s.path == path


README = Path(__file__).resolve().parents[1] / "README.md"


def readme_part(start: str, end: str = r"^#") -> str:
    """The README's text from the line matching start (a regex) up to the next line matching end."""
    import re
    m = re.search(rf"^{start}[^\n]*\n(.*?)(?={end})", README.read_text(), re.S | re.M)
    assert m, f"README.md: no part starting {start!r}"
    return m.group(1)


def table_rows(text: str) -> dict[str, str]:
    """{setting: its default as written} from a settings table: rows | `name` | default | meaning |, or rows naming
    several settings (| `dense`, `dense_bp` | 3, 100 | ...), whose defaults are listed in the same order or given once
    for all."""
    import re
    rows = {}
    for line in text.splitlines():
        m = re.match(r"\| ((?:`\w+`(?:, )?)+) \| ([^|]*) \|", line)
        if m:
            names = re.findall(r"`(\w+)`", m.group(1))
            defaults = [d.strip() for d in m.group(2).split(",")]
            rows |= dict(zip(names, defaults if len(defaults) == len(names) else [m.group(2).strip()] * len(names)))
    return rows


def written_default(f) -> str:
    """A dataclass field's default as the README's tables write it."""
    import dataclasses
    if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
        return "(required)"
    v = f.default if f.default is not dataclasses.MISSING else f.default_factory()
    if v is None or v == ():
        return "none"
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, str):
        return f"`{v}`"
    return str(v)


# defaults the tables describe in words instead
DESCRIBED = {("data", "cells"): "(required by every command but `tree`)",
             ("data", "chromosomes"): "every chromosome named `chr<number>` or `<number>`, in numeric order",
             ("data", "chrom_sizes"): "the reference's sizes", ("design", "fit_on"): "all train cells",
             ("run", "store"): "`store`", ("run", "runs"): "`runs`",
             ("benchmark", "covariates"): "`calls`, `level`", ("benchmark", "evaluate"): "`test`",
             ("benchmark", "pool"): "`train`, `test`"}


def test_readme_lists_every_setting() -> None:
    """README.md's settings tables have one row for every field of [data], [design], [method], [tree], [windows],
    [run] and [benchmark], with the dataclass's default (each table read up to the next heading, by its rows only);
    the [leiden] defaults block equals the Leiden dataclass; the [sweep] and [compare] examples name every setting
    of theirs."""
    import dataclasses
    import re
    import tomllib
    from template_mc.io import settings as S
    for name, cls, internal in (("data", S.Data, ()), ("design", S.Design, ()), ("method", S.Method, ()),
                                ("tree", S.Tree, ("sources",)), ("windows", S.Windows, ()), ("run", S.Run, ()),
                                ("benchmark", S.Benchmark, ("metrics", "inferred"))):
        rows = table_rows(readme_part(rf"### `\[{name}\]`"))
        fields = [f for f in dataclasses.fields(cls) if f.name not in internal]
        assert sorted(rows) == sorted(f.name for f in fields), f"README.md [{name}]: rows {sorted(rows)}"
        for f in fields:
            want = DESCRIBED.get((name, f.name), written_default(f))
            assert rows[f.name] == want, f"README.md [{name}] {f.name}: default {rows[f.name]!r}, the code's {want!r}"
    text = README.read_text()
    block = re.search(r"```toml\n(\[leiden\].*?)```", text, re.S)
    assert block, "README.md: no [leiden] defaults block"
    leiden = tomllib.loads(block.group(1))["leiden"]
    assert {k: tuple(v) if isinstance(v, list) else v for k, v in leiden.items()} == dataclasses.asdict(S.Leiden()), \
        "README.md: the [leiden] defaults block differs from settings.Leiden"
    block = re.search(r"```toml\n(\[sweep\].*?)```", text, re.S)
    assert block, "README.md: no [sweep] defaults block"
    sweep = block.group(1)
    for cls, internal in ((S.Sweep, ("trees", "designs", "slow", "fast")), (S.SweepTrees, ()),
                          (S.SweepDesign, ())):
        missing = [f.name for f in dataclasses.fields(cls) if f.name not in internal
                   and not re.search(rf"^{f.name} =|\b{f.name}\b", sweep, re.M)]
        assert not missing, f"README.md: the [sweep] example does not name {missing}"
    compare = readme_part("## Comparing embedding methods", "^## Leiden")
    missing = [f.name for cls in (S.Compare, S.CompareMethod) for f in dataclasses.fields(cls)
               if f.name != "methods" and not re.search(rf"^{f.name} = ", compare, re.M)]
    assert not missing, f"README.md: the [compare] example does not set {missing}"
