"""The headway spec (template_mc.spec.graphspec) against the code: every code reference resolves, the graph is well formed
and every equation check passes, for the default settings and for loaded settings (with and without a feature tree);
and the spec builds to a page. No warnings are expected (headway check reports 0)."""
import fake
import headway

from template_mc.spec import graphspec

from template_mc.io import settings
TREE = """
[tree]
order = ["lineage", "blocks"]
min_cgs = 200
[tree.sources.lineage]
drop_unlabeled = true
file = "lineage.bed"
[tree.sources.blocks]
file = "blocks.bed"
"""


def assert_clean(G: headway.Headway) -> None:
    report = headway.check(G)
    assert report.ok, report.text()
    assert not report.warnings, report.text()


def test_default_spec() -> None:
    assert_clean(graphspec.G)
    assert graphspec.G.symbols["pseudogroups"].value == 300


def test_spec_of_settings(tmp_path) -> None:
    """The fake atlas's settings (region-set table, a design with fit_within and fit_on), then the same with a tree."""
    path = fake.make(tmp_path, n_cells=48)
    s = settings.load(path)
    G = graphspec.spec(s)
    assert_clean(G)
    assert G.symbols["pseudogroups"].value == 12 and G.symbols["remove"].value == "plate"
    for name in ("lineage", "blocks"):
        (tmp_path / f"{name}.bed").write_text(f"chr1\t0\t10000\t{name}\n")
    tree_path = tmp_path / "tree.toml"
    tree_path.write_text(path.read_text().replace('region_sets = "windows.bed"\n', "") + TREE)
    G = graphspec.spec(settings.load(tree_path))
    assert_clean(G)
    assert G.symbols["order"].value == "lineage, blocks" and G.symbols["min_cgs"].value == 200


def test_build(tmp_path) -> None:
    out = tmp_path / "template_mc.html"
    headway.build(graphspec.G, str(out), strict=True, keys={"pseudogroups": 300})
    assert out.stat().st_size > 0
