"""A tour of the adaptive windows (method/windows.py, stage breaks): how breaks are found where methylation changes
sharply, and how the tiling restarts at them. Start it with TestLens's "Start tour"; under plain pytest it checks that
every step still happens (it is skipped if the testlens_tour package is not installed)."""
import numpy as np
import pytest

from template_mc.method import windows

tour_package = pytest.importorskip("testlens_tour")
chart = tour_package.chart

FLOW = """
flowchart LR
  levels[pooled level of each CG] --> runs[a run of CGs each side of every gap] --> scores[each gap's score]
  scores --> candidates[gaps scoring at least delta] --> breaks[the strongest, not too close: breaks]
  breaks --> segments[segments between breaks] --> windows[tiles from each segment's start: windows]
"""


def draw_tiles(v):
    """Plain tiles from position 0 against the adaptive windows, with the breaks (matplotlib, for plot=)."""
    import matplotlib.pyplot as plt
    pos, win, bp = np.asarray(v.pos), np.asarray(v.returned), v.bp
    fig, ax = plt.subplots(figsize=(6, 1.8))
    for row, (label, ids) in enumerate([("plain tiles", pos // bp), ("adaptive windows", win)]):
        ax.scatter(pos, np.full(len(pos), row), c=ids % 2, cmap="coolwarm", s=28, vmin=0, vmax=1)
    for b in v.breaks:
        ax.axvline(float(pos[b] + pos[b + 1]) / 2, color="k", ls="--", lw=1)
    ax.set_yticks([0, 1], ["plain tiles", "adaptive windows"])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel("position (bp); colour alternates by window; dashed: breaks")
    return fig


@pytest.mark.example
def test_tour_of_adaptive_windows(tour):
    # one chromosome: 30 CGs 10 bp apart with 50 pooled calls each; 10 highly methylated (45 of 50), then 10 barely
    # (5 of 50), then 10 in between (25 of 50)
    pos = np.arange(30) * 10
    n = np.full(30, 50)
    m = np.r_[np.full(10, 45), np.full(10, 5), np.full(10, 25)]

    tour.intro("The calls cache counts each cell's calls in windows: 200 bp tiles by default. A plain tile can straddle "
               "a place where methylation changes sharply, mixing CGs from both sides. Adaptive windows avoid that: "
               "they find such places (breaks) and restart the tiling at each one. Here one chromosome of 30 CGs has "
               "pooled levels of 0.9, then 0.1, then 0.5.")
    tour.diagram("flow", FLOW)
    tour.when(windows.find_breaks, starts=True, at="flow:levels", show=["delta", "dense", "dense_bp", "min_calls"],
              chart=chart.points(x="list(cgs.values())[0]", y="m / n", title="pooled level of each CG"),
              say="find_breaks goes through the chromosomes one at a time. A gap between two neighbouring CGs becomes a "
                  "break if the levels on its two sides differ by at least delta = {delta}.")
    tour.when(windows.break_scores, sets="ok", at="flow:runs", show=["left_cgs", "right_cgs"],
              chart=chart.vega({"transform": [{"fold": ["left run", "right run"], "as": ["run", "level"]}],
                                "mark": {"type": "line", "point": True, "interpolate": "step-after"},
                                "encoding": {"x": {"field": "gap", "type": "quantitative"},
                                             "y": {"field": "level", "type": "quantitative"},
                                             "color": {"field": "run", "type": "nominal"}}},
                               gap="range(len(left))", **{"left run": "left", "right run": "right"}),
              say="For each gap, the left run is the CGs within {dense_bp} bp before it, and the right run the CGs "
                  "within {dense_bp} bp after it. A gap is scored only if both runs have at least {dense} CGs and "
                  "{min_calls} calls. Near the start of the chromosome, the left run is too short.")
    tour.when(windows.find_breaks, sets="score", at="flow:scores", chart=chart.bars(y="score", rule="delta"),
              say="A gap's score is the difference between the levels of its two runs. Gap 9, between the 0.9 CGs and "
                  "the 0.1 CGs, scores {score[9]:.2f}. Its neighbours score {score[8]:.2f}, because their runs mix "
                  "CGs from both sides. The dashed line is delta.")
    tour.when(windows.pick_breaks, sets="candidates", at="flow:candidates", show=["candidates"],
              say="These gaps score at least delta = {delta}: {candidates}. Gaps 8 and 10 pass only because they "
                  "are next to gap 9.")
    tour.record(windows.pick_breaks, "taken", at="flow:breaks",
                chart=chart.points(x="mid", y="score[candidates]", marks="taken", rule="delta",
                                   title="candidates by score; red: taken so far"),
                say="pick_breaks takes the strongest gap first and skips any within {dense_bp} bp of one already "
                    "taken (press Play). So the breaks are gaps {returned}: one at each change.")
    tour.when(windows.adaptive_windows, sets="segment", nth=2, at="flow:segments",
              chart=chart.track(x="pos", color="segment", marks="(pos[breaks] + pos[breaks + 1]) / 2"),
              say="Each CG gets the number of its segment: a new segment starts after each break.")
    tour.when(windows.adaptive_windows, returns=True, at="flow:windows", plot=draw_tiles,
              say="Within each segment, {bp} bp tiles start again from the segment's first CG, so no window crosses "
                  "a break. Plain {bp} bp tiles from position 0 put CGs 6 to 11 in one window, across the break "
                  "between CGs 9 and 10.")

    out = windows.find_breaks({"chr1": pos}, m, n, delta=0.3, dense=3, dense_bp=30, min_calls=30)
    breaks, left, right = out["chr1"]
    assert breaks.tolist() == [9, 19] and left.tolist() == [0.9, 0.1] and right.tolist() == [0.1, 0.5]
    win = windows.adaptive_windows(pos, breaks, 60)
    assert win.tolist() == [0] * 6 + [1] * 4 + [2] * 6 + [3] * 4 + [4] * 6 + [5] * 4
