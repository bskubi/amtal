"""A tour of the template step's model (method/templates.py, stage model): how templates are learned from the two
folds' pseudogroup profiles, and why a pattern seen in only one fold is not kept. Start it with TestLens's "Start
tour"; under plain pytest it checks that every step still happens (it is skipped if the testlens_tour package is not
installed)."""
import numpy as np
import pytest

from template_mc.method import templates

tour_package = pytest.importorskip("testlens_tour")
chart = tour_package.chart

FLOW = """
flowchart LR
  profiles[two folds' profiles] --> start[1. starting values] --> intercepts[2. intercepts b and d]
  intercepts --> residuals[3-4. centred residuals] --> gram[5. A'A over both folds] --> directions[5. directions]
  directions --> agreement[5. fold agreement] --> kept[5. kept: the templates] --> loadings[6. loadings per fold]
"""

BINS, GROUPS, CALLS = 60, 6, 1000


def made_up_profiles(seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """Two folds' profiles (bins x pseudogroups: methylated calls m and calls n), 1000 calls per entry.

    Every pseudogroup has the same usual level in each bin (0.8, 0.8, 0.2, 0.5, 0.8, 0.3, repeated), except:
      shared by both folds  pseudogroups 0, 1 and 2 are 0.3 lower in bins 0-19 (say, one lineage losing methylation)
                            pseudogroup 3 is 0.25 higher in bins 20-29
      fold 0 only           pseudogroup 4 is 0.2 lower in bins 40-49 (a pattern of the cells of one fold: noise,
                            as far as the method is concerned)
    """
    rng = np.random.default_rng(seed)
    usual = np.tile([0.8, 0.8, 0.2, 0.5, 0.8, 0.3], BINS // 6)
    out = []
    for fold in (0, 1):
        p = np.repeat(usual[:, None], GROUPS, 1)
        p[0:20, 0:3] -= 0.3
        p[20:30, 3] += 0.25
        if fold == 0:
            p[40:50, 4] -= 0.2
        n = np.full((BINS, GROUPS), CALLS)
        out.append((rng.binomial(n, np.clip(p, 0.02, 0.98)), n))
    return out


def draw_loadings(v):
    """Each kept template's loadings along the bins, in both folds (matplotlib, for plot=)."""
    import matplotlib.pyplot as plt
    out = v.returned
    k = out["fold0_loadings"].shape[1]
    fig, axes = plt.subplots(k, 1, figsize=(6, 1.6 * k), sharex=True, squeeze=False)
    for t, ax in enumerate(axes[:, 0]):
        for f, style in ((0, "-"), (1, "--")):
            ax.plot(out[f"fold{f}_loadings"][:, t], style, label=f"fold {f}")
        ax.axhline(0, color="grey", lw=0.5)
        ax.set_ylabel(f"template {t}")
    axes[0, 0].legend(fontsize=7)
    axes[-1, 0].set_xlabel("bin")
    fig.tight_layout()
    return fig


@pytest.mark.example
def test_tour_of_the_template_model(tour):
    profiles = made_up_profiles()

    tour.intro("The template step learns templates: patterns of methylation over the bins that tell pseudogroups "
               "apart. Its input is two profiles, one per fold: each pseudogroup's methylated calls and calls in each "
               "bin, summed over that fold's train cells. Here 6 pseudogroups and 60 bins are made up. Two patterns "
               "are in both folds: pseudogroups 0-2 are less methylated in bins 0-19, and pseudogroup 3 is more "
               "methylated in bins 20-29. A third pattern is in fold 0 only: pseudogroup 4 is less methylated in "
               "bins 40-49.")
    tour.diagram("flow", FLOW)
    tour.when(templates.fit, sets="K", at="flow:profiles", show=["groups", "K", "max_templates"],
              say="fit learns at most K = {K} directions: the smallest of max_templates ({max_templates}), half the "
                  "pseudogroups ({groups} / 2) and one less than the pseudogroups ({groups} - 1).")
    tour.when(templates.fit_intercepts, sets="b", at="flow:start", show=["p0"],
              chart=chart.bars(y="b", title="fold 0: each bin's starting intercept b_j (logit scale)"),
              say="Steps 1 and 2 run on each fold's profile alone, starting with fold 0. The fold's overall fraction "
                  "is p0 = {p0:.3f}. Each bin's starting intercept b_j is the logit of its pooled fraction over the "
                  "pseudogroups, shrunk toward p0 by 20 pseudocounts. The bins repeat the usual levels 0.8, 0.8, 0.2, "
                  "0.5, 0.8, 0.3; bins 0-19 sit lower because pseudogroups 0-2 are less methylated there.")
    tour.record(templates.fit_intercepts, "d", at="flow:intercepts",
                chart=chart.bars(y="d", title="each pseudogroup's intercept d_g, every time it changes"),
                say="Step 2 fits a bin intercept b_j and a pseudogroup intercept d_g together, so that the fitted "
                    "fraction is q_jg = sigma(b_j + d_g). It alternates Newton steps on d and on b (press Play to "
                    "watch d settle). d_g is the pseudogroup's overall level: pseudogroups 0-2 end lowest, since "
                    "they lose methylation in a third of the bins, and pseudogroup 3 highest. A difference that b and d "
                    "explain is not a pattern: a pseudogroup more methylated everywhere has only a larger d_g.")
    tour.when(templates.fit, sets="centre", at="flow:residuals", show=["centre"],
              say="Step 3: a residual R_jg is the pseudogroup's fraction in the bin (shrunk toward q_jg by 5 "
                  "pseudocounts) minus q_jg, the fraction that b and d predict. Step 4 subtracts each pseudogroup's "
                  "mean residual over the bins (centre). Here those means are all about 0 (around {centre[0]:.0e}): "
                  "d_g has already taken out each pseudogroup's overall level. The patterns live in the centred "
                  "residuals that remain.")
    # (the step is on s2, the line after gram's: gram's statement spans two lines, and a step on it would fire on
    # the second, before gram is stored)
    tour.when(templates.fit, sets="s2", at="flow:gram", chart=chart.heatmap(z="gram"),
              say="Step 5 starts from both folds at once: A'A summed over the two folds, a pseudogroups x "
                  "pseudogroups table (A is a fold's centred residuals, bins x pseudogroups). An entry is large when "
                  "two pseudogroups' residuals rise and fall together over the bins. Pseudogroups 0-2 go together "
                  "(positive entries among them) and against the others (negative entries).")
    tour.when(templates.fit, sets="vk", at="flow:directions", show=["vk"],
              chart=chart.bars(y="s2", title="eigenvalues of A'A, largest first"),
              say="Its eigenvectors are the directions: each one a weighting of the pseudogroups (the columns of vk "
                  "are the first K = {K}). The first separates pseudogroups 0-2 from the rest (eigenvalue "
                  "{s2[0]:.2f}), the second picks out pseudogroup 3 ({s2[1]:.2f}), and the third mostly sets "
                  "pseudogroup 4 against pseudogroup 5 ({s2[2]:.2f}): it carries fold 0's own pattern. The last eigenvalue is about 0: the b_j leave each bin's residuals summing to "
                  "about 0 over the pseudogroups.")
    tour.when(templates.fit, sets="agreement", at="flow:agreement",
              chart=chart.bars(y="agreement", rule="agreement_min",
                               title="fold agreement of each direction; dashed: agreement_min"),
              say="Each direction's fold agreement is the cosine, over the bins, between fold 0's residuals and fold "
                  "1's residuals along it (A_0 v and A_1 v). The two shared patterns agree ({agreement[0]:.2f} and "
                  "{agreement[1]:.2f}). The third, made of fold 0's pattern only, has nothing to agree with in fold 1 "
                  "({agreement[2]:.2f}).")
    tour.when(templates.fit, sets="kept", at="flow:kept", show=["kept", "agreement_min"],
              say="A direction is kept, and becomes a template, if its agreement is at least agreement_min = "
                  "{agreement_min} (and the best one always is). Fold 0's own pattern is dropped: it would not show "
                  "up in new cells.")
    tour.when(templates.fit, returns=True, at="flow:loadings", plot=draw_loadings,
              say="Step 6, per fold again: the loadings, each fold's centred residuals times the kept directions (bins "
                  "x templates). Template 0 stands out in bins 0-19 and template 1 in bins 20-29, much the same in "
                  "both folds. (A template's sign is arbitrary: template 0 is positive in bins 0-19 because "
                  "pseudogroups 0-2, which lose methylation there, have negative weights in its direction.) Fold 0's "
                  "loadings (solid) also carry a trace of fold 0's own pattern in bins 40-49, which fold 1's lack: "
                  "that is why each cell is later scored on the loadings of the fold it is not in "
                  "(test_tour_scoring.py).")

    out = templates.fit(profiles, np.ones(BINS), agreement_min=0.15, max_templates=400)
    assert out["kept"].tolist() == [True, True, False]
    assert out["agreement_all"][0] > 0.9 and out["agreement_all"][1] > 0.8 and out["agreement_all"][2] < 0.15
    scores = out["pseudogroup_scores"]                    # pseudogroups 0-2 on one side of template 0, the rest on
    assert len({np.sign(x) for x in scores[0:3, 0]}) == 1 and np.sign(scores[0, 0]) != np.sign(scores[3, 0])

    def trace(f: int) -> float:
        """How far fold f's template 0 loadings in bins 40-49 sit from those in bins 30-39 and 50-59."""
        L = out[f"fold{f}_loadings"][:, 0]
        return abs(float(L[40:50].mean() - np.r_[L[30:40], L[50:60]].mean()))
    assert trace(0) > 0.08 > 0.04 > trace(1)                 # fold 0's own pattern shows in its loadings only
