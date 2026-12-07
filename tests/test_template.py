"""Tests of the template step (templates.py) on small random profiles: the fit's arithmetic written out on whole
tables, the ridge solver, the cell level, and which fold each model's per-bin values come
from.

The equations themselves (the intercepts' estimating equations, the loadings, the ridge penalty and the closed-form
coefficients) are checked once, by the headway graph's own checks: spec/graphspec.py, check_model and
check_coefficients, which tests/test_graphspec.py runs.
"""
import numpy as np
import pytest

from template_mc.method import templates as T
from template_mc.util.numerics import logit, sigmoid


def _profiles(rng, bins: int, groups: int) -> list:
    """Two folds' random profiles (m, n), bins x pseudogroups: per-bin fractions plus a pseudogroup offset."""
    profiles = []
    for _ in range(2):
        n = rng.poisson(3, (bins, groups)).astype(np.uint32)
        p = rng.beta(2, 2, bins)[:, None] * np.ones(groups) + rng.normal(0, 0.1, (1, groups))
        m = rng.binomial(n, np.clip(p, 0.01, 0.99)).astype(np.uint32)
        profiles.append((m, n))
    return profiles


def _intercepts_and_centred_residuals(profile, b: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Steps 2-4 written out on one fold's whole table, from the fitted bin intercepts b: the pseudogroup intercepts
    d (refitted to convergence from b: the column score equation sum_j n q = sum_j m, then centred) and the centred
    residuals Rc (bins x pseudogroups, without sqrt(w))."""
    m, n = (x.astype(np.float64) for x in profile)
    d = np.zeros(m.shape[1])
    for _ in range(50):
        q = sigmoid(b[:, None] + d[None, :])
        d -= ((n * q).sum(0) - m.sum(0)) / (n * q * (1 - q)).sum(0)
    d -= d.mean()
    q = sigmoid(b[:, None] + d[None, :])
    R = (m + T.RESIDUAL_PSEUDO * q) / (n + T.RESIDUAL_PSEUDO) - q
    return d, R - (w[:, None] * R).sum(0) / w.sum()


def _kept_directions(result: dict) -> np.ndarray:
    """V_kept from the fit's pseudogroup scores (each kept column of V times the square root of its eigenvalue)."""
    scores = result["pseudogroup_scores"]
    return scores / np.linalg.norm(scores, axis=0)


@pytest.fixture(scope="module")
def small() -> dict:
    """1,500 bins x 12 pseudogroups, w from 1 to 5, fitted on 1 worker with up to 5 templates, all kept."""
    rng = np.random.default_rng(4)
    w = rng.integers(1, 6, 1500).astype(np.float64)
    profiles = _profiles(rng, 1500, 12)
    return {"rng": rng, "w": w, "profiles": profiles, "fit": T.fit(profiles, w, -1.0, 5)}


def test_model_fit_is_the_same_on_any_number_of_workers(small, monkeypatch) -> None:
    """The model's fit run in many chunks gives exactly the same arrays on 1 and on 3 workers, and its fold agreement
    is the cosine of the two folds' A v, computed here directly from the fitted intercepts (module docstring)."""
    monkeypatch.setattr(T, "CHUNK", 97)                   # many chunks on a small table
    monkeypatch.setattr(T, "CHUNK_ENTRIES", 97 * 12)
    profiles, w = small["profiles"], small["w"]
    one, three = (T.fit(profiles, w, 0.0, 5, workers=k) for k in (1, 3))
    assert one.keys() == three.keys() and all(np.array_equal(one[k], three[k]) for k in one)
    A = [np.sqrt(w)[:, None] * _intercepts_and_centred_residuals(profiles[f], one[f"fold{f}_intercepts"], w)[1]
         for f in (0, 1)]
    v = np.linalg.eigh(A[0].T @ A[0] + A[1].T @ A[1])[1][:, ::-1][:, :5]
    a0, a1 = A[0] @ v, A[1] @ v
    cosine = (a0 * a1).sum(0) / np.sqrt((a0 ** 2).sum(0) * (a1 ** 2).sum(0))
    assert np.allclose(one["agreement_all"], cosine, atol=1e-3)


def test_a_folds_per_bin_values_use_only_that_folds_profiles(small) -> None:
    """Cross-fitting of the per-bin values: changing fold 0's profiles leaves fold 1's bin intercepts exactly as
    they were, and fold 1's loadings are still fold 1's own centred residuals (unchanged) times the kept directions:
    fold 0 reaches them only through V, which both folds share. So a cell of fold 0, scored on fold 1's model, is
    scored on values its own calls did not enter, except through V."""
    before = small["fit"]
    other = _profiles(small["rng"], 1500, 12)
    after = T.fit([other[0], small["profiles"][1]], small["w"], -1.0, 5)
    assert np.array_equal(after["fold1_intercepts"], before["fold1_intercepts"])
    assert not np.allclose(after["fold0_intercepts"], before["fold0_intercepts"])
    _, rc1 = _intercepts_and_centred_residuals(small["profiles"][1], before["fold1_intercepts"], small["w"])
    for res in (before, after):
        assert np.allclose(res["fold1_loadings"], rc1 @ _kept_directions(res), atol=1e-5)


@pytest.mark.parametrize("groups, max_templates, expected", [(12, 5, 5), (12, 20, 6), (3, 20, 1), (2, 20, 1)])
def test_number_of_directions(groups: int, max_templates: int, expected: int) -> None:
    """K = min(max_templates, LEARN_SHARE x G rounded down (at least 1), G - 1)."""
    profiles = _profiles(np.random.default_rng(1), 300, groups)
    assert len(T.fit(profiles, np.ones(300), 0.0, max_templates)["agreement_all"]) == expected


def test_one_pseudogroup_stops_with_a_message() -> None:
    """With one pseudogroup there is nothing to learn: the fit stops with a message."""
    profiles = _profiles(np.random.default_rng(0), 50, 1)
    with pytest.raises(AssertionError, match="at least 2 pseudogroups"):
        T.fit(profiles, np.ones(50), 0.0, 5)


def test_ridge_solve_matches_stacked_least_squares() -> None:
    """The Cholesky solve gives the stacked least-squares answer (the solver before it), with every penalty positive
    and, through the fallback, with a zero penalty; a zero-call bin counts for nothing."""
    rng = np.random.default_rng(4)
    bins, k = 300, 24
    n = rng.integers(0, 4, bins).astype(np.float64)
    y, L = rng.normal(0, 0.3, bins), rng.normal(0, 0.1, (bins, k))

    def stacked(penalty):
        root = np.sqrt(n)
        X = np.vstack([L * root[:, None], np.diag(np.sqrt(penalty))])
        return np.linalg.lstsq(X, np.concatenate([y * root, np.zeros(k)]), rcond=None)[0]

    for penalty in (rng.uniform(0.01, 2, k), np.r_[0.0, rng.uniform(0.01, 2, k - 1)]):
        assert np.allclose(T.ridge_solve(L, n, y, penalty), stacked(penalty), rtol=1e-9, atol=1e-12)


def test_cell_level_finds_the_root_where_plain_newton_overshoots() -> None:
    """A sparse cell far from the intercepts: plain Newton from 0 overshot into a flat region and ended at the wrong
    bound; the safeguarded solve finds the root (checked against brentq), and the region-set version agrees."""
    from scipy.optimize import brentq
    from template_mc.method.embedding import cell_intercepts
    b = np.linspace(-4.8, -1.2, 16)
    n = np.r_[np.full(9, 2.0), np.ones(7)]
    m = np.r_[np.ones(13), np.zeros(3)]
    root = brentq(lambda c: (n * sigmoid(b + c)).sum() - m.sum(), -15, 15)
    assert T.cell_level(m, n, b) == pytest.approx(root, abs=1e-8)
    assert cell_intercepts(m[None, :], n[None, :], b)[0] == pytest.approx(root, abs=1e-8)
    assert T.cell_level(n, n, b) == pytest.approx(T.C_BOUND, abs=1e-6)        # all methylated: the bound
