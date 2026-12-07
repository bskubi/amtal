"""The template step: templates learned from the pseudogroups' profiles, and every cell's coefficients on them.

Symbols
  j          a bin, the model's unit: a window of the calls cache, or a tile of [method] bin_bp (cache.Calls)
  w_j        the number of reference CGs in bin j. Every bin holds at least one (a window is made of CGs, and a tile
             of whole windows), so w_j >= 1
  g          a pseudogroup: a k-means cluster of cells in the region-set embedding (stage pseudogroups); G of them
  f          a fold, 0 or 1 (the cells table's fold column)
  m_jg, n_jg pseudogroup g's methylated calls and calls in bin j, summed over its train cells of fold f: its profile
             (one bins x pseudogroups table of each per fold)
  sigma(x)   the logistic function 1 / (1 + exp(-x)); logit is its inverse

The model, per fold f (steps 1-4 use only fold f's profiles):
  1. starting values  each bin's pooled fraction over the pseudogroups, shrunk toward the fold's overall fraction p0
                      by K_B (BASELINE_PSEUDO) pseudocounts: (sum_g m_jg + K_B p0) / (sum_g n_jg + K_B). Its logit is
                      where b_j starts
  2. intercepts       the bin intercepts b_j and pseudogroup intercepts d_g, with q_jg = sigma(b_j + d_g), maximise
                      the binomial log likelihood of the m_jg plus a normal prior on each b_j: mean logit(p0),
                      variance 4 / K_B. That prior stands for K_B pseudocounts at p0 with the binomial curvature taken
                      at q = 0.5 (K_B x 0.5 x 0.5 = K_B / 4); being quadratic, it keeps each Newton step simple. d is
                      centred (mean 0 over the pseudogroups). Fitted by INTERCEPT_ROUNDS rounds of alternating Newton
                      steps: NEWTON_STEPS on d with b fixed, then NEWTON_STEPS on b with d fixed. A pseudogroup that is
                      only more methylated everywhere is absorbed by its d_g and leaves no residuals
  3. residuals        R_jg = (m_jg + K_R q_jg) / (n_jg + K_R) - q_jg, K_R = RESIDUAL_PSEUDO: the pseudogroup's fraction
                      in the bin, shrunk toward its fitted value q_jg by K_R pseudocounts, minus that fitted value
  4. centring         the centred residuals Rc_jg = R_jg - sum_j' w_j' R_j'g / sum_j' w_j': each pseudogroup's
                      w-weighted mean residual over the bins subtracted from its residuals. A_f = diag(sqrt(w)) Rc
                      (bins x pseudogroups, fold f's Rc), so that each reference CG counts once
Over both folds:
  5. directions       V, the eigenvectors of A_0'A_0 + A_1'A_1 (pseudogroups x pseudogroups), largest eigenvalue
                      first: each direction (column v_k of V) is a weighting of the pseudogroups. K directions are
                      learned, K the smallest of [method] max_templates, LEARN_SHARE x G (rounded down, at least 1)
                      and G - 1. The
                      cap G - 1: the bin intercepts b_j leave each bin's residuals summing to about 0 over the
                      pseudogroups, so the last direction holds little. Direction k's fold agreement rho_k is the
                      cosine, over the bins, between A_0 v_k and A_1 v_k. Kept: the directions with rho_k >= [method]
                      agreement_min, and always the one with the highest rho_k. A kept direction is a template
Per fold again:
  6. loadings         L_f = Rc V_kept, with fold f's centred residuals Rc of step 4 (without sqrt(w)): bins x
                      templates, on the fraction scale
Fold f's model (Model) is its loadings L_f, its bin intercepts b_j (stored as fold<f>_intercepts.npy) and the ridge
penalty. Pseudogroup scores: the kept columns of V, each times the square root of its eigenvalue.

Cell coefficients. Cell i, with m_j methylated calls of n_j in each bin j it covers, is scored on a model:
  level         c_i solves sum_j n_j sigma(b_j + c_i) = sum_j m_j (safeguarded Newton from 0, within +-C_BOUND): the cell's
                overall methylation relative to the model's bin intercepts, on the logit scale. This is the level
                in cells.tsv; it differs from the region-set level h_i of embedding.py, fitted against the region-set
                intercepts
  coefficients  z_i minimises sum_j n_j (y_j - sum_k z_ik L_jk)^2 + sum_k P_k z_ik^2, with
                y_j = m_j / n_j - sigma(b_j + c_i): a weighted ridge regression, without intercept, of the cell's
                departures from its level-shifted intercepts on the loadings. P_k = ridge x s_k^2, s_k the sd of
                template k's loadings over all bins, so the penalty has the same size relative to each template's
                own scale
A cell without calls gets no coefficients.

Cross-fitting. Every cell (train, test or holdout) is scored on the model of the fold it is not in: the loadings L and
intercepts b_j of the other fold, whose steps 1-4 and 6 saw only the other fold's profiles. Not everything is cross-
fitted: the directions V and which of them are kept (step 5) come from both folds, and the pseudogroups were
clustered on all train cells, so a train cell's own calls enter its model through V, the kept set and the pseudogroup
it belongs to. Only the per-bin values (b_j and the loadings' values) are fitted without it.
"""
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.linalg
from numpy.typing import NDArray

from template_mc.util import workers as W
from template_mc.util.numerics import logit, sigmoid

BASELINE_PSEUDO = 20.0          # K_B: pseudocounts of the starting values and of the prior on b_j
RESIDUAL_PSEUDO = 5.0           # K_R: pseudocounts shrinking each residual toward 0
LEARN_SHARE = 0.5               # at most this share of the pseudogroups' number of directions is learned
C_BOUND = 15.0                  # a cell's level is kept within +-C_BOUND (logit scale)
INTERCEPT_ROUNDS = 6            # step 2: rounds of alternating Newton steps
NEWTON_STEPS = 3                # step 2: Newton steps on d, then on b, in each round
CHUNK = 200_000                 # the most bins in one chunk of a pass over the bins
CHUNK_ENTRIES = 2_000_000       # the most entries (bins x columns) in one chunk: each worker's temporaries stay small

type Profile = tuple[NDArray, NDArray]          # (m, n), rows (bins) x columns (pseudogroups)


def chunks(n_rows: int, n_columns: int) -> list[slice]:
    """Slices of rows: CHUNK rows, or fewer so that a chunk holds at most CHUNK_ENTRIES entries (each worker then
    holds about 100 MB of float64 temporaries, whatever the number of columns)."""
    rows = max(1, min(CHUNK, CHUNK_ENTRIES // max(n_columns, 1)))
    return [slice(a, min(a + rows, n_rows)) for a in range(0, n_rows, rows)]


# ---- the per-chunk parts of each pass over the rows, run in worker processes (workers.py) ----------------------------
# The workers' state holds "tables": a list of (m, n) tables, rows x columns (the two folds' profiles, bins x
# pseudogroups; or region sets x train cells, embedding.py). t picks the table, c is a slice of rows. Each pass sums
# independent per-chunk parts in chunk order, so the result does not depend on the number of workers.
def _table(t: int) -> Profile:
    return W.STATE["tables"][t]


def _row_sums(t: int, c: slice) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Each row's methylated calls and calls summed over the columns."""
    m, n = _table(t)
    return m[c].sum(1, dtype=np.float64), n[c].sum(1, dtype=np.float64)


def _column_sums(t: int, c: slice) -> NDArray[np.float64]:
    """The chunk's methylated calls summed per column."""
    return _table(t)[0][c].sum(0, dtype=np.float64)


def _d_terms(t: int, c: slice, b_c: NDArray[np.float64], d: NDArray[np.float64]) -> tuple[NDArray, NDArray]:
    """The chunk's part of a Newton step on d: per column, the expected methylated calls sum n q and their slope
    sum n q (1 - q)."""
    n = _table(t)[1]
    q = sigmoid(b_c[:, None] + d[None, :])
    nc = n[c].astype(np.float64)
    return (nc * q).sum(0), (nc * q * (1 - q)).sum(0)


def _b_steps(t: int, c: slice, b_c: NDArray[np.float64], d: NDArray[np.float64], k: float,
             prior: float) -> NDArray[np.float64]:
    """The chunk's row intercepts after NEWTON_STEPS Newton steps with d fixed. Gradient and curvature of the
    negative log likelihood plus the normal prior (module docstring, step 2: precision k / 4 around `prior`)."""
    m, n = _table(t)
    b_c = b_c.copy()
    mc, nc = m[c].astype(np.float64), n[c].astype(np.float64)
    for _ in range(NEWTON_STEPS):
        q = sigmoid(b_c[:, None] + d[None, :])
        gradient = (nc * q - mc).sum(1) + k * 0.25 * (b_c - prior)
        curvature = (nc * q * (1 - q)).sum(1) + k * 0.25
        b_c -= gradient / curvature
    return b_c


def _residuals(t: int, c: slice, b_c: NDArray[np.float64], d: NDArray[np.float64]) -> NDArray[np.float64]:
    """Step 3 on the chunk: R = (m + K_R q) / (n + K_R) - q."""
    m, n = _table(t)
    q = sigmoid(b_c[:, None] + d[None, :])
    return (m[c] + RESIDUAL_PSEUDO * q) / (n[c] + RESIDUAL_PSEUDO) - q


def _centre_part(t: int, c: slice, b_c, d, w_c) -> NDArray[np.float64]:
    """The chunk's part of step 4's w-weighted residual sums per column."""
    return (w_c[:, None] * _residuals(t, c, b_c, d)).sum(0)


def _gram_part(t: int, c: slice, b_c, d, centre, w_c) -> NDArray[np.float64]:
    """The chunk's part of A'A (step 5)."""
    a = np.sqrt(w_c)[:, None] * (_residuals(t, c, b_c, d) - centre)
    return a.T @ a


def _agreement_part(c: slice, b0, b1, d0, d1, centre0, centre1, w_c, vk) -> tuple[NDArray, NDArray, NDArray]:
    """The chunk's parts of the fold agreement's sums: (A_0 v) . (A_1 v), |A_0 v|^2 and |A_1 v|^2 per direction v."""
    root = np.sqrt(w_c)[:, None]
    a0 = (root * (_residuals(0, c, b0, d0) - centre0)) @ vk
    a1 = (root * (_residuals(1, c, b1, d1) - centre1)) @ vk
    return (a0 * a1).sum(0), (a0 ** 2).sum(0), (a1 ** 2).sum(0)


def _loadings_part(t: int, c: slice, b_c, d, centre, v_kept) -> NDArray[np.float32]:
    """Step 6 on the chunk: the centred residuals times the kept directions."""
    return ((_residuals(t, c, b_c, d) - centre) @ v_kept).astype(np.float32)


# ---- the fit ---------------------------------------------------------------------------------------------------------
def fit_intercepts(pool: W.Workers, t: int, n_rows: int, n_columns: int, k: float,
                   log: Callable[[str], object] = lambda _: None) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Steps 1-2 on table t of the pool's state: (row intercepts b, column intercepts d), with logit(q_rc) = b_r + d_c,
    a normal prior of mean logit(p0) and variance 4 / k on each b_r (p0 the table's overall fraction) and d centred.
    Used for the model's bins x pseudogroups and for the region sets x train cells of embedding.py. `log` gets a line
    per round, with the largest change of b in that round (near 0: the steps have converged)."""
    cs = chunks(n_rows, n_columns)
    sums = pool.map(_row_sums, [(t, c) for c in cs])
    row_m, row_n = np.concatenate([s[0] for s in sums]), np.concatenate([s[1] for s in sums])
    p0 = float(row_m.sum() / row_n.sum())
    b = logit((row_m + k * p0) / (row_n + k))           # step 1: the starting values
    prior = float(logit(p0))
    d = np.zeros(n_columns)
    col_m = np.sum(pool.map(_column_sums, [(t, c) for c in cs]), 0)
    for r in range(INTERCEPT_ROUNDS):
        for _ in range(NEWTON_STEPS):                     # d with b fixed: sum_r n q = sum_r m for each column
            excess, slope = np.zeros(n_columns), np.zeros(n_columns)
            for e, s in pool.map(_d_terms, [(t, c, b[c], d) for c in cs]):
                excess += e
                slope += s
            d -= (excess - col_m) / np.maximum(slope, 1e-9)
        d -= d.mean()
        new_b = np.concatenate(pool.map(_b_steps, [(t, c, b[c], d, k, prior) for c in cs]))
        change = float(np.abs(new_b - b).max(initial=0))
        b = new_b
        log(f"round {r + 1} of {INTERCEPT_ROUNDS}, largest change of b {change:.2g}")
    # the d returned is the last round's, fitted before that round's b steps; after INTERCEPT_ROUNDS rounds b and d
    # have converged (the logged change of b), so refitting d once more would change nothing that matters
    return b, d


def fit(profiles: Sequence[Profile], w_bins: NDArray, agreement_min: float, max_templates: int,
        workers: int = 1, log: Callable[[str], object] = lambda _: None) -> dict[str, NDArray]:
    """Steps 1-6 (module docstring) from the two folds' profiles (bins x pseudogroups), each pass over the bins split
    into chunks run on `workers` processes; `log` gets a line per step. Returns the arrays the model stage saves."""
    t0 = time.time()

    def say(text: str) -> None:
        log(f"  model: {text} ({time.time() - t0:.0f} s)")

    w_bins = np.asarray(w_bins, np.float64)
    assert (w_bins >= 1).all(), "every bin holds at least one reference CG (module docstring, w_j)"
    groups = profiles[0][0].shape[1]
    assert groups >= 2, (f"the model needs at least 2 pseudogroups with train cells, not {groups} (with one region "
                         "set, or region sets without spread over the cells, k-means finds a single pseudogroup)")
    K = min(max_templates, groups - 1, max(1, int(groups * LEARN_SHARE)))
    cs = chunks(len(w_bins), groups)
    with W.Workers(workers, {"tables": list(profiles)}) as pool:
        bs, ds, centres = [], [], []
        for f in (0, 1):                                  # steps 1-4 per fold
            b, d = fit_intercepts(pool, f, len(w_bins), groups, BASELINE_PSEUDO,
                                  lambda text, f=f: say(f"fold {f} intercepts, {text}"))
            centre = sum(pool.map(_centre_part, [(f, c, b[c], d, w_bins[c]) for c in cs])) / w_bins.sum()
            bs.append(b)
            ds.append(d)
            centres.append(centre)
        # step 5: the directions from both folds' A'A, then their fold agreement
        gram = sum(pool.map(_gram_part, [(f, c, bs[f][c], ds[f], centres[f], w_bins[c]) for f in (0, 1)
                                         for c in cs]), np.zeros((groups, groups)))
        s2, v = np.linalg.eigh(gram)
        s2, v = np.clip(s2[::-1], 0, None), v[:, ::-1]                      # largest first
        vk = v[:, :K]
        say(f"{K} directions")
        dot, sq0, sq1 = np.zeros(K), np.zeros(K), np.zeros(K)
        for x, y, z in pool.map(_agreement_part, [(c, bs[0][c], bs[1][c], ds[0], ds[1], centres[0], centres[1],
                                                   w_bins[c], vk) for c in cs]):
            dot += x
            sq0 += y
            sq1 += z
        agreement = dot / np.sqrt(np.maximum(sq0 * sq1, 1e-300))
        kept = agreement >= agreement_min
        kept[np.argmax(agreement)] = True
        say(f"fold agreement: {int(kept.sum())} of {K} templates kept")
        out: dict[str, NDArray] = {"agreement_all": agreement, "kept": kept,
                                   "variance_share": s2[:K] / max(s2.sum(), 1e-12),
                                   "pseudogroup_scores": (vk[:, kept] * np.sqrt(s2[:K][kept])).astype(np.float64)}
        for f in (0, 1):                                  # step 6 per fold, and the fold's intercepts
            L = np.zeros((len(w_bins), int(kept.sum())), np.float32)
            parts = pool.map(_loadings_part, [(f, c, bs[f][c], ds[f], centres[f], vk[:, kept]) for c in cs])
            for c, part in zip(cs, parts):
                L[c] = part
            out[f"fold{f}_loadings"] = L
            out[f"fold{f}_intercepts"] = bs[f]
            say(f"fold {f} loadings")
    return out


# ---- a fold's model, and cells scored on it --------------------------------------------------------------------------
@dataclass(frozen=True)
class Model:
    """One fold's model, as cells are scored on it: loadings (bins x templates, float32, often memory-mapped),
    intercepts (b_j per bin, logit scale) and penalty (P_k per template)."""
    loadings: NDArray
    intercepts: NDArray
    penalty: NDArray

    def worker_parts(self) -> tuple:
        """How worker processes get a model (workers.py): its arrays, shared as files, and the class to rebuild it."""
        return Model, {"loadings": self.loadings, "intercepts": self.intercepts, "penalty": self.penalty}


def load_models(folder: Path, ridge: float) -> list[Model]:
    """Both folds' models from a model stage's folder, with the ridge penalty of [method] ridge."""
    models = []
    for f in (0, 1):
        L = np.load(Path(folder) / f"fold{f}_loadings.npy", mmap_mode="r")
        models.append(Model(L, np.load(Path(folder) / f"fold{f}_intercepts.npy"), ridge_penalty(L, ridge)))
    return models


def ridge_penalty(loadings: NDArray, ridge: float) -> NDArray[np.float64]:
    """Each template's penalty P_k = ridge x s_k^2, s_k the sd of its loadings over all bins (computed in chunks of
    bins, two passes: the mean, then the squared deviations from it)."""
    cs = chunks(len(loadings), loadings.shape[1])
    total = np.zeros(loadings.shape[1])
    for c in cs:
        total += np.asarray(loadings[c], np.float64).sum(0)
    mean = total / max(len(loadings), 1)
    squares = np.zeros(loadings.shape[1])
    for c in cs:
        squares += ((np.asarray(loadings[c], np.float64) - mean) ** 2).sum(0)
    return ridge * squares / max(len(loadings), 1)


def cell_level(m: NDArray[np.float64], n: NDArray[np.float64], b: NDArray[np.float64], steps: int = 100) -> float:
    """The cell's level c: sum_j n_j sigma(b_j + c) = sum_j m_j, within +-C_BOUND, by safeguarded Newton steps from 0.
    f(c) = sum_j n_j sigma(b_j + c) - sum_j m_j increases with c, so the root stays inside a bracket [lo, hi] (at
    first +-C_BOUND) that every evaluation narrows; a Newton step that would leave the bracket, or whose slope is
    about 0 (where sigma is flat), is replaced by halving the bracket. Plain Newton from 0 could overshoot into a flat
    region and jump to the wrong bound on a sparse cell. Stops once a step or the bracket is below 1e-10. A cell
    with every call methylated (or none) has its root at +-infinity and ends at the bound. embedding.cell_intercepts
    solves the same kind of equation for the region-set level, vectorized over all cells; this one runs per cell
    inside the scoring workers."""
    lo, hi, c = -C_BOUND, C_BOUND, 0.0
    target = m.sum()
    for _ in range(steps):
        q = sigmoid(b + c)
        f = (n * q).sum() - target
        slope = (n * q * (1 - q)).sum()
        if f > 0:
            hi = c
        else:
            lo = c
        new = c - f / slope if slope > 1e-12 else np.nan
        if not lo < new < hi:                        # outside the bracket (or no slope): bisect
            new = 0.5 * (lo + hi)
        step, c = abs(new - c), float(new)
        if step < 1e-10 or hi - lo < 1e-10:
            break
    return c


def coefficients(m: NDArray[np.float64], n: NDArray[np.float64], b: NDArray[np.float64], L: NDArray[np.float64],
                 penalty: NDArray[np.float64]) -> tuple[NDArray[np.float64], float]:
    """One cell's (coefficients z, level c) over its covered bins (module docstring): m, n its calls in those bins,
    b and L the model's intercepts and loadings there."""
    c = cell_level(m, n, b)
    q = sigmoid(b + c)
    return ridge_solve(L, n, m / n - q, penalty), c


def ridge_solve(L: NDArray[np.float64], n: NDArray[np.float64], y: NDArray[np.float64],
                penalty: NDArray[np.float64]) -> NDArray[np.float64]:
    """The weighted ridge solution z = (L' N L + diag(P))^-1 L' N y, N = diag(n).

    With every P_k > 0 the matrix is positive definite, and the normal equations are solved by Cholesky
    (scipy.linalg.solve, assume_a="pos"): about bins x K^2 / 2 operations against the SVD's bins x K^2 x several, so
    scoring is several times faster at the same answer (to rounding). Otherwise (a template whose loadings have no
    spread, ridge 0, or a matrix too ill-conditioned to factor), the same regression is solved as ordinary least
    squares on rows sqrt(n_j) (L_j, y_j) plus one row sqrt(P_k) per template with target 0."""
    if len(penalty) and np.all(penalty > 0):
        G = L.T @ (L * n[:, None])
        G[np.diag_indices_from(G)] += penalty
        try:
            return scipy.linalg.solve(G, L.T @ (n * y), assume_a="pos")
        except np.linalg.LinAlgError:  # not numerically positive definite: fall back to least squares
            pass
    root = np.sqrt(n)
    X, rhs = L * root[:, None], y * root
    if np.any(penalty > 0):
        X = np.vstack([X, np.diag(np.sqrt(penalty))])
        rhs = np.concatenate([rhs, np.zeros(L.shape[1])])
    return np.linalg.lstsq(X, rhs, rcond=None)[0]


def score_cell(model: Model, idx: NDArray[np.int64], m: NDArray[np.float64],
               n: NDArray[np.float64]) -> tuple[NDArray[np.float64], float] | None:
    """A cell's (coefficients, level) on `model`, from its calls in the bins idx (m methylated calls, n calls in
    each); None if it has no calls."""
    if n.sum() == 0:
        return None
    b, L = np.asarray(model.intercepts[idx], np.float64), np.asarray(model.loadings[idx], np.float64)
    return coefficients(m, n, b, L, model.penalty)
