"""
AIE425 - Assignment 1 - Group 13
Shared item-based CF primitives (from scratch, sparse algebra).
Authors (whole group): Shahd Eisa, 223105424 (Member 1); Farida Hashem, 223104137 (Member 2); Karim Mohamed, 223104917 (Member 3)

Adjusted cosine (user-mean-centred ratings; mean = user's COMPLETE training history), sums over the users who rated BOTH items:
    s_ij = sum_u (r_ui - mu_u)(r_uj - mu_u) / ( sqrt(sum_u (r_ui - mu_u)^2) * sqrt(sum_u (r_uj - mu_u)^2) )
Raw item cosine (only used as a comparison for: same with r_ui instead of r_ui - mu_u.
Significance weighting by common raters: DS_ij = s_ij * min(|U_ij|, beta) / beta.
Undefined (< MIN_CO common raters or zero denominator) -> NaN; never silently 0.
Prediction (user-centred, consistent with the similarity):
    r^_ui = mu_u + sum_{j in N_k(i;u)} s_ij (r_uj - mu_u) / sum_j |s_ij|
  N_k(i;u) = at most k items j != i rated by u with a defined POSITIVE (discounted) similarity to i; ties broken by more common
  raters, then smaller item index.
"""
import numpy as np

MIN_CO = 2


def _dn(x):
    return np.asarray(x.todense()) if hasattr(x, "todense") else np.asarray(x)


def item_sim_rows(M, items, centered=True):
    """Similarity and common-rater counts of the given items against ALL items (len(items) x n). Computed on demand."""
    X, X2 = (M.Rc, M.Rc2) if centered else (M.R, M.R2)
    Xi, Bi, X2i = X[:, items], M.B[:, items], X2[:, items]
    num = _dn(Xi.T @ X)
    di = _dn(X2i.T @ M.B)            # sum over common raters of the target item's squared (centred) ratings
    dj = _dn(Bi.T @ X2)              # same for the candidate item
    co = _dn(Bi.T @ M.B)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = num / np.sqrt(di * dj)
    bad = (co < MIN_CO) | (di <= 1e-12) | (dj <= 1e-12) | ~np.isfinite(s)
    s = np.where(bad, np.nan, np.clip(s, -1, 1))
    s[np.arange(len(items)), items] = np.nan           # an item is not its own neighbour
    return s, co


def item_sim_matrix(M, centered=True, chunk=700):
    """Full n x n matrix (float64), built in row chunks."""
    n = M.n; S = np.empty((n, n)); C = np.empty((n, n), dtype=np.int32)
    for a in range(0, n, chunk):
        items = np.arange(a, min(a + chunk, n)); s, co = item_sim_rows(M, items, centered)
        S[items], C[items] = s, co
    return S, C


def discount(s, co, beta):
    return s if (beta is None or beta <= 0) else s * np.minimum(co, beta) / beta


def user_rows(M):
    """Per user: (rated item indices, centred ratings) as dict-of-arrays for fast item-based prediction."""
    Rc = M.Rc.tocsr()
    return Rc.indptr, Rc.indices, Rc.data


def predict_item_based(M, UR, u, i, s_row, co_row, k, return_nb=False):
    """s_row/co_row: similarity (already discounted) and co-rater counts of item i against all items."""
    ptr, ind, dat = UR
    items, dev = ind[ptr[u]:ptr[u + 1]], dat[ptr[u]:ptr[u + 1]]
    ss = s_row[items]; ok = np.isfinite(ss) & (ss > 0) & (items != i)
    if not ok.any():
        return (np.nan, 0, ()) if return_nb else (np.nan, 0)
    items, dev, ss = items[ok], dev[ok], ss[ok]
    order = np.lexsort((items, -co_row[items], -ss))[:k]
    p = float(np.clip(M.mu[u] + np.sum(ss[order] * dev[order]) / np.sum(ss[order]), 1, 5))
    return (p, len(order), tuple(int(x) for x in items[order])) if return_nb else (p, len(order))


def top_items(s_row, co_row, n=10):
    idx = np.where(np.isfinite(s_row) & (s_row > 0))[0]
    return idx[np.lexsort((idx, -co_row[idx], -s_row[idx]))][:n]
