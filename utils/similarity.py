"""
AIE425 - Assignment 1 - Group 13
Shared similarity / prediction primitives (implemented from scratch with sparse algebra).
Author (Member 2, Track B): Farida Hashem, 223104137

Conventions (stated explicitly, as required by spec section 7.1):
 * All sums run over the CO-RATED items I_u ∩ I_v only; missing ratings are never zeros.
   (Zeros stored in sparse structures are structural, masked by the observed matrix B.)
 * raw cosine        : sum r_ui r_vi / ( sqrt(sum r_ui^2) sqrt(sum r_vi^2) )     (i in I_u∩I_v)
 * mean-centered cos : same with r_ui -> r_ui - mu_u, where mu_u is the mean of the user's COMPLETE
                       training history (NOT only the common items).
 * Pearson           : centering with the mean over the COMMON items only.
 * Undefined (< MIN_CO co-ratings or zero denominator) -> NaN (never silently 0).
 * Significance weighting (discount): DS = sim * min(|I_u∩I_v|, beta) / beta
 * Prediction (user-based): r^_ui = mu_u + sum_v s_uv (r_vi - mu_v) / sum_v |s_uv|, v in top-k eligible
"""
import numpy as np

MIN_CO = 2  # a correlation needs at least two co-rated items


def _dense(x):
    return np.asarray(x.todense()) if hasattr(x, "todense") else np.asarray(x)


def co_counts(M, u, cand):
    """Number of co-rated items between user u and every user in cand."""
    return _dense(M.B[cand] @ M.B[u].T).ravel()


def raw_cosine(M, u, cand):
    co = co_counts(M, u, cand)
    num = _dense(M.R[cand] @ M.R[u].T).ravel()
    du = _dense(M.B[cand] @ M.R2[u].T).ravel()   # sum_{common} r_u^2
    dv = _dense(M.R2[cand] @ M.B[u].T).ravel()   # sum_{common} r_v^2
    return _finish(num, du, dv, co)


def centered_cosine(M, u, cand):
    co = co_counts(M, u, cand)
    num = _dense(M.Rc[cand] @ M.Rc[u].T).ravel()
    du = _dense(M.B[cand] @ M.Rc2[u].T).ravel()
    dv = _dense(M.Rc2[cand] @ M.B[u].T).ravel()
    return _finish(num, du, dv, co), co


def pearson(M, u, cand):
    """Pearson with means taken over the co-rated items only."""
    co = co_counts(M, u, cand).astype(float)
    Bc = M.B[cand]
    su = _dense(Bc @ M.R[u].T).ravel(); sv = _dense(M.R[cand] @ M.B[u].T).ravel()
    suu = _dense(Bc @ M.R2[u].T).ravel(); svv = _dense(M.R2[cand] @ M.B[u].T).ravel()
    suv = _dense(M.R[cand] @ M.R[u].T).ravel()
    with np.errstate(divide="ignore", invalid="ignore"):
        num = suv - su * sv / co
        du = suu - su ** 2 / co
        dv = svv - sv ** 2 / co
    return _finish(num, du, dv, co), co


def _finish(num, du, dv, co):
    with np.errstate(divide="ignore", invalid="ignore"):
        s = num / np.sqrt(du * dv)
    bad = (co < MIN_CO) | (du <= 1e-12) | (dv <= 1e-12) | ~np.isfinite(s)
    s = np.where(bad, np.nan, np.clip(s, -1, 1))
    return s if len(s) else s


def discount(sim, co, beta):
    if beta is None or beta <= 0:
        return sim
    return sim * np.minimum(co, beta) / beta


def jaccard(M, u, cand):
    co = co_counts(M, u, cand)
    union = M.cnt[u] + M.cnt[cand] - co
    return co / union


def predict_user_based(M, u, item, sims, k):
    """sims: similarity vector over ALL users (NaN / <=0 are not eligible neighbours).
    Returns (prediction or None, n_neighbours_used)."""
    users_who_rated = M.Bcsc[:, item].indices
    s = sims[users_who_rated]
    ok = np.isfinite(s) & (s > 0)
    users_who_rated, s = users_who_rated[ok], s[ok]
    if len(s) == 0:
        return None, 0
    order = np.argsort(-s, kind="stable")[:k]
    v, s = users_who_rated[order], s[order]
    lo, hi = M.Rccsc.indptr[item], M.Rccsc.indptr[item + 1]
    rows, vals = M.Rccsc.indices[lo:hi], M.Rccsc.data[lo:hi]          # centered ratings (r_vi - mu_v)
    dev = vals[np.searchsorted(rows, v)] if np.all(np.diff(rows) > 0) else None
    if dev is None:
        cdict = dict(zip(rows, vals)); dev = np.array([cdict[x] for x in v])
    pred = M.mu[u] + np.sum(s * dev) / np.sum(np.abs(s))
    return float(np.clip(pred, 1, 5)), len(s)
