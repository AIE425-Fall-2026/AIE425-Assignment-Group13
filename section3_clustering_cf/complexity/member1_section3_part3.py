"""
AIE425 - Assignment 1 - Group 13
Section 3 - Part 3: Computational Complexity Challenge   (Track A)
Author (Member 1): Shahd Eisa, 223105424

Compares GLOBAL user-based CF, STRICT clustering-based CF and BOUNDARY-RELAXED clustering-based CF.
Covers Tasks 1-10 of the assignment.

Configuration is NOT chosen here; it comes from the earlier parts so that every comparison is consistent (spec 7.1):
    beta, k, K            -> results/shared/group_config.json            (Section 2 Part 1 and Section 3 Part 1)
    cluster assignments   -> section3_clustering_cf/kmeans/results/cluster_assignments_all_K.csv
    K-means fit times     -> section3_clustering_cf/kmeans/results/task4_wcss_silhouette_by_K.csv
    boundary relaxation r -> section3_clustering_cf/neighbor_preservation/results/task8_relaxation_selection_validation.csv
Similarity everywhere: mean-centred cosine (user mean = mean of the user's complete TRAINING history), computed over
co-rated items only, discounted DS = sim * min(|co|, beta) / beta, positive similarities only, top-k eligible neighbours.

Two kinds of cost are reported SEPARATELY (spec 7.6):
    * theoretical comparison counts  C_global = m(m-1)/2 and C_cluster = sum_c m_c(m_c-1)/2
    * measured execution time (perf_counter): (a) ALL-PAIRS similarity stage in blocks, and
      (b) ONLINE cost for the 30 target users (similarity stage + prediction stage).

Run (from anywhere):   python member1_section3_part3.py
Outputs are written to ./results/ (next to this file).
"""
import sys, json, time, platform
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent.parent
sys.path.insert(0, str(ROOT / "utils"))
import data_prep as dp
import similarity as sim

OUT = BASE / "results"; OUT.mkdir(exist_ok=True)
M3_DIR = ROOT / "section3_clustering_cf" / "kmeans" / "results"
M2_DIR = ROOT / "section3_clustering_cf" / "neighbor_preservation" / "results"
K_GRID = [5, 10, 15, 20, 30, 50]
C_NEAR = 3            # boundary relaxation: search the C_NEAR nearest other clusters (same as Part 2)
TAU = 0.20            # "highly similar": discounted similarity >= TAU            (same as Part 2)
ONLINE_REPS = 3       # each target user is timed ONLINE_REPS times, the median is reported
ALLPAIRS_REPS = 2     # clustered all-pairs similarity is timed this many times (minimum reported)
BLOCK = 400           # row-block size for the all-pairs similarity computation
BYTES = 8             # 64-bit floating point


# ================================================================== load data and configuration
t_load = time.perf_counter()
S = dp.load_split()
uids, iids = dp.full_index(S["train"], S["test"])
M = dp.RatingMatrix(S["train"], uids, iids)                 # 80 % training portion  -> final testing
targets = S["targets"]["user_id"].tolist()
t_idx = [M.uidx(u) for u in targets]
m = M.m
cfg_file = ROOT / "results" / "shared" / "group_config.json"
cfg = json.load(open(cfg_file)) if cfg_file.exists() else {}
BETA, K_NB, K_MAIN = int(cfg.get("beta", 20)), int(cfg.get("k", 20)), int(cfg.get("K", 15))

R_BEST = 3
f_r = M2_DIR / "task8_relaxation_selection_validation.csv"
if f_r.exists():                                             # same rule as Part 2: lowest validation MAE among r > 0
    rv = pd.read_csv(f_r); R_BEST = int(rv[rv.r_outside > 0].sort_values(["MAE", "r_outside"]).iloc[0].r_outside)

f_assign = M3_DIR / "cluster_assignments_all_K.csv"
if not f_assign.exists():
    sys.exit("Missing %s - run Section 3 Part 1 (kmeans) first." % f_assign)
A = pd.read_csv(f_assign).set_index("user_id").reindex(M.user_ids)
LAB = {K: A[f"cluster_K{K}"].values.astype(int) for K in K_GRID}
q_file = M3_DIR / "task4_wcss_silhouette_by_K.csv"
KM_TIME = pd.read_csv(q_file).set_index("K").fit_time_s.to_dict() if q_file.exists() and "fit_time_s" in pd.read_csv(q_file).columns else {}

print("=" * 90)
print("Section 3 Part 3 - computational complexity")
print(f"users m = {m}, items n = {M.n}, training ratings = {int(M.cnt.sum())}, target users = {len(targets)}")
print(f"configuration: beta = {BETA}, k = {K_NB}, primary K = {K_MAIN}, boundary relaxation r = {R_BEST}, tau = {TAU}, C_NEAR = {C_NEAR}")
print("=" * 90)


# ================================================================== core routines (identical to Part 2)
def global_sims(M, u, beta):
    cand = np.setdiff1d(np.arange(M.m), [u])
    s, co = sim.centered_cosine(M, u, cand)
    return cand, sim.discount(s, co, beta)


def predict_set(M, u, cand, s, items, k):
    """Predict `items` for user u using only users in `cand` with similarity vector s (NaN / <=0 are ineligible)."""
    elig = np.isfinite(s) & (s > 0)
    cand, s = cand[elig], s[elig]
    sub = M.Rccsc[:, :][cand].tocsc() if len(cand) else None
    out = []
    for it in items:
        if sub is None:
            out.append(np.nan); continue
        lo, hi = sub.indptr[it], sub.indptr[it + 1]
        rows, vals = sub.indices[lo:hi], sub.data[lo:hi]
        if len(rows) == 0:
            out.append(np.nan); continue
        ss = s[rows]; order = np.argsort(-ss, kind="stable")[:k]
        p = M.mu[u] + np.sum(ss[order] * vals[order]) / np.sum(ss[order])
        out.append(float(np.clip(p, 1, 5)))
    return np.array(out)


def metrics(a, p):
    ok = np.isfinite(p)
    if ok.sum() == 0:
        return dict(n_pred=0, coverage=0.0, MAE=np.nan, RMSE=np.nan)
    e = a[ok] - p[ok]
    return dict(n_pred=int(ok.sum()), coverage=float(ok.mean() * 100),
                MAE=float(np.abs(e).mean()), RMSE=float(np.sqrt((e ** 2).mean())))


def user_features_z(M):
    """[mean rating, log(1+n), std] from TRAINING ratings, Z-scored (population sigma) - same as Section 3 Part 1."""
    n = M.cnt; mean = M.mu
    std = np.sqrt(np.maximum(np.asarray(M.R2.sum(axis=1)).ravel() / n - mean ** 2, 0))
    X = np.column_stack([mean, np.log1p(n), std])
    return (X - X.mean(0)) / X.std(0)


# ================================================================== TASKS 1-4: theoretical comparison counts
def pair_count(sizes):
    sizes = np.asarray(sizes, dtype=np.int64)
    return int((sizes * (sizes - 1) // 2).sum())


C_GLOBAL = m * (m - 1) // 2                                   # Task 1
rows = []
for K in K_GRID:
    sz = np.bincount(LAB[K], minlength=K)
    c_cl = pair_count(sz)                                      # Task 2
    sz_s = np.sort(sz); cum = np.cumsum(sz_s)
    gini = float((len(sz) + 1 - 2 * (cum / cum[-1]).sum()) / len(sz))
    ideal = K * (m / K) * (m / K - 1) / 2                      # perfectly balanced clusters of size m/K
    rows.append({"K": K, "m": m, "C_global": C_GLOBAL, "C_cluster": c_cl,
                 "reduction_%": (1 - c_cl / C_GLOBAL) * 100,            # Task 3
                 "reduction_factor": C_GLOBAL / c_cl,                   # Task 4
                 "min_cluster": int(sz.min()), "max_cluster": int(sz.max()), "mean_cluster": m / K,
                 "max_over_mean": float(sz.max() / (m / K)), "gini_cluster_sizes": gini,
                 "C_cluster_if_balanced": ideal, "imbalance_penalty_C_over_balanced": c_cl / ideal,
                 "reduction_%_if_balanced": (1 - ideal / C_GLOBAL) * 100})
TH = pd.DataFrame(rows); TH.to_csv(OUT / "task1_4_theoretical_comparison_counts_by_K.csv", index=False)
print(f"\nTASKS 1-4: C_global = m(m-1)/2 = {C_GLOBAL:,}")
print(TH[["K", "C_cluster", "reduction_%", "reduction_factor", "max_over_mean", "imbalance_penalty_C_over_balanced"]].round(3).to_string(index=False))


# ================================================================== TASK 5/6: measured ALL-PAIRS similarity stage
class Group:
    """Sparse operands for the users of one group (the whole population, or one cluster)."""
    def __init__(self, idx):
        self.idx = idx
        self.Rc, self.B, self.Rc2 = M.Rc[idx], M.B[idx], M.Rc2[idx]
        self.RcT, self.BT, self.Rc2T = self.Rc.T.tocsr(), self.B.T.tocsr(), self.Rc2.T.tocsr()


def allpairs_group(idx, beta):
    """Mean-centred cosine + discount between ALL users of `idx` (a full |idx| x |idx| square, in row blocks).
    Returns (checksum, number of ordered pair evaluations).  Nothing is stored, so memory stays small."""
    g = Group(idx); n_g = len(idx); acc = 0.0
    for a in range(0, n_g, BLOCK):
        b = min(a + BLOCK, n_g)
        num = (g.Rc[a:b] @ g.RcT).toarray()
        co = (g.B[a:b] @ g.BT).toarray()
        du = (g.Rc2[a:b] @ g.BT).toarray()           # sum over co-rated items of (r_u - mu_u)^2   (row user)
        dv = (g.B[a:b] @ g.Rc2T).toarray()           # sum over co-rated items of (r_v - mu_v)^2   (column user)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = num / np.sqrt(du * dv)
            bad = (co < sim.MIN_CO) | (du <= 1e-12) | (dv <= 1e-12) | ~np.isfinite(s)
            s = np.where(bad, np.nan, np.clip(s, -1, 1)) * np.minimum(co, beta) / beta
        acc += float(np.nansum(s))
    return acc, n_g * n_g


def sanity_check_allpairs():
    """The block implementation must reproduce the verified per-user similarity code (utils/similarity.py)."""
    rng = np.random.RandomState(dp.SEED); idx = np.sort(rng.choice(m, 300, replace=False))
    g = Group(idx); num = (g.Rc[:5] @ g.RcT).toarray(); co = (g.B[:5] @ g.BT).toarray()
    du = (g.Rc2[:5] @ g.BT).toarray(); dv = (g.B[:5] @ g.Rc2T).toarray()
    with np.errstate(divide="ignore", invalid="ignore"):
        s = num / np.sqrt(du * dv)
        bad = (co < sim.MIN_CO) | (du <= 1e-12) | (dv <= 1e-12) | ~np.isfinite(s)
        s = np.where(bad, np.nan, np.clip(s, -1, 1)) * np.minimum(co, BETA) / BETA
    for r in range(5):
        cand = np.setdiff1d(idx, [idx[r]])
        ref, c_ref = sim.centered_cosine(M, idx[r], cand); ref = sim.discount(ref, c_ref, BETA)
        mine = np.delete(s[r], r)
        assert np.allclose(np.nan_to_num(ref, nan=-9), np.nan_to_num(mine, nan=-9), atol=1e-9), "block similarity differs"
    print("sanity check: block all-pairs similarity == utils.similarity.centered_cosine  (OK)")


sanity_check_allpairs()
print("\nTASK 5: measured ALL-PAIRS similarity stage (BLOCK = %d rows)" % BLOCK)
t0 = time.perf_counter(); _, n_ev_g = allpairs_group(np.arange(m), BETA); T_ALL_GLOBAL = time.perf_counter() - t0
print(f"  global: {T_ALL_GLOBAL:.2f} s for {n_ev_g:,} ordered pair evaluations")
ap_rows = []
for K in K_GRID:
    best = np.inf; n_ev = 0
    for _ in range(ALLPAIRS_REPS):
        t0 = time.perf_counter(); n_ev = 0
        for c in range(K):
            _, e = allpairs_group(np.where(LAB[K] == c)[0], BETA); n_ev += e
        best = min(best, time.perf_counter() - t0)
    ap_rows.append({"K": K, "global_time_s": T_ALL_GLOBAL, "cluster_time_s": best, "ordered_evaluations_global": n_ev_g,
                    "ordered_evaluations_cluster": n_ev, "time_reduction_%": (1 - best / T_ALL_GLOBAL) * 100,
                    "time_speedup_x": T_ALL_GLOBAL / best})
    print(f"  K={K:>2}: {best:.2f} s for {n_ev:,} evaluations")
AP = pd.DataFrame(ap_rows)


# ================================================================== TASK 5/6/9: ONLINE cost for the 30 target users
Et = S["test"][S["test"].user_id.isin(targets)].copy()
Et["u"] = Et.user_id.map(M.u_map); Et["i"] = Et.item_id.map(M.i_map)
Z = user_features_z(M)


def centroids_of(lab, K):
    return np.array([Z[lab == c].mean(0) for c in range(K)])


def timed(fn, reps=ONLINE_REPS):
    ts = []; res = None
    for _ in range(reps):
        t0 = time.perf_counter(); res = fn(); ts.append(time.perf_counter() - t0)
    return res, float(np.median(ts))


def online_global():
    P = np.full(len(Et), np.nan); rows = []; pos = {k: i for i, k in enumerate(Et.index)}
    for u, g in Et.groupby("u"):
        (cand, s), t_s = timed(lambda: global_sims(M, u, BETA))
        p, t_p = timed(lambda: predict_set(M, u, cand, s, g.i.values, K_NB))
        P[[pos[k] for k in g.index]] = p
        rows.append({"user_id": M.user_ids[u], "sims_global": len(cand), "t_sim_global": t_s, "t_pred_global": t_p})
    return P, pd.DataFrame(rows)


def online_clustered(lab, centroids, r):
    Ps = np.full(len(Et), np.nan); Pr = np.full(len(Et), np.nan); rows = []; pos = {k: i for i, k in enumerate(Et.index)}
    for u, g in Et.groupby("u"):
        members = np.where(lab == lab[u])[0]; members = members[members != u]

        def sim_strict():
            s_c, co_c = sim.centered_cosine(M, u, members); return sim.discount(s_c, co_c, BETA)
        s_c, t_sim_c = timed(sim_strict)
        p_c, t_pr_c = timed(lambda: predict_set(M, u, members, s_c, g.i.values, K_NB))

        def sim_relaxed():                      # members + up to r highly similar users from the C_NEAR nearest other clusters
            d = ((centroids - centroids[lab[u]]) ** 2).sum(1); d[lab[u]] = np.inf
            near = np.argsort(d)[:C_NEAR]; outside = np.where(np.isin(lab, near))[0]
            s_o, co_o = sim.centered_cosine(M, u, outside); s_o = sim.discount(s_o, co_o, BETA)
            okk = np.where(np.isfinite(s_o) & (s_o >= TAU))[0]
            top = okk[np.argsort(-s_o[okk], kind="stable")[:r]] if r > 0 else np.array([], dtype=int)
            return outside, outside[top], s_o[top]
        (outside, pick, pick_s), t_extra = timed(sim_relaxed)
        cand_r = np.concatenate([members, pick]); s_r = np.concatenate([s_c, pick_s])
        p_r, t_pr_r = timed(lambda: predict_set(M, u, cand_r, s_r, g.i.values, K_NB))
        ix = [pos[k] for k in g.index]; Ps[ix] = p_c; Pr[ix] = p_r
        rows.append({"user_id": M.user_ids[u], "cluster_size": len(members) + 1, "sims_strict": len(members),
                     "sims_relaxed": len(members) + len(outside), "outside_added": len(pick),
                     "t_sim_strict": t_sim_c, "t_pred_strict": t_pr_c,
                     "t_sim_relaxed": t_sim_c + t_extra, "t_pred_relaxed": t_pr_r})
    return Ps, Pr, pd.DataFrame(rows)


print("\nTASK 5/9: ONLINE cost for the %d target users (median of %d repetitions per user)" % (len(targets), ONLINE_REPS))
P_G, CG = online_global()
a = Et.rating.values
eff_rows = []; per_user = {}
for K in K_GRID:
    lab = LAB[K]; cen = centroids_of(lab, K)
    P_S, P_R, CC = online_clustered(lab, cen, R_BEST)
    per_user[K] = CG.merge(CC, on="user_id")
    common = np.isfinite(P_G) & np.isfinite(P_S) & np.isfinite(P_R)
    for name, P_, sims_col, ts_col, tp_col in [("Global CF", P_G, "sims_global", "t_sim_global", "t_pred_global"),
                                              ("Strict clustering", P_S, "sims_strict", "t_sim_strict", "t_pred_strict"),
                                              ("Boundary-relaxed", P_R, "sims_relaxed", "t_sim_relaxed", "t_pred_relaxed")]:
        own = metrics(a, P_); cm = metrics(a[common], P_[common]); d = per_user[K]
        eff_rows.append({"K": K, "method": name, "requested": len(a), "successful": own["n_pred"], "coverage_%": own["coverage"],
                         "MAE_own": own["MAE"], "RMSE_own": own["RMSE"], "common_pairs": int(common.sum()),
                         "MAE_common": cm["MAE"], "RMSE_common": cm["RMSE"],
                         "similarity_computations_online": float(d[sims_col].sum()),
                         "t_similarity_s": float(d[ts_col].sum()), "t_prediction_s": float(d[tp_col].sum()),
                         "t_online_total_s": float(d[ts_col].sum() + d[tp_col].sum())})
    print(f"  K={K:>2} done")
EFF = pd.DataFrame(eff_rows); EFF.to_csv(OUT / "task9_effect_of_K_accuracy_coverage_cost.csv", index=False)
per_user[K_MAIN].to_csv(OUT / "task5_online_cost_per_target_user_primaryK.csv", index=False)
print(EFF[EFF.K == K_MAIN].round(4).T.to_string(header=False))

# consistency with Part 2 (same configuration => same predictions; only timings differ)
f_p2 = M2_DIR / "task9_strict_vs_relaxed_vs_global_summary.csv"
if f_p2.exists():
    p2 = pd.read_csv(f_p2).set_index("method"); mine = EFF[EFF.K == K_MAIN].set_index("method")
    pairs = [("Global CF", "Global CF"), ("Strict clustering", "Strict clustering"), ("Boundary-relaxed", "Boundary-relaxed")]
    diffs = [abs(mine.loc[x, "MAE_common"] - p2.loc[y, "MAE_common"]) for x, y in pairs] + \
            [abs(mine.loc[x, "successful"] - p2.loc[y, "successful"]) for x, y in pairs]
    status = "MATCH" if max(diffs) < 1e-6 else "DIFFERENT"
    print(f"\nconsistency with Part 2 (K={K_MAIN}) accuracy/coverage figures: {status}  (max abs difference {max(diffs):.6f})")
    if status == "DIFFERENT":
        print("  -> expected only if this run uses a different dataset file or split than the one used for Part 2.")
    pd.DataFrame([{"status": status, "max_abs_difference": max(diffs)}]).to_csv(OUT / "consistency_check_with_part2.csv", index=False)


# ================================================================== TASK 5/6: theory vs measurement
TV = TH[["K", "C_global", "C_cluster", "reduction_%", "reduction_factor"]].merge(
    AP[["K", "global_time_s", "cluster_time_s", "time_reduction_%", "time_speedup_x"]], on="K")
TV = TV.rename(columns={"reduction_%": "theoretical_reduction_%", "reduction_factor": "theoretical_factor",
                        "time_reduction_%": "measured_allpairs_time_reduction_%", "time_speedup_x": "measured_allpairs_speedup_x"})
og = EFF[EFF.method == "Global CF"].set_index("K"); os_ = EFF[EFF.method == "Strict clustering"].set_index("K"); orl = EFF[EFF.method == "Boundary-relaxed"].set_index("K")
TV["online_sims_reduction_strict_%"] = [(1 - os_.loc[K, "similarity_computations_online"] / og.loc[K, "similarity_computations_online"]) * 100 for K in TV.K]
TV["online_time_reduction_strict_%"] = [(1 - os_.loc[K, "t_online_total_s"] / og.loc[K, "t_online_total_s"]) * 100 for K in TV.K]
TV["online_sims_reduction_relaxed_%"] = [(1 - orl.loc[K, "similarity_computations_online"] / og.loc[K, "similarity_computations_online"]) * 100 for K in TV.K]
TV["online_time_reduction_relaxed_%"] = [(1 - orl.loc[K, "t_online_total_s"] / og.loc[K, "t_online_total_s"]) * 100 for K in TV.K]
TV.to_csv(OUT / "task6_theoretical_vs_measured_reduction.csv", index=False)
print("\nTASK 6: theoretical vs measured reductions\n", TV.round(2).T.to_string(header=False))


# ================================================================== TASK 7: memory estimates (64-bit floats)
mem = []
for K in K_GRID:
    sz = np.bincount(LAB[K], minlength=K).astype(np.int64)
    mem.append({"K": K, "dense_global_full_MB": m * m * BYTES / 2 ** 20, "dense_global_upper_triangle_MB": m * (m - 1) // 2 * BYTES / 2 ** 20,
                "cluster_full_MB": float((sz ** 2).sum()) * BYTES / 2 ** 20, "cluster_upper_triangle_MB": float((sz * (sz - 1) // 2).sum()) * BYTES / 2 ** 20,
                "largest_cluster_block_MB": float(sz.max() ** 2) * BYTES / 2 ** 20,
                "memory_reduction_full_%": (1 - float((sz ** 2).sum()) / (m * m)) * 100})
MEM = pd.DataFrame(mem); MEM.to_csv(OUT / "task7_memory_estimates_by_K.csv", index=False)
print("\nTASK 7: memory (MB) for dense similarity storage\n", MEM.round(2).to_string(index=False))


# ================================================================== TASK 8: cluster imbalance +
def kmeans_once(X, K, seed, max_iter=300, tol=1e-6):
    rng = np.random.RandomState(seed); C = X[rng.choice(len(X), K, replace=False)].copy()
    for _ in range(max_iter):
        d2 = (X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None, :]; lab = d2.argmin(1)
        newC = np.array([X[lab == k].mean(0) if (lab == k).any() else X[rng.randint(len(X))] for k in range(K)])
        shift = np.abs(newC - C).max(); C = newC
        if shift < tol: break
    d2 = (X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None, :]
    return d2.argmin(1)


szm = np.bincount(LAB[K_MAIN], minlength=K_MAIN)
cfgs = [("K-means (group result)", szm)]
for sd in [1, 2, 3, 4, 5]:                                              # same K, different random initialisation (single restart)
    cfgs.append((f"K-means, 1 restart, seed {sd}", np.bincount(kmeans_once(Z, K_MAIN, sd), minlength=K_MAIN)))
bal = np.full(K_MAIN, m // K_MAIN); bal[: m - bal.sum()] += 1
cfgs.append(("perfectly balanced (reference)", bal))
sk = np.full(K_MAIN, 1); sk[0] = m - (K_MAIN - 1)
cfgs.append(("one giant cluster + singletons (worst case)", sk))
q311 = pd.DataFrame([{"K": K_MAIN, "configuration": n, "min_size": int(s.min()), "max_size": int(s.max()), "C_cluster": pair_count(s),
                      "reduction_%": (1 - pair_count(s) / C_GLOBAL) * 100, "max_over_mean": float(s.max() / (m / K_MAIN))} for n, s in cfgs])
q311.to_csv(OUT / "task8_same_K_different_comparison_counts.csv", index=False)
print("\nTASK 8 /: same K = %d, different comparison counts\n" % K_MAIN, q311.round(2).to_string(index=False))
# weighted view: what an average USER experiences (a user in cluster c compares with m_c - 1 others)
exp_rows = [{"K": K, "mean_comparisons_per_user_(size-biased)": float((np.bincount(LAB[K]) ** 2).sum() / m - 1),
             "mean_comparisons_per_user_if_balanced": m / K - 1, "global_comparisons_per_user": m - 1} for K in K_GRID]
pd.DataFrame(exp_rows).to_csv(OUT / "task8_per_user_comparisons_by_K.csv", index=False)


# ================================================================== TASK 10: offline vs online
t0 = time.perf_counter(); Zt = user_features_z(M); T_FEAT = time.perf_counter() - t0
off = []
for K in K_GRID:
    t0 = time.perf_counter(); centroids_of(LAB[K], K); t_cen = time.perf_counter() - t0
    t_km = float(KM_TIME.get(K, np.nan))
    d_online = (og.loc[K, "t_online_total_s"] - os_.loc[K, "t_online_total_s"]) / len(targets)        # seconds saved per target user
    d_online_r = (og.loc[K, "t_online_total_s"] - orl.loc[K, "t_online_total_s"]) / len(targets)
    offline_total = T_FEAT + t_km + t_cen
    ap = AP.set_index("K").loc[K]
    off.append({"K": K, "t_features_s": T_FEAT, "t_kmeans_fit_s_(from_Part1)": t_km, "t_centroids_s": t_cen, "offline_clustering_total_s": offline_total,
                "online_per_user_global_s": og.loc[K, "t_online_total_s"] / len(targets),
                "online_per_user_strict_s": os_.loc[K, "t_online_total_s"] / len(targets),
                "online_per_user_relaxed_s": orl.loc[K, "t_online_total_s"] / len(targets),
                "saving_per_user_strict_s": d_online, "saving_per_user_relaxed_s": d_online_r,
                "break_even_users_strict": offline_total / d_online if d_online > 0 else np.inf,
                "break_even_users_relaxed": offline_total / d_online_r if d_online_r > 0 else np.inf,
                "precompute_all_pairs_global_s": T_ALL_GLOBAL, "precompute_all_pairs_cluster_s": ap.cluster_time_s,
                "precompute_cluster_incl_clustering_s": ap.cluster_time_s + offline_total})
OFF = pd.DataFrame(off); OFF.to_csv(OUT / "task10_offline_vs_online_costs.csv", index=False)
print("\nTASK 10: offline preprocessing vs online prediction cost\n", OFF.round(4).T.to_string(header=False))


# ================================================================== PLOTS
def style(ax, xl, yl, t):
    ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(t); ax.grid(alpha=0.3)


fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(TV.K, TV["theoretical_reduction_%"], "o-", label="theoretical pair-count reduction")
ax.plot(TV.K, TV["measured_allpairs_time_reduction_%"], "s--", label="measured all-pairs similarity time reduction")
ax.plot(TV.K, TV["online_time_reduction_strict_%"], "^-.", label="measured online time reduction (strict, 30 targets)")
ax.plot(TV.K, TV["online_time_reduction_relaxed_%"], "v:", label="measured online time reduction (relaxed, 30 targets)")
style(ax, "Number of clusters K", "Reduction vs. global CF (%)", "Theoretical comparison-count reduction vs. measured time reduction"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT / "task6_theory_vs_measured_reduction.png", dpi=300); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
ax[0].bar(range(K_MAIN), np.sort(szm)[::-1], color="tab:blue", edgecolor="black"); ax[0].axhline(m / K_MAIN, c="r", ls="--", label=f"balanced size m/K = {m / K_MAIN:.0f}")
style(ax[0], "Cluster rank (sorted by size)", "Users in cluster", f"Cluster sizes, K = {K_MAIN}"); ax[0].legend()
ax[1].plot(TH.K, TH.C_cluster, "o-", label="actual K-means clusters"); ax[1].plot(TH.K, TH.C_cluster_if_balanced, "s--", label="if clusters were perfectly balanced")
ax[1].set_yscale("log"); style(ax[1], "Number of clusters K", "Within-cluster comparisons (log scale)", "Effect of cluster imbalance on comparison count"); ax[1].legend()
plt.tight_layout(); plt.savefig(OUT / "task8_cluster_imbalance.png", dpi=300); plt.close()

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(MEM.K, MEM.cluster_full_MB, "o-", label="cluster-restricted similarity matrices (full squares)")
ax.axhline(MEM.dense_global_full_MB[0], c="r", ls="--", label=f"dense global matrix ({MEM.dense_global_full_MB[0]:.0f} MB)")
style(ax, "Number of clusters K", "Memory (MB, 64-bit floats)", "Estimated memory for dense similarity storage"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT / "task7_memory_estimates.png", dpi=300); plt.close()

fig, ax = plt.subplots(2, 2, figsize=(12, 8.5))
for meth, c, mk in [("Global CF", "tab:gray", "o"), ("Strict clustering", "tab:green", "s"), ("Boundary-relaxed", "tab:orange", "^")]:
    d = EFF[EFF.method == meth]
    ax[0, 0].plot(d.K, d.MAE_common, marker=mk, c=c, label=meth); ax[0, 1].plot(d["K"], d["coverage_%"], marker=mk, c=c, label=meth)
    ax[1, 0].plot(d.K, d.similarity_computations_online, marker=mk, c=c, label=meth); ax[1, 1].plot(d.K, d.t_online_total_s, marker=mk, c=c, label=meth)
style(ax[0, 0], "K", "MAE on common predicted pairs", "Accuracy vs. K"); style(ax[0, 1], "K", "Coverage (%)", "Coverage vs. K")
style(ax[1, 0], "K", "Similarity computations (30 targets)", "Online similarity computations vs. K"); style(ax[1, 1], "K", "Online time, 30 targets (s)", "Online time vs. K")
for x in ax.ravel(): x.legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT / "task9_effect_of_K.png", dpi=300); plt.close()

fig, ax = plt.subplots(figsize=(8, 5)); x = np.arange(len(OFF)); w = 0.38
ax.bar(x - w / 2, OFF.offline_clustering_total_s, w, label="offline: features + K-means + centroids", color="tab:purple")
ax.bar(x + w / 2, OFF.saving_per_user_strict_s * 1000, w, label="online saving per user, strict (ms)", color="tab:green")
ax.set_xticks(x); ax.set_xticklabels(OFF.K); ax.set_yscale("log")
style(ax, "Number of clusters K", "Seconds (offline)  /  milliseconds (online saving)", "Offline preprocessing cost vs. online saving per user"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(OUT / "task10_offline_vs_online.png", dpi=300); plt.close()



meta = {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
        "platform": platform.platform(), "processor": platform.processor(), "cpu_count": __import__("os").cpu_count(), "seed": dp.SEED,
        "m_users": int(m), "n_items": int(M.n), "train_ratings": int(M.cnt.sum()), "targets": len(targets), "beta": BETA, "k": K_NB, "K_main": K_MAIN,
        "r_boundary": R_BEST, "tau": TAU, "c_near": C_NEAR, "online_reps": ONLINE_REPS, "block_rows": BLOCK, "total_runtime_s": time.perf_counter() - t_load}
json.dump(meta, open(OUT / "run_metadata.json", "w"), indent=2)
print("\nAll outputs saved in", OUT)
print(f"total runtime {meta['total_runtime_s']:.1f} s")
