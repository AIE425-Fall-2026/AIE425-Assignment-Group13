"""
AIE425 - Assignment 1 - Group 13
Section 3 - Part 2: The Missing Neighbor Problem   (Track B)
Author (Member 2): Farida Hashem, 223104137

Tasks 1-9.
Similarity used for ALL methods (consistent convention, spec 7.1):
    mean-centered cosine over co-rated items, user mean = mean of the user's complete TRAINING history,
    discounted with DS = sim * min(|co|, beta)/beta, positive similarities only, top-k eligible neighbours.
Configuration comes from the group: beta and k from Section 2 Part 1 (Member 3) and K from Section 3 Part 1 (Member 3),
both stored in results/shared/group_config.json; the cluster assignments are read from
section3_clustering_cf/kmeans/results/cluster_assignments_all_K.csv.  Fallbacks exist if those files are missing.
Run:  python member2_section3_part2.py
"""
import sys, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent.parent
sys.path.insert(0, str(ROOT / "utils"))
import data_prep as dp
import similarity as sim

OUT = BASE / "results"; OUT.mkdir(exist_ok=True)
K_GRID = [5, 10, 15, 20, 30, 50]
BETA_GRID = [0, 10, 20, 40]          # 0 = no discounting
K_NEIGH = 10                          # neighbourhood size (also the "top-10" of NP@10)
C_NEAR = 3                            # boundary relaxation searches the C_NEAR nearest other clusters
R_GRID = [1, 2, 3, 5]                 # max number of outside-cluster neighbours allowed
TAU = 0.20                            # "highly similar": discounted similarity >= TAU

S = dp.load_split()
uids, iids = dp.full_index(S["train"], S["test"])
M_full = dp.RatingMatrix(S["train"], uids, iids)        # 80 % training  -> final testing
M_sub = dp.RatingMatrix(S["train_sub"], uids, iids)     # 64 % train_sub -> parameter selection
targets = S["targets"]["user_id"].tolist()
t_idx = [M_full.uidx(u) for u in targets]


def eval_pairs(df, M):
    d = df[df.user_id.isin(targets)].copy()
    d["u"] = d.user_id.map(M.u_map); d["i"] = d.item_id.map(M.i_map)
    return d


# ---------------------------------------------------------------- core routines
def global_sims(M, u, beta):
    cand = np.setdiff1d(np.arange(M.m), [u])
    s, co = sim.centered_cosine(M, u, cand)
    return cand, sim.discount(s, co, beta)


def predict_set(M, u, cand, s, items, k):
    """Predict for `items` using only users in `cand` with similarity vector `s` (NaN/<=0 ineligible)."""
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


# ================================================================ STEP 0: provisional beta (validation)
cfg_file = ROOT / "results" / "shared" / "group_config.json"
Ev = eval_pairs(S["val"], M_sub)
rows = []
for beta in BETA_GRID:
    preds = np.full(len(Ev), np.nan)
    for u, g in Ev.groupby("u"):
        cand, s = global_sims(M_sub, u, beta)
        preds[g.index.map(Ev.index.get_loc)] = predict_set(M_sub, u, cand, s, g.i.values, K_NEIGH)
    rows.append({"beta": beta, **metrics(Ev.rating.values, preds)})
beta_tbl = pd.DataFrame(rows); beta_tbl.to_csv(OUT / "step0_beta_selection_validation.csv", index=False)
print("STEP 0 validation sweep (global user-based, mean-centred cosine, k=10):\n", beta_tbl.round(4).to_string(index=False))
BETA = int(beta_tbl.sort_values("MAE").iloc[0].beta)        # lowest validation MAE
group_cfg = json.load(open(cfg_file)) if cfg_file.exists() else {}
BETA = group_cfg.get("beta", BETA); K_NB = group_cfg.get("k", K_NEIGH)
print("Selected beta =", BETA, "(from", "group_config.json" if "beta" in group_cfg else "validation", ")")


# ================================================================ clustering
# The clusters and K come from Member 3 (Section 3 Part 1): section3_clustering_cf/kmeans/results/
#   cluster_assignments_all_K.csv, task4_wcss_silhouette_by_K.csv, task6_selected_K.json  (+ "K" in group_config.json).
# Their K-means follows the lecture slide (random centroid initialisation, Euclidean distance, nearest-centroid assignment,
# mean update, repeat until convergence / max iterations, SSE, 10 random restarts, keep the lowest SSE).  The same algorithm
# is re-implemented below ONLY (a) for the validation phase (clusters must be built from the 64 % train_sub features so that
# no validation rating leaks into the clustering) and (b) as a fallback if Member 3's files are not present.
M3_DIR = ROOT / "section3_clustering_cf" / "kmeans" / "results"
N_INIT, MAX_ITER, TOL = 10, 300, 1e-6


def user_features_z(M):
    """[mean rating, log(1+n), std] from TRAINING ratings, Z-scored with population sigma (same as Member 3)."""
    n = M.cnt; mean = M.mu
    std = np.sqrt(np.maximum(np.asarray(M.R2.sum(axis=1)).ravel() / n - mean ** 2, 0))
    X = np.column_stack([mean, np.log1p(n), std])
    return (X - X.mean(0)) / X.std(0)


def euclid(X, C):
    d2 = (X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None, :]
    return np.sqrt(np.maximum(d2, 0))


def kmeans_slide(X, K, seed=dp.SEED):
    rng = np.random.RandomState(seed); best = None
    for _ in range(N_INIT):                                   # step 8: different random initialisations
        C = X[rng.choice(len(X), K, replace=False)].copy()    # steps 1-2: K random centroids
        for _it in range(MAX_ITER):                           # step 6
            lab = euclid(X, C).argmin(1)                      # steps 3-4: distances, nearest centroid
            newC = np.array([X[lab == k].mean(0) if (lab == k).any() else X[rng.randint(len(X))] for k in range(K)])   # step 5
            shift = np.abs(newC - C).max(); C = newC
            if shift < TOL: break
        D = euclid(X, C); lab = D.argmin(1); sse = float((D[np.arange(len(X)), lab] ** 2).sum())    # step 7
        if best is None or sse < best[2]: best = (lab, C, sse)
    return best


def cluster_val(M, K):
    Z = user_features_z(M); lab, C, sse = kmeans_slide(Z, K)
    return {"labels": lab, "centroids": C, "wcss": sse}


m3_assign = M3_DIR / "cluster_assignments_all_K.csv"
Z_full = user_features_z(M_full)
CL_full = {}
if m3_assign.exists():
    A = pd.read_csv(m3_assign).set_index("user_id").reindex(M_full.user_ids)
    q3 = pd.read_csv(M3_DIR / "task4_wcss_silhouette_by_K.csv").set_index("K") if (M3_DIR / "task4_wcss_silhouette_by_K.csv").exists() else None
    for K in K_GRID:
        lab_ = A[f"cluster_K{K}"].values.astype(int)
        C_ = np.array([Z_full[lab_ == c].mean(0) for c in range(K)])            # centroids = mean of each cluster (slide step 5)
        CL_full[K] = dict(labels=lab_, centroids=C_, wcss=float(q3.WCSS[K]) if q3 is not None else np.nan,
                          sil=float(q3.silhouette[K]) if q3 is not None else np.nan)
    CLUSTER_SOURCE = "Member 3 results (" + str(m3_assign.relative_to(ROOT)) + ")"
else:
    for K in K_GRID:
        lab_, C_, sse = kmeans_slide(Z_full, K); CL_full[K] = dict(labels=lab_, centroids=C_, wcss=sse, sil=np.nan)
    CLUSTER_SOURCE = "recomputed here with the slide-style K-means (Member 3's files not found)"
print("Clusters taken from:", CLUSTER_SOURCE)
kq = pd.DataFrame([{"K": K, "WCSS": v["wcss"], "silhouette": v["sil"], "min_cluster": int(np.bincount(v["labels"]).min()),
                    "max_cluster": int(np.bincount(v["labels"]).max())} for K, v in CL_full.items()])
kq.to_csv(OUT / "clustering_quality_used_for_np.csv", index=False)
print("\nK-means quality (training features):\n", kq.round(3).to_string(index=False))
sel_json = M3_DIR / "task6_selected_K.json"
if "K" in group_cfg:
    K_MAIN, K_SRC = int(group_cfg["K"]), "group_config.json (Member 3's decision)"
elif sel_json.exists():
    K_MAIN, K_SRC = int(json.load(open(sel_json))["K_selected"]), "task6_selected_K.json (Member 3)"
else:
    K_MAIN, K_SRC = int(kq.sort_values("silhouette", ascending=False).iloc[0].K), "highest silhouette (fallback)"
print("Primary K =", K_MAIN, "from", K_SRC)
pd.DataFrame({"user_id": M_full.user_ids, **{f"cluster_K{K}": v["labels"] for K, v in CL_full.items()}}
             ).to_csv(OUT / "cluster_assignments_all_K.csv", index=False)

# ================================================================ global similarities of the targets
Et = eval_pairs(S["test"], M_full)
G = {}
for u in t_idx:
    cand, s = global_sims(M_full, u, BETA)
    full = np.full(M_full.m, np.nan); full[cand] = s
    G[u] = full
print("\nTest requests |E| =", len(Et), " (", Et.user_id.nunique(), "target users )")


def top_neighbors(full, n=10):
    ok = np.where(np.isfinite(full) & (full > 0))[0]
    return ok[np.argsort(-full[ok], kind="stable")[:n]]


# ================================================================ TASKS 1-4: NP@10 for every K
np_rows, np_user_rows = [], []
for K in K_GRID:
    lab = CL_full[K]["labels"]
    for u in t_idx:
        nb = top_neighbors(G[u], 10)
        members = np.where(lab == lab[u])[0]; members = members[members != u]      # C(u) excludes u
        kept = np.intersect1d(nb, members)
        npk = len(kept) / 10.0
        outside_best = np.nanmax(np.where(lab != lab[u], G[u], np.nan)) if (lab != lab[u]).any() else np.nan
        inside = np.where(lab == lab[u], G[u], np.nan); inside[u] = np.nan
        inside_best = np.nanmax(inside) if np.isfinite(inside).any() else np.nan
        np_user_rows.append({"K": K, "user_id": M_full.user_ids[u], "cluster": int(lab[u]), "cluster_size": len(members) + 1,
                             "n_global_neighbors": len(nb), "NP@10": npk, "kept": len(kept), "excluded": len(nb) - len(kept),
                             "neighbor_clusters": str(sorted(set(int(lab[x]) for x in nb))),
                             "candidate_removed_pct": (1 - len(members) / (M_full.m - 1)) * 100,
                             "best_sim_inside": inside_best, "best_sim_outside": outside_best,
                             "outside_beats_inside": bool(outside_best > inside_best)})
npu = pd.DataFrame(np_user_rows); npu.to_csv(OUT / "task3_np10_per_user_all_K.csv", index=False)
npK = npu.groupby("K").agg(avg_NP10=("NP@10", "mean"), std_NP10=("NP@10", "std"), min_NP10=("NP@10", "min"),
                           avg_candidate_removed_pct=("candidate_removed_pct", "mean"),
                           users_outside_beats_inside=("outside_beats_inside", "sum")).reset_index()
npK["random_expectation_NP10"] = 1 - npK.avg_candidate_removed_pct / 100
npK["lift_over_random"] = npK.avg_NP10 / npK.random_expectation_NP10
npK.to_csv(OUT / "task4_np10_average_by_K.csv", index=False)
print("\nTASK 3/4: average NP@10 by K:\n", npK.round(3).to_string(index=False))
npm = npu[npu.K == K_MAIN].drop(columns=["K"]).copy()
npm.to_csv(OUT / "task3_np10_per_user_primaryK.csv", index=False)

# ================================================================ methods on TEST, primary K
lab = CL_full[K_MAIN]["labels"]; cent = CL_full[K_MAIN]["centroids"]


def run_methods(M, E, labels, centroids, r, tau, timed=True, Gs=None):
    """Global / strict cluster / boundary-relaxed predictions. Returns pred frame, cost frame."""
    P = pd.DataFrame({"user_id": E.user_id.values, "item_id": E.item_id.values, "actual": E.rating.values})
    for c in ["pred_global", "pred_strict", "pred_relaxed"]:
        P[c] = np.nan
    cost = []
    pos = {k: i for i, k in enumerate(E.index)}
    for u, g in E.groupby("u"):
        t0 = time.perf_counter()
        cand_g, s_g = global_sims(M, u, BETA); t_sim_g = time.perf_counter() - t0
        t0 = time.perf_counter(); p_g = predict_set(M, u, cand_g, s_g, g.i.values, K_NB); t_pr_g = time.perf_counter() - t0
        # strict cluster: similarities computed ONLY against cluster members
        members = np.where(labels == labels[u])[0]; members = members[members != u]
        t0 = time.perf_counter()
        s_c, co_c = sim.centered_cosine(M, u, members); s_c = sim.discount(s_c, co_c, BETA); t_sim_c = time.perf_counter() - t0
        t0 = time.perf_counter(); p_c = predict_set(M, u, members, s_c, g.i.values, K_NB); t_pr_c = time.perf_counter() - t0
        # boundary-relaxed: members + up to r highly similar users from the C_NEAR nearest other clusters
        t0 = time.perf_counter()
        d = ((centroids - centroids[labels[u]]) ** 2).sum(1); d[labels[u]] = np.inf
        near = np.argsort(d)[:C_NEAR]
        outside = np.where(np.isin(labels, near))[0]
        s_o, co_o = sim.centered_cosine(M, u, outside); s_o = sim.discount(s_o, co_o, BETA)
        okk = np.where(np.isfinite(s_o) & (s_o >= tau))[0]
        pick = outside[okk[np.argsort(-s_o[okk], kind="stable")[:r]]] if r > 0 else np.array([], dtype=int)
        pick_s = s_o[okk[np.argsort(-s_o[okk], kind="stable")[:r]]] if r > 0 else np.array([])
        cand_r = np.concatenate([members, pick]); s_r = np.concatenate([s_c, pick_s]); t_sim_r = time.perf_counter() - t0 + t_sim_c
        t0 = time.perf_counter(); p_r = predict_set(M, u, cand_r, s_r, g.i.values, K_NB); t_pr_r = time.perf_counter() - t0
        for arr, col in [(p_g, "pred_global"), (p_c, "pred_strict"), (p_r, "pred_relaxed")]:
            P.loc[[pos[k] for k in g.index], col] = arr
        cost.append({"user_id": M.user_ids[u], "cluster_size": len(members) + 1,
                     "sims_global": len(cand_g), "sims_strict": len(members), "sims_relaxed": len(members) + len(outside),
                     "outside_searched": len(outside), "outside_added": len(pick),
                     "t_sim_global": t_sim_g, "t_pred_global": t_pr_g, "t_sim_strict": t_sim_c, "t_pred_strict": t_pr_c,
                     "t_sim_relaxed": t_sim_r, "t_pred_relaxed": t_pr_r})
        if Gs is not None and timed:      # consistency check: restricted similarity == global similarity on members
            assert np.allclose(np.nan_to_num(s_c, nan=-9), np.nan_to_num(Gs[u][members], nan=-9)), "cluster sims differ from global"
    return P, pd.DataFrame(cost)


# ================================================================ TASK 8: choose relaxation r on VALIDATION
CL_sub = {K_MAIN: cluster_val(M_sub, K_MAIN)}      # validation phase: clusters built from train_sub features only
Ev = eval_pairs(S["val"], M_sub)
rv = []
for r in [0] + R_GRID:
    Pv, _ = run_methods(M_sub, Ev, CL_sub[K_MAIN]["labels"], CL_sub[K_MAIN]["centroids"], r, TAU, timed=False)
    rv.append({"r_outside": r, **metrics(Pv.actual.values, Pv.pred_relaxed.values),
               "strict_MAE": metrics(Pv.actual.values, Pv.pred_strict.values)["MAE"]})
rv = pd.DataFrame(rv); rv.to_csv(OUT / "task8_relaxation_selection_validation.csv", index=False)
print("\nTASK 8: boundary-relaxation selection on validation (tau=%.2f, c_near=%d, K=%d):\n" % (TAU, C_NEAR, K_MAIN),
      rv.round(4).to_string(index=False))
R_BEST = int(rv[rv.r_outside > 0].sort_values(["MAE", "r_outside"]).iloc[0].r_outside)
print("Selected r =", R_BEST)

# ================================================================ TASKS 5-7, 9 on TEST
P, cost = run_methods(M_full, Et, lab, cent, R_BEST, TAU, timed=True, Gs=G)
P.to_csv(OUT / "predictions_global_strict_relaxed_test.csv", index=False)
cost.to_csv(OUT / "task9_cost_per_user.csv", index=False)
a = P.actual.values
common = P[["pred_global", "pred_strict", "pred_relaxed"]].notna().all(axis=1)
summ = []
for name, col in [("Global CF", "pred_global"), ("Strict clustering", "pred_strict"), ("Boundary-relaxed", "pred_relaxed")]:
    full = metrics(a, P[col].values); cm = metrics(a[common], P.loc[common, col].values)
    summ.append({"method": name, "requested": len(P), "successful": full["n_pred"], "coverage_%": full["coverage"],
                 "MAE_own_subset": full["MAE"], "RMSE_own_subset": full["RMSE"],
                 "common_pairs": int(common.sum()), "MAE_common": cm["MAE"], "RMSE_common": cm["RMSE"]})
summ = pd.DataFrame(summ)
tot = cost.sum(numeric_only=True)
summ["similarity_computations"] = [tot.sims_global, tot.sims_strict, tot.sims_relaxed]
summ["sim_time_s"] = [tot.t_sim_global, tot.t_sim_strict, tot.t_sim_relaxed]
summ["pred_time_s"] = [tot.t_pred_global, tot.t_pred_strict, tot.t_pred_relaxed]
summ["total_time_s"] = summ.sim_time_s + summ.pred_time_s
summ["reduction_in_sims_vs_global_%"] = (1 - summ.similarity_computations / summ.similarity_computations[0]) * 100
summ["time_reduction_vs_global_%"] = (1 - summ.total_time_s / summ.total_time_s[0]) * 100
summ.to_csv(OUT / "task9_strict_vs_relaxed_vs_global_summary.csv", index=False)
print(f"\nTASK 9 (K={K_MAIN}, beta={BETA}, k={K_NB}, r={R_BEST}):\n", summ.round(4).T.to_string(header=False))

# per-user errors
rows = []
for uid, g in P.groupby("user_id"):
    cm = g[["pred_global", "pred_strict", "pred_relaxed"]].notna().all(axis=1)
    f = lambda col, sub: float(np.abs(sub.actual - sub[col]).mean()) if len(sub) and sub[col].notna().any() else np.nan
    gc = g[cm]
    rows.append({"user_id": uid, "n_test": len(g), "cov_global": g.pred_global.notna().mean(), "cov_strict": g.pred_strict.notna().mean(),
                 "cov_relaxed": g.pred_relaxed.notna().mean(), "n_common": int(cm.sum()),
                 "MAE_global_common": f("pred_global", gc), "MAE_strict_common": f("pred_strict", gc),
                 "MAE_relaxed_common": f("pred_relaxed", gc)})
pu = pd.DataFrame(rows).merge(npm[["user_id", "NP@10", "cluster", "cluster_size", "excluded"]], on="user_id")
pu["delta_MAE_strict_minus_global"] = pu.MAE_strict_common - pu.MAE_global_common
pu["delta_MAE_relaxed_minus_strict"] = pu.MAE_relaxed_common - pu.MAE_strict_common
pu.to_csv(OUT / "task6_7_per_user_errors_and_np.csv", index=False)

# TASK 5/6: five lowest NP users, global vs cluster predictions + errors
low5 = pu.sort_values(["NP@10", "user_id"]).head(5)
low5.to_csv(OUT / "task5_6_five_lowest_np_users.csv", index=False)
ex = []
for uid in low5.user_id:
    g = P[(P.user_id == uid) & P.pred_global.notna()].copy()
    g["err_global"] = (g.actual - g.pred_global).abs()
    g["err_strict"] = (g.actual - g.pred_strict).abs()
    g["gap"] = (g.pred_global - g.pred_strict).abs()
    ex.append(g.sort_values("gap", ascending=False, na_position="last").head(3))
pd.concat(ex).to_csv(OUT / "task6_example_item_predictions_lowest_np.csv", index=False)
print("\nTASK 5/6: five lowest-NP users:\n", low5[["user_id", "NP@10", "cluster_size", "cov_global", "cov_strict", "MAE_global_common",
                                               "MAE_strict_common", "MAE_relaxed_common"]].round(3).to_string(index=False))

# TASK 7: is NP associated with error?
v = pu.dropna(subset=["delta_MAE_strict_minus_global", "MAE_strict_common"])
t7 = {"n_users": len(v),
      "spearman_NP_vs_MAE_strict": spearmanr(v["NP@10"], v.MAE_strict_common)[0],
      "p_NP_vs_MAE_strict": spearmanr(v["NP@10"], v.MAE_strict_common)[1],
      "spearman_NP_vs_deltaMAE(strict-global)": spearmanr(v["NP@10"], v.delta_MAE_strict_minus_global)[0],
      "p_NP_vs_deltaMAE": spearmanr(v["NP@10"], v.delta_MAE_strict_minus_global)[1],
      "mean_deltaMAE_lowest_third_NP": v.sort_values("NP@10").head(10).delta_MAE_strict_minus_global.mean(),
      "mean_deltaMAE_highest_third_NP": v.sort_values("NP@10").tail(10).delta_MAE_strict_minus_global.mean(),
      "mean_NP": v["NP@10"].mean()}
# pooled across all K (sensitivity, 6 x 30 observations)
pool = []
for K in K_GRID:
    lb = CL_full[K]["labels"]; Pk = P[["user_id", "item_id", "actual", "pred_global"]].copy()
    sc = np.full(len(Pk), np.nan)
    for u, g in Et.groupby("u"):
        mem = np.where(lb == lb[u])[0]; mem = mem[mem != u]
        s = G[u][mem]
        sc[[list(Et.index).index(i) for i in g.index]] = predict_set(M_full, u, mem, s, g.i.values, K_NB)
    Pk["pred_strictK"] = sc
    for uid, g in Pk.groupby("user_id"):
        c = g.pred_global.notna() & g.pred_strictK.notna()
        if c.sum():
            pool.append({"K": K, "user_id": uid, "cov_strict": g.pred_strictK.notna().mean(),
                         "dMAE": float((g.actual[c] - g.pred_strictK[c]).abs().mean() - (g.actual[c] - g.pred_global[c]).abs().mean())})
pool = pd.DataFrame(pool).merge(npu[["K", "user_id", "NP@10"]], on=["K", "user_id"])
t7["pooled_n"] = len(pool); t7["pooled_spearman_NP_vs_deltaMAE"] = spearmanr(pool["NP@10"], pool.dMAE)[0]
t7["pooled_p"] = spearmanr(pool["NP@10"], pool.dMAE)[1]
pd.DataFrame([t7]).to_csv(OUT / "task7_np_vs_error_association.csv", index=False)
pool.groupby("K").agg(mean_NP=("NP@10", "mean"), mean_deltaMAE=("dMAE", "mean"), mean_cov_strict=("cov_strict", "mean")).reset_index() \
    .to_csv(OUT / "evidence_effect_of_K_on_np_error_coverage.csv", index=False)
print("\nTASK 7:", {k: round(x, 4) if isinstance(x, float) else x for k, x in t7.items()})

#: restoring excluded neighbours: per-user change strict -> relaxed
q37 = pu.dropna(subset=["delta_MAE_relaxed_minus_strict"])
print("\n: users improved by relaxation:", int((q37.delta_MAE_relaxed_minus_strict < -1e-9).sum()),
      "worsened:", int((q37.delta_MAE_relaxed_minus_strict > 1e-9).sum()), "unchanged:",
      int((q37.delta_MAE_relaxed_minus_strict.abs() <= 1e-9).sum()), "of", len(q37))

# concrete example: a cross-cluster pair more similar than the best in-cluster pair
best = npu[(npu.K == K_MAIN) & npu.outside_beats_inside].sort_values("best_sim_outside", ascending=False).head(5)
best.to_csv(OUT / "evidence_outside_neighbor_more_similar.csv", index=False)
print(": targets (K=%d) whose most similar user is OUTSIDE their cluster: %d / 30" % (K_MAIN, int(npm.shape[0] and npu[(npu.K == K_MAIN)].outside_beats_inside.sum())))

# Cluster imbalance information for cost discussion
sizes = np.bincount(lab); pd.DataFrame({"cluster": range(K_MAIN), "size": sizes}).to_csv(OUT / "cluster_sizes_primaryK.csv", index=False)

# ================================================================ PLOTS
fig, ax = plt.subplots(figsize=(10, 5))
d = npm.sort_values("NP@10")
ax.bar(range(len(d)), d["NP@10"], color="tab:blue", edgecolor="black"); ax.set_xticks(range(len(d)))
ax.set_xticklabels(d.user_id.astype(str), rotation=90); ax.axhline(d["NP@10"].mean(), c="r", ls="--", label=f"mean = {d['NP@10'].mean():.2f}")
ax.set_xlabel("Target user ID"); ax.set_ylabel("NP@10"); ax.set_title(f"Neighbor preservation NP@10 per target user (K = {K_MAIN})"); ax.legend()
plt.tight_layout(); plt.savefig(OUT / "np10_per_user.png", dpi=300); plt.close()

fig, ax = plt.subplots(figsize=(7.5, 5))
ax.plot(npK.K, npK.avg_NP10, "o-", label="average NP@10 (measured)")
ax.plot(npK.K, npK.random_expectation_NP10, "s--", label="expected if neighbours were random")
ax.set_xlabel("Number of clusters K"); ax.set_ylabel("Share of global top-10 neighbours kept"); ax.set_title("Neighbor preservation vs. number of clusters")
ax.legend(); plt.tight_layout(); plt.savefig(OUT / "np10_vs_K.png", dpi=300); plt.close()

fig, ax = plt.subplots(figsize=(7.5, 5))
ax.scatter(v["NP@10"], v.delta_MAE_strict_minus_global, s=45, c="tab:purple")
ax.axhline(0, c="k", lw=0.8); ax.set_xlabel("NP@10"); ax.set_ylabel("MAE(strict cluster) - MAE(global), common pairs")
ax.set_title("Does low neighbor preservation mean larger error? (30 target users)")
plt.tight_layout(); plt.savefig(OUT / "np10_vs_error_change.png", dpi=300); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
x = np.arange(3); w = 0.35
ax[0].bar(x, summ.similarity_computations, color=["tab:gray", "tab:green", "tab:orange"]); ax[0].set_xticks(x); ax[0].set_xticklabels(["Global", "Strict", "Relaxed"])
ax[0].set_ylabel("Similarity computations (30 targets)"); ax[0].set_title("Computational cost: similarity computations")
ax[1].bar(x, summ.MAE_common, color=["tab:gray", "tab:green", "tab:orange"]); ax[1].set_xticks(x); ax[1].set_xticklabels(["Global", "Strict", "Relaxed"])
ax[1].set_ylabel("MAE on common predicted pairs"); ax[1].set_title("Prediction accuracy (common pairs)")
lo_ = summ.MAE_common.min() - 0.03; ax[1].set_ylim(lo_, summ.MAE_common.max() + 0.02)
plt.tight_layout(); plt.savefig(OUT / "strict_vs_relaxed_cost_accuracy.png", dpi=300); plt.close()
print("\nAll outputs saved in", OUT)
