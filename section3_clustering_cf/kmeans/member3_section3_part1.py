"""
AIE425 - Assignment 1 - Group 13
Section 3 - Part 1: Clustering Quality Versus Recommendation Quality   (Track C)
Author (Member 3): Karim Mohamed, 223104917

K-means follows the lecture slide "Practical K-means for CF" step by step:
  Step 1  determine K
  Step 2  randomly initialise K centroids (K distinct random user vectors)
  Step 3  Euclidean distance from every user to every centroid (distance matrix)
  Step 4  assign each user to the nearest centroid (minimum distance)
  Step 5  new centroid = mean of each cluster
  Step 6  repeat 3-5 until centroids stabilise (convergence) or MAX_ITER reached
  Step 7  measure within-cluster SSE (= WCSS)
  Step 8  repeat 2-7 with different random initialisations, keep the lowest SSE

Tasks 1-10.  Features come from TRAINING ratings only (80 % portion):
    X_u = [mean rating, log(1 + n_u), std of ratings],  Z-score with population sigma.
Run:  python member3_section3_part1.py      (needs utils/data_prep.py and utils/similarity.py)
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
N_INIT = 10          # Step 8: number of different random initialisations
MAX_ITER = 300       # Step 6: maximum number of iterations
TOL = 1e-6           # Step 6: convergence = largest centroid movement below TOL
BETA_GRID = [0, 10, 20, 40]
K_NB = 10            # neighbourhood size used by global and clustered CF alike

# =====================================================================================
# K-MEANS, exactly the slide's steps
# =====================================================================================
def euclid_distance_matrix(X, C):
    """Step 3: Euclidean distance between every object and every centroid (N x K)."""
    d2 = (X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None, :]
    return np.sqrt(np.maximum(d2, 0))


def kmeans_once(X, K, rng):
    # Step 2: random initialisation = K distinct randomly chosen data points
    C = X[rng.choice(len(X), K, replace=False)].copy()
    for it in range(1, MAX_ITER + 1):
        D = euclid_distance_matrix(X, C)               # Step 3
        lab = D.argmin(1)                              # Step 4
        newC = C.copy()
        for k in range(K):                             # Step 5
            pts = X[lab == k]
            newC[k] = pts.mean(0) if len(pts) else X[rng.randint(len(X))]   # empty cluster -> re-seed
        shift = np.abs(newC - C).max(); C = newC
        if shift < TOL:                                # Step 6: convergence
            break
    D = euclid_distance_matrix(X, C); lab = D.argmin(1)
    sse = float((D[np.arange(len(X)), lab] ** 2).sum())   # Step 7: within-cluster SSE
    return lab, C, sse, it


def kmeans_slide(X, K, seed=dp.SEED, n_init=N_INIT):
    rng = np.random.RandomState(seed)
    best, log = None, []
    for run in range(n_init):                          # Step 8: different random initialisations
        lab, C, sse, it = kmeans_once(X, K, rng)
        log.append({"K": K, "init": run, "iterations": it, "SSE": sse, "hit_max_iter": it == MAX_ITER})
        if best is None or sse < best[2]:
            best = (lab, C, sse)
    return best[0], best[1], best[2], log             # keep the clustering with the lowest SSE


def silhouette_full(X, lab, chunk=1000):
    """Exact silhouette over ALL users (chunked distance computation)."""
    ks = np.unique(lab); onehot = (lab[:, None] == ks[None, :]).astype(float); cnt = onehot.sum(0)
    own = np.searchsorted(ks, lab); s = np.zeros(len(X))
    for a in range(0, len(X), chunk):
        D = euclid_distance_matrix(X[a:a + chunk], X)          # chunk x N
        sums = D @ onehot
        idx = np.arange(len(D)); o = own[a:a + chunk]
        intra = sums[idx, o] / np.maximum(cnt[o] - 1, 1)
        other = sums / cnt[None, :]; other[idx, o] = np.inf
        b = other.min(1)
        s[a:a + chunk] = np.where(cnt[o] == 1, 0.0, (b - intra) / np.maximum(np.maximum(intra, b), 1e-12))
    return float(s.mean()), s


# =====================================================================================
# Data, features (Tasks 1-2)
# =====================================================================================
S = dp.load_split()
uids, iids = dp.full_index(S["train"], S["test"])
M = dp.RatingMatrix(S["train"], uids, iids)               # 80 % training portion
M_sub = dp.RatingMatrix(S["train_sub"], uids, iids)       # 64 % for beta selection
targets = S["targets"]["user_id"].tolist(); t_idx = [M.uidx(u) for u in targets]

n_u = M.cnt
mean_u = M.mu
std_u = np.sqrt(np.maximum(np.asarray(M.R2.sum(axis=1)).ravel() / n_u - mean_u ** 2, 0))   # population std
X_raw = np.column_stack([mean_u, np.log1p(n_u), std_u])                                     # Task 1
mu_f, sd_f = X_raw.mean(0), X_raw.std(0)                                                    # Task 2 (training only, ddof=0)
Z = (X_raw - mu_f) / sd_f
pd.DataFrame({"user_id": M.user_ids, "mean_rating": mean_u, "n_ratings": n_u.astype(int), "log1p_n": X_raw[:, 1],
              "rating_std": std_u, "z_mean": Z[:, 0], "z_log1p_n": Z[:, 1], "z_std": Z[:, 2]}).to_csv(OUT / "task1_2_user_features.csv", index=False)
pd.DataFrame({"feature": ["mean rating", "log(1+n)", "rating std"], "mu": mu_f, "sigma": sd_f}).to_csv(OUT / "task2_zscore_parameters.csv", index=False)
print("Users clustered:", len(Z), "| z-score check (mean, std):", Z.mean(0).round(6), Z.std(0).round(6))

# =====================================================================================
# Tasks 3-5: K-means for every K, WCSS, silhouette, sizes, elbow & silhouette curves
# =====================================================================================
RES, logs, size_rows = {}, [], []
for K in K_GRID:
    t0 = time.perf_counter()
    lab, C, sse, lg = kmeans_slide(Z, K); fit_t = time.perf_counter() - t0
    sil, s_i = silhouette_full(Z, lab)
    sz = np.bincount(lab, minlength=K)
    RES[K] = dict(lab=lab, C=C, wcss=sse, sil=sil, s_i=s_i, fit_time=fit_t, sizes=sz)
    logs += lg
    size_rows += [{"K": K, "cluster": c, "n_users": int(sz[c])} for c in range(K)]
    print(f"K={K:2d}  WCSS={sse:10.2f}  silhouette={sil:.4f}  sizes min/median/max={sz.min()}/{int(np.median(sz))}/{sz.max()}  fit={fit_t:.1f}s")
pd.DataFrame(logs).to_csv(OUT / "task3_kmeans_restarts_log.csv", index=False)
pd.DataFrame(size_rows).to_csv(OUT / "task4_cluster_sizes_all_K.csv", index=False)
q = pd.DataFrame([{"K": K, "WCSS": v["wcss"], "silhouette": v["sil"], "min_cluster": int(v["sizes"].min()),
                   "median_cluster": float(np.median(v["sizes"])), "max_cluster": int(v["sizes"].max()),
                   "imbalance_max_over_mean": v["sizes"].max() / v["sizes"].mean(), "fit_time_s": v["fit_time"]} for K, v in RES.items()])
q.to_csv(OUT / "task4_wcss_silhouette_by_K.csv", index=False)
pd.DataFrame({"user_id": M.user_ids, **{f"cluster_K{K}": v["lab"] for K, v in RES.items()}}).to_csv(OUT / "cluster_assignments_all_K.csv", index=False)

fig, ax = plt.subplots(figsize=(7, 4.8)); ax.plot(q.K, q.WCSS, "o-", c="tab:blue")
ax.set_xlabel("Number of clusters K"); ax.set_ylabel("WCSS (within-cluster sum of squares)"); ax.set_title("Elbow curve")
plt.tight_layout(); plt.savefig(OUT / "task5_elbow_curve.png", dpi=300); plt.close()
fig, ax = plt.subplots(figsize=(7, 4.8)); ax.plot(q.K, q.silhouette, "s-", c="tab:green")
ax.set_xlabel("Number of clusters K"); ax.set_ylabel("Mean silhouette score"); ax.set_title("Silhouette score versus K")
plt.tight_layout(); plt.savefig(OUT / "task5_silhouette_curve.png", dpi=300); plt.close()

# =====================================================================================
# Task 6: select K with elbow (max distance to chord) and silhouette; explain disagreement
# =====================================================================================
x = (q.K - q.K.min()) / (q.K.max() - q.K.min()); y = (q.WCSS - q.WCSS.min()) / (q.WCSS.max() - q.WCSS.min())
chord = np.abs((y.iloc[-1] - y.iloc[0]) * x - (x.iloc[-1] - x.iloc[0]) * y + x.iloc[-1] * y.iloc[0] - y.iloc[-1] * x.iloc[0]) \
        / np.hypot(y.iloc[-1] - y.iloc[0], x.iloc[-1] - x.iloc[0])
K_ELBOW = int(q.K.iloc[int(np.argmax(chord.values))]); K_SIL = int(q.K.iloc[int(q.silhouette.idxmax())])
sil_el, sil_best = float(q.set_index("K").silhouette[K_ELBOW]), float(q.silhouette.max())
K_SEL = K_ELBOW if sil_el >= 0.90 * sil_best else K_SIL      # rule: elbow K unless its silhouette is >10 % below the best
sel = {"K_elbow": K_ELBOW, "K_silhouette": K_SIL, "silhouette_at_elbow": sil_el, "best_silhouette": sil_best, "K_selected": K_SEL,
       "rule": "K_elbow if silhouette(K_elbow) >= 0.90*max silhouette else K_silhouette",
       "agree": K_ELBOW == K_SIL}
json.dump(sel, open(OUT / "task6_selected_K.json", "w"), indent=2)
print("\nTASK 6:", sel)

# =====================================================================================
# Task 7: characterise clusters (selected K)
# =====================================================================================
lab = RES[K_SEL]["lab"]; C_sel = RES[K_SEL]["C"]
df = pd.DataFrame({"cluster": lab, "mean_rating": mean_u, "n_ratings": n_u, "rating_std": std_u})
prof = df.groupby("cluster").agg(n_users=("cluster", "size"), avg_mean_rating=("mean_rating", "mean"), avg_n_ratings=("n_ratings", "mean"),
                                 median_n_ratings=("n_ratings", "median"), avg_rating_std=("rating_std", "mean")).reset_index()
q1m, q3m = np.quantile(mean_u, [0.25, 0.75]); q1n, q3n = np.quantile(n_u, [0.25, 0.75]); q1s, q3s = np.quantile(std_u, [0.25, 0.75])
lvl = lambda v, a, b, names: names[0] if v < a else (names[2] if v > b else names[1])
prof["label"] = [f"{lvl(r.avg_mean_rating, q1m, q3m, ['strict', 'moderate', 'generous'])} / "
                 f"{lvl(r.avg_n_ratings, q1n, q3n, ['light', 'average', 'heavy'])}-activity / "
                 f"{lvl(r.avg_rating_std, q1s, q3s, ['narrow-spread', 'medium-spread', 'wide-spread'])}" for r in prof.itertuples()]
prof.to_csv(OUT / "task7_cluster_profiles_selectedK.csv", index=False)
print("\nTASK 7: cluster profiles (K=%d)\n" % K_SEL, prof.round(3).to_string(index=False))

fig, ax = plt.subplots(figsize=(9, 4.8)); ax.bar(prof.cluster.astype(str), prof.n_users, color="tab:blue", edgecolor="black")
ax.set_xlabel("Cluster"); ax.set_ylabel("Users"); ax.set_title(f"Cluster sizes (K = {K_SEL})"); plt.tight_layout(); plt.savefig(OUT / "task7_cluster_sizes.png", dpi=300); plt.close()
fig, ax = plt.subplots(figsize=(7.5, 5.5)); sc = ax.scatter(mean_u, np.log1p(n_u), c=lab, s=5, cmap="tab20")
ax.set_xlabel("Mean rating"); ax.set_ylabel("log(1 + number of ratings)"); ax.set_title(f"Users coloured by cluster (K = {K_SEL})")
plt.tight_layout(); plt.savefig(OUT / "task7_cluster_scatter.png", dpi=300); plt.close()

# =====================================================================================
# Tasks 8-10: mean-centred cosine user-based CF  global vs within-cluster
# =====================================================================================
def global_sims(Mx, u, beta):
    cand = np.setdiff1d(np.arange(Mx.m), [u]); s, co = sim.centered_cosine(Mx, u, cand)
    return cand, sim.discount(s, co, beta)


def predict_set(Mx, u, cand, s, items, k):
    elig = np.isfinite(s) & (s > 0); cand, s = cand[elig], s[elig]
    sub = Mx.Rccsc[cand].tocsc() if len(cand) else None
    out = []
    for it in items:
        if sub is None: out.append(np.nan); continue
        lo, hi = sub.indptr[it], sub.indptr[it + 1]; rows, vals = sub.indices[lo:hi], sub.data[lo:hi]
        if len(rows) == 0: out.append(np.nan); continue
        ss = s[rows]; o = np.argsort(-ss, kind="stable")[:k]
        out.append(float(np.clip(Mx.mu[u] + np.sum(ss[o] * vals[o]) / np.sum(ss[o]), 1, 5)))
    return np.array(out)


def metrics(a, p):
    ok = np.isfinite(p)
    if ok.sum() == 0: return dict(n_pred=0, coverage=0.0, MAE=np.nan, RMSE=np.nan)
    e = a[ok] - p[ok]
    return dict(n_pred=int(ok.sum()), coverage=float(ok.mean() * 100), MAE=float(np.abs(e).mean()), RMSE=float(np.sqrt((e ** 2).mean())))


def pairs_of(df_, Mx):
    d = df_[df_.user_id.isin(targets)].copy(); d["u"] = d.user_id.map(Mx.u_map); d["i"] = d.item_id.map(Mx.i_map); return d.reset_index(drop=True)


# discount threshold: group config if present, else validation sweep (global CF, k = 10)
cfg_path = ROOT / "results" / "shared" / "group_config.json"
cfg = json.load(open(cfg_path)) if cfg_path.exists() else {}
Ev = pairs_of(S["val"], M_sub); rows = []
for beta in BETA_GRID:
    pr = np.full(len(Ev), np.nan)
    for u, g in Ev.groupby("u"):
        cand, s = global_sims(M_sub, u, beta); pr[g.index] = predict_set(M_sub, u, cand, s, g.i.values, K_NB)
    rows.append({"beta": beta, **metrics(Ev.rating.values, pr)})
bt = pd.DataFrame(rows); bt.to_csv(OUT / "task9_beta_selection_validation.csv", index=False)
BETA = int(cfg.get("beta", bt.sort_values("MAE").iloc[0].beta)); K_NB = int(cfg.get("k", K_NB))
print("\nBeta sweep (validation):\n", bt.round(4).to_string(index=False), "\nUsing beta =", BETA, "k =", K_NB)

Et = pairs_of(S["test"], M); a_all = Et.rating.values
Gs = {}
for u in t_idx:
    cand, s = global_sims(M, u, BETA); f = np.full(M.m, np.nan); f[cand] = s; Gs[u] = f
pred_g = np.full(len(Et), np.nan)
for u, g in Et.groupby("u"):
    cand = np.setdiff1d(np.arange(M.m), [u]); pred_g[g.index] = predict_set(M, u, cand, Gs[u][cand], g.i.values, K_NB)

acc, cmp_rows = {}, []
for K in K_GRID:                                   # strict within-cluster CF for every K (sims restricted to cluster members)
    lb = RES[K]["lab"]; pc = np.full(len(Et), np.nan)
    for u, g in Et.groupby("u"):
        mem = np.where(lb == lb[u])[0]; mem = mem[mem != u]
        pc[g.index] = predict_set(M, u, mem, Gs[u][mem], g.i.values, K_NB)
    acc[K] = pc
    com = np.isfinite(pc) & np.isfinite(pred_g)
    m_c, m_g = metrics(a_all, pc), metrics(a_all, pred_g)
    cmp_rows.append({"K": K, "silhouette": RES[K]["sil"], "WCSS": RES[K]["wcss"], "coverage_cluster_%": m_c["coverage"], "MAE_cluster": m_c["MAE"],
                     "RMSE_cluster": m_c["RMSE"], "MAE_cluster_common": metrics(a_all[com], pc[com])["MAE"],
                     "MAE_global_common": metrics(a_all[com], pred_g[com])["MAE"], "RMSE_cluster_common": metrics(a_all[com], pc[com])["RMSE"],
                     "RMSE_global_common": metrics(a_all[com], pred_g[com])["RMSE"], "common_pairs": int(com.sum())})
cmp_df = pd.DataFrame(cmp_rows); cmp_df["delta_MAE_cluster_minus_global"] = cmp_df.MAE_cluster_common - cmp_df.MAE_global_common
cmp_df.to_csv(OUT / "task9_accuracy_vs_K_table.csv", index=False)
print("\nTASK 9 / (strict within-cluster CF vs global CF on the 30 targets, beta=%d, k=%d):\n" % (BETA, K_NB), cmp_df.round(4).to_string(index=False))
r_sil = spearmanr(cmp_df.silhouette, cmp_df.MAE_cluster_common)[0]
print("Spearman(silhouette, MAE_cluster) over K:", round(r_sil, 3), "| K with best silhouette:", K_SIL,
      "| K with lowest cluster MAE:", int(cmp_df.sort_values('MAE_cluster_common').iloc[0].K))

# Task 10: cost at the selected K (similarity computations + measured time, 30 targets)
cost, pr_c = [], np.full(len(Et), np.nan); pr_g2 = np.full(len(Et), np.nan)
for u, g in Et.groupby("u"):
    t0 = time.perf_counter(); cand, s = global_sims(M, u, BETA); ts_g = time.perf_counter() - t0
    t0 = time.perf_counter(); pr_g2[g.index] = predict_set(M, u, cand, s, g.i.values, K_NB); tp_g = time.perf_counter() - t0
    mem = np.where(lab == lab[u])[0]; mem = mem[mem != u]
    t0 = time.perf_counter(); sc, co = sim.centered_cosine(M, u, mem); sc = sim.discount(sc, co, BETA); ts_c = time.perf_counter() - t0
    t0 = time.perf_counter(); pr_c[g.index] = predict_set(M, u, mem, sc, g.i.values, K_NB); tp_c = time.perf_counter() - t0
    assert np.allclose(np.nan_to_num(sc, nan=-9), np.nan_to_num(Gs[u][mem], nan=-9))      # restricted == global on members
    cost.append({"user_id": M.user_ids[u], "cluster": int(lab[u]), "cluster_size": len(mem) + 1, "sims_global": len(cand), "sims_cluster": len(mem),
                 "t_sim_global": ts_g, "t_pred_global": tp_g, "t_sim_cluster": ts_c, "t_pred_cluster": tp_c})
cost = pd.DataFrame(cost); cost.to_csv(OUT / "task10_cost_per_target_selectedK.csv", index=False)
com = np.isfinite(pr_c) & np.isfinite(pr_g2); tot = cost.sum(numeric_only=True)
final = pd.DataFrame([
    {"method": "Global user-based CF", **metrics(a_all, pr_g2), "MAE_common": metrics(a_all[com], pr_g2[com])["MAE"], "RMSE_common": metrics(a_all[com], pr_g2[com])["RMSE"],
     "similarity_computations": tot.sims_global, "sim_time_s": tot.t_sim_global, "pred_time_s": tot.t_pred_global},
    {"method": f"Clustering-based CF (K={K_SEL})", **metrics(a_all, pr_c), "MAE_common": metrics(a_all[com], pr_c[com])["MAE"], "RMSE_common": metrics(a_all[com], pr_c[com])["RMSE"],
     "similarity_computations": tot.sims_cluster, "sim_time_s": tot.t_sim_cluster, "pred_time_s": tot.t_pred_cluster}])
final["total_time_s"] = final.sim_time_s + final.pred_time_s
final["requested"] = len(Et); final["kmeans_offline_fit_s"] = [0.0, RES[K_SEL]["fit_time"]]
final.to_csv(OUT / "task9_10_global_vs_clustered_selectedK.csv", index=False)
print(f"\nTASK 9/10 (K={K_SEL}):\n", final.round(4).T.to_string(header=False))
pd.DataFrame({"user_id": Et.user_id, "item_id": Et.item_id, "actual": a_all, "pred_global": pr_g2, "pred_cluster_selectedK": pr_c}).to_csv(OUT / "task9_predictions_selectedK.csv", index=False)

# =====================================================================================
# evidence
# =====================================================================================
q32, q33 = [], []
for u in t_idx:
    mem = np.where(lab == lab[u])[0]; mem = mem[mem != u]; out_ = np.where(lab != lab[u])[0]
    pr, co = sim.pearson(M, u, mem); ok = np.isfinite(pr) & (co >= 10)
    cc = Gs[u]
    q32.append({"user_id": M.user_ids[u], "cluster": int(lab[u]), "members_with_pearson(co>=10)": int(ok.sum()),
                "share_negative_pearson": float((pr[ok] < 0).mean()) if ok.any() else np.nan,
                "min_pearson": float(np.nanmin(pr[ok])) if ok.any() else np.nan})
    inn, outn = cc[mem], cc[out_]
    q33.append({"user_id": M.user_ids[u], "mean_sim_in_cluster": float(np.nanmean(inn)), "mean_sim_out_cluster": float(np.nanmean(outn)),
                "share_positive_in": float(np.nanmean(inn > 0)), "share_positive_out": float(np.nanmean(outn > 0))})
q32, q33 = pd.DataFrame(q32), pd.DataFrame(q33)
q32.to_csv(OUT / "evidence_negative_pearson_within_cluster.csv", index=False); q33.to_csv(OUT / "evidence_similarity_in_vs_out_of_cluster.csv", index=False)
print("\n: mean share of in-cluster users (>=10 co-ratings) with NEGATIVE Pearson:", round(q32.share_negative_pearson.mean(), 3), "| most negative:", round(q32.min_pearson.min(), 3))
print(": mean DS-similarity in-cluster %.4f vs out-of-cluster %.4f" % (q33.mean_sim_in_cluster.mean(), q33.mean_sim_out_cluster.mean()))

#: compact/well-separated clusters vs CF quality (per cluster)
sil_i = RES[K_SEL]["s_i"]; err_rows = []
for c in range(K_SEL):
    members = np.where(lab == c)[0]
    compact = float(np.sqrt(((Z[members] - C_sel[c]) ** 2).sum(1)).mean())
    users_c = [u for u in t_idx if lab[u] == c]
    msk = Et.u.isin(users_c).values & np.isfinite(pr_c)
    err_rows.append({"cluster": c, "n_users": len(members), "mean_dist_to_centroid": compact, "mean_silhouette": float(sil_i[members].mean()),
                     "targets_in_cluster": len(users_c), "test_pairs": int(msk.sum()),
                     "MAE_cluster_CF": float(np.abs(a_all[msk] - pr_c[msk]).mean()) if msk.any() else np.nan})
q34 = pd.DataFrame(err_rows); q34.to_csv(OUT / "evidence_compactness_vs_cf_error.csv", index=False)
v = q34.dropna(subset=["MAE_cluster_CF"])
print("\n per-cluster table:\n", q34.round(3).to_string(index=False))
if len(v) > 2: print("Spearman(mean silhouette, MAE) across clusters with targets:", round(spearmanr(v.mean_silhouette, v.MAE_cluster_CF)[0], 3), "n =", len(v))

# accuracy vs silhouette plot
fig, ax = plt.subplots(figsize=(7.5, 4.8)); ax2 = ax.twinx()
ax.plot(cmp_df.K, cmp_df.silhouette, "s-", c="tab:green", label="silhouette"); ax2.plot(cmp_df.K, cmp_df.MAE_cluster_common, "o--", c="tab:red", label="MAE (cluster CF)")
ax2.axhline(cmp_df.MAE_global_common.iloc[0], c="grey", ls=":", label="MAE (global CF)")
ax.set_xlabel("K"); ax.set_ylabel("Silhouette", color="tab:green"); ax2.set_ylabel("MAE", color="tab:red"); ax.set_title("Clustering quality vs recommendation quality")
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, loc="center right")
plt.tight_layout(); plt.savefig(OUT / "evidence_silhouette_vs_mae.png", dpi=300); plt.close()

# share the decision with the other scripts (Member 2's Section 3 Part 2 reads this file)
cfg.update({"K": K_SEL}); cfg.setdefault("beta", BETA); cfg.setdefault("k", K_NB)
cfg_path.parent.mkdir(parents=True, exist_ok=True); json.dump(cfg, open(cfg_path, "w"), indent=2)
print("\nSaved all outputs in", OUT, "| wrote K =", K_SEL, "to", cfg_path)
