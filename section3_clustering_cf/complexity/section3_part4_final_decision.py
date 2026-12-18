"""
AIE425 - Assignment 1 - Group 13
Section 3 - Part 4: Final Engineering Decision   (Track D, whole group)
Authors (whole group): Shahd Eisa, 223105424 (Member 1); Farida Hashem, 223104137 (Member 2); Karim Mohamed, 223104917 (Member 3)

Compares the four candidate configurations on IDENTICAL eligible test pairs (SET U = all test ratings of the 30 target users):
   1. Global user-based CF            (mean-centred cosine, discount beta, k)           -> Section 2 Part 1
   2. Global item-based CF            (adjusted cosine, discount beta_i, k_i)           -> Section 2 Part 2
   3. Strict clustering-based user CF (Member 3's K-means clusters, K from Section 3 Part 1)
   4. Boundary-relaxed clustering CF  (r outside neighbours with DS >= tau from the c_near nearest clusters; Section 3 Part 2)
Reports accuracy (MAE/RMSE on own and on common pairs), coverage, similarity computations, MEASURED runtime, ESTIMATED memory
(64-bit dense matrices) and principal limitations, a paired-bootstrap test of the accuracy differences, and a rule-based
recommendation.  All parameters are read from results/shared/group_config.json (written by the earlier scripts).
Run order: member3_section2_part1.py -> section2_part2_item_based.py -> member3_section3_part1.py -> member2_section3_part2.py -> this file.
"""
import sys, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent.parent
sys.path.insert(0, str(ROOT / "utils"))
import data_prep as dp
import similarity as sim
import item_cf as ic

OUT = BASE / "results"; OUT.mkdir(exist_ok=True)
M3_DIR = ROOT / "section3_clustering_cf" / "kmeans" / "results"
NP_DIR = ROOT / "section3_clustering_cf" / "neighbor_preservation" / "results"
cfg = json.load(open(ROOT / "results" / "shared" / "group_config.json"))
BETA, K_NB, K_CL = int(cfg["beta"]), int(cfg["k"]), int(cfg["K"])
I_BETA, I_K = int(cfg.get("item_beta", 40)), int(cfg.get("item_k", 20))
TAU, C_NEAR, R_OUT = 0.20, 3, 3                      # boundary relaxation (Section 3 Part 2)
f8 = NP_DIR / "task8_relaxation_selection_validation.csv"
if f8.exists():
    d8 = pd.read_csv(f8); d8 = d8[d8.r_outside > 0]; R_OUT = int(d8.sort_values(["MAE", "r_outside"]).iloc[0].r_outside)
print(f"Configuration: user beta={BETA} k={K_NB}; item beta={I_BETA} k={I_K}; K={K_CL}; relaxation r={R_OUT}, tau={TAU}, c_near={C_NEAR}")

# ============================================================ data and clusters
S = dp.load_split(); uids, iids = dp.full_index(S["train"], S["test"]); M = dp.RatingMatrix(S["train"], uids, iids)
targets = S["targets"].user_id.tolist()
E = S["test"][S["test"].user_id.isin(targets)].copy(); E["u"] = E.user_id.map(M.u_map); E["i"] = E.item_id.map(M.i_map); E = E.reset_index(drop=True)
a = E.rating.values; print("SET U requests:", len(E))

n_ = M.cnt; mean_ = M.mu; std_ = np.sqrt(np.maximum(np.asarray(M.R2.sum(axis=1)).ravel() / n_ - mean_ ** 2, 0))
X = np.column_stack([mean_, np.log1p(n_), std_]); Z = (X - X.mean(0)) / X.std(0)


def euclid(A, C):
    return np.sqrt(np.maximum((A ** 2).sum(1)[:, None] - 2 * A @ C.T + (C ** 2).sum(1)[None, :], 0))


A_f = M3_DIR / "cluster_assignments_all_K.csv"
if A_f.exists():                                       # Member 3's clusters (slide-style K-means)
    lab = pd.read_csv(A_f).set_index("user_id").reindex(M.user_ids)[f"cluster_K{K_CL}"].values.astype(int); SRC = "Member 3 clusters"
else:                                                  # fallback: same algorithm, random init, 10 restarts, lowest SSE
    rng = np.random.RandomState(dp.SEED); best = None
    for _ in range(10):
        C = Z[rng.choice(len(Z), K_CL, replace=False)].copy()
        for _it in range(300):
            lb = euclid(Z, C).argmin(1); nC = np.array([Z[lb == k].mean(0) if (lb == k).any() else Z[rng.randint(len(Z))] for k in range(K_CL)])
            sh = np.abs(nC - C).max(); C = nC
            if sh < 1e-6: break
        D = euclid(Z, C); lb = D.argmin(1); sse = (D[np.arange(len(Z)), lb] ** 2).sum()
        if best is None or sse < best[0]: best = (sse, lb)
    lab = best[1]; SRC = "recomputed (fallback)"
cent = np.array([Z[lab == c].mean(0) for c in range(K_CL)]); sizes = np.bincount(lab, minlength=K_CL); print("clusters:", SRC, "sizes", sizes.tolist())
fit_t = float(pd.read_csv(M3_DIR / "task4_wcss_silhouette_by_K.csv").set_index("K").fit_time_s[K_CL]) if (M3_DIR / "task4_wcss_silhouette_by_K.csv").exists() else np.nan


# ============================================================ user-based machinery
def user_sims(u, cand):
    s, co = sim.centered_cosine(M, u, cand); return sim.discount(s, co, BETA), co


def user_predict(u, cand, s, co, items, k):
    elig = np.isfinite(s) & (s > 0); c_, s_, co_ = cand[elig], s[elig], co[elig]
    pos = np.full(M.m, -1); pos[c_] = np.arange(len(c_)); csc = M.Rccsc; out = []
    for it in items:
        lo, hi = csc.indptr[it], csc.indptr[it + 1]; rows, vals = csc.indices[lo:hi], csc.data[lo:hi]; p = pos[rows]; m_ = p >= 0
        if not m_.any(): out.append(np.nan); continue
        rows, vals, p = rows[m_], vals[m_], p[m_]; o = np.lexsort((rows, -co_[p], -s_[p]))[:k]; w = s_[p][o]
        out.append(float(np.clip(M.mu[u] + np.sum(w * vals[o]) / np.sum(w), 1, 5)))
    return np.array(out)


P = pd.DataFrame({"user_id": E.user_id, "item_id": E.item_id, "actual": a})
for c in ["global_user", "global_item", "strict_cluster", "relaxed_cluster"]: P[c] = np.nan
T = {c: {"sim": 0.0, "pred": 0.0, "comps": 0} for c in P.columns[3:]}
for u, g in E.groupby("u"):
    allc = np.setdiff1d(np.arange(M.m), [u]); items = g.i.values
    t0 = time.perf_counter(); s, co = user_sims(u, allc); T["global_user"]["sim"] += time.perf_counter() - t0; T["global_user"]["comps"] += len(allc)
    t0 = time.perf_counter(); P.loc[g.index, "global_user"] = user_predict(u, allc, s, co, items, K_NB); T["global_user"]["pred"] += time.perf_counter() - t0
    mem = np.where(lab == lab[u])[0]; mem = mem[mem != u]
    t0 = time.perf_counter(); sc, coc = user_sims(u, mem); T["strict_cluster"]["sim"] += time.perf_counter() - t0; T["strict_cluster"]["comps"] += len(mem)
    t0 = time.perf_counter(); P.loc[g.index, "strict_cluster"] = user_predict(u, mem, sc, coc, items, K_NB); T["strict_cluster"]["pred"] += time.perf_counter() - t0
    t0 = time.perf_counter(); d = ((cent - cent[lab[u]]) ** 2).sum(1); d[lab[u]] = np.inf; near = np.argsort(d)[:C_NEAR]; outside = np.where(np.isin(lab, near))[0]
    so, coo = user_sims(u, outside); ok = np.where(np.isfinite(so) & (so >= TAU))[0]; pk = ok[np.argsort(-so[ok], kind="stable")[:R_OUT]]
    cr_ = np.concatenate([mem, outside[pk]]); sr = np.concatenate([sc, so[pk]]); cor = np.concatenate([coc, coo[pk]])
    T["relaxed_cluster"]["sim"] += (time.perf_counter() - t0) + T["strict_cluster"]["sim"] * 0; T["relaxed_cluster"]["comps"] += len(mem) + len(outside)
    t0 = time.perf_counter(); P.loc[g.index, "relaxed_cluster"] = user_predict(u, cr_, sr, cor, items, K_NB); T["relaxed_cluster"]["pred"] += time.perf_counter() - t0
# relaxed total similarity time = in-cluster similarity time + cross-cluster search time
T["relaxed_cluster"]["sim"] += T["strict_cluster"]["sim"]

# ============================================================ item-based (on-demand rows, the comparable online cost)
UR = ic.user_rows(M)
for u, g in E.groupby("u"):
    items = g.i.values
    t0 = time.perf_counter(); s_rows, co_rows = ic.item_sim_rows(M, items); T["global_item"]["sim"] += time.perf_counter() - t0; T["global_item"]["comps"] += len(items) * (M.n - 1)
    t0 = time.perf_counter(); s_rows = ic.discount(s_rows, co_rows, I_BETA)
    P.loc[g.index, "global_item"] = [ic.predict_item_based(M, UR, u, it, s_rows[j], co_rows[j], I_K)[0] for j, it in enumerate(items)]; T["global_item"]["pred"] += time.perf_counter() - t0
t0 = time.perf_counter(); SIMI, COI = ic.item_sim_matrix(M); T_OFF_ITEM = time.perf_counter() - t0; DSI = ic.discount(SIMI, COI, I_BETA)
t0 = time.perf_counter(); _ = [ic.predict_item_based(M, UR, u, it, DSI[it], COI[it], I_K)[0] for u, it in zip(E.u, E.i)]; T_ONL_ITEM = time.perf_counter() - t0
del SIMI, COI, DSI

# ============================================================ metrics
names = {"global_user": "Global user-based CF", "global_item": "Global item-based CF", "strict_cluster": "Strict clustering user CF", "relaxed_cluster": "Boundary-relaxed clustering CF"}
common = P[list(names)].notna().all(axis=1).values


def met(a_, p_):
    ok = np.isfinite(p_); e = a_[ok] - p_[ok]; return {"successful": int(ok.sum()), "coverage_%": 100 * ok.mean(), "MAE": np.abs(e).mean(), "RMSE": np.sqrt((e ** 2).mean())}


m_, n_it = M.m, M.n
full_user = m_ * (m_ - 1) // 2; full_cl = int(sum(s_ * (s_ - 1) // 2 for s_ in sizes)); full_item = n_it * (n_it - 1) // 2
near_sz = [int(sizes[np.argsort(np.where(np.arange(K_CL) == c, np.inf, ((cent - cent[c]) ** 2).sum(1)))[:C_NEAR]].sum()) for c in range(K_CL)]
full_relax = full_cl + int(sum(sizes[c] * near_sz[c] for c in range(K_CL)))
mem = {"global_user": m_ ** 2 * 8, "global_item": n_it ** 2 * 8, "strict_cluster": int((sizes.astype(np.int64) ** 2).sum()) * 8,
       "relaxed_cluster": int((sizes.astype(np.int64) ** 2).sum() + (sizes * near_sz).sum()) * 8}
lim = {"global_user": "Similarity of a user to all m-1 users computed per request; cost grows with m; sparse overlaps give noisy similarity.",
       "global_item": "Needs an n x n item matrix or per-item rows; weak for rarely rated items and users with few items; offline matrix must be refreshed.",
       "strict_cluster": "Clusters built from mean/activity/std do not follow taste: most true neighbours are excluded (NP@10 low); coverage can drop.",
       "relaxed_cluster": "Extra cross-cluster search erodes the saving; needs centroid search and tuning of r, tau, c_near; benefit not guaranteed."}
rows = []
for c, nm in names.items():
    own, cm = met(a, P[c].values), met(a[common], P.loc[common, c].values)
    rows.append({"configuration": nm, "requested": len(P), "successful": own["successful"], "coverage_%": own["coverage_%"], "MAE_own": own["MAE"], "RMSE_own": own["RMSE"],
                 "MAE_common": cm["MAE"], "RMSE_common": cm["RMSE"], "common_pairs": int(common.sum()),
                 "similarity_computations_online": T[c]["comps"], "sim_time_s": T[c]["sim"], "pred_time_s": T[c]["pred"], "online_runtime_s": T[c]["sim"] + T[c]["pred"],
                 "ms_per_request": 1000 * (T[c]["sim"] + T[c]["pred"]) / len(P),
                 "theoretical_full_population_computations": {"global_user": full_user, "global_item": full_item, "strict_cluster": full_cl, "relaxed_cluster": full_relax}[c],
                 "est_dense_memory_MB": mem[c] / 1e6, "principal_limitation": lim[c]})
tab = pd.DataFrame(rows)
tab["offline_cost_s"] = [0.0, T_OFF_ITEM, fit_t, fit_t]       # K-means fit / item matrix build (measured)
# scenario B: similarities precomputed offline -> online cost = prediction only.  Offline cost: item matrix measured; user-side values are
# ESTIMATED by extrapolating the measured per-target similarity time to all m users (+ K-means fit for the clustered variants)
per_target = {c: T[c]["sim"] / len(targets) for c in names}
tab["offline_precompute_s_est"] = [per_target["global_user"] * M.m, T_OFF_ITEM, per_target["strict_cluster"] * M.m + fit_t, per_target["relaxed_cluster"] * M.m + fit_t]
tab["online_runtime_if_precomputed_s"] = [T["global_user"]["pred"], T_ONL_ITEM, T["strict_cluster"]["pred"], T["relaxed_cluster"]["pred"]]
tab.to_csv(OUT / "part4_comparison_table.csv", index=False)
print("\nFINAL COMPARISON (identical 30-user test pairs):\n", tab.drop(columns="principal_limitation").round(4).T.to_string(header=False))
print(f"\nItem-based with a precomputed matrix: offline build {T_OFF_ITEM:.2f}s (all {full_item:,} pairs, {mem['global_item'] / 1e6:.0f} MB); online prediction for the {len(P)} requests {T_ONL_ITEM:.3f}s")
pd.DataFrame({"user_id": P.user_id, "item_id": P.item_id, "actual": a, **{c: P[c] for c in names}}).to_csv(OUT / "part4_predictions.csv", index=False)

# ============================================================ paired bootstrap of accuracy differences (common pairs, seed 425)
rng = np.random.RandomState(dp.SEED); err = {c: np.abs(a[common] - P.loc[common, c].values) for c in names}; idx = rng.randint(0, common.sum(), (2000, common.sum()))
best_c = min(names, key=lambda c: err[c].mean()); rows = []
for c in names:
    for ref in [best_c, "global_user"]:
        if c == ref: continue
        diff = (err[c][idx] - err[ref][idx]).mean(1); rows.append({"config": names[c], "reference": names[ref], "MAE_diff": err[c].mean() - err[ref].mean(), "CI95_low": np.quantile(diff, 0.025), "CI95_high": np.quantile(diff, 0.975),
                                                                  "significant": bool(np.quantile(diff, 0.025) > 0 or np.quantile(diff, 0.975) < 0)})
bs = pd.DataFrame(rows); bs.to_csv(OUT / "part4_bootstrap_mae_differences.csv", index=False); print("\nPaired bootstrap (2000 resamples) of MAE differences:\n", bs.round(4).to_string(index=False))

# ============================================================ rule-based recommendation
acc = tab[tab["coverage_%"] >= 99].copy(); acc["name"] = acc.configuration
best_row = acc.sort_values("MAE_common").iloc[0]
ok_names = []
for c, nm in names.items():
    if nm == best_row.configuration: ok_names.append(nm); continue
    r = bs[(bs.config == nm) & (bs.reference == best_row.configuration)]
    if len(r) and (not r.significant.iloc[0] or r.MAE_diff.iloc[0] <= 0): ok_names.append(nm)
cand = tab[tab.configuration.isin(ok_names) & (tab["coverage_%"] >= 99)].sort_values("online_runtime_s"); rec = cand.iloc[0]
recB = tab[tab.configuration.isin(ok_names) & (tab["coverage_%"] >= 99)].sort_values("online_runtime_if_precomputed_s").iloc[0]
cheapest = tab.sort_values("online_runtime_s").iloc[0]; most_acc = tab.sort_values("MAE_common").iloc[0]
rule = ("Rule: keep configurations with coverage >= 99 %; the most accurate one (lowest MAE on common pairs) is the reference; every configuration whose MAE is NOT significantly "
        "worse than the reference (paired bootstrap 95 % CI) is acceptable; among the acceptable ones choose the lowest measured online runtime.")
json.dump({"recommended_on_demand_scenario": rec.configuration, "recommended_precomputed_scenario": recB.configuration, "rule": rule, "acceptable": ok_names, "cheapest": cheapest.configuration, "most_accurate": most_acc.configuration}, open(OUT / "part4_recommendation.json", "w"), indent=2)
print("\n" + rule + "\nACCEPTABLE:", ok_names, "\nRECOMMENDED (similarities computed on demand):", rec.configuration, "| RECOMMENDED (similarities precomputed offline):", recB.configuration)

g = tab.set_index("configuration")
md = [f"# Section 3 Part 4 - decision support (auto-generated numbers; edit the wording for the report)\n", rule + "\n",
      f"**Recommended by the rule - similarities computed on demand: {rec.configuration}; similarities precomputed offline: {recB.configuration}.**  Cheapest online (on demand): {cheapest.configuration}.  Most accurate: {most_acc.configuration}.\n",
      f"Precomputed scenario: online time per request {1000 * recB.online_runtime_if_precomputed_s / len(P):.3f} ms, offline build {recB.offline_precompute_s_est:.1f} s ({recB.configuration}).\n",
      "## Three quantitative findings for: 'Is the computationally cheapest solution necessarily the most appropriate?'\n",
      f"1. Accuracy: the cheapest configuration ({cheapest.configuration}) has MAE {cheapest.MAE_common:.4f} versus {most_acc.MAE_common:.4f} for the most accurate ({most_acc.configuration}); "
      f"difference {cheapest.MAE_common - most_acc.MAE_common:+.4f} (95 % CI in part4_bootstrap_mae_differences.csv).",
      f"2. Coverage: {cheapest.configuration} answers {cheapest['coverage_%']:.2f} % of requests versus {g.loc['Global user-based CF', 'coverage_%']:.2f} % for global user-based CF.",
      f"3. Absolute saving: the cheapest configuration needs {cheapest.ms_per_request:.2f} ms per request versus {g.loc['Global user-based CF', 'ms_per_request']:.2f} ms for global user-based CF "
      f"({100 * (1 - cheapest.online_runtime_s / g.loc['Global user-based CF', 'online_runtime_s']):.0f} % less time) - a fraction of a millisecond per recommendation request on this dataset, i.e. the absolute saving per user is negligible.",
      f"4. Computations vs time: strict clustering removes {100 * (1 - g.loc['Strict clustering user CF', 'similarity_computations_online'] / g.loc['Global user-based CF', 'similarity_computations_online']):.1f} % of similarity computations but "
      f"{100 * (1 - g.loc['Strict clustering user CF', 'online_runtime_s'] / g.loc['Global user-based CF', 'online_runtime_s']):.1f} % of measured time (fixed costs of slicing and prediction).",
      f"5. Memory: dense global user matrix {g.loc['Global user-based CF', 'est_dense_memory_MB']:.0f} MB, item matrix {g.loc['Global item-based CF', 'est_dense_memory_MB']:.0f} MB, "
      f"cluster-restricted {g.loc['Strict clustering user CF', 'est_dense_memory_MB']:.0f} MB.\n",
      "## Dataset-specific versus general (to be argued in the report)\n",
      "* Dataset-specific: dense-ish MovieLens 1M (95.5 % sparse, 6,040 users, 3,706 items), only 30 target users, k and beta values, absence of a cold-start problem, ratings 1-5 with strong positivity.",
      "* Likely to generalise: raw cosine rewards tiny overlaps; discounting by co-rating count is needed; clusters built from rating statistics do not preserve taste neighbours; "
      "theoretical comparison reductions overstate time savings; cost drivers shift to user count m versus item count n."]
(OUT / "part4_decision_support.md").write_text("\n".join(md)); print("\n".join(md))

# ============================================================ plot
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3)); lbl = ["Global\nuser", "Global\nitem", "Strict\ncluster", "Relaxed\ncluster"]; col = ["tab:gray", "tab:purple", "tab:green", "tab:orange"]
ax[0].bar(lbl, tab.MAE_common, color=col); ax[0].set_ylim(tab.MAE_common.min() - 0.03, tab.MAE_common.max() + 0.02); ax[0].set_title("MAE on common pairs (lower is better)")
ax[1].bar(lbl, tab.online_runtime_s, color=col); ax[1].set_title("Measured online runtime, 30 users (s)")
ax[2].bar(lbl, tab.similarity_computations_online, color=col); ax[2].set_title("Similarity computations (30 users)"); ax[2].set_yscale("log")
plt.tight_layout(); plt.savefig(OUT / "part4_accuracy_vs_cost.png", dpi=300); plt.close(); print("\nSaved to", OUT)
