"""
AIE425 - Assignment 1 - Group 13
Section 2 - Part 2: Item-Based CF - Reliability and Prediction Stability   (Track D, whole group)
Authors (whole group): Shahd Eisa, 223105424 (Member 1); Farida Hashem, 223104137 (Member 2); Karim Mohamed, 223104917 (Member 3)

Case study 1: adjusted cosine and item relationships (20 target items, top-10 lists, predictions, comparison with the best
              user-based method of Part 1, explanation of differences).
Case study 2: item-based significance weighting (beta in {5,10,20,40}), neighbour replacement, accuracy/coverage, popular vs rare.
Deliverables: consolidated comparison of raw cosine / mean-centred cosine / Pearson / adjusted cosine (with and without
significance weighting) on IDENTICAL test pairs, and an evidence-based recommendation of similarity measure, beta and k.
Supporting evidence is printed and saved to results/evidence_item_based.txt.

Equations: see utils/item_cf.py (adjusted cosine, DS = s*min(|U_ij|,beta)/beta, prediction mu_u + weighted deviations) and
utils/similarity.py (user-based).  Selection of beta and k uses VALIDATION data (fit on train_sub); final numbers use TEST data
(fit on the 80 % training portion).  Test sets:
   SET T = every test rating of the 20 target items;   SET U = every test rating of the 30 target users (shared by all parts).
Run:  python section2_part2_item_based.py     (run member3_section2_part1.py first so the user-based results/config exist)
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
import item_cf as ic

OUT = BASE / "results"; OUT.mkdir(exist_ok=True)
UB_DIR = ROOT / "section2_neighborhood_cf" / "user_based" / "results"
BETAS, KS, TOPN = [0, 5, 10, 20, 40], [5, 10, 20, 40], 10
EV = []


def log(*a):
    s = " ".join(str(x) for x in a); print(s); EV.append(s)


# ============================================================ data
S = dp.load_split()
uids, iids = dp.full_index(S["train"], S["test"])
M_t, M_v = dp.RatingMatrix(S["train"], uids, iids), dp.RatingMatrix(S["train_sub"], uids, iids)
targets_u = S["targets"].user_id.tolist(); act = dict(zip(S["targets"].user_id, S["targets"].activity_group))
cfg_path = ROOT / "results" / "shared" / "group_config.json"; cfg = json.load(open(cfg_path)) if cfg_path.exists() else {}
UB_BETA, UB_K, UB_METHOD = int(cfg.get("beta", 20)), int(cfg.get("k", 20)), "mc_cosine"
titles = {}
mv = ROOT / "dataset" / "movies.dat"
if mv.exists():
    for line in open(mv, encoding="latin-1"):
        p = line.rstrip("\n").split("::"); titles[int(p[0])] = p[1]

# ---- 20 target items: 10 frequently + 10 infrequently rated (among items with >=20 training and >=5 test ratings)
tr_cnt = M_t.cnt_item = np.asarray(M_t.B.sum(axis=0)).ravel()
te = S["test"].assign(i=lambda d: d.item_id.map(M_t.i_map)); te_cnt = np.bincount(te.i, minlength=M_t.n)
elig = np.where((tr_cnt >= 20) & (te_cnt >= 5))[0]
q1, q2 = np.quantile(tr_cnt[elig], [1 / 3, 2 / 3]); rng = np.random.RandomState(dp.SEED)
freq = rng.choice(elig[tr_cnt[elig] > q2], 10, replace=False); rare = rng.choice(elig[tr_cnt[elig] <= q1], 10, replace=False)
T_items = np.concatenate([freq, rare]); grp_of = {int(i): ("frequent" if i in set(freq) else "infrequent") for i in T_items}
ti = pd.DataFrame({"item_id": M_t.item_ids[T_items], "title": [titles.get(int(x), "") for x in M_t.item_ids[T_items]], "group": [grp_of[int(i)] for i in T_items],
                   "train_ratings": tr_cnt[T_items].astype(int), "test_ratings": te_cnt[T_items], "mean_rating": [float(M_t.R[:, i].sum() / tr_cnt[i]) for i in T_items]})
ti.to_csv(OUT / "case1_task2_target_items.csv", index=False)
log("TASK 2: 20 target items selected (tercile cut-offs on training count: %.0f / %.0f); frequent items have %d-%d, infrequent %d-%d training ratings"
    % (q1, q2, tr_cnt[freq].min(), tr_cnt[freq].max(), tr_cnt[rare].min(), tr_cnt[rare].max()))


def pairs(df, M, items=None, users=None):
    d = df[(df.item_id.isin(M.item_ids[items]) if items is not None else False) | (df.user_id.isin(users) if users is not None else False)].copy()
    d["u"] = d.user_id.map(M.u_map); d["i"] = d.item_id.map(M.i_map); return d.reset_index(drop=True)


E = pairs(S["test"], M_t, T_items, targets_u)
E["inT"] = E.i.isin(T_items); E["inU"] = E.user_id.isin(targets_u)
V = pairs(S["val"], M_v, T_items, targets_u); V["inU"] = V.user_id.isin(targets_u)
log(f"Test pairs: SET T = {int(E.inT.sum())}, SET U = {int(E.inU.sum())}, union = {len(E)};  validation pairs (union) = {len(V)}")

# ============================================================ item similarity matrices
t0 = time.perf_counter(); SIM_T, CO_T = ic.item_sim_matrix(M_t); T_BUILD = time.perf_counter() - t0
SIM_V, CO_V = ic.item_sim_matrix(M_v)
UR_T, UR_V = ic.user_rows(M_t), ic.user_rows(M_v)
RAW_T, RAWCO_T = ic.item_sim_matrix(M_t, centered=False)       # only for
log(f"Item-item adjusted cosine matrix: {M_t.n}x{M_t.n}, built in {T_BUILD:.2f}s, defined entries {np.isfinite(SIM_T).mean() * 100:.1f}%")


def metrics(a, p):
    ok = np.isfinite(p)
    if ok.sum() == 0: return dict(n_pred=0, coverage=0.0, MAE=np.nan, RMSE=np.nan)
    e = a[ok] - p[ok]
    return dict(n_pred=int(ok.sum()), coverage=float(ok.mean() * 100), MAE=float(np.abs(e).mean()), RMSE=float(np.sqrt((e ** 2).mean())))


def run_item(M, UR, SIM, CO, Ep, beta, ks, keep_nb=None):
    DS = ic.discount(SIM, CO, beta); out = {k: (np.full(len(Ep), np.nan), np.zeros(len(Ep), dtype=int)) for k in ks}; nbs = [None] * len(Ep)
    for j, (u, i) in enumerate(zip(Ep.u.values, Ep.i.values)):
        ptr, ind, dat = UR; items, dev = ind[ptr[u]:ptr[u + 1]], dat[ptr[u]:ptr[u + 1]]
        ss = DS[i, items]; ok = np.isfinite(ss) & (ss > 0) & (items != i)
        if not ok.any(): continue
        items_, dev_, ss_ = items[ok], dev[ok], ss[ok]; order = np.lexsort((items_, -CO[i, items_], -ss_))
        for k in ks:
            o = order[:k]; out[k][0][j] = float(np.clip(M.mu[u] + np.sum(ss_[o] * dev_[o]) / np.sum(ss_[o]), 1, 5)); out[k][1][j] = len(o)
            if keep_nb == k: nbs[j] = (tuple(items_[o]), float(ss_[o].mean()), float(CO[i, items_[o]].mean()))
    return out, nbs


# ============================================================ validation selection for item-based (beta then k)
rows = []
for b in BETAS:
    res, _ = run_item(M_v, UR_V, SIM_V, CO_V, V, b, KS)
    for k in KS: rows.append({"beta": b, "k": k, **metrics(V.rating.values, res[k][0])})
vt = pd.DataFrame(rows); vt.to_csv(OUT / "item_validation_grid.csv", index=False)
d = vt[vt.k == 10]; d = d[d.coverage >= 0.95 * d.coverage.max()]; I_BETA = int(d.sort_values(["MAE", "RMSE"]).iloc[0].beta)
d = vt[vt.beta == I_BETA]; I_K = int(d[d.MAE <= d.MAE.min() * 1.005].sort_values("k").iloc[0].k)
log(f"\nItem-based selection on validation data: beta = {I_BETA}, k = {I_K}\n" + vt[vt.k == 10].pivot_table(index="beta", values=["MAE", "RMSE", "coverage"]).round(4).to_string())

# ============================================================ test grid (item-based adjusted cosine) on SET T / SET U
TG = {}; NBS = {}
rows = []
for b in BETAS:
    res, nbs = run_item(M_t, UR_T, SIM_T, CO_T, E, b, KS, keep_nb=I_K); TG[b] = res; NBS[b] = nbs
    for k in KS:
        for nm, msk in [("T", E.inT.values), ("U", E.inU.values)]:
            rows.append({"set": nm, "beta": b, "k": k, **metrics(E.rating.values[msk], res[k][0][msk])})
tg = pd.DataFrame(rows); tg.to_csv(OUT / "item_test_grid_T_and_U.csv", index=False)

# ============================================================ user-based best configuration (from Part 1) on the same pairs
def user_predict(M, u, s, co, items, k):
    elig = np.isfinite(s) & (s > 0); csc = M.Rccsc; out, used, msim = [], [], []
    for it in items:
        lo, hi = csc.indptr[it], csc.indptr[it + 1]; rows_, vals = csc.indices[lo:hi], csc.data[lo:hi]; m_ = elig[rows_]
        rows_, vals = rows_[m_], vals[m_]
        if len(rows_) == 0: out.append(np.nan); used.append(0); msim.append(np.nan); continue
        o = np.lexsort((rows_, -co[rows_], -s[rows_]))[:k]; w = s[rows_][o]
        out.append(float(np.clip(M.mu[u] + np.sum(w * vals[o]) / np.sum(w), 1, 5))); used.append(len(o)); msim.append(float(w.mean()))
    return np.array(out), np.array(used), np.array(msim)


def user_sims(M, u, method="mc_cosine", beta=0):
    cand = np.setdiff1d(np.arange(M.m), [u])
    if method == "raw_cosine": s, co = sim.raw_cosine(M, u, cand), sim.co_counts(M, u, cand)
    elif method == "pearson": s, co = sim.pearson(M, u, cand)
    else: s, co = sim.centered_cosine(M, u, cand)
    s_, c_ = np.full(M.m, np.nan), np.zeros(M.m); s_[cand], c_[cand] = sim.discount(s, co, beta), co; return s_, c_


t0 = time.perf_counter()
pu = np.full(len(E), np.nan); un = np.zeros(len(E), dtype=int); um = np.full(len(E), np.nan)
for u, g in E.groupby("u"):
    s, co = user_sims(M_t, u, UB_METHOD, UB_BETA); pu[g.index], un[g.index], um[g.index] = user_predict(M_t, u, s, co, g.i.values, UB_K)
T_UB = time.perf_counter() - t0
log(f"\nBest user-based method from Part 1: mean-centred cosine, beta={UB_BETA}, k={UB_K} (computed for {E.u.nunique()} users in {T_UB:.1f}s)")

# ============================================================ CASE STUDY 1
log("\n" + "=" * 90 + "\nCASE STUDY 1: adjusted cosine and item relationships")
rows, lists = [], []
for i in T_items:
    s, co = SIM_T[i], CO_T[i]; fin = np.isfinite(s)
    rows.append({"item_id": int(M_t.item_ids[i]), "group": grp_of[int(i)], "eligible_candidates": int(fin.sum()), "positive_candidates": int((s[fin] > 0).sum()),
                 "median_common_raters": float(np.median(co[fin])), "max_similarity": float(np.nanmax(s)), "share_of_candidates_with_co_le_5": float((co[fin] <= 5).mean())})
    for r, j in enumerate(ic.top_items(s, co, TOPN), 1):
        lists.append({"target_item": int(M_t.item_ids[i]), "group": grp_of[int(i)], "rank": r, "neighbor_item": int(M_t.item_ids[j]), "title": titles.get(int(M_t.item_ids[j]), ""),
                      "adjusted_cosine": s[j], "common_raters": int(co[j]), "neighbor_mean_rating": float(M_t.R[:, j].sum() / max(tr_cnt[j], 1))})
t3 = pd.DataFrame(rows); t3.to_csv(OUT / "case1_task3_similarity_to_candidates.csv", index=False); tl = pd.DataFrame(lists); tl.to_csv(OUT / "case1_task4_top10_lists.csv", index=False)
log("TASK 3/4: similarity to eligible candidates (mean over target items by group):\n" + t3.groupby("group")[["eligible_candidates", "median_common_raters", "max_similarity", "share_of_candidates_with_co_le_5"]].mean().round(3).to_string())
log("Top-10 neighbours: median common raters of the listed pairs by group:", tl.groupby("group").common_raters.median().to_dict(), "| mean similarity:", tl.groupby("group").adjusted_cosine.mean().round(3).to_dict())

# TASK 5-6: predictions and comparison with the best user-based method (identical eligible pairs)
def cmp_rows(label, p_item, p_user, mask):
    com = mask & np.isfinite(p_item) & np.isfinite(p_user); a = E.rating.values
    return {"set": label, "requested": int(mask.sum()), "item_successful": int((mask & np.isfinite(p_item)).sum()), "item_coverage_%": 100 * (mask & np.isfinite(p_item)).sum() / mask.sum(),
            "user_successful": int((mask & np.isfinite(pu)).sum()), "user_coverage_%": 100 * (mask & np.isfinite(p_user)).sum() / mask.sum(), "common_pairs": int(com.sum()),
            "item_MAE_common": metrics(a[com], p_item[com])["MAE"], "item_RMSE_common": metrics(a[com], p_item[com])["RMSE"],
            "user_MAE_common": metrics(a[com], p_user[com])["MAE"], "user_RMSE_common": metrics(a[com], p_user[com])["RMSE"],
            "item_MAE_own": metrics(a[mask], p_item[mask])["MAE"], "user_MAE_own": metrics(a[mask], p_user[mask])["MAE"]}


p_i0, p_ib = TG[0][I_K][0], TG[I_BETA][I_K][0]
c6 = pd.DataFrame([{"item_config": nm, **cmp_rows(sn, p, pu, m)} for nm, p in [("adjusted cosine, no discount", p_i0), (f"adjusted cosine, beta={I_BETA}", p_ib)]
                   for sn, m in [("T (20 target items)", E.inT.values), ("U (30 target users)", E.inU.values), ("T union U", np.ones(len(E), bool))]])
c6.to_csv(OUT / "case1_task6_item_vs_best_user_based.csv", index=False)
log(f"\nTASK 5/6: item-based (k={I_K}) vs user-based (mean-centred cosine, beta={UB_BETA}, k={UB_K}):\n" + c6.round(4).T.to_string(header=False))

# TASK 7-8: pairs where the two methods differ substantially and why
a = E.rating.values; com = np.isfinite(p_ib) & np.isfinite(pu)
nbi = NBS[I_BETA]; dfd = pd.DataFrame({"user_id": E.user_id, "item_id": E.item_id, "actual": a, "pred_item": p_ib, "pred_user": pu})[com].copy()
dfd["abs_diff"] = (dfd.pred_item - dfd.pred_user).abs(); dfd["err_item"] = (a[com] - dfd.pred_item).abs(); dfd["err_user"] = (a[com] - dfd.pred_user).abs()
ustd = np.sqrt(np.maximum(np.asarray(M_t.R2.sum(axis=1)).ravel() / M_t.cnt - M_t.mu ** 2, 0))
uu, ii = E.u.values[com], E.i.values[com]; idx_c = np.where(com)[0]
dfd["user_mean"] = M_t.mu[uu]; dfd["user_std"] = ustd[uu]; dfd["user_n"] = M_t.cnt[uu].astype(int); dfd["item_n"] = tr_cnt[ii].astype(int)
dfd["n_item_neighbors"] = TG[I_BETA][I_K][1][com]; dfd["item_nb_mean_sim"] = [nbi[j][1] if nbi[j] else np.nan for j in idx_c]; dfd["item_nb_mean_co"] = [nbi[j][2] if nbi[j] else np.nan for j in idx_c]
dfd["n_user_neighbors"] = un[com]; dfd["user_nb_mean_sim"] = um[com]
dfd["user_deviation_from_global_mean"] = (dfd.user_mean - M_t.mu.mean()).abs()
big = dfd[dfd.abs_diff >= 1.0].sort_values("abs_diff", ascending=False); dfd.sort_values("abs_diff", ascending=False).head(200).to_csv(OUT / "case1_task7_largest_differences.csv", index=False)
log(f"\nTASK 7: pairs predicted by both: {len(dfd)}; |item - user| >= 1.0 for {len(big)} pairs ({len(big) / len(dfd) * 100:.1f}%); mean abs difference {dfd.abs_diff.mean():.3f}")
log(big.head(6)[["user_id", "item_id", "actual", "pred_item", "pred_user", "user_mean", "user_std", "item_n", "n_item_neighbors", "n_user_neighbors"]].round(2).to_string(index=False))
feats = ["user_std", "user_deviation_from_global_mean", "user_n", "item_n", "n_item_neighbors", "item_nb_mean_co", "item_nb_mean_sim", "n_user_neighbors", "user_nb_mean_sim"]
cr = pd.DataFrame([{"feature": f, "spearman_with_abs_diff": spearmanr(dfd[f], dfd.abs_diff, nan_policy="omit")[0]} for f in feats]); cr.to_csv(OUT / "case1_task8_attribution_correlations.csv", index=False)
log("TASK 8: Spearman correlation of |item - user| difference with candidate explanatory factors:\n" + cr.round(3).to_string(index=False))
z = lambda c: (dfd[c] - dfd[c].mean()) / dfd[c].std()
dfd["z_user_behavior"] = np.maximum(z("user_std").abs(), z("user_deviation_from_global_mean").abs())
dfd["z_item_overlap"] = np.maximum((-z("item_n")).clip(lower=0), (-z("item_nb_mean_co")).clip(lower=0).fillna(0))
dfd["z_neighborhood"] = np.maximum((-z("n_item_neighbors")).clip(lower=0), (-z("n_user_neighbors")).clip(lower=0))
dfd["dominant_factor"] = dfd[["z_user_behavior", "z_item_overlap", "z_neighborhood"]].idxmax(axis=1).map({"z_user_behavior": "user rating behaviour", "z_item_overlap": "item overlap", "z_neighborhood": "neighbourhood composition"})
top = dfd.sort_values("abs_diff", ascending=False).head(50); top.to_csv(OUT / "case1_task8_top50_attribution.csv", index=False)
log("Dominant factor among the 50 largest differences (heuristic: largest z-score among the three groups):", top.dominant_factor.value_counts().to_dict())

# ============================================================ CASE STUDY 2
log("\n" + "=" * 90 + "\nCASE STUDY 2: item-based significance weighting")
Nco = CO_T[np.ix_(T_items, np.arange(M_t.n))]; fin = np.isfinite(SIM_T[T_items])
log("TASK 1: common raters for each (target item, candidate) pair: quantiles q10/q50/q90 =", np.quantile(Nco[fin], [0.1, 0.5, 0.9]).tolist(), "; share with < beta common raters:",
    {b: round(float((Nco[fin] < b).mean()), 3) for b in BETAS[1:]})
rep = []
for b in BETAS[1:]:
    DS = ic.discount(SIM_T[T_items], CO_T[T_items], b)
    for r_, i in enumerate(T_items):
        a0 = set(ic.top_items(SIM_T[i], CO_T[i], TOPN)); a1 = set(ic.top_items(DS[r_], CO_T[i], TOPN))
        rep.append({"beta": b, "item_id": int(M_t.item_ids[i]), "group": grp_of[int(i)], "pct_replaced": 100 * (len(a0) - len(a0 & a1)) / max(len(a0), 1),
                    "mean_common_raters_before": float(CO_T[i, list(a0)].mean()), "mean_common_raters_after": float(CO_T[i, list(a1)].mean())})
rep = pd.DataFrame(rep); rep.to_csv(OUT / "case2_task3_neighbors_replaced_per_item.csv", index=False)
rg = rep.groupby(["beta", "group"])[["pct_replaced", "mean_common_raters_before", "mean_common_raters_after"]].mean().reset_index(); rg.to_csv(OUT / "case2_task3_replacement_by_group.csv", index=False)
log("TASK 2/3: % of top-10 similar items replaced after discounting, and mean common raters of the lists:\n" + rg.round(2).to_string(index=False))
c24 = tg[tg.k == I_K].copy(); c24.to_csv(OUT / "case2_task4_accuracy_coverage_by_beta.csv", index=False)
log(f"TASK 4: accuracy and coverage by beta (test, k={I_K}):\n" + c24.pivot_table(index="beta", columns="set", values=["MAE", "RMSE", "coverage"]).round(4).to_string())
# TASK 6: popular vs infrequent items (SET T pairs)
gr = []
for gname in ["frequent", "infrequent"]:
    msk = E.i.map(lambda x: grp_of.get(int(x), "")).values == gname
    for b in BETAS: gr.append({"group": gname, "beta": b, "test_pairs": int(msk.sum()), **metrics(a[msk], TG[b][I_K][0][msk])})
gr = pd.DataFrame(gr); gr.to_csv(OUT / "case2_task6_popular_vs_rare.csv", index=False)
log("TASK 6: effect of discounting for frequently vs infrequently rated target items:\n" + gr.pivot_table(index="beta", columns="group", values=["MAE", "coverage"]).round(4).to_string())
for gname in ["frequent", "infrequent"]:
    d0 = gr[(gr.group == gname) & (gr.beta == 0)].MAE.iloc[0]; db = gr[(gr.group == gname) & (gr.beta == I_BETA)].MAE.iloc[0]
    log(f"   {gname}: MAE {d0:.4f} -> {db:.4f} (change {db - d0:+.4f}) at beta={I_BETA}")

# ============================================================ evidence
log("\n" + "=" * 90 + "\nadjusted (user-mean-centred) vs raw item cosine, same prediction rule, k=%d, SET T union U, no discount" % I_K)
res_raw, _ = run_item(M_t, UR_T, RAW_T, RAWCO_T, E, 0, [I_K])
q29 = pd.DataFrame([{"similarity": "adjusted cosine (user-centred)", **metrics(a, p_i0)}, {"similarity": "raw item cosine (no centring)", **metrics(a, res_raw[I_K][0])}]); q29.to_csv(OUT / "evidence_adjusted_vs_raw_item_cosine.csv", index=False)
log(q29.round(4).to_string(index=False))
imean = np.asarray(M_t.R.sum(axis=0)).ravel() / np.maximum(tr_cnt, 1)
DSb = ic.discount(SIM_T[T_items], CO_T[T_items], I_BETA); rows210 = []
for r_, i in enumerate(T_items):                                   # top-10 lists AFTER discounting (the reliable ones)
    for j in ic.top_items(DSb[r_], CO_T[i], TOPN):
        rows210.append({"target_item": int(M_t.item_ids[i]), "neighbor_item": int(M_t.item_ids[j]), "adjusted_cosine": SIM_T[i, j], "common_raters": int(CO_T[i, j]),
                        "mean_rating_target": imean[i], "mean_rating_neighbor": imean[j], "mean_gap": abs(imean[i] - imean[j])})
q210 = pd.DataFrame(rows210); q210 = q210[(q210.adjusted_cosine >= 0.3) & (q210.common_raters >= 20)].sort_values("mean_gap", ascending=False)
q210.to_csv(OUT / "evidence_positive_similarity_different_means.csv", index=False)
log(f" discounted top-10 pairs with adjusted cosine >= 0.3 and >= 20 common raters: {len(q210)}; of these |mean-rating difference| >= 0.5 for {int((q210.mean_gap >= 0.5).sum())}. Largest gaps:\n" +
    q210.head(4).round(3).to_string(index=False))

# stability: top-10 lists fitted on train_sub vs on the full training portion
st_item = np.mean([len(set(ic.top_items(SIM_V[i], CO_V[i], TOPN)) & set(ic.top_items(SIM_T[i], CO_T[i], TOPN))) / TOPN for i in T_items])
DSV, DST = ic.discount(SIM_V, CO_V, I_BETA), ic.discount(SIM_T, CO_T, I_BETA)
st_item_b = np.mean([len(set(ic.top_items(DSV[i], CO_V[i], TOPN)) & set(ic.top_items(DST[i], CO_T[i], TOPN))) / TOPN for i in T_items]); del DSV, DST
STAB = {}


def top10_set(s, c):
    idx = np.where(np.isfinite(s) & (s > 0))[0]
    return set(idx[np.lexsort((idx, -c[idx], -s[idx]))][:TOPN])


for m in ["raw_cosine", "mc_cosine", "pearson"]:
    base = {}
    for uid in targets_u:
        u = M_t.uidx(uid); base[uid] = (user_sims(M_t, u, m, 0), user_sims(M_v, u, m, 0))
    for b in BETAS:
        o = [len(top10_set(sim.discount(s1, c1, b), c1) & top10_set(sim.discount(s2, c2, b), c2)) / TOPN for (s1, c1), (s2, c2) in base.values()]
        STAB[(m, b)] = float(np.mean(o))
STAB[("adjusted_cosine", 0)], STAB[("adjusted_cosine", I_BETA)] = float(st_item), float(st_item_b)
log("\nneighbour stability (mean share of the top-10 list unchanged when the model is refitted on 64 % vs 80 % of the data):",
    {f"{k[0]} beta={k[1]}": round(v, 3) for k, v in STAB.items()})
ib_u = pd.DataFrame({"user_id": E.user_id, "actual": a, "pi": p_ib, "pu": pu})[E.inU.values]
peru = ib_u.groupby("user_id").apply(lambda g: pd.Series({"n": len(g), "MAE_item": np.nanmean(np.abs(g.actual - g.pi)), "MAE_user": np.nanmean(np.abs(g.actual - g.pu))})).reset_index()
peru["item_minus_user"] = peru.MAE_item - peru.MAE_user; peru["activity"] = peru.user_id.map(act); peru.to_csv(OUT / "evidence_per_user_mae_item_vs_user.csv", index=False)
log(f" per-user (SET U): item-based worse than user-based for {int((peru.item_minus_user > 0).sum())} of {len(peru)} users; worst cases:\n" + peru.sort_values("item_minus_user", ascending=False).head(4).round(3).to_string(index=False))
mU = E.inU.values
log(" SET U: item-based coverage %.2f%% MAE(own subset) %.4f | user-based coverage %.2f%% MAE(own subset) %.4f" %
    (100 * np.isfinite(p_ib[mU]).mean(), metrics(a[mU], p_ib[mU])["MAE"], 100 * np.isfinite(pu[mU]).mean(), metrics(a[mU], pu[mU])["MAE"]))

# ============================================================ consolidated comparison on SET U (deliverable)
log("\n" + "=" * 90 + "\nCONSOLIDATED COMPARISON (SET U = identical 30-user test pairs; all methods)")
rows = []; nU = int(mU.sum()); idxU = np.where(mU)[0]
# sim cost: user-based on demand for the 30 targets; measured similarity time per method
tcost = {}
for m in ["raw_cosine", "mc_cosine", "pearson"]:
    t0 = time.perf_counter(); [user_sims(M_t, M_t.uidx(x), m, 0) for x in targets_u]; tcost[m] = time.perf_counter() - t0
UBdir_best = pd.read_csv(UB_DIR / "section2_part1_best_configurations.csv") if (UB_DIR / "section2_part1_best_configurations.csv").exists() else None
gridT = pd.read_csv(UB_DIR / "grid_test_all_configs.csv") if (UB_DIR / "grid_test_all_configs.csv").exists() else None
gridV = pd.read_csv(UB_DIR / "grid_validation_all_configs.csv") if (UB_DIR / "grid_validation_all_configs.csv").exists() else None
n_items_U = E[mU].i.nunique()
if UBdir_best is not None:
    for _, r in UBdir_best.iterrows():
        for b in sorted({0, int(r.beta)}):
            t = gridT[(gridT.method == r.method) & (gridT.beta == b) & (gridT.k == r.k)].iloc[0]; v = gridV[(gridV.method == r.method) & (gridV.beta == b) & (gridV.k == r.k)].iloc[0]
            rows.append({"family": "user-based", "similarity": r.method, "beta": b, "k": int(r.k), "val_MAE": v.MAE, "test_MAE": t.MAE, "test_RMSE": t.RMSE, "coverage_%": t.coverage,
                         "neighbor_stability_top10": STAB[(r.method, b)], "similarity_computations": len(targets_u) * (M_t.m - 1), "sim_time_s": tcost[r.method]})
for b in sorted({0, I_BETA}):
    pI = TG[b][I_K][0]; vres, _ = run_item(M_v, UR_V, SIM_V, CO_V, V, b, [I_K]); mv_ = V.inU.values
    t0 = time.perf_counter(); items_u = E[mU].i.unique(); ic.item_sim_rows(M_t, items_u); t_od = time.perf_counter() - t0
    rows.append({"family": "item-based", "similarity": "adjusted_cosine", "beta": b, "k": I_K, "val_MAE": metrics(V.rating.values[mv_], vres[I_K][0][mv_])["MAE"],
                 "test_MAE": metrics(a[mU], pI[mU])["MAE"], "test_RMSE": metrics(a[mU], pI[mU])["RMSE"], "coverage_%": metrics(a[mU], pI[mU])["coverage"],
                 "neighbor_stability_top10": STAB[("adjusted_cosine", b)], "similarity_computations": n_items_U * (M_t.n - 1), "sim_time_s": t_od})
cons = pd.DataFrame(rows); cons.to_csv(OUT / "section2_consolidated_comparison_setU.csv", index=False)
log(cons.round(4).to_string(index=False))
log(f"Offline item-item matrix (all {M_t.n * (M_t.n - 1) // 2:,} pairs): {T_BUILD:.2f}s, dense 64-bit memory {M_t.n ** 2 * 8 / 1e6:.0f} MB; user-user full matrix would need {M_t.m * (M_t.m - 1) // 2:,} pairs and {M_t.m ** 2 * 8 / 1e6:.0f} MB")
# failure cases
fails = []
for nm, p in [("item-based (beta=%d)" % I_BETA, p_ib), ("user-based mean-centred (beta=%d)" % UB_BETA, pu)]:
    d_ = pd.DataFrame({"method": nm, "user_id": E.user_id, "item_id": E.item_id, "actual": a, "pred": p, "abs_err": np.abs(a - p)})[mU].sort_values("abs_err", ascending=False).head(5); fails.append(d_)
fails = pd.concat(fails); fails.to_csv(OUT / "section2_strongest_failure_cases_setU.csv", index=False); log("Strongest failure cases (SET U):\n" + fails.round(2).to_string(index=False))
best = cons.sort_values(["val_MAE", "similarity_computations"]).iloc[0]
rec = {"similarity": best.similarity, "family": best.family, "beta": int(best.beta), "k": int(best.k), "val_MAE": float(best.val_MAE), "test_MAE": float(best.test_MAE), "test_coverage": float(best["coverage_%"]),
       "criterion": "lowest validation MAE among all configurations of the consolidated table (ties -> fewer similarity computations)"}
json.dump(rec, open(OUT / "section2_final_recommendation.json", "w"), indent=2)
log("\nRECOMMENDATION (evidence-based):", rec)
cfg.update({"item_beta": I_BETA, "item_k": I_K}); json.dump(cfg, open(cfg_path, "w"), indent=2)

# ============================================================ plots
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
for st, ls in [("T", "o-"), ("U", "s--")]:
    d = c24[c24.set == st]; ax[0].plot(d.beta, d.MAE, ls, label=f"SET {st}"); ax[1].plot(d.beta, d.RMSE, ls, label=f"SET {st}"); ax[2].plot(d.beta, d.coverage, ls, label=f"SET {st}")
for a_, t in zip(ax, ["MAE", "RMSE", "Coverage (%)"]): a_.set_xlabel("beta (0 = none)"); a_.set_ylabel(t); a_.set_title(f"Item-based {t} vs beta (k={I_K})")
ax[0].legend(); plt.tight_layout(); plt.savefig(OUT / "case2_item_accuracy_vs_beta.png", dpi=300); plt.close()
fig, ax = plt.subplots(figsize=(7, 4.5))
for g_ in ["frequent", "infrequent"]:
    d = rg[rg.group == g_]; ax.plot(d.beta, d.pct_replaced, "o-", label=g_)
ax.set_xlabel("beta"); ax.set_ylabel("% of top-10 similar items replaced"); ax.set_title("Item-based neighbour replacement after discounting"); ax.legend()
plt.tight_layout(); plt.savefig(OUT / "case2_item_neighbors_replaced.png", dpi=300); plt.close()
fig, ax = plt.subplots(figsize=(7.5, 5)); ax.scatter(dfd.pred_user, dfd.pred_item, s=4, alpha=0.3); ax.plot([1, 5], [1, 5], "k--", lw=0.8)
ax.set_xlabel("User-based prediction"); ax.set_ylabel("Item-based prediction"); ax.set_title("Item-based vs best user-based predictions (common pairs)")
plt.tight_layout(); plt.savefig(OUT / "case1_item_vs_user_predictions.png", dpi=300); plt.close()
(OUT / "evidence_item_based.txt").write_text("\n".join(EV)); print("\nSaved to", OUT)
