"""
AIE425 - Assignment 1 - Group 13
Section 2 - Part 1: User-Based CF - When Similarity Becomes Misleading   (Track C)
Author (Member 3): Karim Mohamed, 223104917

Case study 1: similarity ranking reversal (raw cosine / mean-centred cosine / Pearson), top-10 neighbours, predictions.
Case study 2: discount factor (significance weighting) beta in {5,10,20,40} (+ "none"), neighbour replacement, negatives.
Case study 3: neighbourhood size k in {5,10,20,40}.
Supporting evidence is printed and saved to results/evidence_user_based.txt.

EXACT EQUATIONS (spec section 7.1).  All sums are over the co-rated items I_uv = I_u ∩ I_v; missing ratings are never zero.
  raw cosine        s = sum r_ui r_vi / (sqrt(sum r_ui^2) sqrt(sum r_vi^2))
  mean-centred cos  same, with r -> r - mu, mu = mean of the user's COMPLETE training history
  Pearson           centring with the mean over the CO-RATED items only
  discount          DS = s * min(|I_uv|, beta) / beta        (beta = 0 means "no discounting")
  prediction (raw cosine)       r^_ui = sum_v s_uv r_vi / sum_v s_uv
  prediction (mean-cos,Pearson) r^_ui = mu_u + sum_v s_uv (r_vi - mu_v) / sum_v |s_uv|    (mu = complete training mean)
  neighbours: at most k users with a DEFINED, POSITIVE (discounted) similarity who rated item i. Ties in similarity are
  broken by larger |I_uv| and then smaller user id.  Negative / undefined similarities are never used (never turned into 0).
Selection of beta and k uses the VALIDATION split (fit on train_sub); final numbers are on the TEST split (fit on 80 % train).
Run:  python member3_section2_part1.py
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

OUT = BASE / "results"; OUT.mkdir(exist_ok=True)
METHODS = ["raw_cosine", "mc_cosine", "pearson"]
LABEL = {"raw_cosine": "Raw cosine", "mc_cosine": "Mean-centred cosine", "pearson": "Pearson"}
BETAS = [0, 5, 10, 20, 40]          # 0 = no discounting
KS = [5, 10, 20, 40]
K_TOP = 10                           # top-10 neighbour lists (case study 1 and 2)
EV = []                              # supporting-evidence lines


def log(*a):
    s = " ".join(str(x) for x in a); print(s); EV.append(s)


# ======================================================================= data
S = dp.load_split()
uids, iids = dp.full_index(S["train"], S["test"])
M_test = dp.RatingMatrix(S["train"], uids, iids)        # 80 % training portion -> final test
M_val = dp.RatingMatrix(S["train_sub"], uids, iids)     # 64 % -> parameter selection
targets = S["targets"]["user_id"].tolist()
act = dict(zip(S["targets"].user_id, S["targets"].activity_group))


def pairs_of(df, Mx):
    d = df[df.user_id.isin(targets)].copy()
    d["u"] = d.user_id.map(Mx.u_map); d["i"] = d.item_id.map(Mx.i_map)
    return d.reset_index(drop=True)


E_test, E_val = pairs_of(S["test"], M_test), pairs_of(S["val"], M_val)


# ======================================================================= similarities (case study 1, step 1-2)
def sims_for(Mx, u, method):
    cand = np.setdiff1d(np.arange(Mx.m), [u])
    if method == "raw_cosine":
        s, co = sim.raw_cosine(Mx, u, cand), sim.co_counts(Mx, u, cand)
    elif method == "mc_cosine":
        s, co = sim.centered_cosine(Mx, u, cand)
    else:
        s, co = sim.pearson(Mx, u, cand)
    S_, C_ = np.full(Mx.m, np.nan), np.zeros(Mx.m)
    S_[cand], C_[cand] = s, co
    return S_, C_


def compute_all(Mx, E):
    out, tm = {}, {m: 0.0 for m in METHODS}
    for u in sorted(E.u.unique()):
        for m in METHODS:
            t0 = time.perf_counter(); out[(m, u)] = sims_for(Mx, u, m); tm[m] += time.perf_counter() - t0
    return out, tm


def ranked(s, co):
    idx = np.where(np.isfinite(s) & (s > 0))[0]
    return idx[np.lexsort((idx, -co[idx], -s[idx]))]


def disc(s, co, beta): return sim.discount(s, co, beta)


# ======================================================================= prediction
def predict(Mx, u, method, s, co, items, ks, keep_nb=None):
    """Returns {k: (pred array, n_used array)}; if keep_nb is a k, also the neighbour-id tuples for that k."""
    centered = method != "raw_cosine"
    csc = Mx.Rccsc if centered else Mx.Rcsc
    res = {k: (np.full(len(items), np.nan), np.zeros(len(items), dtype=int)) for k in ks}
    nbs = [None] * len(items)
    for j, it in enumerate(items):
        lo, hi = csc.indptr[it], csc.indptr[it + 1]
        rows, vals = csc.indices[lo:hi], csc.data[lo:hi]
        ss = s[rows]; ok = np.isfinite(ss) & (ss > 0)
        rows, vals, ss = rows[ok], vals[ok], ss[ok]
        if len(rows) == 0: continue
        order = np.lexsort((rows, -co[rows], -ss)); rows, vals, ss = rows[order], vals[order], ss[order]
        for k in ks:
            r, v_, w = rows[:k], vals[:k], ss[:k]
            p = (np.sum(w * v_) / np.sum(w)) if not centered else Mx.mu[u] + np.sum(w * v_) / np.sum(np.abs(w))
            res[k][0][j] = float(np.clip(p, 1, 5)); res[k][1][j] = len(r)
            if keep_nb == k: nbs[j] = tuple(int(x) for x in r)
    return res, nbs


def metrics(a, p):
    ok = np.isfinite(p)
    if ok.sum() == 0: return dict(n_pred=0, coverage=0.0, MAE=np.nan, RMSE=np.nan)
    e = a[ok] - p[ok]
    return dict(n_pred=int(ok.sum()), coverage=float(ok.mean() * 100), MAE=float(np.abs(e).mean()), RMSE=float(np.sqrt((e ** 2).mean())))


def run_grid(Mx, E, SIMS, extra_nb=False, hard_filter=False):
    """PRED[(method,beta)] -> {k:(pred,n_used)} aligned with E rows."""
    PRED, NB = {}, {}
    for m in METHODS:
        for beta in BETAS:
            store = {k: (np.full(len(E), np.nan), np.zeros(len(E), dtype=int)) for k in KS}; nbk = [None] * len(E)
            for u, g in E.groupby("u"):
                s0, co = SIMS[(m, u)]; s = disc(s0, co, beta)
                if hard_filter and beta > 0: s = np.where(co >= beta, s0, np.nan)
                res, nbs = predict(Mx, u, m, s, co, g.i.values, KS, keep_nb=K_TOP if extra_nb else None)
                for k in KS:
                    store[k][0][g.index], store[k][1][g.index] = res[k]
                if extra_nb:
                    for pos, n in zip(g.index, nbs): nbk[pos] = n
            PRED[(m, beta)] = store; NB[(m, beta)] = nbk
    return PRED, NB


# ======================================================================= run both phases
print("Computing similarities (validation phase) ...")
SIM_V, _ = compute_all(M_val, E_val)
print("Computing similarities (test phase) ...")
SIM_T, T_SIM = compute_all(M_test, E_test)
PRED_V, _ = run_grid(M_val, E_val, SIM_V)
PRED_T, NB_T = run_grid(M_test, E_test, SIM_T, extra_nb=True)
a_v, a_t = E_val.rating.values, E_test.rating.values


def table(PRED, a, ks=KS):
    rows = []
    for (m, beta), st in PRED.items():
        for k in ks:
            rows.append({"method": m, "beta": beta, "k": k, **metrics(a, st[k][0]), "mean_neighbors_used": float(st[k][1][st[k][1] > 0].mean())})
    return pd.DataFrame(rows)


TV, TT = table(PRED_V, a_v), table(PRED_T, a_t)
TV.to_csv(OUT / "grid_validation_all_configs.csv", index=False); TT.to_csv(OUT / "grid_test_all_configs.csv", index=False)

# ======================================================================= CASE STUDY 1
log("=" * 90, "\nCASE STUDY 1: similarity ranking reversal  (test-phase similarities, no discounting, top-%d)" % K_TOP)
TOP = {}
for m in METHODS:
    for u in sorted(E_test.u.unique()):
        s, co = SIM_T[(m, u)]; TOP[(m, u)] = ranked(s, co)[:K_TOP]
rows = []
for u in sorted(E_test.u.unique()):
    r, c, p = (set(TOP[(m, u)]) for m in METHODS)
    rows.append({"user_id": M_test.user_ids[u], "activity": act[M_test.user_ids[u]], "n_train": int(M_test.cnt[u]),
                 "overlap_raw_vs_mc": len(r & c), "overlap_raw_vs_pearson": len(r & p), "overlap_mc_vs_pearson": len(c & p),
                 "min_overlap": min(len(r & c), len(r & p), len(c & p)),
                 "same_set_all_three": len(r & c & p),
                 "mean_co_raw_top10": float(np.mean([SIM_T[("raw_cosine", u)][1][v] for v in TOP[("raw_cosine", u)]])),
                 "mean_co_mc_top10": float(np.mean([SIM_T[("mc_cosine", u)][1][v] for v in TOP[("mc_cosine", u)]])),
                 "mean_co_pearson_top10": float(np.mean([SIM_T[("pearson", u)][1][v] for v in TOP[("pearson", u)]]))})
reversal = pd.DataFrame(rows).sort_values(["min_overlap", "same_set_all_three", "user_id"]); reversal.to_csv(OUT / "case1_top10_overlap_between_methods.csv", index=False)
n_chg = int((reversal.min_overlap <= 5).sum())
log(f"Targets whose top-10 sets share at most 5 of 10 neighbours between at least two methods: {n_chg} of {len(reversal)}")
log("Mean top-10 overlap raw/MC %.2f, raw/Pearson %.2f, MC/Pearson %.2f" % (reversal.overlap_raw_vs_mc.mean(), reversal.overlap_raw_vs_pearson.mean(), reversal.overlap_mc_vs_pearson.mean()))
log("Five most changed cases (identity changes):\n" + reversal.head(5)[["user_id", "activity", "overlap_raw_vs_mc", "overlap_raw_vs_pearson", "overlap_mc_vs_pearson"]].to_string(index=False))
# neighbour lists of the five cases with similarity, co-ratings and ranks
det = []
for uid in reversal.head(5).user_id:
    u = M_test.uidx(uid)
    for m in METHODS:
        s, co = SIM_T[(m, u)]
        for rk, v in enumerate(TOP[(m, u)], 1):
            det.append({"target_user": uid, "method": m, "rank": rk, "neighbor": int(M_test.user_ids[v]), "similarity": s[v], "co_rated": int(co[v])})
pd.DataFrame(det).to_csv(OUT / "case1_top10_lists_five_cases.csv", index=False)


def explain(u, v, Mx=M_test):
    common = np.sort(Mx.B[u].multiply(Mx.B[v]).indices)
    ru, rv = Mx.R[u].toarray().ravel()[common], Mx.R[v].toarray().ravel()[common]
    mu_u, mu_v = Mx.mu[u], Mx.mu[v]; cu, cv = ru - mu_u, rv - mu_v
    pu, pv = ru - ru.mean(), rv - rv.mean()
    lines = [f"  pair target={Mx.user_ids[u]} (mean {mu_u:.3f}, n={int(Mx.cnt[u])}), neighbour={Mx.user_ids[v]} (mean {mu_v:.3f}, n={int(Mx.cnt[v])}), co-rated={len(common)}",
             "  item   r_u  r_v | r_u-mu_u  r_v-mu_v | r_u-mean_c(u) r_v-mean_c(v)"]
    for it, a_, b_, c_, d_, e_, f_ in list(zip(common, ru, rv, cu, cv, pu, pv))[:12]:
        lines.append(f"  {Mx.item_ids[it]:5d}  {a_:3.0f}  {b_:3.0f} | {c_:8.3f} {d_:8.3f} | {e_:10.3f} {f_:12.3f}")
    if len(common) > 12: lines.append(f"  ... ({len(common) - 12} more co-rated items)")
    raw = (ru @ rv) / np.sqrt((ru @ ru) * (rv @ rv))
    mc = (cu @ cv) / np.sqrt((cu @ cu) * (cv @ cv)) if (cu @ cu) * (cv @ cv) > 0 else np.nan
    pe = (pu @ pv) / np.sqrt((pu @ pu) * (pv @ pv)) if (pu @ pu) * (pv @ pv) > 0 else np.nan
    lines += [f"  raw cosine  = {ru @ rv:.3f} / ({np.sqrt(ru @ ru):.3f} x {np.sqrt(rv @ rv):.3f}) = {raw:.4f}",
              f"  MC cosine   = {cu @ cv:.3f} / ({np.sqrt(cu @ cu):.3f} x {np.sqrt(cv @ cv):.3f}) = {mc:.4f}",
              f"  Pearson     = {pu @ pv:.3f} / ({np.sqrt(pu @ pu):.3f} x {np.sqrt(pv @ pv):.3f}) = {pe:.4f}"]
    return "\n".join(lines)


def rank_of(m, u, v):
    s, co = SIM_T[(m, u)]; r = ranked(s, co); w = np.where(r == v)[0]
    return int(w[0]) + 1 if len(w) else None


log("\nWORKED EXAMPLES (ratings, centring, similarity scores, rankings) for the two most reversed cases:")
worked = []
for uid in reversal.head(2).user_id:
    u = M_test.uidx(uid)
    rawtop = [v for v in TOP[("raw_cosine", u)] if v not in set(TOP[("mc_cosine", u)])]
    v = rawtop[0] if rawtop else TOP[("raw_cosine", u)][0]
    t = f"Case target {uid}: neighbour {M_test.user_ids[v]} is rank {rank_of('raw_cosine', u, v)} by raw cosine, rank {rank_of('mc_cosine', u, v)} by MC cosine, rank {rank_of('pearson', u, v)} by Pearson\n" + explain(u, v)
    mcv = [x for x in TOP[("mc_cosine", u)] if x not in set(TOP[("raw_cosine", u)])]
    if mcv:
        t += f"\n  --- opposite direction: neighbour {M_test.user_ids[mcv[0]]} is rank {rank_of('mc_cosine', u, mcv[0])} by MC but rank {rank_of('raw_cosine', u, mcv[0])} by raw cosine\n" + explain(u, mcv[0])
    log(t); worked.append(t)
(OUT / "case1_worked_examples.txt").write_text("\n\n".join(worked))

# prediction comparison (no discount, k=10)
c1 = TT[(TT.beta == 0) & (TT.k == K_TOP)].copy(); c1.to_csv(OUT / "case1_accuracy_three_similarities.csv", index=False)
log("\nCase study 1 accuracy (test, beta=none, k=10):\n" + c1[["method", "n_pred", "coverage", "MAE", "RMSE"]].round(4).to_string(index=False))
log("Computation time of the similarity stage for the 30 targets (s): " + ", ".join(f"{m}={T_SIM[m]:.2f}" for m in METHODS) + f"; {len(E_test.u.unique())} x {M_test.m - 1} similarities each")

# -----  cosine ~ +1 and Pearson strongly negative
log("\nConstructed example: u=(4,5,4,5), v=(5,4,5,4)")
u_, v_ = np.array([4., 5, 4, 5]), np.array([5., 4, 5, 4])
log(f"   raw cosine = {u_ @ v_ / np.linalg.norm(u_) / np.linalg.norm(v_):.4f};  Pearson = {np.corrcoef(u_, v_)[0, 1]:.4f}")
allpairs = []
for u in sorted(E_test.u.unique()):
    sr, cor = SIM_T[("raw_cosine", u)]; sp_, _ = SIM_T[("pearson", u)]
    ok = np.isfinite(sr) & np.isfinite(sp_) & (cor >= 5)
    d = pd.DataFrame({"target": M_test.user_ids[u], "cand": M_test.user_ids[ok], "co": cor[ok].astype(int), "raw_cosine": sr[ok], "pearson": sp_[ok]}); allpairs.append(d)
allpairs = pd.concat(allpairs); q21 = allpairs[(allpairs.raw_cosine >= 0.95) & (allpairs.pearson <= -0.5)].sort_values("pearson")
q21.head(10).to_csv(OUT / "evidence_cosine_high_pearson_negative.csv", index=False)
log(f"   Real data: {len(q21)} target-candidate pairs (co>=5) have raw cosine >= 0.95 and Pearson <= -0.5; examples:\n" + q21.head(4).round(3).to_string(index=False))
fig, ax = plt.subplots(figsize=(7.5, 5.5)); ax.scatter(allpairs.pearson, allpairs.raw_cosine, s=3, alpha=0.15)
ax.set_xlabel("Pearson correlation"); ax.set_ylabel("Raw cosine"); ax.set_title("Raw cosine vs Pearson (target x candidate pairs, >=5 co-rated)")
plt.tight_layout(); plt.savefig(OUT / "evidence_raw_cosine_vs_pearson.png", dpi=300); plt.close()

# -----  mean-centring does not always improve accuracy  (per user)
pu = []
for uid, g in E_test.groupby("user_id"):
    r = {"user_id": uid, "activity": act[uid], "n_test": len(g)}
    for m in METHODS:
        p = PRED_T[(m, 0)][K_TOP][0][g.index]; ok = np.isfinite(p); r[f"MAE_{m}"] = float(np.abs(g.rating.values[ok] - p[ok]).mean()) if ok.any() else np.nan
    pu.append(r)
pu = pd.DataFrame(pu); pu["mc_minus_raw"] = pu.MAE_mc_cosine - pu.MAE_raw_cosine; pu.to_csv(OUT / "evidence_per_user_mae_three_methods.csv", index=False)
worse = pu[pu.mc_minus_raw > 0].sort_values("mc_minus_raw", ascending=False)
log(f"\nUsers where mean-centred cosine is WORSE than raw cosine: {len(worse)} of {len(pu)}; overall MAE raw {c1.set_index('method').MAE['raw_cosine']:.4f} vs MC {c1.set_index('method').MAE['mc_cosine']:.4f}")
log(worse.head(5)[["user_id", "activity", "n_test", "MAE_raw_cosine", "MAE_mc_cosine"]].round(4).to_string(index=False))

# -----  neighbour ranking changes, predicted rating unchanged
nbm, nbc = NB_T[("mc_cosine", 0)], NB_T[("pearson", 0)]; nbr = NB_T[("raw_cosine", 0)]
pm, pc_, pr_ = PRED_T[("mc_cosine", 0)][K_TOP][0], PRED_T[("pearson", 0)][K_TOP][0], PRED_T[("raw_cosine", 0)][K_TOP][0]
cand = []
for j in range(len(E_test)):
    for (nA, nB, pA, pB, nm) in [(nbm, nbc, pm, pc_, "MC vs Pearson"), (nbr, nbm, pr_, pm, "raw vs MC")]:
        if nA[j] is not None and nB[j] is not None and set(nA[j]) != set(nB[j]) and np.isfinite(pA[j]) and np.isfinite(pB[j]):
            cand.append({"pair": nm, "user_id": E_test.user_id[j], "item_id": E_test.item_id[j], "actual": E_test.rating[j], "pred_A": pA[j], "pred_B": pB[j],
                         "abs_diff": abs(pA[j] - pB[j]), "neighbors_in_common": len(set(nA[j]) & set(nB[j]))})
q23 = pd.DataFrame(cand); same = q23[q23.abs_diff < 0.01].sort_values("neighbors_in_common")
same.head(10).to_csv(OUT / "evidence_different_neighbors_same_prediction.csv", index=False)
log(f"\nRequests where the neighbour SET differs but predictions differ by < 0.01: {len(same)} of {len(q23)} requests with different sets")
log(same.head(4).round(4).to_string(index=False))

# ======================================================================= CASE STUDY 2
log("\n" + "=" * 90 + "\nCASE STUDY 2: discount factor")
ov = []
for u in sorted(E_test.u.unique()):
    s, co = SIM_T[("mc_cosine", u)]; c = co[np.isfinite(s)]; ov.append(c)
ov = np.concatenate(ov)
ovq = {f"q{int(q * 100)}": float(np.quantile(ov, q)) for q in [0.1, 0.25, 0.5, 0.75, 0.9, 0.99]}
share = {b: float((ov < b).mean()) for b in BETAS if b}
log("Overlap distribution over defined target-candidate pairs:", {k: round(v, 1) for k, v in ovq.items()}, "| share of pairs with co-rated < beta:", {k: round(v, 3) for k, v in share.items()})
pd.DataFrame([{"beta": b, "share_pairs_discounted": share[b]} for b in share]).to_csv(OUT / "case2_beta_meaningfulness.csv", index=False)

# neighbour replacement
rep = []
for m in METHODS:
    for beta in BETAS[1:]:
        r_ = []
        for u in sorted(E_test.u.unique()):
            s0, co = SIM_T[(m, u)]; a0 = set(ranked(s0, co)[:K_TOP]); a1 = set(ranked(disc(s0, co, beta), co)[:K_TOP])
            r_.append(100 * (len(a0) - len(a0 & a1)) / max(len(a0), 1))
        rep.append({"method": m, "beta": beta, "pct_neighbors_replaced_mean": np.mean(r_), "pct_replaced_min": np.min(r_), "pct_replaced_max": np.max(r_)})
rep = pd.DataFrame(rep); rep.to_csv(OUT / "case2_neighbors_replaced_after_discounting.csv", index=False)
log("Percentage of the top-10 neighbours replaced after discounting:\n" + rep.pivot(index="beta", columns="method", values="pct_neighbors_replaced_mean").round(1).to_string())

# accuracy before/after (test)  + validation-based selection of beta (k = 10)
c2 = TT[TT.k == K_TOP].copy(); c2.to_csv(OUT / "case2_test_accuracy_by_beta.csv", index=False)
v2 = TV[TV.k == K_TOP].copy(); v2.to_csv(OUT / "case2_validation_accuracy_by_beta.csv", index=False)
BEST_BETA = {}
for m in METHODS:
    d = v2[v2.method == m]; d = d[d.coverage >= 0.95 * d.coverage.max()]
    BEST_BETA[m] = int(d.sort_values(["MAE", "RMSE"]).iloc[0].beta)
log("\nTest accuracy by beta (k=10):\n" + c2.pivot(index="beta", columns="method", values="MAE").round(4).to_string() + "\n(MAE)")
log(c2.pivot(index="beta", columns="method", values="RMSE").round(4).to_string() + "\n(RMSE)")
log(c2.pivot(index="beta", columns="method", values="coverage").round(2).to_string() + "\n(coverage %)")
log("Validation-selected beta per method (criterion: lowest validation MAE, RMSE as tie-break, coverage >= 95 % of the best coverage):", BEST_BETA)
log("Validation MAE by beta:\n" + v2.pivot(index="beta", columns="method", values="MAE").round(4).to_string())

# examples where discounting helps / hurts (best beta of each method)
ex_rows = []
for m in METHODS:
    b = BEST_BETA[m]; p0, p1 = PRED_T[(m, 0)][K_TOP][0], PRED_T[(m, b)][K_TOP][0]
    d = pd.DataFrame({"method": m, "beta": b, "user_id": E_test.user_id, "item_id": E_test.item_id, "actual": a_t, "pred_before": p0, "pred_after": p1})
    d["abs_err_before"] = (d.actual - d.pred_before).abs(); d["abs_err_after"] = (d.actual - d.pred_after).abs(); d["improvement"] = d.abs_err_before - d.abs_err_after
    ex_rows += [d.sort_values("improvement", ascending=False).head(3).assign(effect="improves"), d.sort_values("improvement").head(3).assign(effect="worsens")]
    log(f"{LABEL[m]} (beta={b}): discounting improved {int((d.improvement > 1e-9).sum())} requests, worsened {int((d.improvement < -1e-9).sum())}, unchanged {int((d.improvement.abs() <= 1e-9).sum())}")
ex = pd.concat(ex_rows); ex.to_csv(OUT / "case2_examples_discount_improves_or_worsens.csv", index=False)
log(ex[ex.method == "mc_cosine"].round(3).to_string(index=False))

# negative similarities
neg = []
for m in ["mc_cosine", "pearson"]:
    allS, allD, allC = [], [], []
    for u in sorted(E_test.u.unique()):
        s, co = SIM_T[(m, u)]; ok = np.isfinite(s); allS.append(s[ok]); allC.append(co[ok]); allD.append(disc(s, co, 20)[ok])
    s_, d_, c_ = map(np.concatenate, (allS, allD, allC)); n = s_ < 0
    neg.append({"method": m, "defined_pairs": len(s_), "negative_share": n.mean(), "mean_neg_before": s_[n].mean(), "mean_neg_after_beta20": d_[n].mean(),
                "mean_abs_before": np.abs(s_[n]).mean(), "mean_abs_after": np.abs(d_[n]).mean()})
neg = pd.DataFrame(neg); neg.to_csv(OUT / "case2_negative_similarities.csv", index=False)
undef = {m: float(np.mean([np.isnan(SIM_T[(m, u)][0][np.setdiff1d(np.arange(M_test.m), [u])]).mean() for u in sorted(E_test.u.unique())])) for m in METHODS}
log("\nNegative similarities (beta=20):\n" + neg.round(4).to_string(index=False))
log("Share of candidates with UNDEFINED similarity (<2 co-ratings or zero variance), mean over targets:", {k: round(v, 3) for k, v in undef.items()})
log("Policy: negative and undefined similarities are excluded from neighbour selection and prediction (never replaced by 0).  Discounting multiplies by a factor in (0,1], so a negative similarity moves TOWARDS zero (its numerical value increases, its magnitude shrinks) but never changes sign.")
log(" example: s=-0.90 with 3 co-rated items -> DS(beta=20) = -0.90*3/20 = -0.135 (value increased, |value| reduced).")

# coverage: DS never removes neighbours; a HARD minimum-overlap rule (co >= beta) does
PRED_H, _ = run_grid(M_test, E_test, SIM_T, hard_filter=True)
q25 = pd.DataFrame([{"method": m, "beta": b, "variant": "DS (weighting only)", **metrics(a_t, PRED_T[(m, b)][K_TOP][0])} for m in METHODS for b in BETAS] +
                   [{"method": m, "beta": b, "variant": "hard minimum overlap co>=beta", **metrics(a_t, PRED_H[(m, b)][K_TOP][0])} for m in METHODS for b in BETAS])
q25.to_csv(OUT / "evidence_coverage_ds_vs_hard_threshold.csv", index=False)
log("\ncoverage (%) with DS weighting vs hard minimum-overlap rule (k=10):\n" + q25.pivot_table(index="beta", columns=["variant", "method"], values="coverage").round(2).to_string())

# optimal beta per similarity
log("\nbeta with the lowest validation MAE per method:", BEST_BETA, "| lowest TEST MAE per method:",
    {m: int(c2[c2.method == m].sort_values("MAE").iloc[0].beta) for m in METHODS})

# lower original similarity becomes more influential
q27 = None
for u in sorted(E_test.u.unique()):
    s, co = SIM_T[("mc_cosine", u)]; d = disc(s, co, 20)
    top = ranked(s, co)[:50]; best_hi = None
    for a in top:
        for b in np.where(np.isfinite(s) & (s > 0) & (s < s[a]) & (d > d[a]) & (co > co[a]))[0][:1]:
            if q27 is None or (s[a] - s[b]) > (q27["s_A"] - q27["s_B"]):
                q27 = {"target": int(M_test.user_ids[u]), "A": int(M_test.user_ids[a]), "B": int(M_test.user_ids[b]), "s_A": float(s[a]), "co_A": int(co[a]), "s_B": float(s[b]), "co_B": int(co[b]), "DS_A": float(d[a]), "DS_B": float(d[b])}
if q27:
    pd.DataFrame([q27]).to_csv(OUT / "evidence_influence_reversal_example.csv", index=False)
    log("\nexample (MC cosine, beta=20): " + str({k: (round(v, 4) if isinstance(v, float) else v) for k, v in q27.items()}) +
        f"\n   A has the higher original similarity ({q27['s_A']:.3f}) but only {q27['co_A']} co-rated items; B has {q27['s_B']:.3f} with {q27['co_B']} co-rated items. After discounting A={q27['DS_A']:.3f} < B={q27['DS_B']:.3f}, so B's weight in the prediction exceeds A's.")

# plots case study 2
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
for m in METHODS:
    d = c2[c2.method == m]; ax[0].plot(d.beta, d.MAE, "o-", label=LABEL[m]); ax[1].plot(d.beta, d.RMSE, "o-", label=LABEL[m]); ax[2].plot(d.beta, d.coverage, "o-", label=LABEL[m])
for a_, t in zip(ax, ["MAE", "RMSE", "Coverage (%)"]): a_.set_xlabel("beta (0 = no discounting)"); a_.set_ylabel(t); a_.set_title(t + " vs discount threshold (test, k=10)")
ax[0].legend(); plt.tight_layout(); plt.savefig(OUT / "case2_accuracy_vs_beta.png", dpi=300); plt.close()
fig, ax = plt.subplots(figsize=(7, 4.5))
for m in METHODS:
    d = rep[rep.method == m]; ax.plot(d.beta, d.pct_neighbors_replaced_mean, "o-", label=LABEL[m])
ax.set_xlabel("beta"); ax.set_ylabel("% of top-10 neighbours replaced"); ax.set_title("Neighbour replacement after discounting"); ax.legend()
plt.tight_layout(); plt.savefig(OUT / "case2_neighbors_replaced.png", dpi=300); plt.close()

# ======================================================================= CASE STUDY 3
log("\n" + "=" * 90 + "\nCASE STUDY 3: neighbourhood size k  (best configuration of each method = validation-selected beta)")
t3 = pd.DataFrame([TT[(TT.method == m) & (TT.beta == BEST_BETA[m]) & (TT.k == k)].iloc[0].to_dict() for m in METHODS for k in KS])
t3.to_csv(OUT / "case3_test_accuracy_by_k.csv", index=False)
v3 = pd.DataFrame([{**TV[(TV.method == m) & (TV.beta == BEST_BETA[m]) & (TV.k == k)].iloc[0].to_dict()} for m in METHODS for k in KS]); v3.to_csv(OUT / "case3_validation_accuracy_by_k.csv", index=False)
log("TEST MAE by k:\n" + t3.pivot(index="k", columns="method", values="MAE").round(4).to_string())
log("TEST RMSE by k:\n" + t3.pivot(index="k", columns="method", values="RMSE").round(4).to_string())
log("TEST coverage % by k (identical for every k: k is a maximum, any single eligible rater gives a prediction):\n" + t3.pivot(index="k", columns="method", values="coverage").round(2).to_string())
log("Mean number of neighbours actually used per prediction:\n" + t3.pivot(index="k", columns="method", values="mean_neighbors_used").round(2).to_string())
BEST_K = {}
for m in METHODS:
    d = v3[v3.method == m]; best = d.MAE.min(); BEST_K[m] = int(d[d.MAE <= best * 1.005].sort_values("k").iloc[0].k)   # smallest k within 0.5 % of the best validation MAE
log("Validation-selected k (smallest k within 0.5 % of the best validation MAE):", BEST_K)

# which targets get worse with larger k  (mean-centred cosine, selected beta) and evidence per request
m = "mc_cosine"; b = BEST_BETA[m]; rowsu = []
for uid, g in E_test.groupby("user_id"):
    r = {"user_id": uid, "activity": act[uid], "n_test": len(g)}
    for k in KS:
        p = PRED_T[(m, b)][k][0][g.index]; ok = np.isfinite(p); r[f"MAE_k{k}"] = float(np.abs(g.rating.values[ok] - p[ok]).mean()) if ok.any() else np.nan
    rowsu.append(r)
uk = pd.DataFrame(rowsu); uk["worse_k40_vs_k5"] = uk.MAE_k40 - uk.MAE_k5; uk["best_k"] = uk[[f"MAE_k{k}" for k in KS]].idxmin(axis=1).str[5:].astype(int)
uk.to_csv(OUT / "case3_per_user_mae_by_k.csv", index=False)
log(f"\nUsers (mean-centred cosine, beta={b}) whose MAE is HIGHER with k=40 than k=5: {int((uk.worse_k40_vs_k5 > 0).sum())} of {len(uk)}  "
    f"(by activity: {uk[uk.worse_k40_vs_k5 > 0].activity.value_counts().to_dict()})")
log(uk[uk.worse_k40_vs_k5 > 0].sort_values("worse_k40_vs_k5", ascending=False).head(5)[["user_id", "activity", "MAE_k5", "MAE_k10", "MAE_k20", "MAE_k40"]].round(4).to_string(index=False))
log("Distribution of each user's best k:", uk.best_k.value_counts().sort_index().to_dict())
nu = PRED_T[(m, b)]
ev = pd.DataFrame([{"k": k, "mean_neighbors_used": nu[k][1][nu[k][1] > 0].mean(), "share_requests_with_fewer_than_k": float((nu[k][1][nu[k][1] > 0] < k).mean()),
                    "share_requests_with_exactly_k": float((nu[k][1][nu[k][1] > 0] == k).mean())} for k in KS])
ev.to_csv(OUT / "case3_rating_evidence_vs_k.csv", index=False)
log("Do more neighbours always give more rating evidence for the target item?\n" + ev.round(3).to_string(index=False))

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for mm in METHODS:
    d = t3[t3.method == mm]; ax[0].plot(d.k, d.MAE, "o-", label=f"{LABEL[mm]} (beta={BEST_BETA[mm]})"); ax[1].plot(d.k, d.RMSE, "o-", label=LABEL[mm])
for a_, t in zip(ax, ["MAE", "RMSE"]): a_.set_xlabel("Neighbourhood size k"); a_.set_ylabel(t); a_.set_title(f"{t} vs k (test)"); a_.set_xticks(KS)
ax[0].legend(); plt.tight_layout(); plt.savefig(OUT / "case3_accuracy_vs_k.png", dpi=300); plt.close()

# ======================================================================= overall best configuration and hand-over to the group
cands = []
for m in METHODS:
    k = BEST_K[m]; r = TV[(TV.method == m) & (TV.beta == BEST_BETA[m]) & (TV.k == k)].iloc[0]; t = TT[(TT.method == m) & (TT.beta == BEST_BETA[m]) & (TT.k == k)].iloc[0]
    cands.append({"method": m, "beta": BEST_BETA[m], "k": k, "val_MAE": r.MAE, "val_RMSE": r.RMSE, "test_MAE": t.MAE, "test_RMSE": t.RMSE, "test_coverage": t.coverage,
                  "similarity_computations": len(E_test.u.unique()) * (M_test.m - 1), "sim_time_s": T_SIM[m]})
final = pd.DataFrame(cands); final.to_csv(OUT / "section2_part1_best_configurations.csv", index=False)
log("\nBest configuration per similarity measure:\n" + final.round(4).to_string(index=False))
best_m = final.sort_values("val_MAE").iloc[0].method
log(f"Best user-based configuration by validation MAE: {LABEL[best_m]}  beta={BEST_BETA[best_m]}  k={BEST_K[best_m]}")
cfgp = ROOT / "results" / "shared" / "group_config.json"; cfg = json.load(open(cfgp)) if cfgp.exists() else {}
cfg.update({"beta": BEST_BETA["mc_cosine"], "k": BEST_K["mc_cosine"], "best_user_based_method": best_m})   # Section 3 uses mean-centred cosine
cfgp.parent.mkdir(parents=True, exist_ok=True); json.dump(cfg, open(cfgp, "w"), indent=2)
log("Wrote beta/k of the mean-centred cosine to", cfgp, "->", cfg)
(OUT / "evidence_user_based.txt").write_text("\n".join(EV))
print("\nAll outputs saved in", OUT)
