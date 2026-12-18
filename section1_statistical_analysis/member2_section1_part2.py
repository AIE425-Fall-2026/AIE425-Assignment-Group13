"""
AIE425 - Assignment 1 - Group 13
Section 1 - Part 2: Co-Rating Evidence and Similarity Reliability   (Track B)
Author (Member 2): Farida Hashem, 223104137

Tasks 1-7.  All statistics use the TRAINING portion (80 %) only and the
30 shared target users (utils/data_prep.py, seed 425).
Run:  python member2_section1_part2.py     (from any folder; paths are relative to this file)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent / "utils"))
import data_prep as dp
import similarity as sim

OUT = BASE / "results" / "part2"
OUT.mkdir(parents=True, exist_ok=True)

# ---- explicit, reproducible thresholds (documented in the report) ----
LOW_OVERLAP_MAX = 5        # "small co-rating overlap": <= 5 co-rated items
HIGH_COS = 0.95            # "high raw cosine"
HIGH_OVERLAP_MIN = 100     # "substantially larger overlap": >= 100 co-rated items
HIGH_JACCARD = 0.20        # "high Jaccard"
LOW_JACCARD = 0.05         # "low Jaccard / low overlap relative to complete histories"
AGREE_MAD = 0.5            # "high rating agreement": mean |r_u,i - r_v,i| on common items <= 0.5

S = dp.load_split()
train, targets = S["train"], S["targets"]
uids, iids = dp.full_index(train, S["test"])
M = dp.RatingMatrix(train, uids, iids)
print("Users:", M.m, "Items:", M.n, "Train ratings:", len(train))

# ------------------------------------------------------------------
# TASK 1: co-rated items of every target user with every eligible candidate
# eligible candidate = any other user sharing >= MIN_CO co-rated items (cosine defined)
# ------------------------------------------------------------------
rows = []
for uid in targets["user_id"]:
    u = M.uidx(uid)
    cand = np.array([c for c in range(M.m) if c != u])
    co = sim.co_counts(M, u, cand)
    cos = sim.raw_cosine(M, u, cand)
    jac = sim.jaccard(M, u, cand)
    keep = co >= sim.MIN_CO
    rows.append(pd.DataFrame({
        "target_user": uid, "candidate_user": M.user_ids[cand[keep]], "co_rated": co[keep].astype(int),
        "raw_cosine": cos[keep], "jaccard": jac[keep],
        "n_target": int(M.cnt[u]), "n_candidate": M.cnt[cand[keep]].astype(int)}))
pairs = pd.concat(rows, ignore_index=True)
pairs = pairs[np.isfinite(pairs.raw_cosine)].reset_index(drop=True)
pairs.to_csv(OUT / "all_target_candidate_pairs.csv.gz", index=False)

t1 = pairs.groupby("target_user").agg(
    eligible_candidates=("candidate_user", "size"), mean_co_rated=("co_rated", "mean"),
    median_co_rated=("co_rated", "median"), max_co_rated=("co_rated", "max"),
    candidates_le_5_co=("co_rated", lambda x: int((x <= LOW_OVERLAP_MAX).sum())),
    candidates_ge_100_co=("co_rated", lambda x: int((x >= HIGH_OVERLAP_MIN).sum()))).reset_index()
t1 = targets.merge(t1, left_on="user_id", right_on="target_user").drop(columns="target_user")
t1.to_csv(OUT / "task1_coRating_summary_per_target.csv", index=False)
print("\nTASK 1: pairs evaluated:", len(pairs)); print(t1.round(2).to_string(index=False))

# ------------------------------------------------------------------
# TASK 2: >=5 pairs with small overlap but high raw cosine (one per target user, most extreme first)
# ------------------------------------------------------------------
low = pairs[(pairs.co_rated <= LOW_OVERLAP_MAX) & (pairs.raw_cosine >= HIGH_COS)]
print("\nTASK 2: low-overlap/high-cosine pairs found:", len(low), "of", len(pairs))
low_sel = (low.sort_values(["raw_cosine", "co_rated"], ascending=[False, True])
              .drop_duplicates("target_user").head(8).copy())
low_sel["category"] = "low_overlap_high_cosine"

# TASK 3: five pairs with substantially larger overlap
high = pairs[pairs.co_rated >= HIGH_OVERLAP_MIN]
high_sel = (high.sort_values("co_rated", ascending=False).drop_duplicates("target_user")
                .head(5).copy())
high_sel["category"] = "high_overlap"
sel = pd.concat([low_sel, high_sel], ignore_index=True)
sel.to_csv(OUT / "task2_3_selected_pairs_with_jaccard.csv", index=False)   # TASK 4: Jaccard included
print("\nTASK 2/3/4: selected pairs (raw cosine, co-rated, Jaccard):")
print(sel[["category", "target_user", "candidate_user", "co_rated", "raw_cosine", "jaccard",
           "n_target", "n_candidate"]].round(4).to_string(index=False))
print("mean cosine low-overlap:", low_sel.raw_cosine.mean().round(4),
      "| mean cosine high-overlap:", high_sel.raw_cosine.mean().round(4))

# overall summary by overlap band (supports the interpretation)
bands = pd.cut(pairs.co_rated, [1, 3, 5, 10, 20, 50, 100, 10 ** 6],
               labels=["2-3", "4-5", "6-10", "11-20", "21-50", "51-100", ">100"])
band_tbl = pairs.groupby(bands, observed=True).agg(
    n_pairs=("raw_cosine", "size"), mean_cosine=("raw_cosine", "mean"),
    share_cos_ge_095=("raw_cosine", lambda x: (x >= HIGH_COS).mean()),
    share_cos_eq_1=("raw_cosine", lambda x: (x > 1 - 1e-9).mean()),
    mean_jaccard=("jaccard", "mean")).reset_index().rename(columns={"co_rated": "overlap_band"})
band_tbl.to_csv(OUT / "cosine_by_overlap_band.csv", index=False)
print("\nCosine by overlap band:\n", band_tbl.round(4).to_string(index=False))

# ------------------------------------------------------------------
# TASK 5: scatter plot cosine vs co-rated (low / high overlap distinguished)
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 5.5))
mid = (pairs.co_rated > LOW_OVERLAP_MAX) & (pairs.co_rated < HIGH_OVERLAP_MIN)
ax.scatter(pairs.co_rated[mid], pairs.raw_cosine[mid], s=4, alpha=0.15, c="grey", label=f"medium overlap (6-{HIGH_OVERLAP_MIN-1})")
lo_m = pairs.co_rated <= LOW_OVERLAP_MAX
ax.scatter(pairs.co_rated[lo_m], pairs.raw_cosine[lo_m], s=6, alpha=0.35, c="tab:red", label=f"low overlap (<= {LOW_OVERLAP_MAX})")
hi_m = pairs.co_rated >= HIGH_OVERLAP_MIN
ax.scatter(pairs.co_rated[hi_m], pairs.raw_cosine[hi_m], s=6, alpha=0.5, c="tab:blue", label=f"high overlap (>= {HIGH_OVERLAP_MIN})")
ax.axhline(HIGH_COS, ls="--", c="k", lw=0.8)
ax.set_xscale("log"); ax.set_xlabel("Number of co-rated items (log scale)"); ax.set_ylabel("Raw cosine similarity")
ax.set_title("Raw cosine similarity vs. number of co-rated items (30 target users x candidates)")
ax.legend(loc="lower right"); plt.tight_layout(); plt.savefig(OUT / "cosine_vs_corated_scatter.png", dpi=300); plt.close()

# ------------------------------------------------------------------
# TASK 6: do high cosine and high Jaccard co-occur?
# ------------------------------------------------------------------
sp_corr = pairs[["raw_cosine", "co_rated", "jaccard"]].corr(method="spearman")
hc = pairs.raw_cosine >= HIGH_COS
hj = pairs.jaccard >= HIGH_JACCARD
cont = pd.DataFrame({"high_jaccard": [int((hc & hj).sum()), int((~hc & hj).sum())],
                     "low_jaccard": [int((hc & ~hj).sum()), int((~hc & ~hj).sum())]},
                    index=["high_cosine", "low_cosine"])
t6 = pd.DataFrame([{
    "spearman_cos_vs_jaccard": sp_corr.loc["raw_cosine", "jaccard"],
    "spearman_cos_vs_corated": sp_corr.loc["raw_cosine", "co_rated"],
    "pairs_high_cosine": int(hc.sum()), "high_cosine_and_high_jaccard": int((hc & hj).sum()),
    "high_cosine_and_jaccard_below_0.05": int((hc & (pairs.jaccard < LOW_JACCARD)).sum()),
    "share_high_cosine_with_low_jaccard": float((hc & (pairs.jaccard < LOW_JACCARD)).sum() / hc.sum()),
    "pairs_high_jaccard": int(hj.sum()),
    "mean_cosine_high_jaccard": float(pairs.raw_cosine[hj].mean()),
    "mean_cosine_all": float(pairs.raw_cosine.mean())}])
t6.to_csv(OUT / "task6_cosine_vs_jaccard.csv", index=False); cont.to_csv(OUT / "task6_contingency.csv")
print("\nTASK 6:\n", t6.T.to_string(header=False)); print(cont)

fig, ax = plt.subplots(figsize=(8, 5.5))
ax.scatter(pairs.jaccard, pairs.raw_cosine, s=4, alpha=0.15, c="tab:green")
ax.axhline(HIGH_COS, ls="--", c="k", lw=0.8); ax.axvline(HIGH_JACCARD, ls="--", c="k", lw=0.8)
ax.set_xlabel("Jaccard similarity of rated-item sets"); ax.set_ylabel("Raw cosine similarity")
ax.set_title("Raw cosine vs. Jaccard similarity (target x candidate pairs)")
plt.tight_layout(); plt.savefig(OUT / "cosine_vs_jaccard_scatter.png", dpi=300); plt.close()

# ------------------------------------------------------------------
# TASK 7: high agreement on common items but low overlap relative to full histories
# ------------------------------------------------------------------
cand_pairs = pairs[(pairs.co_rated >= 5) & (pairs.jaccard < LOW_JACCARD) & (pairs.raw_cosine >= HIGH_COS)].copy()
mads, share_t, share_c = [], [], []
for _, r in cand_pairs.iterrows():
    u, v = M.uidx(int(r.target_user)), M.uidx(int(r.candidate_user))
    common = M.B[u].multiply(M.B[v]).indices
    a, b = M.R[u, :].toarray().ravel()[common], M.R[v, :].toarray().ravel()[common]
    mads.append(np.abs(a - b).mean())
cand_pairs["mean_abs_rating_diff"] = mads
cand_pairs["co_over_min_history"] = cand_pairs.co_rated / np.minimum(cand_pairs.n_target, cand_pairs.n_candidate)
t7 = cand_pairs[cand_pairs.mean_abs_rating_diff <= AGREE_MAD].sort_values(
    ["mean_abs_rating_diff", "co_rated"], ascending=[True, False])
t7.head(25).to_csv(OUT / "task7_agreement_low_relative_overlap.csv", index=False)
print("\nTASK 7: pairs with MAD<=0.5, co>=5, Jaccard<0.05, cos>=0.95:", len(t7))
print(t7.head(8)[["target_user", "candidate_user", "co_rated", "n_target", "n_candidate", "jaccard",
                  "raw_cosine", "mean_abs_rating_diff"]].round(4).to_string(index=False))

# ------------------------------------------------------------------
#  cosine = 1.0 with very low Jaccard  (mathematical demonstration + data evidence)
# ------------------------------------------------------------------
perfect = pairs[(pairs.raw_cosine > 1 - 1e-9)]
q14 = perfect.sort_values("jaccard").head(5)
q14.to_csv(OUT / "evidence_cosine_one_low_jaccard.csv", index=False)
print("\npairs with cosine == 1.0:", len(perfect), "; lowest-Jaccard examples:")
print(q14[["target_user", "candidate_user", "co_rated", "n_target", "n_candidate", "jaccard"]].to_string(index=False))

# ------------------------------------------------------------------
#  3 vs 30 co-ratings: show a real case where the 3-overlap neighbour is NOT better
#  more co-rated items does not imply higher cosine: nested-subset counterexample
# ------------------------------------------------------------------
q16_rows = []
for _, r in pairs[(pairs.co_rated >= 30) & (pairs.raw_cosine < 0.95)].sort_values("co_rated").head(400).iterrows():
    u, v = M.uidx(int(r.target_user)), M.uidx(int(r.candidate_user))
    common = np.sort(M.B[u].multiply(M.B[v]).indices)
    a, b = M.R[u, :].toarray().ravel()[common], M.R[v, :].toarray().ravel()[common]
    first3 = (a[:3] @ b[:3]) / np.sqrt((a[:3] @ a[:3]) * (b[:3] @ b[:3]))
    full = (a @ b) / np.sqrt((a @ a) * (b @ b))
    q16_rows.append({"target_user": int(r.target_user), "candidate_user": int(r.candidate_user),
                     "cos_first_3_common_items": first3, "cos_all_common_items": full, "co_rated": len(common),
                     "drop": first3 - full, "items_first3": common[:3].tolist(), "ratings_u_first3": a[:3].tolist(),
                     "ratings_v_first3": b[:3].tolist()})
q16 = pd.DataFrame(q16_rows).sort_values("drop", ascending=False)
q16.head(5).to_csv(OUT / "evidence_more_coratings_lower_cosine.csv", index=False)
print("\nlargest drop in cosine when going from 3 to all co-ratings:")
print(q16.head(5)[["target_user", "candidate_user", "co_rated", "cos_first_3_common_items", "cos_all_common_items"]].round(4).to_string(index=False))

#: for each target compare best low-overlap (3 co-ratings) vs a 30+ overlap neighbour
r15 = []
for uid, g in pairs.groupby("target_user"):
    a = g[(g.co_rated == 3)].sort_values("raw_cosine", ascending=False).head(1)
    b = g[(g.co_rated >= 30)].sort_values("raw_cosine", ascending=False).head(1)
    if len(a) and len(b):
        r15.append({"target_user": uid, "cos_with_3_co": a.raw_cosine.iloc[0], "cand_3": a.candidate_user.iloc[0],
                    "cos_with_30plus_co": b.raw_cosine.iloc[0], "co_30plus": b.co_rated.iloc[0], "cand_30": b.candidate_user.iloc[0]})
q15 = pd.DataFrame(r15); q15.to_csv(OUT / "evidence_three_vs_thirty_coratings.csv", index=False)
print("\nsummary: targets where the best 3-co-rating neighbour has HIGHER raw cosine than best 30+ neighbour:",
      int((q15.cos_with_3_co > q15.cos_with_30plus_co).sum()), "of", len(q15))

# five documented counterexamples (consolidated table for the report)
ce = [
 ("CE1 low overlap / cosine ~1", low_sel.iloc[0].to_dict()),
 ("CE2 cosine 1.0 with Jaccard < 0.05", q14.iloc[0].to_dict()),
 ("CE3 high agreement, low relative overlap (Task 7)", (t7.iloc[0] if len(t7) else cand_pairs.iloc[0]).to_dict()),
 ("CE4 more co-ratings -> lower cosine", q16.iloc[0].to_dict()),
 ("CE5 3-co-rating neighbour beats 30+ neighbour on raw cosine", q15.sort_values("cos_with_3_co", ascending=False).iloc[0].to_dict()),
]
pd.DataFrame([{"counterexample": n, **{k: (v if not isinstance(v, (list, np.ndarray)) else str(v)) for k, v in d.items()}}
              for n, d in ce]).to_csv(OUT / "five_counterexamples.csv", index=False)
print("\nSaved five documented counterexamples + all tables in", OUT)
