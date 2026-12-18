"""
AIE425 - Assignment 1 - Group 13
Section 2 - Significance weighting: consolidated summary (Track D, whole group)
Authors: Shahd Eisa 223105424, Farida Hashem 223104137, Karim Mohamed 223104917

Significance weighting DS = s * min(|co-rated|, beta) / beta is computed inside
user_based/member3_section2_part1.py (Case study 2) and item_based/section2_part2_item_based.py
(Case study 2).  This script only READS their result files (run them first) and writes one
consolidated table and figure comparing the effect of beta for user-based and item-based CF.
Output: results/weighting_effect_user_vs_item.csv and .png
"""
from pathlib import Path
import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
UB = HERE.parent / "user_based" / "results" / "case2_test_accuracy_by_beta.csv"
IB = HERE.parent / "item_based" / "results" / "case2_task4_accuracy_coverage_by_beta.csv"
for p in (UB, IB):
    if not p.exists():
        sys.exit(f"Missing {p.relative_to(HERE.parent)}: run the user-based and item-based scripts first (see README.md).")
OUT = HERE / "results"; OUT.mkdir(exist_ok=True)

ub = pd.read_csv(UB)                       # three similarities, k = 10, 30 target users
ib = pd.read_csv(IB)                       # adjusted cosine, k = 20, sets T (items) and U (users)
rows = []
for r in ub.itertuples():
    rows.append(dict(family="user-based", similarity=r.method, set="U", beta=r.beta, k=r.k, coverage=r.coverage, MAE=r.MAE, RMSE=r.RMSE))
for r in ib.itertuples():
    rows.append(dict(family="item-based", similarity="adjusted_cosine", set=r.set, beta=r.beta, k=r.k, coverage=r.coverage, MAE=r.MAE, RMSE=r.RMSE))
tab = pd.DataFrame(rows); tab.to_csv(OUT / "weighting_effect_user_vs_item.csv", index=False)

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for (fam, sim, st), g in tab.groupby(["family", "similarity", "set"]):
    if fam == "item-based" and st != "U": continue
    g = g.sort_values("beta")
    ax[0].plot(g.beta, g.MAE, marker="o", label=f"{fam}: {sim}")
    ax[1].plot(g.beta, g.coverage, marker="o", label=f"{fam}: {sim}")
ax[0].set_title("Test MAE vs beta (set U)"); ax[1].set_title("Coverage % vs beta")
for a in ax: a.set_xlabel("beta (0 = no discounting)"); a.grid(alpha=.3)
ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(OUT / "weighting_effect_user_vs_item.png", dpi=150)
print(tab.groupby(["family", "similarity", "set"]).apply(lambda g: g.sort_values("beta").MAE.round(4).tolist()))
print("Saved", OUT)
