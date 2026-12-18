"""
AIE425 - Assignment 1 - Group 13
Section 1 - Part 1: Rating Distribution and User Behavior   (Track A)
Author (Member 1): Shahd Eisa, 223105424

Dataset : MovieLens 1M (ratings.dat, movies.dat) stored in ../dataset/
Output  : all tables and figures are written to ./results/
Run     : python member1_section1.py   (no arguments, relative paths only)

Notes
-----
* Missing ratings are never treated as zero; statistics use observed ratings only.
* This part contains no random procedure, so the course seed (425) is not needed.
  It is set anyway so that any future sampling step stays reproducible.
"""

from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")          # headless backend: figures are saved, never shown
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

SEED = 425
np.random.seed(SEED)

# ------------------------------------------------------------------
# 0. Folders (relative to this file)
# ------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "dataset"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def save_table(df, name, index=True):
    df.to_csv(RESULTS_DIR / name, index=index)


# ------------------------------------------------------------------
# 1. Load data and clean it (spec 2.3, step 1)
# ------------------------------------------------------------------
raw = pd.read_csv(
    DATA_DIR / "ratings.dat", sep="::", engine="python",
    names=["user_id", "item_id", "rating", "timestamp"], encoding="latin-1",
)
movies = pd.read_csv(
    DATA_DIR / "movies.dat", sep="::", engine="python",
    names=["item_id", "title", "genres"], encoding="latin-1",
)

n_raw = len(raw)
n_missing = int(raw[["user_id", "item_id", "rating"]].isna().sum().sum())
invalid_mask = ~raw["rating"].isin([1, 2, 3, 4, 5])
n_invalid = int(invalid_mask.sum())
ratings = raw[~invalid_mask].dropna(subset=["user_id", "item_id", "rating"])

# Conflict rule: if a user rated the same movie more than once, keep the most
# recent rating (largest timestamp).
n_duplicates = int(ratings.duplicated(["user_id", "item_id"]).sum())
ratings = (
    ratings.sort_values("timestamp")
    .drop_duplicates(["user_id", "item_id"], keep="last")
    .sort_index()
)

quality = pd.DataFrame(
    {
        "check": [
            "Raw records", "Missing values", "Ratings outside 1-5",
            "Duplicate user-movie pairs", "Records after cleaning",
        ],
        "count": [n_raw, n_missing, n_invalid, n_duplicates, len(ratings)],
    }
)
save_table(quality, "data_quality_report.csv", index=False)
print("===== DATA QUALITY =====")
print(quality.to_string(index=False))

num_users = ratings["user_id"].nunique()
num_movies = ratings["item_id"].nunique()
num_ratings = len(ratings)

# ------------------------------------------------------------------
# TASK 1: ratings per user / per item, average ratings, global distribution
# ------------------------------------------------------------------
print("\n===== TASK 1: USER / ITEM STATISTICS =====")
user_stats = ratings.groupby("user_id")["rating"].agg(
    number_of_ratings="count", average_rating="mean", rating_std="std"
)
item_stats = ratings.groupby("item_id")["rating"].agg(
    number_of_ratings="count", average_rating="mean", rating_std="std"
).join(movies.set_index("item_id")["title"])

save_table(user_stats, "user_activity_statistics.csv")
save_table(item_stats, "item_statistics.csv")

summary_rows = []
for label, s in [("Ratings per user", user_stats["number_of_ratings"]),
                 ("Ratings per movie", item_stats["number_of_ratings"])]:
    d = s.describe()
    summary_rows.append({
        "variable": label, "count": int(d["count"]), "mean": d["mean"],
        "std": d["std"], "min": d["min"], "p25": d["25%"],
        "median": d["50%"], "p75": d["75%"], "max": d["max"],
    })
save_table(pd.DataFrame(summary_rows), "user_item_summary.csv", index=False)
print(pd.DataFrame(summary_rows).round(2).to_string(index=False))

overall_mean = ratings["rating"].mean()
mean_of_user_means = user_stats["average_rating"].mean()
mean_of_item_means = item_stats["average_rating"].mean()
print(f"Overall mean rating        : {overall_mean:.3f}")
print(f"Mean of users' averages    : {mean_of_user_means:.3f}")
print(f"Mean of movies' averages   : {mean_of_item_means:.3f}")

rating_counts = ratings["rating"].value_counts().sort_index()
rating_dist = pd.DataFrame({
    "number_of_ratings": rating_counts,
    "percentage": (rating_counts / num_ratings * 100).round(2),
})
rating_dist.index.name = "rating"
save_table(rating_dist, "rating_distribution.csv")
print(rating_dist)

# ------------------------------------------------------------------
# TASK 2: sparsity and density
# ------------------------------------------------------------------
print("\n===== TASK 2: SPARSITY AND DENSITY =====")
possible = num_users * num_movies
density = num_ratings / possible * 100
sparsity = (1 - num_ratings / possible) * 100
sp = pd.DataFrame({
    "measure": ["Users (m)", "Movies (n)", "Observed ratings (Nr)",
                "Possible ratings (m x n)", "Density (%)", "Sparsity (%)",
                "Density + Sparsity (%)"],
    "value": [num_users, num_movies, num_ratings, possible,
              round(density, 6), round(sparsity, 6), round(density + sparsity, 6)],
})
save_table(sp, "sparsity_density.csv", index=False)
print(sp.to_string(index=False))

# ------------------------------------------------------------------
# TASK 3: rating frequency distribution (plot + shape diagnostics)
# ------------------------------------------------------------------
print("\n===== TASK 3: RATING DISTRIBUTION SHAPE =====")
skewness = stats.skew(ratings["rating"])
share_low = rating_dist.loc[[1, 2], "percentage"].sum()
share_high = rating_dist.loc[[4, 5], "percentage"].sum()
print(f"Skewness: {skewness:.3f}; share of 1-2 stars: {share_low:.2f}%; "
      f"share of 4-5 stars: {share_high:.2f}%")

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(rating_dist.index.astype(str), rating_dist["number_of_ratings"],
              color="#4C78A8", edgecolor="black")
for bar, pct in zip(bars, rating_dist["percentage"]):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
            f"{pct:.2f}%", ha="center", va="bottom", fontsize=9)
ax.set_title("Global Rating Distribution (MovieLens 1M)")
ax.set_xlabel("Rating value (stars)")
ax.set_ylabel("Number of ratings")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{int(v):,}"))
ax.set_ylim(0, rating_dist["number_of_ratings"].max() * 1.1)
fig.tight_layout()
fig.savefig(RESULTS_DIR / "rating_distribution.png", dpi=300)
plt.close(fig)

# ------------------------------------------------------------------
# TASK 4: top 10% most frequently rated movies
# ------------------------------------------------------------------
print("\n===== TASK 4: TOP 10% MOST-RATED MOVIES =====")
top_k = int(np.ceil(num_movies * 0.10))
top_movies = item_stats.sort_values("number_of_ratings", ascending=False).head(top_k)
top_ratings = int(top_movies["number_of_ratings"].sum())
top_share = top_ratings / num_ratings * 100
print(f"Movies in top 10%: {top_k}; ratings: {top_ratings}; share: {top_share:.2f}%")
save_table(
    top_movies[["title", "number_of_ratings", "average_rating"]].reset_index(),
    "top_10_percent_movies.csv", index=False,
)
save_table(pd.DataFrame({
    "top_10_percent_movies": [top_k], "ratings_received": [top_ratings],
    "share_of_all_ratings_pct": [round(top_share, 2)],
}), "top_10_percent_summary.csv", index=False)

# ------------------------------------------------------------------
# TASKS 5-6: strict / moderate / generous users and their activity
# ------------------------------------------------------------------
print("\n===== TASKS 5-6: USER RATING CATEGORIES =====")


def classify_user(avg):
    """Strict: avg < 3; Moderate: 3 <= avg < 4; Generous: avg >= 4."""
    if avg < 3:
        return "Strict"
    if avg < 4:
        return "Moderate"
    return "Generous"


user_behavior = user_stats[["average_rating", "number_of_ratings"]].copy()
user_behavior["category"] = user_behavior["average_rating"].apply(classify_user)
save_table(user_behavior, "user_behavior.csv")

order = ["Strict", "Moderate", "Generous"]
cat = user_behavior.groupby("category")["number_of_ratings"].agg(
    number_of_users="count", mean_ratings="mean", median_ratings="median"
).reindex(order)
cat["percentage_of_users"] = cat["number_of_users"] / num_users * 100
save_table(cat.round(2), "category_summary.csv")
print(cat.round(2))

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(order, cat["number_of_users"],
              color=["#E45756", "#4C78A8", "#54A24B"], edgecolor="black")
for bar, pct in zip(bars, cat["percentage_of_users"]):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
            f"{pct:.2f}%", ha="center", va="bottom", fontsize=9)
ax.set_title("Users by Rating-Behavior Category")
ax.set_xlabel("Category (Strict < 3, Moderate 3 to < 4, Generous >= 4 average rating)")
ax.set_ylabel("Number of users")
ax.set_ylim(0, cat["number_of_users"].max() * 1.1)
fig.tight_layout()
fig.savefig(RESULTS_DIR / "user_behavior_categories.png", dpi=300)
plt.close(fig)

# ------------------------------------------------------------------
# TASK 7: user activity vs. average rating
# ------------------------------------------------------------------
print("\n===== TASK 7: ACTIVITY VS AVERAGE RATING =====")
x = user_stats["number_of_ratings"]
y = user_stats["average_rating"]
pearson_r, pearson_p = stats.pearsonr(x, y)
spearman_r, spearman_p = stats.spearmanr(x, y)
log_r, _ = stats.pearsonr(np.log10(x), y)
slope, intercept, *_ = stats.linregress(np.log10(x), y)
print(f"Pearson r = {pearson_r:.4f}; Spearman rho = {spearman_r:.4f}; "
      f"Pearson r with log10(n) = {log_r:.4f}")

quart = user_stats.copy()
quart["activity_quartile"] = pd.qcut(
    quart["number_of_ratings"], 4, labels=["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"]
)
quartile_table = quart.groupby("activity_quartile", observed=True).agg(
    users=("number_of_ratings", "size"),
    min_ratings=("number_of_ratings", "min"),
    max_ratings=("number_of_ratings", "max"),
    mean_user_average=("average_rating", "mean"),
)
save_table(quartile_table.round(3), "activity_quartiles.csv")
print(quartile_table.round(3))
save_table(pd.DataFrame({
    "statistic": ["Pearson r", "Pearson p-value", "Spearman rho", "Spearman p-value",
                  "Pearson r (log10 ratings)"],
    "value": [pearson_r, pearson_p, spearman_r, spearman_p, log_r],
}), "activity_correlation.csv", index=False)

fig, ax = plt.subplots(figsize=(9, 5))
ax.scatter(x, y, alpha=0.35, s=12, color="#4C78A8", label="Users")
xs = np.linspace(np.log10(x.min()), np.log10(x.max()), 100)
ax.plot(10 ** xs, intercept + slope * xs, color="#E45756", linewidth=2,
        label="Linear trend on log10(ratings)")
ax.set_xscale("log")
ax.set_title(f"User Activity vs. Average Rating (Pearson r = {pearson_r:.2f})")
ax.set_xlabel("Number of ratings per user (log scale)")
ax.set_ylabel("Average rating per user")
ax.legend()
fig.tight_layout()
fig.savefig(RESULTS_DIR / "user_activity_vs_average_rating.png", dpi=300)
plt.close(fig)

# ------------------------------------------------------------------
# TASK 8: users with nearly identical averages but different histories
# ------------------------------------------------------------------
print("\n===== TASK 8: SIMILAR AVERAGES, DIFFERENT HISTORIES =====")
selected_users = [1793, 123, 4742]
profiles = user_stats.loc[selected_users, ["number_of_ratings", "average_rating", "rating_std"]].copy()
for s in range(1, 6):
    profiles[f"pct_rated_{s}"] = [
        (ratings[(ratings.user_id == u) & (ratings.rating == s)].shape[0]
         / profiles.loc[u, "number_of_ratings"] * 100) for u in selected_users
    ]
save_table(profiles.round(3), "task8_user_profiles.csv")
print(profiles.round(3))
print("Max difference between the three averages:",
      round(profiles["average_rating"].max() - profiles["average_rating"].min(), 4))

pair_rows = []
for u1, u2 in combinations(selected_users, 2):
    r1 = ratings[ratings.user_id == u1].set_index("item_id")["rating"]
    r2 = ratings[ratings.user_id == u2].set_index("item_id")["rating"]
    common = pd.concat([r1.rename("a"), r2.rename("b")], axis=1, join="inner")
    jac = len(common) / len(set(r1.index) | set(r2.index))
    corr = common["a"].corr(common["b"]) if len(common) >= 2 else np.nan
    pair_rows.append({
        "user_a": u1, "user_b": u2, "common_movies": len(common),
        "jaccard": jac, "pearson_on_common": corr,
        "mean_abs_difference": (common["a"] - common["b"]).abs().mean(),
        "share_exact_agreement_pct": (common["a"] == common["b"]).mean() * 100,
    })
pairs = pd.DataFrame(pair_rows)
save_table(pairs.round(3), "task8_pair_comparison.csv", index=False)
print(pairs.round(3).to_string(index=False))

examples = []
for u in selected_users:
    ur = ratings[ratings.user_id == u].merge(movies, on="item_id", how="left")
    for score in (5, 1):
        for title in ur[ur.rating == score].head(5)["title"]:
            examples.append({"user_id": u, "rating": score, "title": title})
save_table(pd.DataFrame(examples), "task8_example_movies.csv", index=False)

# ------------------------------------------------------------------
# Supporting evidence for the interpretation of the distribution
# ------------------------------------------------------------------
print("\n===== SUPPORTING EVIDENCE: RATING DISTRIBUTION AND ITEM AVERAGES =====")
pop = item_stats["number_of_ratings"].idxmax()
few_perfect = item_stats[(item_stats["average_rating"] == 5.0)
                         & (item_stats["number_of_ratings"] == 2)].head(1)
perfect_items = int((item_stats["average_rating"] == 5.0).sum())
perfect_le3 = int(((item_stats["average_rating"] == 5.0)
                   & (item_stats["number_of_ratings"] <= 3)).sum())
pop_row = item_stats.loc[pop]
se = pop_row["rating_std"] / np.sqrt(pop_row["number_of_ratings"])
q13 = pd.DataFrame([
    {"item_id": few_perfect.index[0], "title": few_perfect["title"].iloc[0],
     "number_of_ratings": few_perfect["number_of_ratings"].iloc[0],
     "average_rating": few_perfect["average_rating"].iloc[0],
     "rating_std": few_perfect["rating_std"].iloc[0], "std_error": np.nan},
    {"item_id": pop, "title": pop_row["title"],
     "number_of_ratings": pop_row["number_of_ratings"],
     "average_rating": pop_row["average_rating"],
     "rating_std": pop_row["rating_std"], "std_error": se},
])
save_table(q13.round(4), "q13_evidence.csv", index=False)
print(q13.round(4).to_string(index=False))
print(f"Movies with a perfect 5.0 average: {perfect_items} "
      f"({perfect_le3} of them with <= 3 ratings)")

item_sd = item_stats[item_stats["number_of_ratings"] >= 50]["rating_std"]
save_table(pd.DataFrame({
    "measure": ["Skewness of rating values", "Movies with 5.0 average",
                "...of which with <= 3 ratings",
                "Mean rating SD across movies with >= 50 ratings"],
    "value": [skewness, perfect_items, perfect_le3, item_sd.mean()],
}), "q11_q13_extra_evidence.csv", index=False)

print("\nAll Section 1 Part 1 results saved to:", RESULTS_DIR.name)
