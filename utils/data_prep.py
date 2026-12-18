"""
AIE425 - Assignment 1 - Group 13
Shared utility: data cleaning, fixed train/validation/test split, target users.
Author (Member 2, Track B): Farida Hashem, 223104137

Every member must import THIS module so that all methods use identical
train/test observations (Assignment spec 2.3, items 3-5 and 8).

Splitting procedure (random seed = 425):
 1. Clean: drop NaN / ratings outside 1..5; duplicates of the same
    (user,item) are resolved by KEEPING THE LATEST timestamp.
 2. Test set: a RandomState(425) permutation of all rows; the first 20 % are
    test.  Repair step: any user or item that would have ZERO training rows
    gets one of its test rows moved back to training (so every test user and
    test item is represented in training).
 3. Validation set: from the remaining 80 % (the "training portion"), a
    RandomState(425) permutation; the first 20 % (=16 % of all ratings) are
    validation, with the same repair step.  Remaining 64 % = train_sub.
    Parameters are selected on (train_sub -> val); final models are refitted
    on the full 80 % training portion and evaluated on test.
 4. Target users: 30 users with >=20 training ratings and >=10 test ratings,
    drawn (RandomState(425)) as 10 each from the low / medium / high
    training-activity terciles of the eligible users.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp

SEED = 425
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "dataset"
SHARED_DIR = BASE_DIR / "results" / "shared"


def load_clean_ratings():
    df = pd.read_csv(DATA_DIR / "ratings.dat", sep="::", engine="python",
                     names=["user_id", "item_id", "rating", "timestamp"], encoding="latin-1")
    log = {"raw_rows": len(df)}
    df = df.dropna()
    df = df[(df["rating"] >= 1) & (df["rating"] <= 5)]
    log["after_invalid_removed"] = len(df)
    df = df.sort_values("timestamp").drop_duplicates(["user_id", "item_id"], keep="last")
    log["after_duplicates_removed"] = len(df)
    return df.reset_index(drop=True), log


def _split(df, frac, seed):
    """Random split with repair so every user/item of the held-out part stays in the rest."""
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(df))
    n_hold = int(round(frac * len(df)))
    hold = np.zeros(len(df), dtype=bool)
    hold[perm[:n_hold]] = True
    moved = 0
    for col in ["item_id", "user_id"]:
        for _ in range(5):
            rest_counts = df.loc[~hold, col].value_counts()
            missing = df.loc[hold, col][~df.loc[hold, col].isin(rest_counts.index)]
            if missing.empty:
                break
            for key in missing.unique():
                rows = np.where(hold & (df[col].values == key))[0]
                hold[rng.choice(rows)] = False
                moved += 1
    return df[~hold].copy(), df[hold].copy(), moved


def select_target_users(train, test, n_per_group=10, min_train=20, min_test=10):
    tr = train.groupby("user_id").size().rename("n_train")
    te = test.groupby("user_id").size().rename("n_test")
    el = pd.concat([tr, te], axis=1).dropna()
    el = el[(el.n_train >= min_train) & (el.n_test >= min_test)].astype(int)
    q1, q2 = el.n_train.quantile([1 / 3, 2 / 3])
    el["activity_group"] = np.where(el.n_train <= q1, "low", np.where(el.n_train <= q2, "medium", "high"))
    rng = np.random.RandomState(SEED)
    chosen = []
    for g in ["low", "medium", "high"]:
        ids = np.sort(el.index[el.activity_group == g].values)
        chosen += list(rng.choice(ids, n_per_group, replace=False))
    out = el.loc[sorted(chosen)].reset_index().rename(columns={"index": "user_id"})
    return out, {"eligible_users": len(el), "tercile_cuts": (float(q1), float(q2))}


def build_all(force=False):
    SHARED_DIR.mkdir(parents=True, exist_ok=True)
    f_tr = SHARED_DIR / "train.csv.gz"
    if f_tr.exists() and not force:
        return
    df, log = load_clean_ratings()
    train, test, m1 = _split(df, 0.20, SEED)
    train_sub, val, m2 = _split(train, 0.20, SEED)
    targets, tinfo = select_target_users(train, test)
    cols = ["user_id", "item_id", "rating"]
    train[cols].to_csv(f_tr, index=False)
    test[cols].to_csv(SHARED_DIR / "test.csv.gz", index=False)
    train_sub[cols].to_csv(SHARED_DIR / "train_sub.csv.gz", index=False)
    val[cols].to_csv(SHARED_DIR / "val.csv.gz", index=False)
    targets.to_csv(SHARED_DIR / "target_users.csv", index=False)
    with open(SHARED_DIR / "split_report.txt", "w") as f:
        f.write("Split report (seed=%d)\n" % SEED)
        for k, v in log.items():
            f.write(f"{k}: {v}\n")
        f.write(f"test rows: {len(test)} ({len(test)/len(df)*100:.2f}%), repair moves: {m1}\n")
        f.write(f"train (80% portion) rows: {len(train)}\n")
        f.write(f"validation rows: {len(val)} ({len(val)/len(train)*100:.2f}% of train), repair moves: {m2}\n")
        f.write(f"train_sub rows: {len(train_sub)}\n")
        f.write(f"eligible target users: {tinfo['eligible_users']}, tercile cuts (train count): {tinfo['tercile_cuts']}\n")
        f.write("Selected target users per activity group: 10 low / 10 medium / 10 high\n")


def load_split():
    build_all()
    rd = lambda n: pd.read_csv(SHARED_DIR / n)
    return {"train": rd("train.csv.gz"), "test": rd("test.csv.gz"),
            "train_sub": rd("train_sub.csv.gz"), "val": rd("val.csv.gz"),
            "targets": rd("target_users.csv")}


class RatingMatrix:
    """Sparse user-item matrix built from a ratings DataFrame (missing != 0).
    Users / items are mapped to dense indices over the FULL dataset so that
    all splits share one index space."""
    def __init__(self, df, user_ids, item_ids):
        self.user_ids, self.item_ids = np.asarray(user_ids), np.asarray(item_ids)
        self.u_map = {u: k for k, u in enumerate(self.user_ids)}
        self.i_map = {i: k for k, i in enumerate(self.item_ids)}
        r = df["user_id"].map(self.u_map).values
        c = df["item_id"].map(self.i_map).values
        v = df["rating"].values.astype(float)
        self.m, self.n = len(self.user_ids), len(self.item_ids)
        self.R = sp.csr_matrix((v, (r, c)), shape=(self.m, self.n))          # ratings
        self.B = sp.csr_matrix((np.ones_like(v), (r, c)), shape=(self.m, self.n))  # observed mask
        self.cnt = np.asarray(self.B.sum(axis=1)).ravel()
        s = np.asarray(self.R.sum(axis=1)).ravel()
        self.mu = np.divide(s, self.cnt, out=np.full(self.m, np.nan), where=self.cnt > 0)
        # centered matrix: values only at observed positions (full-history user mean)
        Rc = self.R.copy()
        Rc.data = Rc.data - np.repeat(self.mu, np.diff(Rc.indptr))
        self.Rc = Rc
        self.Rc2 = Rc.multiply(Rc).tocsr()
        self.R2 = self.R.multiply(self.R).tocsr()
        self.Rcsc = self.R.tocsc()
        self.Bcsc = self.B.tocsc()
        self.Rccsc = self.Rc.tocsc()

    def uidx(self, uid): return self.u_map[uid]


def full_index(*dfs):
    allr = pd.concat(dfs)
    return np.sort(allr["user_id"].unique()), np.sort(allr["item_id"].unique())
