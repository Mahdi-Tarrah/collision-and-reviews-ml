"""Tabular features for the stacker: reviewer and product history, exact-duplicate lookup, metadata.

History for a 'stack' row is computed from every other training review (leave-one-out), which is
exactly the situation of a test row: its own label is unknown, everything else is known.
82% of test reviewers and 97% of test products also appear in the training data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import ART, load_test, load_train

STARS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}


def group_stats(train: pd.DataFrame, key: str, rows: pd.DataFrame, loo: bool, prefix: str) -> pd.DataFrame:
    """Mean rating, count and share of each rating for `key`, optionally leaving the row itself out."""
    onehot = pd.get_dummies(train["overall"]).astype(np.float32)
    onehot.columns = [f"k{c}" for c in onehot.columns]
    agg = onehot.groupby(train[key]).sum()
    agg["n"] = agg.sum(1)
    agg["s"] = (train["overall"]).groupby(train[key]).sum()
    a = agg.reindex(rows[key]).fillna(0).to_numpy()
    cnt, s, k = a[:, 5].copy(), a[:, 6].copy(), a[:, :5].copy()
    if loo:
        y = rows["overall"].to_numpy()
        cnt -= 1
        s -= y
        k[np.arange(len(y)), y - 1] -= 1
    with np.errstate(invalid="ignore", divide="ignore"):
        out = {f"{prefix}_n": cnt, f"{prefix}_mean": np.where(cnt > 0, s / cnt, np.nan)}
        for j in range(5):
            out[f"{prefix}_share{j + 1}"] = np.where(cnt > 0, k[:, j] / cnt, np.nan)
    return pd.DataFrame(out, index=rows.index)


def meta(df: pd.DataFrame) -> pd.DataFrame:
    txt = df["reviewText"].fillna("").astype(str)
    summ = df["summary"].fillna("").astype(str).str.lower().str.strip()
    stars = summ.str.extract(r"^(one|two|three|four|five) stars?$")[0].map(STARS)
    return pd.DataFrame({
        "verified": df["verified"].astype(float),
        "log_vote": np.log1p(df["vote"].astype(float)),
        "n_chars": txt.str.len(),
        "n_words": txt.str.split().str.len(),
        "summary_chars": summ.str.len(),
        "exclaim": txt.str.count("!"),
        "caps_share": txt.str.count(r"[A-Z]") / txt.str.len().clip(lower=1),
        "summary_stars": stars,
        "year": df["date"].dt.year,
    }, index=df.index)


def dup_lookup(train: pd.DataFrame, rows: pd.DataFrame, loo: bool) -> pd.DataFrame:
    """Same review text already labelled in training (identical texts never disagreed in our check)."""
    t = train["reviewText"].astype(str)
    g = train["overall"].groupby(t).agg(["sum", "count"])
    a = g.reindex(rows["reviewText"].astype(str)).fillna(0).to_numpy()
    s, n = a[:, 0], a[:, 1]
    if loo:
        s, n = s - rows["overall"].to_numpy(), n - 1
    with np.errstate(invalid="ignore", divide="ignore"):
        return pd.DataFrame({"dup_n": n, "dup_mean": np.where(n > 0, s / n, np.nan)}, index=rows.index)


def build(train: pd.DataFrame, rows: pd.DataFrame, loo: bool) -> pd.DataFrame:
    parts = [group_stats(train, "reviewerID", rows, loo, "user"),
             group_stats(train, "asin", rows, loo, "prod"),
             group_stats(train.assign(brand=train["brand"].fillna("?")), "brand",
                         rows.assign(brand=rows["brand"].fillna("?")), loo, "brand")[["brand_n", "brand_mean"]],
             dup_lookup(train, rows, loo), meta(rows)]
    return pd.concat(parts, axis=1).astype(np.float32)


def main():
    train = load_train()
    splits = pd.read_pickle(ART / "splits.pkl")
    stack = train[splits["split"].values == "stack"]
    test = load_test()
    brands = train.drop_duplicates("asin").set_index("asin")["brand"]
    test["brand"] = test["asin"].map(brands)
    f_stack = build(train, stack, loo=True)
    f_test = build(train, test, loo=False)
    f_stack.to_pickle(ART / "feat_stack.pkl")
    f_test.to_pickle(ART / "feat_test.pkl")
    print(f_stack.shape, f_test.shape)
    print("coverage stack: user", (f_stack.user_n > 0).mean().round(3), "prod", (f_stack.prod_n > 0).mean().round(3),
          "dup", (f_stack.dup_n > 0).mean().round(4))
    print("coverage test : user", (f_test.user_n > 0).mean().round(3), "prod", (f_test.prod_n > 0).mean().round(3),
          "dup", (f_test.dup_n > 0).mean().round(4))
    d = f_stack.dup_n > 0
    print("dup lookup accuracy on stack:", (np.rint(f_stack.loc[d, "dup_mean"]) == stack.loc[d, "overall"]).mean().round(4))


if __name__ == "__main__":
    main()
