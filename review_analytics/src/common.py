"""Shared paths, loading and cleaning for the Amazon electronics reviews."""
from __future__ import annotations

import html
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("REVIEWS_DATA_DIR", ROOT / "data" / "amazon_reviews"))
OUT = ROOT / "review_analytics" / "outputs"
ART = ROOT / "artifacts" / "reviews"
SEED = 42
LABELS = [1, 2, 3, 4, 5]

for p in (OUT, OUT / "figures", OUT / "rating_model", ART):
    p.mkdir(parents=True, exist_ok=True)


def _to_number(s: pd.Series) -> pd.Series:
    """`vote` is stored as text with thousands separators; missing means fewer than 2 votes."""
    return pd.to_numeric(s.astype("string").str.replace(",", "", regex=False), errors="coerce").fillna(0)


def normalise_brands(brand: pd.Series) -> pd.Series:
    """Merge spellings that differ only in case or surrounding spaces; keep the most frequent spelling."""
    counts = brand.value_counts()
    canonical = pd.Series(counts.index, index=counts.index.str.strip().str.lower())
    canonical = canonical[~canonical.index.duplicated()]
    return brand.str.strip().str.lower().map(canonical)


def load_products() -> pd.DataFrame:
    products = pd.read_csv(DATA / "title_brand.csv").drop_duplicates("asin")
    for col in ("title", "brand"):
        products[col] = products[col].map(html.unescape, na_action="ignore")
    return products


def load_train(cache: bool = True) -> pd.DataFrame:
    """Cleaned training reviews joined with product titles and brands."""
    path = ART / "train_clean.pkl"
    if cache and path.exists():
        return pd.read_pickle(path)
    df = pd.read_csv(DATA / "train_data.csv", low_memory=False)
    df["vote"] = _to_number(df["vote"])
    df["summary"] = df["summary"].fillna("")
    df = df.drop_duplicates(["reviewerID", "asin", "reviewText"]).reset_index(drop=True)
    df = df.merge(load_products(), on="asin", how="left", validate="m:1")
    df["brand"] = normalise_brands(df["brand"])
    df["date"] = pd.to_datetime(df["unixReviewTime"], unit="s")
    df["row_id"] = np.arange(len(df))
    if cache:
        df.to_pickle(path)
    return df


def load_test() -> pd.DataFrame:
    df = pd.read_csv(DATA / "test_data.csv", low_memory=False)
    df["vote"] = _to_number(df["vote"])
    df["summary"] = df["summary"].fillna("")
    df["date"] = pd.to_datetime(df["unixReviewTime"], unit="s")
    return df


def make_splits(df: pd.DataFrame, stack_n: int = 100_000, seed: int = SEED) -> pd.Series:
    """'fit' rows train the base models; the stratified 'stack' rows are never seen by them and
    are used to train/evaluate the stacker and to measure every model fairly."""
    rng = np.random.default_rng(seed)
    split = pd.Series("fit", index=df.index)
    frac = stack_n / len(df)
    for _, idx in df.groupby("overall").groups.items():
        idx = np.asarray(idx)
        take = rng.choice(idx, size=int(round(len(idx) * frac)), replace=False)
        split.loc[take] = "stack"
    return split


def balanced_accuracy(y_true, y_pred) -> float:
    """Mean per-class recall = expected accuracy (micro-F1) on a test set with equal class shares."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean([(y_pred[y_true == k] == k).mean() for k in np.unique(y_true)]))
