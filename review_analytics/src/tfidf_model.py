"""Word/phrase baseline: TF-IDF (1-2 grams) + multinomial logistic regression on all 'fit' rows."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from common import ART, balanced_accuracy, load_test, load_train


def text(df: pd.DataFrame) -> pd.Series:
    return (df["summary"].fillna("") + " . " + df["reviewText"].fillna("").astype(str)).str.lower()


def main():
    t0 = time.time()
    train = load_train()
    splits = pd.read_pickle(ART / "splits.pkl")
    test = load_test()
    fit = splits["split"].values == "fit"
    stack = ~fit

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=800_000, sublinear_tf=True,
                          token_pattern=r"(?u)\b\w[\w']*\b", dtype=np.float32)
    X_fit = vec.fit_transform(text(train[fit]))
    X_stack = vec.transform(text(train[stack]))
    X_test = vec.transform(text(test))
    y_fit = train.loc[fit, "overall"].values
    print(f"vectorised {X_fit.shape} in {time.time() - t0:.0f}s", flush=True)

    clf = LogisticRegression(C=2.0, max_iter=300, solver="saga", tol=1e-3)
    clf.fit(X_fit, y_fit)
    p_stack = clf.predict_proba(X_stack).astype(np.float32)
    p_test = clf.predict_proba(X_test).astype(np.float32)
    y_stack = train.loc[stack, "overall"].values
    pred = p_stack.argmax(1) + 1
    print(f"stack acc {np.mean(pred == y_stack):.4f} | balanced acc {balanced_accuracy(y_stack, pred):.4f} "
          f"| {time.time() - t0:.0f}s", flush=True)
    np.save(ART / "tfidf_stack.npy", p_stack)
    np.save(ART / "tfidf_test.npy", p_test)


if __name__ == "__main__":
    main()
