"""Second stage: combine model probabilities with reviewer/product history, then adapt to the test prior.

* XGBoost stacker trained on the 100k 'stack' rows (never seen by the base models), 5-fold OOF;
* BBSE estimate of the test label distribution;
* per-class decision weights tuned for balanced accuracy (= expected accuracy on a balanced test);
* exact-duplicate override: a test review whose text is already labelled in training takes that label.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold

from common import ART, OUT, SEED, balanced_accuracy

PARAMS = dict(objective="multi:softprob", num_class=5, eta=0.05, max_depth=6, subsample=0.8,
              colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0, tree_method="hist",
              eval_metric="mlogloss", nthread=4, seed=SEED)


def load(base_models=("deberta", "tfidf")):
    splits = pd.read_pickle(ART / "splits.pkl")
    y = splits.loc[splits["split"] == "stack", "overall"].to_numpy()
    f_stack, f_test = pd.read_pickle(ART / "feat_stack.pkl"), pd.read_pickle(ART / "feat_test.pkl")
    P = {m: (np.load(ART / f"{m}_stack.npy"), np.load(ART / f"{m}_test.npy")) for m in base_models}
    return y, f_stack.reset_index(drop=True), f_test.reset_index(drop=True), P


def design(feats: pd.DataFrame, probs: dict, which: str, cols_hist=True) -> pd.DataFrame:
    parts = []
    for m, p in probs.items():
        parts.append(pd.DataFrame(p, columns=[f"{m}_p{k}" for k in range(1, 6)]))
        parts.append(pd.Series(p @ np.arange(1, 6), name=f"{m}_ev"))
    X = pd.concat(parts, axis=1)
    if cols_hist:
        X = pd.concat([X, feats.reset_index(drop=True)], axis=1)
    return X


def oof_stack(X: pd.DataFrame, y: np.ndarray, folds: int = 5, rounds: int = 2000):
    oof = np.zeros((len(y), 5), dtype=np.float32)
    best = []
    for tr, va in StratifiedKFold(folds, shuffle=True, random_state=SEED).split(X, y):
        dtr, dva = xgb.DMatrix(X.iloc[tr], y[tr] - 1), xgb.DMatrix(X.iloc[va], y[va] - 1)
        bst = xgb.train(PARAMS, dtr, rounds, evals=[(dva, "va")], early_stopping_rounds=100, verbose_eval=False)
        oof[va] = bst.predict(dva, iteration_range=(0, bst.best_iteration + 1))
        best.append(bst.best_iteration + 1)
    return oof, int(np.mean(best))


def fit_full(X, y, rounds):
    return xgb.train(PARAMS, xgb.DMatrix(X, y - 1), rounds)


def tune_weights(p: np.ndarray, y: np.ndarray, iters: int = 4) -> np.ndarray:
    """Per-class multipliers that maximise balanced accuracy (coordinate search in log space)."""
    w = 1.0 / np.bincount(y - 1, minlength=5) * len(y) / 5  # start from 1/prior
    grid = np.exp(np.linspace(-1.5, 1.5, 31))
    for _ in range(iters):
        for k in range(5):
            scores = []
            for g in grid:
                w2 = w.copy(); w2[k] = w[k] * g
                scores.append(balanced_accuracy(y, (p * w2).argmax(1) + 1))
            w[k] *= grid[int(np.argmax(scores))]
    return w / w.sum()


def honest_weighted_score(p, y, seed=SEED):
    """Tune weights on one half, score on the other (and vice versa) to avoid optimism."""
    rng = np.random.default_rng(seed)
    half = rng.random(len(y)) < 0.5
    preds = np.zeros(len(y), dtype=int)
    for a, b in ((half, ~half), (~half, half)):
        preds[b] = (p[b] * tune_weights(p[a], y[a])).argmax(1) + 1
    return balanced_accuracy(y, preds), preds


def bbse(p_val: np.ndarray, y_val: np.ndarray, p_test: np.ndarray) -> np.ndarray:
    """Black-box shift estimation: solve C q = mu with C the validation confusion matrix."""
    pred_v, pred_t = p_val.argmax(1), p_test.argmax(1)
    prior = np.bincount(y_val - 1, minlength=5) / len(y_val)
    C = np.zeros((5, 5))
    for j in range(5):
        C[:, j] = np.bincount(pred_v[y_val - 1 == j], minlength=5) / max(1, (y_val - 1 == j).sum()) * prior[j]
    mu = np.bincount(pred_t, minlength=5) / len(pred_t)
    w = np.linalg.lstsq(C, mu, rcond=None)[0].clip(0)
    q = w * prior
    return q / q.sum()


def report(name, p, y):
    pred = p.argmax(1) + 1
    bal_w, _ = honest_weighted_score(p, y)
    return {"model": name, "accuracy_natural": float(np.mean(pred == y)),
            "balanced_acc_raw": balanced_accuracy(y, pred), "balanced_acc_corrected": bal_w}


def main():
    y, f_stack, f_test, P = load()
    rows = []
    for m in P:
        rows.append(report(m, P[m][0], y))
    X_text = design(f_stack, {m: P[m][0] for m in P}, "stack", cols_hist=False)
    oof_text, _ = oof_stack(X_text, y)
    rows.append(report("stack: text models only", oof_text, y))
    X = design(f_stack, {m: P[m][0] for m in P}, "stack")
    oof, rounds = oof_stack(X, y)
    rows.append(report("stack: text + history + metadata", oof, y))

    # exact-duplicate override on OOF
    dup = f_stack["dup_n"].to_numpy() > 0
    w = tune_weights(oof, y)
    pred = (oof * w).argmax(1) + 1
    pred_dup = pred.copy()
    pred_dup[dup] = np.rint(f_stack.loc[dup, "dup_mean"]).astype(int)
    res = pd.DataFrame(rows)
    print(res.round(4).to_string(index=False))
    print(f"final OOF balanced acc (weights tuned on all OOF) {balanced_accuracy(y, pred):.4f} | with dup override "
          f"{balanced_accuracy(y, pred_dup):.4f}")

    bst = fit_full(X, y, rounds)
    Xt = design(f_test, {m: P[m][1] for m in P}, "test")
    p_test = bst.predict(xgb.DMatrix(Xt))
    q = bbse(P["deberta"][0], y, P["deberta"][1])
    print("BBSE test prior (deberta):", np.round(q, 3))
    pred_t = (p_test * w).argmax(1) + 1
    dup_t = f_test["dup_n"].to_numpy() > 0
    pred_t[dup_t] = np.rint(f_test.loc[dup_t, "dup_mean"]).astype(int)
    out = OUT / "rating_model"
    pd.DataFrame({"predicted": pred_t}).to_csv(out / "test_predictions.csv", index=False)
    res.to_csv(out / "results.csv", index=False)
    np.save(ART / "stack_oof.npy", oof)
    np.save(ART / "stack_test.npy", p_test)
    json.dump({"weights": w.tolist(), "rounds": rounds, "bbse_prior": q.tolist(),
               "test_pred_share": (np.bincount(pred_t - 1, minlength=5) / len(pred_t)).tolist()},
              open(out / "final_config.json", "w"), indent=1)
    print("test prediction shares:", np.round(np.bincount(pred_t - 1, minlength=5) / len(pred_t), 3))


if __name__ == "__main__":
    main()
