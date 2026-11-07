"""Clean the data, create the fit/stack split and pre-tokenise text for the transformer.

Long reviews are truncated head + tail: the opening states what the product is, the ending
usually holds the verdict, so the middle is what gets dropped.
"""
from __future__ import annotations

import argparse
import pickle

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from common import ART, ROOT, load_test, load_train, make_splits

SUMMARY_TOKENS = 32


def encode(tok, summaries, reviews, max_len: int, batch: int = 4096) -> list[np.ndarray]:
    out = []
    cls, sep = tok.cls_token_id, tok.sep_token_id
    for i in range(0, len(reviews), batch):
        s_ids = tok(list(summaries[i:i + batch]), add_special_tokens=False)["input_ids"]
        r_ids = tok(list(reviews[i:i + batch]), add_special_tokens=False)["input_ids"]
        for s, r in zip(s_ids, r_ids):
            s = s[:SUMMARY_TOKENS]
            budget = max_len - len(s) - 3
            if len(r) > budget:
                head = int(budget * 0.75)
                r = r[:head] + r[len(r) - (budget - head):]
            out.append(np.asarray([cls] + s + [sep] + r + [sep], dtype=np.int32))
        print(f"  tokenised {min(i + batch, len(reviews)):,}/{len(reviews):,}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "artifacts" / "models" / "deberta-v3-base"))
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--cap", type=int, default=90_000, help="max training rows per rating for the transformer")
    ap.add_argument("--tag", default="", help="suffix for the token cache of a second tokenizer")
    args = ap.parse_args()

    train = load_train()
    train["split"] = make_splits(train)
    test = load_test()
    print(train.shape, test.shape, train["split"].value_counts().to_dict())

    # transformer training subset: fit rows, capped per class to soften the 55% five-star skew
    rng = np.random.default_rng(0)
    fit = train[train["split"] == "fit"]
    parts = [g.loc[rng.permutation(g.index)[:args.cap]] for _, g in fit.groupby("overall")]
    tr_idx = np.sort(np.concatenate([p.index.values for p in parts]))
    train["tf_train"] = False
    train.loc[tr_idx, "tf_train"] = True
    if not args.tag:
        train[["row_id", "overall", "split", "tf_train"]].to_pickle(ART / "splits.pkl")
    else:  # reuse the exact same split and training subset
        train["tf_train"] = pd.read_pickle(ART / "splits.pkl")["tf_train"].values
    print("transformer train rows", len(tr_idx), train.loc[tr_idx, "overall"].value_counts().sort_index().to_dict())

    tok = AutoTokenizer.from_pretrained(args.model)
    need = train.index[(train["tf_train"]) | (train["split"] == "stack")]
    ids = encode(tok, train.loc[need, "summary"].tolist(), train.loc[need, "reviewText"].tolist(), args.max_len)
    with open(ART / f"tok_train{args.tag}.pkl", "wb") as f:
        pickle.dump({"index": need.values, "ids": ids}, f)
    ids_t = encode(tok, test["summary"].tolist(), test["reviewText"].astype(str).tolist(), args.max_len)
    with open(ART / f"tok_test{args.tag}.pkl", "wb") as f:
        pickle.dump({"ids": ids_t}, f)
    lens = np.array([len(x) for x in ids])
    print("token length median", np.median(lens), "| share at max", (lens >= args.max_len).mean().round(3))


if __name__ == "__main__":
    main()
