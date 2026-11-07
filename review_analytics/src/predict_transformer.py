"""Class probabilities of the fine-tuned transformer for the held-out stack rows and the test set."""
from __future__ import annotations

import argparse
import pickle

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification

from common import ART, balanced_accuracy
from train_transformer import predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(ART / "deberta"))
    ap.add_argument("--name", default="deberta")
    ap.add_argument("--tok", default="")
    args = ap.parse_args()

    model = AutoModelForSequenceClassification.from_pretrained(f"{args.run}/final").to("cuda")
    pad_id = model.config.pad_token_id or 0
    splits = pd.read_pickle(ART / "splits.pkl")
    with open(ART / f"tok_train{args.tok}.pkl", "rb") as f:
        tok = pickle.load(f)
    pos = {r: i for i, r in enumerate(tok["index"])}
    rows = splits.index[splits["split"] == "stack"].values
    p_stack = predict(model, [tok["ids"][pos[r]] for r in rows], pad_id, "cuda")
    y = splits.loc[rows, "overall"].values
    pred = p_stack.argmax(1) + 1
    print(f"stack: acc {np.mean(pred == y):.4f} | balanced acc {balanced_accuracy(y, pred):.4f}")
    with open(ART / f"tok_test{args.tok}.pkl", "rb") as f:
        p_test = predict(model, pickle.load(f)["ids"], pad_id, "cuda")
    np.save(ART / f"{args.name}_stack.npy", p_stack)
    np.save(ART / f"{args.name}_test.npy", p_test)
    print("test prediction shares", np.bincount(p_test.argmax(1), minlength=5) / len(p_test))


if __name__ == "__main__":
    main()
