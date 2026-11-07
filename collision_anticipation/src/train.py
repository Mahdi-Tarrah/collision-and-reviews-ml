"""Fine-tune a Kinetics-pretrained MViT-V2-S to predict an imminent collision from a 3.2 s clip.

Clips: 16 frames at 5 fps. A positive clip ends a random 0.25-2.0 s before the event (the test
horizons are 0.5/1.0/1.5 s); a negative clip ends anywhere in a normal-driving video.

    python train.py --mode val    # 80/20 split by video, picks the number of epochs
    python train.py --mode full --epochs N   # all 1,500 videos, then scores the official test set
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision.models.video import MViT_V2_S_Weights, mvit_v2_s

from common import ART, HORIZONS, OUT, competition_map, test_meta, train_meta

sys.path.insert(0, str(ART.parents[1] / "review_analytics" / "src"))
from gpu_guard import GpuGuard  # noqa: E402

T, STRIDE, SIZE, FPS = 16, 2, 224, 10
MEAN = np.array([0.43216, 0.394666, 0.37645], dtype=np.float32)
STD = np.array([0.22803, 0.22145, 0.216989], dtype=np.float32)


def decode(frames: list[bytes], end: int, rng=None) -> np.ndarray:
    idx = np.arange(end - (T - 1) * STRIDE - 1, end, STRIDE).clip(0, len(frames) - 1)
    imgs = [cv2.imdecode(np.frombuffer(frames[i], np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1] for i in idx]
    x = np.stack(imgs).astype(np.float32) / 255.0  # T,H,W,C
    if rng is not None:
        h, w = x.shape[1:3]
        s = rng.uniform(0.85, 1.0)
        ch, cw = int(h * s), int(w * s)
        y0, x0 = rng.integers(0, h - ch + 1), rng.integers(0, w - cw + 1)
        x = x[:, y0:y0 + ch, x0:x0 + cw]
        x = x * rng.uniform(0.8, 1.2) + rng.uniform(-0.08, 0.08)  # same jitter for every frame
        if rng.random() < 0.5:
            x = x[:, :, ::-1]
    x = np.stack([cv2.resize(f, (SIZE, SIZE), interpolation=cv2.INTER_AREA) for f in x.clip(0, 1)])
    x = (x - MEAN) / STD
    return np.ascontiguousarray(x.transpose(3, 0, 1, 2))  # C,T,H,W


class Clips:
    def __init__(self, cache, meta, train: bool, seed=0):
        self.cache, self.meta, self.train = cache, meta.reset_index(drop=True), train
        self.rng = np.random.default_rng(seed)
        self.need = (T - 1) * STRIDE + 1

    def sample(self, row, rng):
        wins = self.cache[row.id]
        if row.label == 1:
            f = wins[0]["frames"]
            h = rng.uniform(0.25, 2.0)
            end = len(f) - int(round(h * FPS))
        else:
            f = wins[rng.integers(len(wins))]["frames"]
            end = rng.integers(self.need, len(f) + 1)
        return decode(f, max(end, self.need), rng), float(row.label)

    def epoch(self, bs, clips_per_video=2):
        order = np.repeat(np.arange(len(self.meta)), clips_per_video)
        self.rng.shuffle(order)
        for i in range(0, len(order), bs):
            xs, ys = zip(*(self.sample(self.meta.iloc[j], self.rng) for j in order[i:i + bs]))
            yield torch.from_numpy(np.stack(xs)), torch.tensor(ys)


def val_clips(cache, meta):
    """Deterministic validation clips that mimic the test set: positives at 0.5/1.0/1.5 s, negatives at 3 ends."""
    items = []
    for r in meta.itertuples():
        wins = cache[r.id]
        if r.label == 1:
            f = wins[0]["frames"]
            for h in HORIZONS:
                items.append((f, len(f) - int(round(h * FPS)), 1, h, r.id))
        else:
            for w in wins:
                items.append((w["frames"], len(w["frames"]), 0, np.nan, r.id))
    return items


def build_model():
    m = mvit_v2_s(weights=MViT_V2_S_Weights.KINETICS400_V1)
    m.head[1] = nn.Linear(m.head[1].in_features, 1)
    return m


@torch.no_grad()
def score(model, items, bs=8, tta=True):
    model.eval()
    out = []
    for i in range(0, len(items), bs):
        xs = torch.from_numpy(np.stack([decode(f, e) for f, e, *_ in items[i:i + bs]])).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = torch.sigmoid(model(xs).float().squeeze(1))
            if tta:
                p = (p + torch.sigmoid(model(xs.flip(-1)).float().squeeze(1))) / 2
        out.append(p.cpu().numpy())
    model.train()
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["val", "full"], default="val")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--head_lr", type=float, default=5e-4)
    ap.add_argument("--duty", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    run = ART / f"mvit_{args.mode}"
    run.mkdir(parents=True, exist_ok=True)
    log_f = open(run / "train.log", "a", encoding="utf-8")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True); log_f.write(line + "\n"); log_f.flush()

    torch.manual_seed(args.seed)
    with open(ART / "frames.pkl", "rb") as f:
        cache = pickle.load(f)
    meta = train_meta()
    rng = np.random.default_rng(args.seed)
    if args.mode == "val":
        va_ids = set()
        for lab in (0, 1):
            ids = meta.loc[meta["label"] == lab, "id"].values
            va_ids |= set(rng.choice(ids, int(len(ids) * 0.2), replace=False))
        tr_meta, va_meta = meta[~meta["id"].isin(va_ids)], meta[meta["id"].isin(va_ids)]
        va_items = val_clips(cache, va_meta)
    else:
        tr_meta, va_meta, va_items = meta, None, None

    model = build_model().cuda()
    head = list(model.head.parameters())
    hid = {id(p) for p in head}
    opt = torch.optim.AdamW([{"params": [p for p in model.parameters() if id(p) not in hid], "lr": args.lr},
                             {"params": head, "lr": args.head_lr}], weight_decay=0.05)
    data = Clips(cache, tr_meta, True, args.seed)
    steps_ep = math.ceil(len(tr_meta) * 2 / args.bs)
    total = steps_ep * args.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr, args.head_lr], total_steps=total, pct_start=0.1)
    loss_fn = nn.BCEWithLogitsLoss()
    start, history = 0, []
    ck = run / "last.pt"
    if ck.exists():
        st = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        start, history = st["epoch"], st["history"]
        data.rng = np.random.default_rng(args.seed + 1000 * start)
        log(f"resumed at epoch {start}")
    guard = GpuGuard(max_temp=83, resume_temp=73, duty=args.duty, log=log)
    for ep in range(start, args.epochs):
        t0, tot, n = time.time(), 0.0, 0
        for x, y in data.epoch(args.bs):
            ts = time.time()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit = model(x.cuda(non_blocking=True)).float().squeeze(1)
            loss = loss_fn(logit, y.cuda())
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += loss.item() * len(y); n += len(y)
            guard.after_step(time.time() - ts)
        rec = {"epoch": ep + 1, "loss": tot / n, "minutes": (time.time() - t0) / 60}
        if va_items is not None:
            s = score(model, va_items)
            df = pd.DataFrame([(lab, h, vid) for _, _, lab, h, vid in va_items], columns=["label", "time_to_accident", "id"])
            df["score"] = s
            rec.update(competition_map(df))
        history.append(rec)
        log(json.dumps(rec))
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": ep + 1, "history": history}, ck)
    json.dump(history, open(run / "history.json", "w"), indent=1)
    json.dump(history, open(OUT / f"history_{args.mode}.json", "w"), indent=1)

    if args.mode == "full":
        te = test_meta()
        items = []
        for r in te.itertuples():
            f = cache["test_" + r.id][0]["frames"]
            for shift in (0, 2):  # clip ending at the last frame, and 0.2 s earlier
                items.append((f, len(f) - shift, r.label, np.nan, r.id))
        s = score(model, items)
        te["score"] = s.reshape(-1, 2).mean(1)
        te[["id", "score"]].rename(columns={"score": "target"}).to_csv(OUT / "kaggle_submission.csv", index=False)
        res = {split: competition_map(te[te["split"] == split]) for split in ("test-public", "test-private")}
        res["all"] = competition_map(te)
        json.dump(res, open(OUT / "test_scores.json", "w"), indent=1)
        te.to_csv(OUT / "test_predictions.csv", index=False)
        torch.save(model.state_dict(), run / "model.pt")
        log(f"test: {json.dumps(res)}")


if __name__ == "__main__":
    main()
