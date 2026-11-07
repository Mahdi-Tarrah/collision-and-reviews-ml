"""Fine-tune DeBERTa-v3 for 1-5 star rating prediction.

Laptop-safe and crash-tolerant:
* bf16 autocast, length-bucketed batches with dynamic padding;
* GpuGuard: duty-cycled steps + pause when the GPU runs hot;
* a full checkpoint (weights, optimiser, scheduler, position in the epoch) every `--ckpt_every`
  optimiser steps, so re-running the same command resumes exactly where it stopped.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup

from common import ART, ROOT, balanced_accuracy
from gpu_guard import GpuGuard, gpu_status


def batches_for_epoch(lengths: np.ndarray, bs: int, seed: int) -> list[np.ndarray]:
    """Deterministic length-bucketed batches (same order for the same seed, which makes resume exact)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(lengths))
    out = []
    chunk = bs * 64
    for i in range(0, len(perm), chunk):
        c = perm[i:i + chunk]
        c = c[np.argsort(lengths[c], kind="stable")]
        out += [c[j:j + bs] for j in range(0, len(c), bs)]
    order = rng.permutation(len(out))
    return [out[k] for k in order]


def collate(seqs: list[np.ndarray], pad_id: int):
    m = max(len(s) for s in seqs)
    ids = np.full((len(seqs), m), pad_id, dtype=np.int64)
    att = np.zeros((len(seqs), m), dtype=np.int64)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = s
        att[i, :len(s)] = 1
    return torch.from_numpy(ids), torch.from_numpy(att)


@torch.no_grad()
def predict(model, seqs, pad_id, device, bs=64):
    model.eval()
    order = np.argsort([len(s) for s in seqs])
    out = np.zeros((len(seqs), 5), dtype=np.float32)
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]
        ids, att = collate([seqs[j] for j in idx], pad_id)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=ids.to(device), attention_mask=att.to(device)).logits
        out[idx] = torch.softmax(logits.float(), -1).cpu().numpy()
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "artifacts" / "models" / "deberta-v3-base"))
    ap.add_argument("--out", default=str(ART / "deberta"))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--warmup", type=float, default=0.06)
    ap.add_argument("--label_smoothing", type=float, default=0.05)
    ap.add_argument("--ckpt_every", type=int, default=800)
    ap.add_argument("--eval_n", type=int, default=10_000)
    ap.add_argument("--duty", type=float, default=0.2)
    ap.add_argument("--max_temp", type=float, default=83)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="smoke test on a small subset")
    ap.add_argument("--tok", default="", help="token cache suffix (see prepare.py --tag)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    log_f = open(os.path.join(args.out, "train.log"), "a", encoding="utf-8")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    torch.manual_seed(args.seed)
    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True

    splits = pd.read_pickle(ART / "splits.pkl")
    with open(ART / f"tok_train{args.tok}.pkl", "rb") as f:
        tok = pickle.load(f)
    pos = {r: i for i, r in enumerate(tok["index"])}
    tr_rows = splits.index[splits["tf_train"]].values
    if args.limit:
        tr_rows = np.random.default_rng(0).choice(tr_rows, args.limit, replace=False)
    tr_seqs = [tok["ids"][pos[r]] for r in tr_rows]
    tr_y = splits.loc[tr_rows, "overall"].values - 1
    ev_rows = splits.index[splits["split"] == "stack"].values[: args.eval_n]
    ev_seqs = [tok["ids"][pos[r]] for r in ev_rows]
    ev_y = splits.loc[ev_rows, "overall"].values
    lengths = np.array([len(s) for s in tr_seqs])

    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=5).to(device)
    pad_id = model.config.pad_token_id or 0
    no_decay = ("bias", "LayerNorm.weight", "layernorm", "norm")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)], "weight_decay": 0.01},
        {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.98), eps=1e-6)
    steps_per_epoch = math.ceil(len(batches_for_epoch(lengths, args.bs, 0)) / args.accum)
    total = steps_per_epoch * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(total * args.warmup), total)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    ck = os.path.join(args.out, "last.pt")
    start_epoch, start_batch, gstep = 0, 0, 0
    if os.path.exists(ck):
        state = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        start_epoch, start_batch, gstep = state["epoch"], state["batch"], state["gstep"]
        log(f"resumed from epoch {start_epoch} batch {start_batch} step {gstep}")
    else:
        log(f"start: {len(tr_rows):,} rows, {steps_per_epoch:,} steps/epoch, {total:,} total steps, args={vars(args)}")

    def save(epoch, batch):
        tmp = ck + ".tmp"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch, "batch": batch, "gstep": gstep}, tmp)
        os.replace(tmp, ck)

    guard = GpuGuard(max_temp=args.max_temp, resume_temp=args.max_temp - 10, duty=args.duty, log=log)
    model.train()
    for epoch in range(start_epoch, args.epochs):
        batches = batches_for_epoch(lengths, args.bs, args.seed + epoch)
        b0 = start_batch if epoch == start_epoch else 0
        t_win, n_win, loss_win = time.time(), 0, 0.0
        opt.zero_grad(set_to_none=True)
        for bi in range(b0, len(batches)):
            t0 = time.time()
            idx = batches[bi]
            ids, att = collate([tr_seqs[j] for j in idx], pad_id)
            y = torch.from_numpy(tr_y[idx]).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=ids.to(device), attention_mask=att.to(device)).logits
            loss = loss_fn(logits.float(), y) / args.accum
            loss.backward()
            loss_win += loss.item() * args.accum
            n_win += len(idx)
            if (bi + 1) % args.accum == 0 or bi == len(batches) - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                gstep += 1
                if gstep % args.ckpt_every == 0:
                    save(epoch, bi + 1)
                if gstep % 100 == 0:
                    dt = time.time() - t_win
                    t, p = guard.last
                    log(f"ep {epoch} step {gstep}/{total} loss {loss_win / max(1, n_win / args.bs):.4f} "
                        f"{n_win / dt:.0f} rows/s lr {sched.get_last_lr()[0]:.2e} gpu {t:.0f}C {p:.0f}W")
                    t_win, n_win, loss_win = time.time(), 0, 0.0
            guard.after_step(time.time() - t0)
        save(epoch + 1, 0)
        start_batch = 0
        probs = predict(model, ev_seqs, pad_id, device)
        pred = probs.argmax(1) + 1
        log(f"epoch {epoch} done | eval acc {np.mean(pred == ev_y):.4f} | balanced acc {balanced_accuracy(ev_y, pred):.4f}")

    final = os.path.join(args.out, "final")
    model.save_pretrained(final, safe_serialization=True)
    json.dump(vars(args), open(os.path.join(args.out, "args.json"), "w"), indent=1)
    log(f"saved {final}")


if __name__ == "__main__":
    main()
