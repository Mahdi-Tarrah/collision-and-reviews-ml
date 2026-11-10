"""Decode each video once into a compact frame cache (JPEG bytes at 10 fps, 224 px high).

Training only needs the seconds that can end a clip: the last 7 s before the event for positive
videos, and three 7-second windows spread over each negative video. Test videos keep their last
7 s, which is where every test clip ends. The cache is ~6 GB instead of ~150 GB of raw frames.
"""
from __future__ import annotations

import argparse
import pickle
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from common import ART, test_meta, train_meta

FPS, H, W, WINDOW = 10, 224, 398, 7.0


def read_window(path: str, t_end: float, seconds: float = WINDOW):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur = n / fps
    t_end = min(t_end, dur)
    t0 = max(0.0, t_end - seconds)
    times = np.arange(t0, t_end - 1e-6, 1.0 / FPS)
    want = set(np.minimum(np.round(times * fps).astype(int), n - 1).tolist())
    frames, i = [], int(min(want)) if want else 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    last = max(want) if want else -1
    while i <= last:
        ok, fr = cap.read()
        if not ok:
            break
        if i in want:
            fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
            frames.append(cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())
        i += 1
    cap.release()
    return {"t_end": float(t_end), "duration": float(dur), "frames": frames}


def job(args):
    vid, path, kind, t_event = args
    cap = cv2.VideoCapture(path)
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 30.0)
    cap.release()
    if kind == "pos":
        wins = [read_window(path, t_event)]
    elif kind == "neg":
        wins = [read_window(path, e) for e in np.linspace(min(dur, 10.0), dur, 3)]
    else:  # test: the end of the clip
        wins = [read_window(path, dur)]
    return vid, wins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    tr, te = train_meta(), test_meta()
    jobs = [(r.id, r.path, "pos" if r.label == 1 else "neg", getattr(r, "time_of_event", np.nan)) for r in tr.itertuples()]
    jobs += [("test_" + r.id, r.path, "test", np.nan) for r in te.itertuples()]
    cache = {}
    with ProcessPoolExecutor(args.workers) as ex:
        for k, (vid, wins) in enumerate(ex.map(job, jobs, chunksize=4)):
            cache[vid] = wins
            if k % 100 == 0:
                print(f"{k}/{len(jobs)}", flush=True)
    with open(ART / "frames.pkl", "wb") as f:
        pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)
    print("saved", len(cache))


if __name__ == "__main__":
    main()
