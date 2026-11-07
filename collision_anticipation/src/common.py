"""Paths, metadata loading and the Kaggle competition metric (mAP over three warning horizons) for the Nexar collision data."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("NEXAR_DATA_DIR", ROOT / "data" / "nexar"))
ART = ROOT / "artifacts" / "collision"
OUT = ROOT / "collision_anticipation" / "results"
HORIZONS = (0.5, 1.0, 1.5)
for p in (ART, OUT):
    p.mkdir(parents=True, exist_ok=True)


def train_meta() -> pd.DataFrame:
    """One row per training video: id, path, label, time_of_event, time_of_alert (+ conditions if present)."""
    frames = []
    for label, sub in ((1, "positive"), (0, "negative")):
        folder = DATA / "train" / sub
        meta = folder / "metadata.csv"
        m = pd.read_csv(meta) if meta.exists() else pd.DataFrame({"file_name": sorted(p.name for p in folder.glob("*.mp4"))})
        m["path"] = [str(folder / f) for f in m["file_name"]]
        m["label"] = label
        frames.append(m)
    df = pd.concat(frames, ignore_index=True)
    df["id"] = df["file_name"].str.replace(".mp4", "", regex=False)
    return df


def test_meta() -> pd.DataFrame:
    """Test videos with their split (public/private), label and time-to-accident when available."""
    rows = []
    for split in ("test-public", "test-private"):
        for sub, label in (("positive", 1), ("negative", 0)):
            for p in sorted((DATA / split / sub).glob("*.mp4")):
                rows.append({"id": p.stem, "path": str(p), "split": split, "label": label})
    df = pd.DataFrame(rows)
    tta = DATA / "time_to_accident_test_map.csv"
    if tta.exists():
        m = pd.read_csv(tta, dtype={"id": str})
        m["id"] = m["id"].astype(str).str.zfill(5)
        df = df.merge(m, on="id", how="left")
    return df


def competition_map(df: pd.DataFrame, score_col: str = "score") -> dict:
    """mAP over warning horizons: AP of (positives clipped at horizon h + all negatives), averaged over h."""
    out = {}
    neg = df[df["label"] == 0]
    for h in HORIZONS:
        pos = df[(df["label"] == 1) & np.isclose(df["time_to_accident"], h)]
        sub = pd.concat([pos, neg])
        out[f"AP@{h}s"] = average_precision_score(sub["label"], sub[score_col]) if len(pos) else float("nan")
    out["mAP"] = float(np.nanmean([out[f"AP@{h}s"] for h in HORIZONS]))
    return out
