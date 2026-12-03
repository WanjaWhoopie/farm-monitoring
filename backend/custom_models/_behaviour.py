"""Box-geometry behaviour model: 9 features per box, then the HistGradientBoostingClassifier ONNX.

Feature formulas and the alphabetical-vs-reporting class order mismatch are from
backend/models/behaviour/config.json, which mirrors farm-monitoring's
scripts/activity_budget.py build_features() exactly. See that config.json for the full spec.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import onnxruntime as ort

MODELS = Path(__file__).resolve().parent.parent / "models"
BEHAVIOUR_DIR = MODELS / "behaviour"
FRAME_W, FRAME_H = 1280, 720
REPORTING_ORDER = ["sleep", "investigating", "eat", "standing", "lying", "walk", "drink"]


@lru_cache(maxsize=1)
def _session_and_config() -> tuple[ort.InferenceSession, dict]:
    cfg = json.loads((BEHAVIOUR_DIR / "config.json").read_text())
    sess = ort.InferenceSession(str(BEHAVIOUR_DIR / cfg["files"]["onnx"]), providers=["CPUExecutionProvider"])
    return sess, cfg


def _pair_iou(boxes_xywh: np.ndarray) -> np.ndarray:
    x, y, w, h = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
    x1, y1, x2, y2 = x, y, x + w, y + h
    xx1 = np.maximum(x1[:, None], x1[None, :]); yy1 = np.maximum(y1[:, None], y1[None, :])
    xx2 = np.minimum(x2[:, None], x2[None, :]); yy2 = np.minimum(y2[:, None], y2[None, :])
    inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
    area = w * h
    return inter / np.maximum(area[:, None] + area[None, :] - inter, 1e-9)


def build_features(rows: pd.DataFrame, half_window: int = 2) -> pd.DataFrame:
    """rows: one row per (track_id, frame) with x, y, width, height, elapsed_seconds, frame.

    Mirrors farm-monitoring's activity_budget.build_features for live, single-clip input
    (one camera, no clip_id grouping needed).
    """
    df = rows.reset_index(drop=True)
    f = pd.DataFrame(index=df.index)
    f["cx"] = (df["x"] + df["width"] / 2) / FRAME_W
    f["cy"] = (df["y"] + df["height"] / 2) / FRAME_H
    f["w"], f["h"] = df["width"] / FRAME_W, df["height"] / FRAME_H
    f["log_area"] = np.log(df["width"] * df["height"])
    f["aspect"] = df["width"] / df["height"]
    speed = np.full(len(df), np.nan)
    for _, ix in df.groupby("track_id", sort=False).indices.items():
        g = df.iloc[ix]
        cx, cy = (g["x"] + g["width"] / 2).to_numpy(), (g["y"] + g["height"] / 2).to_numpy()
        t = g["elapsed_seconds"].to_numpy()
        n = len(g)
        lo = np.clip(np.arange(n) - half_window, 0, n - 1)
        hi = np.clip(np.arange(n) + half_window, 0, n - 1)
        dt = t[hi] - t[lo]
        d = np.hypot(cx[hi] - cx[lo], cy[hi] - cy[lo])
        speed[ix] = np.where(dt > 0, d / np.where(dt > 0, dt, 1), np.nan)
    f["speed_px_s"] = speed
    nn = np.full(len(df), np.nan); mx = np.full(len(df), np.nan)
    for _, ix in df.groupby("frame").indices.items():
        b = df.iloc[ix][["x", "y", "width", "height"]].to_numpy(float)
        if len(b) < 2:
            nn[ix] = np.inf
            mx[ix] = 0.0
            continue
        c = b[:, :2] + b[:, 2:] / 2
        d = np.hypot(c[:, None, 0] - c[None, :, 0], c[:, None, 1] - c[None, :, 1])
        np.fill_diagonal(d, np.inf)
        iou = _pair_iou(b)
        np.fill_diagonal(iou, 0)
        nn[ix] = d.min(1); mx[ix] = iou.max(1)
    f["nearest_pig_px"], f["max_overlap_other"] = nn, mx
    return f


def predict_behaviour(rows: pd.DataFrame) -> pd.DataFrame:
    """rows: output of build_features, or a frame with those columns already. Returns reporting-order probs."""
    sess, cfg = _session_and_config()
    names = [feat["name"] for feat in cfg["features"]]
    x = rows[names].to_numpy(np.float32)
    labels, probs = sess.run(None, {"features": x})
    probs = np.asarray(probs)
    classes = cfg["output_classes"]
    out = pd.DataFrame(probs, columns=classes)[REPORTING_ORDER]
    out.insert(0, "label", np.asarray(labels).astype(str))
    return out
