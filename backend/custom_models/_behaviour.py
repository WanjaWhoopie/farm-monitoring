"""Guesses what each pig is doing (eating, sleeping, walking, ...) from the shape and movement of its box.

The model never looks at the pig's pixels. For every tracked box it works out nine numbers (where the
pig is, how big and how wide its box is, how fast it moves, how close the nearest pig is and how
much the boxes overlap) and feeds them to a gradient-boosted decision-tree model exported to ONNX.
It returns a probability for each of seven behaviours.

The feature formulas, and the fact that the model's class order differs from the order the app
reports, are defined in `backend/models/behaviour/config.json`, which mirrors the research code
`scripts/activity_budget.py` (`build_features`). Keep the two in step.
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
    """Loads the ONNX model and its feature list once and reuses them.

    Returns:
        The ONNX Runtime session and the parsed `config.json` that sits beside the model file.
    """
    cfg = json.loads((BEHAVIOUR_DIR / "config.json").read_text())
    sess = ort.InferenceSession(str(BEHAVIOUR_DIR / cfg["files"]["onnx"]), providers=["CPUExecutionProvider"])
    return sess, cfg


def _pair_iou(boxes_xywh: np.ndarray) -> np.ndarray:
    """Computes how much each box overlaps every other box in the same frame.

    Args:
        boxes_xywh: Boxes as an array of shape (N, 4), each row (x, y, width, height) in pixels.

    Returns:
        An (N, N) array of overlap values (intersection over union, 0 to 1). The diagonal is 1
        because a box fully overlaps itself; callers zero it out.
    """
    x, y, w, h = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
    x1, y1, x2, y2 = x, y, x + w, y + h
    xx1 = np.maximum(x1[:, None], x1[None, :]); yy1 = np.maximum(y1[:, None], y1[None, :])
    xx2 = np.minimum(x2[:, None], x2[None, :]); yy2 = np.minimum(y2[:, None], y2[None, :])
    inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
    area = w * h
    return inter / np.maximum(area[:, None] + area[None, :] - inter, 1e-9)


def build_features(rows: pd.DataFrame, half_window: int = 2) -> pd.DataFrame:
    """Works out the nine behaviour features for every tracked box.

    The features are: position of the box centre (`cx`, `cy`), box size (`w`, `h`, `log_area`), box
    shape (`aspect`), the pig's speed (`speed_px_s`, from where its centre was a couple of samples
    earlier and later), the distance to the nearest other pig (`nearest_pig_px`) and the largest
    overlap with another pig's box (`max_overlap_other`). Positions and sizes are divided by the
    1280x720 frame size, so frames must be resized to that size before detection.

    This mirrors `build_features` in the research code for a single clip from one camera.

    Args:
        rows: One row per pig per sampled frame, with columns `track_id`, `frame`, `x`, `y`,
            `width`, `height` (box, in pixels) and `elapsed_seconds` (time of the frame).
        half_window: How many samples on each side of a box are used to measure speed.

    Returns:
        A DataFrame with the same index as `rows` and one column per feature. Speed is NaN where it
        cannot be measured (a track with a single sample).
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
    """Predicts a behaviour for every row of features.

    Args:
        rows: The output of `build_features`, or any DataFrame that already has the feature columns
            listed in the model's `config.json`.

    Returns:
        A DataFrame with one row per input row: a `label` column (the most likely behaviour) and one
        probability column per behaviour, in the order the app reports them (`REPORTING_ORDER`).
    """
    sess, cfg = _session_and_config()
    names = [feat["name"] for feat in cfg["features"]]
    x = rows[names].to_numpy(np.float32)
    labels, probs = sess.run(None, {"features": x})
    probs = np.asarray(probs)
    classes = cfg["output_classes"]
    out = pd.DataFrame(probs, columns=classes)[REPORTING_ORDER]
    out.insert(0, "label", np.asarray(labels).astype(str))
    return out
