"""Finds the pigs in a picture (the YOLO11n detector).

A frame goes in; a list of boxes comes out, one per pig, each with a confidence score. The model is a
YOLO11n network trained on one class (pig) and exported to ONNX. It has no post-processing inside,
so this module does that work itself: it pads the frame to a square (letterbox), keeps the boxes
whose score passes the threshold, removes duplicate boxes on the same pig (non-maximum suppression)
and maps the boxes back to the original frame. The decoding is ported from the research repo's
`deploy/check_handover.py`.

Boxes come out as (x1, y1, x2, y2, score) in the pixels of whatever frame was passed in. Callers
must resize frames to 1280x720 first (the training camera's size), because the behaviour model's
feature formulas assume that frame size.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

MODELS = Path(__file__).resolve().parent.parent / "models"
DETECTOR_DIR = MODELS / "detector"


def letterbox(img: np.ndarray, size: int = 640, pad: int = 114):
    """Resizes a picture to fit a square without stretching it, filling the spare space with grey.

    The model only accepts square input. Scaling the longer side to `size` and padding the shorter
    side keeps pigs the right shape.

    Args:
        img: The picture as a BGR array of shape (height, width, 3).
        size: Side length of the square output, in pixels.
        pad: Grey level (0 to 255) used for the padding.

    Returns:
        A tuple of the padded image, the scale factor applied to the original, and the (left, top)
        padding in pixels. The last two are needed to map boxes back to the original picture.
    """
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = (size - nw) / 2, (size - nh) / 2
    out = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    out = cv2.copyMakeBorder(out, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(pad, pad, pad))
    return out, r, (left, top)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    """Removes duplicate boxes drawn around the same pig (non-maximum suppression).

    Boxes are visited from the highest score down. Each box is kept, and any lower-scoring box that
    overlaps it by `iou_thr` or more is discarded as a duplicate.

    Args:
        boxes: Candidate boxes, shape (N, 4), each row (x1, y1, x2, y2).
        scores: Confidence of each box, shape (N,).
        iou_thr: Overlap (0 to 1) above which a lower-scoring box counts as a duplicate.

    Returns:
        Indices of the boxes to keep, best score first.
    """
    order = scores.argsort()[::-1]
    keep = []
    while len(order):
        i = order[0]
        keep.append(int(i))
        if len(order) == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0]); yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2]); yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / np.maximum(area_i + area_r - inter, 1e-9)
        order = rest[iou < iou_thr]
    return keep


@lru_cache(maxsize=1)
def _session_and_config() -> tuple[ort.InferenceSession, dict]:
    """Loads the ONNX detector and its `config.json` once and reuses them.

    Returns:
        The ONNX Runtime session and the parsed config (input size and name, model file).
    """
    cfg = json.loads((DETECTOR_DIR / "config.json").read_text())
    sess = ort.InferenceSession(str(DETECTOR_DIR / cfg["file"]), providers=["CPUExecutionProvider"])
    return sess, cfg


def default_conf() -> float:
    """Returns the confidence a box needs to count as a pig.

    The default is 0.25, the value the detector was evaluated at. Set the environment variable
    `PIGSENSE_DETECTOR_CONF` to change it. A sweep on the held-out clip found 0.6 gave the best
    balance of false boxes and missed pigs; 0.8 (the Edge Impulse export value) misses many pigs.

    Returns:
        The threshold, a number strictly between 0 and 1.

    Raises:
        ValueError: If `PIGSENSE_DETECTOR_CONF` is set but is not a number between 0 and 1.
    """
    raw = os.environ.get("PIGSENSE_DETECTOR_CONF", "").strip()
    if not raw:
        return 0.25
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"PIGSENSE_DETECTOR_CONF must be a number, got {raw!r}") from None
    if not 0 < value < 1:
        raise ValueError(f"PIGSENSE_DETECTOR_CONF must be between 0 and 1, got {value!r}")
    return value


def detect(frame_bgr: np.ndarray, conf: float | None = None, iou_thr: float = 0.7) -> np.ndarray:
    """Finds the pigs in one frame.

    Args:
        frame_bgr: The frame as a BGR array (OpenCV order), already resized to 1280x720.
        conf: Minimum score for a box to be kept. Uses `default_conf()` when not given.
        iou_thr: Overlap above which two boxes are treated as the same pig and the weaker one is dropped.

    Returns:
        An array of shape (N, 5), each row (x1, y1, x2, y2, score), in the pixels of `frame_bgr`.
        An empty (0, 5) array when no pig is found.
    """
    conf = default_conf() if conf is None else conf
    sess, cfg = _session_and_config()
    size = cfg["input"]["shape"][2]
    img, r, (dx, dy) = letterbox(frame_bgr, size)
    x = img[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    out = sess.run(None, {cfg["input"]["name"]: x})[0][0].T
    out = out[out[:, 4] >= conf]
    if len(out) == 0:
        return np.zeros((0, 5), dtype=np.float32)
    xyxy = np.stack([out[:, 0] - out[:, 2] / 2, out[:, 1] - out[:, 3] / 2,
                      out[:, 0] + out[:, 2] / 2, out[:, 1] + out[:, 3] / 2], 1)
    keep = nms(xyxy, out[:, 4], iou_thr)
    xyxy = xyxy[keep]
    xyxy[:, [0, 2]] = (xyxy[:, [0, 2]] - dx) / r
    xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] - dy) / r
    h, w = frame_bgr.shape[:2]
    xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, w)
    xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, h)
    return np.column_stack([xyxy, out[keep, 4]]).astype(np.float32)
