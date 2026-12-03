"""Frame-to-frame box tracker: greedy IoU matching, not the ByteTrack used in the research evaluation.

farm-monitoring's own accuracy numbers (identity switches per 5 min, etc.) come from ByteTrack and
do not apply to this tracker. This is only here to give the behaviour model a speed feature and a
stable-enough track id across the short window a single upload covers; it is not validated.
"""
from __future__ import annotations

import numpy as np


def _iou_xyxy(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    xx1 = np.maximum(a[:, None, 0], b[None, :, 0]); yy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    xx2 = np.minimum(a[:, None, 2], b[None, :, 2]); yy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / np.maximum(area(a)[:, None] + area(b)[None, :] - inter, 1e-9)


class GreedyIouTracker:
    def __init__(self, iou_threshold: float = 0.3, max_missed: int = 3):
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self._next_id = 0
        self._tracks: dict[int, dict] = {}  # id -> {"box": xyxy, "missed": int}

    def update(self, boxes_xyxy: np.ndarray) -> list[int]:
        """Assign a track id to each row of boxes_xyxy (frame's detections, any order)."""
        assigned = [-1] * len(boxes_xyxy)
        if self._tracks and len(boxes_xyxy):
            track_ids = list(self._tracks.keys())
            track_boxes = np.array([self._tracks[t]["box"] for t in track_ids])
            iou = _iou_xyxy(boxes_xyxy, track_boxes)
            pairs = [(iou[i, j], i, j) for i in range(iou.shape[0]) for j in range(iou.shape[1])
                     if iou[i, j] >= self.iou_threshold]
            pairs.sort(reverse=True)
            used_rows, used_tracks = set(), set()
            for score, i, j in pairs:
                if i in used_rows or j in used_tracks:
                    continue
                used_rows.add(i); used_tracks.add(j)
                assigned[i] = track_ids[j]
                self._tracks[track_ids[j]] = {"box": boxes_xyxy[i], "missed": 0}
            for j, tid in enumerate(track_ids):
                if j not in used_tracks:
                    self._tracks[tid]["missed"] += 1
        for i, tid in enumerate(assigned):
            if tid == -1:
                new_id = self._next_id
                self._next_id += 1
                self._tracks[new_id] = {"box": boxes_xyxy[i], "missed": 0}
                assigned[i] = new_id
        self._tracks = {t: v for t, v in self._tracks.items() if v["missed"] <= self.max_missed}
        return assigned
