"""Follows each pig from one video frame to the next by matching overlapping boxes.

The detector only says "there are pigs here" for every frame on its own. To work out how fast a pig
moves, or what share of its time it spends eating, the same pig must keep the same number across
frames. This module hands out those numbers (track ids).

It uses a simple greedy rule: a box takes the id of the previous box it overlaps most. That is not
the ByteTrack tracker used in the research evaluation, so the research identity-switch numbers do
not apply here. It is good enough for the short clip behind a single upload and has not been
validated beyond that.
"""
from __future__ import annotations

import numpy as np


def _iou_xyxy(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Computes how much every box in one set overlaps every box in another.

    Overlap is "intersection over union" (IoU): the shared area divided by the combined area. It is
    1.0 for identical boxes and 0.0 for boxes that do not touch.

    Args:
        a: Boxes as an array of shape (N, 4), each row (x1, y1, x2, y2) in pixels.
        b: Boxes as an array of shape (M, 4), same layout.

    Returns:
        An (N, M) array where entry (i, j) is the IoU of box a[i] with box b[j].
    """
    xx1 = np.maximum(a[:, None, 0], b[None, :, 0]); yy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    xx2 = np.minimum(a[:, None, 2], b[None, :, 2]); yy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / np.maximum(area(a)[:, None] + area(b)[None, :] - inter, 1e-9)


class GreedyIouTracker:
    """Gives each pig a stable id across frames by greedily matching overlapping boxes.

    Call `update` once per frame, in time order. A detection joins the existing track it overlaps
    most (best pairs first, each track and detection used once). A detection that matches nothing
    starts a new track. A track that goes unmatched for more than `max_missed` frames is dropped,
    so a pig that leaves view and comes back gets a new id.

    Attributes:
        iou_threshold: Minimum overlap for a detection to continue an existing track.
        max_missed: How many frames in a row a track may go unmatched before it is dropped.
    """

    def __init__(self, iou_threshold: float = 0.3, max_missed: int = 3):
        """Creates an empty tracker.

        Args:
            iou_threshold: Minimum overlap (0 to 1) between a new box and a track's last box for
                them to count as the same pig.
            max_missed: Number of consecutive frames a pig may be missing before its track ends.
        """
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self._next_id = 0
        self._tracks: dict[int, dict] = {}  # id -> {"box": xyxy, "missed": int}

    def update(self, boxes_xyxy: np.ndarray) -> list[int]:
        """Assigns a track id to every detection in one frame.

        Args:
            boxes_xyxy: This frame's detections as an array of shape (N, 4), each row
                (x1, y1, x2, y2). The order does not matter.

        Returns:
            A list of N track ids, one per input row, in the same order. Existing pigs keep their
            id; new pigs get the next unused id.
        """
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
