"""Real vision adapter: detector -> greedy tracker -> behaviour model -> fusion rules.

Enable with: PIGSENSE_VISION_ADAPTER=custom_models.vision_model

Image uploads get a detection count that feeds the count rule only (one frame has no motion,
so no behaviour budget and no movement/rest/feeding evaluation).
Video uploads get the full 7-behaviour activity budget and the movement/rest/count/feeding rules.
See _fusion.py and _tracker.py for the real simplifications versus farm-monitoring's own pipeline.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from custom_models import _behaviour, _detector, _fusion, _tracker

SAMPLE_HZ = 2.0
MAX_DETECTIONS = 8000
FRAME_W, FRAME_H = 1280, 720
GUIDANCE_LABEL = {"movement": "low activity", "rest": "low activity", "feeding": "feeder failure",
                  "combined": "distress", "count": "missing pig, pig count anomaly"}
# feeding/count didn't fit any of guidance.py's original 5 categories, so feeder_check and
# pig_count were added there rather than forcing a misleading label onto an existing one.


def _events_for(fired: dict, severity: int, zscores: dict) -> list[dict]:
    events = []
    for rule, did_fire in fired.items():
        if did_fire:
            # No "confidence": a fired rule is a threshold decision, not a model probability.
            events.append({"label": GUIDANCE_LABEL.get(rule, rule), "rule": rule,
                           "severity": severity, "zscores": zscores})
    return events


def _analyze_image(path: Path, pen_id: str) -> dict:
    img = cv2.imread(str(path))
    if img is None:
        return {"status": "error", "summary": "Could not read image file", "detections": [], "events": [], "metrics": {}}
    resized = cv2.resize(img, (FRAME_W, FRAME_H))
    boxes = _detector.detect(resized)
    detections = [{"label": "pig", "confidence": round(float(b[4]), 4),
                   "box": [round(float(v), 1) for v in b[:4]]} for b in boxes]
    # One frame has no motion, so only pigs_seen goes into the window: only the count rule
    # can be evaluated from an image (the behaviour rules stay un-evaluated, not guessed).
    _, result = _fusion.merge_and_evaluate(pen_id, {"pigs_seen": float(len(boxes))})
    events = _events_for(result["fired"], result["severity"], result["zscores"])
    base = "baseline established" if result["baseline_status"]["pigs_seen"] else "no pig-count baseline yet for this pen/hour"
    return {"status": "completed",
            "summary": f"{len(boxes)} pig(s) detected in image (single frame: count rule only). Severity {result['severity']}; {base}.",
            "detections": detections, "events": events,
            "metrics": {"pig_count": len(boxes), "severity": result["severity"],
                       "fired_rules": [r for r, v in result["fired"].items() if v],
                       "windows_of_history": result["windows_of_history"],
                       "baseline_status": result["baseline_status"]}}


def _sample_frames(path: Path, target_hz: float):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 6.04
    step = max(1, round(fps / target_hz))
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            yield idx / fps, cv2.resize(frame, (FRAME_W, FRAME_H))
        idx += 1
    cap.release()


def _analyze_video(path: Path, pen_id: str) -> dict:
    tracker = _tracker.GreedyIouTracker()
    rows = []
    frame_count = 0
    for elapsed_seconds, frame in _sample_frames(path, SAMPLE_HZ):
        boxes = _detector.detect(frame)
        frame_count += 1
        if len(boxes) == 0:
            continue
        ids = tracker.update(boxes[:, :4])
        for (x1, y1, x2, y2, score), tid in zip(boxes, ids):
            rows.append({"frame": frame_count, "elapsed_seconds": elapsed_seconds, "track_id": tid,
                        "x": x1, "y": y1, "width": x2 - x1, "height": y2 - y1, "score": score})
    if not rows:
        return {"status": "completed", "summary": "No pigs detected in any sampled frame",
                "detections": [], "events": [], "metrics": {"pig_count": 0, "frames_sampled": frame_count}}
    df = pd.DataFrame(rows)
    feats = _behaviour.build_features(df)
    pred = _behaviour.predict_behaviour(feats)
    df = df.reset_index(drop=True)
    df["behaviour"] = pred["label"].to_numpy()  # per-row predicted class, same row order as df/feats
    # Pen budget per farm-monitoring's scripts/activity_budget.py: each tracked pig's own
    # hard-label time-share first (crosstab, normalized to sum to 1), THEN the simple average
    # of those per-pig share vectors -- every pig weighted equally regardless of how many
    # frames it was tracked for. NOT a pooled mean of per-row probabilities across all frames.
    per_track_budget = pd.crosstab(df["track_id"], df["behaviour"]).reindex(columns=_behaviour.REPORTING_ORDER, fill_value=0)
    per_track_budget = per_track_budget.div(per_track_budget.sum(1), axis=0)
    budget = per_track_budget.mean().to_dict()
    pigs_seen = float(df.groupby("frame")["track_id"].nunique().mean())
    track_speed = df.join(feats["speed_px_s"])
    motion_px_s = float(track_speed["speed_px_s"].dropna().mean()) if track_speed["speed_px_s"].notna().any() else 0.0

    window, result = _fusion.merge_and_evaluate(pen_id, {"pigs_seen": pigs_seen, "motion_px_s": motion_px_s, **budget})

    # Per tracked pig: how many sampled frames it was followed across, and its most common
    # predicted behaviour over that span -- this is what makes the tracking itself visible,
    # not just an aggregate pen-level budget.
    tracks = []
    for tid, g in df.groupby("track_id"):
        counts = g["behaviour"].value_counts()
        tracks.append({"track_id": int(tid), "frames_tracked": int(len(g)),
                       "first_seen_s": round(float(g["elapsed_seconds"].min()), 1),
                       "last_seen_s": round(float(g["elapsed_seconds"].max()), 1),
                       "dominant_behaviour": str(counts.idxmax()), "behaviour_votes": counts.to_dict()})
    tracks.sort(key=lambda t: -t["frames_tracked"])

    # "t" (seconds into the video) and boxes in the 1280x720 space let the UI draw each track
    # over the playing video. Cap is large enough for a full 5-minute clip at 2 samples/s.
    detections = [{"label": f"pig #{int(r.track_id)}: {r.behaviour}", "confidence": round(float(r.score), 4),
                   "track_id": int(r.track_id), "behaviour": r.behaviour, "frame": int(r.frame),
                   "t": round(float(r.elapsed_seconds), 2),
                   "box": [round(float(r.x), 1), round(float(r.y), 1), round(float(r.x + r.width), 1), round(float(r.y + r.height), 1)]}
                  for r in df.itertuples()][:MAX_DETECTIONS]
    events = _events_for(result["fired"], result["severity"], result["zscores"])
    thin_baseline = [f for f, enough in result["baseline_status"].items() if not enough]
    note = (f"baseline not yet established for: {', '.join(thin_baseline)} (need more history at this hour of day)"
            if thin_baseline else "baseline established for all fields")
    return {"status": "completed",
            "summary": f"Tracked {len(tracks)} pig(s) across {frame_count} sampled frames; 7-behaviour budget computed; "
                       f"severity {result['severity']}. {note}",
            "detections": detections, "events": events,
            "metrics": {"pig_count": round(pigs_seen, 2), "motion_px_s": round(motion_px_s, 1),
                       "budget": {k: round(v, 3) for k, v in budget.items()}, "severity": result["severity"],
                       "fired_rules": [r for r, v in result["fired"].items() if v],
                       "windows_of_history": result["windows_of_history"], "baseline_status": result["baseline_status"],
                       "tracks": tracks}}


def predict(path: Path, media_type: str, pen_id: str = "unknown") -> dict:
    try:
        if media_type == "image":
            return _analyze_image(path, pen_id)
        return _analyze_video(path, pen_id)
    except Exception as exc:
        return {"status": "error", "summary": "Vision adapter failed",
                "message": f"{type(exc).__name__}: {exc}", "detections": [], "events": [], "metrics": {}}
