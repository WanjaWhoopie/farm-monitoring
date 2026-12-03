"""Real vision adapter: detector -> greedy tracker -> behaviour model -> fusion rules.

Enable with: PIGSENSE_VISION_ADAPTER=custom_models.vision_model

Image uploads get a detection count that feeds the count rule only (one frame has no motion,
so no behaviour budget and no movement/rest/feeding evaluation).
Video uploads get the full 7-behaviour activity budget and the movement/rest/count/feeding rules.
See _fusion.py and _tracker.py for the real simplifications versus farm-monitoring's own pipeline.

Timing: boxes are sampled about every 0.5 REAL seconds (what the behaviour model was trained on).
The file's frame rate is trusted unless one is chosen for the upload or PIGSENSE_SOURCE_FPS is set (see _video_timing).
"""
from __future__ import annotations

from pathlib import Path

import os

import cv2
import numpy as np
import pandas as pd

from custom_models import _behaviour, _detector, _event_record, _fusion, _tracker

SAMPLE_HZ = 2.0
DEFAULT_FPS = 6.04  # the research camera; only used when a file reports no frame rate at all
MAX_DETECTIONS = 8000
FRAME_W, FRAME_H = 1280, 720
GUIDANCE_LABEL = {"movement": "low activity", "rest": "low activity", "feeding": "feeder failure",
                  "combined": "distress", "count": "missing pig, pig count anomaly"}
# feeding/count didn't fit any of guidance.py's original 5 categories, so feeder_check and
# pig_count were added there rather than forcing a misleading label onto an existing one.


def _pen_budget(behaviour: pd.Series) -> dict:
    """Share of pig-time per behaviour: every predicted box (one pig in one sampled frame) counts once.

    This is what farm-monitoring's scripts/detector_eval.py does for predicted tracks (value_counts
    over all boxes) and what deploy/event_record.md calls "share of pig-time". Averaging per-track
    shares instead gives a short fragment of a lost-and-refound pig the weight of a whole pig. Measured
    on 2019_12_02/000208 (our tracker made 69 tracks for 8 pigs) that flipped the true activity
    contrast with 2019_12_02/000005 the wrong way; pooling gets the direction right.
    """
    return behaviour.value_counts(normalize=True).reindex(_behaviour.REPORTING_ORDER, fill_value=0.0).to_dict()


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
    window, result = _fusion.merge_and_evaluate(pen_id, {"pigs_seen": float(len(boxes))})
    events = _events_for(result["fired"], result["severity"], result["zscores"])
    base = "baseline established" if result["baseline_status"]["pigs_seen"] else "no pig-count baseline yet for this pen/hour"
    return {"status": "completed",
            "summary": f"{len(boxes)} pig(s) detected in image (single frame: count rule only). Severity {result['severity']}; {base}.",
            "detections": detections, "events": events,
            "event_summary": _event_record.summary_for_result(pen_id, window, result),
            "metrics": {"pig_count": len(boxes), "severity": result["severity"],
                       "fired_rules": [r for r, v in result["fired"].items() if v],
                       "windows_of_history": result["windows_of_history"],
                       "baseline_status": result["baseline_status"]}}


def _check_fps(value: float, where: str) -> float:
    if not 0 < value <= 240:
        raise ValueError(f"{where} must be between 0 and 240, got {value!r}")
    return value


def _source_fps_override() -> float | None:
    raw = os.environ.get("PIGSENSE_SOURCE_FPS", "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"PIGSENSE_SOURCE_FPS must be a number, got {raw!r}") from None
    return _check_fps(value, "PIGSENSE_SOURCE_FPS")


def _video_timing(path: Path, requested: float | None = None) -> tuple[float, str, float]:
    """(fps used for real time, where it came from, fps the file reports).

    The behaviour model was trained on boxes 0.5 s apart in REAL time, and speed is pixels per
    real second. The Edinburgh dataset files claim 30 fps but were captured at about 6.04 fps, so
    trusting the file spaces samples 5x too far apart and inflates speed. A camera that writes its
    true frame rate needs nothing; mislabelled footage needs a frame rate chosen for the upload (the
    "Frame rate of this recording" control) or PIGSENSE_SOURCE_FPS for every upload (6.04 for that
    dataset). Priority: this upload, then the environment setting, then the file.
    """
    cap = cv2.VideoCapture(str(path))
    file_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    cap.release()
    if requested:
        return _check_fps(float(requested), "Frame rate"), "set for this upload", file_fps
    override = _source_fps_override()
    if override:
        return override, "override (PIGSENSE_SOURCE_FPS)", file_fps
    if _uses_timestamps(path, file_fps):
        return _measure_fps(path), TIMESTAMP_SOURCE, file_fps
    if file_fps > 0:
        return file_fps, "file", file_fps
    return DEFAULT_FPS, f"assumed {DEFAULT_FPS} (file reports no frame rate)", file_fps


TIMESTAMP_SOURCE = "timestamps in the file (browser recording)"


def _uses_timestamps(path: Path, file_fps: float) -> bool:
    """Browser recordings (MediaRecorder .webm) have no fixed frame rate: the header says 1000 fps while
    the frames arrive at an irregular ~15-30 per second. Counting frames would sample once per 500
    frames, so these files are sampled by each frame's own timestamp instead. Any file with a
    missing or impossible header rate is treated the same way."""
    return path.suffix.lower() == ".webm" or not 0 < file_fps <= 240


def _measure_fps(path: Path) -> float:
    """Average frame rate from the frame timestamps (for reporting only)."""
    cap = cv2.VideoCapture(str(path))
    frames, last = 0, 0.0
    while cap.grab():
        frames += 1
        last = max(last, cap.get(cv2.CAP_PROP_POS_MSEC))
    cap.release()
    return (frames - 1) / (last / 1000.0) if frames > 1 and last > 0 else DEFAULT_FPS


def _sample_frames(path: Path, target_hz: float, fps: float, file_fps: float, by_time: bool = False):
    """Yield (real seconds, playback seconds, frame) about target_hz times per real second.

    Real seconds (idx / fps) feed speed and the behaviour features. Playback seconds
    (idx / file_fps) are what a browser's video.currentTime shows, so the UI overlay stays in
    sync even when fps is overridden. With by_time the frame's own timestamp is both (browser recordings).
    """
    cap = cv2.VideoCapture(str(path))
    if by_time:
        interval, next_t, prev = 1.0 / target_hz, 0.0, 0.0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = max(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, prev)  # never run backwards
            prev = t
            if t >= next_t - 1e-6:
                yield t, t, cv2.resize(frame, (FRAME_W, FRAME_H))
                next_t = t + interval  # at least 0.5 s after the last kept frame, even after a gap
        cap.release()
        return
    step = max(1, round(fps / target_hz))
    play_fps = file_fps if file_fps > 0 else fps
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            yield idx / fps, idx / play_fps, cv2.resize(frame, (FRAME_W, FRAME_H))
        idx += 1
    cap.release()


def _analyze_video(path: Path, pen_id: str, requested_fps: float | None = None) -> dict:
    fps, fps_source, file_fps = _video_timing(path, requested_fps)
    by_time = fps_source == TIMESTAMP_SOURCE
    sample_interval_s = 1.0 / SAMPLE_HZ if by_time else max(1, round(fps / SAMPLE_HZ)) / fps
    tracker = _tracker.GreedyIouTracker()
    rows = []
    frame_count = 0
    for elapsed_seconds, play_seconds, frame in _sample_frames(path, SAMPLE_HZ, fps, file_fps, by_time):
        boxes = _detector.detect(frame)
        frame_count += 1
        if len(boxes) == 0:
            continue
        ids = tracker.update(boxes[:, :4])
        for (x1, y1, x2, y2, score), tid in zip(boxes, ids):
            rows.append({"frame": frame_count, "elapsed_seconds": elapsed_seconds, "t_play": play_seconds,
                        "track_id": tid, "x": x1, "y": y1, "width": x2 - x1, "height": y2 - y1, "score": score})
    if not rows:
        return {"status": "completed", "summary": "No pigs detected in any sampled frame",
                "detections": [], "events": [], "metrics": {"pig_count": 0, "frames_sampled": frame_count}}
    df = pd.DataFrame(rows)
    feats = _behaviour.build_features(df)
    pred = _behaviour.predict_behaviour(feats)
    df = df.reset_index(drop=True)
    df["behaviour"] = pred["label"].to_numpy()  # per-row predicted class, same row order as df/feats
    budget = _pen_budget(df["behaviour"])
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
                       "first_seen_s": round(float(g["t_play"].min()), 1),
                       "last_seen_s": round(float(g["t_play"].max()), 1),
                       "dominant_behaviour": str(counts.idxmax()), "behaviour_votes": counts.to_dict()})
    tracks.sort(key=lambda t: -t["frames_tracked"])

    # "t" (playback seconds, what video.currentTime shows) and boxes in the 1280x720 space let
    # the UI draw each track over the playing video. Cap is large enough for a full 5-minute clip at 2 samples/s.
    detections = [{"label": f"pig #{int(r.track_id)}: {r.behaviour}", "confidence": round(float(r.score), 4),
                   "track_id": int(r.track_id), "behaviour": r.behaviour, "frame": int(r.frame),
                   "t": round(float(r.t_play), 2),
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
            "event_summary": _event_record.summary_for_result(pen_id, window, result),
            "metrics": {"pig_count": round(pigs_seen, 2), "motion_px_s": round(motion_px_s, 1),
                       "source_fps": round(fps, 2), "fps_source": fps_source,
                       "sample_interval_s": round(sample_interval_s, 2),
                       "budget": {k: round(v, 3) for k, v in budget.items()}, "severity": result["severity"],
                       "fired_rules": [r for r, v in result["fired"].items() if v],
                       "windows_of_history": result["windows_of_history"], "baseline_status": result["baseline_status"],
                       "tracks": tracks}}


def predict(path: Path, media_type: str, pen_id: str = "unknown", options: dict | None = None) -> dict:
    try:
        if media_type == "image":
            return _analyze_image(path, pen_id)
        return _analyze_video(path, pen_id, (options or {}).get("source_fps"))
    except Exception as exc:
        return {"status": "error", "summary": "Vision adapter failed",
                "message": f"{type(exc).__name__}: {exc}", "detections": [], "events": [], "metrics": {}}
