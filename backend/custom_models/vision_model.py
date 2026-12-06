"""Vision adapter: turns an image or video upload into pig counts, behaviours and rule results.

The app calls `predict` for every image or video. The pipeline is:

1. **Detect** pigs in each sampled frame (`_detector`).
2. **Track** them from frame to frame so each pig keeps one id (`_tracker`).
3. **Classify** what each pig is doing from its box (`_behaviour`).
4. **Summarise** into a pen activity budget (the share of pig-time spent on each behaviour).
5. **Check the rules** against the pen's history (`_fusion`) and build the event summary
   (`_event_record`).

An image is one frame with no movement, so it only gives a pig count, which feeds the count rule. A
video also gives the activity budget and so feeds the movement, rest, feeding and count rules.

Timing: frames are sampled about every 0.5 real seconds, which is what the behaviour model was
trained on. The file's own frame rate is trusted unless one is chosen for the upload or the
`PIGSENSE_SOURCE_FPS` environment variable is set (see `_video_timing`).

Enable it with the environment variable `PIGSENSE_VISION_ADAPTER=custom_models.vision_model`.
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
    """Works out the pen's activity budget: the share of pig-time spent on each behaviour.

    Every detected box (one pig in one sampled frame) counts once, and all boxes are pooled. Averaging
    per track instead would let a short fragment of a lost-and-refound pig weigh as much as a whole
    pig. On clip 2019_12_02/000208 the tracker made 69 tracks for 8 pigs, and per-track averaging
    reversed the true activity difference between two clips; pooling keeps the right direction.

    Args:
        behaviour: The predicted behaviour name for every box.

    Returns:
        A dict with one share (0 to 1) for each of the seven behaviours, in reporting order. The
        shares add up to 1.
    """
    return behaviour.value_counts(normalize=True).reindex(_behaviour.REPORTING_ORDER, fill_value=0.0).to_dict()


def _events_for(fired: dict, severity: int, zscores: dict) -> list[dict]:
    """Lists the rules that fired as events for the result.

    A fired rule is a threshold decision, not a model probability, so events carry no confidence.

    Args:
        fired: Which rules fired, for example `{"count": True}`.
        severity: Overall severity (0 to 3).
        zscores: The z-scores that led to the decision.

    Returns:
        One event dict per fired rule, with a plain-language `label`, the `rule` name, the
        `severity` and the `zscores`.
    """
    events = []
    for rule, did_fire in fired.items():
        if did_fire:
            # No "confidence": a fired rule is a threshold decision, not a model probability.
            events.append({"label": GUIDANCE_LABEL.get(rule, rule), "rule": rule,
                           "severity": severity, "zscores": zscores})
    return events


def _analyze_image(path: Path, pen_id: str) -> dict:
    """Counts the pigs in one picture and records the count for the pen.

    One frame has no movement, so only `pigs_seen` goes into the pen's window. Only the count rule
    can be checked from an image; the behaviour rules are left unchecked rather than guessed.

    Args:
        path: Image file.
        pen_id: Pen name.

    Returns:
        The result dict: a summary line, one detection per pig (box and confidence), any rule
        events, the event summary and metrics. `status` is "error" if the file cannot be read.
    """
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
    return {"status": "completed",
            "summary": f"{len(boxes)} pig(s) seen in this image.",
            "detections": detections, "events": events,
            "event_summary": _event_record.summary_for_result(pen_id, window, result),
            "metrics": {"pig_count": len(boxes), "detector_threshold": _detector.default_conf(), "severity": result["severity"],
                       "fired_rules": [r for r, v in result["fired"].items() if v],
                       "windows_of_history": result["windows_of_history"],
                       "baseline_status": result["baseline_status"]}}


def _check_fps(value: float, where: str) -> float:
    """Checks that a frame rate is plausible.

    Args:
        value: Frames per second to check.
        where: Name of the setting, used in the error message.

    Returns:
        `value`, unchanged.

    Raises:
        ValueError: If `value` is not above 0 and at most 240.
    """
    if not 0 < value <= 240:
        raise ValueError(f"{where} must be between 0 and 240, got {value!r}")
    return value


def _source_fps_override() -> float | None:
    """Reads the optional `PIGSENSE_SOURCE_FPS` setting.

    Returns:
        The frame rate to use for every upload, or None when the variable is empty or unset.

    Raises:
        ValueError: If the variable is set but is not a number between 0 and 240.
    """
    raw = os.environ.get("PIGSENSE_SOURCE_FPS", "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"PIGSENSE_SOURCE_FPS must be a number, got {raw!r}") from None
    return _check_fps(value, "PIGSENSE_SOURCE_FPS")


def _video_timing(path: Path, requested: float | None = None) -> tuple[float, str, float]:
    """Decides what frame rate to trust for a video.

    The behaviour model was trained on boxes 0.5 seconds apart in real time, and speed is measured
    in pixels per real second. The Edinburgh dataset files claim 30 fps but were recorded at about
    6.04 fps, so trusting the file would space samples five times too far apart and inflate speed.
    A camera that writes its true frame rate needs nothing. Mislabelled footage needs a frame rate
    chosen for that upload (the "Frame rate of this recording" control) or `PIGSENSE_SOURCE_FPS`.

    The order of preference is: the rate chosen for this upload, then the environment setting, then
    the frame timestamps (for browser recordings), then the file's own rate, then `DEFAULT_FPS`.

    Args:
        path: Video file.
        requested: Frame rate chosen for this upload, if any.

    Returns:
        A tuple of the frame rate to use for real time, a short text saying where it came from, and
        the frame rate the file itself reports.

    Raises:
        ValueError: If `requested` is not between 0 and 240.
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
    """Says whether a video should be sampled by frame timestamps instead of by counting frames.

    Browser recordings (.webm made by the camera recorder) have no fixed frame rate. Their header says
    1000 fps while frames arrive irregularly at about 15 to 30 per second, so counting frames would
    sample about once every 500 frames. Such files are sampled by each frame's own timestamp. A file
    whose header rate is missing or impossible is treated the same way.

    Args:
        path: Video file.
        file_fps: Frame rate reported by the file header.

    Returns:
        True if timestamps should be used.
    """
    return path.suffix.lower() == ".webm" or not 0 < file_fps <= 240


def _measure_fps(path: Path) -> float:
    """Measures a video's average frame rate from its frame timestamps (used for reporting only).

    Args:
        path: Video file.

    Returns:
        Frames per second, or `DEFAULT_FPS` if the file has too few frames or no timestamps.
    """
    cap = cv2.VideoCapture(str(path))
    frames, last = 0, 0.0
    while cap.grab():
        frames += 1
        last = max(last, cap.get(cv2.CAP_PROP_POS_MSEC))
    cap.release()
    return (frames - 1) / (last / 1000.0) if frames > 1 and last > 0 else DEFAULT_FPS


def _sample_frames(path: Path, target_hz: float, fps: float, file_fps: float, by_time: bool = False):
    """Picks about `target_hz` frames per real second from a video and hands them over one by one.

    Two clocks are returned for each frame. Real seconds (frame number divided by `fps`) feed speed
    and the behaviour features. Playback seconds (frame number divided by `file_fps`) match what a
    browser's video player shows, so the boxes drawn over the playing video stay in sync even when
    the frame rate was overridden. With `by_time`, the frame's own timestamp is used for both.

    Args:
        path: Video file.
        target_hz: Samples wanted per real second (2 means one every half second).
        fps: Frame rate to treat as real time.
        file_fps: Frame rate the file reports (for the playback clock).
        by_time: Sample by frame timestamps instead of by frame count (browser recordings).

    Yields:
        Tuples of (real seconds, playback seconds, frame resized to 1280x720).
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
    """Runs the full pipeline on a video and records the result for the pen.

    Samples frames, detects and tracks pigs, predicts a behaviour for every box, builds the pen's
    activity budget and the per-pig track table, then merges the numbers into the pen's window and
    checks the rules. Each box carries its playback time so the page can draw it over the video.

    Args:
        path: Video file.
        pen_id: Pen name.
        requested_fps: Frame rate chosen for this upload, if any (see `_video_timing`).

    Returns:
        The result dict: a summary line, a detection per pig per sampled frame (capped at
        `MAX_DETECTIONS`), rule events, the event summary and metrics including the activity
        `budget`, the `tracks` table and the timing used. If no pig is found in any frame the result
        says so and nothing is recorded for the pen.
    """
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
                "detections": [], "events": [], "metrics": {"pig_count": 0, "frames_sampled": frame_count, "detector_threshold": _detector.default_conf()}}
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
    return {"status": "completed",
            "summary": f"Followed {len(tracks)} pig(s) over {frame_count} sampled frames and worked out the pen's activity.",
            "detections": detections, "events": events,
            "event_summary": _event_record.summary_for_result(pen_id, window, result),
            "metrics": {"pig_count": round(pigs_seen, 2), "detector_threshold": _detector.default_conf(), "motion_px_s": round(motion_px_s, 1),
                       "source_fps": round(fps, 2), "fps_source": fps_source,
                       "sample_interval_s": round(sample_interval_s, 2),
                       "budget": {k: round(v, 3) for k, v in budget.items()}, "severity": result["severity"],
                       "fired_rules": [r for r, v in result["fired"].items() if v],
                       "windows_of_history": result["windows_of_history"], "baseline_status": result["baseline_status"],
                       "tracks": tracks}}


def predict(path: Path, media_type: str, pen_id: str = "unknown", options: dict | None = None) -> dict:
    """Analyses an image or a video. This is the function the app calls.

    Args:
        path: The uploaded file.
        media_type: "image" or "video".
        pen_id: Name of the pen the file came from. Windows and history are kept per pen.
        options: Optional settings. `source_fps` sets the frame rate to trust for a video.

    Returns:
        A result dict (see `_analyze_image` and `_analyze_video`). Errors are returned, not raised:
        `status` "error" with the reason in `message`.
    """
    try:
        if media_type == "image":
            return _analyze_image(path, pen_id)
        return _analyze_video(path, pen_id, (options or {}).get("source_fps"))
    except Exception as exc:
        return {"status": "error", "summary": "Vision adapter failed",
                "message": f"{type(exc).__name__}: {exc}", "detections": [], "events": [], "metrics": {}}
