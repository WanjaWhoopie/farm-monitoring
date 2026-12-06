"""Audio adapter: runs the sound model on an upload and adds the result to the pen's current window.

The app calls `predict` for every audio upload. The function scores the clip with the valence model
(see `_audio.py`), merges the result into the pen's five-minute window (so a video and a sound from
the same moment end up in one summary), checks the alert rules, and builds the event summary.

Enable it with the environment variable `PIGSENSE_AUDIO_ADAPTER=custom_models.audio_model`.

Limitation: the whole file counts as ONE call. The call rule needs at least five calls in a window,
so a single upload can never trigger it alone. That is the quality gate working as designed. The
call and combined rules stay quiet until a call detector supplies several calls per window.
"""
from __future__ import annotations

from pathlib import Path

from custom_models import _audio, _event_record, _fusion


def predict(path: Path, media_type: str, pen_id: str = "unknown") -> dict:
    """Analyses one audio file and records it as part of the pen's current window.

    Args:
        path: Audio file to analyse.
        media_type: Kind of upload; always "audio" here (kept so every adapter has the same signature).
        pen_id: Name of the pen the recording came from. Windows and history are kept per pen.

    Returns:
        A result dict. On success: `status` "completed", a plain-language `summary`, one entry in
        `events` (distress or normal), the `event_summary` (message and 24-byte record), the
        `spectrogram` picture the model scored (with the clip's full length) and `metrics`. On failure: `status` "error" with the reason in `message`.
    """
    try:
        result = _audio.predict_valence(path)
    except Exception as exc:
        return {"status": "error", "summary": "Audio adapter failed",
                "message": f"{type(exc).__name__}: {exc}", "detections": [], "events": [], "metrics": {}}
    neg = result["negative_valence"]
    window, fused = _fusion.merge_and_evaluate(pen_id, {"calls": 1, "neg_valence": neg})
    events = []
    label = "distress" if neg >= 0.5 else "normal behavior"
    events.append({"label": label, "confidence": round(float(neg if neg >= 0.5 else 1 - neg), 4),
                   "rule": "call_single_clip", "severity": fused["severity"]})
    return {"status": "completed",
            "summary": f"This call sounds {'distressed' if neg >= 0.5 else 'calm'} ({neg:.0%} chance of distress).",
            "detections": [], "events": events,
            "event_summary": _event_record.summary_for_result(pen_id, window, fused),
            "spectrogram": {**result["spectrogram"], "clip_seconds": result["clip_seconds"]},
            "metrics": {"negative_valence": round(neg, 4), "calls_this_upload": 1,
                       "severity": fused["severity"], "fired_rules": [r for r, v in fused["fired"].items() if v],
                       "windows_of_history": fused["windows_of_history"]}}
