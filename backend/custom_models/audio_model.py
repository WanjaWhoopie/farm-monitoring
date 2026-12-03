"""Real audio adapter: valence model on one uploaded clip, fed into the fusion rules.

Enable with: PIGSENSE_AUDIO_ADAPTER=custom_models.audio_model

Treats the whole uploaded file as ONE call (see _audio.py). The call rule needs >=5 calls in a
window, so a single-call upload cannot make it fire by itself -- that is the real quality gate
working as designed, not a bug, but it means the call/combined rules are effectively inert until
there's a real call-segmenting "call detector" feeding multiple calls per window. Ask the audio
team about that component; it does not exist anywhere in farm-monitoring yet.
"""
from __future__ import annotations

from pathlib import Path

from custom_models import _audio, _event_record, _fusion


def predict(path: Path, media_type: str, pen_id: str = "unknown") -> dict:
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
    note = ("call rule needs >=5 calls in a window; this upload supplies 1, so it cannot fire the "
            "call/combined rules by itself")
    return {"status": "completed",
            "summary": f"P(negative valence) = {neg:.3f} for this one call. {note}",
            "detections": [], "events": events,
            "event_summary": _event_record.summary_for_result(pen_id, window, fused),
            "metrics": {"negative_valence": round(neg, 4), "calls_this_upload": 1,
                       "severity": fused["severity"], "fired_rules": [r for r, v in fused["fired"].items() if v],
                       "windows_of_history": fused["windows_of_history"]}}
