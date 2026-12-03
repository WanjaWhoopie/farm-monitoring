"""Conservative welfare screening guidance; no veterinary diagnosis."""
from __future__ import annotations
GUIDANCE = {
    "normal": {
        "level": "normal", "title": "No concerning event reported",
        "reason": "The connected model did not report a recognized warning signal in this sample.",
        "actions": ["Continue routine welfare observations.", "Ensure water, feed and ventilation are available."],
    },
    "cough": {
        "level": "inspect", "title": "Coughing-like sound flagged",
        "reason": "The model reported an acoustic event resembling coughing. This is not a veterinary diagnosis.",
        "actions": ["Check the indicated pen and listen for repeated coughing.",
                    "Review dust, airflow, and temperature in the enclosure.",
                    "If symptoms persist or animals appear unwell, contact a veterinarian."],
    },
    "distress": {
        "level": "inspect", "title": "Possible distress signal",
        "reason": "The model reported an unusual distress-related signal; check the animals directly.",
        "actions": ["Inspect the pen promptly and check for injured or trapped animals.",
                    "Confirm access to water, feed and a comfortable environment.",
                    "Seek veterinary guidance for injuries or persistent symptoms."],
    },
    "inactive": {
        "level": "observe", "title": "Low activity flagged",
        "reason": "A model reported reduced activity, which can have many normal or concerning causes.",
        "actions": ["Check whether the animals are simply resting.",
                    "Inspect feed, water and environmental conditions.",
                    "Monitor the pattern and seek veterinary advice if unusual inactivity persists."],
    },
    "crowding": {
        "level": "observe", "title": "Possible crowding observed",
        "reason": "A model reported pigs clustered closely together in the observed frame.",
        "actions": ["Check available floor space and access to feeders and drinkers.",
                    "Look for drafts, temperature problems, or other reasons for clustering.",
                    "Review again over multiple observations."],
    },
    "heat": {
        "level": "inspect", "title": "Potential heat or comfort concern",
        "reason": "The model reported a heat- or discomfort-related signal; this needs on-site verification.",
        "actions": ["Check actual pen temperature, humidity and ventilation.",
                    "Ensure access to cool, clean drinking water.",
                    "Contact a veterinarian promptly if pigs show severe distress or breathing difficulty."],
    },
    "pig_count": {
        "level": "urgent", "title": "Fewer pigs seen than expected",
        "reason": "The vision model is seeing fewer pigs than its learned baseline for this pen and hour.",
        "actions": ["Check the camera feed is working and not obstructed.",
                    "Do a physical headcount of the pen.",
                    "If a pig is missing, search the area immediately."],
    },
    "feeder_check": {
        "level": "inspect", "title": "Feeding activity below expected during a feeding period",
        "reason": "The vision model reports less eating than its baseline during a usual feeding hour.",
        "actions": ["Check the feeder is dispensing and not jammed or empty.",
                    "Confirm feed delivery timing has not shifted.",
                    "Review again at the next feeding period before escalating."],
    },
}


def guidance_for(result: dict, media_type: str) -> dict:
    """Conservative action guidance from model-reported labels, not diagnostic inference."""
    if result.get("status") != "completed":
        return {"level": "unknown", "kind": "unknown", "title": "No AI assessment available",
                "reason": "An AI model has not produced a completed prediction for this sample.",
                "actions": ["Connect a compatible model to obtain AI-based observations."],
                "provenance": "none"}
    events = result.get("events", [])
    detections = result.get("detections", [])
    signals = []
    for event in events + detections:
        if isinstance(event, dict):
            label = str(event.get("label") or event.get("type") or "").lower()
            confidence = event.get("confidence")
            # Only infer from signals the adapter actually reports; avoid interpreting low-confidence labels.
            if isinstance(confidence, (int, float)) and confidence < 0.55:
                continue
            signals.append(label)
    text = " | ".join(signals)
    for kind, terms in [
        ("distress", ("distress", "squeal", "injur", "pain")),
        ("cough", ("cough", "wheez", "respirat", "sneez")),
        ("heat", ("heat stress", "overheat", "pant", "thermal")),
        ("crowding", ("crowd", "cluster", "huddle")),
        ("inactive", ("inactive", "letharg", "low activity", "immobil")),
        ("pig_count", ("fewer pigs", "pig count", "missing pig", "camera fault")),
        ("feeder_check", ("feeder", "feeding anomaly", "feeder failure")),
    ]:
        if any(t in text for t in terms):
            return {**GUIDANCE[kind], "kind": kind, "provenance": "model", "requires_confirmation": True}
    # A pig detector is NOT a health classifier. Do not imply health from object counts.
    if any(t in text for t in ("normal behavior", "healthy state", "routine activity")):
        return {**GUIDANCE["normal"], "kind": "normal", "provenance": "model", "requires_confirmation": True}
    return {"level": "unknown", "kind": "unassessed", "title": "Animal state not assessed",
            "reason": "The model has not reported a recognized welfare or behavior classification. Object detection alone cannot establish health.",
            "actions": ["Use direct farm observations to assess animal welfare.",
                        "Connect a model that reports meaningful behavior or sound events to enable screening guidance."],
            "provenance": "model", "requires_confirmation": True}


DEMO_SCENARIOS = [
    {"key": "baseline", "kind": "normal", "label": "Routine activity", "count": 6, "sound": 19,
     "activity": 72, "description": "Pigs moving and feeding normally in a simulated pen."},
    {"key": "rest", "kind": "inactive", "label": "Low movement", "count": 6, "sound": 13,
     "activity": 16, "description": "Several pigs remain stationary; check whether they are resting."},
    {"key": "cough", "kind": "cough", "label": "Cough-like event", "count": 6, "sound": 87,
     "activity": 45, "description": "A synthetic audio event resembles a cough signal."},
    {"key": "crowd", "kind": "crowding", "label": "Crowding pattern", "count": 6, "sound": 35,
     "activity": 54, "description": "Simulated pigs cluster in one area of the enclosure."},
    {"key": "heat", "kind": "heat", "label": "Comfort risk", "count": 6, "sound": 63,
     "activity": 30, "description": "Synthetic behavior signals indicate a possible heat concern."},
    {"key": "recover", "kind": "normal", "label": "Routine activity restored", "count": 6, "sound": 21,
     "activity": 68, "description": "The demo returns to a routine activity pattern."},
]


