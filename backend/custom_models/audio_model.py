"""Template for friends' audio model: edit to load and run YOUR model.

Enable with: PIGSENSE_AUDIO_ADAPTER=custom_models.audio_model
"""
from pathlib import Path


def predict(path: Path, media_type: str) -> dict:
    # Replace with actual audio preprocessing, classification and label mapping.
    return {"status": "not_configured", "summary": "Audio adapter template is connected but not implemented",
            "message": "Edit custom_models/audio_model.py to call your audio model.",
            "detections": [], "events": [], "metrics": {}}
