"""Template for friends' image/video model: edit to load and run YOUR model.

Enable with: PIGSENSE_VISION_ADAPTER=custom_models.vision_model
Never report fabricated predictions: this template deliberately returns not_configured.
"""
from pathlib import Path


def predict(path: Path, media_type: str) -> dict:
    # Replace below with:
    # 1. load the model once (cache model in a module variable)
    # 2. preprocess image/video
    # 3. run inference
    # 4. convert model predictions to the schema shown in README.md
    return {"status": "not_configured", "summary": "Vision adapter template is connected but not implemented",
            "message": "Edit custom_models/vision_model.py to call your vision model.",
            "detections": [], "events": [], "metrics": {}}
