"""The doorway between the web app and the AI models.

The app never imports a model directly. It asks this module to run "the vision adapter" or "the
audio adapter", whose Python module names are set in the `PIGSENSE_VISION_ADAPTER` and
`PIGSENSE_AUDIO_ADAPTER` environment variables (the real ones live in `backend/custom_models/`).
Every adapter returns a result dict, which this module checks so the rest of the app can rely on its
shape. An image can alternatively be run through a plain YOLO checkpoint (`PIGSENSE_VISION_MODEL`).
"""
from __future__ import annotations
import os
import inspect
import importlib
import importlib.util
import json
from pathlib import Path
from typing import Any
from functools import lru_cache
from app.core.config import ROOT
def resolve_model_path():
    """Finds the optional YOLO checkpoint named by `PIGSENSE_VISION_MODEL`.

    Returns:
        The checkpoint's path (relative paths are taken from the backend folder), or None if unset.
    """
    raw = os.environ.get("PIGSENSE_VISION_MODEL", "").strip()
    if not raw:
        return None
    path = Path(raw).expanduser()
    return path if path.is_absolute() else ROOT / path



def adapter_for(media_type: str) -> str:
    """Names the adapter module configured for a kind of recording.

    Args:
        media_type: "audio" for sound; anything else is treated as vision.

    Returns:
        The module name from the environment (for example `custom_models.vision_model`), or an empty
        string if none is set.
    """
    env = "PIGSENSE_AUDIO_ADAPTER" if media_type == "audio" else "PIGSENSE_VISION_ADAPTER"
    return os.environ.get(env, "").strip()



def model_state(media_type: str) -> dict[str, str]:
    """Reports whether a model is ready to use, for the status display.

    Args:
        media_type: "vision" or "audio".

    Returns:
        A dict with `status` ("ready", "missing" or "not_configured"), the model's `name` and a short
        `description`.
    """
    module_name = adapter_for(media_type)
    if module_name:
        try:
            available = importlib.util.find_spec(module_name) is not None
        except (ModuleNotFoundError, ValueError):
            available = False
        return {"status": "ready" if available else "missing", "name": module_name,
                "description": "Custom inference adapter" if available else "Adapter module not found"}
    if media_type == "vision":
        path = resolve_model_path()
        if path:
            if not path.is_file():
                return {"status": "missing", "name": path.name, "description": "Checkpoint file not found"}
            if importlib.util.find_spec("ultralytics") is None:
                return {"status": "missing", "name": path.name,
                        "description": "Install optional package: pip install ultralytics"}
            return {"status": "ready", "name": path.name, "description": "Ultralytics YOLO checkpoint"}
    return {"status": "not_configured", "name": "No model connected",
            "description": "Set an adapter in your launch script or environment"}



def normalize_result(result: Any) -> dict[str, Any]:
    """Checks a model's answer and fills in anything missing.

    Every result must be a dict with a `status` ("completed", "not_configured" or "error"), a
    `summary`, lists for `detections` and `events`, and a dict of `metrics`, all convertible to JSON.

    Args:
        result: What the adapter returned.

    Returns:
        A copy of the result with the missing standard entries filled in.

    Raises:
        ValueError: If the result is not a dict, has an unknown status, or has entries of the wrong type.
    """
    if not isinstance(result, dict):
        raise ValueError("Adapter must return a Python dict")
    data = dict(result)
    data.setdefault("status", "completed")
    data.setdefault("summary", "Model completed analysis")
    data.setdefault("detections", [])
    data.setdefault("events", [])
    data.setdefault("metrics", {})
    if data["status"] not in {"completed", "not_configured", "error"}:
        raise ValueError("Adapter status must be completed, not_configured, or error")
    if not isinstance(data["detections"], list) or not isinstance(data["events"], list) or not isinstance(data["metrics"], dict):
        raise ValueError("detections/events must be lists and metrics a dict")
    json.dumps(data)  # Reject objects that cannot be serialized.
    return data



@lru_cache(maxsize=2)
def load_ultralytics_model(checkpoint: str):
    """Loads a YOLO checkpoint once and reuses it.

    Args:
        checkpoint: Path to the checkpoint file.

    Returns:
        The loaded Ultralytics YOLO model. The package is imported here because it is optional.
    """
    from ultralytics import YOLO  # Optional dependency installed by model owner.
    return YOLO(checkpoint)



def run_inference(path: Path, media_type: str, pen_id: str = "unknown", options: dict | None = None) -> dict[str, Any]:
    """Runs the right model on an uploaded file.

    Picks the configured adapter for the kind of recording and calls its `predict`. Only the extra
    arguments the adapter declares (`pen_id`, `options`) are passed, so older adapters keep working.
    Without an adapter, an image can use a YOLO checkpoint; otherwise the result says no model is
    connected and why.

    Args:
        path: The uploaded file.
        media_type: "image", "video" or "audio".
        pen_id: Pen the file came from.
        options: Optional settings for the adapter, such as `source_fps`.

    Returns:
        A checked result dict (see `normalize_result`).

    Raises:
        ValueError: If the adapter has no `predict` function or returns an invalid result.
    """
    family = "audio" if media_type == "audio" else "vision"
    module_name = adapter_for(family)
    if module_name:
        module = importlib.import_module(module_name)
        if not callable(getattr(module, "predict", None)):
            raise ValueError(f"{module_name} needs predict(path, media_type)")
        # Pass only what the adapter declares, so older adapters (path, media_type) keep working
        # without catching TypeError, which would also hide real errors raised inside predict().
        accepted = inspect.signature(module.predict).parameters
        extra = {}
        if "pen_id" in accepted:
            extra["pen_id"] = pen_id
        if options and "options" in accepted:
            extra["options"] = options
        return normalize_result(module.predict(path, media_type, **extra))
    if media_type == "image" and model_state("vision")["status"] == "ready":
        model = load_ultralytics_model(str(resolve_model_path()))
        predictions = model.predict(source=str(path), conf=0.30, verbose=False)
        detections = []
        for prediction in predictions:
            for box in prediction.boxes:
                label = str(prediction.names[int(box.cls.item())])
                detections.append({"label": label, "confidence": round(float(box.conf.item()), 4),
                                   "box": [round(float(v), 1) for v in box.xyxy[0].tolist()]})
        pig_names = {"pig", "pigs", "piglet", "piglets", "sow", "boar", "swine"}
        count = sum(d["label"].strip().lower() in pig_names for d in detections)
        return normalize_result({"status": "completed", "summary": "Image inference completed",
                                 "detections": detections, "metrics": {"pig_count": count,
                                 "total_detections": len(detections)},
                                 "events": []})
    hint = "Set PIGSENSE_AUDIO_ADAPTER" if media_type == "audio" else "Set PIGSENSE_VISION_ADAPTER"
    if media_type == "image":
        hint += " or PIGSENSE_VISION_MODEL"
    return normalize_result({"status": "not_configured", "summary": "Upload saved; no compatible AI model is connected.",
                             "message": f"Connect a model using {hint}. No prediction was made."})

