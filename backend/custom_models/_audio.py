"""Audio valence model: preprocessing recipe from backend/models/audio/config.json, then ONNX.

This treats one uploaded audio file as ONE call. There is no call-segmentation ("call detector")
component anywhere in farm-monitoring yet (see deploy/event_record.md and
scripts/verify_data_probe.py's own not_verified list) -- a longer recording with several real
calls in it will still be scored as a single 1-second window, which is wrong for multi-call audio.
Ask the audio team for a real call detector before trusting this on anything but single-call clips.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import librosa
import numpy as np
import onnxruntime as ort

MODELS = Path(__file__).resolve().parent.parent / "models"
AUDIO_DIR = MODELS / "audio"


@lru_cache(maxsize=1)
def _session_and_config() -> tuple[ort.InferenceSession, dict]:
    cfg = json.loads((AUDIO_DIR / "config.json").read_text())
    sess = ort.InferenceSession(str(AUDIO_DIR / "effnet_b0_valence_fp32.onnx"), providers=["CPUExecutionProvider"])
    return sess, cfg


def preprocess(path: Path, cfg: dict) -> np.ndarray:
    pp = cfg["preprocessing"]
    sr = pp["resample_hz"]
    y, _ = librosa.load(str(path), sr=sr, mono=pp["mono"])
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    y = y / peak if peak > 0 else y
    target_len = sr
    if len(y) < target_len:
        pad_total = target_len - len(y)
        pad_left = pad_total // 2
        y = np.pad(y, (pad_left, pad_total - pad_left))
    elif len(y) > target_len:
        start = (len(y) - target_len) // 2
        y = y[start:start + target_len]
    mel_cfg = pp["mel"]
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=mel_cfg["n_fft"], hop_length=mel_cfg["hop_length"],
                                          n_mels=mel_cfg["n_mels"], fmin=mel_cfg["fmin"], fmax=mel_cfg["fmax"],
                                          power=mel_cfg["power"])
    logmel = librosa.power_to_db(mel, ref=np.max, top_db=80)
    scaled = (logmel + 40) / 40
    return scaled.astype(np.float32)[None, None]


def predict_valence(path: Path) -> dict:
    """Returns {"negative_valence": float in [0, 1], "shape_ok": bool}."""
    sess, cfg = _session_and_config()
    x = preprocess(path, cfg)
    shape_ok = list(x.shape) == cfg["input_shape"]
    inp_name = sess.get_inputs()[0].name
    out = sess.run(None, {inp_name: x})[0]
    p = np.exp(out - out.max(1, keepdims=True))
    p = p / p.sum(1, keepdims=True)
    return {"negative_valence": float(p[0, 1]), "shape_ok": shape_ok}
