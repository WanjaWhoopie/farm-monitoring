"""Judges whether a pig call sounds calm or distressed (the audio valence model).

The recording is turned into a one-second picture of its sound (a log-mel spectrogram, following the
recipe in `backend/models/audio/config.json`) and passed through an EfficientNet-B0 network exported
to ONNX. The network answers one question: how likely is this call to be negative (distressed)?

Limitation: one uploaded file is treated as ONE call. farm-monitoring has no call-segmentation
component yet, so a long recording holding several calls is still reduced to a single one-second
window, which is wrong for multi-call audio. Trust the result only for single-call clips.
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
    """Loads the ONNX model and its preprocessing settings once and reuses them.

    Returns:
        The ONNX Runtime session and the parsed `config.json` that sits beside the model file.
    """
    cfg = json.loads((AUDIO_DIR / "config.json").read_text())
    sess = ort.InferenceSession(str(AUDIO_DIR / "effnet_b0_valence_fp32.onnx"), providers=["CPUExecutionProvider"])
    return sess, cfg


def preprocess(path: Path, cfg: dict) -> np.ndarray:
    """Turns an audio file into the one-second spectrogram the model expects.

    Steps: load and resample the audio, scale its loudest point to 1, cut or pad (with silence) to
    exactly one second around the middle, compute a mel spectrogram, convert it to decibels and
    rescale it so values sit roughly between 0 and 1.

    Args:
        path: Audio file to read (WAV, MP3, M4A, OGG or WEBM).
        cfg: The model's `config.json`, which supplies the sample rate and spectrogram settings.

    Returns:
        A float32 array of shape (1, 1, n_mels, frames): one batch item, one channel.
    """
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
    """Scores one audio file as a single pig call.

    Args:
        path: Audio file to analyse.

    Returns:
        A dict with `negative_valence` (a float from 0 to 1; higher means more distressed) and
        `shape_ok` (False if the spectrogram did not match the shape the model was trained on),
        `spectrogram` (the picture the model saw, see `spectrogram_picture`) and `clip_seconds`
        (the full length of the recording).
    """
    sess, cfg = _session_and_config()
    x = preprocess(path, cfg)
    try:
        clip_seconds = float(librosa.get_duration(path=str(path)))
    except Exception:
        clip_seconds = 1.0
    shape_ok = list(x.shape) == cfg["input_shape"]
    inp_name = sess.get_inputs()[0].name
    out = sess.run(None, {inp_name: x})[0]
    p = np.exp(out - out.max(1, keepdims=True))
    p = p / p.sum(1, keepdims=True)
    return {"negative_valence": float(p[0, 1]), "shape_ok": shape_ok,
            "spectrogram": spectrogram_picture(x, cfg), "clip_seconds": round(clip_seconds, 3)}


def spectrogram_picture(x: np.ndarray, cfg: dict) -> dict:
    """Packs the model's input into a small picture the web page can draw.

    Args:
        x: The array returned by `preprocess`, shape (1, 1, n_mels, frames).
        cfg: The model's `config.json` (for the frequency range).

    Returns:
        A dict with `rows` (mel bands, lowest pitch first), `cols` (time steps), `fmin`, `fmax`,
        `seconds` (always 1.0, the part of the sound the model scores) and `data`: one byte per
        pixel, row by row, base64 encoded. 0 is the quietest and 255 the loudest.
    """
    import base64
    img = x[0, 0]
    pix = (np.clip((img + 1) / 2, 0, 1) * 255).astype(np.uint8)
    mel = cfg["preprocessing"]["mel"]
    return {"rows": int(pix.shape[0]), "cols": int(pix.shape[1]), "fmin": mel["fmin"], "fmax": mel["fmax"],
            "seconds": 1.0, "data": base64.b64encode(pix.tobytes()).decode("ascii")}
