"""Event record: what leaves the farm. JSON form, 24-byte binary form, and the farmer message.

Format is farm-monitoring's deploy/event_record.md. encode_binary / decode_binary / crc8 are ported
from its scripts/event_summary.py and checked byte for byte against that encoder
(tests/fixtures/event_record_vectors.json, produced by running the original on its real records).
Deliberate difference: out-of-range values are clamped instead of raising, so a busy pen can never
make a send fail.
"""
from __future__ import annotations

import base64
import json
import re
import struct
import time
import zlib
from typing import Any

CLASSES7 = ["sleep", "investigating", "eat", "standing", "lying", "walk", "drink"]
RULE_BITS = ["movement", "rest", "call", "combined", "count", "feeding"]  # bit 0..5 of the flags byte
BINARY_FORMAT = "<BBIBB7BHBBB"
WINDOW_MIN = 5
SEVERITY_NAMES = ["normal", "watch", "alert", "urgent"]
DELIVERY = {0: "routine record, sent every window", 1: "goes in the daily summary",
            2: "send at once", 3: "send at once"}  # from rules.json "severity.send"
RULE_TEXT = {"movement": "activity below normal", "rest": "resting more than normal",
             "call": "more distress calls than normal", "combined": "low activity and distress calls together",
             "count": "fewer pigs seen than expected", "feeding": "less eating than normal at feeding time"}


def crc8(data: bytes) -> int:
    crc = 0
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def encode_binary(s: dict) -> bytes:
    budget = s.get("budget") or {}
    audio = s.get("audio") or {}
    shares = [_clamp(int(round(255 * (budget.get(c) or 0))), 0, 255) for c in CLASSES7]
    flags = sum(1 << RULE_BITS.index(f) for f in s.get("flags", []) if f in RULE_BITS)
    flags |= (int(s.get("severity", 0)) & 0b11) << 6
    body = struct.pack(BINARY_FORMAT, s["v"], s["pen"], s["t"], s["win_min"],
                       _clamp(int(round(10 * (s.get("pigs_seen") or 0))), 0, 255), *shares,
                       _clamp(int(round(10 * (s.get("motion_px_s") or 0))), 0, 65535),
                       _clamp(int(audio.get("calls") or 0), 0, 255),
                       _clamp(int(round(255 * (audio.get("neg_valence") or 0))), 0, 255), flags)
    return body + bytes([crc8(body)]) + bytes(3)


def decode_binary(b: bytes) -> dict:
    """Inverse of encode_binary. Raises ValueError on a bad length or CRC."""
    if len(b) != 24:
        raise ValueError(f"expected 24 bytes, got {len(b)}")
    body = b[:20]
    if crc8(body) != b[20]:
        raise ValueError("CRC mismatch")
    v, pen, t, win_min, pigs10, *rest = struct.unpack(BINARY_FORMAT, body)
    shares, motion10, calls, neg255, flags = rest[:7], rest[7], rest[8], rest[9], rest[10]
    return {"v": v, "pen": pen, "t": t, "win_min": win_min, "pigs_seen": pigs10 / 10,
            "budget": {c: round(x / 255, 3) for c, x in zip(CLASSES7, shares)},
            "motion_px_s": motion10 / 10,
            "audio": {"calls": calls, "neg_valence": round(neg255 / 255, 3)},
            "flags": [r for i, r in enumerate(RULE_BITS) if flags >> i & 1],
            "severity": flags >> 6}


def pen_number(pen_id: str) -> int:
    """The record's pen is one byte; the app uses names. Trailing digits ("Pen 01" -> 1), else a stable hash."""
    m = re.search(r"(\d+)\s*$", pen_id)
    return (int(m.group(1)) if m else zlib.crc32(pen_id.encode("utf-8"))) & 0xFF


def _ascii(text: str) -> str:
    return "".join(ch if ord(ch) < 128 else "?" for ch in text)


def message_text(pen_id: str, record: dict, modalities: dict, evaluated: bool) -> str:
    """Short plain-ASCII text for the farmer (fits two SMS segments). Missing signals are said, not shown as zeros."""
    when = time.strftime("%H:%M", time.localtime(record["t"]))
    severity = record["severity"]
    parts = []
    if record["flags"]:
        parts.append("; ".join(RULE_TEXT[f] for f in record["flags"]).capitalize() + ".")
    elif not evaluated:
        parts.append("Rules not checked yet (no history for this pen).")
    else:
        parts.append("Nothing unusual for this pen.")
    if modalities["count"]:
        parts.append(f"Pigs seen: {record['pigs_seen']:g}.")
    if modalities["budget"]:
        top = [(k, v) for k, v in sorted(record["budget"].items(), key=lambda kv: -kv[1])[:3] if v > 0]
        parts.append("Activity: " + ", ".join(f"{k} {round(v * 100)}%" for k, v in top) + ".")
    if modalities["audio"]:
        parts.append(f"{record['audio']['calls']} call(s), {round(record['audio']['neg_valence'] * 100)}% negative.")
    else:
        parts.append("No audio this window.")
    if severity >= 2:
        parts.append("Please check the pen.")
    return _ascii(f"PigSense {pen_id[:24]} {when}: {SEVERITY_NAMES[severity].upper()}\n" + " ".join(parts))


def summary_for_result(pen_id: str, window: dict, result: dict) -> dict:
    """build_summary from what _fusion.merge_and_evaluate returned (window, result)."""
    return build_summary(pen_id, window, result["fired"], result["severity"], any(result["baseline_status"].values()))


def build_summary(pen_id: str, window: dict, fired: dict, severity: int, evaluated: bool,
                  src: str = "pigsense webapp") -> dict:
    """Event summary for one fused window: the spec'd record plus its 24-byte form and the message."""
    mods = {"count": window.get("pigs_seen") is not None,
            "budget": all(window.get(c) is not None for c in CLASSES7),
            "audio": window.get("calls") is not None and window.get("neg_valence") is not None}
    flags = [r for r in RULE_BITS if fired.get(r)]
    motion = window.get("motion_px_s")
    record = {"v": 1, "pen": pen_number(pen_id), "t": int(window["bucket"]) * WINDOW_MIN * 60, "win_min": WINDOW_MIN,
              "pigs_seen": round(float(window["pigs_seen"]), 1) if mods["count"] else None,
              "budget": {c: round(float(window[c]), 3) for c in CLASSES7} if mods["budget"] else None,
              "motion_px_s": round(float(motion), 1) if motion is not None else None,
              "audio": ({"calls": int(window["calls"]), "neg_valence": round(float(window["neg_valence"]), 3)}
                        if mods["audio"] else {"calls": None, "neg_valence": None}),
              "flags": flags, "severity": int(severity), "src": src}
    binary = encode_binary(record)
    return {"pen_id": pen_id, "record": record, "binary_hex": binary.hex(),
            "binary_base64": base64.b64encode(binary).decode(), "binary_bytes": len(binary),
            "json_bytes": len(json.dumps(record, separators=(",", ":"))),
            "modalities": mods, "rules_evaluated": bool(evaluated),
            "severity": int(severity), "severity_name": SEVERITY_NAMES[int(severity)],
            "delivery": DELIVERY[int(severity)],
            "message": message_text(pen_id, record, mods, evaluated)}
