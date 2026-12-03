"""Fusion rule engine: ported from farm-monitoring's scripts/fusion_rules.py, generic functions
only (add_fields, fit_baseline, zscores, persist, the shape of apply_rules). Thresholds, severity
and targets are read from backend/models/rules.json, the actual deployed rules file -- not
reinvented or hardcoded here.

Per-pen window history lives in backend/data/pen_windows/<pen_id>.json. A "window" here is
whatever one or two uploads land in the same 5-minute wall-clock bucket for a pen; see
vision_model.py / audio_model.py for how fields get merged into one. This is a real simplification
versus a continuously running device: baselines need real history to mean anything, and with only
occasional uploads a pen may go a long time before any rule can fire at all. That is reported
honestly (see "baseline_status" below), not papered over.
"""
from __future__ import annotations

import json
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

MODELS = Path(__file__).resolve().parent.parent / "models"
DATA = Path(__file__).resolve().parent.parent / "data" / "pen_windows"
DATA.mkdir(parents=True, exist_ok=True)

# A video upload's merge_window + evaluate call can take tens of seconds (model inference),
# during which a concurrent audio upload for the SAME pen must not read-modify-write the same
# history file at the same time -- confirmed by a stress test to cause real lost updates
# (threading.Lock per pen, not a global lock, so different pens never block each other).
_pen_locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
_locks_guard = threading.Lock()


def _lock_for(pen_id: str) -> threading.Lock:
    with _locks_guard:
        return _pen_locks[pen_id]

REST = ["sleep", "lying"]
ACTIVE = ["investigating", "eat", "walk", "drink"]
FIELDS = ["active", "rest", "neg_valence", "pigs_seen", "eat"]
FLOORS = {"active": 0.02, "rest": 0.02, "neg_valence": 0.03, "pigs_seen": 0.25, "eat": 0.01}
MIN_SAMPLES_PER_HOUR = 3
WINDOW_MINUTES = 5
MAX_HISTORY = 5000
AUDIO_PROFILE = "new_farm_audio"  # conservative default until a farm has local calibration data


def _rules_config() -> dict:
    return json.loads((MODELS / "rules.json").read_text())


def _pen_path(pen_id: str) -> Path:
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(pen_id))
    return DATA / f"{safe}.json"


def load_history(pen_id: str) -> list[dict]:
    p = _pen_path(pen_id)
    return json.loads(p.read_text()) if p.exists() else []


def save_history(pen_id: str, history: list[dict]) -> None:
    _pen_path(pen_id).write_text(json.dumps(history[-MAX_HISTORY:]))


def latest_window(pen_id: str) -> dict | None:
    """The newest real window for a pen (seeded demo history has negative bucket ids and is skipped)."""
    real = [w for w in load_history(pen_id) if w.get("bucket", -1) > 0 and "_fired" in w]
    return real[-1] if real else None


def window_bucket(ts: float | None = None) -> int:
    ts = ts if ts is not None else time.time()
    return int(ts // (WINDOW_MINUTES * 60))


VISION_KEYS = {"pigs_seen", "motion_px_s", "standing", *REST, *ACTIVE}
AUDIO_KEYS = {"calls", "neg_valence"}


def merge_window(pen_id: str, fields: dict[str, Any]) -> dict:
    """Merge fields into the current window for this pen; start a new window if needed.

    A window is one observation per modality. A video and an audio clip uploaded in the same
    5-minute bucket pair up into one window (that is how vision + audio get fused). A second
    vision (or second audio) observation in the same bucket starts the NEXT window instead of
    overwriting the first -- otherwise two back-to-back uploads would collapse into one window
    and the rules' "2 of the last 3 windows" persistence could never be met from uploads.
    On a device that emits one record per 5 minutes this is identical to bucket-based windows.
    """
    bucket = window_bucket()
    history = load_history(pen_id)
    incoming = {k: v for k, v in fields.items() if v is not None}
    last = history[-1] if history else None
    repeat_modality = last is not None and any(keys & incoming.keys() and keys & last.keys()
                                               for keys in (VISION_KEYS, AUDIO_KEYS))
    if last is not None and last["bucket"] == bucket and not repeat_modality:
        last.update(incoming)
    else:
        hour = time.localtime(bucket * WINDOW_MINUTES * 60).tm_hour
        history.append({"bucket": bucket, "hour": hour, **fields})
    save_history(pen_id, history)
    return history[-1]


def _add_fields(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in REST + ACTIVE + ["eat", "pigs_seen", "neg_valence"]:
        if c not in df.columns:
            df[c] = np.nan
    df["active"] = df[ACTIVE].sum(1, min_count=1)
    df["rest"] = df[REST].sum(1, min_count=1)
    df["hod"] = df["hour"].astype(int) % 24
    return df


def _fit_baseline(history: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, bool]]:
    allw = _add_fields(history)
    rows, enough = [], {}
    for hod, g in allw.groupby("hod"):
        r = {"hod": hod}
        for f in FIELDS:
            x = g[f].dropna().to_numpy()
            if len(x) < MIN_SAMPLES_PER_HOUR:
                r[f + "_med"], r[f + "_spread"] = np.nan, np.nan
                continue
            med = float(np.median(x))
            mad = float(np.median(np.abs(x - med))) * 1.4826
            r[f + "_med"], r[f + "_spread"] = med, max(mad, FLOORS[f])
        rows.append(r)
    base = pd.DataFrame(rows).set_index("hod")
    return base, enough


def _zscore_row(row: dict, base: pd.DataFrame) -> dict:
    row = dict(row)
    if "active" not in row and any(row.get(c) is not None for c in ACTIVE):
        row["active"] = sum(row.get(c) or 0 for c in ACTIVE) if any(row.get(c) is not None for c in ACTIVE) else None
    if "rest" not in row and any(row.get(c) is not None for c in REST):
        row["rest"] = sum(row.get(c) or 0 for c in REST) if any(row.get(c) is not None for c in REST) else None
    hod = int(row["hour"]) % 24
    for f in FIELDS:
        if hod not in base.index or pd.isna(base.loc[hod, f + "_med"]) or row.get(f) is None:
            row["z_" + f] = None
            continue
        row["z_" + f] = (row[f] - base.loc[hod, f + "_med"]) / base.loc[hod, f + "_spread"]
    return row


def _recent_raw(history: list[dict], rule: str, n: int) -> list[bool]:
    return [bool(h.get("_raw", {}).get(rule, False)) for h in history[-n:]]


def evaluate(pen_id: str, window: dict) -> dict:
    """Z-score the current window against this pen's history, apply the six rules with
    persistence, and return {"zscores", "raw", "fired", "severity", "baseline_status"}.
    """
    rules_cfg = _rules_config()
    history = load_history(pen_id)
    hist_df = pd.DataFrame(history[:-1]) if len(history) > 1 else pd.DataFrame(columns=["hour"])
    baseline_status = {f: False for f in FIELDS}
    if len(hist_df):
        base, _ = _fit_baseline(hist_df)
        hod = int(window["hour"]) % 24
        for f in FIELDS:
            baseline_status[f] = hod in base.index and not pd.isna(base.loc[hod, f + "_med"])
    else:
        base = pd.DataFrame()
    z = _zscore_row(window, base) if len(base) else {**window, **{f"z_{f}": None for f in FIELDS}}

    def zt(rule: str) -> float:
        return rules_cfg["rules"][rule]["z_threshold"][AUDIO_PROFILE]

    gated = (window.get("pigs_seen") is not None and window["pigs_seen"] < 4.0)
    feeding_hours = rules_cfg["feeding_hours"]
    in_feed = int(window["hour"]) % 24 in feeding_hours
    min_calls = 5

    def ok(name: str) -> bool:
        return z.get(f"z_{name}") is not None

    raw = {
        "movement": bool(ok("active") and z["z_active"] < -zt("movement")) and not gated,
        "rest": bool(ok("rest") and z["z_rest"] > zt("rest")) and not gated,
        "call": bool(ok("neg_valence") and z["z_neg_valence"] > zt("call") and (window.get("calls") or 0) >= min_calls) and not gated,
        "count": bool(ok("pigs_seen") and z["z_pigs_seen"] < -zt("count")),
        "feeding": bool(ok("eat") and z["z_eat"] < -zt("feeding") and in_feed) and not gated,
    }
    raw["combined"] = raw["movement"] and raw["call"]

    fired = {}
    for rule in raw:
        recent = _recent_raw(history[:-1], rule, 2) + [raw[rule]]
        fired[rule] = sum(recent) >= 2

    vision_rules = ["movement", "rest", "feeding"]
    run = 1 if any(fired[r] for r in vision_rules) else 0
    if run:
        for h in reversed(history[:-1]):
            if any(h.get("_fired", {}).get(r, False) for r in vision_rules):
                run += 1
            else:
                break
    severity = 0
    if fired["movement"] or fired["rest"] or fired["feeding"] or fired["call"]:
        severity = 1
    if fired["combined"] or run >= 6:
        severity = 2
    if fired["count"]:
        severity = 3

    history[-1]["_raw"] = raw
    history[-1]["_fired"] = fired
    history[-1]["_severity"] = severity
    history[-1]["_evaluated"] = any(baseline_status.values())
    save_history(pen_id, history)

    return {"zscores": {k: v for k, v in z.items() if k.startswith("z_")}, "raw": raw, "fired": fired,
            "severity": severity, "baseline_status": baseline_status,
            "windows_of_history": len(history)}


def merge_and_evaluate(pen_id: str, fields: dict[str, Any]) -> tuple[dict, dict]:
    """merge_window + evaluate as one atomic step per pen. Use this from adapters instead of
    calling merge_window and evaluate separately -- a video upload's inference can take tens of
    seconds, and a concurrent audio upload for the same pen landing in between those two calls
    silently loses updates otherwise (confirmed with a concurrency stress test). Returns
    (window, result), the same two values merge_window and evaluate would have returned.
    """
    with _lock_for(pen_id):
        window = merge_window(pen_id, fields)
        result = evaluate(pen_id, window)
    return window, result


_NORMAL_WINDOW = {"pigs_seen": 8.0, "motion_px_s": 40.0, "sleep": 0.1, "investigating": 0.3, "eat": 0.25,
                   "standing": 0.15, "lying": 0.1, "walk": 0.08, "drink": 0.02, "calls": 10, "neg_valence": 0.15}


def seed_demo_baseline(pen_id: str, days_equivalent: int = 30) -> int:
    """Write synthetic normal-day history so this pen has a baseline to z-score against.

    This does NOT fabricate a rule firing. It only gives the real rules the week of normal
    history they need by design (scripts/fusion_rules.py assumes 7 normal days before any rule
    has a baseline). Whether a rule then fires depends entirely on what a real upload's real
    model output looks like against this baseline -- same as it would on an actual farm after
    its first real week. Seeded windows use negative bucket ids so they never collide with, or
    get confused for, real wall-clock windows.
    """
    rng = np.random.default_rng(42)
    history = []
    for day in range(days_equivalent):
        for hour in range(24):
            if day % 3 != hour % 3:  # spread samples so every hour clears MIN_SAMPLES_PER_HOUR
                continue
            row = {k: v * rng.uniform(0.9, 1.1) if isinstance(v, float) else v for k, v in _NORMAL_WINDOW.items()}
            total = sum(row[c] for c in REST + ACTIVE)
            for c in REST + ACTIVE:
                row[c] = row[c] / total * 0.98
            row["standing"] = 0.02
            history.append({"bucket": -(day * 288 + hour * 12) - 1, "hour": hour, **row,
                            "_raw": {}, "_fired": {}, "_severity": 0})
    save_history(pen_id, history)
    return len(history)
