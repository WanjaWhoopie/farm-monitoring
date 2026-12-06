"""Decides whether a pen looks unusual, by comparing it with that pen's own normal.

Story in four steps:

1. **Windows.** Each pen keeps a history of five-minute "windows". A window holds what was measured in
   those minutes: pigs seen, the activity budget, movement, and calls from the audio model. A video
   and a sound recording from the same five minutes land in the same window; that is how vision and
   audio are fused.
2. **Baseline.** For each hour of the day the engine learns what is normal for the pen: the middle
   value (median) and the usual spread of each measurement.
3. **Z-scores.** The newest window is scored by how many "spreads" it sits from the median, a z-score.
4. **Rules.** Six rules (movement, rest, call, count, feeding, combined) turn z-scores into yes/no
   flags. A rule only fires when it is true in at least 2 of the last 3 windows, so one odd reading
   never raises an alarm. The fired rules set a severity from 0 (normal) to 3 (urgent).

The thresholds, feeding hours and severity targets come from `backend/models/rules.json`, the
deployed rules file from the research repo (`scripts/fusion_rules.py`). They are not hardcoded here.

Each pen's history is stored in `backend/data/pen_windows/<pen name>.json`. With only occasional
uploads, a pen may go a long time before it has enough history for any rule to fire. The result
says so through `baseline_status` instead of guessing.
"""
from __future__ import annotations

import json
import os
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
    """Returns the lock that protects one pen's history file.

    Args:
        pen_id: Name of the pen.

    Returns:
        A lock unique to that pen (created on first use). Different pens never share a lock, so they
        never wait for each other.
    """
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
    """Reads the deployed rules file (`models/rules.json`) fresh from disk.

    Returns:
        The parsed rules: thresholds per rule, feeding hours and the persistence setting.
    """
    return json.loads((MODELS / "rules.json").read_text())


def _pen_path(pen_id: str) -> Path:
    """Gives the history file for a pen.

    Args:
        pen_id: Name of the pen. Anything other than letters, digits, "-" and "_" becomes "_" so the
            name is safe to use as a file name.

    Returns:
        Path of the pen's JSON file inside `DATA`.
    """
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(pen_id))
    return DATA / f"{safe}.json"


def load_history(pen_id: str) -> list[dict]:
    """Loads a pen's saved windows, oldest first.

    Args:
        pen_id: Name of the pen.

    Returns:
        The list of windows, or an empty list if the pen has no history yet.
    """
    p = _pen_path(pen_id)
    return json.loads(p.read_text()) if p.exists() else []


def save_history(pen_id: str, history: list[dict]) -> None:
    """Saves a pen's windows, keeping only the newest `MAX_HISTORY`.

    Args:
        pen_id: Name of the pen.
        history: The full list of windows, oldest first.
    """
    _pen_path(pen_id).write_text(json.dumps(history[-MAX_HISTORY:]))


def latest_window(pen_id: str) -> dict | None:
    """Finds the newest window that was really measured and checked against the rules.

    Seeded stand-in history (see `seed_demo_baseline`) is skipped: its bucket numbers are negative.

    Args:
        pen_id: Name of the pen.

    Returns:
        The window, or None if the pen has no real, evaluated window yet.
    """
    real = [w for w in load_history(pen_id) if w.get("bucket", -1) > 0 and "_fired" in w]
    return real[-1] if real else None


def window_bucket(ts: float | None = None) -> int:
    """Numbers the five-minute slot of the clock that a moment falls in.

    Args:
        ts: A Unix time in seconds. Uses the current time when not given.

    Returns:
        The count of whole five-minute slots since 1970. Two moments in the same slot share a number.
    """
    ts = ts if ts is not None else time.time()
    return int(ts // (WINDOW_MINUTES * 60))


VISION_KEYS = {"pigs_seen", "motion_px_s", "standing", *REST, *ACTIVE}
AUDIO_KEYS = {"calls", "neg_valence"}


def merge_window(pen_id: str, fields: dict[str, Any]) -> dict:
    """Adds new measurements to the pen's current window, or starts a new window.

    A window holds one observation per kind (vision, audio). A video and a sound recording that
    arrive in the same five-minute slot are paired into one window. A second vision (or second
    audio) observation in the same slot starts the NEXT window instead of overwriting the first.
    Without that, two uploads in a row would collapse into one window and the "2 of the last 3
    windows" rule could never be met from uploads. On a device that sends one record every five
    minutes, this behaves exactly like plain five-minute windows.

    Args:
        pen_id: Name of the pen.
        fields: Measurements to add, such as `pigs_seen` and the behaviour shares for vision, or
            `calls` and `neg_valence` for audio. Entries that are None are ignored when merging.

    Returns:
        The window that now holds these measurements (the newest one in the history).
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
    """Adds the combined columns the rules use to a table of windows.

    Args:
        df: One row per window, with an `hour` column and the behaviour shares.

    Returns:
        A copy with missing measurement columns filled with NaN, plus `active` (investigating + eat
        + walk + drink), `rest` (sleep + lying) and `hod` (hour of day, 0 to 23).
    """
    df = df.copy()
    for c in REST + ACTIVE + ["eat", "pigs_seen", "neg_valence"]:
        if c not in df.columns:
            df[c] = np.nan
    df["active"] = df[ACTIVE].sum(1, min_count=1)
    df["rest"] = df[REST].sum(1, min_count=1)
    df["hod"] = df["hour"].astype(int) % 24
    return df


def _fit_baseline(history: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, bool]]:
    """Learns what is normal for each hour of the day from past windows.

    For every hour and every watched measurement it needs at least `MIN_SAMPLES_PER_HOUR` windows.
    It then stores the median and a robust spread (the median absolute deviation, scaled to be
    comparable with a standard deviation, never smaller than that measurement's floor in `FLOORS`).

    Args:
        history: Past windows, one row each (the newest window excluded).

    Returns:
        A table indexed by hour of day with `<field>_med` and `<field>_spread` columns (NaN where
        there is too little data), and a second value that is currently always an empty dict.
    """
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
    """Scores one window against the learned baseline.

    A z-score says how many "spreads" a value sits above (+) or below (-) the pen's usual value for
    that hour. It is left as None when the baseline for that hour or the measurement is missing.

    Args:
        row: The window to score, including its `hour`.
        base: The table returned by `_fit_baseline`.

    Returns:
        A copy of the window with extra `active`/`rest` totals and one `z_<field>` entry per field.
    """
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
    """Looks up whether a rule's condition held in each of the last few windows.

    Args:
        history: Earlier windows, oldest first.
        rule: Name of the rule, for example "count".
        n: How many of the most recent windows to look at.

    Returns:
        One True/False per window (False when the window has no record for the rule).
    """
    return [bool(h.get("_raw", {}).get(rule, False)) for h in history[-n:]]


def evaluate(pen_id: str, window: dict) -> dict:
    """Checks the newest window against the pen's history and decides which rules fire.

    Steps: learn the baseline from all earlier windows, z-score the new window, test each rule's
    condition ("raw"), then require the condition in 2 of the last 3 windows ("fired"). The count
    rule works from the pig count alone. The other rules are switched off when fewer than 4 pigs are
    seen, because the activity numbers are not trustworthy then. Severity is 1 when movement, rest,
    feeding or call fires; 2 for the combined rule or a long run of vision rules; 3 when the count
    rule fires. The outcome is saved onto the window for the next check.

    Args:
        pen_id: Name of the pen.
        window: The newest window, which must already be the last entry in the pen's history.

    Returns:
        A dict with `zscores`, `raw` (conditions this window), `fired` (after persistence),
        `severity` (0 to 3), `baseline_status` (whether each field has a baseline for this hour) and
        `windows_of_history` (how many windows the pen has).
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
        """Returns the z-score threshold for a rule from the rules file, for the audio profile in use."""
        return rules_cfg["rules"][rule]["z_threshold"][AUDIO_PROFILE]

    gated = (window.get("pigs_seen") is not None and window["pigs_seen"] < 4.0)
    feeding_hours = rules_cfg["feeding_hours"]
    in_feed = int(window["hour"]) % 24 in feeding_hours
    min_calls = 5

    def ok(name: str) -> bool:
        """Says whether a z-score could be computed for a field (it is None when there is no baseline)."""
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


def auto_seed_enabled() -> bool:
    """Tells whether a brand-new pen should get stand-in history automatically (demo setting).

    Controlled by the environment variable `PIGSENSE_AUTO_SEED_BASELINE` ("1", "true" or "yes" turns
    it on). It is off by default, so a real farm never gets made-up history.

    Returns:
        True when new pens are seeded on their first analysis.
    """
    return os.environ.get("PIGSENSE_AUTO_SEED_BASELINE", "").strip().lower() in ("1", "true", "yes")


def merge_and_evaluate(pen_id: str, fields: dict[str, Any]) -> tuple[dict, dict]:
    """Adds measurements and checks the rules as one step that no other upload can interrupt.

    Always use this instead of calling `merge_window` and `evaluate` separately. A video upload can
    take tens of seconds, and a sound upload for the same pen that landed between those two calls
    would silently overwrite the other's update (a concurrency test showed this). A lock per pen
    prevents that without making different pens wait for each other.

    When `auto_seed_enabled()` is on and the pen has no history yet, the stand-in baseline is written
    first, so the very first analysis of a pen can already be judged by the rules.

    Args:
        pen_id: Name of the pen.
        fields: Measurements to add, as for `merge_window`.

    Returns:
        A tuple of the updated window and the `evaluate` result.
    """
    with _lock_for(pen_id):
        if auto_seed_enabled() and not load_history(pen_id):
            seed_demo_baseline(pen_id)
        window = merge_window(pen_id, fields)
        result = evaluate(pen_id, window)
    return window, result


# A typical normal window used to build the stand-in history below. Not measured from any real pen.
_NORMAL_WINDOW = {"pigs_seen": 8.0, "motion_px_s": 40.0, "sleep": 0.1, "investigating": 0.3, "eat": 0.25,
                   "standing": 0.15, "lying": 0.1, "walk": 0.08, "drink": 0.02, "calls": 10, "neg_valence": 0.15}


def seed_demo_baseline(pen_id: str, days_equivalent: int = 30) -> int:
    """Writes stand-in "normal" history so a brand-new pen has something to be compared with.

    A real farm builds this history over its first week. The demo cannot wait a week, so this fills
    the pen with 240 five-minute windows spread over all 24 hours. Every window is `_NORMAL_WINDOW`
    (about 8 pigs, a typical activity mix, about 10 calls) varied randomly by about 10 percent.

    This never makes a rule fire. Whether a rule fires depends only on how a real upload's numbers
    compare with this profile. Seeded windows get negative bucket numbers so they can never be
    confused with real windows. Seeding replaces any history the pen already has.

    Args:
        pen_id: Name of the pen to seed.
        days_equivalent: How many days the history should pretend to cover.

    Returns:
        The number of windows written.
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
