"""End-to-end smoke test against a RUNNING PigSense server, using the real models.

    python scripts/smoke_test.py                       # server on http://127.0.0.1:8000
    python scripts/smoke_test.py --base http://127.0.0.1:8001

Uses the small files in tests/assets/ and fresh pen names each run (so earlier runs never
interfere). Takes about 1-2 minutes on CPU (two 25 s video analyses). Exit code 0 only if every check passes.
Each check mirrors a step in docs/TESTING_GUIDE.md, so a failure here points at that step.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import secrets
import sys
from pathlib import Path

import requests

BACKEND = Path(__file__).resolve().parent.parent
ASSETS = BACKEND / "tests" / "assets"
sys.path.insert(0, str(BACKEND))
from custom_models import _event_record, _fusion  # noqa: E402

results: list[tuple[bool, str, str]] = []


def check(ok: bool, name: str, detail: str = "") -> bool:
    """Records and prints one pass/fail line.

    Args:
        ok: Whether the check passed.
        name: What was checked.
        detail: Optional extra information shown in brackets.

    Returns:
        `ok` as a bool, so checks can be chained.
    """
    results.append((bool(ok), name, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)
    return bool(ok)


def upload(base: str, kind: str, filename: str, mime: str, pen: str) -> dict:
    """Uploads one of the small test files from `tests/assets/` to the running server.

    Args:
        base: Server address, for example `http://127.0.0.1:8001`.
        kind: "image", "video" or "audio".
        filename: File name inside `tests/assets/`.
        mime: The file's media type.
        pen: Pen name to analyse it under.

    Returns:
        The server's JSON answer.
    """
    with open(ASSETS / filename, "rb") as f:
        r = requests.post(f"{base}/api/analyze", files={"file": (filename, f, mime)},
                          data={"media_type": kind, "pen_id": pen}, timeout=300)
    r.raise_for_status()
    return r.json()


def main() -> int:
    """Runs every check against the server and prints a final tally.

    Returns:
        0 if every check passed, otherwise 1.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    base = ap.parse_args().base.rstrip("/")
    run = secrets.token_hex(3)

    # 1. server and adapters
    check(requests.get(f"{base}/api/health", timeout=10).json().get("status") == "ok", "server is up")
    st = requests.get(f"{base}/api/status", timeout=10).json()
    check(st["vision"]["status"] == "ready" and st["audio"]["status"] == "ready", "vision + audio adapters ready",
          f"{st['vision']['name']}, {st['audio']['name']}")
    check(st["max_upload_mb"] >= 500, "upload cap is at least 500 MB", f"{st['max_upload_mb']} MB")

    # 2. detection on a still image (8 pigs are visible in this frame)
    pen_img = f"Smoke-Image-{run}"
    r = upload(base, "image", "pig_pen_8_pigs.jpg", "image/jpeg", pen_img)["result"]
    check(r["status"] == "completed" and len(r["detections"]) == 8, "image: detects all 8 pigs", f"found {len(r['detections'])}")
    check(all(d["confidence"] >= 0.25 for d in r["detections"]), "image: every box is above the 0.25 score threshold")

    # 3. video: detect -> track -> classify -> pen budget
    pen_vid = f"Smoke-Video-{run}"
    r = upload(base, "video", "pig_clip_25s.mp4", "video/mp4", pen_vid)["result"]
    m = r["metrics"]
    check(r["status"] == "completed", "video: analysis completed", r["summary"][:90])
    tracks = m.get("tracks", [])
    check(len(tracks) >= 8, "video: pigs are tracked individually", f"{len(tracks)} tracks for 8 pigs")
    check(all("track_id" in d and "behaviour" in d for d in r["detections"]), "video: every detection carries track_id + behaviour")
    check(all(isinstance(d.get("t"), float) and len(d["box"]) == 4 for d in r["detections"]),
          "video: detections carry a timestamp + box so the UI can draw tracks over the playing video")
    check(abs(sum(m["budget"].values()) - 1.0) < 0.01, "video: pen budget sums to 1", json.dumps(m["budget"]))
    check(set(m["budget"]) == {"sleep", "investigating", "eat", "standing", "lying", "walk", "drink"}, "video: budget has the 7 behaviours")
    check(max(t["frames_tracked"] for t in tracks) >= 40, "video: at least one pig followed across the whole clip",
          f"longest track {max(t['frames_tracked'] for t in tracks)} of ~50 samples")
    check(abs(m["source_fps"] - 6.04) < 0.05 and m["fps_source"] == "file" and 0.45 <= m["sample_interval_s"] <= 0.55,
          "video: sampled in real time (6.04 fps clip -> a box every ~0.5 s, as the behaviour model was trained)",
          f"fps {m['source_fps']} from {m['fps_source']}, interval {m['sample_interval_s']} s, speed {m['motion_px_s']} px/s")

    # 4. audio on its own
    r = upload(base, "audio", "pig_call.wav", "audio/wav", f"Smoke-Audio-{run}")["result"]
    nv = r["metrics"]["negative_valence"]
    check(r["status"] == "completed" and 0 <= nv <= 1, "audio: valence scored", f"P(negative)={nv:.3f}")
    check(r["metrics"]["calls_this_upload"] == 1 and "call" not in r["metrics"]["fired_rules"],
          "audio: one clip = one call, so the call rule (needs >=5) cannot fire by itself")

    # 4b. recordings made in a browser (camera / microphone): .webm files whose header frame rate is meaningless
    r = upload(base, "video", "browser_recording.webm", "video/webm", f"Smoke-Camera-{run}")["result"]
    sampled = r["metrics"].get("frames_sampled") or int(re.search(r"across (\d+) sampled", r["summary"]).group(1))
    check(r["status"] == "completed" and sampled >= 8, "camera recording: the whole clip is sampled by timestamp (a 1000 fps header would give 1 frame)",
          f"{sampled} frames sampled")
    r = upload(base, "audio", "opus_sound.webm", "audio/webm", f"Smoke-Mic-{run}")["result"]
    check(r["status"] == "completed" and 0 <= r["metrics"]["negative_valence"] <= 1,
          "microphone recording: a .webm sound is decoded (needs FFmpeg) and scored", f"P(negative)={r['metrics']['negative_valence']:.3f}")

    # 5. video + audio at the same moment for one pen -> ONE fused window
    pen_fuse = f"Smoke-Fuse-{run}"
    _fusion._pen_path(pen_fuse).unlink(missing_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        fv = ex.submit(upload, base, "video", "pig_clip_25s.mp4", "video/mp4", pen_fuse)
        fa = ex.submit(upload, base, "audio", "pig_call.wav", "audio/wav", pen_fuse)
        fv.result(); fa.result()
    hist = _fusion.load_history(pen_fuse)
    w = hist[-1] if hist else {}
    check(len(hist) == 1 and {"pigs_seen", "eat", "neg_valence", "calls"} <= w.keys(),
          "fusion: simultaneous video + audio land in ONE window with both modalities",
          f"{len(hist)} window(s), keys: pigs_seen={'pigs_seen' in w} behaviour={'eat' in w} audio={'neg_valence' in w}")

    # 5b. the event summary built from that fused window (what would leave the farm)
    es = requests.get(f"{base}/api/event-summary", params={"pen_id": pen_fuse}, timeout=10).json()
    check(all(es["modalities"].values()) and es["binary_bytes"] == 24,
          "summary: the fused window gives one summary with count, activity budget AND audio", json.dumps(es["modalities"]))
    dec = _event_record.decode_binary(bytes.fromhex(es["binary_hex"]))
    rec = es["record"]
    check(dec["pen"] == rec["pen"] and dec["t"] == rec["t"] and dec["severity"] == rec["severity"] and dec["flags"] == rec["flags"]
          and dec["audio"]["calls"] == rec["audio"]["calls"] and abs(dec["pigs_seen"] - rec["pigs_seen"]) < 0.06,
          "summary: the 24-byte record decodes back to the same record (CRC checked)", es["binary_hex"])
    check(es["message"].isascii() and "Pigs seen" in es["message"] and "call(s)" in es["message"] and len(es["message"]) < 320,
          "summary: the farmer message is short plain text covering video and audio", es["message"].replace("\n", " | "))

    # 6. rules: seed a baseline from the app's own endpoint, then watch persistence + the count rule
    pen_rule = f"Smoke-Rules-{run}"
    s = requests.post(f"{base}/api/demo/seed-baseline", json={"pen_id": pen_rule}, timeout=30).json()
    check(s.get("windows_seeded", 0) >= 200, "baseline: seed endpoint wrote normal history", f"{s.get('windows_seeded')} windows")

    r = upload(base, "image", "pig_pen_8_pigs.jpg", "image/jpeg", pen_rule)["result"]["metrics"]
    check(r["baseline_status"]["pigs_seen"] and r["fired_rules"] == [] and r["severity"] == 0,
          "rules: a normal 8-pig upload against the baseline fires nothing", f"severity {r['severity']}")

    first = upload(base, "image", "pig_pen_2_pigs.png", "image/png", pen_rule)
    m1 = first["result"]["metrics"]
    check(m1["pig_count"] <= 3 and m1["fired_rules"] == [] and first["alert"] is None,
          "rules: FIRST low-count upload does not fire (persistence needs 2 of the last 3 windows)",
          f"pig_count {m1['pig_count']}, fired {m1['fired_rules']}")

    second = upload(base, "image", "pig_pen_2_pigs.png", "image/png", pen_rule)
    m2 = second["result"]["metrics"]
    check(m2["fired_rules"] == ["count"] and m2["severity"] == 3,
          "rules: SECOND low-count upload fires the count rule at severity 3 (urgent)",
          f"fired {m2['fired_rules']}, severity {m2['severity']}")
    check(all("confidence" not in e for e in second["result"]["events"]),
          "rules: fired-rule events carry no made-up confidence number")
    alert = second.get("alert") or {}
    check(alert.get("kind") == "pig_count" and alert.get("level") == "urgent",
          "alerts: a real urgent 'fewer pigs seen' alert was created", f"{alert.get('title')} / {alert.get('level')}")
    listed = requests.get(f"{base}/api/alerts", timeout=10).json()
    listed = listed.get("alerts", listed) if isinstance(listed, dict) else listed
    check(any(a.get("pen_id") == pen_rule and a.get("kind") == "pig_count" for a in listed),
          "alerts: it appears in the Farmer alerts inbox (/api/alerts)")

    # 7. the last step: the urgent summary, and sending it (only ever a dry run from this test)
    urgent = requests.get(f"{base}/api/event-summary", params={"pen_id": pen_rule}, timeout=10).json()
    check(urgent["severity_name"] == "urgent" and urgent["record"]["flags"] == ["count"] and urgent["delivery"] == "send at once"
          and "fewer pigs seen" in urgent["message"].lower(),
          "summary: the urgent window's summary carries the count flag and says send at once", urgent["message"].replace("\n", " | "))
    prov = requests.get(f"{base}/api/event-summary/provider", timeout=10).json()
    if prov["sends_real_messages"]:
        check(True, f"send: skipped, a real provider ({prov['provider']}) is configured and this test never sends real messages")
    else:
        sent = requests.post(f"{base}/api/event-summary/send", json={"pen_id": pen_rule}, timeout=15).json()
        check(sent["status"] == "dry_run" and sent["sent"] is False and sent["summary"]["message"] == urgent["message"],
              "send: dry run builds the exact message and sends nothing", sent["message"][:80])

    failed = [n for ok, n, _ in results if not ok]
    print(f"\n{len(results) - len(failed)} of {len(results)} checks passed")
    if failed:
        print("FAILED:", *failed, sep="\n  - ")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
