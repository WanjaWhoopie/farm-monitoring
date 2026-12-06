"""Whole-clip contrast check against a RUNNING server: do two clips with different behaviour look different?

    python scripts/contrast_demo.py --base http://127.0.0.1:8001 \
        --clip C:/path/to/annotated/2019_12_02/000005 --clip C:/path/to/annotated/2019_12_02/000208

Each --clip is a folder holding color.mp4 (and, if present, output.json with the human labels).
The clips are uploaded with a frame rate of 6.04 (the dataset files claim 30 but were captured at
6.04; use --fps for other footage). Takes about 2-5 minutes per 5-minute clip on CPU.

What to expect (see docs/TESTING_GUIDE.md section H): the model gets the DIRECTION of the change right
but shows only about a quarter to a half of its size, and eating tracks best.
"""
from __future__ import annotations

import argparse
import json
import secrets
import sys
from pathlib import Path

import numpy as np
import requests

ORDER = ["sleep", "investigating", "eat", "standing", "lying", "walk", "drink"]
REST, ACTIVE = ["sleep", "lying"], ["investigating", "eat", "walk", "drink"]


def shares(budget: dict) -> dict:
    """Condenses a seven-behaviour budget into the three numbers compared here.

    Args:
        budget: Share of time per behaviour (each from 0 to 1).

    Returns:
        A dict with `rest` (sleep + lying), `active` (investigating + eat + walk + drink) and `eat`.
    """
    return {"rest": sum(budget[c] for c in REST), "active": sum(budget[c] for c in ACTIVE), "eat": budget["eat"]}


def human_budget(clip_dir: Path) -> dict | None:
    """Pen budget from the human labels: each pig's label carried forward, sampled every 3rd frame, averaged over pigs."""
    f = clip_dir / "output.json"
    if not f.exists():
        return None
    per_pig = []
    for pig in json.loads(f.read_text())["objects"]:
        frames = sorted(pig["frames"], key=lambda k: k["frameNumber"])
        numbers = np.array([k["frameNumber"] for k in frames])
        labels = [frames[max(0, int(np.searchsorted(numbers, n, side="right")) - 1)]["behaviour"] for n in range(0, 1800, 3)]
        per_pig.append({c: labels.count(c) / len(labels) for c in ORDER})
    return {c: float(np.mean([p[c] for p in per_pig])) for c in ORDER}


def main() -> int:
    """Uploads two clips, prints the model's budget beside the human labels and compares the change.

    Returns:
        0 if the model's direction of change agrees with the human labels for rest, active and eat
        (or there are no labels to compare with); 1 otherwise.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--clip", action="append", required=True, type=Path, help="clip folder, give exactly two")
    ap.add_argument("--fps", default="6.04", help="real frame rate of the footage")
    args = ap.parse_args()
    if len(args.clip) != 2:
        ap.error("give exactly two --clip folders")
    run = secrets.token_hex(3)
    rows = []
    for i, clip in enumerate(args.clip):
        video = clip / "color.mp4"
        print(f"uploading {clip.parent.name}/{clip.name} ({video.stat().st_size / 1e6:.0f} MB) ...", flush=True)
        with video.open("rb") as fh:
            r = requests.post(f"{args.base.rstrip('/')}/api/analyze", files={"file": (video.name, fh, "video/mp4")},
                              data={"media_type": "video", "pen_id": f"Contrast-{run}-{'AB'[i]}", "source_fps": args.fps}, timeout=1800)
        r.raise_for_status()
        m = r.json()["result"]["metrics"]
        print(f"   fps used {m['source_fps']} ({m['fps_source']}), {len(m['tracks'])} tracks", flush=True)
        rows.append((f"{clip.parent.name}/{clip.name}", shares(m["budget"]), human_budget(clip)))
    print(f"\n{'clip':26}{'':14}{'rest':>7}{'active':>8}{'eat':>6}")
    for name, model, truth in rows:
        if truth:
            t = shares(truth)
            print(f"{name:26}{'human labels':14}{t['rest']:>7.2f}{t['active']:>8.2f}{t['eat']:>6.2f}")
        print(f"{'':26}{'model output':14}{model['rest']:>7.2f}{model['active']:>8.2f}{model['eat']:>6.2f}")
    (_, ma, ta), (_, mb, tb) = rows
    print("\nchange from the first clip to the second:")
    ok = True
    for k in ("rest", "active", "eat"):
        line = f"  {k:7} model {mb[k] - ma[k]:+.2f}"
        if ta and tb:
            true_change = shares(tb)[k] - shares(ta)[k]
            agree = np.sign(true_change) == np.sign(mb[k] - ma[k]) or abs(true_change) < 0.05
            ok &= bool(agree)
            line += f"   human labels {true_change:+.2f}   direction {'agrees' if agree else 'DISAGREES'}"
        print(line)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
