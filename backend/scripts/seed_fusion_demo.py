"""Seed a pen's fusion-rule baseline so real uploads have real history to z-score against.

This only calls _fusion.seed_demo_baseline (see that function's docstring) -- it writes
synthetic NORMAL windows, never a fabricated anomaly. Whether a rule then fires depends
entirely on what a real image/video/audio upload's real model output looks like, same as the
automatic seeding the app does for a new pen when PIGSENSE_AUTO_SEED_BASELINE is on. This script
is just a terminal shortcut for the same action (and for re-seeding a pen); it is not a separate
or more powerful mechanism.

Usage, from backend/:
    python scripts/seed_fusion_demo.py --pen "Demo Pen A"
    python scripts/seed_fusion_demo.py --pen "Demo Pen A" --reset
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from custom_models import _fusion  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pen", default="Demo Pen A")
    ap.add_argument("--reset", action="store_true", help="only clear this pen's history, do not seed")
    args = ap.parse_args()
    if args.reset:
        _fusion._pen_path(args.pen).unlink(missing_ok=True)
        print(f"cleared history for pen '{args.pen}'")
    else:
        n = _fusion.seed_demo_baseline(args.pen)
        print(f"seeded {n} normal windows across 24 hours for pen '{args.pen}'")
        print("Now upload real images/video/audio for this pen through the app to see the real "
              "rules evaluate against this baseline.")
