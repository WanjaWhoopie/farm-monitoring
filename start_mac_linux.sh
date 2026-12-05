#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/backend"
PORT="${1:-8000}"
if [[ ! -d .venv ]]; then python3 -m venv .venv; fi
.venv/bin/python -m pip install -r requirements.txt
echo "PigSense: http://127.0.0.1:$PORT"
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port "$PORT"
