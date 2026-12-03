"""Project paths and settings. Environment variables override backend/.env."""
from __future__ import annotations
import os
import re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = ROOT.parent
FRONTEND = PROJECT_ROOT / 'frontend'
DATA = ROOT / 'data'
DATA.mkdir(parents=True,exist_ok=True)
UPLOADS = DATA / 'uploads'
UPLOADS.mkdir(parents=True,exist_ok=True)
DB_FILE = DATA / 'pigsense.db'
MAX_BYTES = 500 * 1024 * 1024
SUPPORTED = {
  'image': {'.jpg','.jpeg','.png','.webp'},
  'video': {'.mp4','.mov','.webm'},
  'audio': {'.wav','.mp3','.m4a','.ogg','.webm'},
}
def load_local_env():
    file = ROOT / ".env"
    if not file.is_file():
        return
    for line in file.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if re.fullmatch(r"PIGSENSE_[A-Z0-9_]+", key):
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
                value = value[1:-1]
            os.environ.setdefault(key, value)


load_local_env()
