"""Where things live on disk, and the app's basic limits.

Defines the folders (frontend, `backend/data`, the uploads folder, the database file), the largest
upload allowed and which file types each kind of recording may use. On import it also reads the
optional `backend/.env` file (see `load_local_env`); a variable already set in the environment always
wins over the file.
"""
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
    """Reads `backend/.env` and puts its `PIGSENSE_*` settings into the environment.

    Lines look like `NAME=value`. Blank lines, comments and names that do not start with `PIGSENSE_`
    are ignored, and surrounding quotes around a value are removed. A variable that is already set
    in the environment is left alone. Does nothing if the file does not exist.
    """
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
