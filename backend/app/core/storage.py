"""The small local database (SQLite) that remembers every analysis.

One table, `analyses`, holds a row per upload: when it happened, the pen, the file names, the status
and the full result as JSON. Nothing leaves this computer.
"""
from __future__ import annotations
import sqlite3
from contextlib import contextmanager
from .config import DB_FILE
@contextmanager
def db_connection():
    """Opens the database for one block of work.

    Used as `with db_connection() as conn:`. Changes are saved when the block ends normally, and the
    connection is always closed. Rows can be read by column name.

    Yields:
        An open SQLite connection.
    """
    conn = sqlite3.connect(DB_FILE, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()



def init_db():
    """Creates the `analyses` table if it does not exist yet. Safe to call on every start."""
    with db_connection() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS analyses (
            id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            pen_id TEXT NOT NULL,
            media_type TEXT NOT NULL,
            original_name TEXT NOT NULL,
            stored_name TEXT NOT NULL,
            size_bytes INTEGER NOT NULL,
            status TEXT NOT NULL,
            result_json TEXT NOT NULL
        )""")

