"""SQLite storage for comments and their aspect–sentiment predictions."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Sequence
from datetime import date, datetime
from pathlib import Path

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS comments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,          -- 'uit-visfd' or 'api'
    ext_id TEXT,                   -- e.g. 'test:123' for dataset rows
    text TEXT NOT NULL,
    n_star INTEGER,
    created DATE,
    date_approx INTEGER NOT NULL DEFAULT 0,  -- 1 = relative date ('2 tuần trước'), anchored to the crawl date
    UNIQUE(source, ext_id)
);
CREATE TABLE IF NOT EXISTS predictions (
    comment_id INTEGER NOT NULL REFERENCES comments(id) ON DELETE CASCADE,
    aspect TEXT NOT NULL,
    sentiment TEXT NOT NULL,
    confidence REAL NOT NULL,
    PRIMARY KEY (comment_id, aspect)
);
CREATE INDEX IF NOT EXISTS idx_comments_created ON comments(created);
"""


def connect(path: str | Path) -> sqlite3.Connection:
    """Open (and create if needed) the database."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    return conn


def insert_comment(conn: sqlite3.Connection, text: str, aspects: Iterable[tuple[str, str, float]],
                   source: str = "api", ext_id: str | None = None, n_star: int | None = None,
                   created: date | None = None, date_approx: bool = False) -> int:
    """Insert one comment with its (aspect, sentiment, confidence) predictions; return its id."""
    created = created or datetime.now().date()
    cur = conn.execute(
        "INSERT OR IGNORE INTO comments(source, ext_id, text, n_star, created, date_approx) VALUES (?, ?, ?, ?, ?, ?)",
        (source, ext_id, text, n_star, created.isoformat(), int(date_approx)),
    )
    if cur.lastrowid and cur.rowcount:
        cid = cur.lastrowid
    else:  # already present (same source + ext_id)
        cid = conn.execute("SELECT id FROM comments WHERE source=? AND ext_id=?", (source, ext_id)).fetchone()[0]
    conn.executemany(
        "INSERT OR REPLACE INTO predictions(comment_id, aspect, sentiment, confidence) VALUES (?, ?, ?, ?)",
        [(cid, a, s, float(c)) for a, s, c in aspects],
    )
    return cid


def insert_many(conn: sqlite3.Connection, rows: Sequence[dict]) -> None:
    """Bulk insert dicts with keys text, aspects, source, ext_id, n_star, created, date_approx."""
    with conn:
        for r in rows:
            insert_comment(conn, r["text"], r["aspects"], r.get("source", "api"), r.get("ext_id"),
                           r.get("n_star"), r.get("created"), r.get("date_approx", False))


def mentions(conn: sqlite3.Connection) -> pd.DataFrame:
    """One row per (comment, aspect) prediction, with comment metadata."""
    df = pd.read_sql_query(
        """SELECT c.id AS comment_id, c.source, c.ext_id, c.text, c.n_star, c.created, c.date_approx,
                  p.aspect, p.sentiment, p.confidence
           FROM predictions p JOIN comments c ON c.id = p.comment_id""",
        conn,
    )
    df["created"] = pd.to_datetime(df["created"])
    return df


def count_comments(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT COUNT(*) FROM comments").fetchone()[0]
