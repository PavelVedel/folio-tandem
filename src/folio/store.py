"""SQLite storage for one ingested book.

Each PDF gets its own .sqlite file so the tables stay easy to open and inspect.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS books (
    id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    source_path TEXT NOT NULL,
    source_hash TEXT NOT NULL UNIQUE,
    page_count INTEGER NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS segments (
    id TEXT PRIMARY KEY,
    book_id INTEGER NOT NULL,
    page INTEGER NOT NULL,
    seq INTEGER NOT NULL,
    kind TEXT NOT NULL,
    source_text TEXT NOT NULL,
    source_hash TEXT NOT NULL,
    font_size REAL,
    bbox_json TEXT,
    FOREIGN KEY (book_id) REFERENCES books(id) ON DELETE CASCADE,
    UNIQUE (book_id, page, seq)
);

CREATE TABLE IF NOT EXISTS glossary_runs (
    id INTEGER PRIMARY KEY,
    book_id INTEGER NOT NULL,
    version INTEGER NOT NULL,
    page_from INTEGER NOT NULL,
    page_to INTEGER NOT NULL,
    settings_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (book_id) REFERENCES books(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS glossary (
    id INTEGER PRIMARY KEY,
    glossary_run_id INTEGER NOT NULL,
    term_en TEXT NOT NULL,
    term_ru TEXT,
    keep_original INTEGER NOT NULL DEFAULT 0,
    frequency INTEGER NOT NULL,
    evidence_json TEXT NOT NULL,
    UNIQUE (glossary_run_id, term_en),
    FOREIGN KEY (glossary_run_id) REFERENCES glossary_runs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS glossary_candidates (
    id INTEGER PRIMARY KEY,
    glossary_run_id INTEGER NOT NULL,
    term_en TEXT NOT NULL,
    frequency INTEGER NOT NULL,
    kind TEXT NOT NULL,
    evidence_json TEXT NOT NULL,
    review_status TEXT NOT NULL,
    is_term INTEGER,
    keep_original INTEGER,
    term_ru TEXT,
    reason TEXT,
    UNIQUE (glossary_run_id, term_en),
    FOREIGN KEY (glossary_run_id) REFERENCES glossary_runs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY,
    book_id INTEGER NOT NULL,
    name TEXT NOT NULL,
    model_id TEXT NOT NULL,
    use_glossary INTEGER NOT NULL,
    glossary_run_id INTEGER,
    page_from INTEGER NOT NULL,
    page_to INTEGER NOT NULL,
    settings_json TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    FOREIGN KEY (book_id) REFERENCES books(id) ON DELETE CASCADE,
    FOREIGN KEY (glossary_run_id) REFERENCES glossary_runs(id)
);

CREATE TABLE IF NOT EXISTS translations (
    id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL,
    segment_id TEXT NOT NULL,
    translated_text TEXT,
    status TEXT NOT NULL,
    finish_reason TEXT,
    latency_ms INTEGER,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    error TEXT,
    prompt_version TEXT,
    UNIQUE (run_id, segment_id),
    FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE,
    FOREIGN KEY (segment_id) REFERENCES segments(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS combine_runs (
    id INTEGER PRIMARY KEY,
    book_id INTEGER NOT NULL,
    page_from INTEGER NOT NULL,
    page_to INTEGER NOT NULL,
    model_id TEXT NOT NULL,
    settings_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (book_id) REFERENCES books(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS segment_groups (
    id INTEGER PRIMARY KEY,
    combine_run_id INTEGER NOT NULL,
    page INTEGER NOT NULL,
    group_index INTEGER NOT NULL,
    segment_ids_json TEXT NOT NULL,
    source_text TEXT NOT NULL,
    UNIQUE (combine_run_id, page, group_index),
    FOREIGN KEY (combine_run_id) REFERENCES combine_runs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS qa_results (
    id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL,
    segment_id TEXT NOT NULL,
    check_name TEXT NOT NULL,
    result TEXT NOT NULL,
    detail TEXT,
    FOREIGN KEY (run_id) REFERENCES runs(id) ON DELETE CASCADE
);
"""


@dataclass(frozen=True)
class Segment:
    id: str
    page: int
    seq: int
    kind: str
    source_text: str
    source_hash: str
    font_size: float | None
    bbox: tuple[float, float, float, float] | None


@dataclass(frozen=True)
class BookExtract:
    title: str
    source_path: str
    source_hash: str
    page_count: int
    segments: list[Segment]
    empty_pages: list[int]


@dataclass(frozen=True)
class SaveResult:
    db_path: Path
    skipped: bool
    replaced: bool
    book_id: int
    segment_count: int


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, decl: str) -> None:
    existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
    if column not in existing:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")


def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    _ensure_column(conn, "translations", "prompt_tokens", "INTEGER")
    _ensure_column(conn, "translations", "completion_tokens", "INTEGER")
    conn.commit()


def find_book_by_hash(conn: sqlite3.Connection, source_hash: str) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM books WHERE source_hash = ?",
        (source_hash,),
    ).fetchone()


def save_extract(
    db_path: Path,
    extract: BookExtract,
    *,
    replace: bool = False,
) -> SaveResult:
    """Write a book extract.

    If the same source_hash is already stored, skip unless replace=True.
    Replace deletes the old book row; segments go with it via ON DELETE CASCADE.
    """
    conn = connect(db_path)
    try:
        init_schema(conn)
        existing = find_book_by_hash(conn, extract.source_hash)
        if existing and not replace:
            count = conn.execute(
                "SELECT COUNT(*) FROM segments WHERE book_id = ?",
                (existing["id"],),
            ).fetchone()[0]
            return SaveResult(
                db_path=db_path,
                skipped=True,
                replaced=False,
                book_id=int(existing["id"]),
                segment_count=int(count),
            )

        replaced = existing is not None
        with conn:
            if existing:
                conn.execute("DELETE FROM books WHERE id = ?", (existing["id"],))

            created_at = datetime.now(timezone.utc).isoformat()
            cursor = conn.execute(
                """
                INSERT INTO books (title, source_path, source_hash, page_count, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    extract.title,
                    extract.source_path,
                    extract.source_hash,
                    extract.page_count,
                    created_at,
                ),
            )
            book_id = int(cursor.lastrowid)
            conn.executemany(
                """
                INSERT INTO segments (
                    id, book_id, page, seq, kind, source_text, source_hash, font_size, bbox_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        segment.id,
                        book_id,
                        segment.page,
                        segment.seq,
                        segment.kind,
                        segment.source_text,
                        segment.source_hash,
                        segment.font_size,
                        json.dumps(segment.bbox) if segment.bbox else None,
                    )
                    for segment in extract.segments
                ],
            )

        return SaveResult(
            db_path=db_path,
            skipped=False,
            replaced=replaced,
            book_id=book_id,
            segment_count=len(extract.segments),
        )
    finally:
        conn.close()


def load_summary(db_path: Path) -> dict:
    conn = connect(db_path)
    try:
        init_schema(conn)
        book = conn.execute("SELECT * FROM books ORDER BY id DESC LIMIT 1").fetchone()
        if book is None:
            return {"book": None, "segment_count": 0, "kinds": {}, "empty_pages": []}

        kinds = {
            row["kind"]: row["n"]
            for row in conn.execute(
                """
                SELECT kind, COUNT(*) AS n
                FROM segments
                WHERE book_id = ?
                GROUP BY kind
                ORDER BY kind
                """,
                (book["id"],),
            )
        }
        empty_pages = [
            int(row["page"])
            for row in conn.execute(
                """
                SELECT page FROM segments
                WHERE book_id = ? AND kind = 'empty_page'
                ORDER BY page
                """,
                (book["id"],),
            )
        ]
        segment_count = conn.execute(
            "SELECT COUNT(*) FROM segments WHERE book_id = ?",
            (book["id"],),
        ).fetchone()[0]
        preview = [
            dict(row)
            for row in conn.execute(
                """
                SELECT id, page, kind, source_text
                FROM segments
                WHERE book_id = ?
                ORDER BY page, seq
                LIMIT 8
                """,
                (book["id"],),
            )
        ]
        return {
            "book": dict(book),
            "segment_count": int(segment_count),
            "kinds": kinds,
            "empty_pages": empty_pages,
            "preview": preview,
        }
    finally:
        conn.close()
