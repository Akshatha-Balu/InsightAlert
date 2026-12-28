"""SQLite connection management, schema initialization, and query helpers."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator, Iterable

from src.config import DB_PATH, SCHEMA_PATH


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def get_connection(db_path: Path | str | None = None, row_factory: bool = True) -> sqlite3.Connection:
    """Open a SQLite connection with foreign-key enforcement and WAL journaling."""
    target = Path(db_path) if db_path is not None else DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(target), timeout=30.0)
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    if row_factory:
        conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def db_session(db_path: Path | str | None = None) -> Generator[sqlite3.Connection, None, None]:
    """Context manager yielding a transactional SQLite connection."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | str | None = None, reset: bool = False) -> Path:
    """Initialize the SQLite database from schema.sql.

    Args:
        db_path: Override path to the SQLite file. Defaults to config.DB_PATH.
        reset: If True, removes any existing DB (and WAL/SHM sidecars) before creating.
    """
    target = Path(db_path) if db_path is not None else DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)

    if reset:
        for suffix in ("", "-wal", "-shm"):
            candidate = Path(f"{target}{suffix}")
            if candidate.exists():
                candidate.unlink()

    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    conn = get_connection(target, row_factory=False)
    try:
        conn.executescript(schema_sql)
        conn.commit()
    finally:
        conn.close()

    return target


def query_all(
    sql: str,
    params: Iterable[Any] = (),
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Execute a SELECT query and return rows as dictionaries."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute(sql, tuple(params)).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def query_one(
    sql: str,
    params: Iterable[Any] = (),
    db_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Execute a SELECT query and return a single row dict, or None."""
    rows = query_all(sql, params, db_path=db_path)
    return rows[0] if rows else None


def append_audit_log(
    conn: sqlite3.Connection,
    *,
    actor: str,
    action: str,
    alert_id: str | None = None,
    previous_status: str | None = None,
    new_status: str | None = None,
    details: dict[str, Any] | None = None,
    created_at: str | None = None,
) -> int:
    """Insert an immutable entry into audit_logs using an active connection."""
    cursor = conn.execute(
        """
        INSERT INTO audit_logs (
            alert_id, actor, action, previous_status, new_status, details_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            alert_id,
            actor,
            action,
            previous_status,
            new_status,
            json.dumps(details or {}, sort_keys=True),
            created_at or utc_now_iso(),
        ),
    )
    return int(cursor.lastrowid)
