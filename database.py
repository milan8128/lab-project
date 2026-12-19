"""SQLite persistence for enrolled people and access events."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = BASE_DIR / "instance" / "smartface.sqlite3"


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize_database() -> None:
    with get_connection() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS access_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_name TEXT NOT NULL,
                decision TEXT NOT NULL CHECK (decision IN ('GRANTED', 'DENIED')),
                distance REAL,
                created_at TEXT NOT NULL
            );
            """
        )


def list_users() -> list[dict[str, Any]]:
    with get_connection() as connection:
        rows = connection.execute(
            "SELECT id, name, created_at FROM users ORDER BY name"
        ).fetchall()
    return [dict(row) for row in rows]


def add_user(name: str) -> int:
    with get_connection() as connection:
        cursor = connection.execute(
            "INSERT INTO users (name, created_at) VALUES (?, ?)",
            (name, datetime.now(timezone.utc).isoformat()),
        )
        return int(cursor.lastrowid)


def get_user(user_id: int) -> dict[str, Any] | None:
    with get_connection() as connection:
        row = connection.execute(
            "SELECT id, name, created_at FROM users WHERE id = ?", (user_id,)
        ).fetchone()
    return dict(row) if row else None


def delete_user(user_id: int) -> bool:
    with get_connection() as connection:
        cursor = connection.execute("DELETE FROM users WHERE id = ?", (user_id,))
        return cursor.rowcount > 0


def log_access(person_name: str, decision: str, distance: float | None) -> None:
    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO access_logs (person_name, decision, distance, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (
                person_name,
                decision,
                distance,
                datetime.now(timezone.utc).isoformat(),
            ),
        )


def dashboard_data() -> dict[str, Any]:
    with get_connection() as connection:
        total_users = connection.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        total_events = connection.execute(
            "SELECT COUNT(*) FROM access_logs"
        ).fetchone()[0]
        granted = connection.execute(
            "SELECT COUNT(*) FROM access_logs WHERE decision = 'GRANTED'"
        ).fetchone()[0]
        recent_logs = connection.execute(
            "SELECT person_name, decision, distance, created_at "
            "FROM access_logs ORDER BY id DESC LIMIT 10"
        ).fetchall()
    return {
        "total_users": total_users,
        "total_events": total_events,
        "granted": granted,
        "recent_logs": [dict(row) for row in recent_logs],
    }
