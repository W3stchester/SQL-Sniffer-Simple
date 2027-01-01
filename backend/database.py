from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from threading import Lock

from config import DB_PATH

DatabaseError = sqlite3.Error
VERDICTS = ("Suspicious", "Normal")
_FIELDS = (
    "ts", "query", "prediction", "confidence", "verdict", "attack_type",
    "method", "path", "user_agent", "source", "log_line",
)
_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    query TEXT NOT NULL,
    prediction INTEGER NOT NULL,
    confidence REAL NOT NULL,
    verdict TEXT NOT NULL,
    attack_type TEXT,
    method TEXT,
    path TEXT,
    user_agent TEXT,
    source TEXT,
    log_line TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts);
CREATE INDEX IF NOT EXISTS idx_events_verdict_id ON events(verdict, id);
CREATE INDEX IF NOT EXISTS idx_events_pred ON events(prediction);
CREATE TABLE IF NOT EXISTS monitor_state (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    cleared_through TEXT NOT NULL
);
"""
_schema_lock = Lock()


@contextmanager
def _connection(path: Path):
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            yield conn
    finally:
        conn.close()


@lru_cache(maxsize=16)
def _initialize(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _connection(path) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(_SCHEMA)
        conn.execute("BEGIN IMMEDIATE")
        if "log_line" not in {row["name"] for row in conn.execute("PRAGMA table_info(events)")}:
            conn.execute("ALTER TABLE events ADD COLUMN log_line TEXT")


def init_db() -> None:
    with _schema_lock:
        _initialize(DB_PATH)


@contextmanager
def _conn():
    init_db()
    with _connection(DB_PATH) as conn:
        yield conn


def _iso(stamp: datetime) -> str:
    return stamp.strftime("%Y-%m-%dT%H:%M:%SZ")


def _insert(conn: sqlite3.Connection, event: dict) -> int:
    fields = ",".join(_FIELDS)
    placeholders = ",".join("?" for _ in _FIELDS)
    result = conn.execute(
        f"INSERT INTO events ({fields}) VALUES ({placeholders})",
        [event.get(field) for field in _FIELDS],
    )
    return int(result.lastrowid)


def insert_event(event: dict) -> int:
    event.setdefault("ts", _iso(datetime.now(timezone.utc)))
    with _conn() as conn:
        return _insert(conn, event)


def insert_monitored_event(event: dict) -> bool:
    with _conn() as conn:
        conn.execute("BEGIN IMMEDIATE")
        state = conn.execute("SELECT cleared_through FROM monitor_state WHERE singleton = 1").fetchone()
        if state is not None and event["ts"] <= state["cleared_through"]:
            return False
        _insert(conn, event)
        return True


def recent_events(limit: int = 50, verdict: str | None = None) -> list[dict]:
    sql = "SELECT * FROM events"
    params: tuple = (limit,)
    if verdict is not None:
        if verdict not in VERDICTS:
            raise ValueError("verdict must be Suspicious or Normal")
        sql += " WHERE verdict = ?"
        params = (verdict, limit)
    with _conn() as conn:
        return [dict(row) for row in conn.execute(sql + " ORDER BY id DESC LIMIT ?", params)]


def clear_events() -> int:
    with _conn() as conn:
        conn.execute("BEGIN IMMEDIATE")
        cleared = conn.execute("DELETE FROM events").rowcount
        conn.execute(
            """INSERT INTO monitor_state (singleton, cleared_through) VALUES (1, ?)
               ON CONFLICT(singleton) DO UPDATE SET
                   cleared_through = max(monitor_state.cleared_through, excluded.cleared_through)""",
            (_iso(datetime.now(timezone.utc)),),
        )
        return cleared


def get_stats(now: datetime | None = None) -> dict:
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc).replace(microsecond=0)
    since = now - timedelta(hours=24)
    cutoff_hour = since.replace(minute=0, second=0, microsecond=0)
    with _conn() as conn:
        conn.execute("BEGIN")
        counts = conn.execute(
            """SELECT COUNT(*) AS requests, SUM(CASE WHEN prediction=1 THEN 1 ELSE 0 END) AS attacks
               FROM events"""
        ).fetchone()
        buckets = {
            row["bucket"]: (int(row["attacks"]), int(row["normal"]))
            for row in conn.execute(
                """SELECT substr(ts,1,13) AS bucket,
                          SUM(CASE WHEN prediction=1 THEN 1 ELSE 0 END) AS attacks,
                          SUM(CASE WHEN prediction=0 THEN 1 ELSE 0 END) AS normal
                   FROM events WHERE ts >= ? AND ts <= ? GROUP BY bucket""",
                (_iso(since), _iso(now)),
            )
        }
        by_type = [
            {"type": row["kind"], "count": row["count"]}
            for row in conn.execute(
                """SELECT COALESCE(NULLIF(attack_type, ''), 'Unknown') AS kind, COUNT(*) AS count
                   FROM events WHERE prediction=1 GROUP BY kind ORDER BY count DESC, kind"""
            )
        ]
    total = counts["requests"]
    attacks = counts["attacks"] or 0
    timeseries = []
    for idx in range(25):
        hour = cutoff_hour + timedelta(hours=idx)
        flagged, normal = buckets.get(hour.strftime("%Y-%m-%dT%H"), (0, 0))
        timeseries.append({
            "bucket": _iso(hour), "hour": hour.strftime("%H:00"),
            "attacks": flagged, "normal": normal,
        })
    return {
        "totals": {
            "requests": total, "attacks": attacks, "normal": total - attacks,
            "attack_rate": round(100 * attacks / total, 1) if total else 0.0,
        },
        "last_24h": {
            "attacks": sum(bucket["attacks"] for bucket in timeseries),
            "normal": sum(bucket["normal"] for bucket in timeseries),
        },
        "timeseries": timeseries, "by_type": by_type,
    }
