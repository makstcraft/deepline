"""SQLite store for sessions, catches and recoveries."""
from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

from .paths import db_path

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
  id INTEGER PRIMARY KEY, started REAL NOT NULL, ended REAL, run_s REAL DEFAULT 0,
  reels INTEGER DEFAULT 0, lost INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS catches (
  id INTEGER PRIMARY KEY, session_id INTEGER, t REAL NOT NULL, name TEXT, weight REAL,
  rarity TEXT, mutation TEXT, spot TEXT, raw TEXT, rod TEXT, reel_s REAL, track REAL
);
CREATE TABLE IF NOT EXISTS recoveries (
  id INTEGER PRIMARY KEY, session_id INTEGER, t REAL NOT NULL, what TEXT
);
CREATE INDEX IF NOT EXISTS ix_catches_session ON catches(session_id, t);
"""


class Store:
    def __init__(self, path: Path | None = None):
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(str(path or db_path()), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.commit()
        self.session_id: int | None = None

    def _x(self, sql: str, args=()):
        with self._lock:
            cur = self.conn.execute(sql, args)
            self.conn.commit()
            return cur

    def _q(self, sql: str, args=()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self.conn.execute(sql, args).fetchall()]

    # sessions -------------------------------------------------------------
    def new_session(self) -> int:
        if self.session_id is not None:
            self._x("UPDATE sessions SET ended=? WHERE id=?", (time.time(), self.session_id))
        self.session_id = self._x("INSERT INTO sessions(started) VALUES (?)",
                                  (time.time(),)).lastrowid
        return self.session_id

    def ensure_session(self) -> int:
        if self.session_id is None:
            rows = self._q("SELECT id FROM sessions WHERE ended IS NULL ORDER BY id DESC LIMIT 1")
            self.session_id = rows[0]["id"] if rows else self.new_session()
        return self.session_id

    def add_run_time(self, seconds: float) -> None:
        self._x("UPDATE sessions SET run_s = run_s + ? WHERE id=?",
                (seconds, self.ensure_session()))

    def bump(self, field: str) -> None:
        assert field in ("reels", "lost")
        self._x(f"UPDATE sessions SET {field} = {field} + 1 WHERE id=?", (self.ensure_session(),))

    def session(self, sid: int | None = None) -> dict | None:
        rows = self._q("SELECT * FROM sessions WHERE id=?", (sid or self.ensure_session(),))
        return rows[0] if rows else None

    def previous_session(self) -> dict | None:
        rows = self._q("SELECT * FROM sessions WHERE id < ? ORDER BY id DESC LIMIT 1",
                       (self.ensure_session(),))
        return rows[0] if rows else None

    # catches --------------------------------------------------------------
    def add_catch(self, **kw) -> int:
        kw.setdefault("t", time.time())
        kw["session_id"] = self.ensure_session()
        cols = ",".join(kw)
        return self._x(f"INSERT INTO catches({cols}) VALUES ({','.join('?' * len(kw))})",
                       tuple(kw.values())).lastrowid

    def catches(self, limit: int = 100, sid: int | None = None) -> list[dict]:
        return self._q("SELECT * FROM catches WHERE session_id=? ORDER BY t DESC LIMIT ?",
                       (sid or self.ensure_session(), limit))

    def catch_count(self, sid: int | None = None) -> int:
        return self._q("SELECT COUNT(*) n FROM catches WHERE session_id=?",
                       (sid or self.ensure_session(),))[0]["n"]

    def count_rarity(self, rarity: str) -> int:
        return self._q("SELECT COUNT(*) n FROM catches WHERE session_id=? AND rarity=?",
                       (self.ensure_session(), rarity))[0]["n"]

    def buckets(self, bucket_min: int = 10, window_h: float = 2) -> list[int]:
        now = time.time()
        n = int(window_h * 60 / bucket_min)
        start = now - n * bucket_min * 60
        rows = self._q("SELECT t FROM catches WHERE session_id=? AND t>=?",
                       (self.ensure_session(), start))
        out = [0] * n
        for r in rows:
            i = min(n - 1, int((r["t"] - start) // (bucket_min * 60)))
            out[i] += 1
        return out

    # recoveries -----------------------------------------------------------
    def add_recovery(self, what: str) -> None:
        self._x("INSERT INTO recoveries(session_id,t,what) VALUES (?,?,?)",
                (self.ensure_session(), time.time(), what))

    def recoveries(self, limit: int = 10) -> list[dict]:
        return self._q("SELECT * FROM recoveries ORDER BY t DESC LIMIT ?", (limit,))
