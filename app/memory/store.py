"""SQLite-backed memory: people, face templates, conversations, runtime settings.

SQLite is a free, file-based database that needs no server, survives power loss in WAL
mode and is easy to inspect or back up on a Pi. Only face *embeddings* (128 floats) are
stored, never face photos or audio.
"""
from __future__ import annotations

import os
import sqlite3
import threading
import time
from typing import Iterable

import numpy as np

from app.config import Settings

AGE_GROUPS = ("unknown", "child", "adult", "senior")

SCHEMA = """
CREATE TABLE IF NOT EXISTS people(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL,
  language TEXT NOT NULL DEFAULT 'en',
  summary TEXT NOT NULL DEFAULT '',
  age_group TEXT NOT NULL DEFAULT 'unknown',
  created_at REAL NOT NULL,
  last_seen REAL,
  last_greeted REAL
);
CREATE TABLE IF NOT EXISTS faces(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  person_id INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
  embedding BLOB NOT NULL,
  created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_faces_person ON faces(person_id);
CREATE TABLE IF NOT EXISTS interactions(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  person_id INTEGER REFERENCES people(id) ON DELETE CASCADE,
  ts REAL NOT NULL,
  lang TEXT,
  user_text TEXT,
  robot_text TEXT,
  backend TEXT,
  latency_ms INTEGER,
  visual INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_inter_person ON interactions(person_id, id);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS devices(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL,
  driver TEXT NOT NULL,
  kind TEXT NOT NULL,
  room TEXT NOT NULL DEFAULT '',
  address TEXT NOT NULL DEFAULT '',
  extra TEXT NOT NULL DEFAULT '{}',
  enabled INTEGER NOT NULL DEFAULT 1,
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS routines(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL,
  enabled INTEGER NOT NULL DEFAULT 1,
  triggers TEXT NOT NULL DEFAULT '[]',
  actions TEXT NOT NULL DEFAULT '[]',
  only_when TEXT NOT NULL DEFAULT 'any',
  last_fired TEXT NOT NULL DEFAULT '',
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS routine_runs(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  routine_id INTEGER REFERENCES routines(id) ON DELETE CASCADE,
  ts REAL NOT NULL,
  trigger TEXT NOT NULL DEFAULT '',
  ok INTEGER NOT NULL DEFAULT 1,
  detail TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_runs_routine ON routine_runs(routine_id, id);
CREATE TABLE IF NOT EXISTS device_states(
  device_id INTEGER PRIMARY KEY REFERENCES devices(id) ON DELETE CASCADE,
  on_state INTEGER,
  bri INTEGER,
  ts REAL NOT NULL,
  source TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS device_events(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts REAL NOT NULL,
  device_id INTEGER REFERENCES devices(id) ON DELETE CASCADE,
  source TEXT NOT NULL DEFAULT '',
  on_state INTEGER,
  bri INTEGER,
  detail TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_events_device ON device_events(device_id, id);
CREATE TABLE IF NOT EXISTS safety_events(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts REAL NOT NULL,
  kind TEXT NOT NULL,
  confidence REAL NOT NULL DEFAULT 0,
  detail TEXT NOT NULL DEFAULT ''
);
"""


def dir_size(path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


class MemoryStore:
    def __init__(self, s: Settings):
        self.s = s
        s.data_dir.mkdir(parents=True, exist_ok=True)
        s.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(str(s.db_path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA foreign_keys=ON")
        self._db.executescript(SCHEMA)
        self._migrate()
        self._db.commit()
        self.gallery_version = 0  # bumped whenever face templates change
        self._listeners: list = []

    # -- change notifications (the person cache listens) -------------------------
    def add_listener(self, fn) -> None:
        self._listeners.append(fn)

    def _emit(self, event: str, pid: int | None = None) -> None:
        for fn in self._listeners:
            try:
                fn(event, pid)
            except Exception:  # a broken listener must never break a database write
                pass

    def _migrate(self) -> None:
        """Idempotent upgrades for databases created by older versions."""
        cols = {r[1] for r in self._db.execute("PRAGMA table_info(people)").fetchall()}
        if "age_group" not in cols:
            self._db.execute("ALTER TABLE people ADD COLUMN age_group TEXT NOT NULL DEFAULT 'unknown'")

    # -- helpers ----------------------------------------------------------------
    def _run(self, sql: str, args: Iterable = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self._db.execute(sql, tuple(args))
            self._db.commit()
            return cur

    def _all(self, sql: str, args: Iterable = ()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._db.execute(sql, tuple(args)).fetchall()]

    def _one(self, sql: str, args: Iterable = ()) -> dict | None:
        rows = self._all(sql, args)
        return rows[0] if rows else None

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # -- people -----------------------------------------------------------------
    def add_person(self, name: str, language: str = "en") -> int:
        cur = self._run("INSERT INTO people(name, language, created_at) VALUES(?,?,?)", (name.strip(), language, time.time()))
        return int(cur.lastrowid)

    def get_person(self, pid: int) -> dict | None:
        return self._one("SELECT * FROM people WHERE id=?", (pid,))

    def count_people(self) -> int:
        return self._one("SELECT COUNT(*) AS n FROM people")["n"]

    def find_person_by_name(self, name: str) -> dict | None:
        return self._one("SELECT * FROM people WHERE name=? COLLATE NOCASE", (name.strip(),))

    def list_people(self) -> list[dict]:
        return self._all(
            """SELECT p.*,
                      (SELECT COUNT(*) FROM faces f WHERE f.person_id=p.id) AS face_count,
                      (SELECT MAX(created_at) FROM faces f WHERE f.person_id=p.id) AS face_updated,
                      (SELECT COUNT(*) FROM interactions i WHERE i.person_id=p.id) AS interaction_count
               FROM people p ORDER BY p.name COLLATE NOCASE"""
        )

    def rename_person(self, pid: int, name: str) -> bool:
        ok = self._run("UPDATE people SET name=? WHERE id=?", (name.strip(), pid)).rowcount > 0
        self._emit("person", pid)
        return ok

    def set_language(self, pid: int, lang: str) -> None:
        self._run("UPDATE people SET language=? WHERE id=?", (lang, pid))
        self._emit("person", pid)

    def set_summary(self, pid: int, summary: str) -> None:
        self._run("UPDATE people SET summary=? WHERE id=?", (summary, pid))
        self._emit("person", pid)

    def set_age_group(self, pid: int, group: str) -> None:
        group = (group or "").strip().lower()
        if group not in AGE_GROUPS:
            raise ValueError(f"age_group must be one of {list(AGE_GROUPS)}")
        self._run("UPDATE people SET age_group=? WHERE id=?", (group, pid))
        self._emit("person", pid)

    def touch_seen(self, pid: int) -> None:
        self._run("UPDATE people SET last_seen=? WHERE id=?", (time.time(), pid))

    def mark_greeted(self, pid: int) -> None:
        self._run("UPDATE people SET last_greeted=?, last_seen=? WHERE id=?", (time.time(), time.time(), pid))

    def delete_person(self, pid: int) -> bool:
        ok = self._run("DELETE FROM people WHERE id=?", (pid,)).rowcount > 0  # cascades to faces + interactions
        self.gallery_version += 1
        self._emit("delete", pid)
        return ok

    def delete_all_people(self) -> int:
        n = self._run("DELETE FROM people").rowcount
        self._run("DELETE FROM interactions")
        self.gallery_version += 1
        self._emit("delete", None)
        return n

    # -- faces ------------------------------------------------------------------
    def add_face(self, pid: int, emb: np.ndarray) -> None:
        self._run(
            "INSERT INTO faces(person_id, embedding, created_at) VALUES(?,?,?)",
            (pid, np.asarray(emb, dtype=np.float32).tobytes(), time.time()),
        )
        self.gallery_version += 1
        self._emit("faces", pid)

    def gallery(self) -> list[tuple[int, np.ndarray]]:
        rows = self._all("SELECT person_id, embedding FROM faces")
        return [(r["person_id"], np.frombuffer(r["embedding"], dtype=np.float32).copy()) for r in rows]

    def faces_for(self, pid: int) -> list[np.ndarray]:
        rows = self._all("SELECT embedding FROM faces WHERE person_id=? ORDER BY id", (pid,))
        return [np.frombuffer(r["embedding"], dtype=np.float32).copy() for r in rows]

    def recent_people(self, n: int) -> list[dict]:
        return self._all("SELECT id, name FROM people ORDER BY COALESCE(last_seen, created_at) DESC LIMIT ?", (n,))

    def face_count(self, pid: int) -> int:
        return self._one("SELECT COUNT(*) AS n FROM faces WHERE person_id=?", (pid,))["n"]

    def newest_face_ts(self, pid: int) -> float | None:
        r = self._one("SELECT MAX(created_at) AS t FROM faces WHERE person_id=?", (pid,))
        return r["t"] if r else None

    def delete_faces(self, pid: int) -> int:
        """Drop every stored face for a person (their name and conversations stay)."""
        n = self._run("DELETE FROM faces WHERE person_id=?", (pid,)).rowcount
        if n:
            self.gallery_version += 1
            self._emit("faces", pid)
        return n

    def prune_faces(self, pid: int, keep: int) -> int:
        """Overwrite policy: keep only the `keep` newest templates for a person."""
        n = self._run(
            "DELETE FROM faces WHERE person_id=? AND id NOT IN "
            "(SELECT id FROM faces WHERE person_id=? ORDER BY created_at DESC, id DESC LIMIT ?)",
            (pid, pid, keep),
        ).rowcount
        if n:
            self.gallery_version += 1
            self._emit("faces", pid)
        return n

    def purge_old_faces(self, max_age_days: int) -> int:
        if max_age_days <= 0:
            return 0
        n = self._run("DELETE FROM faces WHERE created_at < ?", (time.time() - max_age_days * 86400,)).rowcount
        if n:
            self.gallery_version += 1
            self._emit("faces", None)
        return n

    # -- interactions -----------------------------------------------------------
    def add_interaction(self, person_id, lang, user_text, robot_text, backend, latency_ms, visual=False) -> None:
        self._run(
            "INSERT INTO interactions(person_id, ts, lang, user_text, robot_text, backend, latency_ms, visual) "
            "VALUES(?,?,?,?,?,?,?,?)",
            (person_id, time.time(), lang, user_text, robot_text, backend, int(latency_ms), int(bool(visual))),
        )
        self._emit("interaction", person_id)

    def list_interactions(self, limit: int = 100, person_id: int | None = None) -> list[dict]:
        where, args = ("WHERE i.person_id=?", [person_id]) if person_id is not None else ("", [])
        return self._all(
            f"SELECT i.*, p.name AS person_name FROM interactions i LEFT JOIN people p ON p.id=i.person_id "
            f"{where} ORDER BY i.id DESC LIMIT ?",
            args + [limit],
        )

    def count_interactions(self, person_id: int | None = None) -> int:
        if person_id is None:
            return self._one("SELECT COUNT(*) AS n FROM interactions")["n"]
        return self._one("SELECT COUNT(*) AS n FROM interactions WHERE person_id=?", (person_id,))["n"]

    def recent_interactions(self, person_id: int, n: int) -> list[dict]:
        """The newest `n` rows for a person, oldest first (used to resume a conversation)."""
        return self._all(
            "SELECT * FROM (SELECT * FROM interactions WHERE person_id=? ORDER BY id DESC LIMIT ?) ORDER BY id ASC",
            (person_id, n),
        )

    def people_over(self, n: int) -> list[int]:
        """People with at least `n` stored rows (time for a fresh summary)."""
        return [r["person_id"] for r in self._all(
            "SELECT person_id FROM interactions WHERE person_id IS NOT NULL GROUP BY person_id HAVING COUNT(*) >= ?", (n,))]

    def older_interactions(self, person_id: int, keep_recent: int) -> list[dict]:
        """Everything except the newest `keep_recent` rows, oldest first."""
        return self._all(
            "SELECT * FROM interactions WHERE person_id=? AND id NOT IN "
            "(SELECT id FROM interactions WHERE person_id=? ORDER BY id DESC LIMIT ?) ORDER BY id ASC",
            (person_id, person_id, keep_recent),
        )

    def delete_interactions(self, ids: list[int]) -> None:
        if ids:
            with self._lock:
                self._db.executemany("DELETE FROM interactions WHERE id=?", [(i,) for i in ids])
                self._db.commit()
            self._emit("interaction", None)

    def clear_interactions(self, person_id: int | None = None) -> int:
        if person_id is None:
            n = self._run("DELETE FROM interactions").rowcount
        else:
            n = self._run("DELETE FROM interactions WHERE person_id=?", (person_id,)).rowcount
        self._emit("interaction", person_id)
        return n

    def prune_oldest_interactions(self, n: int) -> int:
        removed = self._run("DELETE FROM interactions WHERE id IN (SELECT id FROM interactions ORDER BY id ASC LIMIT ?)", (n,)).rowcount
        self._emit("interaction", None)
        return removed

    def people_with_interactions(self) -> list[int]:
        return [r["person_id"] for r in self._all("SELECT DISTINCT person_id FROM interactions WHERE person_id IS NOT NULL")]

    # -- smart-home devices -----------------------------------------------------
    def add_device(self, name: str, driver: str, kind: str, room: str = "",
                   address: str = "", extra: str = "{}") -> int:
        cur = self._run(
            "INSERT INTO devices(name, driver, kind, room, address, extra, created_at) VALUES(?,?,?,?,?,?,?)",
            (name.strip(), driver, kind, room.strip(), address.strip(), extra, time.time()))
        return int(cur.lastrowid)

    def list_devices(self, enabled_only: bool = False) -> list[dict]:
        sql = "SELECT * FROM devices"
        if enabled_only:
            sql += " WHERE enabled=1"
        return self._all(sql + " ORDER BY room COLLATE NOCASE, name COLLATE NOCASE")

    def get_device(self, did: int) -> dict | None:
        return self._one("SELECT * FROM devices WHERE id=?", (did,))

    def find_device(self, driver: str, address: str) -> dict | None:
        return self._one("SELECT * FROM devices WHERE driver=? AND address=?", (driver, address))

    def update_device(self, did: int, name: str | None = None, room: str | None = None,
                      enabled: bool | None = None, extra: str | None = None) -> bool:
        sets, args = [], []
        if name is not None:
            sets.append("name=?")
            args.append(name.strip())
        if room is not None:
            sets.append("room=?")
            args.append(room.strip())
        if enabled is not None:
            sets.append("enabled=?")
            args.append(1 if enabled else 0)
        if extra is not None:
            sets.append("extra=?")
            args.append(extra)
        if not sets:
            return False
        return self._run(f"UPDATE devices SET {', '.join(sets)} WHERE id=?", (*args, did)).rowcount > 0

    def delete_device(self, did: int) -> bool:
        return self._run("DELETE FROM devices WHERE id=?", (did,)).rowcount > 0

    # -- routines ---------------------------------------------------------------
    def add_routine(self, name: str, triggers: str = "[]", actions: str = "[]", only_when: str = "any") -> int:
        cur = self._run(
            "INSERT INTO routines(name, triggers, actions, only_when, created_at) VALUES(?,?,?,?,?)",
            (name.strip(), triggers, actions, only_when, time.time()))
        return int(cur.lastrowid)

    def list_routines(self) -> list[dict]:
        return self._all("SELECT * FROM routines ORDER BY name COLLATE NOCASE")

    def get_routine(self, rid: int) -> dict | None:
        return self._one("SELECT * FROM routines WHERE id=?", (rid,))

    def update_routine(self, rid: int, **fields) -> bool:
        allowed = {"name", "enabled", "triggers", "actions", "only_when", "last_fired"}
        sets, args = [], []
        for k, v in fields.items():
            if k in allowed and v is not None:
                sets.append(f"{k}=?")
                args.append(v)
        if not sets:
            return False
        return self._run(f"UPDATE routines SET {', '.join(sets)} WHERE id=?", (*args, rid)).rowcount > 0

    def delete_routine(self, rid: int) -> bool:
        self._run("DELETE FROM routine_runs WHERE routine_id=?", (rid,))
        return self._run("DELETE FROM routines WHERE id=?", (rid,)).rowcount > 0

    def record_run(self, routine_id: int, trigger: str, ok: bool, detail: str = "") -> None:
        self._run("INSERT INTO routine_runs(routine_id, ts, trigger, ok, detail) VALUES(?,?,?,?,?)",
                  (routine_id, time.time(), trigger, int(ok), detail[:500]))

    def list_runs(self, limit: int = 50, routine_id: int | None = None) -> list[dict]:
        if routine_id is None:
            return self._all(
                "SELECT r.*, p.name AS routine_name FROM routine_runs r "
                "LEFT JOIN routines p ON p.id=r.routine_id ORDER BY r.id DESC LIMIT ?", (limit,))
        return self._all("SELECT * FROM routine_runs WHERE routine_id=? ORDER BY id DESC LIMIT ?", (routine_id, limit))

    # -- device states / history ----------------------------------------------
    def set_device_state(self, did: int, on, bri, source: str) -> bool:
        """Upsert last-known state. Returns True when on/off flipped (a real transition)."""
        prev = self._one("SELECT on_state FROM device_states WHERE device_id=?", (did,))
        self._run("INSERT INTO device_states(device_id, on_state, bri, ts, source) VALUES(?,?,?,?,?) "
                  "ON CONFLICT(device_id) DO UPDATE SET on_state=excluded.on_state, bri=excluded.bri, "
                  "ts=excluded.ts, source=excluded.source",
                  (did, None if on is None else int(bool(on)), bri, time.time(), source))
        return prev is not None and on is not None and prev["on_state"] is not None and bool(prev["on_state"]) != bool(on)

    def get_device_states(self) -> dict[int, dict]:
        return {r["device_id"]: {"on": r["on_state"], "bri": r["bri"], "ts": r["ts"], "source": r["source"]}
                for r in self._all("SELECT * FROM device_states")}

    def log_device_event(self, did: int, source: str, on, bri, detail: str = "") -> None:
        self._run("INSERT INTO device_events(ts, device_id, source, on_state, bri, detail) VALUES(?,?,?,?,?,?)",
                  (time.time(), did, source, None if on is None else int(bool(on)), bri, detail[:200]))

    def device_history(self, did: int, limit: int = 20) -> list[dict]:
        return self._all("SELECT * FROM device_events WHERE device_id=? ORDER BY id DESC LIMIT ?", (did, limit))

    def last_transition(self, did: int, want_on: bool) -> dict | None:
        return self._one("SELECT * FROM device_events WHERE device_id=? AND on_state=? ORDER BY id DESC LIMIT 1",
                         (did, int(want_on)))

    def prune_device_events(self, keep: int = 2000) -> int:
        return self._run("DELETE FROM device_events WHERE id NOT IN "
                         "(SELECT id FROM device_events ORDER BY id DESC LIMIT ?)", (keep,)).rowcount

    # -- safety events ------------------------------------------------------------
    def log_safety_event(self, kind: str, confidence: float, detail: str = "") -> None:
        self._run("INSERT INTO safety_events(ts, kind, confidence, detail) VALUES(?,?,?,?)",
                  (time.time(), kind, confidence, detail[:200]))

    def list_safety_events(self, limit: int = 50) -> list[dict]:
        return self._all("SELECT * FROM safety_events ORDER BY id DESC LIMIT ?", (limit,))

    def recent_safety_events(self, minutes: float) -> list[dict]:
        return self._all("SELECT * FROM safety_events WHERE ts > ? ORDER BY id DESC", (time.time() - minutes * 60,))

    # -- runtime settings -------------------------------------------------------
    def get_settings(self) -> dict[str, str]:
        return {r["key"]: r["value"] for r in self._all("SELECT key, value FROM settings")}

    def save_setting(self, key: str, value) -> None:
        self._run("INSERT INTO settings(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, str(value)))

    # -- disk usage / maintenance -----------------------------------------------
    def db_bytes(self) -> int:
        base = str(self.s.db_path)
        return sum(os.path.getsize(p) for p in (base, base + "-wal", base + "-shm") if os.path.exists(p))

    def usage(self) -> dict:
        data = dir_size(self.s.data_dir)
        limit = int(self.s.max_memory_gb * 1024**3)
        pct = 100.0 * data / limit if limit else 0.0
        status = "full" if pct >= 100 else "warning" if pct >= 80 else "ok"
        return {
            "db_bytes": self.db_bytes(), "data_bytes": data, "limit_bytes": limit,
            "percent": round(pct, 3), "status": status,
            "people": self._one("SELECT COUNT(*) AS n FROM people")["n"],
            "faces": self._one("SELECT COUNT(*) AS n FROM faces")["n"],
            "interactions": self.count_interactions(),
        }

    def vacuum(self) -> None:
        with self._lock:
            self._db.commit()
            self._db.execute("VACUUM")

    def backup_bytes(self) -> bytes:
        """A consistent snapshot of the database for Drive upload (works while running)."""
        import sqlite3 as _sqlite3
        import tempfile as _tempfile

        with self._lock:
            fd, path = _tempfile.mkstemp(prefix="sonku-backup-", suffix=".db")
            try:
                target = _sqlite3.connect(path)
                try:
                    self._db.backup(target)
                finally:
                    target.close()
                with open(path, "rb") as f:
                    return f.read()
            finally:
                os.close(fd)
                try:
                    os.unlink(path)
                except OSError:
                    pass
