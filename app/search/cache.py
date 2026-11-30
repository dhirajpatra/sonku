"""Shared key/value cache with TTL: Redis when reachable, in-process memory otherwise.

The robot must keep answering even if Redis was never installed or is down, so every
method degrades to a thread-safe in-memory dict with the same TTL semantics. Values are
JSON, so entries written by one process (or one boot, via Redis) are readable later.
"""
from __future__ import annotations

import json
import logging
import threading
import time

from app.config import Settings

log = logging.getLogger("sonku.kv")


class _MemoryStore:
    """Minimal Redis-shaped store: get/setex/delete/keys, with lazy expiry on read."""

    def __init__(self) -> None:
        self._d: dict[str, tuple[str, float | None]] = {}
        self._lock = threading.RLock()

    def get(self, key: str) -> str | None:
        with self._lock:
            hit = self._d.get(key)
            if hit is None:
                return None
            value, expires = hit
            if expires is not None and time.time() >= expires:
                self._d.pop(key, None)
                return None
            return value

    def setex(self, key: str, ttl: int, value: str) -> None:
        with self._lock:
            self._d[key] = (value, time.time() + max(1, ttl) if ttl > 0 else None)
            # never grow without bound: drop a tenth of the oldest-looking keys past 20k
            if len(self._d) > 20000:
                for k in list(self._d)[:2000]:
                    self._d.pop(k, None)

    def delete(self, *keys: str) -> int:
        with self._lock:
            n = 0
            for k in keys:
                if self._d.pop(k, None) is not None:
                    n += 1
            return n

    def scan_keys(self, prefix: str) -> list[str]:
        with self._lock:
            out = []
            for k, (_v, exp) in list(self._d.items()):
                if exp is not None and time.time() >= exp:
                    self._d.pop(k, None)
                    continue
                if k.startswith(prefix):
                    out.append(k)
            return out


class CacheBackend:
    """get_json/set_json/delete/prefix_scan over Redis, or memory when Redis is unavailable."""

    def __init__(self, s: Settings):
        self.s = s
        self.backend = "memory"
        self._redis = None
        self._mem = _MemoryStore()
        self.hits = 0
        self.misses = 0
        if s.redis_enabled:
            self._connect()

    def _connect(self) -> None:
        try:
            import redis  # type: ignore
        except ImportError:
            log.warning("redis package is not installed (pip install redis): using in-process cache")
            return
        try:
            client = redis.StrictRedis.from_url(self.s.redis_url, socket_connect_timeout=2, socket_timeout=2,
                                                decode_responses=True)
            client.ping()
        except Exception as exc:
            log.warning("Redis at %s is unreachable (%s): using in-process cache", self.s.redis_url, exc)
            return
        self._redis = client
        self.backend = "redis"
        log.info("cache backend: Redis at %s", self.s.redis_url)

    # -- public -----------------------------------------------------------------
    def get_json(self, key: str) -> dict | list | str | None:
        raw = None
        try:
            raw = self._redis.get(key) if self._redis is not None else self._mem.get(key)
        except Exception as exc:
            log.debug("cache read %s failed: %s", key, exc)
        if raw is None:
            self.misses += 1
            return None
        try:
            self.hits += 1
            return json.loads(raw)
        except (ValueError, TypeError):
            self.misses += 1
            return None

    def set_json(self, key: str, value: dict | list | str, ttl_sec: int) -> None:
        raw = json.dumps(value, ensure_ascii=False)
        try:
            if self._redis is not None:
                self._redis.setex(key, max(1, int(ttl_sec)), raw)
            else:
                self._mem.setex(key, max(1, int(ttl_sec)), raw)
        except Exception as exc:
            log.debug("cache write %s failed: %s", key, exc)

    def delete(self, *keys: str) -> None:
        try:
            if self._redis is not None:
                self._redis.delete(*keys)
            else:
                self._mem.delete(*keys)
        except Exception as exc:
            log.debug("cache delete failed: %s", exc)

    def scan_prefix(self, prefix: str, limit: int = 2000) -> list[str]:
        """Keys starting with `prefix` (used to rebuild the semantic index after a restart)."""
        try:
            if self._redis is not None:
                out: list[str] = []
                for k in self._redis.scan_iter(match=prefix + "*", count=200):
                    out.append(k)
                    if len(out) >= limit:
                        break
                return out
            return self._mem.scan_keys(prefix)[:limit]
        except Exception as exc:
            log.debug("cache scan failed: %s", exc)
            return []

    def status(self) -> dict:
        return {"backend": self.backend, "url": self.s.redis_url if self.backend == "redis" else "memory",
                "hits": self.hits, "misses": self.misses}
