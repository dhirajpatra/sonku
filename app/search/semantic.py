"""Semantic response cache: paraphrased repeats are answered without calling the LLM.

"what's the weather today?" asked after "what is the weather today?" should not cost a
second search + LLM call. Each cached question is stored as an embedding; a new question
is answered from cache when its cosine similarity to a cached question clears
SEMANTIC_CACHE_THRESHOLD.

Why ANN (Approximate Nearest Neighbor) instead of exact KNN in production:

- KNN (exact): compare the new query against *every* cached query. Accurate, but
  O(n*d) per lookup, so it gets slower with every conversation remembered.
- ANN (approximate): an index such as HNSW (Hierarchical Navigable Small World) keeps a
  layered graph over the vectors and walks it to the likely nearest neighbors in
  roughly O(log n). A hair less accurate, but lookup time stays flat as the cache grows.

This is what almost all modern semantic-caching systems do, so this module uses an HNSW
index (via faiss, when installed) and only falls back to the exact numpy scan on small
caches / machines without faiss. Both paths share one API and one similarity threshold.

Embeddings are deterministic hashed word + character-trigram features: no model download,
no network, microseconds on a Pi. Entries are mirrored to the shared KV cache (Redis)
with SEMANTIC_CACHE_TTL_SEC so they survive a restart; the ANN graph is rebuilt from
those entries on warm().
"""
from __future__ import annotations

import hashlib
import logging
import re
import threading
import time

import numpy as np

from app.config import Settings
from app.search.cache import CacheBackend

log = logging.getLogger("sonku.semantic")

DIM = 256
PREFIX = "sonku:sem:"
MIN_QUERY_CHARS = 8

_STOP = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "am", "be", "been", "do", "does", "did",
    "to", "of", "in", "on", "at", "for", "and", "or", "but", "so", "please", "me", "my",
    "you", "your", "it", "its", "that", "this", "what", "which", "who", "whom", "how",
    "there", "here", "with", "from", "about", "can", "could", "would", "will", "just",
})
_CONTRACTIONS = {"what's": "what is", "it's": "it is", "that's": "that is", "there's": "there is",
                 "don't": "do not", "doesn't": "does not", "can't": "can not", "i'm": "i am"}
_PUNCT = re.compile(r"[^a-z0-9 ]")


def normalize(text: str) -> str:
    text = text.strip().lower()
    for short, full in _CONTRACTIONS.items():
        text = text.replace(short, full)
    return re.sub(r"\s+", " ", _PUNCT.sub(" ", text)).strip()


def _signed_bucket(token: str, dim: int = DIM) -> tuple[int, float]:
    h = hashlib.sha256(token.encode("utf-8")).digest()
    idx = int.from_bytes(h[:4], "little") % dim
    sign = 1.0 if h[4] & 1 else -1.0
    return idx, sign


def embed(text: str, dim: int = DIM) -> np.ndarray:
    """Deterministic L2-normalised embedding: hashed content words + char trigrams."""
    norm = normalize(text)
    vec = np.zeros(dim, dtype=np.float32)
    words = [w for w in norm.split() if w and w not in _STOP]
    feats = [f"w:{w}" for w in words]
    nospace = norm.replace(" ", "")
    feats += [f"c:{nospace[i:i + 3]}" for i in range(max(0, len(nospace) - 2))]
    if not feats:  # only stopwords: fall back to the raw words so nothing embeds to zero
        feats = [f"w:{w}" for w in norm.split() if w] or ["w:?"]
    for tok in feats:
        idx, sign = _signed_bucket(tok, dim)
        vec[idx] += sign
    n = float(np.linalg.norm(vec))
    return vec / n if n > 0 else vec


def _faiss_hnsw(dim: int):
    """HNSW index with inner-product (= cosine on normalised vectors), or None."""
    try:
        import faiss  # type: ignore
    except ImportError:
        return None
    try:
        index = faiss.IndexHNSWFlat(dim, 16, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 40
        index.hnsw.efSearch = 32
        return index
    except Exception as exc:
        log.warning("faiss HNSW unavailable (%s): using exact scan", exc)
        return None


class SemanticCache:
    def __init__(self, s: Settings, kv: CacheBackend):
        self.s = s
        self.kv = kv
        self._lock = threading.RLock()
        self._entries: dict[str, dict] = {}  # id -> {query, response, lang, ts}
        self._order: list[str] = []  # faiss row i == entry _order[i]
        self._matrix: np.ndarray = np.zeros((0, DIM), dtype=np.float32)  # exact-scan rows
        self._index = _faiss_hnsw(DIM)
        self.backend = "hnsw" if self._index is not None else "exact"
        self.hits = 0
        self.misses = 0
        log.info("semantic cache: %s backend (faiss HNSW ANN)", self.backend)

    # -- properties ---------------------------------------------------------------
    @property
    def enabled(self) -> bool:
        return bool(self.s.semantic_enabled)

    @property
    def threshold(self) -> float:
        return float(self.s.semantic_threshold)

    @property
    def ttl(self) -> int:
        return max(60, int(self.s.semantic_ttl_sec))

    @property
    def capacity(self) -> int:
        return max(10, int(self.s.semantic_max_entries))

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    # -- index maintenance ----------------------------------------------------------
    def _add_row(self, vec: np.ndarray) -> None:
        if self._index is not None:
            self._index.add(vec.reshape(1, -1).astype(np.float32))
        self._matrix = np.vstack([self._matrix, vec.reshape(1, -1)]) if len(self._matrix) else vec.reshape(1, -1)

    def _rebuild(self) -> None:
        """Rebuild the ANN graph from the surviving entries (HNSW has no delete)."""
        vecs = [embed(e["query"]) for eid in self._order for e in [self._entries[eid]]]
        self._index = _faiss_hnsw(DIM)
        self._matrix = np.zeros((0, DIM), dtype=np.float32)
        for v in vecs:
            self._add_row(v)

    def _evict_overflow(self) -> None:
        while len(self._order) > self.capacity:
            oldest = min(self._order, key=lambda eid: self._entries[eid]["ts"])
            self._order.remove(oldest)
            self._entries.pop(oldest, None)
            self.kv.delete(PREFIX + oldest)
        if self._index is not None or len(self._matrix) != len(self._order):
            self._rebuild()

    # -- public ---------------------------------------------------------------------
    def get(self, query: str) -> tuple[str, float, str] | None:
        """(response, similarity, matched_query) when a close-enough paraphrase is cached."""
        if not self.enabled or len(normalize(query)) < MIN_QUERY_CHARS:
            return None
        with self._lock:
            if not self._order:
                self.misses += 1
                return None
            q = embed(query).astype(np.float32)
            if self._index is not None and self._index.ntotal == len(self._order):
                d, idx = self._index.search(q.reshape(1, -1), 1)
                best, score = self._order[int(idx[0][0])], float(d[0][0])
            else:  # exact KNN scan: fine for a small cache, slower as it grows
                scores = self._matrix @ q
                j = int(np.argmax(scores))
                best, score = self._order[j], float(scores[j])
            if score < self.threshold:
                self.misses += 1
                return None
            self.hits += 1
            entry = self._entries[best]
            log.info("semantic cache hit (%.2f): %r ~= %r", score, query, entry["query"])
            return entry["response"], score, entry["query"]

    def put(self, query: str, response: str, lang: str = "en") -> None:
        if not self.enabled or not query or not response or len(normalize(query)) < MIN_QUERY_CHARS:
            return
        eid = hashlib.sha256(normalize(query).encode()).hexdigest()[:16]
        now = time.time()
        with self._lock:
            if eid in self._entries:  # same question again: refresh text + timestamp in place
                self._entries[eid].update({"response": response, "lang": lang, "ts": now})
            else:
                self._entries[eid] = {"query": query.strip(), "response": response, "lang": lang, "ts": now}
                self._order.append(eid)
                self._add_row(embed(query))
                self._evict_overflow()
        self.kv.set_json(PREFIX + eid, self._entries[eid], self.ttl)

    def warm(self) -> int:
        """Rebuild the index from Redis entries that survived the restart."""
        n = 0
        with self._lock:
            for key in self.kv.scan_prefix(PREFIX, self.capacity):
                data = self.kv.get_json(key)
                if not isinstance(data, dict) or not data.get("query") or not data.get("response"):
                    continue
                eid = key[len(PREFIX):]
                if eid in self._entries:
                    continue
                self._entries[eid] = {"query": data["query"], "response": data["response"],
                                      "lang": data.get("lang", "en"), "ts": float(data.get("ts", 0))}
                self._order.append(eid)
                n += 1
            if n:
                self._rebuild()
        if n:
            log.info("semantic cache warmed with %d entries from Redis", n)
        return n

    def stats(self) -> dict:
        with self._lock:
            return {"enabled": self.enabled, "backend": self.backend, "size": len(self._entries),
                    "capacity": self.capacity, "threshold": self.threshold, "ttl_sec": self.ttl,
                    "hits": self.hits, "misses": self.misses}
