"""Tavily web search + page extraction, cached in Redis for 24 hours.

Two caches, both with SEARCH_CACHE_TTL_SEC (default 86400s = 24h):
- query cache  `sonku:search:q:<hash>`   : one question -> Tavily's answer + result list
- link cache   `sonku:search:page:<hash>`: one URL -> page content, so the same link is
  never searched or fetched twice within a day, even when asked about differently.

Failures raise TavilyError; the caller (orchestrator) then simply answers from the LLM's
own knowledge instead of failing the turn.
"""
from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from urllib.parse import urlsplit, urlunsplit

import requests

from app.config import Settings
from app.search.cache import CacheBackend

log = logging.getLogger("sonku.search")

SEARCH_URL = "https://api.tavily.com/search"
EXTRACT_URL = "https://api.tavily.com/extract"
Q_PREFIX = "sonku:search:q:"
PAGE_PREFIX = "sonku:search:page:"


class TavilyError(RuntimeError):
    pass


def _norm_query(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _norm_url(url: str) -> str:
    """Canonical form for cache keys: lower host, no fragment, no trailing slash."""
    try:
        parts = urlsplit(url.strip())
        netloc = parts.netloc.lower()
        path = parts.path.rstrip("/") or "/"
        return urlunsplit((parts.scheme.lower(), netloc, path, parts.query, ""))
    except ValueError:
        return url.strip()


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


@dataclass
class SearchResult:
    query: str
    results: list[dict] = field(default_factory=list)  # [{url, title, content, score}]
    extracted: dict[str, str] = field(default_factory=dict)  # url -> full page text
    from_cache: bool = False

    def context(self, max_chars: int = 2500) -> str:
        """Search evidence formatted for the LLM prompt (snippets + any extracted pages)."""
        parts: list[str] = []
        for r in self.results[:5]:
            title, url = r.get("title", ""), r.get("url", "")
            body = (self.extracted.get(url) or r.get("content", "") or "").strip()
            if not body and not title:
                continue
            parts.append(f"- {title} ({url}): {body[:600]}")
        text = "\n".join(parts)
        return text[:max_chars]


class TavilyClient:
    """Raw Tavily HTTP calls (no tavily-python dependency needed)."""

    def __init__(self, s: Settings):
        self.s = s
        self.http = requests.Session()

    def _key(self) -> str:
        if not self.s.tavily_api_key or self.s.tavily_api_key.startswith("your_"):
            raise TavilyError("TAVILY_API_KEY is not set")
        return self.s.tavily_api_key

    def search(self, query: str) -> dict:
        payload = {
            "api_key": self._key(),
            "query": query,
            "search_depth": self.s.tavily_search_depth,
            "max_results": max(1, min(int(self.s.tavily_max_results), 10)),
            "include_answer": False,
        }
        try:
            r = self.http.post(SEARCH_URL, json=payload, timeout=(6, self.s.tavily_timeout))
        except requests.RequestException as exc:
            raise TavilyError(f"{type(exc).__name__}: {exc}") from exc
        if r.status_code != 200:
            raise TavilyError(f"HTTP {r.status_code}: {r.text[:200]}")
        try:
            return r.json()
        except ValueError as exc:
            raise TavilyError(f"bad JSON: {exc}") from exc

    def extract(self, urls: list[str]) -> dict:
        payload = {"api_key": self._key(), "urls": urls, "extract_depth": "basic"}
        try:
            r = self.http.post(EXTRACT_URL, json=payload, timeout=(6, self.s.tavily_timeout))
        except requests.RequestException as exc:
            raise TavilyError(f"{type(exc).__name__}: {exc}") from exc
        if r.status_code != 200:
            raise TavilyError(f"HTTP {r.status_code}: {r.text[:200]}")
        try:
            return r.json()
        except ValueError as exc:
            raise TavilyError(f"bad JSON: {exc}") from exc


class InternetSearch:
    """Cached search: orchestrator calls `search()` and gets evidence for the prompt."""

    def __init__(self, s: Settings, kv: CacheBackend):
        self.s = s
        self.kv = kv
        self.tavily = TavilyClient(s)
        self.searches = 0
        self.query_hits = 0
        self.page_hits = 0
        self.last: dict = {}

    @property
    def ttl(self) -> int:
        return max(60, int(self.s.search_cache_ttl_sec))

    def search(self, query: str) -> SearchResult:
        """Search the web for `query`, using the 24h caches. Raises TavilyError on failure."""
        key = Q_PREFIX + _hash(_norm_query(query))
        data = self.kv.get_json(key)
        from_cache = data is not None
        if data is None:
            data = self.tavily.search(query)
            self.kv.set_json(key, data, self.ttl)
            self._remember_snippets(data)
        else:
            self.query_hits += 1
        self.searches += 1
        results = [
            {"url": r.get("url", ""), "title": r.get("title", ""),
             "content": r.get("content", ""), "score": r.get("score", 0)}
            for r in (data.get("results") or []) if r.get("url")
        ]
        extracted = self._extract_top([r["url"] for r in results])
        self.last = {"query": query, "results": len(results), "from_cache": from_cache,
                     "extracted": len(extracted)}
        log.info("web search %s (%d results, %d pages read)", "cache hit" if from_cache else "live", len(results),
                 len(extracted))
        return SearchResult(query=query, results=results, extracted=extracted, from_cache=from_cache)

    def _remember_snippets(self, data: dict) -> None:
        """Seed the link cache with search snippets (full extracts upgrade these later)."""
        for r in data.get("results") or []:
            url = r.get("url")
            if not url:
                continue
            key = PAGE_PREFIX + _hash(_norm_url(url))
            if self.kv.get_json(key) is None:
                self.kv.set_json(key, {"url": url, "title": r.get("title", ""),
                                       "content": r.get("content", ""), "extracted": False}, self.ttl)

    def _extract_top(self, urls: list[str]) -> dict[str, str]:
        """Full text of the first TAVILY_EXTRACT_TOP URLs, each cached per link for 24h."""
        want = [u for u in urls[:max(0, int(self.s.tavily_extract_top))] if u]
        out: dict[str, str] = {}
        missing: list[str] = []
        for url in want:
            hit = self.kv.get_json(PAGE_PREFIX + _hash(_norm_url(url)))
            if isinstance(hit, dict) and hit.get("extracted") and hit.get("content"):
                self.page_hits += 1
                out[url] = hit["content"]
            else:
                missing.append(url)
        if missing:
            try:
                data = self.tavily.extract(missing)
            except TavilyError as exc:
                log.warning("page extract failed (%s): answering from snippets", exc)
                return out
            for item in data.get("results") or []:
                url, text = item.get("url", ""), (item.get("raw_content") or "").strip()
                if not url or not text:
                    continue
                out[url] = text[:4000]
                self.kv.set_json(PAGE_PREFIX + _hash(_norm_url(url)),
                                 {"url": url, "title": "", "content": out[url], "extracted": True}, self.ttl)
        return out

    def status(self) -> dict:
        return {
            "enabled": self.s.search_enabled,
            "key_set": bool(self.s.tavily_api_key) and not self.s.tavily_api_key.startswith("your_"),
            "depth": self.s.tavily_search_depth,
            "cache_ttl_sec": self.ttl,
            "searches": self.searches,
            "query_cache_hits": self.query_hits,
            "page_cache_hits": self.page_hits,
            "last": self.last,
            "kv": self.kv.status(),
        }
