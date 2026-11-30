"""Tavily web search (24h query + per-link cache), the spoken "searching" cue,
and the ANN semantic response cache."""
import time

import numpy as np
import pytest

from app.search.cache import CacheBackend
from app.search.semantic import SemanticCache, embed
from app.search.tavily_client import EXTRACT_URL, SEARCH_URL, SearchResult, TavilyError
from tests.test_orchestrator import stub_llm


class FakeResp:
    def __init__(self, data, status=200):
        self._d, self.status_code, self.text = data, status, "err"

    def json(self):
        return self._d


def mock_tavily(rt, url="https://example.com/delhi-weather"):
    """Route Tavily HTTP calls to canned data. Returns a dict counting live calls."""
    counts = {"search": 0, "extract": 0}

    def post(req_url, json=None, timeout=None):
        if req_url == SEARCH_URL:
            counts["search"] += 1
            return FakeResp({"results": [
                {"url": url, "title": "Delhi weather", "content": "Sunny, 28C in Delhi.", "score": 0.9}]})
        if req_url == EXTRACT_URL:
            counts["extract"] += 1
            return FakeResp({"results": [{"url": u, "raw_content": f"FULL PAGE TEXT for {u}"}
                                         for u in (json or {}).get("urls", [])]})
        raise AssertionError(f"unexpected URL {req_url}")

    rt.s.tavily_api_key = "test-key"
    rt.s.search_enabled = True
    rt.internet.tavily.http.post = post
    return counts


# ------------------------------------------------------------ search detection
def test_search_triggers_on_fresh_and_factual_questions(rt):
    rt.s.search_enabled = True
    for q in ["what is the weather today", "search the web for pizza places",
              "google who won the match", "who is the prime minister of india",
              "tell me about the stock market", "what is the latest news",
              "price of petrol today", "capital of france", "look up train timings"]:
        assert rt.decision.needs_search(q), q


def test_search_skips_local_questions(rt):
    rt.s.search_enabled = True
    for q in ["what is two plus two", "calculate 12 times 8", "what is this",
              "what am I holding", "what day is today", "tell me a joke",
              "how are you", "hello there friend", "do you remember what I asked"]:
        assert not rt.decision.needs_search(q), q


def test_search_never_runs_when_disabled(rt):
    assert not rt.s.search_enabled  # conftest default
    assert not rt.decision.needs_search("what is the weather today")


# ------------------------------------------------------------ 24h query + link cache
def test_repeated_question_is_served_from_cache_for_24h(rt):
    counts = mock_tavily(rt)
    ttls = []
    orig = rt.kv.set_json
    rt.kv.set_json = lambda k, v, ttl: (ttls.append(ttl), orig(k, v, ttl))
    try:
        first = rt.internet.search("weather in delhi")
        second = rt.internet.search("weather in delhi")
    finally:
        rt.kv.set_json = orig
    assert not first.from_cache and second.from_cache
    assert counts == {"search": 1, "extract": 1}  # one live search + one page read, then cache
    assert ttls and all(t == 86400 for t in ttls)  # every entry kept 24 hours
    assert rt.internet.query_hits == 1


def test_same_link_is_never_fetched_twice_even_for_different_questions(rt):
    counts = mock_tavily(rt)
    rt.internet.search("weather in delhi")
    rt.internet.search("is it sunny in delhi today")  # different question, same result link
    assert counts["search"] == 2  # different questions each search once
    assert counts["extract"] == 1  # ...but the shared page is read once
    assert rt.internet.page_hits == 1
    assert "FULL PAGE TEXT" in rt.internet.search("delhi forecast").extracted.popitem()[1]


def test_search_fails_cleanly_without_api_key(rt):
    rt.s.search_enabled = True
    rt.s.tavily_api_key = ""
    with pytest.raises(TavilyError):
        rt.internet.search("weather in delhi")


def test_memory_cache_entries_expire(rt):
    rt.kv.set_json("k", {"a": 1}, 100)
    assert rt.kv.get_json("k") == {"a": 1}
    real = time.time
    time.time = lambda: real() + 101
    try:
        assert rt.kv.get_json("k") is None
    finally:
        time.time = real


def test_redis_unreachable_falls_back_to_memory(rt):
    import dataclasses

    s2 = dataclasses.replace(rt.s, redis_enabled=True, redis_url="redis://localhost:6399/0")
    kv = CacheBackend(s2)
    assert kv.backend == "memory"
    kv.set_json("k", [1, 2], 60)
    assert kv.get_json("k") == [1, 2]


# ------------------------------------------------------------ spoken searching cue
def test_user_hears_searching_before_the_search_starts(rt):
    mock_tavily(rt)
    calls = stub_llm(rt)
    order = []
    rt.orch._say = lambda text, lang="en": order.append(("say", text))

    def fake_search(query):
        order.append(("search", query))
        return SearchResult(query=query, results=[{"url": "https://e.com", "title": "T",
                                                  "content": "Sunny.", "score": 1}])

    rt.internet.search = fake_search
    rt.orch.handle_utterance("sonku what is the weather today", "en")
    assert [k for k, _ in order] == ["say", "search"]
    assert "search the internet" in order[0][1]
    assert "Web results" in calls[0][0] and "Sunny." in calls[0][0]  # evidence reached the LLM
    assert rt.orch.metrics["search_used"] and not rt.orch.metrics["search_cached"]


def test_failed_search_still_answers_from_knowledge(rt):
    rt.s.search_enabled = True
    calls = stub_llm(rt)
    said = []
    rt.orch._say = lambda text, lang="en": said.append(text)

    def boom(query):
        raise TavilyError("no network")

    rt.internet.search = boom
    assert rt.orch.handle_utterance("sonku what is the weather today", "en") == "Sure thing."
    assert len(calls) == 1 and said  # the cue was spoken even though the search failed


def test_text_mode_search_has_no_spoken_cue(rt):
    mock_tavily(rt)
    rt.router.reply_stream = lambda *a, **k: iter(["Sunny."])
    said = []
    rt.orch._say = lambda text, lang="en": said.append(text)
    out = rt.orch.text_turn("what is the weather today")
    assert out["reply"] == "Sunny." and out["metrics"]["search_used"] and not said


# ------------------------------------------------------------ semantic (ANN) cache
def test_paraphrased_repeat_hits_but_unrelated_questions_miss(rt):
    rt.semantic.put("what is the weather today", "It is sunny.")
    hit = rt.semantic.get("what's the weather today")
    assert hit is not None and hit[0] == "It is sunny." and hit[1] >= rt.s.semantic_threshold
    assert rt.semantic.get("what is the time now") is None
    assert rt.semantic.get("tell me a joke") is None
    assert rt.semantic.get("hi") is None  # too short to cache


def test_ann_result_matches_exact_cosine(rt):
    rt.semantic.put("who is the prime minister of india", "Narendra Modi.")
    hit = rt.semantic.get("who's the prime minister of india")
    exact = float(embed("who's the prime minister of india") @ embed("who is the prime minister of india"))
    assert hit is not None and abs(hit[1] - exact) < 1e-4


def test_exact_fallback_works_when_ann_is_missing(rt):
    rt.semantic.put("what is the weather today", "It is sunny.")
    rt.semantic._index = None  # as if faiss were not installed
    hit = rt.semantic.get("what's the weather today")
    assert hit is not None and hit[0] == "It is sunny."


def test_semantic_hit_skips_the_llm(rt):
    calls = stub_llm(rt, reply="I am Sonku, your tabletop robot.")
    rt.orch.handle_utterance("sonku what is your name", "en")
    assert len(calls) == 1
    out = rt.orch.handle_utterance("what's your name", "en")  # paraphrase, no wake word needed
    assert out == "I am Sonku, your tabletop robot." and len(calls) == 1
    assert rt.orch.metrics["backend"] == "semantic_cache" and rt.orch.metrics["semantic_hit"]
    assert rt.store.count_interactions() == 2  # the cached turn is still remembered


def test_semantic_cache_survives_a_restart_through_redis_entries(rt):
    rt.semantic.put("what is the weather today", "It is sunny.")
    fresh = SemanticCache(rt.s, rt.kv)  # same KV store, empty index: like after a reboot
    assert len(fresh) == 0 and fresh.warm() == 1
    assert fresh.get("what's the weather today")[0] == "It is sunny."


def test_status_reports_search_and_semantic(rt):
    st = rt.status()
    assert st["search"]["cache_ttl_sec"] == 86400 and st["semantic"]["threshold"] == 0.88
    assert st["search"]["kv"]["backend"] == "memory"  # conftest disables Redis
