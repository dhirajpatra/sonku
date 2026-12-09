"""Gemini backend: request shape, text/usage parsing, router fallback chain (HTTP mocked)."""
import pytest

from app.llm.gemini_client import GeminiClient, GeminiError
from app.llm.meta_client import MetaError
from app.llm.router import LLMUnavailable


class FakeResp:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status
        self.text = str(payload)[:200]

    def json(self):
        return self._payload


def gemini_ok(*parts, usage=None, finish="STOP"):
    return FakeResp({
        "candidates": [{"content": {"parts": [{"text": p} for p in parts]}, "finishReason": finish}],
        "usageMetadata": usage or {"promptTokenCount": 10, "candidatesTokenCount": 5},
    })


def test_payload_shape_and_key(rt, monkeypatch):
    rt.s.gemini_api_key = "KEY1"
    seen = {}

    def fake_post(url, params=None, json=None, timeout=None):
        seen.update({"url": url, "params": params, "json": json})
        return gemini_ok("Hi there.")

    monkeypatch.setattr(rt.router.gemini, "http", type("H", (), {"post": staticmethod(fake_post)})())
    out = rt.router.gemini.complete("SYS", [("user", "a"), ("assistant", "b")], "hi", image_b64="IMG")
    assert out == "Hi there."
    assert "gemini-2.5-flash:generateContent" in seen["url"] and seen["params"] == {"key": "KEY1"}
    assert seen["json"]["system_instruction"]["parts"] == [{"text": "SYS"}]
    roles = [m["role"] for m in seen["json"]["contents"]]
    assert roles == ["user", "model", "user"]
    assert seen["json"]["contents"][-1]["parts"][1] == {"inline_data": {"mime_type": "image/jpeg", "data": "IMG"}}
    assert seen["json"]["generationConfig"]["maxOutputTokens"] == rt.s.max_output_tokens


def test_role_merging_and_usage(rt, monkeypatch):
    rt.s.gemini_api_key = "KEY1"
    seen = {}

    def fake_post(url, params=None, json=None, timeout=None):
        seen["json"] = json
        return gemini_ok("a", "b", usage={"promptTokenCount": 7, "cachedContentTokenCount": 2, "candidatesTokenCount": 3})

    monkeypatch.setattr(rt.router.gemini, "http", type("H", (), {"post": staticmethod(fake_post)})())
    assert rt.router.gemini.complete("S", [("user", "1"), ("user", "2")], "3") == "ab"  # parts joined
    roles = [m["role"] for m in seen["json"]["contents"]]
    assert roles == ["user"]  # three user turns merged into one block
    assert rt.router.gemini.totals["cached"] == 2 and rt.router.gemini.totals["output"] == 3


def test_truncation_empty_and_errors(rt, monkeypatch):
    rt.s.gemini_api_key = "KEY1"
    post = lambda payload, status=200: monkeypatch.setattr(
        rt.router.gemini, "http", type("H", (), {"post": staticmethod(lambda *a, **k: FakeResp(payload, status))})())
    post(gemini_ok("Hello world. This is a te", finish="MAX_TOKENS").json())
    assert rt.router.gemini.complete("S", [], "q") == "Hello world."
    assert rt.router.gemini.totals["truncated"] == 1
    post({"candidates": [{"content": {"parts": []}, "finishReason": "STOP"}]})
    with pytest.raises(GeminiError, match="no text"):
        rt.router.gemini.complete("S", [], "q")
    post({"error": {"message": "bad key"}}, status=400)
    with pytest.raises(GeminiError, match="bad key"):
        rt.router.gemini.complete("S", [], "q")
    rt.s.gemini_api_key = ""
    with pytest.raises(GeminiError, match="GEMINI_API_KEY"):
        rt.router.gemini.complete("S", [], "q")


def test_chain_meta_then_gemini_then_ollama(rt):
    rt.s.llm_backend, rt.s.gemini_api_key, rt.s.meta_api_key = "meta_api", "G", "M"
    rt.router.meta.complete = lambda *a, **k: (_ for _ in ()).throw(MetaError("down"))
    rt.router.gemini.complete = lambda *a, **k: "Via Gemini. Second."
    rt.router.ollama.stream = lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not reach ollama"))
    assert list(rt.router.reply_stream("s", [], "hi")) == ["Via Gemini.", "Second."]
    assert rt.router.last_backend == "gemini"


def test_chain_gemini_primary_skips_unkeyed_meta(rt):
    rt.s.llm_backend, rt.s.gemini_api_key, rt.s.meta_api_key = "gemini", "G", ""
    assert rt.router._chain() == ["gemini", "ollama"]
    rt.router.gemini.complete = lambda *a, **k: "Hi."
    assert list(rt.router.reply_stream("s", [], "hi")) == ["Hi."]


def test_chain_all_down_raises(rt):
    from app.llm.ollama_client import OllamaError

    rt.s.llm_backend, rt.s.gemini_api_key, rt.s.meta_api_key = "gemini", "G", "M"
    rt.router.meta.complete = lambda *a, **k: (_ for _ in ()).throw(MetaError("down"))
    rt.router.gemini.complete = lambda *a, **k: (_ for _ in ()).throw(GeminiError("down"))

    def boom(*a, **k):
        raise OllamaError("refused")
        yield

    rt.router.ollama.stream = boom
    with pytest.raises(LLMUnavailable):
        list(rt.router.reply_stream("s", [], "hi"))
    assert rt.router.last_backend == "ollama"


def test_summarize_uses_chain_and_status(rt):
    rt.s.llm_backend, rt.s.gemini_api_key = "meta_api", "G"
    rt.router.meta.complete = lambda *a, **k: (_ for _ in ()).throw(MetaError("down"))
    rt.router.gemini.complete = lambda *a, **k: "notes"
    assert rt.router.summarize("logs") == "notes"
    st = rt.router.status()
    assert st["gemini_key_set"] and st["gemini_model"] == "gemini-2.5-flash" and st["gemini_usage"]["calls"] == 0  # complete() was stubbed
