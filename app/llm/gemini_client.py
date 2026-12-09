"""Google Gemini client (generateContent REST API), non-streaming.

Same shape as the Meta client: one `complete()` call whose text the router splits
into sentences. History maps to Gemini roles (user/model); the optional photo goes
in as base64 JPEG. Picked with LLM_BACKEND=gemini, or used automatically as a
fallback between Meta and Ollama when GEMINI_API_KEY is set.
"""
from __future__ import annotations

import logging

import requests

from app.config import Settings
from app.llm.prompts import time_note
from app.utils.text import drop_unfinished

log = logging.getLogger("sonku.gemini")


class GeminiError(RuntimeError):
    pass


class GeminiClient:
    def __init__(self, s: Settings):
        self.s = s
        self.http = requests.Session()
        self.totals = {"calls": 0, "empty": 0, "truncated": 0, "input": 0, "cached": 0, "output": 0}

    @property
    def configured(self) -> bool:
        return bool(self.s.gemini_api_key) and not self.s.gemini_api_key.startswith("your_")

    def _contents(self, system: str, history, user_text: str, image_b64: str | None) -> list[dict]:
        contents = []
        for role, text in history:
            contents.append({"role": "model" if role != "user" else "user", "parts": [{"text": text}]})
        note = time_note(user_text)
        parts: list[dict] = [{"text": f"{user_text}\n{note}" if note else user_text}]
        if image_b64:
            parts.append({"inline_data": {"mime_type": "image/jpeg", "data": image_b64}})
        contents.append({"role": "user", "parts": parts})
        # Gemini needs strict user/model alternation: merge runs of the same role.
        merged: list[dict] = []
        for msg in contents:
            if merged and merged[-1]["role"] == msg["role"]:
                merged[-1]["parts"] += msg["parts"]
            else:
                merged.append(msg)
        return merged

    @staticmethod
    def _text(data: dict) -> str:
        parts = []
        for cand in data.get("candidates", []):
            for part in (cand.get("content") or {}).get("parts", []):
                if part.get("text"):
                    parts.append(part["text"])
        return "".join(parts)

    def _account(self, data: dict) -> None:
        u = data.get("usageMetadata") or {}
        t = self.totals
        t["calls"] += 1
        t["input"] += int(u.get("promptTokenCount") or 0)
        t["cached"] += int(u.get("cachedContentTokenCount") or 0)
        t["output"] += int(u.get("candidatesTokenCount") or 0)

    def complete(self, system: str, history, user_text: str, image_b64: str | None = None, **_kw) -> str:
        if not self.configured:
            raise GeminiError("GEMINI_API_KEY is not set")
        url = f"{self.s.gemini_api_url.rstrip('/')}/models/{self.s.gemini_model}:generateContent"
        payload = {
            "system_instruction": {"parts": [{"text": system}]},
            "contents": self._contents(system, history, user_text, image_b64),
            "generationConfig": {"maxOutputTokens": self.s.max_output_tokens, "temperature": 0.7},
        }
        try:
            r = self.http.post(url, params={"key": self.s.gemini_api_key}, json=payload,
                               timeout=(self.s.meta_connect_timeout, self.s.gemini_timeout))
        except requests.RequestException as exc:
            raise GeminiError(f"{type(exc).__name__}: {exc}") from exc
        if r.status_code != 200:
            try:
                detail = (r.json().get("error") or {}).get("message", r.text[:200])
            except ValueError:
                detail = r.text[:200]
            raise GeminiError(f"HTTP {r.status_code}: {detail}")
        data = r.json()
        self._account(data)
        text = self._text(data)
        if not text:
            self.totals["empty"] += 1
            raise GeminiError("no text in response")
        reasons = {(c.get("finishReason") or "") for c in data.get("candidates", [])}
        if reasons & {"MAX_TOKENS", "LENGTH"}:
            self.totals["truncated"] += 1
            log.warning("Gemini reply was cut off; raise MAX_OUTPUT_TOKENS (now %d)", self.s.max_output_tokens)
            text = drop_unfinished(text)
        return text
