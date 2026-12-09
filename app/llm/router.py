"""Cloud first (Meta and/or Gemini), local Ollama only if the cloud fails. A circuit breaker
skips Meta for a while after repeated failures so a dead network does not add its
timeout to every single turn."""
from __future__ import annotations

import logging
import threading
import time
from typing import Iterator

from app.config import Settings
from app.llm.gemini_client import GeminiClient, GeminiError
from app.llm.meta_client import MetaClient, MetaError
from app.llm.ollama_client import OllamaClient, OllamaError
from app.utils.text import clean_for_tts, split_sentences

log = logging.getLogger("sonku.llm")


class LLMUnavailable(RuntimeError):
    pass


class LLMRouter:
    def __init__(self, s: Settings):
        self.s = s
        self.meta = MetaClient(s)
        self.gemini = GeminiClient(s)
        self.ollama = OllamaClient(s)
        self.last_backend = "none"
        self.last_error = ""
        self._fails = 0
        self._skip_until = 0.0

    # -- circuit breaker --------------------------------------------------------
    def _meta_allowed(self) -> bool:
        return time.time() >= self._skip_until

    def _meta_failed(self, exc: Exception) -> None:
        self._fails += 1
        self.last_error = f"meta: {exc}"
        log.warning("Meta API failed (%s) - trying the next backend", exc)
        if self._fails >= 2:
            self._skip_until = time.time() + self.s.meta_cooldown_sec
            log.warning("Meta API skipped for %ds after %d failures", self.s.meta_cooldown_sec, self._fails)

    def _chain(self) -> list[str]:
        """Backend names in try-order: the configured primary first, then the other
        cloud backend (only when its key is set), always ending with local Ollama.
        `ollama` (and any unknown value) means local-only, as before."""
        primary = self.s.llm_backend
        if primary not in ("meta_api", "gemini"):
            return ["ollama"]
        configured = {"meta_api": self.meta.configured, "gemini": self.gemini.configured}
        chain = [primary]  # the primary is always tried (its error says which key is missing)
        for name in ("meta_api", "gemini"):
            if name != primary and configured[name]:
                chain.append(name)
        chain.append("ollama")
        return chain

    def _cloud_complete(self, name: str, system: str, history, user_text: str,
                        image_b64: str | None, effort: str | None) -> str:
        if name == "meta_api":
            if not self._meta_allowed():
                raise MetaError("skipped after recent failures")
            try:
                text = self.meta.complete(system, history, user_text, image_b64, effort=effort)
            except MetaError as exc:
                self._meta_failed(exc)
                raise
            self._fails = 0
            return text
        try:
            return self.gemini.complete(system, history, user_text, image_b64)
        except GeminiError as exc:
            self.last_error = f"gemini: {exc}"
            log.warning("Gemini failed (%s) - trying the next backend", exc)
            raise

    # -- public -----------------------------------------------------------------
    def reply_stream(self, system: str, history, user_text: str, image_b64: str | None = None,
                     effort: str | None = None) -> Iterator[str]:
        """Yield the reply one sentence at a time (so TTS can start on the first one)."""
        for name in self._chain():
            if name == "ollama":
                break
            try:
                text = clean_for_tts(self._cloud_complete(name, system, history, user_text, image_b64, effort))
                self.last_backend = name
                yield from split_sentences(text)
                return
            except (MetaError, GeminiError):
                continue
        self.last_backend = "ollama"
        try:
            got = False
            for sent in self.ollama.stream(system, history, user_text, image_b64):
                got = True
                yield sent
            if not got:
                raise OllamaError("empty reply")
        except OllamaError as exc:
            self.last_error = f"ollama: {exc}"
            log.error("Ollama failed: %s", exc)
            raise LLMUnavailable(str(exc)) from exc

    def complete_local(self, prompt: str, max_tokens: int = 200) -> str:
        try:
            return self.ollama.complete(prompt, max_tokens=max_tokens)
        except OllamaError as exc:
            raise LLMUnavailable(str(exc)) from exc

    def summarize(self, prompt: str, max_tokens: int = 300) -> str:
        """Notes are written only now and then, so use the best cloud model and fall back to local Ollama."""
        system = "You write short factual notes about a person from conversation logs. Plain text only."
        for name in self._chain():
            if name == "ollama":
                break
            try:
                return clean_for_tts(self._cloud_complete(name, system, [], prompt, None, None))
            except (MetaError, GeminiError):
                continue
        return self.complete_local(prompt, max_tokens=max_tokens)

    def warm_async(self) -> None:
        threading.Thread(target=self.ollama.warm, daemon=True, name="ollama-warm").start()

    def status(self) -> dict:
        return {
            "configured_backend": self.s.llm_backend,
            "last_backend": self.last_backend,
            "meta_model": self.s.meta_model,
            "meta_key_set": self.meta.configured,
            "meta_skipped_for_sec": max(0, round(self._skip_until - time.time())),
            "gemini_model": self.s.gemini_model,
            "gemini_key_set": self.gemini.configured,
            "ollama_model": self.s.ollama_model,
            "ollama_up": self.ollama.healthy(),
            "last_error": self.last_error,
            "meta_usage": dict(self.meta.totals),
            "gemini_usage": dict(self.gemini.totals),
        }
