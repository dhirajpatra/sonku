"""Safety monitor: sample the mic between conversations and shout on danger sounds.

Two feeds: a periodic sampler (short clips while idle — never while Sonku itself
is speaking) and every captured utterance (an alarm sounding mid-conversation is
checked too). Repeating alarms (smoke/CO sound for minutes) are reliably caught;
a single instant crash can fall between samples, so glass reports stay "possible".
"""
from __future__ import annotations

import logging
import threading
import time

import numpy as np

from app.core.phrases import phrase, phrase_lang
from app.safety.detector import analyze

log = logging.getLogger("sonku.safety")


class SafetyMonitor(threading.Thread):
    def __init__(self, rt):
        super().__init__(daemon=True, name="safety")
        self.rt = rt
        self.s = rt.s
        self._stop_evt = threading.Event()
        self._last_alert: dict[str, float] = {}
        self.last_sample = 0.0
        self.last_result: list = []

    def stop(self) -> None:
        self._stop_evt.set()

    def run(self) -> None:
        self._stop_evt.wait(20)  # let startup settle (announcement, first greeting)
        while not self._stop_evt.is_set():
            try:
                self.sample_once()
            except Exception:
                log.exception("safety sample failed")
            self._stop_evt.wait(max(5.0, self.s.safety_every_sec))

    # -- capture ------------------------------------------------------------------
    def _idle(self) -> bool:
        orch = self.rt.orch
        return orch.session is None and orch.state not in ("speaking", "transcribing")

    def _capture(self, seconds: float):
        rec = self.rt.recorder
        if rec is None:
            return None
        try:
            import sounddevice as sd
        except ImportError:
            return None

        frames = int(rec.rate * seconds)
        try:
            data = sd.rec(frames, samplerate=rec.rate, channels=1, dtype="int16",
                          device=rec.device, blocking=True)
        except Exception as exc:
            log.debug("safety capture skipped (%s)", exc)
            return None
        return data[:, 0].copy(), rec.rate

    def sample_once(self) -> list:
        """One idle sample, analysed and alerted. Returns detections (tests use this)."""
        if not self.s.safety_enabled or self.rt.recorder is None or not self._idle():
            return []
        got = self._capture(max(2.0, self.s.safety_sample_sec))
        if got is None:
            return []
        audio, rate = got
        self.last_sample = time.time()
        return self.check_audio(audio, rate)

    def check_audio(self, audio: np.ndarray, rate: int) -> list:
        """Analyse captured audio (utterances call this too). Alerts on danger."""
        if not self.s.safety_enabled:
            return []
        dets = analyze(np.asarray(audio), rate)
        self.last_result = [{"kind": d.kind, "confidence": d.confidence, "detail": d.detail} for d in dets]
        now = time.time()
        for d in dets:
            if now - self._last_alert.get(d.kind, 0.0) < max(1, self.s.safety_cooldown_min) * 60:
                continue
            self._last_alert[d.kind] = now
            self._alert(d)
        return dets

    def _alert(self, det) -> None:
        log.error("SAFETY ALERT: %s (%s)", det.kind, det.detail)
        self.rt.store.log_safety_event(det.kind, det.confidence, det.detail)
        key = "safety_alarm" if det.kind == "alarm" else "safety_glass"
        try:
            self.rt.orch.say(phrase(key, "en"), "en")
        except Exception:
            log.exception("safety speech failed")
        if self.s.safety_announce and self.s.home_enabled:
            try:
                self.rt.home.announce(phrase(key, "en"), "", "en")
            except Exception as exc:
                log.warning("safety speaker announcement failed: %s", exc)

    # -- voice report ---------------------------------------------------------------
    def handle_text(self, text: str, lang: str = "en") -> str | None:
        from app.safety.commands import parse_safety_command

        if parse_safety_command(text) is None:
            return None
        if not self.s.safety_enabled:
            return phrase("safety_off", phrase_lang("safety_off", lang))
        events = self.rt.store.list_safety_events(20)
        day = [e for e in events if time.time() - e["ts"] < 86400]
        if not day:
            return phrase("safety_quiet", phrase_lang("safety_quiet", lang))
        from app.smarthome.manager import HomeManager

        items = [f"{e['kind']} ({HomeManager._ago(e['ts'], lang)})" for e in day[:5]]
        from app.core.phrases import join_names

        return phrase("safety_report", phrase_lang("safety_report", lang),
                      n=len(day), items=join_names(items, lang))

    def status(self) -> dict:
        return {"enabled": self.s.safety_enabled,
                "listening": bool(self.s.safety_enabled and self.rt.recorder is not None),
                "last_sample": self.last_sample,
                "last_result": self.last_result,
                "recent": self.rt.store.recent_safety_events(30)}
