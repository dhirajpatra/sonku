"""Safety: detector (synthesized sounds), monitor alerts/cooldown, voice, API."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.safety.commands import parse_safety_command
from app.safety.detector import analyze
from app.web.server import create_app
from tests.test_orchestrator import stub_llm

AUTH = ("admin", "secret")
H = {"X-Sonku": "1"}
RATE = 16000


def t3_alarm(rate=RATE, secs=8, freq=3200.0):
    x = np.zeros(int(rate * secs))
    t = 0.0
    while t < secs:
        for _ in range(3):
            s, e = int(t * rate), int(min(secs, t + 0.5) * rate)
            tt = np.arange(e - s) / rate
            x[s:e] = 8000 * np.sin(2 * np.pi * freq * tt)
            t += 1.0
        t += 1.5
    rng = np.random.default_rng(11)
    return (x + rng.normal(0, 150, x.size)).astype(np.int16)


def speechy(secs=4, rate=RATE):
    t = np.arange(int(rate * secs)) / rate
    syl = 0.5 + 0.5 * np.sin(2 * np.pi * 4 * t)
    x = 6000 * syl * np.sin(2 * np.pi * 130 * t)
    rng = np.random.default_rng(12)
    return (x / 2 + rng.normal(0, 200, x.size)).astype(np.int16)


def glass_break(rate=RATE):
    rng = np.random.default_rng(13)
    x = rng.normal(0, 300, int(rate * 2)).astype(np.float32)
    n0 = int(0.5 * rate)
    x[n0:n0 + int(0.12 * rate)] = rng.normal(0, 9000, int(0.12 * rate))
    tail = int(0.3 * rate)
    tt = np.arange(tail) / rate
    x[n0 + int(0.12 * rate):n0 + int(0.12 * rate) + tail] += 4000 * np.exp(-tt * 12) * np.sin(2 * np.pi * 6200 * tt)
    return x.astype(np.int16)


@pytest.fixture()
def client(rt):
    with TestClient(create_app(rt)) as c:
        yield c


# -- detector ----------------------------------------------------------------------------
@pytest.mark.parametrize("rate", [16000, 48000])
def test_alarm_detected_speech_not(rate):
    dets = analyze(t3_alarm(rate), rate)
    assert len(dets) == 1 and dets[0].kind == "alarm" and dets[0].confidence >= 0.75
    assert analyze(speechy(rate=rate), rate) == []
    assert analyze(np.zeros(rate * 2, dtype=np.int16), rate) == []


def test_glass_detected_clap_not():
    assert analyze(glass_break(), RATE)[0].kind == "glass"
    rng = np.random.default_rng(14)
    clap = rng.normal(0, 300, RATE * 2).astype(np.float32)
    clap[RATE // 2:RATE // 2 + int(0.04 * RATE)] = rng.normal(0, 9000, int(0.04 * RATE))
    assert analyze(clap.astype(np.int16), RATE) == []


def test_short_clip_ignored():
    assert analyze(t3_alarm(secs=1), RATE) == []  # a second proves no rhythm


# -- monitor -------------------------------------------------------------------------------
def test_check_audio_alerts_and_cools_down(rt, monkeypatch):
    said = []
    monkeypatch.setattr(rt.orch, "say", lambda t, lang="en": said.append(t))
    monkeypatch.setattr(rt.home, "announce", lambda *a, **k: said.append("speaker"))
    dets = rt.safety.check_audio(t3_alarm(), RATE)
    assert [d.kind for d in dets] == ["alarm"] and any("Warning" in s for s in said)
    assert rt.store.list_safety_events()[0]["kind"] == "alarm"
    said.clear()
    rt.safety.check_audio(t3_alarm(), RATE)  # within cooldown: silent
    assert said == [] and len(rt.store.list_safety_events()) == 1
    rt.safety._last_alert["alarm"] -= 3600
    rt.safety.check_audio(t3_alarm(), RATE)
    assert len(rt.store.list_safety_events()) == 2


def test_check_audio_disabled_and_glass(rt, monkeypatch):
    monkeypatch.setattr(rt.orch, "say", lambda *a, **k: (_ for _ in ()).throw(AssertionError("mute")))
    rt.s.safety_enabled = False
    assert rt.safety.check_audio(t3_alarm(), RATE) == []
    rt.s.safety_enabled = True
    said = []
    monkeypatch.setattr(rt.orch, "say", lambda t, lang="en": said.append(t))
    monkeypatch.setattr(rt.home, "announce", lambda *a, **k: None)
    rt.safety.check_audio(glass_break(), RATE)
    assert any("glass" in s for s in said)


def test_sample_once_skips_when_busy(rt, monkeypatch):
    rt.safety._capture = lambda s: (_ for _ in ()).throw(AssertionError("no mic use"))
    assert rt.safety.sample_once() == []  # headless: no recorder at all
    rt.safety._capture = lambda s: (t3_alarm(), RATE)
    from types import SimpleNamespace
    rt.recorder = SimpleNamespace(rate=RATE)
    rt.orch.session = SimpleNamespace()  # conversation open: mic belongs to it
    assert rt.safety.sample_once() == []
    rt.orch.session = None
    assert [d.kind for d in rt.safety.sample_once()] == ["alarm"]


def test_safety_thread_lifecycle(rt):
    rt.safety.start()
    rt.safety.stop()
    rt.safety.join(timeout=5)
    assert not rt.safety.is_alive()


# -- voice + API -------------------------------------------------------------------------------
def test_voice_safety_report(rt):
    stub_llm(rt)
    assert "All quiet" in rt.orch.handle_utterance("sonku are we safe", "en")
    rt.store.log_safety_event("alarm", 0.9, "3 beeps")
    assert "1 safety alerts" in rt.orch.handle_utterance("safety report", "en")
    rt.s.safety_enabled = False
    assert "turned off" in rt.orch.handle_utterance("safety report", "en")
    assert parse_safety_command("what is the weather") is None


def test_safety_api(client, rt, monkeypatch):
    out = client.get("/api/safety", auth=AUTH).json()
    assert out["enabled"] and out["listening"] is False and out["events"] == []  # headless: no mic
    monkeypatch.setattr(rt.safety, "sample_once", lambda: [])
    assert client.post("/api/safety/sample", auth=AUTH, headers=H).json() == {"detections": []}
    st = client.get("/api/status", auth=AUTH).json()["safety"]
    assert st["enabled"] and st["recent"] == []
    rt.store.log_safety_event("glass", 0.6, "crash")
    assert len(client.get("/api/status", auth=AUTH).json()["safety"]["recent"]) == 1
