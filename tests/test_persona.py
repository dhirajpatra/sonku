"""Startup announcement, high-res camera capture, age-aware tone, and short replies."""
import cv2
import pytest
from fastapi.testclient import TestClient

from app.llm import prompts
from app.vision.camera import Camera, fit_within
from app.vision.presence import Presence
from app.web.server import create_app
from tests.test_orchestrator import FakeWatcher, stub_llm

AUTH = ("admin", "secret")
H = {"X-Sonku": "1"}


@pytest.fixture()
def client(rt):
    with TestClient(create_app(rt)) as c:
        yield c


# ------------------------------------------------------------ new settings
def test_new_settings_have_sane_defaults(monkeypatch):
    for key in ("STARTUP_ANNOUNCE", "CAMERA_HIGH_RES", "CAMERA_MAX_SIDE",
                "MAX_REPLY_SENTENCES", "AGE_ESTIMATE"):
        monkeypatch.delenv(key, raising=False)
    from app.config import Settings
    s = Settings.from_env()
    assert s.startup_announce and s.camera_high_res and s.age_estimate
    assert s.camera_max_side == 1920 and s.max_reply_sentences == 3


# ------------------------------------------------------------ startup announcement
def test_startup_notice_says_what_takes_time():
    from app.core.phrases import phrase
    for lang in ("en", "hi"):
        text = phrase("startup_notice", lang)
        assert "Sonku" in text or "सोनकू" in text
    en = phrase("startup_notice", "en")
    assert "few seconds" in en and "search" in en and "remember" in en


def test_startup_announcement_speaks_once_when_possible(rt):
    said = []

    class FakeTTS:
        ready = True
        first_audio_ts = 0.0

        def speak_stream(self, sentences, lang="en", cue=False):
            text = " ".join(sentences)
            said.append(text)
            return text

    rt.tts = FakeTTS()
    rt.s.headless = False
    rt.s.startup_announce = True
    rt._announce_startup()
    assert len(said) == 1 and "few seconds" in said[0]
    rt.s.startup_announce = False
    rt._announce_startup()
    rt.s.startup_announce = True
    rt.s.headless = True
    rt._announce_startup()
    rt.tts = None
    rt.s.headless = False
    rt._announce_startup()
    assert len(said) == 1  # disabled, headless, and speaker-less boots stay silent


# ------------------------------------------------------------ prompts: brevity + tail question + age roles
def test_every_reply_is_short_with_a_tail_question():
    plain = prompts.system_prompt("en", "Asha")
    assert "at most 3 short sentences" in plain
    assert "follow-up question" in plain
    assert "parent" not in plain and "guardian" not in plain  # unknown age: no role


def test_age_group_sets_the_role():
    assert "caring parent" in prompts.system_prompt("en", "Asha", age_group="child")
    assert "friend and guide" in prompts.system_prompt("en", "Ravi", age_group="adult")
    assert "guardian" in prompts.system_prompt("en", "Meera", age_group="senior")


def test_long_replies_are_capped_at_three_sentences(rt):
    rt.router.reply_stream = lambda *a, **k: iter(["One.", "Two.", "Three.", "Four.", "Five."])
    assert rt.orch.text_turn("tell me everything about space")["reply"] == "One. Two. Three."
    rt.s.max_reply_sentences = 0  # 0 means no cap
    assert rt.orch.text_turn("tell me everything about space")["reply"] == "One. Two. Three. Four. Five."


# ------------------------------------------------------------ age groups
def test_parse_age_group():
    assert prompts.parse_age_group("senior") == "senior"
    assert prompts.parse_age_group("Senior.") == "senior"
    assert prompts.parse_age_group("adult") == "adult"
    assert prompts.parse_age_group("I think this is a child") == "child"
    assert prompts.parse_age_group("an elderly person") == "senior"
    assert prompts.parse_age_group("unknown") == "unknown"
    assert prompts.parse_age_group("") == "unknown"
    assert prompts.parse_age_group("no face visible") == "unknown"


def test_age_group_storage_and_cache(rt):
    import pytest as _pytest

    pid = rt.store.add_person("Asha")
    assert rt.store.get_person(pid)["age_group"] == "unknown"
    assert rt.cache.get(pid).age_group == "unknown"
    rt.store.set_age_group(pid, "senior")
    assert rt.cache.get(pid).age_group == "senior"  # the change invalidates the cache
    with _pytest.raises(ValueError):
        rt.store.set_age_group(pid, "ancient")


def test_migration_adds_age_group_to_old_databases(tmp_path, monkeypatch):
    import dataclasses
    import sqlite3

    db = tmp_path / "old.db"
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE people(id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, "
              "language TEXT NOT NULL DEFAULT 'en', summary TEXT NOT NULL DEFAULT '', "
              "created_at REAL NOT NULL, last_seen REAL, last_greeted REAL)")
    c.execute("INSERT INTO people(name, created_at) VALUES('Asha', 1)")
    c.commit()
    c.close()
    from app.config import Settings
    from app.memory.store import MemoryStore

    store = MemoryStore(dataclasses.replace(Settings.from_env(), db_path=db))
    try:
        assert store.get_person(1)["age_group"] == "unknown"
        store.set_age_group(1, "senior")
        assert store.get_person(1)["age_group"] == "senior"
    finally:
        store.close()


def test_estimate_age_group_never_raises(rt):
    rt.router.reply_stream = lambda *a, **k: iter(["senior"])
    assert rt.orch.estimate_age_group("IMG") == "senior"
    assert rt.orch.estimate_age_group(None) == "unknown"

    from app.llm.router import LLMUnavailable

    def boom(*a, **k):
        raise LLMUnavailable("down")
        yield

    rt.router.reply_stream = boom
    assert rt.orch.estimate_age_group("IMG") == "unknown"


def test_age_worker_learns_once_then_stops_asking(rt):
    pid = rt.store.add_person("Asha")

    class Cam:
        def jpeg_b64(self):
            return "IMG"

    rt.camera = Cam()
    rt.router.reply_stream = lambda *a, **k: iter(["adult"])
    rt.orch._age_worker(pid)
    assert rt.store.get_person(pid)["age_group"] == "adult"
    assert pid not in rt.orch._age_pending

    def boom(*a, **k):
        raise AssertionError("a known age must not be re-estimated")
        yield

    rt.router.reply_stream = boom
    rt.orch._maybe_estimate_age(pid)  # known: no-op, no thread
    rt.orch._maybe_estimate_age(None)
    rt.s.age_estimate = False
    other = rt.store.add_person("Ravi")
    rt.orch._maybe_estimate_age(other)  # disabled: no-op
    assert rt.orch._age_pending == set()


def test_maybe_estimate_age_learns_in_background(rt):
    import time as _time

    rt.s.age_estimate = True
    pid = rt.store.add_person("Asha")

    class Cam:
        def jpeg_b64(self):
            return "IMG"

    rt.camera = Cam()
    rt.router.reply_stream = lambda *a, **k: iter(["senior"])
    rt.orch._maybe_estimate_age(pid)
    deadline = _time.time() + 5
    while rt.orch._age_pending and _time.time() < deadline:
        _time.sleep(0.01)
    assert rt.store.get_person(pid)["age_group"] == "senior"


def test_child_tone_reaches_the_prompt(rt):
    pid = rt.store.add_person("Asha")
    rt.store.set_age_group(pid, "child")
    rt.watcher = FakeWatcher(Presence(face_present=True, status="known", person_id=pid, name="Asha", seq=1))
    calls = stub_llm(rt)
    rt.orch.handle_utterance("tell me a story", "en")
    assert "caring parent" in calls[0][0]


def test_patch_person_age_group(client, rt):
    pid = rt.store.add_person("Asha")
    r = client.patch(f"/api/people/{pid}", auth=AUTH, headers=H, json={"age_group": "senior"})
    assert r.status_code == 200 and rt.store.get_person(pid)["age_group"] == "senior"
    assert client.patch(f"/api/people/{pid}", auth=AUTH, headers=H, json={"age_group": "ancient"}).status_code == 422
    assert client.patch("/api/people/999", auth=AUTH, headers=H, json={"name": "X"}).status_code == 404
    assert client.patch(f"/api/people/{pid}", auth=AUTH, headers=H, json={}).status_code == 422
    assert client.get("/api/people", auth=AUTH).json()[0]["age_group"] == "senior"


# ------------------------------------------------------------ high-res camera
def test_fit_within():
    assert fit_within(640, 480, 1920) == (640, 480)
    assert fit_within(4608, 2592, 1920) == (1920, 1080)
    assert fit_within(3840, 2160, 1920) == (1920, 1080)
    w, h = fit_within(2592, 1944, 1920)
    assert max(w, h) <= 1920 and w % 2 == 0 and h % 2 == 0
    assert fit_within(640, 480, 0) == (640, 480)  # 0 disables the cap


def test_opencv_high_res_requests_max_then_clamps(rt, monkeypatch):
    seen = []

    class FakeCap:
        def __init__(self):
            self.w, self.h = 640, 480

        def isOpened(self):
            return True

        def set(self, prop, val):
            seen.append((prop, int(val)))
            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                self.w = min(int(val), 3840)
            else:
                self.h = min(int(val), 2160)
            return True

        def get(self, prop):
            return self.w if prop == cv2.CAP_PROP_FRAME_WIDTH else self.h

    monkeypatch.setattr(cv2, "VideoCapture", lambda *a, **k: FakeCap())
    rt.s.camera_high_res, rt.s.camera_max_side = True, 1920
    cam = Camera(rt.s)
    cam._start_opencv()
    assert seen[0] == (cv2.CAP_PROP_FRAME_WIDTH, 3840)  # asks for the most first
    assert (cv2.CAP_PROP_FRAME_WIDTH, 1920) in seen  # ...then clamps to the cap
    assert cam.frame_size == (1920, 1080)


def test_opencv_low_res_uses_configured_size(rt, monkeypatch):
    seen = []

    class FakeCap:
        def isOpened(self):
            return True

        def set(self, prop, val):
            seen.append((prop, int(val)))
            return True

        def get(self, prop):
            return 640 if prop == cv2.CAP_PROP_FRAME_WIDTH else 480

    monkeypatch.setattr(cv2, "VideoCapture", lambda *a, **k: FakeCap())
    rt.s.camera_high_res = False
    Camera(rt.s)._start_opencv()
    assert seen == [(cv2.CAP_PROP_FRAME_WIDTH, 640), (cv2.CAP_PROP_FRAME_HEIGHT, 480)]
