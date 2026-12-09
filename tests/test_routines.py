"""Routines: validation, scheduler (time + presence), actions, voice, API."""
import json
from datetime import datetime

import pytest
from fastapi.testclient import TestClient

from app.automation.commands import parse_routine_command
from app.automation.engine import RoutineError, validate_routine
from app.web.server import create_app
from tests.test_orchestrator import stub_llm

AUTH = ("admin", "secret")
H = {"X-Sonku": "1"}


@pytest.fixture()
def client(rt):
    with TestClient(create_app(rt)) as c:
        yield c


def mk(rt, name="Good night", triggers=None, actions=None, only_when="any"):
    triggers = triggers if triggers is not None else [{"type": "time", "at": "22:00", "days": [0, 1, 2, 3, 4, 5, 6]}]
    actions = actions if actions is not None else [{"type": "say", "text": "good night"}]
    tj, aj, ow = validate_routine(name, triggers, actions, only_when)
    return rt.store.add_routine(name, tj, aj, ow)


class FakeWatcher:
    def __init__(self, face=False):
        from app.vision.presence import Presence
        self.face = face
        self.Presence = Presence

    def snapshot(self):
        return self.Presence(face_present=self.face)


# -- validation ----------------------------------------------------------------------
def test_validate_ok_and_errors():
    tj, aj, ow = validate_routine("A", [{"type": "time", "at": "07:30"}], [{"type": "say", "text": "hi"}])
    assert json.loads(tj)[0]["days"] == [0, 1, 2, 3, 4, 5, 6] and ow == "any"
    with pytest.raises(RoutineError, match="name"):
        validate_routine("", [{"type": "leave"}], [{"type": "pause"}])
    with pytest.raises(RoutineError, match="HH:MM"):
        validate_routine("A", [{"type": "time", "at": "7pm"}], [{"type": "pause"}])
    with pytest.raises(RoutineError, match="days"):
        validate_routine("A", [{"type": "time", "at": "07:30", "days": []}], [{"type": "pause"}])
    with pytest.raises(RoutineError, match="type"):
        validate_routine("A", [{"type": "moon"}], [{"type": "pause"}])
    with pytest.raises(RoutineError, match="1-20"):
        validate_routine("A", [{"type": "leave"}], [])
    with pytest.raises(RoutineError, match="volume"):
        validate_routine("A", [{"type": "leave"}], [{"type": "volume", "value": 500}])
    with pytest.raises(RoutineError, match="http"):
        validate_routine("A", [{"type": "leave"}], [{"type": "http", "url": "ftp://x"}])


def test_parser():
    assert parse_routine_command("run good night") == ("run", "good night")
    assert parse_routine_command("start the morning routine") == ("run", "morning")
    assert parse_routine_command("list my routines") == ("list",)
    assert parse_routine_command("what is the weather") is None


# -- scheduler -------------------------------------------------------------------------
def test_time_trigger_fires_once(rt):
    rid = mk(rt)
    monday = datetime(2026, 6, 1, 22, 0)  # a Monday
    assert monday.weekday() == 0
    rt.automation.tick(monday)
    runs = rt.store.list_runs()
    assert len(runs) == 1 and runs[0]["trigger"] == "time 22:00" and runs[0]["ok"] == 1
    rt.automation.tick(monday)  # same minute: no double fire
    assert len(rt.store.list_runs()) == 1
    assert rt.store.get_routine(rid)["last_fired"] == "2026-06-01 22:00"


def test_time_trigger_respects_days_and_enabled(rt):
    rid = mk(rt, triggers=[{"type": "time", "at": "22:00", "days": [5]}])
    rt.automation.tick(datetime(2026, 6, 1, 22, 0))  # Monday, routine wants Saturday
    assert rt.store.list_runs() == []
    rt.store.update_routine(rid, enabled=0)
    rt.automation.tick(datetime(2026, 6, 6, 22, 0))  # Saturday but disabled
    assert rt.store.list_runs() == []


def test_presence_transitions(rt, monkeypatch):
    mk(rt, name="Welcome", triggers=[{"type": "arrive"}], actions=[{"type": "say", "text": "hi"}])
    mk(rt, name="Bye", triggers=[{"type": "leave"}], actions=[{"type": "say", "text": "bye"}])
    rt.watcher = FakeWatcher(face=False)
    rt.automation.tick()  # baseline: empty, fires nothing
    assert rt.store.list_runs() == [] and rt.automation.home_state() == "away"
    rt.watcher.face = True
    rt.automation.tick()
    assert [r["trigger"] for r in rt.store.list_runs()] == ["arrive"]
    assert rt.automation.home_state() == "home"
    rt.watcher.face = False
    rt.automation.tick()  # gone, but away-delay not reached
    assert len(rt.store.list_runs()) == 1
    rt.automation._empty_since -= 600  # 10 minutes ago
    rt.automation.tick()
    assert [r["trigger"] for r in rt.store.list_runs()] == ["leave", "arrive"]


def test_only_when_gating(rt):
    mk(rt, name="Late", triggers=[{"type": "time", "at": "22:00", "days": [0]}], only_when="away")
    rt.automation._present = True  # someone home
    out = rt.automation.run_routine(1, "manual")
    assert out["skipped"] and "away only" in out["detail"]
    rt.automation._present = None  # unknown (no camera): time routines still run
    out = rt.automation.run_routine(1, "manual")
    assert not out.get("skipped")


def test_next_run(rt):
    rid = mk(rt)
    row = rt.store.get_routine(rid)
    nxt = rt.automation.next_run(row, datetime(2026, 6, 1, 21, 0))
    assert datetime.fromtimestamp(nxt).strftime("%Y-%m-%d %H:%M") == "2026-06-01 22:00"
    nxt = rt.automation.next_run(row, datetime(2026, 6, 1, 23, 0))
    assert datetime.fromtimestamp(nxt).strftime("%Y-%m-%d %H:%M") == "2026-06-02 22:00"


# -- actions -----------------------------------------------------------------------------
def test_all_action_types(rt, monkeypatch):
    import requests

    calls = []
    monkeypatch.setattr(rt.home, "control", lambda did, a, v=None: calls.append(("device", did, a, v)) or "ok")
    monkeypatch.setattr(rt.home, "announce", lambda t, target="", lang="en": calls.append(("announce", t)) or "ok")
    monkeypatch.setattr(rt.orch, "say", lambda t, lang="en": calls.append(("say", t)))
    monkeypatch.setattr(rt.drive, "backup", lambda store: {"files": ["a", "b"]})
    monkeypatch.setattr(requests, "post", lambda *a, **k: type("R", (), {"status_code": 200})())
    rid = mk(rt, actions=[
        {"type": "device", "device_id": 3, "action": "on"},
        {"type": "announce", "text": "hi"},
        {"type": "say", "text": "yo"},
        {"type": "volume", "value": 33},
        {"type": "pause"}, {"type": "resume"},
        {"type": "backup"},
        {"type": "http", "method": "POST", "url": "http://x/hook", "body": "{}"},
    ])
    out = rt.automation.run_routine(rid, "manual")
    assert out["ok"] and rt.s.audio_output_volume == 33 and rt.orch.paused is False
    assert ("device", 3, "on", None) in calls and ("announce", "hi") in calls and ("say", "yo") in calls
    assert "backed up 2 files" in out["detail"] and "http 200" in out["detail"]


def test_action_failures_collected(rt, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("dead")

    monkeypatch.setattr(rt.home, "control", boom)
    rid = mk(rt, actions=[{"type": "device", "device_id": 9, "action": "on"}, {"type": "pause"}])
    out = rt.automation.run_routine(rid, "manual")
    assert out["ok"] is False and "dead" in out["detail"] and rt.orch.paused is True  # second action still ran


def test_run_validation_and_disabled(rt):
    with pytest.raises(RoutineError, match="no such"):
        rt.automation.run_routine(999)
    rid = mk(rt)
    rt.store.update_routine(rid, enabled=0)
    with pytest.raises(RoutineError, match="disabled"):
        rt.automation.run_routine(rid)
    rt.s.automation_enabled = False
    with pytest.raises(RoutineError, match="turned off"):
        rt.automation.run_routine(rid)


def test_engine_thread_lifecycle(rt):
    rt.automation.tick_sec = 0.05
    rt.automation.start()
    rt.automation.stop()
    rt.automation.join(timeout=5)
    assert not rt.automation.is_alive()


# -- voice ---------------------------------------------------------------------------------
def test_voice_run_and_list(rt):
    stub_llm(rt)
    assert "don't have any routines" in rt.orch.handle_utterance("sonku run good night", "en")
    mk(rt)
    mk(rt, name="Morning lights")
    assert "Good night" in rt.orch.handle_utterance("list my routines", "en")
    out = rt.orch.handle_utterance("run good night", "en")
    assert out.startswith("Running Good night") and rt.store.list_runs()[0]["trigger"] == "voice"
    assert rt.orch.handle_utterance("start the movie", "en") == "Sure thing."  # no match -> LLM
    rt.s.automation_enabled = False
    assert "turned off" in rt.orch.handle_utterance("run good night", "en")


# -- API --------------------------------------------------------------------------------------
def test_routines_api(client, rt):
    body = {"name": "Night", "triggers": [{"type": "time", "at": "22:00", "days": [0]}], "actions": [{"type": "pause"}]}
    rid = client.post("/api/routines", auth=AUTH, headers=H, json=body).json()["id"]
    assert client.post("/api/routines", auth=AUTH, headers=H, json={**body, "triggers": []}).status_code == 422
    rows = client.get("/api/routines", auth=AUTH).json()
    assert rows[0]["name"] == "Night" and "next_run" in rows[0]
    assert client.patch(f"/api/routines/{rid}", auth=AUTH, headers=H, json={"enabled": False}).status_code == 200
    assert client.patch("/api/routines/999", auth=AUTH, headers=H, json={"enabled": True}).status_code == 404
    out = client.post(f"/api/routines/{rid}/run", auth=AUTH, headers=H)
    assert out.status_code == 422  # disabled
    client.patch(f"/api/routines/{rid}", auth=AUTH, headers=H, json={"enabled": True})
    assert client.post(f"/api/routines/{rid}/run", auth=AUTH, headers=H).json()["detail"] == "paused listening"
    assert rt.orch.paused is True
    runs = client.get("/api/routines/runs", auth=AUTH).json()
    assert runs[0]["routine_name"] == "Night" and runs[0]["trigger"] == "manual"
    assert client.delete(f"/api/routines/{rid}", auth=AUTH, headers=H).status_code == 200
    assert client.get("/api/routines", auth=AUTH).json() == []
