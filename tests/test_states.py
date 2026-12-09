"""Device-state history: event logging, refresh polling, Q&A voice + API."""
import json

import pytest
from fastapi.testclient import TestClient

from app.smarthome.commands import parse_home_command
from app.web.server import create_app
from tests.test_home import FakeCast, FakeHue, FakeHueBridge
from tests.test_matter import FakeMatter
from tests.test_orchestrator import stub_llm

AUTH = ("admin", "secret")
H = {"X-Sonku": "1"}


@pytest.fixture()
def shome(rt):
    from app.smarthome.manager import HomeManager
    FakeHueBridge.pressed = False
    FakeHueBridge.states = {}
    rt.home = HomeManager(rt.s, rt.store, cast=FakeCast(), hue=FakeHue(), matter=FakeMatter())
    rt.home.hue_path.write_text(json.dumps({"bridge_ip": "192.168.1.20", "username": "USER1"}))
    return rt.home


@pytest.fixture()
def client(rt):
    with TestClient(create_app(rt)) as c:
        yield c


def seed_hue(rt):
    return rt.store.add_device("Bedroom Light", "hue", "light", room="Bedroom", address="1",
                               extra=json.dumps({"bridge_ip": "192.168.1.20"}))


# -- parser --------------------------------------------------------------------------
@pytest.mark.parametrize("text,action,target,want", [
    ("did i leave the bedroom light on", "ask", "bedroom light", "on"),
    ("is the tv on", "ask", "tv", "on"),
    ("is the hall light still off?", "ask", "hall light", "off"),
    ("what's on", "list", "", "on"),
    ("what did i leave on in the bedroom", "list", "bedroom", "on"),
    ("when did the bedroom light turn on", "when", "bedroom light", "on"),
])
def test_state_parser(text, action, target, want):
    cmd = parse_home_command(text)
    assert cmd is not None and (cmd.kind, cmd.action, cmd.target, cmd.value) == ("state", action, target, want)


@pytest.mark.parametrize("text", ["is the meeting on zoom", "is it going to rain", "turn on the light"])
def test_state_parser_no_hijack(text):
    cmd = parse_home_command(text)
    assert cmd is None or cmd.kind != "state" or text == "turn on the light" and cmd.kind == "power"


def test_is_tv_on_asks_does_not_act(shome, rt):
    shome.scan_casts()
    cmd = parse_home_command("is the living room tv on")
    assert (cmd.kind, cmd.action) == ("state", "ask")
    assert not shome.cast.calls  # parsing alone touches nothing


# -- logging + refresh ------------------------------------------------------------------
def test_control_logs_events(shome, rt):
    did = seed_hue(rt)
    shome.control(did, "on")
    shome.control(did, "brightness", 40)
    hist = rt.store.device_history(did)
    assert [(h["on_state"], h["bri"]) for h in hist] == [(1, 40), (1, None)]
    assert rt.store.get_device_states()[did]["bri"] == 40


def test_refresh_baseline_silent(shome, rt):
    did = seed_hue(rt)
    out = shome.refresh_states()  # first sighting sets state, logs no event
    assert out == {"updated": 1, "changes": []} and rt.store.device_history(did) == []
    assert rt.store.get_device_states()[did]["on"] == 0


def test_refresh_detects_flip(shome, rt, monkeypatch):
    did = seed_hue(rt)
    shome.refresh_states()
    states = {"1": {"name": "Bedroom Light", "on": False, "bri": 80, "reachable": True}}

    class FlipBridge(FakeHueBridge):
        def lights(self):
            return states

    monkeypatch.setattr(shome.hue, "HueBridge", FlipBridge)
    states["1"]["on"] = True  # someone flipped it in the Google Home app
    out = shome.refresh_states()
    assert out["changes"] == ["Bedroom Light"]
    ev = rt.store.device_history(did)[0]
    assert (ev["on_state"], ev["source"]) == (1, "poll")


# -- Q&A -----------------------------------------------------------------------------------
def test_ask_live_and_tv(shome, rt):
    did = seed_hue(rt)
    assert "No, Bedroom Light is off." in shome.execute(parse_home_command("is the bedroom light on"), "en")
    shome.control(did, "on")
    out = shome.execute(parse_home_command("did i leave the bedroom light on"), "en")
    assert out == "Yes, Bedroom Light is on (80%)."
    shome.scan_casts()
    out = shome.execute(parse_home_command("is the living room tv on"), "en")
    assert "No, Living Room TV is off." in out  # fake reports IDLE


def test_ask_stale_and_never(shome, rt):
    did = seed_hue(rt)
    shome.hue_path.write_text(json.dumps({}))  # unpaired: live reads fail
    out = shome.execute(parse_home_command("is the bedroom light on"), "en")
    assert "haven't seen" in out  # and nothing known yet
    rt.store.set_device_state(did, True, 70, "sonku")
    out = shome.execute(parse_home_command("is the bedroom light on"), "en")
    assert "Last I checked" in out and "was on" in out


def test_list_and_when(shome, rt):
    seed_hue(rt)
    rt.store.add_device("Hall Light", "hue", "light", room="Hall", address="2",
                        extra=json.dumps({"bridge_ip": "192.168.1.20"}))
    out = shome.execute(parse_home_command("what's on"), "en")
    assert "Hall Light" in out and "Bedroom Light" not in out  # fake: hall on, bedroom off
    assert "didn't check the TVs" not in out  # no TVs registered
    out = shome.execute(parse_home_command("when did the hall light turn on"), "en")
    assert "no record" in out.lower() and "currently on" in out
    shome.control(1, "on")
    out = shome.execute(parse_home_command("when did the bedroom light turn on"), "en")
    assert "turned on just now — from here" in out
    out = shome.execute(parse_home_command("what's off in the hall"), "en")
    assert "Hall Light" not in out  # hall light is on


def test_voice_state_flow(shome, rt):
    stub_llm(rt)
    seed_hue(rt)
    assert "No, Bedroom Light is off." in rt.orch.handle_utterance("sonku is the bedroom light on", "en")
    assert "don't know a device" in rt.orch.handle_utterance("when did the toaster turn on", "en")


# -- API --------------------------------------------------------------------------------------
def test_states_api(shome, client, rt):
    did = seed_hue(rt)
    rows = client.get("/api/home/states", auth=AUTH).json()
    assert rows[0]["id"] == did and rows[0]["on"] is None
    out = client.post("/api/home/states/refresh", auth=AUTH, headers=H).json()
    assert out["updated"] == 1
    rows = client.get("/api/home/states", auth=AUTH).json()
    assert rows[0]["on"] is False  # fake bridge: bedroom starts off
