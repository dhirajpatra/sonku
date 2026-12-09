"""Smart home: voice parser, manager (fake drivers), orchestrator hook, Home API."""
import json

import pytest
from fastapi.testclient import TestClient

from app.smarthome import HomeError
from app.smarthome.commands import parse_home_command
from app.smarthome.hue_driver import HueError, NeedLinkButton
from app.smarthome.manager import HomeManager
from app.web.server import create_app

AUTH = ("admin", "secret")
H = {"X-Sonku": "1"}


class FakeCast:
    def __init__(self):
        self.calls = []
        self.found = [
            {"name": "Living Room TV", "uuid": "uuid-tv", "host": "192.168.1.10", "model": "Chromecast", "kind": "tv"},
            {"name": "Kitchen Speaker", "uuid": "uuid-sp", "host": "192.168.1.11", "model": "Google Home", "kind": "speaker"},
        ]
        self.installed = True

    def available(self):
        return self.installed

    def discover(self, timeout=5):
        if not self.installed:
            raise HomeError("not installed")
        return [dict(d) for d in self.found]

    def set_volume(self, host, uid, name, model, level):
        self.calls.append(("volume", name, level))

    def volume_step(self, host, uid, name, model, up):
        self.calls.append(("step", name, up))

    def set_muted(self, host, uid, name, model, muted):
        self.calls.append(("muted", name, muted))

    def media(self, host, uid, name, model, op):
        self.calls.append(("media", name, op))

    def play_url(self, host, uid, name, model, url, mime, title="Sonku"):
        self.calls.append(("play", name, url))

    def quit_app(self, host, uid, name, model):
        self.calls.append(("quit", name))

    def get_status(self, host, uid, name, model):
        return {"volume": 50, "muted": False, "app": "", "player": "IDLE"}


class FakeHueBridge:
    pressed = False
    states = {}
    _BASE = {"1": {"name": "Bedroom Light", "on": False, "bri": 80},
             "2": {"name": "Hall Light", "on": True, "bri": 60}}

    def __init__(self, ip, username=None):
        self.ip, self.username = ip, username

    def pair(self):
        if not FakeHueBridge.pressed:
            raise NeedLinkButton("press the button")
        self.username = "USER1"
        return "USER1"

    def lights(self):
        if not self.username:
            raise HueError("unauthorized")
        out = {}
        for lid, info in FakeHueBridge._BASE.items():
            st = FakeHueBridge.states.get(lid, {})
            out[lid] = {"name": info["name"],
                        "on": st["on"] if st.get("on") is not None else info["on"],
                        "bri": st["bri"] if st.get("bri") is not None else info["bri"],
                        "reachable": True}
        return out

    def set_state(self, lid, on=None, bri01=None):
        FakeHueBridge.states[lid] = {"on": on, "bri": bri01}


class FakeHue:
    HueBridge = FakeHueBridge
    bridges = [{"id": "b1", "ip": "192.168.1.20"}]

    def discover_bridges(self):
        return list(self.bridges)


@pytest.fixture()
def home(rt):
    FakeHueBridge.pressed = False
    FakeHueBridge.states = {}
    rt.home = HomeManager(rt.s, rt.store, cast=FakeCast(), hue=FakeHue())
    return rt.home


@pytest.fixture()
def client(rt):
    with TestClient(create_app(rt)) as c:
        yield c


def seed_hue(rt):
    return rt.store.add_device("Bedroom Light", "hue", "light", room="Bedroom", address="1",
                               extra=json.dumps({"bridge_ip": "192.168.1.20"}))


# -- parser --------------------------------------------------------------------
@pytest.mark.parametrize("text,kind,action,target", [
    ("turn on the bedroom light", "power", "on", "bedroom light"),
    ("switch off kitchen lamp", "power", "off", "kitchen lamp"),
    ("turn the tv off", "power", "off", "tv"),
    ("lights off", "power", "off", "lights"),
    ("toggle the hall light", "power", "toggle", "hall light"),
    ("set bedroom light brightness to 50", "brightness", "set", "bedroom light"),
    ("dim the hall light", "brightness", "down", "hall light"),
    ("set tv volume to 30", "volume", "set", ""),
    ("volume 40 on kitchen speaker", "volume", "set", "kitchen speaker"),
    ("louder on living room tv", "volume", "up", "living room tv"),
    ("mute the kitchen speaker", "mute", "mute", "kitchen speaker"),
    ("pause the tv", "media", "pause", "tv"),
    ("stop", "media", "stop", ""),
    ("open youtube on tv", "app", "youtube", "tv"),
    ("announce dinner is ready", "announce", "say", ""),
    ("list my devices", "list", "devices", ""),
    ("what can you control", "help", "home", ""),
    ("connect to google home", "scan", "cast", ""),
    ("scan for devices", "scan", "cast", ""),
    ("pair my lights", "hue", "pair", ""),
    ("connect hue bridge", "hue", "pair", ""),
])
def test_parser_commands(text, kind, action, target):
    cmd = parse_home_command(text)
    assert cmd is not None, text
    assert (cmd.kind, cmd.action, cmd.target) == (kind, action, target), text


def test_parser_values_and_scope():
    assert parse_home_command("set bedroom light brightness to 50").value == 50
    assert parse_home_command("set tv volume to 30").value == 30
    all_off = parse_home_command("turn off everything")
    assert (all_off.kind, all_off.action, all_off.all) == ("power", "off", True)
    play = parse_home_command("play https://x/y.mp3 on kitchen speaker")
    assert (play.kind, play.value) == ("play", "https://x/y.mp3") and "kitchen" in play.target
    ann = parse_home_command("announce dinner is ready on kitchen speaker")
    assert ann.value == "dinner is ready" and ann.target == "kitchen speaker"


@pytest.mark.parametrize("text", ["what is the weather", "tell me a joke", "play", "turn on", "remember my family"])
def test_parser_ignores_non_commands(text):
    assert parse_home_command(text) is None or parse_home_command(text).kind in ("power",)


def test_parser_bare_vague_is_none():
    assert parse_home_command("play") is None
    assert parse_home_command("what is two plus two") is None


# -- resolution ------------------------------------------------------------------
def test_resolve_exact_room_and_fuzzy(home, rt):
    seed_hue(rt)
    rt.store.add_device("Living Room TV", "cast", "tv", room="Living Room", address="uuid-tv")
    assert [d["name"] for d in home.resolve("bedroom light")] == ["Bedroom Light"]
    assert [d["name"] for d in home.resolve("bedroom lamp")] == ["Bedroom Light"]  # room + kind
    assert [d["name"] for d in home.resolve("bedroom lite")] == ["Bedroom Light"]  # fuzzy
    assert home.resolve("toaster") == []


# -- manager ---------------------------------------------------------------------
def test_scan_adds_and_refreshes(home, rt):
    out = home.scan_casts()
    assert out["added"] == ["Living Room TV", "Kitchen Speaker"]
    assert rt.store.find_device("cast", "uuid-tv")["kind"] == "tv"
    home.cast.found[0]["host"] = "192.168.1.99"  # DHCP moved it
    out = home.scan_casts()
    assert out["added"] == [] and json.loads(rt.store.find_device("cast", "uuid-tv")["extra"])["host"] == "192.168.1.99"


def test_hue_control(home, rt):
    rt.home.hue_path.write_text(json.dumps({"bridge_ip": "192.168.1.20", "username": "USER1"}))
    did = seed_hue(rt)
    assert "on" in home.control(did, "on") and FakeHueBridge.states["1"]["on"] is True
    assert "50%" in home.control(did, "brightness", 50) and FakeHueBridge.states["1"]["bri"] == 50
    assert home.control(did, "toggle") == "Bedroom Light on"  # fake starts off, so toggle wakes it


def test_hue_control_needs_pairing(home, rt):
    did = seed_hue(rt)
    with pytest.raises(HomeError, match="not paired"):
        home.control(did, "on")


def test_cast_control(home, rt):
    did = rt.store.add_device("Living Room TV", "cast", "tv", address="uuid-tv",
                              extra=json.dumps({"host": "192.168.1.10", "model": "Chromecast"}))
    assert "50%" in home.control(did, "volume", 50)
    assert ("volume", "Living Room TV", 0.5) in home.cast.calls
    assert "pause" in home.control(did, "pause")
    assert "playing" in home.control(did, "play_url", "https://x/y.mp3")
    assert "stopped" in home.control(did, "off")
    with pytest.raises(HomeError, match="can't switch"):
        home.control(did, "on")


def test_announce_all_and_targeted(home, rt, monkeypatch):
    monkeypatch.setattr(HomeManager, "_tts_bytes", lambda self, t, lang: b"MP3")
    home.scan_casts()
    out = home.announce("dinner is ready", lang="en")
    assert "Kitchen Speaker" in out
    plays = [c for c in home.cast.calls if c[0] == "play"]
    assert len(plays) == 1 and plays[0][2].endswith(".mp3") and plays[0][2].startswith("http")
    token = plays[0][2].rsplit("/", 1)[1][:-4]
    assert home.get_media(token) == b"MP3"
    out = home.announce("hi", target="Kitchen Speaker")
    assert "Kitchen Speaker" in out
    with pytest.raises(HomeError, match="unknown-speaker"):
        home.announce("hi", target="Toaster")


def test_execute_groups_and_fallthrough(home, rt):
    rt.home.hue_path.write_text(json.dumps({"bridge_ip": "192.168.1.20", "username": "USER1"}))
    seed_hue(rt)
    from app.smarthome.commands import Command
    out = home.execute(Command("power", "off", "", None, True), "en")
    assert "Bedroom Light off" in out
    assert home.execute(Command("power", "on", "toaster"), "en").startswith("I don't know")
    assert home.execute(Command("power", "on", ""), "en") is None  # bare: too vague
    assert home.execute(Command("media", "stop", ""), "en") is None  # no media device: chat


def test_hue_quick_flows(home, rt):
    reply, needs = home.hue_quick("en")
    assert needs is True and reply == "" and home.pending_hue_ip == "192.168.1.20"
    reply, paired = home.hue_button_done("en")  # button still not pressed
    assert paired is False and "button" in reply
    FakeHueBridge.pressed = True
    reply, paired = home.hue_button_done("en")
    assert paired is True and "2 lights" in reply
    assert rt.store.find_device("hue", "1")["name"] == "Bedroom Light"
    reply, needs = home.hue_quick("en")  # second time: instant, already paired
    assert needs is False and "2 lights" in reply


def test_webhook_token_lifecycle(home):
    t1 = home.webhook_token()
    assert home.check_token(t1) and not home.check_token("nope") and not home.check_token("")
    assert home.token_path.stat().st_mode & 0o777 == 0o600
    t2 = home.rotate_token()
    assert t2 != t1 and home.check_token(t2) and not home.check_token(t1)


def test_status_shape(home):
    st = home.status()
    assert st["enabled"] and st["cast_available"] and st["by_kind"]["tv"] == 0 and st["hue"] == {"paired": False, "bridge_ip": ""}


# -- voice -------------------------------------------------------------------------
def test_voice_command_skips_llm(home, rt):
    from tests.test_orchestrator import stub_llm
    rt.home.hue_path.write_text(json.dumps({"bridge_ip": "192.168.1.20", "username": "USER1"}))
    seed_hue(rt)
    calls = stub_llm(rt)
    reply = rt.orch.handle_utterance("sonku turn on bedroom light", "en")
    assert reply == "Bedroom Light on" and not calls
    assert rt.store.list_interactions(1)[0]["backend"] == "home"


def test_voice_unknown_device_and_non_command(home, rt):
    from tests.test_orchestrator import stub_llm
    calls = stub_llm(rt)
    assert "don't know any smart devices" in rt.orch.handle_utterance("sonku turn on the toaster", "en")
    assert not calls
    assert rt.orch.handle_utterance("tell me a joke", "en") == "Sure thing." and len(calls) == 1


def test_voice_scan_and_list(home, rt):
    from tests.test_orchestrator import stub_llm
    stub_llm(rt)
    reply = rt.orch.handle_utterance("sonku connect to google home", "en")
    assert "Living Room TV" in reply and "Kitchen Speaker" in reply
    assert "Living Room TV" in rt.orch.handle_utterance("list my devices", "en")


def test_voice_hue_link_dialogue(home, rt):
    from tests.test_orchestrator import stub_llm
    stub_llm(rt)
    rt.orch.handle_utterance("sonku pair my lights", "en")
    assert rt.orch.session.stage == "await_hue_link"
    rt.orch.handle_utterance("blah blah", "en")  # unrelated: re-prompted, still staged
    assert rt.orch.session.stage == "await_hue_link"
    FakeHueBridge.pressed = True
    rt.orch.handle_utterance("done", "en")
    assert rt.orch.session.stage == "chat" and rt.store.find_device("hue", "1")


def test_voice_hue_cancel(home, rt):
    from tests.test_orchestrator import stub_llm
    stub_llm(rt)
    rt.orch.handle_utterance("sonku pair my lights", "en")
    rt.orch.handle_utterance("cancel", "en")
    assert rt.orch.session.stage == "chat" and home.pending_hue_ip == ""


def test_voice_disabled_home(rt):
    from tests.test_orchestrator import stub_llm
    rt.s.home_enabled = False
    calls = stub_llm(rt)
    assert "turned off" in rt.orch.handle_utterance("sonku turn on the light", "en")
    assert not calls


# -- API ----------------------------------------------------------------------------
def test_home_api_crud_and_action(home, client, rt):
    rt.home.hue_path.write_text(json.dumps({"bridge_ip": "192.168.1.20", "username": "USER1"}))
    assert client.get("/api/home/status", auth=AUTH).json()["devices"] == 0
    r = client.post("/api/home/devices", auth=AUTH, headers=H,
                    json={"name": "Bedroom Light", "driver": "hue", "kind": "light", "room": "Bedroom", "address": "1"})
    did = r.json()["id"]
    assert client.get("/api/home/devices", auth=AUTH).json()[0]["room"] == "Bedroom"
    assert client.patch(f"/api/home/devices/{did}", auth=AUTH, headers=H, json={"room": "Den"}).status_code == 200
    assert client.patch("/api/home/devices/999", auth=AUTH, headers=H, json={"room": "x"}).status_code == 404
    out = client.post(f"/api/home/devices/{did}/action", auth=AUTH, headers=H, json={"action": "on"}).json()
    assert out == {"result": "Bedroom Light on"}
    assert client.post(f"/api/home/devices/{did}/action", auth=AUTH, headers=H, json={"action": "frobnicate"}).status_code == 422
    assert client.post("/api/home/devices/999/action", auth=AUTH, headers=H, json={"action": "on"}).status_code == 404
    assert client.delete(f"/api/home/devices/{did}", auth=AUTH, headers=H).status_code == 200
    assert client.get("/api/home/devices", auth=AUTH).json() == []


def test_home_api_scan_announce_hue(home, client, rt, monkeypatch):
    monkeypatch.setattr(HomeManager, "_tts_bytes", lambda self, t, lang: b"MP3")
    out = client.post("/api/home/scan", auth=AUTH, headers=H).json()
    assert out["added"] == ["Living Room TV", "Kitchen Speaker"]
    out = client.post("/api/home/announce", auth=AUTH, headers=H, json={"text": "hi all"}).json()
    assert "Kitchen Speaker" in out["result"]
    assert client.get("/api/home/hue/bridges", auth=AUTH).json()["found"][0]["ip"] == "192.168.1.20"
    out = client.post("/api/home/hue/pair", auth=AUTH, headers=H, json={}).json()
    assert out == {"need_button": True, "bridge_ip": "192.168.1.20"}
    FakeHueBridge.pressed = True
    out = client.post("/api/home/hue/pair", auth=AUTH, headers=H, json={"bridge_ip": "192.168.1.20"}).json()
    assert out["paired"] is True and len(out["lights"]) == 2


def test_home_api_token(home, client):
    t1 = client.get("/api/home/token", auth=AUTH).json()
    assert t1["path"] == "/api/home/hook" and len(t1["token"]) > 20
    t2 = client.post("/api/home/token/rotate", auth=AUTH, headers=H).json()["token"]
    assert t2 != t1["token"]


def test_hook_command_llm_and_auth(home, client, rt):
    rt.router.reply_stream = lambda *a, **k: iter(["Pong."])
    assert client.post("/api/home/hook", json={"text": "hi"}).status_code == 401
    bad = {"Authorization": "Bearer nope"}
    assert client.post("/api/home/hook", headers=bad, json={"text": "hi"}).status_code == 401
    token = rt.home.webhook_token()
    good = {"Authorization": f"Bearer {token}"}
    out = client.post("/api/home/hook", headers=good, json={"text": "list my devices"}).json()
    assert out["command"] is True and "don't know any" in out["reply"]
    out = client.post("/api/home/hook", headers=good, json={"text": "tell me a joke"}).json()
    assert out == {"reply": "Pong.", "command": False}
    rt.s.home_enabled = False
    assert client.post("/api/home/hook", headers=good, json={"text": "hi"}).status_code == 503


def test_home_media_serving(home, client):
    token = home.publish_media(b"MP3BYTES")
    r = client.get(f"/home-media/{token}.mp3")
    assert r.status_code == 200 and r.content == b"MP3BYTES" and "audio/mpeg" in r.headers["content-type"]
    assert client.get("/home-media/bogus.mp3").status_code == 404


def test_home_settings_editable(home, client, rt):
    r = client.put("/api/settings", auth=AUTH, headers=H, json={"home_announce_volume": 42, "home_enabled": False})
    assert r.status_code == 200 and rt.s.home_announce_volume == 42 and rt.s.home_enabled is False
    assert client.put("/api/settings", auth=AUTH, headers=H, json={"home_announce_volume": 101}).status_code == 422
