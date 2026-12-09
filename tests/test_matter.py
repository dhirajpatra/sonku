"""Matter controller: pairing, control, voice, API (fake Matter server)."""
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.smarthome import HomeError
from app.smarthome.commands import parse_home_command, spoken_digits
from app.smarthome.manager import HomeManager
from app.smarthome.matter_driver import MatterError, commission_route, summarize_node
from app.web.server import create_app
from tests.test_home import FakeCast, FakeHue, FakeHueBridge

AUTH = ("admin", "secret")
H = {"X-Sonku": "1"}


class FakeMatter:
    def __init__(self, url="ws://localhost:5580/ws"):
        self.url = url
        self.calls = []
        self.down = False
        self.nodes_list = [{"node_id": 1, "name": "Bedside Lamp", "available": True,
                            "endpoints": [{"id": 1, "kind": "light", "dimmable": True}]}]
        self.states = {(1, 1): {"on": False, "bri": 80}}

    def _check(self):
        if self.down:
            raise HomeError("cannot reach the Matter server")

    def nodes(self):
        self._check()
        return [dict(n) for n in self.nodes_list]

    def commission(self, code):
        self._check()
        self.calls.append(("commission", code))
        if code != "12345678901":
            raise HomeError("pairing failed: bad code")
        return dict(self.nodes_list[0])

    def set_onoff(self, node_id, endpoint, on):
        self._check()
        self.calls.append(("onoff", node_id, endpoint, on))
        self.states[(node_id, endpoint)]["on"] = on

    def toggle(self, node_id, endpoint):
        self._check()
        self.calls.append(("toggle", node_id, endpoint))

    def set_brightness(self, node_id, endpoint, pct):
        self._check()
        self.calls.append(("bri", node_id, endpoint, pct))
        self.states[(node_id, endpoint)]["bri"] = pct

    def state(self, node_id, endpoint):
        self._check()
        return dict(self.states[(node_id, endpoint)])

    def remove(self, node_id):
        self.calls.append(("remove", node_id))

    def close(self):
        self.calls.append(("close",))


@pytest.fixture()
def mhome(rt):
    FakeHueBridge.pressed = False
    rt.home = HomeManager(rt.s, rt.store, cast=FakeCast(), hue=FakeHue(), matter=FakeMatter())
    return rt.home


@pytest.fixture()
def client(rt):
    with TestClient(create_app(rt)) as c:
        yield c


# -- driver helpers ------------------------------------------------------------------
def test_commission_route():
    assert commission_route("1234-567-8901") == ("pin", "12345678901")
    assert commission_route("MT:ABCDEF") == ("code", "MT:ABCDEF")
    with pytest.raises(MatterError):
        commission_route("   ")


def test_summarize_node_classifies_endpoints():
    from matter_server.client.models import device_types as dt

    def ep(eid, types, onoff=True, level=False):
        return SimpleNamespace(endpoint_id=eid, device_types=set(types),
                               has_cluster=lambda c, _o=onoff, _l=level: "LevelControl" in str(c) and _l or "OnOff" in str(c) and _o)

    node = SimpleNamespace(node_id=7, name="Strip", available=True, endpoints={
        0: ep(0, {dt.RootNode}),
        1: ep(1, {dt.DimmableLight}),
        2: ep(2, {dt.OnOffPlugInUnit}),
        3: ep(3, {dt.OnOffSensor}, onoff=False),
    })
    out = summarize_node(node)
    assert out["name"] == "Strip" and [(e["id"], e["kind"]) for e in out["endpoints"]] == [(1, "light"), (2, "switch")]
    assert out["endpoints"][0]["dimmable"] is True


def test_spoken_digits():
    assert spoken_digits("one two three") == "123"
    assert spoken_digits("pair matter 1234 567 8901") == "12345678901"


def test_parser_matter():
    cmd = parse_home_command("pair matter device")
    assert (cmd.kind, cmd.value) == ("matter", None)
    cmd = parse_home_command("connect matter 1234 567 8901 please")
    assert (cmd.kind, cmd.value) == ("matter", "12345678901")
    assert parse_home_command("what is matter") is None


# -- manager ----------------------------------------------------------------------------
def test_pair_matter_imports(mhome, rt):
    out = mhome.pair_matter("12345678901")
    assert out == {"node_id": 1, "devices": ["Bedside Lamp"]}
    row = rt.store.find_device("matter", "1:1")
    assert row["kind"] == "light" and mhome.status()["matter"]["connected"] is True
    with pytest.raises(HomeError, match="bad code"):
        mhome.pair_matter("00000000000")


def test_matter_control(mhome, rt):
    did = rt.store.add_device("Bedside Lamp", "matter", "light", address="1:1")
    assert mhome.control(did, "on") == "Bedside Lamp on"
    assert mhome.control(did, "brightness", 30) == "Bedside Lamp brightness 30%"
    assert ("bri", 1, 1, 30) in mhome._matter.calls
    assert mhome.control(did, "toggle") == "Bedside Lamp off"  # was switched on above, toggles back
    plug = rt.store.add_device("Plug", "matter", "switch", address="1:1")
    with pytest.raises(HomeError, match="cannot be dimmed"):
        mhome.control(plug, "brightness", 50)
    bad = rt.store.add_device("Bad", "matter", "light", address="nope")
    with pytest.raises(HomeError, match="bad Matter address"):
        mhome.control(bad, "on")


def test_matter_server_save_and_status(mhome):
    assert mhome.matter_url() == "ws://localhost:5580/ws"
    assert mhome.save_matter_server("ws://pi:5580/ws") == "ws://pi:5580/ws"
    assert mhome.matter_url() == "ws://pi:5580/ws"
    with pytest.raises(HomeError, match="ws://"):
        mhome.save_matter_server("http://x")
    st = mhome.status()["matter"]
    assert st["available"] and st["server"] == "ws://pi:5580/ws" and st["connected"] is False


def test_matter_down_friendly(mhome):
    mhome._matter.down = True
    with pytest.raises(HomeError, match="cannot reach"):
        mhome.matter_nodes()


# -- voice ---------------------------------------------------------------------------------
def test_voice_matter_pair_and_control(mhome, rt):
    from tests.test_orchestrator import stub_llm
    calls = stub_llm(rt)
    assert "11-digit" in rt.orch.handle_utterance("sonku pair matter device", "en")
    assert "Bedside Lamp" in rt.orch.handle_utterance("pair matter 1234 567 8901", "en")
    assert rt.orch.handle_utterance("turn on bedside lamp", "en") == "Bedside Lamp on"
    assert not calls


def test_voice_matter_bad_code(mhome, rt):
    from tests.test_orchestrator import stub_llm
    stub_llm(rt)
    rt.orch.handle_utterance("sonku hello", "en")
    assert "didn't work" in rt.orch.handle_utterance("pair matter 0000 000 0000", "en")


# -- API -------------------------------------------------------------------------------------
def test_matter_api(mhome, client):
    out = client.get("/api/home/matter", auth=AUTH).json()
    assert out["connected"] and out["nodes"][0]["name"] == "Bedside Lamp"
    out = client.post("/api/home/matter/pair", auth=AUTH, headers=H, json={"code": "12345678901"}).json()
    assert out["devices"] == ["Bedside Lamp"]
    assert client.post("/api/home/matter/pair", auth=AUTH, headers=H, json={"code": "1"}).status_code == 422
    mhome._matter.down = True
    out = client.get("/api/home/matter", auth=AUTH).json()
    assert out["connected"] is False and "cannot reach" in out["error"]
    mhome._matter.down = False
    assert client.post("/api/home/matter/server", auth=AUTH, headers=H, json={"url": "ws://pi:5580/ws"}).json() == {
        "server_url": "ws://pi:5580/ws"}
    assert client.post("/api/home/matter/server", auth=AUTH, headers=H, json={"url": "nope"}).status_code == 422
