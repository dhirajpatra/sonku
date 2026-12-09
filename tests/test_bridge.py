"""Matter bridge sidecar link: status (live + pairing.json fallback), QR, voice."""
import json

import pytest
from fastapi.testclient import TestClient

from app.smarthome.commands import parse_home_command
from app.web.server import create_app

AUTH = ("admin", "secret")
H = {"X-Sonku": "1"}
LIVE = {"running": True, "ble": True, "commissioned": False, "fabrics": 0,
        "manual": "34970112332", "manualDisplay": "3497-011-2332",
        "qr": "MT:Y.K90GSY00KA0648G00", "port": 5541}


class FakeResp:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status

    def json(self):
        return self._payload


@pytest.fixture()
def client(rt):
    with TestClient(create_app(rt)) as c:
        yield c


def test_bridge_status_live(rt, monkeypatch):
    import requests

    monkeypatch.setattr(requests, "get", lambda *a, **k: FakeResp(LIVE))
    st = rt.home.bridge_status()
    assert st["running"] and st["manualDisplay"] == "3497-011-2332" and st["qr"].startswith("MT:")


def test_bridge_status_falls_back_to_pairing_file(rt, monkeypatch, tmp_path):
    import requests

    def boom(*a, **k):
        raise requests.ConnectionError("down")

    monkeypatch.setattr(requests, "get", boom)
    f = tmp_path / "pairing.json"
    f.write_text(json.dumps(LIVE))
    monkeypatch.setattr(rt.home, "bridge_pairing_path", lambda: f)
    st = rt.home.bridge_status()
    assert st["running"] is False and st["manualDisplay"] == "3497-011-2332" and st["qr"].startswith("MT:")


def test_bridge_status_down_no_file(rt, monkeypatch, tmp_path):
    import requests

    monkeypatch.setattr(requests, "get", lambda *a, **k: (_ for _ in ()).throw(requests.ConnectionError("down")))
    monkeypatch.setattr(rt.home, "bridge_pairing_path", lambda: tmp_path / "missing.json")
    st = rt.home.bridge_status()
    assert st["running"] is False and st["manual"] == ""


def test_bridge_api_and_qr(client, rt, monkeypatch, tmp_path):
    import requests

    monkeypatch.setattr(requests, "get", lambda *a, **k: FakeResp(LIVE))
    out = client.get("/api/home/bridge", auth=AUTH).json()
    assert out["running"] and out["ble"] and out["commissioned"] is False
    png = tmp_path / "pairing.png"
    png.write_bytes(b"\x89PNG-fake")
    monkeypatch.setattr(rt.home, "bridge_qr_path", lambda: png)
    r = client.get("/api/home/bridge/qr", auth=AUTH)
    assert r.status_code == 200 and r.content == b"\x89PNG-fake" and "image/png" in r.headers["content-type"]
    monkeypatch.setattr(rt.home, "bridge_qr_path", lambda: tmp_path / "missing.png")
    assert client.get("/api/home/bridge/qr", auth=AUTH).status_code == 404


def test_bridge_parser():
    assert parse_home_command("pair with google home").kind == "bridge"
    assert parse_home_command("add me to google home").kind == "bridge"
    assert parse_home_command("show me the pairing code").kind == "bridge"
    assert parse_home_command("connect to google home").kind == "scan"  # still finds Cast devices
    assert parse_home_command("pair matter device").kind == "matter"


def test_voice_bridge_flows(rt, monkeypatch):
    from tests.test_orchestrator import stub_llm
    calls = stub_llm(rt)
    monkeypatch.setattr(rt.home, "bridge_status", lambda: {**LIVE, "running": False, "commissioned": False})
    assert "isn't running" in rt.orch.handle_utterance("sonku pair with google home", "en")
    monkeypatch.setattr(rt.home, "bridge_status", lambda: LIVE)
    assert "scan the QR" in rt.orch.handle_utterance("show me the pairing code", "en")
    monkeypatch.setattr(rt.home, "bridge_status", lambda: {**LIVE, "commissioned": True, "fabrics": 1})
    assert "already in your Google Home" in rt.orch.handle_utterance("add me to google home", "en")
    assert not calls
