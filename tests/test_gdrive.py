"""Google Drive backup + speaker-volume quick control (all HTTP is mocked)."""
import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

from app.cloud.gdrive import DriveError, GoogleDrive, build_multipart
from app.web.server import create_app

AUTH = ("admin", "secret")
H = {"X-Sonku": "1"}
REDIRECT = "http://pi:8000/api/gdrive/callback"


class FakeResp:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status

    def json(self):
        return self._payload


def _token_ok(url, data=None, **kw):
    assert "oauth2.googleapis.com" in url
    if url.endswith("/revoke"):
        return FakeResp({})
    return FakeResp({"access_token": "AT", "refresh_token": "RT", "expires_in": 3600})


def _about_ok(method, url, params=None, **kw):
    return FakeResp({"user": {"emailAddress": "ash@example.com"}})


@pytest.fixture()
def drive(rt):
    rt.drive.save_credentials("CID", "CSECRET")
    return rt.drive


@pytest.fixture()
def connected(drive, monkeypatch):
    monkeypatch.setattr("requests.post", _token_ok)
    monkeypatch.setattr("requests.request", _about_ok)
    drive.exchange_code("CODE123", REDIRECT)
    return drive


@pytest.fixture()
def client(rt):
    with TestClient(create_app(rt)) as c:
        yield c


# -- unit: credentials, OAuth, tokens ------------------------------------------
def test_fresh_status_is_disconnected(rt):
    st = rt.drive.status()
    assert st["connected"] is False and st["has_credentials"] is False and st["last_backup"] == 0.0


def test_save_credentials_validates(rt):
    with pytest.raises(DriveError):
        rt.drive.save_credentials("", "x")
    rt.drive.save_credentials("CID", "CSECRET")
    assert rt.drive.has_credentials
    assert (rt.s.data_dir / "gdrive_credentials.json").stat().st_mode & 0o777 == 0o600


def test_auth_url_needs_credentials(rt):
    with pytest.raises(DriveError):
        rt.drive.auth_url(REDIRECT)


def test_auth_url_shape(drive):
    import urllib.parse

    out = drive.auth_url(REDIRECT)
    q = urllib.parse.parse_qs(urllib.parse.urlsplit(out["url"]).query)
    assert q["redirect_uri"] == [REDIRECT] and q["client_id"] == ["CID"]
    assert q["scope"] == ["https://www.googleapis.com/auth/drive.file"]
    assert q["access_type"] == ["offline"] and q["response_type"] == ["code"]
    assert out["state"] in drive._pending


def test_exchange_stores_tokens_and_email(connected):
    assert connected.connected
    assert connected.status()["email"] == "ash@example.com"
    saved = json.loads(connected.token_path.read_text())
    assert saved["refresh_token"] == "RT" and saved["expires_at"] > 0
    assert connected.token_path.stat().st_mode & 0o777 == 0o600


def test_exchange_rejects_unknown_state(drive, monkeypatch):
    monkeypatch.setattr("requests.post", _token_ok)
    with pytest.raises(DriveError):
        drive.exchange_code("CODE", REDIRECT, state="bogus")


def test_exchange_google_refusal(drive, monkeypatch):
    monkeypatch.setattr("requests.post", lambda *a, **k: FakeResp({"error": "invalid_grant"}, status=400))
    with pytest.raises(DriveError, match="refused"):
        drive.exchange_code("BAD", REDIRECT)
    assert not drive.connected


def test_refresh_uses_stored_refresh_token(connected, monkeypatch):
    seen = {}

    def fake_post(url, data=None, **kw):
        seen.update(data)
        return FakeResp({"access_token": "AT2", "expires_in": 3600})

    monkeypatch.setattr("requests.post", fake_post)
    connected.refresh()
    assert seen["grant_type"] == "refresh_token" and seen["refresh_token"] == "RT"
    assert json.loads(connected.token_path.read_text())["access_token"] == "AT2"


def test_expired_access_token_refreshes_on_call(connected, monkeypatch):
    tokens = json.loads(connected.token_path.read_text())
    tokens["expires_at"] = 1.0  # long expired
    connected.token_path.write_text(json.dumps(tokens))
    calls = []
    monkeypatch.setattr("requests.post", lambda *a, **k: (calls.append(1), _token_ok(*a, **k))[1])
    monkeypatch.setattr("requests.request", _about_ok)
    assert connected._access_token() == "AT"
    assert calls  # a refresh happened transparently


def test_multipart_body_shape():
    body = build_multipart({"name": "a.db"}, b"DATA", "application/x-sqlite3", "BND")
    assert body.startswith(b"--BND\r\nContent-Type: application/json")
    assert b'"name": "a.db"' in body and b"\r\n\r\nDATA\r\n--BND--\r\n" in body


# -- unit: backup ---------------------------------------------------------------
def test_backup_uploads_three_files(connected, rt):
    rt.store.add_person("Asha")
    rt.store.add_interaction(1, "en", "hi", "hello", "stub", 5)
    got = []
    connected.ensure_folder = lambda name=None: "FOLDER1"
    connected.upload_bytes = lambda fid, name, data, mime: got.append((fid, name, mime)) or {"name": name}
    out = connected.backup(rt.store)
    assert out["folder"] == rt.s.gdrive_folder_name and len(out["files"]) == 3
    names = [n for _, n, _ in got]
    assert any(n.endswith(".db") for n in names) and any(n.startswith("people-") for n in names)
    assert any(n.startswith("conversations-") for n in names)
    assert connected.status()["last_backup"] > 0


def test_backup_bytes_is_a_valid_database(rt):
    rt.store.add_person("Asha")
    blob = rt.store.backup_bytes()
    assert blob[:16] == b"SQLite format 3\x00"
    import tempfile, os

    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        f.write(blob)
        path = f.name
    try:
        names = [r[0] for r in sqlite3.connect(path).execute("SELECT name FROM people")]
        assert names == ["Asha"]
    finally:
        os.unlink(path)


def test_backup_refused_when_disconnected(rt):
    with pytest.raises(DriveError, match="Not connected"):
        rt.drive.backup(rt.store)


def test_auto_backup_due_logic(connected, rt):
    rt.s.gdrive_auto_backup = False
    assert connected.auto_backup_due() is False
    rt.s.gdrive_auto_backup = True
    assert connected.auto_backup_due() is True  # never backed up
    meta = json.loads(connected.meta_path.read_text()) if connected.meta_path.exists() else {}
    import time

    meta["last_backup"] = time.time()
    connected._save_meta(meta)
    assert connected.auto_backup_due() is False


def test_disconnect_removes_token(connected, monkeypatch):
    monkeypatch.setattr("requests.post", lambda *a, **k: FakeResp({}))
    connected.disconnect()
    assert not connected.connected and not connected.token_path.exists()


def test_maintenance_auto_backup_hook(rt, connected, monkeypatch):
    rt.s.gdrive_auto_backup = True
    done = []
    monkeypatch.setattr(connected, "backup", lambda store: done.append(1) or {"files": ["a", "b", "c"]})
    from app.core.maintenance import Maintenance

    assert Maintenance(rt)._auto_backup() == "uploaded 3 files"
    assert done
    monkeypatch.setattr(connected, "backup", lambda store: (_ for _ in ()).throw(DriveError("down")))
    assert Maintenance(rt)._auto_backup().startswith("failed")


# -- API ------------------------------------------------------------------------
def test_volume_endpoint_sets_and_persists(client, rt):
    r = client.post("/api/audio/volume", auth=AUTH, headers=H, json={"volume": 60})
    assert r.status_code == 200 and r.json() == {"volume": 60}
    assert rt.s.audio_output_volume == 60 and rt.store.get_settings()["audio_output_volume"] == "60"
    assert client.get("/api/status", auth=AUTH).json()["audio"]["volume"] == 60
    assert client.post("/api/audio/volume", auth=AUTH, headers=H, json={"volume": 150}).status_code == 422
    assert client.post("/api/audio/volume", auth=AUTH, headers=H, json={"volume": 40, "test": True}).status_code == 200


def test_gdrive_api_flow(client, rt, monkeypatch):
    assert client.get("/api/gdrive/status", auth=AUTH).json()["connected"] is False
    assert client.post("/api/gdrive/backup", auth=AUTH, headers=H).status_code == 422
    assert client.post("/api/gdrive/auth_url", auth=AUTH, headers=H, json={"redirect_uri": REDIRECT}).status_code == 422
    r = client.post("/api/gdrive/credentials", auth=AUTH, headers=H, json={"client_id": "CID", "client_secret": "CS"})
    assert r.status_code == 200
    url = client.post("/api/gdrive/auth_url", auth=AUTH, headers=H, json={"redirect_uri": REDIRECT}).json()["url"]
    assert "accounts.google.com" in url
    monkeypatch.setattr("requests.post", _token_ok)
    monkeypatch.setattr("requests.request", _about_ok)
    st = client.post("/api/gdrive/exchange", auth=AUTH, headers=H, json={"code": "C", "redirect_uri": REDIRECT}).json()
    assert st["connected"] and st["email"] == "ash@example.com"
    monkeypatch.setattr(GoogleDrive, "backup", lambda self, store: {"folder": "Sonku", "files": ["x.db"]})
    assert client.post("/api/gdrive/backup", auth=AUTH, headers=H).json()["files"] == ["x.db"]
    monkeypatch.setattr(GoogleDrive, "list_files", lambda self, limit=20: [{"name": "x.db"}])
    assert client.get("/api/gdrive/files", auth=AUTH).json() == [{"name": "x.db"}]
    assert client.post("/api/gdrive/disconnect", auth=AUTH, headers=H).status_code == 200
    assert client.get("/api/gdrive/status", auth=AUTH).json()["connected"] is False


def test_gdrive_callback_is_public_but_state_checked(client, rt, monkeypatch):
    assert "expired" in client.get("/api/gdrive/callback?code=C&state=bogus").text  # no auth needed
    rt.drive.save_credentials("CID", "CS")
    state = rt.drive.auth_url(REDIRECT)["state"]
    monkeypatch.setattr("requests.post", _token_ok)
    monkeypatch.setattr("requests.request", _about_ok)
    page = client.get(f"/api/gdrive/callback?code=C&state={state}").text
    assert "connected" in page.lower() and rt.drive.connected
    assert "failed" in client.get("/api/gdrive/callback?error=access_denied").text.lower()


def test_new_settings_are_editable(client, rt):
    r = client.put("/api/settings", auth=AUTH, headers=H, json={
        "gdrive_folder_name": "Family", "gdrive_auto_backup": True, "gdrive_backup_interval_hours": 12})
    assert r.status_code == 200 and rt.s.gdrive_folder_name == "Family" and rt.s.gdrive_auto_backup is True
    assert client.put("/api/settings", auth=AUTH, headers=H, json={"gdrive_folder_name": ""}).status_code == 422
    assert client.put("/api/settings", auth=AUTH, headers=H, json={"gdrive_backup_interval_hours": 0}).status_code == 422
