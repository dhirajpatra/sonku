"""Optional Google Drive backup for data sharing and online safekeeping.

Uses only ``requests`` (no google-api-client, to stay light on the Pi) against the
Drive v3 REST API with the narrow ``drive.file`` scope: Sonku can only see files
it created itself, never the user's whole Drive.

Flow (all from the admin panel, no restart needed):
  1. Admin pastes the OAuth Client ID + secret from Google Cloud Console
     (APIs & Services -> Credentials -> OAuth client, Drive API enabled).
  2. Admin opens the generated Google sign-in link, approves, and is sent back
     to Sonku (or pastes the shown code manually for "Desktop app" clients).
  3. "Backup now" uploads a database snapshot plus people/conversations JSON
     into a "Sonku" folder; auto-backup can repeat that daily.
"""
from __future__ import annotations

import json
import logging
import os
import secrets
import time
import urllib.parse
from datetime import datetime, timezone

import requests

from app.config import Settings

log = logging.getLogger("sonku.gdrive")

AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
REVOKE_URL = "https://oauth2.googleapis.com/revoke"
DRIVE_URL = "https://www.googleapis.com/drive/v3"
UPLOAD_URL = "https://www.googleapis.com/upload/drive/v3/files"
SCOPES = "https://www.googleapis.com/auth/drive.file"
TIMEOUT = 15


class DriveError(Exception):
    """Anything that stops a Drive operation (network, auth, API error)."""


def build_multipart(metadata: dict, data: bytes, mime: str, boundary: str) -> bytes:
    """One multipart/related body for uploadType=multipart (kept separate so tests can check it)."""
    head = (
        f"--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n"
        f"{json.dumps(metadata)}\r\n"
        f"--{boundary}\r\nContent-Type: {mime}\r\n\r\n"
    ).encode()
    return head + data + f"\r\n--{boundary}--\r\n".encode()


class GoogleDrive:
    def __init__(self, s: Settings):
        self.s = s
        self.creds_path = s.data_dir / "gdrive_credentials.json"
        self.token_path = s.data_dir / "gdrive_token.json"
        self.meta_path = s.data_dir / "gdrive_meta.json"
        self._pending: dict[str, dict] = {}  # OAuth state -> {redirect_uri, ts}

    # -- credentials (admin-panel file wins over .env) --------------------------
    def _file_credentials(self) -> tuple[str, str]:
        try:
            raw = json.loads(self.creds_path.read_text())
            return str(raw.get("client_id", "")), str(raw.get("client_secret", ""))
        except (OSError, ValueError):
            return "", ""

    def credentials(self) -> tuple[str, str]:
        cid, csecret = self._file_credentials()
        return (cid or self.s.gdrive_client_id, csecret or self.s.gdrive_client_secret)

    @property
    def has_credentials(self) -> bool:
        cid, csecret = self.credentials()
        return bool(cid and csecret)

    def save_credentials(self, client_id: str, client_secret: str) -> None:
        client_id, client_secret = client_id.strip(), client_secret.strip()
        if not client_id or not client_secret:
            raise DriveError("Client ID and client secret are both required")
        self.s.data_dir.mkdir(parents=True, exist_ok=True)
        self.creds_path.write_text(json.dumps({"client_id": client_id, "client_secret": client_secret}))
        os.chmod(self.creds_path, 0o600)
        log.info("Drive OAuth credentials saved")

    # -- OAuth ------------------------------------------------------------------
    def auth_url(self, redirect_uri: str) -> dict:
        cid, _ = self.credentials()
        if not self.has_credentials:
            raise DriveError("Set the Client ID and secret first (step 1)")
        redirect_uri = (redirect_uri or "").strip() or self.s.gdrive_redirect_uri
        state = secrets.token_urlsafe(16)
        self._pending[state] = {"redirect_uri": redirect_uri, "ts": time.time()}
        params = {
            "client_id": cid, "redirect_uri": redirect_uri, "response_type": "code",
            "scope": SCOPES, "access_type": "offline", "prompt": "consent", "state": state,
        }
        return {"url": AUTH_URL + "?" + urllib.parse.urlencode(params), "state": state, "redirect_uri": redirect_uri}

    def _token_request(self, data: dict) -> dict:
        try:
            r = requests.post(TOKEN_URL, data=data, timeout=TIMEOUT)
        except requests.RequestException as exc:
            raise DriveError(f"Google did not answer: {exc}") from exc
        try:
            body = r.json()
        except ValueError:
            body = {}
        if r.status_code != 200 or "access_token" not in body:
            detail = body.get("error_description") or body.get("error") or f"HTTP {r.status_code}"
            raise DriveError(f"Google refused the token request: {detail}")
        return body

    def exchange_code(self, code: str, redirect_uri: str, state: str | None = None) -> dict:
        """Trade an authorization code for tokens and store them (chmod 600)."""
        code, redirect_uri = code.strip(), (redirect_uri or "").strip() or self.s.gdrive_redirect_uri
        if state is not None:  # browser-callback path: the state must be one we issued
            pending = self._pending.pop(state, None)
            if pending is None or time.time() - pending["ts"] > 600:
                raise DriveError("This sign-in link expired. Generate a fresh one.")
            redirect_uri = pending["redirect_uri"]
        if not code:
            raise DriveError("No authorization code received")
        cid, csecret = self.credentials()
        if not self.has_credentials:
            raise DriveError("Set the Client ID and secret first (step 1)")
        tokens = self._token_request({
            "client_id": cid, "client_secret": csecret, "code": code,
            "grant_type": "authorization_code", "redirect_uri": redirect_uri,
        })
        self._store_tokens(tokens)
        email = self._fetch_email_quietly()
        log.info("Drive connected%s", f" as {email}" if email else "")
        return self.status()

    def _store_tokens(self, tokens: dict) -> None:
        old = self._load_tokens()
        merged = {
            "access_token": tokens["access_token"],
            "refresh_token": tokens.get("refresh_token") or old.get("refresh_token", ""),
            "expires_at": time.time() + int(tokens.get("expires_in", 3600)) - 30,
            "email": old.get("email", ""),
        }
        if not merged["refresh_token"]:
            raise DriveError("Google sent no refresh token; remove Sonku at myaccount.google.com/permissions and try again")
        self.s.data_dir.mkdir(parents=True, exist_ok=True)
        self.token_path.write_text(json.dumps(merged))
        os.chmod(self.token_path, 0o600)

    def _load_tokens(self) -> dict:
        try:
            return json.loads(self.token_path.read_text())
        except (OSError, ValueError):
            return {}

    @property
    def connected(self) -> bool:
        return bool(self._load_tokens().get("refresh_token"))

    def _fetch_email_quietly(self) -> str:
        try:
            email = self._get("/about", {"fields": "user"}).get("user", {}).get("emailAddress", "")
            if email:
                tokens = self._load_tokens()
                tokens["email"] = email
                self.token_path.write_text(json.dumps(tokens))
            return email
        except DriveError as exc:
            log.warning("could not read Drive account name: %s", exc)
            return ""

    def refresh(self) -> dict:
        tokens = self._load_tokens()
        if not tokens.get("refresh_token"):
            raise DriveError("Not connected to Google Drive")
        cid, csecret = self.credentials()
        fresh = self._token_request({
            "client_id": cid, "client_secret": csecret,
            "grant_type": "refresh_token", "refresh_token": tokens["refresh_token"],
        })
        self._store_tokens(fresh)
        return self.status()

    def _access_token(self) -> str:
        tokens = self._load_tokens()
        if not tokens.get("refresh_token"):
            raise DriveError("Not connected to Google Drive")
        if not tokens.get("access_token") or time.time() >= float(tokens.get("expires_at", 0)):
            self.refresh()
            tokens = self._load_tokens()
        return tokens["access_token"]

    # -- Drive API --------------------------------------------------------------
    def _get(self, path: str, params: dict | None = None) -> dict:
        return self._call("GET", DRIVE_URL + path, params=params)

    def _call(self, method: str, url: str, params: dict | None = None,
              data: bytes | None = None, content_type: str | None = None) -> dict:
        headers = {"Authorization": f"Bearer {self._access_token()}"}
        if content_type:
            headers["Content-Type"] = content_type
        try:
            r = requests.request(method, url, params=params, data=data, headers=headers, timeout=TIMEOUT)
        except requests.RequestException as exc:
            raise DriveError(f"Drive did not answer: {exc}") from exc
        if r.status_code == 401:  # token rejected: try once with a fresh one
            self.refresh()
            headers["Authorization"] = f"Bearer {self._load_tokens()['access_token']}"
            try:
                r = requests.request(method, url, params=params, data=data, headers=headers, timeout=TIMEOUT)
            except requests.RequestException as exc:
                raise DriveError(f"Drive did not answer: {exc}") from exc
        if r.status_code >= 300:
            try:
                detail = r.json().get("error", {}).get("message", f"HTTP {r.status_code}")
            except ValueError:
                detail = f"HTTP {r.status_code}"
            raise DriveError(f"Drive error: {detail}")
        try:
            return r.json()
        except ValueError:
            return {}

    def ensure_folder(self, name: str | None = None) -> str:
        name = (name or self.s.gdrive_folder_name).strip() or "Sonku"
        q = f"name='{name.replace(chr(39), '')}' and mimeType='application/vnd.google-apps.folder' and trashed=false"
        found = self._get("/files", {"q": q, "fields": "files(id)", "pageSize": 1}).get("files", [])
        if found:
            return found[0]["id"]
        created = self._call("POST", DRIVE_URL + "/files",
                             data=json.dumps({"name": name, "mimeType": "application/vnd.google-apps.folder"}).encode(),
                             content_type="application/json; charset=UTF-8")
        return created["id"]

    def upload_bytes(self, folder_id: str, name: str, data: bytes, mime: str) -> dict:
        boundary = "sonku" + secrets.token_hex(8)
        body = build_multipart({"name": name, "parents": [folder_id]}, data, mime, boundary)
        return self._call("POST", UPLOAD_URL, params={"uploadType": "multipart"},
                          data=body, content_type=f"multipart/related; boundary={boundary}")

    def list_files(self, limit: int = 20) -> list[dict]:
        if not self.connected:
            raise DriveError("Not connected to Google Drive")
        try:
            folder_id = self.ensure_folder()
            q = f"'{folder_id}' in parents and trashed=false"
        except DriveError:
            q = "trashed=false"  # folder lookup failed: still show everything Sonku uploaded
        return self._get("/files", {
            "q": q, "orderBy": "createdTime desc", "pageSize": min(max(limit, 1), 100),
            "fields": "files(id,name,mimeType,size,createdTime,modifiedTime)",
        }).get("files", [])

    # -- backup -----------------------------------------------------------------
    def _meta(self) -> dict:
        try:
            return json.loads(self.meta_path.read_text())
        except (OSError, ValueError):
            return {}

    def _save_meta(self, meta: dict) -> None:
        self.s.data_dir.mkdir(parents=True, exist_ok=True)
        self.meta_path.write_text(json.dumps(meta))

    def status(self) -> dict:
        tokens = self._load_tokens()
        meta = self._meta()
        return {
            "connected": self.connected,
            "email": tokens.get("email", ""),
            "has_credentials": self.has_credentials,
            "folder": self.s.gdrive_folder_name,
            "auto_backup": self.s.gdrive_auto_backup,
            "interval_hours": self.s.gdrive_backup_interval_hours,
            "default_redirect_uri": self.s.gdrive_redirect_uri,
            "last_backup": meta.get("last_backup", 0.0),
            "last_files": meta.get("last_files", []),
        }

    def backup(self, store) -> dict:
        """Upload a database snapshot plus people/conversations JSON. Returns what was stored."""
        if not self.connected:
            raise DriveError("Not connected to Google Drive")
        folder_id = self.ensure_folder()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        payloads = [
            (f"sonku-{stamp}.db", store.backup_bytes(), "application/x-sqlite3"),
            (f"people-{stamp}.json",
             json.dumps(store.list_people(), indent=2, default=str).encode(), "application/json"),
            (f"conversations-{stamp}.json",
             json.dumps(store.list_interactions(5000), indent=2, default=str).encode(), "application/json"),
        ]
        uploaded = [self.upload_bytes(folder_id, name, data, mime)["name"] for name, data, mime in payloads]
        meta = self._meta()
        meta.update({"last_backup": time.time(), "last_files": uploaded})
        self._save_meta(meta)
        log.info("Drive backup complete: %s", ", ".join(uploaded))
        return {"folder": self.s.gdrive_folder_name, "files": uploaded}

    def auto_backup_due(self) -> bool:
        if not (self.s.gdrive_auto_backup and self.connected):
            return False
        last = float(self._meta().get("last_backup", 0) or 0)
        return time.time() - last >= max(1, self.s.gdrive_backup_interval_hours) * 3600

    def disconnect(self) -> None:
        tokens = self._load_tokens()
        if tokens.get("access_token"):
            try:
                requests.post(REVOKE_URL, data={"token": tokens["access_token"]}, timeout=TIMEOUT)
            except requests.RequestException:
                pass  # local logout still succeeds when Google is unreachable
        try:
            self.token_path.unlink()
        except OSError:
            pass
        log.info("Drive disconnected")
