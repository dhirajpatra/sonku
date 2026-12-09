"""Admin web panel + JSON API. Everything sits behind HTTP Basic auth; state-changing calls also
need an `X-Sonku: 1` header, which a cross-site page cannot send (CSRF protection)."""
from __future__ import annotations

import logging
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel, Field

from app import __version__
from app.automation.engine import RoutineError, validate_routine
from app.cloud.gdrive import DriveError
from app.core.phrases import setup_pose_prompts
from app.logging_setup import RING
from app.runtime import Runtime
from app.smarthome import HomeError
from app.smarthome.hue_driver import NeedLinkButton

log = logging.getLogger("sonku.web")
STATIC = Path(__file__).parent / "static"


def _callback_page(ok: bool, msg: str) -> str:
    import html as _html

    color = "#2f7d4f" if ok else "#b23a48"
    title = "Sonku connected" if ok else "Sonku connection failed"
    return (f"<!doctype html><html><head><meta charset='utf-8'><title>{title}</title></head>"
            f"<body style='font-family:sans-serif;max-width:560px;margin:60px auto;padding:0 20px'>"
            f"<h1 style='color:{color}'>{title}</h1><p>{_html.escape(msg)}</p></body></html>")


class NameBody(BaseModel):
    name: str = Field(min_length=1, max_length=60)


class PersonPatchBody(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=60)
    age_group: str | None = None


class GuidedBody(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    lang: str = "en"


class SayBody(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    lang: str = "en"


class ChatBody(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    speak: bool = False


class VolumeBody(BaseModel):
    volume: int = Field(ge=0, le=100)
    test: bool = False


class DriveCredentialsBody(BaseModel):
    client_id: str = Field(min_length=1, max_length=300)
    client_secret: str = Field(min_length=1, max_length=300)


class DriveUrlBody(BaseModel):
    redirect_uri: str = Field(default="", max_length=500)


class DriveExchangeBody(BaseModel):
    code: str = Field(min_length=1, max_length=2000)
    redirect_uri: str = Field(default="", max_length=500)


class DeviceBody(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    driver: str = Field(pattern="^(cast|hue|matter)$")
    kind: str = Field(pattern="^(light|tv|speaker|switch)$")
    room: str = Field(default="", max_length=60)
    address: str = Field(default="", max_length=200)


class DevicePatchBody(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=60)
    room: str | None = Field(default=None, max_length=60)
    enabled: bool | None = None


class HomeActionBody(BaseModel):
    action: str = Field(min_length=1, max_length=30)
    value: Any = None


class AnnounceBody(BaseModel):
    text: str = Field(min_length=1, max_length=300)
    target: str = Field(default="", max_length=60)
    lang: str = Field(default="en", max_length=8)


class HuePairBody(BaseModel):
    bridge_ip: str = Field(default="", max_length=60)


class HookBody(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    lang: str = Field(default="en", max_length=8)


class MatterServerBody(BaseModel):
    url: str = Field(default="", max_length=200)


class MatterPairBody(BaseModel):
    code: str = Field(min_length=1, max_length=200)


class RoutineBody(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    triggers: list = Field(default_factory=list)
    actions: list = Field(default_factory=list)
    only_when: str = "any"


class RoutinePatchBody(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=60)
    enabled: bool | None = None
    triggers: list | None = None
    actions: list | None = None
    only_when: str | None = None


def create_app(rt: Runtime) -> FastAPI:
    s = rt.s

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        rt.start()
        yield
        rt.stop()

    app = FastAPI(title="Sonku admin", version=__version__, lifespan=lifespan, docs_url=None, redoc_url=None)

    password = s.admin_password
    if not password:
        password = secrets.token_urlsafe(9)
        log.warning("ADMIN_PASSWORD is not set. Temporary admin login for this run -> user: %s  password: %s", s.admin_user, password)
    basic = HTTPBasic()

    def auth(creds: HTTPBasicCredentials = Depends(basic)) -> None:
        ok_user = secrets.compare_digest(creds.username.encode(), s.admin_user.encode())
        ok_pass = secrets.compare_digest(creds.password.encode(), password.encode())
        if not (ok_user and ok_pass):
            raise HTTPException(401, "Wrong username or password", headers={"WWW-Authenticate": 'Basic realm="Sonku"'})

    def csrf(request: Request) -> None:
        if request.method not in ("GET", "HEAD", "OPTIONS") and request.headers.get("x-sonku") != "1":
            raise HTTPException(403, "Missing X-Sonku header")

    api = APIRouter(prefix="/api", dependencies=[Depends(auth), Depends(csrf)])

    # ---- status ---------------------------------------------------------------
    @api.get("/status")
    def status() -> dict:
        return rt.status()

    @api.get("/camera/snapshot")
    def snapshot() -> Response:
        data = (rt.watcher.last_jpeg if rt.watcher else None) or (rt.camera.jpeg() if rt.camera else None)
        if not data:
            raise HTTPException(503, "Camera is not available")
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @api.post("/audio/rescan")
    def rescan_audio() -> dict:
        rt.audio.scan()
        return rt.audio.status()

    @api.post("/audio/volume")
    def set_volume(body: VolumeBody) -> dict:
        """Quick sound control: speaker volume 0-100%, optionally with a spoken test."""
        try:
            volume = s.set_value("audio_output_volume", body.volume)
        except (ValueError, TypeError) as exc:
            raise HTTPException(422, str(exc))
        rt.store.save_setting("audio_output_volume", volume)
        log.info("speaker volume set to %d%% from admin panel", volume)
        if body.test:
            rt.orch.say(f"Hello! My volume is {volume} percent.", "en")
        return {"volume": volume}

    # ---- people ---------------------------------------------------------------
    @api.get("/people")
    def people() -> list[dict]:
        return rt.store.list_people()

    def family_full() -> bool:
        return s.family_max_members > 0 and rt.store.count_people() >= s.family_max_members

    @api.post("/people/enroll")
    def enroll(body: NameBody) -> dict:
        if not rt.watcher:
            raise HTTPException(503, "Camera or face models are not available")
        if family_full():
            raise HTTPException(409, "Family list is full. Delete someone first, or add angles to an existing person.")
        embs = rt.watcher.capture_embeddings(max(1, min(s.enroll_templates, s.faces_per_person)), spacing=0.7)
        if not embs:
            raise HTTPException(422, "No face seen. Stand in front of Sonku and try again.")
        known, _ = rt.faces.match(embs[0], rt.store.gallery())
        if known:
            raise HTTPException(409, f"This face is already stored as '{rt.store.get_person(known)['name']}'")
        pid = rt.store.add_person(body.name)
        for e in embs:
            rt.store.add_face(pid, e)
        rt.store.mark_greeted(pid)
        log.info("admin enrolled %s", body.name)
        return {"id": pid, "faces": len(embs)}

    @api.post("/people/enroll_guided")
    def enroll_guided(body: GuidedBody) -> dict:
        """Guided enrolment: Sonku speaks straight/left/right prompts and saves one template per angle."""
        if not rt.watcher:
            raise HTTPException(503, "Camera or face models are not available")
        if family_full():
            raise HTTPException(409, "Family list is full. Delete someone first, or add angles to an existing person.")
        embs = rt.watcher.capture_guided(setup_pose_prompts(body.name, body.lang),
                                         say=lambda t: rt.orch.say(t, body.lang))
        if not embs:
            raise HTTPException(422, "No face seen. The person should face Sonku and follow its instructions.")
        known, _ = rt.faces.match(embs[0], rt.store.gallery())
        if known:
            raise HTTPException(409, f"This face is already stored as '{rt.store.get_person(known)['name']}'")
        pid = rt.store.add_person(body.name)
        for e in embs:
            rt.store.add_face(pid, e)
        rt.store.mark_greeted(pid)
        rt.watcher.reset_identity()  # re-identify immediately so the new person is greeted by name
        log.info("admin guided-enrolled %s with %d angles", body.name, len(embs))
        return {"id": pid, "faces": len(embs)}

    @api.post("/people/{pid}/add_faces")
    def add_faces(pid: int) -> dict:
        """Capture 3 more angled templates for someone already enrolled (oldest pruned past the cap)."""
        person = rt.store.get_person(pid)
        if not person:
            raise HTTPException(404, "No such person")
        if not rt.watcher:
            raise HTTPException(503, "Camera or face models are not available")
        embs = rt.watcher.capture_guided(setup_pose_prompts(person["name"], person["language"]),
                                         say=lambda t: rt.orch.say(t, person["language"]))
        if not embs:
            raise HTTPException(422, "No face seen. The person should face Sonku and follow its instructions.")
        known, _ = rt.faces.match(embs[0], rt.store.gallery())
        if known is not None and known != pid:
            raise HTTPException(409, f"That looks like '{rt.store.get_person(known)['name']}', not '{person['name']}'")
        for e in embs:
            rt.store.add_face(pid, e)
        rt.store.prune_faces(pid, s.faces_per_person)
        rt.watcher.reset_identity()
        total = rt.store.face_count(pid)
        log.info("admin added %d angled templates to %s (now %d)", len(embs), person["name"], total)
        return {"id": pid, "faces": total}

    @api.patch("/people/{pid}")
    def update_person(pid: int, body: PersonPatchBody) -> dict:
        if body.name is None and body.age_group is None:
            raise HTTPException(422, "Nothing to update")
        if rt.store.get_person(pid) is None:
            raise HTTPException(404, "No such person")
        if body.name is not None:
            rt.store.rename_person(pid, body.name)
        if body.age_group is not None:
            try:
                rt.store.set_age_group(pid, body.age_group)
            except ValueError as exc:
                raise HTTPException(422, str(exc))
        return {"ok": True}

    @api.delete("/people/{pid}")
    def delete_person(pid: int) -> dict:
        if not rt.store.delete_person(pid):
            raise HTTPException(404, "No such person")
        if rt.watcher:
            rt.watcher.reset_identity()
        log.info("admin deleted person %s (face + conversations)", pid)
        return {"ok": True}

    @api.delete("/people")
    def delete_everyone(confirm: str = "") -> dict:
        if confirm != "yes":
            raise HTTPException(400, "Add ?confirm=yes to delete every person, face and conversation")
        n = rt.store.delete_all_people()
        if rt.watcher:
            rt.watcher.reset_identity()
        log.warning("admin deleted ALL people (%d)", n)
        return {"deleted": n}

    @api.delete("/people/{pid}/summary")
    def clear_summary(pid: int) -> dict:
        rt.store.set_summary(pid, "")
        return {"ok": True}

    # ---- conversations --------------------------------------------------------
    @api.get("/interactions")
    def interactions(limit: int = 100, person_id: int | None = None) -> list[dict]:
        return rt.store.list_interactions(min(max(limit, 1), 500), person_id)

    @api.delete("/interactions")
    def clear_interactions(person_id: int | None = None) -> dict:
        return {"deleted": rt.store.clear_interactions(person_id)}

    # ---- memory ---------------------------------------------------------------
    @api.get("/memory")
    def memory() -> dict:
        return {**rt.store.usage(), "alert": rt.maint.alert, "last_maintenance": rt.maint.last_run, "last_result": rt.maint.last_result}

    @api.post("/memory/maintenance")
    def run_maintenance() -> dict:
        return rt.maint.trigger()

    # ---- settings -------------------------------------------------------------
    @api.get("/settings")
    def get_settings() -> list[dict]:
        return s.editable_view()

    @api.put("/settings")
    def put_settings(values: dict[str, Any]) -> dict:
        applied = {}
        for key, raw in values.items():
            try:
                applied[key] = s.set_value(key, raw)
            except (ValueError, TypeError) as exc:
                raise HTTPException(422, str(exc))
        for key, val in applied.items():
            rt.store.save_setting(key, val)
        log.info("settings changed from admin panel: %s", applied)
        return {"applied": applied}

    # ---- Google Drive (optional online backup) ----------------------------------
    @api.get("/gdrive/status")
    def gdrive_status() -> dict:
        return rt.drive.status()

    @api.post("/gdrive/credentials")
    def gdrive_credentials(body: DriveCredentialsBody) -> dict:
        try:
            rt.drive.save_credentials(body.client_id, body.client_secret)
        except DriveError as exc:
            raise HTTPException(422, str(exc))
        return {"ok": True}

    @api.post("/gdrive/auth_url")
    def gdrive_auth_url(body: DriveUrlBody) -> dict:
        try:
            return rt.drive.auth_url(body.redirect_uri)
        except DriveError as exc:
            raise HTTPException(422, str(exc))

    @api.post("/gdrive/exchange")
    def gdrive_exchange(body: DriveExchangeBody) -> dict:
        try:
            return rt.drive.exchange_code(body.code, body.redirect_uri)
        except DriveError as exc:
            raise HTTPException(422, str(exc))

    @api.post("/gdrive/refresh")
    def gdrive_refresh() -> dict:
        try:
            return rt.drive.refresh()
        except DriveError as exc:
            raise HTTPException(422, str(exc))

    @api.post("/gdrive/disconnect")
    def gdrive_disconnect() -> dict:
        rt.drive.disconnect()
        return {"ok": True}

    @api.get("/gdrive/files")
    def gdrive_files(limit: int = 20) -> list[dict]:
        try:
            return rt.drive.list_files(limit)
        except DriveError as exc:
            raise HTTPException(422, str(exc))

    @api.post("/gdrive/backup")
    def gdrive_backup() -> dict:
        try:
            return rt.drive.backup(rt.store)
        except DriveError as exc:
            raise HTTPException(422, str(exc))

    # ---- smart home (Google Cast + Hue) -----------------------------------------
    @api.get("/home/status")
    def home_status() -> dict:
        return rt.home.status()

    @api.get("/home/devices")
    def home_devices() -> list[dict]:
        return rt.store.list_devices()

    @api.post("/home/devices")
    def home_add_device(body: DeviceBody) -> dict:
        did = rt.store.add_device(body.name, body.driver, body.kind, body.room, body.address)
        log.info("admin added home device %s (%s/%s)", body.name, body.driver, body.kind)
        return {"id": did}

    @api.patch("/home/devices/{did}")
    def home_update_device(did: int, body: DevicePatchBody) -> dict:
        if rt.store.get_device(did) is None:
            raise HTTPException(404, "No such device")
        rt.store.update_device(did, name=body.name, room=body.room, enabled=body.enabled)
        return {"ok": True}

    @api.delete("/home/devices/{did}")
    def home_delete_device(did: int) -> dict:
        if not rt.store.delete_device(did):
            raise HTTPException(404, "No such device")
        return {"ok": True}

    @api.post("/home/scan")
    def home_scan() -> dict:
        try:
            return rt.home.scan_casts()
        except HomeError as exc:
            raise HTTPException(422, str(exc))

    @api.post("/home/devices/{did}/action")
    def home_action(did: int, body: HomeActionBody) -> dict:
        if rt.store.get_device(did) is None:
            raise HTTPException(404, "No such device")
        try:
            return {"result": rt.home.control(did, body.action, body.value)}
        except HomeError as exc:
            raise HTTPException(422, str(exc))

    @api.post("/home/announce")
    def home_announce(body: AnnounceBody) -> dict:
        try:
            return {"result": rt.home.announce(body.text, body.target, body.lang)}
        except HomeError as exc:
            raise HTTPException(422, str(exc))

    @api.get("/home/states")
    def home_states() -> list[dict]:
        states = rt.store.get_device_states()
        out = []
        for d in rt.store.list_devices():
            st = states.get(d["id"], {})
            on = st.get("on")
            out.append({"id": d["id"], "name": d["name"], "room": d["room"], "kind": d["kind"],
                        "on": None if on is None else bool(on), "bri": st.get("bri"),
                        "ts": st.get("ts", 0.0), "source": st.get("source", "")})
        return out

    @api.post("/home/states/refresh")
    def home_states_refresh() -> dict:
        try:
            return rt.home.refresh_states("poll")
        except HomeError as exc:
            raise HTTPException(422, str(exc))

    @api.get("/home/hue/bridges")
    def hue_bridges() -> dict:
        return {"configured": s.hue_bridge_ip, "found": rt.home.hue.discover_bridges()}

    @api.post("/home/hue/pair")
    def hue_pair(body: HuePairBody) -> dict:
        ip = body.bridge_ip.strip() or s.hue_bridge_ip
        if not ip:
            found = rt.home.hue.discover_bridges()
            if not found:
                raise HTTPException(422, "No Hue bridge found. Type its IP address.")
            ip = found[0]["ip"]
        try:
            return rt.home.pair_hue(ip)
        except NeedLinkButton:
            return {"need_button": True, "bridge_ip": ip}
        except HomeError as exc:
            raise HTTPException(422, str(exc))

    @api.get("/home/matter")
    def home_matter() -> dict:
        """Matter fabric view. Never 500s: a down server shows as disconnected with a hint."""
        out = {"available": rt.home.matter_available(), "server_url": rt.home.matter_url(),
               "connected": False, "nodes": [], "error": ""}
        if not out["available"]:
            out["error"] = "python-matter-server is not installed (pip install python-matter-server)"
            return out
        try:
            out["nodes"] = rt.home.matter_nodes()
            out["connected"] = True
        except HomeError as exc:
            out["error"] = str(exc)
        return out

    @api.post("/home/matter/server")
    def home_matter_server(body: MatterServerBody) -> dict:
        try:
            return {"server_url": rt.home.save_matter_server(body.url)}
        except HomeError as exc:
            raise HTTPException(422, str(exc))

    @api.post("/home/matter/pair")
    def home_matter_pair(body: MatterPairBody) -> dict:
        try:
            return rt.home.pair_matter(body.code)
        except HomeError as exc:
            raise HTTPException(422, str(exc))

    @api.get("/home/bridge")
    def home_bridge() -> dict:
        return rt.home.bridge_status()

    @api.get("/home/bridge/qr")
    def home_bridge_qr() -> FileResponse:
        path = rt.home.bridge_qr_path()
        if not path.exists():
            raise HTTPException(404, "No pairing QR yet. Start the bridge once to create it.")
        return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-store"})

    @api.get("/home/token")
    def home_token() -> dict:
        return {"token": rt.home.webhook_token(), "path": "/api/home/hook"}

    # ---- routines ---------------------------------------------------------------
    @api.get("/routines")
    def routines() -> list[dict]:
        out = []
        for row in rt.store.list_routines():
            out.append({**row, "next_run": rt.automation.next_run(row)})
        return out

    @api.post("/routines")
    def routines_add(body: RoutineBody) -> dict:
        try:
            triggers, actions, only_when = validate_routine(body.name, body.triggers, body.actions, body.only_when)
        except RoutineError as exc:
            raise HTTPException(422, str(exc))
        rid = rt.store.add_routine(body.name, triggers, actions, only_when)
        log.info("admin added routine %s", body.name)
        return {"id": rid}

    @api.patch("/routines/{rid}")
    def routines_update(rid: int, body: RoutinePatchBody) -> dict:
        row = rt.store.get_routine(rid)
        if row is None:
            raise HTTPException(404, "No such routine")
        import json as _json

        triggers = _json.loads(row["triggers"]) if body.triggers is None else body.triggers
        actions = _json.loads(row["actions"]) if body.actions is None else body.actions
        try:
            triggers_j, actions_j, only_when = validate_routine(
                body.name or row["name"], triggers, actions, body.only_when or row["only_when"])
        except RoutineError as exc:
            raise HTTPException(422, str(exc))
        rt.store.update_routine(rid, name=body.name, enabled=body.enabled,
                                triggers=triggers_j, actions=actions_j, only_when=only_when, last_fired="")
        return {"ok": True}

    @api.delete("/routines/{rid}")
    def routines_delete(rid: int) -> dict:
        if not rt.store.delete_routine(rid):
            raise HTTPException(404, "No such routine")
        return {"ok": True}

    @api.post("/routines/{rid}/run")
    def routines_run(rid: int) -> dict:
        try:
            return rt.automation.run_routine(rid, "manual")
        except RoutineError as exc:
            raise HTTPException(422, str(exc))

    @api.get("/routines/runs")
    def routines_runs(limit: int = 50, routine_id: int | None = None) -> list[dict]:
        return rt.store.list_runs(min(max(limit, 1), 200), routine_id)

    # ---- safety -------------------------------------------------------------------
    @api.get("/safety")
    def safety() -> dict:
        return {**rt.safety.status(), "events": rt.store.list_safety_events(20)}

    @api.post("/safety/sample")
    def safety_sample() -> dict:
        dets = rt.safety.sample_once()
        return {"detections": [{"kind": d.kind, "confidence": d.confidence, "detail": d.detail} for d in dets]}

    @api.post("/home/token/rotate")
    def home_token_rotate() -> dict:
        return {"token": rt.home.rotate_token(), "path": "/api/home/hook"}

    # ---- robot control / testing ---------------------------------------------
    @api.post("/control/{action}")
    def control(action: str) -> dict:
        if action == "pause":
            rt.orch.paused = True
        elif action == "resume":
            rt.orch.paused = False
        elif action == "end-session":
            rt.orch.end_session()
        else:
            raise HTTPException(404, "Unknown action")
        return rt.orch.describe()

    @api.post("/say")
    def say(body: SayBody) -> dict:
        rt.orch.say(body.text, body.lang)
        return {"ok": True}

    @api.post("/chat")
    def chat(body: ChatBody) -> dict:
        return rt.orch.text_turn(body.text, speak=body.speak)

    @api.get("/logs")
    def logs(n: int = 200, level: str = "INFO") -> list[dict]:
        return RING.tail(min(max(n, 1), 1000), level)

    app.include_router(api)

    @app.get("/healthz")
    def healthz() -> dict:
        return {"ok": True}

    @app.get("/api/gdrive/callback", include_in_schema=False)
    def gdrive_callback(code: str = "", state: str = "", error: str = "") -> HTMLResponse:
        """Google redirects the approving browser here. Public on purpose (Google carries no
        admin login); the one-time `state` token issued with the auth URL is the CSRF check."""
        if error:
            msg = f"Google sign-in failed ({error}). You can close this tab and try again."
            return HTMLResponse(_callback_page(False, msg))
        try:
            st = rt.drive.exchange_code(code, "", state=state)
            email = st.get("email") or "your Google account"
            return HTMLResponse(_callback_page(True, f"Connected to Google Drive as {email}. "
                                                     "You can close this tab and return to the admin panel."))
        except DriveError as exc:
            log.warning("Drive callback failed: %s", exc)
            return HTMLResponse(_callback_page(False, f"Could not finish connecting: {exc}"))

    @app.post("/api/home/hook", include_in_schema=False)
    def home_hook(body: HookBody, request: Request) -> dict:
        """Lets a Google-side bridge (e.g. a Home Assistant automation) talk to Sonku.

        Public on purpose, but needs `Authorization: Bearer <token>` from the Home tab.
        Device commands run locally; anything else is answered by the LLM (not stored)."""
        auth = request.headers.get("authorization", "")
        token = auth[7:] if auth.lower().startswith("bearer ") else ""
        if not rt.home.check_token(token):
            raise HTTPException(401, "Bad or missing webhook token")
        if not s.home_enabled:
            raise HTTPException(503, "Smart home control is turned off")
        home = rt.orch.run_home_text(body.text, body.lang)
        if home is not None:
            return home
        out = rt.orch.text_turn(body.text, speak=False)
        return {"reply": out["reply"], "command": False}

    @app.get("/home-media/{name}", include_in_schema=False)
    def home_media(name: str) -> Response:
        """One announcement MP3 for a speaker to fetch. The random token in the name is
        unguessable and expires after a few minutes, so no login is needed on the LAN."""
        data = rt.home.get_media(name[:-4] if name.endswith(".mp3") else name)
        if not data:
            raise HTTPException(404, "Announcement expired")
        return Response(data, media_type="audio/mpeg", headers={"Cache-Control": "no-store"})

    @app.get("/", dependencies=[Depends(auth)])
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})

    return app
