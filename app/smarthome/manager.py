"""Owns every smart-home piece: the device registry, both drivers, announcements,
the Google-side webhook token and the spoken replies for voice commands.
"""
from __future__ import annotations

import json
import logging
import os
import secrets
import socket
import tempfile
import time
from datetime import datetime
from difflib import SequenceMatcher

from app.config import Settings
from app.core.phrases import join_names, phrase, phrase_lang
from app.smarthome import HomeError
from app.smarthome import cast_driver, hue_driver, matter_driver
from app.smarthome.commands import Command, parse_home_command
from app.utils.lang import normalize_lang
from app.utils.text import clean_for_tts

log = logging.getLogger("sonku.home")

_KIND_WORDS = {"light": "light", "lights": "light", "lamp": "light", "lamps": "light", "bulb": "light", "bulbs": "light",
              "tv": "tv", "tvs": "tv", "television": "tv", "televisions": "tv", "chromecast": "tv",
              "speaker": "speaker", "speakers": "speaker",
              "switch": "switch", "switches": "switch", "plug": "switch", "plugs": "switch"}
_TV_LIKE = ("tv",)
_SPEAKER_LIKE = ("speaker",)
_LIGHT_LIKE = ("light", "switch")


class HomeManager:
    def __init__(self, s: Settings, store, cast=cast_driver, hue=hue_driver, matter=None):
        self.s = s
        self.store = store
        self.cast = cast
        self.hue = hue
        self._matter = matter  # injected fake in tests; otherwise built lazily on first use
        self._matter_ok = False
        self.token_path = s.data_dir / "home_token"
        self.hue_path = s.data_dir / "hue.json"
        self.matter_path = s.data_dir / "matter.json"
        self.pending_hue_ip = ""
        self._media: dict[str, tuple[bytes, float]] = {}
        self._lan_ip = ""

    # -- webhook token (lets a Google-side bridge call Sonku) -------------------
    def webhook_token(self) -> str:
        try:
            token = self.token_path.read_text().strip()
            if token:
                return token
        except OSError:
            pass
        return self.rotate_token()

    def rotate_token(self) -> str:
        self.s.data_dir.mkdir(parents=True, exist_ok=True)
        token = secrets.token_urlsafe(24)
        self.token_path.write_text(token)
        os.chmod(self.token_path, 0o600)
        log.info("home webhook token rotated")
        return token

    def check_token(self, token: str) -> bool:
        try:
            return bool(token) and secrets.compare_digest(token, self.token_path.read_text().strip())
        except OSError:
            return False

    # -- announcement audio (served to speakers over the LAN) -------------------
    def lan_ip(self) -> str:
        if not self._lan_ip:
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                sock.connect(("8.8.8.8", 80))
                self._lan_ip = sock.getsockname()[0]
                sock.close()
            except OSError:
                self._lan_ip = "127.0.0.1"
        return self._lan_ip

    def publish_media(self, audio: bytes, ttl_sec: int = 300) -> str:
        token = secrets.token_urlsafe(12)
        now = time.time()
        self._media = {k: v for k, v in self._media.items() if v[1] > now}
        self._media[token] = (audio, now + ttl_sec)
        return token

    def get_media(self, token: str) -> bytes | None:
        entry = self._media.get(token)
        if not entry or entry[1] < time.time():
            self._media.pop(token, None)
            return None
        return entry[0]

    def media_url(self, token: str) -> str:
        return f"http://{self.lan_ip()}:{self.s.web_port}/home-media/{token}.mp3"

    def _tts_bytes(self, text: str, lang: str) -> bytes:
        try:
            from gtts import gTTS
        except ImportError as exc:
            raise HomeError("announcements need gTTS (pip install gTTS)") from exc
        lang = normalize_lang(lang)
        fd, path = tempfile.mkstemp(suffix=".mp3")
        try:
            gTTS(text=clean_for_tts(text), lang=lang, tld=self.s.gtts_tld if lang == "en" else "com").save(path)
            with open(path, "rb") as f:
                return f.read()
        except Exception as exc:
            raise HomeError(f"could not make the announcement audio: {exc}") from exc
        finally:
            os.close(fd)
            try:
                os.unlink(path)
            except OSError:
                pass

    # -- Hue pairing state ------------------------------------------------------
    def _hue_conf(self) -> dict:
        try:
            return json.loads(self.hue_path.read_text())
        except (OSError, ValueError):
            return {}

    def _save_hue_conf(self, conf: dict) -> None:
        self.s.data_dir.mkdir(parents=True, exist_ok=True)
        self.hue_path.write_text(json.dumps(conf))
        os.chmod(self.hue_path, 0o600)

    def hue_bridge(self, ip: str = "") -> hue_driver.HueBridge | None:
        conf = self._hue_conf()
        ip = ip or conf.get("bridge_ip", "") or self.s.hue_bridge_ip
        if not ip:
            return None
        return self.hue.HueBridge(ip, conf.get("username") if conf.get("bridge_ip") == ip else None)

    # -- Matter server ------------------------------------------------------------
    def matter_url(self) -> str:
        try:
            url = json.loads(self.matter_path.read_text()).get("server_url", "")
        except (OSError, ValueError):
            url = ""
        return url or self.s.matter_server_url or matter_driver.DEFAULT_URL

    def save_matter_server(self, url: str) -> str:
        url = url.strip() or matter_driver.DEFAULT_URL
        if not url.startswith(("ws://", "wss://")):
            raise HomeError("the Matter server address must start with ws://")
        self.s.data_dir.mkdir(parents=True, exist_ok=True)
        self.matter_path.write_text(json.dumps({"server_url": url}))
        if self._matter is not None and getattr(self._matter, "url", "") != url:
            try:
                self._matter.close()
            except Exception:
                pass
            self._matter = None
            self._matter_ok = False
        return url

    def matter_available(self) -> bool:
        return self._matter is not None or matter_driver.available()

    def _mm(self):
        if self._matter is None:
            self._matter = matter_driver.Matter(self.matter_url())
        return self._matter

    def matter_nodes(self) -> list[dict]:
        nodes = self._mm().nodes()
        self._matter_ok = True
        return nodes

    def pair_matter(self, code: str) -> dict:
        summary = self._mm().commission(code)
        self._matter_ok = True
        names = []
        for ep in summary.get("endpoints", []):
            address = f"{summary['node_id']}:{ep['id']}"
            name = summary.get("name") or f"Matter {summary['node_id']}"
            if len(summary.get("endpoints", [])) > 1:
                name = f"{name} {ep['id']}"
            row = self.store.find_device("matter", address)
            extra = json.dumps({"dimmable": ep.get("dimmable", False)})
            if row:
                self.store.update_device(row["id"], extra=extra)
            else:
                self.store.add_device(name, "matter", ep["kind"], address=address, extra=extra)
            names.append(name)
        if not names:
            raise HomeError("paired, but the device has no controllable endpoints (lights/plugs only for now)")
        log.info("Matter paired node %s: %s", summary["node_id"], ", ".join(names))
        return {"node_id": summary["node_id"], "devices": names}

    # -- Matter bridge (Sonku itself, visible in the Google Home app) --------------
    def bridge_status(self) -> dict:
        """Live state from the bridge sidecar; falls back to its pairing.json when down."""
        base = {"running": False, "ble": False, "commissioned": False, "fabrics": 0,
                "manual": "", "manualDisplay": "", "qr": "", "port": 5541}
        try:
            import requests as _requests

            r = _requests.get(self.s.matter_bridge_url.rstrip("/") + "/", timeout=2.5)
            if r.status_code == 200:
                base.update({k: r.json().get(k, base[k]) for k in base})
                base["running"] = True
                return base
        except Exception:
            pass
        try:
            raw = json.loads(self.bridge_pairing_path().read_text())
            for k in ("manual", "manualDisplay", "qr", "ble", "port"):
                base[k] = raw.get(k, base[k])
        except (OSError, ValueError):
            pass
        return base

    def _bridge_dir(self):
        from pathlib import Path as _Path

        return _Path(__file__).resolve().parent.parent.parent / "matter-bridge"

    def bridge_pairing_path(self):
        return self._bridge_dir() / "pairing.json"

    def bridge_qr_path(self):
        return self._bridge_dir() / "pairing.png"

    # -- status -----------------------------------------------------------------
    def status(self) -> dict:
        devices = self.store.list_devices()
        conf = self._hue_conf()
        return {
            "enabled": self.s.home_enabled,
            "cast_available": self.cast.available(),
            "devices": len(devices),
            "by_kind": {k: sum(1 for d in devices if d["kind"] == k) for k in ("light", "tv", "speaker", "switch")},
            "hue": {"paired": bool(conf.get("username")), "bridge_ip": conf.get("bridge_ip", "")},
            "matter": {"available": self.matter_available(), "server": self.matter_url(),
                       "connected": self._matter_ok,
                       "devices": sum(1 for d in devices if d["driver"] == "matter")},
            "webhook_ready": self.token_path.exists(),
            "announce_volume": self.s.home_announce_volume,
        }

    # -- discovery --------------------------------------------------------------
    def scan_casts(self) -> dict:
        found = self.cast.discover(timeout=max(2, self.s.cast_discovery_sec))
        added, seen = [], []
        for dev in found:
            seen.append(dev["name"])
            row = self.store.find_device("cast", dev["uuid"])
            extra = json.dumps({"host": dev["host"], "model": dev["model"]})
            if row:
                self.store.update_device(row["id"], extra=extra)  # refresh a possibly changed LAN address
            else:
                self.store.add_device(dev["name"], "cast", dev["kind"], address=dev["uuid"], extra=extra)
                added.append(dev["name"])
        log.info("Cast scan: %d found, %d new", len(found), len(added))
        return {"found": seen, "added": added}

    def pair_hue(self, ip: str = "") -> dict:
        """Pair (or re-check) the Hue bridge. Returns paired lights, or need_button."""
        if not ip:
            ip = self.s.hue_bridge_ip
            if not ip:
                bridges = self.hue.discover_bridges()
                if not bridges:
                    raise HomeError("no-bridge")
                ip = bridges[0]["ip"]
        bridge = self.hue.HueBridge(ip, (self._hue_conf().get("username")))
        try:
            lights = bridge.lights()
        except HomeError:
            bridge.username = None
            username = bridge.pair()  # raises NeedLinkButton until the button is pressed
            self._save_hue_conf({"bridge_ip": ip, "username": username})
            lights = bridge.lights()
        else:
            conf = self._hue_conf()
            if conf.get("bridge_ip") != ip or not conf.get("username"):
                self._save_hue_conf({"bridge_ip": ip, "username": bridge.username})
        names = self._import_hue_lights(ip, lights)
        return {"paired": True, "bridge_ip": ip, "lights": names}

    def hue_quick(self, lang: str = "en") -> tuple[str, bool]:
        """Try to connect the lights now. Returns (reply, needs_button): when the
        button is needed, the caller starts the press-the-button dialogue."""
        plang = phrase_lang("home_hue_paired", lang)
        bridge = self.hue_bridge()
        if bridge and bridge.username:  # already paired: just re-import
            try:
                names = self._import_hue_lights(self._hue_conf().get("bridge_ip", ""), bridge.lights())
                return phrase("home_hue_paired", plang, n=len(names), items=join_names(names, lang)), False
            except HomeError:
                pass
        ip = self.s.hue_bridge_ip or self._hue_conf().get("bridge_ip", "")
        if not ip:
            bridges = self.hue.discover_bridges()
            if not bridges:
                return phrase("home_hue_none", plang), False
            ip = bridges[0]["ip"]
        try:
            out = self.pair_hue(ip)
        except hue_driver.NeedLinkButton:
            self.pending_hue_ip = ip
            return "", True
        except HomeError as exc:
            return self._friendly(exc, "", plang), False
        names = out["lights"]
        return phrase("home_hue_paired", plang, n=len(names), items=join_names(names, lang)), False

    def hue_button_done(self, lang: str = "en") -> tuple[str, bool]:
        """Called after the person pressed the bridge button. (reply, paired)."""
        plang = phrase_lang("home_hue_paired", lang)
        ip = self.pending_hue_ip or self.s.hue_bridge_ip or self._hue_conf().get("bridge_ip", "")
        if not ip:
            return phrase("home_hue_none", plang), False
        try:
            out = self.pair_hue(ip)
        except hue_driver.NeedLinkButton:
            self.pending_hue_ip = ip
            return phrase("home_hue_waiting", plang), False
        except HomeError as exc:
            return self._friendly(exc, "", plang), False
        self.pending_hue_ip = ""
        names = out["lights"]
        return phrase("home_hue_paired", plang, n=len(names), items=join_names(names, lang)), True

    def _import_hue_lights(self, ip: str, lights: dict) -> list[str]:
        names = []
        for lid, info in lights.items():
            names.append(info["name"])
            row = self.store.find_device("hue", lid)
            extra = json.dumps({"bridge_ip": ip})
            if row:
                self.store.update_device(row["id"], extra=extra)
            else:
                self.store.add_device(info["name"], "hue", "light", address=lid, extra=extra)
        return names

    # -- device resolution ------------------------------------------------------
    def resolve(self, text: str) -> list[dict]:
        """Fuzzy-match free text to enabled devices (name, room + kind, or kind alone)."""
        devices = self.store.list_devices(enabled_only=True)
        if not devices:
            return []
        t = text.strip().lower()
        if not t:
            return []
        scored: list[tuple[float, dict]] = []
        for d in devices:
            name = d["name"].lower()
            if t == name:
                return [d]
            if t in name or name in t:
                scored.append((0.9, d))
                continue
            room, kind = d["room"].lower(), d["kind"]
            kind_hit = any(w in t.split() for w, k in _KIND_WORDS.items() if k == kind)
            if room and room in t and kind_hit:
                scored.append((0.85, d))  # "bedroom light"
            elif kind_hit and t.strip() in _KIND_WORDS:
                scored.append((0.7, d))  # bare "the light"
            else:
                ratio = SequenceMatcher(None, t, name).ratio()
                if ratio >= 0.6:
                    scored.append((ratio, d))
        if not scored:
            return []
        best = max(s for s, _ in scored)
        return [d for s, d in scored if s >= best - 0.05]

    def _default(self, kinds: tuple[str, ...]) -> list[dict]:
        devices = [d for d in self.store.list_devices(enabled_only=True) if d["kind"] in kinds]
        return devices[:1]

    # -- control ----------------------------------------------------------------
    def _cast_args(self, d: dict) -> tuple[str, str, str, str]:
        try:
            extra = json.loads(d["extra"] or "{}")
        except ValueError:
            extra = {}
        return extra.get("host", ""), d["address"], d["name"], extra.get("model", "")

    def control(self, did: int, action: str, value: int | str | None = None) -> str:
        d = self.store.get_device(did)
        if not d or not d["enabled"]:
            raise HomeError("unknown device")
        if d["driver"] == "hue":
            return self._hue_control(d, action, value)
        if d["driver"] == "cast":
            result = self._cast_control(d, action, value)
            bri = None
            if action == "volume":
                try:
                    bri = int(value)
                except (TypeError, ValueError):
                    bri = None
            self._note(d, "sonku", None, bri, result)
            return result
        if d["driver"] == "matter":
            return self._matter_control(d, action, value)
        raise HomeError(f"no driver for {d['name']}")

    def _note(self, d: dict, source: str, on, bri, detail: str = "") -> None:
        """Record a state fact: always an event + last-known update."""
        self.store.log_device_event(d["id"], source, on, bri, detail)
        self.store.set_device_state(d["id"], on, bri, source)

    def _matter_control(self, d: dict, action: str, value) -> str:
        try:
            node_id, endpoint = (int(x) for x in d["address"].split(":"))
        except (ValueError, AttributeError):
            raise HomeError(f"{d['name']} has a bad Matter address")
        mm = self._mm()
        if action == "on":
            mm.set_onoff(node_id, endpoint, True)
            self._note(d, "sonku", True, None, "on")
        elif action == "off":
            mm.set_onoff(node_id, endpoint, False)
            self._note(d, "sonku", False, None, "off")
        elif action == "toggle":
            was_on = bool(mm.state(node_id, endpoint).get("on", False))
            mm.set_onoff(node_id, endpoint, not was_on)
            action = "off" if was_on else "on"
            self._note(d, "sonku", not was_on, None, action)
        elif action == "brightness":
            if d["kind"] != "light":
                raise HomeError(f"{d['name']} cannot be dimmed")
            mm.set_brightness(node_id, endpoint, int(value))
            self._note(d, "sonku", True, int(value), f"brightness {value}%")
            return f"{d['name']} brightness {value}%"
        else:
            raise HomeError(f"{d['name']} cannot do '{action}'")
        return f"{d['name']} {action}"

    def _hue_control(self, d: dict, action: str, value) -> str:
        bridge = self.hue_bridge((json.loads(d["extra"] or "{}") or {}).get("bridge_ip", ""))
        if not bridge or not bridge.username:
            raise HomeError("the Hue bridge is not paired. Say 'pair my lights'.")
        lid = d["address"]
        if action == "on":
            bridge.set_state(lid, on=True)
            self._note(d, "sonku", True, None, "on")
        elif action == "off":
            bridge.set_state(lid, on=False)
            self._note(d, "sonku", False, None, "off")
        elif action == "toggle":
            on = bridge.lights().get(lid, {}).get("on", False)
            bridge.set_state(lid, on=not on)
            action = "off" if on else "on"
            self._note(d, "sonku", not on, None, action)
        elif action == "brightness":
            bridge.set_state(lid, bri01=int(value))
            self._note(d, "sonku", True, int(value), f"brightness {value}%")
            return f"{d['name']} brightness {value}%"
        else:
            raise HomeError(f"{d['name']} cannot do '{action}'")
        return f"{d['name']} {action}"

    def _cast_control(self, d: dict, action: str, value) -> str:
        host, uid, name, model = self._cast_args(d)
        if action == "off":
            self.cast.quit_app(host, uid, name, model)
            return f"stopped {name}"
        if action == "on":
            raise HomeError(f"I can't switch {name} on, but I can play something on it. Say 'play' with a link.")
        if action == "volume":
            self.cast.set_volume(host, uid, name, model, int(value) / 100)
            return f"{name} volume {value}%"
        if action == "volume_up":
            self.cast.volume_step(host, uid, name, model, True)
            return f"{name} louder"
        if action == "volume_down":
            self.cast.volume_step(host, uid, name, model, False)
            return f"{name} quieter"
        if action == "mute":
            self.cast.set_muted(host, uid, name, model, True)
            return f"{name} muted"
        if action == "unmute":
            self.cast.set_muted(host, uid, name, model, False)
            return f"{name} unmuted"
        if action in ("play", "pause", "stop"):
            self.cast.media(host, uid, name, model, action)
            return f"{name} {action}"
        if action == "quit":
            self.cast.quit_app(host, uid, name, model)
            return f"stopped {name}"
        if action == "play_url":
            url = str(value)
            mime = "video/mp4" if url.lower().split("?")[0].endswith((".mp4", ".m4v", ".mkv", ".webm")) else "audio/mp3"
            self.cast.play_url(host, uid, name, model, url, mime)
            return f"playing on {name}"
        raise HomeError(f"{name} cannot do '{action}'")

    # -- state polling ------------------------------------------------------------
    def refresh_states(self, source: str = "poll") -> dict:
        """Re-read every light/switch (Hue + Matter). Only flips become events."""
        devices = [d for d in self.store.list_devices(enabled_only=True) if d["kind"] in _LIGHT_LIKE]
        updated, changes = 0, []
        by_bridge: dict[str, list] = {}
        for d in devices:
            if d["driver"] == "hue":
                by_bridge.setdefault((json.loads(d["extra"] or "{}") or {}).get("bridge_ip", ""), []).append(d)
        for ip, ds in by_bridge.items():
            bridge = self.hue_bridge(ip)
            if not bridge or not bridge.username:
                continue
            try:
                lights = bridge.lights()
            except HomeError:
                continue
            for d in ds:
                info = lights.get(d["address"])
                if not info:
                    continue
                updated += 1
                if self.store.set_device_state(d["id"], info["on"], info["bri"], source):
                    changes.append(d["name"])
                    self.store.log_device_event(d["id"], source, info["on"], info["bri"],
                                                "on" if info["on"] else "off")
        matter_ds = [d for d in devices if d["driver"] == "matter"]
        mm = None
        if matter_ds:
            try:
                mm = self._mm()
            except HomeError:
                mm = None
        for d in matter_ds:
            if mm is None:
                break
            try:
                node_id, endpoint = (int(x) for x in d["address"].split(":"))
                st = mm.state(node_id, endpoint)
            except (HomeError, ValueError):
                continue
            updated += 1
            if self.store.set_device_state(d["id"], st.get("on"), st.get("bri"), source):
                changes.append(d["name"])
                self.store.log_device_event(d["id"], source, st.get("on"), st.get("bri"),
                                            "on" if st.get("on") else "off")
        self.store.prune_device_events()
        return {"updated": updated, "changes": changes}

    def read_live(self, d: dict) -> tuple[bool | None, int | None]:
        """Fresh (on, bri) for one light/switch. Raises HomeError when unreadable."""
        if d["driver"] == "hue":
            bridge = self.hue_bridge((json.loads(d["extra"] or "{}") or {}).get("bridge_ip", ""))
            if not bridge or not bridge.username:
                raise HomeError("not paired")
            info = bridge.lights().get(d["address"])
            if not info:
                raise HomeError("no such light on the bridge")
            return info["on"], info["bri"]
        if d["driver"] == "matter":
            node_id, endpoint = (int(x) for x in d["address"].split(":"))
            st = self._mm().state(node_id, endpoint)
            return st.get("on"), st.get("bri")
        raise HomeError("can't read this kind of device")

    # -- announcements ----------------------------------------------------------
    def announce(self, message: str, target: str = "", lang: str = "en") -> str:
        speakers = self.resolve(target) if target else []
        if target and not speakers:
            raise HomeError(f"unknown-speaker:{target}")
        if not speakers:
            speakers = [d for d in self.store.list_devices(enabled_only=True) if d["kind"] == "speaker"]
        if not speakers:
            raise HomeError("no speakers yet. Say 'connect to Google Home' first.")
        audio = self._tts_bytes(message, lang)
        url = self.media_url(self.publish_media(audio))
        level = self.s.home_announce_volume / 100
        failed = []
        for d in speakers:
            host, uid, name, model = self._cast_args(d)
            try:
                self.cast.set_volume(host, uid, name, model, level)
                self.cast.play_url(host, uid, name, model, url, "audio/mp3", title="Sonku announcement")
            except HomeError as exc:
                failed.append(f"{name} ({exc})")
        if failed and len(failed) == len(speakers):
            raise HomeError("; ".join(failed))
        names = join_names([d["name"] for d in speakers if not any(f.startswith(d["name"]) for f in failed)], lang)
        return phrase("home_announced", phrase_lang("home_announced", lang), names=names)

    # -- voice commands ---------------------------------------------------------
    def execute(self, cmd: Command, lang: str = "en") -> str | None:
        """Run a parsed command. None means 'not really a command, let the LLM answer'."""
        plang = phrase_lang("home_error", lang)
        devices = self.store.list_devices(enabled_only=True)

        def unknown(name: str) -> str:
            if not devices:
                return phrase("home_no_devices", plang)
            return phrase("home_unknown", plang, name=name)

        if cmd.kind == "scan":
            if not self.cast.available():
                return phrase("home_no_cast", plang)
            found = self.scan_casts()
            if not found["found"]:
                return phrase("home_none", plang)
            return phrase("home_found", plang, items=join_names(found["found"], lang))

        if cmd.kind == "hue":
            reply, needs_button = self.hue_quick(lang)
            return reply or phrase("home_hue_press", phrase_lang("home_hue_press", lang))

        if cmd.kind == "bridge":
            st = self.bridge_status()
            if not st["running"]:
                return phrase("home_bridge_down", phrase_lang("home_bridge_down", lang))
            if st["commissioned"]:
                return phrase("home_bridge_paired", phrase_lang("home_bridge_paired", lang))
            return phrase("home_bridge_help", phrase_lang("home_bridge_help", lang))

        if cmd.kind == "matter":
            if not cmd.value:
                return phrase("home_matter_help", phrase_lang("home_matter_help", lang))
            try:
                out = self.pair_matter(str(cmd.value))
            except HomeError as exc:
                return self._friendly(exc, "", plang)
            return phrase("home_matter_paired", phrase_lang("home_matter_paired", lang),
                          items=join_names(out["devices"], lang))

        if cmd.kind == "list":
            if not devices:
                return phrase("home_no_devices", plang)
            items = join_names([f"{d['name']} ({d['kind']})" for d in devices], lang)
            return phrase("home_list", plang, items=items)

        if cmd.kind == "help":
            return phrase("home_help", plang)

        if cmd.kind == "announce":
            try:
                return self.announce(str(cmd.value), cmd.target, lang)
            except HomeError as exc:
                return self._friendly(exc, cmd.target, plang)

        if cmd.kind == "app":
            return phrase("home_no_apps", plang)

        if cmd.kind == "play" and cmd.action == "url":
            targets = self.resolve(cmd.target) or self._default(_TV_LIKE) or self._default(_SPEAKER_LIKE)
            if not targets:
                return phrase("home_no_media", plang)
            return self._apply(targets, "play_url", cmd.value, plang)

        if cmd.kind == "media":
            targets = self.resolve(cmd.target)
            if not targets and not cmd.target:
                if not any(d["kind"] in _TV_LIKE + _SPEAKER_LIKE for d in devices):
                    return None  # bare "stop" with no media device: normal conversation
                targets = self._default(_TV_LIKE) or self._default(_SPEAKER_LIKE)
            if not targets:
                return unknown(cmd.target)
            return self._apply(targets, cmd.action, None, plang)

        if cmd.kind == "power":
            if not cmd.target and not cmd.all:
                return None  # bare "turn on": too vague to act on
            targets = [d for d in devices if d["kind"] in _LIGHT_LIKE] if cmd.all else self.resolve(cmd.target)
            if cmd.all and not targets:
                return phrase("home_no_devices", plang)
            if not targets:
                return unknown(cmd.target)
            return self._apply(targets, cmd.action, None, plang)

        if cmd.kind == "brightness":
            if not cmd.target:
                return None
            targets = [d for d in self.resolve(cmd.target) if d["kind"] in _LIGHT_LIKE]
            if not targets:
                return unknown(cmd.target)
            if cmd.action == "set":
                return self._apply(targets, "brightness", cmd.value, plang)
            delta = int(cmd.value or 20) * (1 if cmd.action == "up" else -1)
            return self._apply(targets, "brightness_step", delta, plang)

        if cmd.kind == "volume":
            targets = self.resolve(cmd.target)
            if not targets and not cmd.target:
                targets = self._default(_SPEAKER_LIKE) or self._default(_TV_LIKE)
                if not targets:
                    return None
            if not targets:
                return unknown(cmd.target)
            action = {"set": "volume", "up": "volume_up", "down": "volume_down"}[cmd.action]
            return self._apply(targets, action, cmd.value, plang)

        if cmd.kind == "mute":
            targets = self.resolve(cmd.target)
            if not targets and not cmd.target:
                targets = self._default(_SPEAKER_LIKE) or self._default(_TV_LIKE)
                if not targets:
                    return None
            if not targets:
                return unknown(cmd.target)
            return self._apply(targets, cmd.action, None, plang)

        if cmd.kind == "state":
            if cmd.action == "list":
                return self._state_list(cmd.target, cmd.value == "on", lang, plang)
            targets = self.resolve(cmd.target)
            if not targets:
                return unknown(cmd.target)
            if cmd.action == "when":
                return self._state_when(targets[0], cmd.value == "on", lang, plang)
            return "; ".join(self._state_ask_one(d, cmd.value == "on", lang, plang) for d in targets[:3])

        return None

    def _apply(self, targets: list[dict], action: str, value, lang: str) -> str:
        if action == "brightness_step":
            outs = []
            for d in targets:
                try:
                    cur = self._current_brightness(d)
                    outs.append(self.control(d["id"], "brightness", min(max(cur + int(value), 1), 100)))
                except HomeError as exc:
                    outs.append(f"{d['name']}: {exc}")
            return "; ".join(outs)
        outs = []
        for d in targets:
            try:
                outs.append(self.control(d["id"], action, value))
            except HomeError as exc:
                outs.append(f"{d['name']}: {exc}")
        return "; ".join(outs)

    def _current_brightness(self, d: dict) -> int:
        if d["driver"] == "hue":
            bridge = self.hue_bridge((json.loads(d["extra"] or "{}") or {}).get("bridge_ip", ""))
            if bridge and bridge.username:
                return bridge.lights().get(d["address"], {}).get("bri", 100)
        if d["driver"] == "matter":
            try:
                node_id, endpoint = (int(x) for x in d["address"].split(":"))
                return self._mm().state(node_id, endpoint).get("bri", 100)
            except HomeError:
                pass
        return 100

    # -- state questions ------------------------------------------------------------
    @staticmethod
    def _ago(ts: float, lang: str) -> str:
        mins = max(0, int((time.time() - ts) / 60))
        if mins < 1:
            return "अभी" if lang == "hi" else "just now"
        if mins < 60:
            return f"{mins} मिनट पहले" if lang == "hi" else f"{mins} minute{'s' if mins > 1 else ''} ago"
        hours = mins // 60
        if hours < 24:
            return f"{hours} घंटे पहले" if lang == "hi" else f"{hours} hour{'s' if hours > 1 else ''} ago"
        day = datetime.fromtimestamp(ts).strftime("%b %-d") if os.name != "nt" else datetime.fromtimestamp(ts).strftime("%b %d")
        return f"{day} को" if lang == "hi" else f"on {day}"

    def _answer(self, name: str, on: bool, want_on: bool, extra: str, lang: str, plang: str) -> str:
        yes = (on == want_on)
        if lang == "hi":
            return phrase("state_answer", plang, answer="हाँ" if yes else "नहीं", name=name,
                          st="चालू" if on else "बंद", extra=extra)
        return phrase("state_answer", plang, answer="Yes" if yes else "No", name=name,
                      st="on" if on else "off", extra=extra)

    def _state_ask_one(self, d: dict, want_on: bool, lang: str, plang: str) -> str:
        if d["kind"] in _TV_LIKE + _SPEAKER_LIKE and d["driver"] == "cast":
            try:
                player = self.cast.get_status(*self._cast_args(d))["player"]
            except HomeError:
                return phrase("home_error", plang, detail=f"can't reach {d['name']}")
            on = player in ("PLAYING", "PAUSED", "BUFFERING")
            extra = {"PLAYING": " (playing)", "PAUSED": " (paused)"}.get(player, "")
            return self._answer(d["name"], on, want_on, extra, lang, plang)
        if d["kind"] not in _LIGHT_LIKE:
            return phrase("home_error", plang, detail=f"can't tell about {d['name']}")
        try:
            on, bri = self.read_live(d)
            if self.store.set_device_state(d["id"], on, bri, "ask"):
                self.store.log_device_event(d["id"], "ask", on, bri, "on" if on else "off")
        except HomeError:
            known = self.store.get_device_states().get(d["id"])
            if not known or known["on"] is None:
                return phrase("state_never", plang, name=d["name"])
            ago = self._ago(known["ts"], lang)
            st = ("चालू" if known["on"] else "बंद") if lang == "hi" else ("on" if known["on"] else "off")
            return phrase("state_stale", plang, name=d["name"], st=st, ago=ago)
        extra = f" ({bri}%)" if on and bri else ""
        return self._answer(d["name"], bool(on), want_on, extra, lang, plang)

    def _state_list(self, room: str, want_on: bool, lang: str, plang: str) -> str:
        devices = [d for d in self.store.list_devices(enabled_only=True) if d["kind"] in _LIGHT_LIKE]
        if room:
            devices = [d for d in devices if room.lower() in f"{d['room']} {d['name']}".lower()]
            if not devices:
                return phrase("home_unknown", plang, name=room)
        if not devices:
            return phrase("home_no_devices", plang)
        try:
            self.refresh_states("ask")
        except HomeError:
            pass
        states = self.store.get_device_states()
        matching = [d["name"] for d in devices
                    if bool(states.get(d["id"], {}).get("on")) == want_on
                    and states.get(d["id"], {}).get("on") is not None]
        if not matching:
            key = "state_all_off" if want_on else "state_all_on"
            out = phrase(key, plang)
        else:
            key = "state_list_on" if want_on else "state_list_off"
            out = phrase(key, plang, items=join_names(matching, lang))
        tvs = [d for d in self.store.list_devices(enabled_only=True) if d["kind"] in _TV_LIKE + _SPEAKER_LIKE]
        if tvs and not room:
            out += " " + phrase("state_tv_note", plang)
        return out

    def _state_when(self, d: dict, want_on: bool, lang: str, plang: str) -> str:
        if d["kind"] not in _LIGHT_LIKE:
            return phrase("home_error", plang, detail=f"I keep no history for {d['name']}")
        ev = self.store.last_transition(d["id"], want_on)
        st_word = ("on" if want_on else "off")
        if lang == "hi":
            st_word = "चालू" if want_on else "बंद"
        if not ev:
            known = self.store.get_device_states().get(d["id"], {})
            cur = "?"
            if known.get("on") is not None:
                cur = ("चालू" if known["on"] else "बंद") if lang == "hi" else ("on" if known["on"] else "off")
                return phrase("state_no_record", plang, name=d["name"], st=cur)
            return phrase("state_never", plang, name=d["name"])
        src = {"sonku": " — from here", "poll": " — outside Sonku", "ask": ""}.get(ev["source"], "")
        if lang == "hi":
            src = {"sonku": " — यहाँ से", "poll": " — बाहर से"}.get(ev["source"], "")
        return phrase("state_when", plang, name=d["name"], st=st_word, ago=self._ago(ev["ts"], lang), src=src)

    def _friendly(self, exc: HomeError, target: str, lang: str) -> str:
        msg = str(exc)
        if msg.startswith("unknown-speaker:"):
            return phrase("home_unknown", lang, name=target)
        if msg == "no-bridge":
            return phrase("home_hue_none", lang)
        return phrase("home_error", lang, detail=msg)

    def handle_text(self, text: str, lang: str = "en") -> str | None:
        """Parse + run one line. None = not a home command (or home is off)."""
        if not self.s.home_enabled:
            return None
        cmd = parse_home_command(text)
        if cmd is None:
            return None
        try:
            return self.execute(cmd, lang)
        except HomeError as exc:
            return self._friendly(exc, cmd.target, phrase_lang("home_error", lang))
