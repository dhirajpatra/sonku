"""Google Cast driver: Chromecasts, Google TVs and Nest speakers over the LAN.

Uses ``pychromecast`` (lazy import: the robot runs fine without it, Cast features
just report "not installed"). Devices answer on port 8009 with no pairing step,
so a scan is all it takes to connect.
"""
from __future__ import annotations

import logging
import uuid as _uuid

from app.smarthome import HomeError

log = logging.getLogger("sonku.cast")

_SPEAKER_HINTS = ("home", "nest", "audio", "speaker", "mini", "max", "google")
_PORT = 8009


class CastError(HomeError):
    pass


def available() -> bool:
    try:
        import pychromecast  # noqa: F401
    except ImportError:
        return False
    return True


def _pc():
    try:
        import pychromecast
    except ImportError as exc:
        raise CastError("Chromecast control is not installed (pip install pychromecast)") from exc
    return pychromecast


def _kind_of(model: str, name: str, cast_type: str | None) -> str:
    if (cast_type or "").lower() == "audio":
        return "speaker"
    hay = f"{model} {name}".lower()
    return "speaker" if any(h in hay for h in _SPEAKER_HINTS) else "tv"


def discover(timeout: float = 5) -> list[dict]:
    """Find Cast devices on the LAN. Returns name/uuid/host/model/kind dicts."""
    pc = _pc()
    try:
        found, browser = pc.get_chromecasts(timeout=timeout)
    except Exception as exc:
        raise CastError(f"scan failed: {exc}") from exc
    try:
        out = []
        for cc in found:
            host = (cc.uri or "").split(":")[0]
            out.append({
                "name": cc.name or "Unknown Cast",
                "uuid": str(cc.uuid),
                "host": host,
                "model": cc.model_name or "",
                "kind": _kind_of(cc.model_name or "", cc.name or "", getattr(cc, "cast_type", None)),
            })
        return out
    finally:
        try:
            pc.stop_discovery(browser)
        except Exception:
            pass


def _connect(host: str, uuid_str: str, name: str = "", model: str = "", timeout: float = 8):
    """Fast direct connection by remembered host, with one discovery-based retry."""
    pc = _pc()
    try:
        uid = _uuid.UUID(uuid_str) if uuid_str else None
    except ValueError:
        uid = None
    try:
        cc = pc.get_chromecast_from_host((host, _PORT, uid, model or None, name or None))
        cc.wait(timeout=timeout)
        return cc
    except Exception as first:
        log.info("direct Cast connect to %s failed (%s); re-scanning", host, first)
    for dev in discover(timeout=timeout):
        if uuid_str and dev["uuid"] != uuid_str:
            continue
        cc = pc.get_chromecast_from_host((dev["host"], _PORT, _uuid.UUID(dev["uuid"]), dev["model"] or None, dev["name"]))
        cc.wait(timeout=timeout)
        return cc
    raise CastError(f"{name or 'device'} is not reachable (is it on and on the same Wi-Fi?)")


def _run(host: str, uuid_str: str, name: str, model: str, fn, *args):
    cc = _connect(host, uuid_str, name, model)
    try:
        return fn(cc, *args)
    except HomeError:
        raise
    except Exception as exc:
        raise CastError(f"{name or 'device'} did not respond: {exc}") from exc
    finally:
        try:
            cc.disconnect(timeout=5)
        except Exception:
            pass


def set_volume(host: str, uuid_str: str, name: str, model: str, level01: float) -> None:
    _run(host, uuid_str, name, model, lambda cc: cc.set_volume(min(max(level01, 0.0), 1.0)))


def volume_step(host: str, uuid_str: str, name: str, model: str, up: bool) -> None:
    _run(host, uuid_str, name, model, lambda cc: cc.volume_up() if up else cc.volume_down())


def set_muted(host: str, uuid_str: str, name: str, model: str, muted: bool) -> None:
    def do(cc) -> None:
        fn = getattr(cc, "set_volume_muted", None)
        if fn is None:
            raise CastError("mute is not supported on this speaker")
        fn(muted)

    _run(host, uuid_str, name, model, do)


def media(host: str, uuid_str: str, name: str, model: str, op: str) -> None:
    """op is one of play, pause, stop."""

    def do(cc) -> None:
        cc.wait()
        mc = cc.media_controller
        if op == "play":
            mc.play()
        elif op == "pause":
            mc.pause()
        else:
            mc.stop()

    _run(host, uuid_str, name, model, do)


def play_url(host: str, uuid_str: str, name: str, model: str, url: str, mime: str, title: str = "Sonku") -> None:
    buffered = mime.startswith("video/") or url.lower().split("?")[0].endswith((".mp3", ".mp4", ".m4a", ".wav", ".ogg"))

    def do(cc) -> None:
        cc.wait()
        cc.media_controller.play_media(url, mime, title=title, stream_type="BUFFERED" if buffered else "LIVE")

    _run(host, uuid_str, name, model, do)


def quit_app(host: str, uuid_str: str, name: str, model: str) -> None:
    _run(host, uuid_str, name, model, lambda cc: cc.quit_app())


def get_status(host: str, uuid_str: str, name: str, model: str) -> dict:
    def do(cc) -> dict:
        cc.wait()
        st, ms = cc.status, cc.media_controller.status
        return {
            "volume": round((st.volume_level or 0) * 100) if st else None,
            "muted": bool(st.volume_muted) if st else False,
            "app": (cc.app_display_name or cc.app_id or "") if st else "",
            "player": (ms.player_state if ms else "UNKNOWN") or "UNKNOWN",
        }

    return _run(host, uuid_str, name, model, do)
