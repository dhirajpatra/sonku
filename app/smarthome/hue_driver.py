"""Philips Hue driver: bridge discovery, link-button pairing and light control.

Plain ``requests`` against the local Hue API — no extra package needed. Pairing
needs one physical press of the bridge button (by voice: say "pair my lights",
press, say "done"; or do it in the admin panel).
"""
from __future__ import annotations

import logging

import requests

from app.smarthome import HomeError

log = logging.getLogger("sonku.hue")

DISCOVERY_URL = "https://discovery.meethue.com/"
TIMEOUT = 8


class HueError(HomeError):
    pass


class NeedLinkButton(HueError):
    """Pairing reached the bridge, but its button was not pressed within time."""


def discover_bridges() -> list[dict]:
    """Ask Philips where the local bridges are. [] when offline (use the panel to type the IP)."""
    try:
        r = requests.get(DISCOVERY_URL, timeout=TIMEOUT)
        r.raise_for_status()
        return [{"id": b.get("id", ""), "ip": b.get("internalipaddress", "")} for b in r.json() if b.get("internalipaddress")]
    except (requests.RequestException, ValueError) as exc:
        log.warning("Hue discovery failed (%s); enter the bridge IP manually", exc)
        return []


class HueBridge:
    def __init__(self, ip: str, username: str | None = None):
        self.ip = ip
        self.username = username

    def _url(self, path: str) -> str:
        base = f"http://{self.ip}/api"
        return f"{base}/{self.username}{path}" if self.username else f"{base}{path}"

    def _call(self, method: str, path: str, payload: dict | None = None):
        try:
            r = requests.request(method, self._url(path), json=payload, timeout=TIMEOUT)
        except requests.RequestException as exc:
            raise HueError(f"bridge at {self.ip} did not answer: {exc}") from exc
        if r.status_code != 200:
            raise HueError(f"bridge at {self.ip} answered HTTP {r.status_code}")
        try:
            body = r.json()
        except ValueError as exc:
            raise HueError(f"bridge at {self.ip} answered garbage: {exc}") from exc
        if isinstance(body, list) and body and "error" in body[0]:
            err = body[0]["error"]
            if err.get("type") == 101:
                raise NeedLinkButton("press the round button on the Hue bridge first")
            raise HueError(err.get("description", f"Hue error {err.get('type')}"))
        return body

    def pair(self, devicetype: str = "sonku#robot") -> str:
        """Create an API key. Raises NeedLinkButton until the bridge button is pressed."""
        body = self._call("POST", "", {"devicetype": devicetype})
        self.username = body[0]["success"]["username"]
        log.info("paired with Hue bridge at %s", self.ip)
        return self.username

    def lights(self) -> dict[str, dict]:
        """{id: {name, on, bri (1-100), reachable}}."""
        if not self.username:
            raise HueError("not paired with the Hue bridge yet")
        out = {}
        for lid, info in (self._call("GET", "/lights") or {}).items():
            state = info.get("state", {})
            out[str(lid)] = {
                "name": info.get("name", f"Light {lid}"),
                "on": bool(state.get("on")),
                "bri": max(1, round(state.get("bri", 254) / 254 * 100)),
                "reachable": bool(state.get("reachable", True)),
            }
        return out

    def set_state(self, lid: str, on: bool | None = None, bri01: int | None = None) -> None:
        if not self.username:
            raise HueError("not paired with the Hue bridge yet")
        payload: dict = {}
        if on is not None:
            payload["on"] = on
        if bri01 is not None:
            payload["bri"] = min(max(int(bri01), 1), 100) * 254 // 100
            if on is None:
                payload["on"] = True  # setting brightness on a dark Hue also wakes it
        self._call("PUT", f"/lights/{lid}/state", payload)
