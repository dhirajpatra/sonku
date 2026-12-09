"""Matter controller: commission and control Matter lights, plugs and switches over Wi-Fi.

Talks (websocket) to the official Matter Server — the same stack Home Assistant uses —
so Sonku does not reimplement Matter crypto or BLE itself. Run it once on the Pi::

    docker run -d --name matter-server --restart=unless-stopped --network=host \\
      ghcr.io/home-assistant-libs/python-matter-server:stable

New devices join Matter through the Google Home app on the phone (that is where BLE
pairing happens); sharing one from the app gives an 11-digit code that Sonku uses to
commission the same device into its own fabric (standard Matter multi-admin). From
then on Sonku controls it locally, with no cloud round-trip.

The client library is asyncio; this module hides one event loop in a daemon thread
behind plain blocking calls, so the rest of Sonku stays synchronous.
"""
from __future__ import annotations

import asyncio
import logging
import threading

from app.smarthome import HomeError

log = logging.getLogger("sonku.matter")

DEFAULT_URL = "ws://localhost:5580/ws"


class MatterError(HomeError):
    pass


def available() -> bool:
    try:
        import aiohttp  # noqa: F401
        import matter_server.client  # noqa: F401
    except ImportError:
        return False
    return True


def commission_route(code: str) -> tuple[str, str]:
    """An 11-digit share code from the Google Home app is a setup PIN (already on the
    network); anything else (MT: manual code, QR payload) goes to code commissioning."""
    digits = "".join(ch for ch in code if ch.isdigit())
    if digits and len(digits) == 11 and digits == "".join(ch for ch in code if not ch.isspace() and ch != "-"):
        return "pin", digits
    if not code.strip():
        raise MatterError("paste the pairing code first")
    return "code", code.strip()


def _kinds():
    from matter_server.client.models import device_types as dt

    return dt


def summarize_node(node) -> dict:
    """One JSON-safe dict per node: name, availability and controllable endpoints."""
    dt = _kinds()
    dimmable = {dt.DimmableLight, dt.ColorTemperatureLight, dt.ExtendedColorLight, dt.DimmablePlugInUnit}
    lights = {dt.OnOffLight} | dimmable
    plugs = {dt.OnOffPlugInUnit, dt.OnOffPowerPlug} if hasattr(dt, "OnOffPowerPlug") else {dt.OnOffPlugInUnit}
    plugs |= {dt.DimmablePlugInUnit}
    skip = {dt.RootNode, dt.Aggregator}
    endpoints = []
    for ep_id, ep in sorted(node.endpoints.items()):
        types = set(ep.device_types or ())
        if not types or types <= skip:
            continue  # root/aggregator endpoints are not devices
        if types & lights:
            kind, dim = "light", bool(types & dimmable) or _has_level(ep)
        elif types & plugs:
            kind, dim = "switch", bool(types & dimmable)
        elif _has_onoff(ep):
            kind, dim = "switch", _has_level(ep)
        else:
            continue  # sensors, buttons and the like: visible in the app, not controllable here
        endpoints.append({"id": ep_id, "kind": kind, "dimmable": dim})
    return {"node_id": node.node_id, "name": node.name or f"Matter {node.node_id}",
            "available": node.available, "endpoints": endpoints}


def _has_onoff(ep) -> bool:
    from chip.clusters import Objects as Clusters

    return ep.has_cluster(Clusters.OnOff)


def _has_level(ep) -> bool:
    from chip.clusters import Objects as Clusters

    return ep.has_cluster(Clusters.LevelControl)


class Matter:
    def __init__(self, url: str = DEFAULT_URL):
        if not available():
            raise MatterError("Matter control is not installed (pip install python-matter-server)")
        self.url = url or DEFAULT_URL
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True, name="matter-loop")
        self._thread.start()
        self._client = None
        self._session = None
        self._lock = threading.Lock()

    def _run(self, coro, timeout: float = 60):
        try:
            return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout=timeout)
        except HomeError:
            raise
        except Exception as exc:
            raise MatterError(self._friendly(exc)) from exc

    @staticmethod
    def _friendly(exc: Exception) -> str:
        msg = str(exc) or type(exc).__name__
        if "Connect call failed" in msg or "Cannot connect" in msg or "Connection refused" in msg:
            return "cannot reach the Matter server. Is it running? See the Home tab."
        return msg

    def _ensure(self):
        with self._lock:
            if self._client is not None:
                return self._client

            async def _open():
                import aiohttp

                from matter_server.client import MatterClient

                session = aiohttp.ClientSession()
                client = MatterClient(self.url, session)
                ready = asyncio.Event()
                task = asyncio.create_task(client.start_listening(ready))
                await asyncio.wait_for(ready.wait(), timeout=30)
                return session, client, task

            try:
                self._session, self._client, self._task = self._run(_open(), timeout=40)
            except MatterError:
                self._client = None
                raise
            log.info("connected to Matter server at %s", self.url)
            return self._client

    def close(self) -> None:
        with self._lock:
            client, session = self._client, self._session
            self._client, self._session = None, None
        if client is None:
            return

        async def _close():
            try:
                await client.disconnect()
            finally:
                await session.close()

        try:
            self._run(_close(), timeout=10)
        except MatterError:
            pass

    # -- commissioning ----------------------------------------------------------
    def commission(self, code: str, timeout: float = 180) -> dict:
        """Commission with a share/pairing code from the Google Home app. Returns the node summary."""
        kind, value = commission_route(code)
        client = self._ensure()

        async def _do():
            if kind == "pin":
                data = await client.commission_on_network(int(value))
            else:
                data = await client.commission_with_code(value)
            node = None
            for _ in range(15):  # the interviewed node arrives over the event stream
                try:
                    node = client.get_node(data.node_id)
                    break
                except KeyError:
                    await asyncio.sleep(1)
            if node is None:
                return data.node_id, {"node_id": data.node_id, "name": f"Matter {data.node_id}",
                                      "available": True, "endpoints": []}
            return data.node_id, summarize_node(node)

        try:
            node_id, summary = self._run(_do(), timeout=timeout)
        except MatterError as exc:
            raise MatterError(f"pairing failed: {exc}") from exc
        log.info("commissioned Matter node %s", node_id)
        return summary

    # -- nodes ------------------------------------------------------------------
    def nodes(self) -> list[dict]:
        client = self._ensure()

        async def _do():
            return [summarize_node(n) for n in client.get_nodes()]

        return self._run(_do())

    def remove(self, node_id: int) -> None:
        client = self._ensure()
        self._run(client.remove_node(node_id))

    # -- control ----------------------------------------------------------------
    def set_onoff(self, node_id: int, endpoint: int, on: bool) -> None:
        from chip.clusters import Objects as Clusters

        client = self._ensure()
        cmd = Clusters.OnOff.Commands.On() if on else Clusters.OnOff.Commands.Off()
        self._run(client.send_device_command(node_id, endpoint, cmd))

    def toggle(self, node_id: int, endpoint: int) -> None:
        from chip.clusters import Objects as Clusters

        client = self._ensure()
        self._run(client.send_device_command(node_id, endpoint, Clusters.OnOff.Commands.Toggle()))

    def set_brightness(self, node_id: int, endpoint: int, pct: int) -> None:
        from chip.clusters import Objects as Clusters

        client = self._ensure()
        level = min(max(int(pct), 1), 100) * 254 // 100
        cmd = Clusters.LevelControl.Commands.MoveToLevelWithOnOff(level=level, transitionTime=0)
        self._run(client.send_device_command(node_id, endpoint, cmd))

    def state(self, node_id: int, endpoint: int) -> dict:
        from chip.clusters import Objects as Clusters

        client = self._ensure()

        async def _do():
            node = client.get_node(node_id)
            out: dict = {}
            try:
                out["on"] = bool(node.get_attribute_value(endpoint, Clusters.OnOff, Clusters.OnOff.Attributes.OnOff))
            except (KeyError, AttributeError):
                pass
            try:
                level = node.get_attribute_value(endpoint, Clusters.LevelControl, Clusters.LevelControl.Attributes.CurrentLevel)
                out["bri"] = max(1, round((level or 254) / 254 * 100))
            except (KeyError, AttributeError, TypeError):
                pass
            return out

        return self._run(_do())
