"""Routines engine: triggers (daily time, someone home, everyone left) run actions
(device control, announcements, speech, volume, pause/resume, backup, HTTP calls).

Presence comes from the camera watcher (any face = home; no face for
ROUTINE_AWAY_MIN = away). Time uses the Pi's local clock. The first presence
reading after a start never fires anything: only real transitions do.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from datetime import datetime, timedelta
from difflib import SequenceMatcher

from app.core.phrases import join_names, phrase, phrase_lang

log = logging.getLogger("sonku.routines")

TIME_RE = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")
ACTION_TYPES = ("device", "announce", "say", "volume", "pause", "resume", "backup", "http")


class RoutineError(Exception):
    pass


def validate_routine(name: str, triggers, actions, only_when: str = "any") -> tuple[str, str, str]:
    """Check panel/API input; returns canonical (triggers_json, actions_json, only_when)."""
    name = (name or "").strip()
    if not name or len(name) > 60:
        raise RoutineError("give the routine a name (1-60 characters)")
    if only_when not in ("any", "home", "away"):
        raise RoutineError("only_when must be any, home or away")
    if not isinstance(triggers, list) or not (1 <= len(triggers) <= 8):
        raise RoutineError("a routine needs 1-8 triggers")
    clean_triggers = []
    for t in triggers:
        if not isinstance(t, dict) or t.get("type") not in ("time", "arrive", "leave", "manual"):
            raise RoutineError("each trigger needs a type: time, arrive, leave or manual")
        if t["type"] == "time":
            m = TIME_RE.match(str(t.get("at", "")))
            if not m:
                raise RoutineError("time triggers need 'at' as HH:MM (24 h)")
            days = t.get("days", [0, 1, 2, 3, 4, 5, 6])
            if not isinstance(days, list) or not days or any(d not in range(7) for d in days):
                raise RoutineError("days must be numbers 0 (Mon) - 6 (Sun)")
            clean_triggers.append({"type": "time", "at": m.group(0), "days": sorted(set(days))})
        else:
            clean_triggers.append({"type": t["type"]})
    if not isinstance(actions, list) or not (1 <= len(actions) <= 20):
        raise RoutineError("a routine needs 1-20 actions")
    clean_actions = []
    for a in actions:
        if not isinstance(a, dict) or a.get("type") not in ACTION_TYPES:
            raise RoutineError(f"each action needs a type: {', '.join(ACTION_TYPES)}")
        kind = a["type"]
        if kind == "device":
            if not isinstance(a.get("device_id"), int) or not a.get("action"):
                raise RoutineError("device actions need device_id and action")
            clean_actions.append({"type": kind, "device_id": a["device_id"], "action": str(a["action"]),
                                  "value": a.get("value")})
        elif kind in ("announce", "say"):
            text = str(a.get("text", "")).strip()
            if not text or len(text) > 300:
                raise RoutineError(f"{kind} actions need text (1-300 characters)")
            clean_actions.append({"type": kind, "text": text, "target": str(a.get("target", "")),
                                  "lang": str(a.get("lang", "en"))[:8]})
        elif kind == "volume":
            try:
                v = int(a.get("value"))
            except (TypeError, ValueError):
                raise RoutineError("volume actions need value 0-100")
            if not 0 <= v <= 100:
                raise RoutineError("volume actions need value 0-100")
            clean_actions.append({"type": kind, "value": v})
        elif kind == "http":
            url = str(a.get("url", "")).strip()
            method = str(a.get("method", "GET")).upper()
            if not url.startswith(("http://", "https://")) or len(url) > 500:
                raise RoutineError("http actions need an http(s) url")
            if method not in ("GET", "POST"):
                raise RoutineError("http actions support GET and POST")
            clean_actions.append({"type": kind, "method": method, "url": url, "body": str(a.get("body", ""))[:2000]})
        else:
            clean_actions.append({"type": kind})
    return json.dumps(clean_triggers), json.dumps(clean_actions), only_when


class AutomationEngine(threading.Thread):
    def __init__(self, rt, tick_sec: float = 15.0):
        super().__init__(daemon=True, name="automation")
        self.rt = rt
        self.s = rt.s
        self.tick_sec = tick_sec
        self._stop_evt = threading.Event()
        self._present: bool | None = None  # None = not observed yet
        self._empty_since = 0.0
        self.last_tick = 0.0

    def stop(self) -> None:
        self._stop_evt.set()

    def run(self) -> None:
        self._stop_evt.wait(10)  # let the camera + watcher settle first
        while not self._stop_evt.is_set():
            try:
                self.tick()
            except Exception:
                log.exception("routine tick failed")
            self._stop_evt.wait(self.tick_sec)

    # -- presence ---------------------------------------------------------------
    def home_state(self) -> str:
        """home | away | unknown (unknown = no camera, or nothing seen yet)."""
        if self._present is None:
            return "unknown"
        return "home" if self._present else "away"

    def _poll_presence(self, now: float) -> str | None:
        """Update home/away from the watcher. Returns 'arrive'/'leave' on transition."""
        w = self.rt.watcher
        if w is None:
            return None
        face = bool(w.snapshot().face_present)
        if self._present is None:  # first reading sets the baseline, fires nothing
            self._present = face
            self._empty_since = 0.0 if face else now
            return None
        if face:
            self._empty_since = 0.0
            if not self._present:
                self._present = True
                return "arrive"
            return None
        if self._present:
            if not self._empty_since:
                self._empty_since = now
            elif now - self._empty_since >= max(1, self.s.routine_away_min) * 60:
                self._present = False
                self._empty_since = 0.0
                return "leave"
        return None

    # -- tick ---------------------------------------------------------------------
    def tick(self, now: datetime | None = None) -> None:
        if not self.s.automation_enabled:
            return
        now = now or datetime.now()
        self.last_tick = time.time()
        event = self._poll_presence(time.time())
        for row in self.rt.store.list_routines():
            if not row["enabled"]:
                continue
            try:
                triggers = json.loads(row["triggers"] or "[]")
            except ValueError:
                continue
            for t in triggers:
                if t.get("type") == "time" and self._time_due(row, t, now):
                    key = f"{now:%Y-%m-%d} {t['at']}"
                    self.rt.store.update_routine(row["id"], last_fired=key)  # claim it before running
                    self.run_routine(row["id"], f"time {t['at']}")
                elif event and t.get("type") == event:
                    self.run_routine(row["id"], event)

    @staticmethod
    def _time_due(row: dict, trigger: dict, now: datetime) -> bool:
        if now.strftime("%H:%M") != trigger.get("at") or now.weekday() not in trigger.get("days", []):
            return False
        return row.get("last_fired") != f"{now:%Y-%m-%d} {trigger['at']}"

    def next_run(self, row: dict, now: datetime | None = None) -> float | None:
        """Next scheduled fire as epoch seconds (time triggers only)."""
        now = now or datetime.now()
        try:
            triggers = json.loads(row["triggers"] or "[]")
        except ValueError:
            return None
        best = None
        for t in triggers:
            if t.get("type") != "time":
                continue
            hh, mm = int(t["at"][:2]), int(t["at"][3:])
            for ahead in range(8):  # today + next 7 days covers every weekday pattern
                day = now + timedelta(days=ahead)
                if day.weekday() in t.get("days", []) and day.replace(hour=hh, minute=mm, second=0) > now:
                    ts = day.replace(hour=hh, minute=mm, second=0).timestamp()
                    best = ts if best is None else min(best, ts)
                    break
        return best

    # -- execution ------------------------------------------------------------------
    def run_routine(self, rid: int, trigger: str = "manual") -> dict:
        row = self.rt.store.get_routine(rid)
        if row is None:
            raise RoutineError("no such routine")
        if not self.s.automation_enabled:
            raise RoutineError("routines are turned off")
        if not row["enabled"]:
            raise RoutineError(f"'{row['name']}' is disabled")
        state = self.home_state()
        if row["only_when"] in ("home", "away") and state not in ("unknown", row["only_when"]):
            detail = f"skipped ({row['only_when']} only, currently {state})"
            self.rt.store.record_run(rid, trigger, True, detail)
            return {"ok": True, "skipped": True, "detail": detail}
        try:
            actions = json.loads(row["actions"] or "[]")
        except ValueError:
            raise RoutineError("routine has broken actions; edit and save it again")
        outs, failed = [], 0
        for a in actions:
            try:
                outs.append(self._do_action(a))
            except Exception as exc:
                failed += 1
                outs.append(f"{a.get('type')}: {exc}")
        ok = failed == 0
        detail = "; ".join(outs) if outs else "no actions"
        self.rt.store.record_run(rid, trigger, ok, detail)
        log.info("routine '%s' ran via %s: %s", row["name"], trigger, detail)
        return {"ok": ok, "detail": detail}

    def _do_action(self, a: dict) -> str:
        kind = a["type"]
        if kind == "device":
            if not self.s.home_enabled:
                raise RoutineError("smart home is off")
            return self.rt.home.control(a["device_id"], a["action"], a.get("value"))
        if kind == "announce":
            if not self.s.home_enabled:
                raise RoutineError("smart home is off")
            return self.rt.home.announce(a["text"], a.get("target", ""), a.get("lang", "en") or "en")
        if kind == "say":
            self.rt.orch.say(a["text"], a.get("lang", "en") or "en")
            return f"said '{a['text'][:60]}'"
        if kind == "volume":
            v = self.s.set_value("audio_output_volume", a["value"])
            self.rt.store.save_setting("audio_output_volume", v)
            return f"volume {v}%"
        if kind == "pause":
            self.rt.orch.paused = True
            return "paused listening"
        if kind == "resume":
            self.rt.orch.paused = False
            return "resumed listening"
        if kind == "backup":
            files = self.rt.drive.backup(self.rt.store)["files"]
            return f"backed up {len(files)} files"
        if kind == "http":
            import requests

            try:
                if a["method"] == "POST":
                    r = requests.post(a["url"], data=a.get("body", ""), timeout=10)
                else:
                    r = requests.get(a["url"], timeout=10)
            except requests.RequestException as exc:
                raise RoutineError(f"http failed: {exc}") from exc
            if r.status_code >= 300:
                raise RoutineError(f"http answered {r.status_code}")
            return f"http {r.status_code}"
        raise RoutineError(f"unknown action '{kind}'")

    # -- voice ----------------------------------------------------------------------
    def handle_text(self, text: str, lang: str = "en") -> str | None:
        from app.automation.commands import parse_routine_command

        cmd = parse_routine_command(text)
        if cmd is None:
            return None
        if not self.s.automation_enabled:
            return phrase("routine_off", phrase_lang("routine_off", lang))
        routines = [r for r in self.rt.store.list_routines() if r["enabled"]]
        if not routines:
            return phrase("routine_none", phrase_lang("routine_none", lang))
        if cmd[0] == "list":
            return phrase("routine_list", phrase_lang("routine_list", lang),
                          items=join_names([r["name"] for r in routines], lang))
        want = cmd[1].lower()
        scored = [(max(SequenceMatcher(None, want, r["name"].lower()).ratio(),
                       0.95 if want in r["name"].lower() or r["name"].lower() in want else 0.0), r)
                  for r in routines]
        best = max(scored, default=(0.0, None))
        if best[1] is None or best[0] < 0.55:
            return None  # "start the movie" is conversation, not a routine
        try:
            out = self.run_routine(best[1]["id"], "voice")
        except RoutineError as exc:
            return phrase("routine_error", phrase_lang("routine_error", lang), detail=exc)
        detail = out["detail"] if len(out["detail"]) <= 200 else out["detail"][:200] + "…"
        return phrase("routine_ran", phrase_lang("routine_ran", lang), name=best[1]["name"], detail=detail)

    def status(self) -> dict:
        routines = self.rt.store.list_routines()
        return {"enabled": self.s.automation_enabled, "routines": len(routines),
                "active": sum(1 for r in routines if r["enabled"]),
                "home": self.home_state(), "last_tick": self.last_tick}
