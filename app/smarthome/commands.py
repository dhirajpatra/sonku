"""Rule-based smart-home understanding. No model calls, so lights react instantly.

`parse_home_command` returns a Command, or None when the text is not a home
command (it then goes to the LLM as usual).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_URL = re.compile(r"https?://\S+", re.I)
_NUM = re.compile(r"(\d{1,3})\s*(?:percent|%)?")

_POWER_ON = re.compile(r"\b(turn|switch|power)\s+(on)\b\s*(?:the\s+)?(.*?)\s*$", re.I)
_POWER_OFF = re.compile(r"\b(turn|switch|power)\s+(off)\b\s*(?:the\s+)?(.*?)\s*$", re.I)
_POWER_FLIP = re.compile(r"\b(turn|switch)\s+(?:the\s+)?(.+?)\s+(on|off)\b", re.I)
_POWER_BARE = re.compile(r"\b(lights?|lamps?|bulbs?|tvs?|televisions?|speakers?|chromecasts?)\s+(on|off)\b", re.I)
_TOGGLE = re.compile(r"\btoggle\s+(?:the\s+)?(.+)", re.I)
_STATE_DID = re.compile(r"\bdid i leave\b\s*(?:the\s+)?(.+?)\s+(on|off)\b(?:\s+in\s+(?:the\s+)?(.+?))?\s*[?.!]*\s*$", re.I)
_STATE_IS = re.compile(r"\bis\b\s*(?:the\s+)?(.+?)\s+(on|off)\b(?:\s+in\s+(?:the\s+)?(.+?))?\s*[?.!]*\s*$", re.I)
_STATE_WHAT = re.compile(r"\bwhat(?:'s| is| did i leave)\s+(on|off)\b(?:\s+in\s+(?:the\s+)?(.+?))?\s*[?.!]*\s*$", re.I)
_STATE_WHEN = re.compile(r"\bwhen did\b\s*(?:the\s+)?(.+?)\s+(?:turn\s+|switch\s+|go\s+)?(on|off)\b\s*[?.!]*\s*$", re.I)
_BRIGHT_SET = re.compile(r"\bset\s+(?:the\s+)?(.+?)\s+brightness\s+to\s+(\d{1,3})", re.I)
_BRIGHT_BARE = re.compile(r"\bbrightness\b\s*(?:to\s+|of\s+|at\s+)?(\d{1,3})", re.I)
_DIM = re.compile(r"\b(dim|brighten)\b\s*(?:the\s+)?(.*?)(?:\s+by\s+" + _NUM.pattern + r")?\s*$", re.I)
_SET_PCT = re.compile(r"\bset\s+(?:the\s+)?(.+?)\s+to\s+" + _NUM.pattern + r"\s*(?:percent|%)?", re.I)
_VOLUME = re.compile(r"\bvolume\b\s*(?:to\s+|of\s+|at\s+)?" + _NUM.pattern, re.I)
_VOLUME_ON = re.compile(r"\bvolume\b.{0,20}?\bon\s+(?:the\s+)?(.+)", re.I)
_LOUDER = re.compile(r"\b(louder|quieter|turn\s+(?:it\s+|the\s+volume\s+)?up|turn\s+(?:it\s+|the\s+volume\s+)?down|"
                     r"volume\s+up|volume\s+down)\b\s*(?:on\s+(?:the\s+)?(.+))?", re.I)
_MUTE = re.compile(r"\b(unmute|mute)\b\s*(?:the\s+)?(.*?)\s*$", re.I)
_MEDIA = re.compile(r"\b(pause|resume|play|stop|quit)\b\s*(?:the\s+)?(.*?)\s*$", re.I)
_APP = re.compile(r"\bopen\s+(youtube|netflix|spotify|prime\s*video|disney\s*\+?|hotstar|jiocinema)\b\s*(?:on\s+(?:the\s+)?(.+))?", re.I)
_ANNOUNCE = re.compile(r"\bannounce\b\s+(.+)", re.I | re.S)
_ANNOUNCE_ON = re.compile(r"^(.*?)\s+(?:on|over|to)\s+(?:the\s+)?(.+?)\s*$", re.I | re.S)
_SCAN = re.compile(r"\b(connect|pair|link|find|scan|search|discover|setup|set\s*up|add)\b.{0,40}"
                   r"\b(google\s*home|googlehome|chromecast|cast\b|smart\s*home|smart\s*devices?|devices?|"
                   r"tvs?|televisions?|speakers?)\b", re.I)
_HUE = re.compile(r"\b(hue|philips|bridge)\b|\b(connect|pair|link|setup|set\s*up|add|find|scan)\b.{0,30}"
                  r"\b(my\s+)?(lights?|l(s?)amps?|bulbs?)\b", re.I)
_LIST = re.compile(r"\b(list|show|what)\b.{0,25}\b(devices|lights)\b", re.I)
_HELP = re.compile(r"\bwhat can you control\b|\b(smart\s*home|google\s*home)\b.{0,25}\b(help|commands?)\b", re.I)
_ALL = re.compile(r"\b(all|everything|everywhere)\b", re.I)
_MATTER = re.compile(r"\bmatter\b", re.I)
_MATTER_VERB = re.compile(r"\b(pair|connect|link|add|setup|set\s*up|commission)\b", re.I)
_BRIDGE = re.compile(
    r"\bpair\b.{0,30}\bgoogle\s*home\b"  # pair with the Google Home app (Sonku itself)
    r"|\b(add|connect)\s+(me|sonku|you)\b.{0,30}\bgoogle\s*home\b"  # add me to Google Home
    r"|\b(pairing|setup)\s*code\b|\bshow\b.{0,20}\b(qr|code)\b", re.I)
_DIGIT_WORDS = {"zero": "0", "oh": "0", "one": "1", "won": "1", "two": "2", "to": "2", "too": "2",
                "three": "3", "four": "4", "for": "4", "five": "5", "six": "6",
                "seven": "7", "eight": "8", "ate": "8", "nine": "9"}


def spoken_digits(text: str) -> str:
    """Digits heard as words or numerals, in order ('one two' -> '12')."""
    heard = text.lower()
    for word, digit in _DIGIT_WORDS.items():
        heard = re.sub(r"\b" + word + r"\b", digit, heard)
    return "".join(re.findall(r"\d", heard))


@dataclass
class Command:
    kind: str  # power|brightness|volume|mute|media|play|app|announce|scan|hue|matter|bridge|list|help|state
    action: str = ""
    target: str = ""  # free text; the manager resolves it to devices
    value: int | str | None = None
    all: bool = False


def _clean_target(text: str) -> str:
    text = re.sub(r"\b(please|now|quickly|still|currently)\b", " ", text, flags=re.I)
    text = re.sub(r"[?.!,]+$", "", text).strip()
    return re.sub(r"\s+", " ", text)


def parse_home_command(text: str) -> Command | None:
    t = text.strip()
    if not t or len(t.split()) > 30:
        return None

    m = _ANNOUNCE.search(t)
    if m:
        msg, target, everywhere = m.group(1).strip(), "", False
        on = _ANNOUNCE_ON.match(msg)
        if on and _ALL.search(on.group(2)):
            msg, everywhere = on.group(1).strip(), True
        elif on:
            msg, target = on.group(1).strip(), _clean_target(on.group(2))
        if msg:
            return Command("announce", "say", target, msg, everywhere)

    url = _URL.search(t)
    if url and re.search(r"\bplay\b", t, re.I):
        target = re.sub(r"\bplay\b", " ", t, flags=re.I)
        target = _URL.sub(" ", target)
        target = re.sub(r"\bon\s+(?:the\s+)?", " ", target, flags=re.I)
        return Command("play", "url", _clean_target(target), url.group(0).rstrip(".,"))

    m = _APP.search(t)
    if m:
        return Command("app", m.group(1).lower(), _clean_target(m.group(2) or ""))

    # State questions before power: "is the TV on" asks, it must not switch anything.
    m = _STATE_DID.search(t) or _STATE_IS.search(t)
    if m:
        target = _clean_target(m.group(1) + (" " + m.group(3) if m.group(3) else ""))
        return Command("state", "ask", target, m.group(2).lower())
    m = _STATE_WHAT.search(t)
    if m:
        return Command("state", "list", _clean_target(m.group(2) or ""), m.group(1).lower())
    m = _STATE_WHEN.search(t)
    if m:
        return Command("state", "when", _clean_target(m.group(1)), m.group(2).lower())

    for pat, action in ((_POWER_ON, "on"), (_POWER_OFF, "off")):
        m = pat.search(t)
        if m:
            target = _clean_target(m.group(3))
            return Command("power", action, "" if _ALL.fullmatch(target) else target, None, bool(_ALL.search(target)))
    m = _POWER_FLIP.search(t)
    if m:
        target = _clean_target(m.group(2))
        return Command("power", m.group(3).lower(), target, None, bool(_ALL.search(target)))
    m = _POWER_BARE.search(t)
    if m:
        return Command("power", m.group(2).lower(), _clean_target(m.group(1)))
    m = _TOGGLE.search(t)
    if m:
        return Command("power", "toggle", _clean_target(m.group(1)))

    if "volume" not in t.lower():
        m = _BRIGHT_SET.search(t)
        if m:
            return Command("brightness", "set", _clean_target(m.group(1)), min(max(int(m.group(2)), 1), 100))
        m = _BRIGHT_BARE.search(t)
        if m:
            before = _clean_target(re.sub(r"\b(set|change|make|put)\b", " ", t[:m.start()], flags=re.I))
            return Command("brightness", "set", before, min(max(int(m.group(1)), 1), 100))
        m = _SET_PCT.search(t)
        if m and re.search(r"\b(lights?|lamps?|bulbs?|brightness)\b", m.group(1), re.I):
            return Command("brightness", "set", _clean_target(m.group(1)), min(max(int(m.group(2)), 1), 100))
    m = _DIM.search(t)
    if m:
        nums = _NUM.findall(t)
        return Command("brightness", "down" if m.group(1).lower() == "dim" else "up",
                       _clean_target(m.group(2)), int(nums[-1]) if nums else 20)

    if "volume" in t.lower() or _LOUDER.search(t):
        nums = _NUM.findall(t)
        if nums and "volume" in t.lower():
            on = _VOLUME_ON.search(t)
            return Command("volume", "set", _clean_target(on.group(1)) if on else "", min(max(int(nums[-1]), 0), 100))
        m = _LOUDER.search(t)
        if m:
            up = m.group(1).lower() in ("louder", "turn up", "turn it up", "turn the volume up", "volume up")
            up = up or "up" in m.group(1).lower()
            return Command("volume", "up" if up else "down", _clean_target(m.group(2) or ""))

    m = _MUTE.search(t)
    if m:
        return Command("mute", "unmute" if m.group(1).lower() == "unmute" else "mute", _clean_target(m.group(2)))

    m = _MEDIA.search(t)
    if m and not url:
        verb = m.group(1).lower()
        target = _clean_target(m.group(2))
        if verb == "play" and not target:
            return None  # bare "play" with no link and no target is not a command
        return Command("media", {"play": "play", "resume": "play", "pause": "pause", "stop": "stop", "quit": "quit"}[verb],
                       target if verb != "play" or target else "")

    if _BRIDGE.search(t):
        return Command("bridge", "pair")
    if _MATTER.search(t) and _MATTER_VERB.search(t):
        digits = spoken_digits(t)
        return Command("matter", "pair", "", digits if len(digits) == 11 else None)
    if _HUE.search(t):
        return Command("hue", "pair")
    if _SCAN.search(t):
        return Command("scan", "cast")
    if _LIST.search(t):
        return Command("list", "devices")
    if _HELP.search(t):
        return Command("help", "home")
    return None
