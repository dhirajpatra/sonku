"""Voice control for routines: 'run good night', 'list my routines'."""
from __future__ import annotations

import re

_RUN = re.compile(r"\b(run|start|trigger|activate)\b\s+(?:the\s+)?(.+?)(?:\s+routine)?\s*$", re.I)
_LIST = re.compile(r"\b(list|show|what)\b.{0,25}\broutines?\b", re.I)


def parse_routine_command(text: str) -> tuple | None:
    t = text.strip()
    if not t or len(t.split()) > 12:
        return None
    m = _LIST.search(t)
    if m:
        return ("list",)
    m = _RUN.search(t)
    if m:
        name = re.sub(r"[?.!,]+$", "", m.group(2)).strip()
        if name:
            return ("run", name)
    return None
