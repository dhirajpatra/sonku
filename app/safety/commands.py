"""Voice safety report: 'are we safe', 'safety report', 'what was that sound'."""
from __future__ import annotations

import re

_REPORT = re.compile(
    r"\b(safety|safe)\b.{0,25}\b(report|status|check|update)\b"
    r"|\bare we safe\b|\b(is|are) (everything|all) (ok|okay|safe|alright)\b"
    r"|\bwhat was that (sound|noise|crash|bang)\b", re.I)


def parse_safety_command(text: str) -> tuple | None:
    t = text.strip()
    if not t or len(t.split()) > 12:
        return None
    return ("report",) if _REPORT.search(t) else None
