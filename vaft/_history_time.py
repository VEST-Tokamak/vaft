"""Shared checks for acquisition timestamps in history tables and plots."""

import re

_CLOCK = r"T?\d{1,2}(?:\s*:\s*\d{1,2}){1,2}(?:[.,]\d*)?"
_UNITS = r"(?:\d+(?:[.,]\d+)?\s*(?:h(?:ours?)?|m(?:inutes?)?|s(?:econds?)?)\s*){1,3}\d{0,2}"
_MERIDIEM = r"[ap]\.?(?:\s*m\.?)?"
_OFFSET = r"[+-]\d{1,2}(?::?\d{1,2})?(?:\s*\([a-z]+\))?"
_CLOCK_ONLY = re.compile(
    rf"(?:(?:{_CLOCK}|{_UNITS})(?:\s*{_MERIDIEM})?|\d{{1,2}}\s*{_MERIDIEM})"
    rf"(?:\s*(?:Z|UTC|GMT))?(?:\s*{_OFFSET}(?:\s*{_MERIDIEM})?)?",
    re.IGNORECASE,
)


def is_undated_time(value):
    """Reject relative and clock-only text before pandas supplies a date."""
    if not isinstance(value, str):
        return False
    text = value.strip()
    return text.lower() in {"now", "today"} or _CLOCK_ONLY.fullmatch(text) is not None
