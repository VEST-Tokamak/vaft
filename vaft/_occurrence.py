"""Occurrence validation shared by the database and IMAS interfaces."""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral
from operator import index


def _occurrence_map(occurrence: int | Mapping[str, int] | None) -> dict[str, int]:
    """Validate every selector and represent a scalar as the wildcard default."""
    if occurrence is None:
        return {}

    mapped = isinstance(occurrence, Mapping)
    items = occurrence.items() if mapped else (("*", occurrence),)
    result = {}
    for key, value in items:
        if not isinstance(key, str):
            raise TypeError("occurrence keys must be strings")
        # A str-backed enum can display its member name instead of the IDS name.
        name = str.__str__(key)
        if name in result:
            raise ValueError(f"duplicate occurrence key {name!r}")
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError("occurrence must be an integer or a mapping of IDS names to integers")
        try:
            # NumPy timedelta64 is Integral but is not an integer index.
            number = index(value)
        except TypeError as exc:
            raise TypeError("occurrence must be an integer index") from exc
        if number < 0:
            if mapped:
                raise ValueError("occurrence values must be non-negative")
            raise ValueError("occurrence must be non-negative")
        result[name] = number
    return result


def _read_occurrence(occurrence: int) -> int:
    """Validate a single native read selector before accessing the source."""
    if occurrence is None or isinstance(occurrence, Mapping):
        raise TypeError("occurrence must be an integer")
    try:
        return _occurrence_map(occurrence)["*"]
    except TypeError as exc:
        # The general validator also advertises mappings, which reads reject.
        raise TypeError("occurrence must be an integer") from exc
