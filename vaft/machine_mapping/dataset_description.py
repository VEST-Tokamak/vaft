"""Canonical dataset_description builders integrated under machine_mapping."""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import Any

from .utils import set_path

logger = logging.getLogger(__name__)


PULSE_TIME_BEGIN_PATH = 'dataset_description.pulse_time_begin'


def pulse_time_begin_utc(value, *, source_timezone=None) -> str | None:
    """Normalize an acquisition instant to the DD UTC string; never guess a zone.

    An explicit offset wins. Naive values require an authoritative IANA source
    timezone; ambiguous/nonexistent DST wall clocks require an explicit offset.
    This helper performs no SQL/HSDS access and never uses a processing date.
    """
    from zoneinfo import ZoneInfo
    zone = ZoneInfo(source_timezone) if source_timezone is not None else None
    if value is None or value == '':
        return None
    if isinstance(value, str):
        if 'T' not in value and ' ' not in value:
            raise ValueError('acquisition timestamp must include a time of day')
        value = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if not isinstance(value, datetime):
        raise TypeError('pulse timestamp must be datetime or ISO 8601 text')
    if value.utcoffset() is None:
        if zone is None:
            raise ValueError('naive acquisition timestamp requires a source timezone')
        early, late = value.replace(tzinfo=zone, fold=0), value.replace(tzinfo=zone, fold=1)
        if early.utcoffset() != late.utcoffset():
            raise ValueError('ambiguous or nonexistent local acquisition timestamp; supply an explicit offset')
        if early.astimezone(timezone.utc).astimezone(zone).replace(tzinfo=None) != value:
            raise ValueError('nonexistent local acquisition timestamp')
        value = early
    return value.astimezone(timezone.utc).isoformat().replace('+00:00', 'Z')


def inherit_pulse_time_begin(target, source, *, source_timezone=None) -> str | None:
    """Carry the same shot's acquisition instant into a derived stage product.

    Missing upstream metadata does not erase an existing timestamp. Conflicting
    instants or explicit shot identities raise; a run/lineage is not an instant.
    Naive VEST input metadata uses the declared raw-clock timezone.
    """
    from .machine_history import pulse_datetime_timezone
    zone = source_timezone if source_timezone is not None else pulse_datetime_timezone()
    key = 'dataset_description.data_entry.pulse'
    incoming = source[PULSE_TIME_BEGIN_PATH] if PULSE_TIME_BEGIN_PATH in source else None
    existing = target[PULSE_TIME_BEGIN_PATH] if PULSE_TIME_BEGIN_PATH in target else None
    if incoming is not None and key in source and key in target and int(source[key]) != int(target[key]):
        raise ValueError('cannot inherit acquisition time from a different shot')
    a = pulse_time_begin_utc(incoming, source_timezone=zone)
    b = pulse_time_begin_utc(existing, source_timezone=zone)
    if a is not None and b is not None and a != b:
        raise ValueError('conflicting acquisition instants for the same shot')
    selected = a or b
    if selected is not None:
        set_path(target, PULSE_TIME_BEGIN_PATH, selected)
    return selected


def vfit_dataset_description(
    ods: Any,
    shot: int,
    run: int,
    machine: str = "VEST",
    pulse_type: str = "pulse",
    user: str | None = None,
    description: str | None = None,
    pulse_datetime: datetime | None = None,
    pulse_timezone: str | None = None,
) -> None:
    """Populate canonical dataset metadata for a VEST pulse/run pair.

    ``pulse_datetime`` is the actual acquisition clock, never generation time.
    The VEST raw clock is Asia/Seoul as declared in vest.yaml (#2354); an aware
    timestamp carries its own offset. The official DD field is always UTC with
    a Z suffix. Missing acquisition metadata stays absent; this mapper does no
    database lookup and never infers dates from shot numbers.
    """
    username = user or os.environ.get("USER", "unknown")
    comment = description or "VEST dataset"
    set_path(ods, "dataset_description.ids_properties.comment", comment)
    set_path(ods, "dataset_description.ids_properties.homogeneous_time", 2)
    set_path(ods, "dataset_description.data_entry.machine", machine)
    set_path(ods, "dataset_description.data_entry.pulse", shot)
    set_path(ods, "dataset_description.data_entry.pulse_type", pulse_type)
    set_path(ods, "dataset_description.data_entry.run", run)
    set_path(ods, "dataset_description.data_entry.user", username)
    if pulse_datetime is not None:
        from .machine_history import pulse_datetime_timezone
        value = pulse_time_begin_utc(pulse_datetime, source_timezone=pulse_timezone or pulse_datetime_timezone())
        set_path(ods, PULSE_TIME_BEGIN_PATH, value)


def dataset_description(
    ods: Any,
    source: int,
    options: dict | None = None,
) -> None:
    """Compatibility wrapper that maps legacy calls onto the canonical builder."""
    if options is None:
        options = {}

    vfit_dataset_description(
        ods,
        shot=int(source),
        run=int(options.get("run", 0)),
        machine=options.get("machine", "VEST"),
        pulse_type=options.get("pulse_type", options.get("source_type", "pulse")),
        user=options.get("user"),
        description=options.get("description"),
        pulse_datetime=options.get("pulse_datetime"),
        pulse_timezone=options.get("pulse_timezone"),
    )


def dataset_description_from_raw_database(
    ods: Any,
    shot: int,
    options: dict | None = None,
) -> None:
    """Build ``dataset_description`` and, when live SQL access is available,
    fill ``pulse_time_begin`` from the authoritative ``shot`` table.

    Unlike the generic ``dataset_description()``, this entry point is meant
    for callers with real database access: it looks up the shot's actual
    ``recordDateTime`` via ``vaft.database.raw.date_from_shot`` unless the
    caller already supplied ``options["pulse_datetime"]``. A missing or
    unreachable database is not an error here -- the pulse timestamp is
    simply left unset, same as calling ``dataset_description()`` directly.
    """
    if options is None:
        options = {}
    if "description" not in options:
        options["description"] = "VEST dataset imported from raw database"
    options.setdefault("source_type", "shot")
    if options.get("pulse_datetime") is None:
        try:
            from vaft.database.raw import date_from_shot

            _, pulse_datetime = date_from_shot(int(shot))
        except Exception as exc:
            logger.info("Could not resolve pulse_datetime for shot %s from SQL: %s", shot, exc)
        else:
            if pulse_datetime is not None:
                options["pulse_datetime"] = pulse_datetime
    dataset_description(ods, shot, options)


__all__ = [
    "PULSE_TIME_BEGIN_PATH",
    "pulse_time_begin_utc",
    "inherit_pulse_time_begin",
    "dataset_description",
    "dataset_description_from_raw_database",
    "vfit_dataset_description",
]
