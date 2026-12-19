"""VEST machine history that is not one diagnostic's processing configuration.

The ``machine_history`` block of ``vest.yaml`` holds the shot boundaries the
mappers and the raw loader depend on, so they are configuration rather than Python literals:

* the static machine eras -- passive-wall and PF-coil geometry versions, and
  the ``machine_version`` name stage products are keyed by;
* the fast-DAQ trigger offset that places a fast record on the discharge clock;
* the waveform-table generation used when the database cannot be asked;
* the 455xx SXR campaign that may inherit the HXR trigger start.

Every consumer resolves through this module, so a boundary is written once.
The machine eras are read from the packaged ``vest.yaml`` only: they name
product identity, which a campaign configuration must not change.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
import os
from types import MappingProxyType
from typing import Any

from .utils import (
    VestConfigurationError,
    _cached_document,
    _resolve_info_file_path,
    _shot_number,
    resolve_shot_revisions,
)

MACHINE_HISTORY_KEY = "machine_history"

#: The geometry versions a machine era may name; each has packaged assets.
PF_GEOMETRY_VERSIONS = frozenset({"1906", "2507"})
WALL_GEOMETRY_VERSIONS = frozenset({"1512", "2409"})

_ERA_KEYS = frozenset({"name", "from_shot", "to_shot", "pf_geometry", "wall_geometry", "reference_shot"})


@dataclass(frozen=True)
class VestMachineEra:
    """One static VEST machine era: the geometry a range of shots ran with."""

    name: str
    first_shot: int | None
    last_shot: int | None
    pf_geometry: str
    reference_shot: int
    wall_geometry: str = "1512"

    def contains(self, shot: int) -> bool:
        return (self.first_shot is None or shot >= self.first_shot) and (
            self.last_shot is None or shot <= self.last_shot
        )


def _stat_key(info_file: str | os.PathLike[str] | None) -> tuple[str, int, int]:
    path = _resolve_info_file_path(info_file)
    stat = os.stat(path)
    return path, stat.st_mtime_ns, stat.st_size


def _history(key: tuple[str, int, int]) -> Mapping[str, Any]:
    """The shared, cached ``machine_history`` block. Callers must not mutate it."""
    block = _cached_document(*key).get(MACHINE_HISTORY_KEY)
    if not isinstance(block, Mapping):
        raise VestConfigurationError(
            f"{key[0]}: no {MACHINE_HISTORY_KEY!r} mapping (issue #2267)"
        )
    return block


def _section(block: Mapping[str, Any], *path: str) -> Any:
    node: Any = block
    walked = [MACHINE_HISTORY_KEY]
    for name in path:
        walked.append(name)
        if not isinstance(node, Mapping) or name not in node:
            raise VestConfigurationError(f"vest.yaml has no {'.'.join(walked)}")
        node = node[name]
    return node


def _version(value: Any, allowed: frozenset[str], *, name: str, context: str) -> str:
    text = str(value) if isinstance(value, (str, int)) and not isinstance(value, bool) else None
    if text not in allowed:
        raise VestConfigurationError(
            f"{context}: {name} must be one of {', '.join(sorted(allowed))}, not {value!r}"
        )
    return text


@lru_cache(maxsize=4)
def _machine_eras(key: tuple[str, int, int]) -> tuple[VestMachineEra, ...]:
    context = f"{MACHINE_HISTORY_KEY}.machine_eras"
    entries = _section(_history(key), "machine_eras")
    if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)) or not entries:
        raise VestConfigurationError(f"{context} must be a non-empty list")
    eras: list[VestMachineEra] = []
    for index, entry in enumerate(entries):
        where = f"{context}[{index}]"
        if not isinstance(entry, Mapping):
            raise VestConfigurationError(f"{where} must be a mapping")
        unknown = sorted(str(k) for k in entry if k not in _ERA_KEYS)
        if unknown:
            raise VestConfigurationError(f"{where}: unknown key(s) {', '.join(unknown)}")
        name = entry.get("name")
        if not isinstance(name, str) or not name:
            raise VestConfigurationError(f"{where}: name must be a non-empty string")
        first = entry.get("from_shot")
        last = entry.get("to_shot")
        first = None if first is None else _shot_number(first, name="from_shot", context=where)
        last = None if last is None else _shot_number(last, name="to_shot", context=where)
        if "reference_shot" not in entry:
            raise VestConfigurationError(f"{where}: reference_shot is required")
        era = VestMachineEra(
            name=name,
            first_shot=first,
            last_shot=last,
            pf_geometry=_version(entry.get("pf_geometry"), PF_GEOMETRY_VERSIONS, name="pf_geometry", context=where),
            reference_shot=_shot_number(entry["reference_shot"], name="reference_shot", context=where),
            wall_geometry=_version(
                entry.get("wall_geometry"), WALL_GEOMETRY_VERSIONS, name="wall_geometry", context=where
            ),
        )
        if not era.contains(era.reference_shot):
            raise VestConfigurationError(f"{where}: reference_shot {era.reference_shot} lies outside the era")
        eras.append(era)

    names = [era.name for era in eras]
    if len(set(names)) != len(names):
        raise VestConfigurationError(f"{context}: era names must be unique")
    # The eras tile every shot, in order: open below, open above, no gap, no overlap.
    if eras[0].first_shot is not None:
        raise VestConfigurationError(f"{context}[0]: the first era must have no from_shot")
    if eras[-1].last_shot is not None:
        raise VestConfigurationError(f"{context}[{len(eras) - 1}]: the last era must have no to_shot")
    for index, (before, after) in enumerate(zip(eras, eras[1:]), 1):
        if before.last_shot is None or after.first_shot is None or after.first_shot != before.last_shot + 1:
            raise VestConfigurationError(
                f"{context}[{index}]: from_shot must be the previous era's to_shot + 1 "
                f"(eras must tile every shot without gap or overlap)"
            )
        if after.first_shot > (after.last_shot if after.last_shot is not None else after.first_shot):
            raise VestConfigurationError(f"{context}[{index}]: from_shot must not exceed to_shot")
    return tuple(eras)


def machine_eras() -> tuple[VestMachineEra, ...]:
    """The static VEST machine eras, in shot order (packaged ``vest.yaml`` only)."""
    return _machine_eras(_stat_key(None))


def machine_era_for_shot(shot: int) -> VestMachineEra:
    """The machine era *shot* belongs to; every non-negative shot has exactly one."""
    number = _shot_number(shot, name="shot", context="machine_era_for_shot")
    for era in machine_eras():
        if era.contains(number):
            return era
    raise ValueError(f"No VEST machine era is defined for shot {shot}")  # pragma: no cover - eras tile


def machine_era(name: str) -> VestMachineEra:
    """Resolve a machine-era name (a static product's ``machine_version``)."""
    eras = machine_eras()
    for era in eras:
        if era.name == name:
            return era
    choices = ", ".join(item.name for item in eras)
    raise ValueError(f"Unknown VEST machine era {name!r}; expected one of: {choices}")


def first_shot_of(attribute: str, version: str) -> int:
    """The first shot of the first era whose *attribute* equals *version*.

    Backs the compatibility constants ``PF_GEOMETRY_2507_FIRST_SHOT`` and
    ``WALL_GEOMETRY_2409_FIRST_SHOT``.
    """
    for era in machine_eras():
        if getattr(era, attribute) == version:
            if era.first_shot is None:
                return 0
            return era.first_shot
    raise ValueError(f"No VEST machine era has {attribute} {version!r}")


@lru_cache(maxsize=4096)
def _resolved_daq(key: tuple[str, int, int], name: str, shot: int) -> Mapping[str, Any]:
    block = _section(_history(key), "daq", name)
    if not isinstance(block, Mapping):
        raise VestConfigurationError(f"{MACHINE_HISTORY_KEY}.daq.{name} must be a mapping")
    base = {k: v for k, v in block.items() if k != "revisions"}
    context = f"{MACHINE_HISTORY_KEY}.daq.{name}"
    resolved = resolve_shot_revisions(base, block.get("revisions"), shot, context=context)
    if name == "waveform_table_fallback":
        _check_contiguous(block.get("revisions"), context=context)
    # Read-only: the cached value is shared by every later call.
    return MappingProxyType(resolved)


def _check_contiguous(revisions: Any, *, context: str) -> None:
    """Refuse a gap between bounded revisions of a DAQ table.

    ``resolve_shot_revisions`` already refuses overlaps; a gap between two
    waveform-table generations would silently hand its shots to generation 1.
    (The trigger-offset table has a deliberate gap, 41452-41659, that falls
    back to its base offset, so it is not checked.)
    """
    spans = sorted(
        (int(r["from_shot"]), None if r.get("to_shot") is None else int(r["to_shot"]))
        for r in revisions or ()
        if r.get("from_shot") is not None
    )
    for (_, last), (first, _) in zip(spans, spans[1:]):
        if last is not None and first != last + 1:
            raise VestConfigurationError(
                f"{context}: revisions must be contiguous; {last} is followed by {first}"
            )


def fast_trigger_offset_s(shot: int, *, info_file: str | os.PathLike[str] | None = None) -> float:
    """The fast-DAQ trigger offset [s] added to a fast record's own time axis."""
    number = _shot_number(shot, name="shot", context="fast_trigger_offset_s")
    value = _resolved_daq(_stat_key(info_file), "fast_trigger_offset", number).get("offset_s")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise VestConfigurationError(
            f"{MACHINE_HISTORY_KEY}.daq.fast_trigger_offset.offset_s must be a number, not {value!r}"
        )
    return float(value)


def fallback_waveform_generation(shot: int, *, info_file: str | os.PathLike[str] | None = None) -> int:
    """The waveform-table generation assumed for *shot* when the database cannot be asked."""
    number = _shot_number(shot, name="shot", context="fallback_waveform_generation")
    value = _resolved_daq(_stat_key(info_file), "waveform_table_fallback", number).get("generation")
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise VestConfigurationError(
            f"{MACHINE_HISTORY_KEY}.daq.waveform_table_fallback.generation must be a positive integer, "
            f"not {value!r}"
        )
    return value


def last_shot_of_waveform_generation(
    generation: int, *, info_file: str | os.PathLike[str] | None = None
) -> int:
    """The last shot the fallback assigns to *generation* (``V2_LAST_SHOT`` for 2)."""
    return _last_shot_of_generation(_stat_key(info_file), generation)


@lru_cache(maxsize=16)
def _last_shot_of_generation(key: tuple[str, int, int], generation: int) -> int:
    block = _section(_history(key), "daq", "waveform_table_fallback")
    revisions = block.get("revisions") if isinstance(block, Mapping) else None
    # Validate the whole table exactly as a shot lookup would.
    _resolved_daq(key, "waveform_table_fallback", 0)
    for revision in revisions or ():
        if revision.get("generation") == generation and revision.get("to_shot") is not None:
            return _shot_number(revision["to_shot"], name="to_shot", context="waveform_table_fallback")
    raise ValueError(f"The waveform-table fallback gives generation {generation} no last shot")


@lru_cache(maxsize=4)
def _hxr_fallback_range(key: tuple[str, int, int]) -> range:
    context = f"{MACHINE_HISTORY_KEY}.soft_x_rays.hxr_trigger_fallback"
    block = _section(_history(key), "soft_x_rays", "hxr_trigger_fallback")
    if not isinstance(block, Mapping) or set(block) != {"from_shot", "to_shot"}:
        raise VestConfigurationError(f"{context} must be a mapping of exactly from_shot and to_shot")
    first = _shot_number(block["from_shot"], name="from_shot", context=context)
    last = _shot_number(block["to_shot"], name="to_shot", context=context)
    if first > last:
        raise VestConfigurationError(f"{context}: from_shot must not exceed to_shot")
    return range(first, last + 1)


def sxr_hxr_trigger_fallback_shots(*, info_file: str | os.PathLike[str] | None = None) -> range:
    """The shots whose SXR record may inherit the HXR trigger start (inclusive bounds)."""
    return _hxr_fallback_range(_stat_key(info_file))


__all__ = [
    "MACHINE_HISTORY_KEY",
    "PF_GEOMETRY_VERSIONS",
    "VestMachineEra",
    "WALL_GEOMETRY_VERSIONS",
    "fallback_waveform_generation",
    "fast_trigger_offset_s",
    "first_shot_of",
    "last_shot_of_waveform_generation",
    "machine_era",
    "machine_era_for_shot",
    "machine_eras",
    "machine_events",
    "pulse_datetime_timezone",
    "sxr_hxr_trigger_fallback_shots",
]


def pulse_datetime_timezone(*, info_file=None) -> str:
    """Timezone of naive VEST raw acquisition clocks, declared in vest.yaml."""
    from zoneinfo import ZoneInfo
    value = _section(_history(_stat_key(info_file)), 'daq', 'pulse_timestamp')['timezone']
    if not isinstance(value, str) or not value:
        raise VestConfigurationError('machine_history.daq.pulse_timestamp.timezone must be an IANA timezone')
    ZoneInfo(value)  # validate configuration before applying a conversion
    return value


def machine_events(*, inventory=None, categories=None, info_file=None):
    """Extract evidence-bearing YAML events, configurations and processing rules.

    Acquisition timestamps mark observed configuration boundaries, never the
    intervention date. Only explicit ``event_date`` metadata supplies a date.
    Revisions without event evidence remain processing rules, not maintenance.
    """
    import json
    import pandas as pd

    key = _stat_key(info_file)
    document = _cached_document(*key)
    annotations = document.get('machine_history', {}).get('event_annotations', {})
    rows = []

    def emit(node, path, category, subsystem, label, interpretation):
        annotation = annotations.get(path, {})
        if category == 'diagnostic_fault' and label.endswith('known_faults'):
            sensors = [str(v.get('id', v.get('index', '?'))) for key in ('probes', 'flux_loops') for v in node.get(key, [])]
            label = 'Faults: ' + ', '.join(dict.fromkeys(sensors)) if sensors else label
        first, last = node.get('from_shot'), node.get('to_shot')
        configuration = node
        if annotation.get('boundary') == 'after_to_shot':
            first, last = (int(last) + 1 if last is not None else None), None
            if first is None:
                raise VestConfigurationError(f'{path}: after_to_shot needs a to_shot boundary')
            parent_path = path.rsplit('.revisions.', 1)[0]
            parent = document
            for part in parent_path.split('.'):
                lookup = int(part) if isinstance(parent, list) or (part not in parent and part.isdecimal()) else part
                parent = parent[lookup]
            base = {k: v for k, v in parent.items() if k != 'revisions'}
            effective = resolve_shot_revisions(base, parent.get('revisions'), first, context=parent_path)
            configuration = {'boundary_evidence': node, 'effective_configuration': effective}
        reasons = []
        def evidence(value):
            if isinstance(value, Mapping):
                for k, v in value.items():
                    if k in ('reason', 'unavailable_reason'):
                        reasons.append(str(v))
                    else:
                        evidence(v)
            elif isinstance(value, list):
                for v in value:
                    evidence(v)
        evidence(node)
        rows.append(dict(category=annotation.get('category', category), subsystem=subsystem,
                         label=annotation.get('label', label), first_shot=first, last_shot=last,
                         event_date=annotation.get('event_date'), date_precision=annotation.get('date_precision', 'unknown'),
                         interpretation=annotation.get('interpretation', interpretation),
                         evidence=annotation.get('evidence', '; '.join(dict.fromkeys(reasons)) or 'YAML configuration; intervention date undocumented'),
                         yaml_path=path, configuration=json.dumps(configuration, default=str, sort_keys=True)))

    def walk(node, path=()):
        if isinstance(node, Mapping):
            for name, value in node.items():
                if name == 'event_annotations':
                    continue
                if name == 'machine_eras':
                    for index, era in enumerate(value):
                        if era.get('from_shot') is not None:
                            before = value[index - 1] if index else {}
                            changes = [f'{key.replace("_geometry", "")} {before.get(key)} → {era.get(key)}' for key in ('pf_geometry', 'wall_geometry') if before.get(key) != era.get(key)]
                            emit(era, '.'.join((*path, name, str(index))), 'hardware', 'machine', '; '.join(changes) or era['name'], 'documented configuration boundary')
                elif name == 'revisions' and isinstance(value, list):
                    for index, revision in enumerate(value):
                        where = '.'.join((*path, name, str(index)))
                        if 'known_faults' in path:
                            category, meaning = 'diagnostic_fault', 'documented fault interval'
                        elif 'wiring' in path:
                            category, meaning = 'diagnostic_wiring', 'observed wiring configuration'
                        elif 'daq' in path:
                            category, meaning = 'daq_timing', 'fallback policy' if 'waveform_table_fallback' in path else 'timing configuration'
                        else:
                            category, meaning = 'processing_rule', 'processing configuration; not evidence of hardware intervention'
                        emit(revision, where, category, path[0] if path else 'machine', '.'.join(path[-2:]), meaning)
                        walk(revision, (*path, name, str(index)))
                elif name == 'diagnostic_faults' and isinstance(value, list):
                    for index, fault in enumerate(value):
                        emit(fault, '.'.join((*path, name, str(index))), 'diagnostic_fault', fault.get('ids', ''), fault.get('label', fault.get('kind', 'fault')), 'documented fault interval')
                else:
                    walk(value, (*path, str(name)))
        elif isinstance(node, list):
            for index, value in enumerate(node):
                walk(value, (*path, str(index)))

    walk(document)
    columns = ['category', 'subsystem', 'label', 'first_shot', 'last_shot', 'event_date', 'date_precision',
               'interpretation', 'evidence', 'yaml_path', 'configuration']
    result = pd.DataFrame(rows, columns=columns)
    if categories is not None:
        result = result.loc[result.category.isin(categories)].copy()
    result['first_shot'] = result.first_shot.astype('Int64')
    result['last_shot'] = result.last_shot.astype('Int64')
    if inventory is not None:
        from vaft.database.history import _inventory_identity, _date
        _inventory_identity(inventory)
        dates = inventory.set_index('shot').pulse_time_begin
        result['source'] = inventory.source.iloc[0] if len(inventory) else inventory.attrs.get('source')
        result['first_observed_date'] = result.first_shot.map(dates).map(_date)
        result['last_observed_date'] = result.last_shot.map(dates).map(_date)
        result.attrs['date_semantics'] = 'HSDS dates belong to boundary shots, not interventions; no inferred maintenance dates'
    return result.reset_index(drop=True)
