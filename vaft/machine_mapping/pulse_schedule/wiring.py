"""Which PF coils a shot's power supplies were connected to.

The modern ShotLog card logs the day's wiring, one supply per row
(:func:`~vaft.machine_mapping.pulse_schedule.card.parse_pf_coils` reads the
coil cell). This module turns a per-shot record into the set of *connected*
coils and compresses a run of records into the shot ranges ``vest.yaml``
keeps under ``pf_active.wiring`` (#2644).

"Connected" is what the card states, not what fired: an H-bridge supply never
logs a switch time and still drives its coil, and a capacitor bank that was
connected but not charged carries no current, which its own channel shows.
The PF acquisition channels follow the coil (field 5 is the PF5 Rogowski, not
the D1 supply's), so a coil no supply is connected to carries no current
whatever its channel picks up, and a connected coil with no calibrated
channel carries a current nobody measured.
"""

from __future__ import annotations

from typing import Any, Iterable

__all__ = ["connected_pf_coils", "wiring_runs"]


def connected_pf_coils(record: dict[str, Any]) -> frozenset[str] | None:
    """The coils (``"PF1"`` ...) any logged supply was connected to.

    ``None`` when the record logs no supply at all -- an older template, or a
    card whose magnetic block is empty -- which says nothing about the wiring,
    unlike a card that logs supplies and leaves a coil off every one of them.
    Also ``None`` when a coil cell could not be read, or no supply names any
    coil: dropping an unreadable cell would turn its coils into "unconnected",
    and an unconnected coil is published as 0 A without its channel being read.
    """
    planned = record.get("planned_configuration") or {}
    supplies = (planned.get("magnetic") or {}).get("power_supplies") or []
    if not supplies:
        return None
    if any("unparsed_coil" in ((supply.get("coil") or {}).get("validation_flags") or ())
           for supply in supplies):
        return None
    connected = frozenset(coil for supply in supplies for coil in supply.get("coils") or ())
    return connected or None


def _coil_order(coil: str) -> int:
    return int(coil[2:])


def wiring_runs(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compress per-shot records into ``{"shots": [first, last], "connected": [...]}``.

    Records are taken in shot order; consecutive records with the same
    connected set form one run. A record that logs no supply ends the current
    run and starts none, so the shots around it fall back to the channel map.
    A shot with no record at all *inside* a run is covered by it: the run
    bounds are the first and last record that logged the wiring.
    """
    runs: list[dict[str, Any]] = []
    previous: frozenset[str] | None = None
    for record in sorted(records, key=lambda item: int(item["shot"])):
        shot = int(record["shot"])
        connected = connected_pf_coils(record)
        if connected is None:
            previous = None
            continue
        if runs and connected == previous:
            runs[-1]["shots"][1] = shot
        else:
            runs.append({"shots": [shot, shot], "connected": sorted(connected, key=_coil_order)})
        previous = connected
    return runs
