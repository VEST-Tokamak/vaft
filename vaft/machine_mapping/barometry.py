"""Canonical barometry builders integrated under machine_mapping.

Gauge type identifiers (``barometry.gauge[i].type``)
----------------------------------------------------
IMAS DD 3.41 defines only ``1`` (Penning) and ``2`` (Baratron) for
``barometry.gauge.type.index`` and reserves negative indices for private
identifiers.  VEST's main-chamber gauges are neither: the Pfeiffer IKR 251 is a
cold-cathode *inverted magnetron* gauge, and the PKR 251 combines a Pirani with
an inverted-magnetron cold cathode in one output.  :data:`GAUGE_TYPES` is the
single VAFT contract for these indices.  The negative ones are VAFT-private and
provisional, scoped to the barometry gauge-type enumeration only (not a global
IMAS identifier): a negative index from another source is not a VAFT type
unless that source says so.  Index ``0`` is not a gauge type in the DD; it was
written by VAFT before issue #2589 and reads as "unspecified" on old products.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from scipy.signal import medfilt

from vaft.database import raw as raw_db
from vaft.process.signal_processing import resample_to_time

from .utils import (
    VestConfigurationError,
    build_window_time_axis,
    calibrate_vest_signal,
    resolve_vest_diagnostic,
    set_path,
)

#: ``barometry.gauge.type`` identifiers: index -> (name, description).  1 and 2
#: are the IMAS DD 3.41 identifiers; negative ones are VAFT-private (see the
#: module docstring).
GAUGE_TYPES: dict[int, tuple[str, str]] = {
    1: ("Penning", "Penning gauge (IMAS DD identifier)"),
    2: ("Baratron", "Capacitance diaphragm gauge (IMAS DD identifier)"),
    -1: (
        "Inverted magnetron",
        "VAFT-private: cold-cathode inverted-magnetron gauge (e.g. Pfeiffer IKR 251)",
    ),
    -2: ("Pirani", "VAFT-private: thermal-conductivity Pirani gauge (reserved)"),
    -3: (
        "Pirani-inverted magnetron hybrid",
        "VAFT-private: combined Pirani and inverted-magnetron gauge with a single "
        "output (e.g. Pfeiffer PKR 251)",
    ),
}


def gauge_type(index: int) -> tuple[str, str]:
    """``(name, description)`` of a VAFT barometry gauge type identifier.

    Raises :class:`VestConfigurationError` for an index outside
    :data:`GAUGE_TYPES`, so an unknown gauge is never silently classified.
    """
    # A YAML float or bool must not be coerced into a type (true -> 1 Penning).
    if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
        raise VestConfigurationError(f"barometry gauge type index {index!r} is not an integer")
    try:
        return GAUGE_TYPES[int(index)]
    except KeyError as exc:
        raise VestConfigurationError(
            f"barometry gauge type index {index!r} is not one of {sorted(GAUGE_TYPES)}"
        ) from exc


def resolve_gauge_identity(gauge: Mapping[str, Any] | None, *, context: str) -> dict[str, Any]:
    """Validate a ``vest.yaml`` gauge block and return its written identity.

    The block must carry ``name``, ``type_index`` (a :data:`GAUGE_TYPES` key)
    and ``description``; an optional ``type_name`` must agree with the index.
    Returns ``name``, ``type_index``, ``type_name`` and ``description`` (the
    hardware description, written to ``type.description``).
    """
    if not isinstance(gauge, Mapping) or not gauge:
        raise VestConfigurationError(f"{context}: no gauge identity is configured")
    missing = [key for key in ("name", "type_index", "description") if key not in gauge]
    if missing:
        raise VestConfigurationError(f"{context}: gauge needs {missing}")
    type_name, _ = gauge_type(gauge["type_index"])
    stated = gauge.get("type_name")
    if stated is not None and str(stated) != type_name:
        raise VestConfigurationError(
            f"{context}: type_name {stated!r} disagrees with type_index "
            f"{int(gauge['type_index'])} ({type_name!r})"
        )
    return {
        "name": str(gauge["name"]),
        "type_index": int(gauge["type_index"]),
        "type_name": type_name,
        "description": str(gauge["description"]),
    }


def _write_gauge_identity(ods: object, index: int, identity: Mapping[str, Any]) -> None:
    node = f"barometry.gauge.{int(index)}"
    set_path(ods, f"{node}.name", identity["name"])
    set_path(ods, f"{node}.type.index", identity["type_index"])
    set_path(ods, f"{node}.type.name", identity["type_name"])
    set_path(ods, f"{node}.type.description", identity["description"])


def main_gauge_identity(shot: int) -> dict[str, Any]:
    """The shot-era identity of the main-chamber gauge (gauge.0)."""
    config = resolve_vest_diagnostic(int(shot), "barometry_main")
    return resolve_gauge_identity(config.get("gauge"), context=f"vest.yaml barometry_main (shot {int(shot)})")


def _safe_vest_load(
    shot: int,
    field: int,
    raw_source: raw_db.RawSource | None = None,
):
    return raw_db.vest_load(
        shot,
        field,
        sample_opt=False if raw_source is None else raw_source,
    )


def vfit_barometry_static(ods: object, shot: int | None = None) -> None:
    """IDS properties of ``barometry``; with ``shot``, also gauge.0's identity.

    No gauge identity is written without a shot: the main gauge changed with
    the shot era (PKR 251 -> IKR 251 at 46993), so a shot-free default would
    name the wrong hardware on half the database (issue #2589).
    """
    set_path(ods, "barometry.ids_properties.comment", "VEST Pressure Gauge data")
    # barometry never gets a top-level `.time`; each gauge stores its own
    # `pressure.time`. Per the DD, homogeneous_time=1 requires the shared
    # time node just below the IDS root, so storage at a lower level is 0.
    set_path(ods, "barometry.ids_properties.homogeneous_time", 0)
    if shot is not None:
        _write_gauge_identity(ods, 0, main_gauge_identity(shot))


def vfit_barometry_dynamic(
    ods: object,
    shot: int,
    tstart: float,
    tend: float,
    dt: float,
    *,
    raw_source: raw_db.RawSource | None = None,
    target_time: np.ndarray | None = None,
) -> None:
    config = resolve_vest_diagnostic(shot, "barometry_main")
    # Resolved before the raw read, so a misconfigured era fails as such.
    identity = resolve_gauge_identity(
        config.get("gauge"), context=f"vest.yaml barometry_main (shot {int(shot)})"
    )
    field = int(config["source"]["field"])
    processing = config["processing"]
    source_time, source_data = raw_db.require_signal(
        _safe_vest_load(shot, field, raw_source),
        shot=shot,
        field=field,
        signal_name="main-chamber pressure gauge",
    )
    time = (
        np.asarray(target_time, dtype=float)
        if target_time is not None
        else build_window_time_axis(source_time, tstart, tend, dt)
    )

    # The gauge itself changed with the shot era (PKR 251 -> IKR 251 at 46993,
    # recorded in vest.yaml), so its identity -- name, type identifier and
    # description -- is written with the shot's calibration.
    _write_gauge_identity(ods, 0, identity)
    pressure_torr = calibrate_vest_signal(source_data, config["calibration"])
    # medfilt is a de-spiker for the gauge's digitiser glitches, not an
    # anti-alias filter -- it has no defined stopband.  The rate change below is
    # handled separately.
    pressure_torr = medfilt(pressure_torr, kernel_size=int(processing["median_kernel"]))
    pressure_pa = pressure_torr * float(processing["unit_conversion"]["factor"])
    data = resample_to_time(source_time, pressure_pa, time)

    set_path(ods, "barometry.gauge.0.pressure.time", time)
    set_path(ods, "barometry.gauge.0.pressure.data", data)


def barometry(
    ods: object,
    shot: int,
    tstart: float,
    tend: float,
    dt: float,
    *,
    raw_source: raw_db.RawSource | None = None,
    target_time: np.ndarray | None = None,
) -> None:
    vfit_barometry_static(ods)
    vfit_barometry_dynamic(
        ods, shot, tstart, tend, dt, raw_source=raw_source, target_time=target_time
    )


def barometry_from_raw_database(
    ods: object,
    shot: int,
    tstart: float,
    tend: float,
    dt: float,
    options: dict | None = None,
) -> None:
    raw_source = options.get("raw_source") if options else None
    barometry(ods, shot, tstart, tend, dt, raw_source=raw_source)


__all__ = [
    "GAUGE_TYPES",
    "barometry",
    "barometry_from_raw_database",
    "gauge_type",
    "main_gauge_identity",
    "resolve_gauge_identity",
    "vfit_barometry_dynamic",
    "vfit_barometry_static",
]
