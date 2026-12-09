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

``barometry.gauge.0`` is the routine main-chamber gauge (PKR 251, IKR 251 from
46993) read from the era's pressure DAQ field.  ``barometry.gauge.1`` is the VEST in-house
in-situ Penning ion gauge (PIG), recorded on an oscilloscope only on some shots
and archived under FileDB ``legacy/barometry_pig/{shot}/``; it is mapped only
when that archive exists (:func:`barometry_pig`), and never alters gauge.0.
"""

from __future__ import annotations

from dataclasses import dataclass
import csv
import hashlib
import io
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from scipy.signal import medfilt

from vaft.database import raw as raw_db
from vaft.process.signal_processing import detect_clipped_samples, resample_to_time

from .registry import load_port_map, port_phi
from .utils import (
    PRESSURE_UNIT_TO_PA,
    VestConfigurationError,
    build_window_time_axis,
    calibrate_vest_signal,
    resolve_data_root,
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


def main_gauge_port_reference(shot: int) -> dict[str, Any]:
    """Return the chamber-side pressure port geometry for the selected gauge."""
    config = resolve_vest_diagnostic(int(shot), "barometry_main")
    port = config["pressure_reference_port"]
    return {
        "port": port,
        "physical_gauge_number": config["gauge"]["physical_number"],
        "phi_rad": float(port_phi(port)),
        **load_port_map()[port]["geometry"],
    }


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

    No gauge identity is written without a shot: the saved pressure input changed with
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
    main_gauge_quality: dict[str, Any] | None = None,
) -> None:
    """Map main-gauge pressure and report any measured waveform rejection."""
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

    # Write the selected gauge's identity with the shot-era calibration.
    _write_gauge_identity(ods, 0, identity)
    rail_check = processing["adc_rail_check"]
    finite_voltage = source_data[np.isfinite(source_data)]
    stuck_rail = next(
        (
            float(rail_v)
            for rail_v in rail_check["levels_v"]
            if finite_voltage.size >= 2
            and detect_clipped_samples(
                finite_voltage, clip_values=rail_v, tolerance=float(rail_check["tolerance_v"])
            ).all()
        ),
        None,
    )
    if stuck_rail is not None:
        # The pressure IDS has no validity field. Keep the time axis and mask
        # the pressure so consumers cannot use the rail as a calibrated value.
        data = np.full(time.shape, np.nan)
        if main_gauge_quality is not None:
            main_gauge_quality.update(
                status="invalid",
                reason="adc_rail_stuck",
                field=field,
                rail_v=stuck_rail,
                raw_samples=int(source_data.size),
                finite_samples=int(finite_voltage.size),
            )
    else:
        pressure_torr = calibrate_vest_signal(source_data, config["calibration"])
        # The median filter removes spikes. Resampling handles anti-aliasing.
        pressure_torr = medfilt(pressure_torr, kernel_size=int(processing["median_kernel"]))
        pressure_pa = pressure_torr * float(processing["unit_conversion"]["factor"])
        data = resample_to_time(source_time, pressure_pa, time)

    set_path(ods, "barometry.gauge.0.pressure.time", time)
    set_path(ods, "barometry.gauge.0.pressure.data", data)


# --------------------------------------------------------------------------- #
# gauge.1 -- VEST in-situ Penning ion gauge (PIG), oscilloscope archive
# --------------------------------------------------------------------------- #

#: FileDB ``legacy/`` tree holding the PIG oscilloscope exports.
PIG_TREE = "barometry_pig"
#: The gauge index the PIG occupies; gauge.0 is the routine main gauge.
PIG_GAUGE_INDEX = 1
#: IMAS DD ``barometry.gauge.type``: index 1 = Penning, 2 = Baratron.
PENNING_TYPE_INDEX = 1
#: Per-shot archive metadata written by ``vaft.cli barometry-pig archive``.
PIG_PROVENANCE_NAME = "provenance.json"
#: Rows of a Tektronix MDO3014 CSV export before the first data row.
SCOPE_HEADER_ROWS = 21
#: Archived file formats, in reading preference: the scope's own export first.
PIG_FORMAT_SCOPE = "tektronix_csv"
PIG_FORMAT_SHARE = "share_raw_csv"


class BarometryPigUnavailableError(RuntimeError):
    """No PIG record can be mapped for this shot (absent, excluded or unreadable)."""


@dataclass(frozen=True)
class PigRecord:
    """One archived PIG acquisition on the VEST time base."""

    time: np.ndarray
    """Sample times on the VEST shot clock [s]."""
    voltage: np.ndarray
    """Voltage across the shunt (oscilloscope CH1) [V]."""
    full_scale: float | None
    """CH1 top-of-screen level, or None where the archive does not say [V]."""
    path: Path
    file_format: str
    sha256: str


def pig_archive_dir(shot: int, data_root: str | Path | None = None) -> Path:
    """``{root}/{shot}``, where ``root`` is the ``legacy/barometry_pig`` tree."""
    return resolve_data_root(data_root) / str(int(shot))


def pig_file_candidates(shot: int, data_root: str | Path | None = None) -> list[tuple[Path, str]]:
    """Candidate PIG files of one shot with their format, in reading preference."""
    directory = pig_archive_dir(shot, data_root)
    return [
        (directory / f"{int(shot)}.csv", PIG_FORMAT_SCOPE),
        (directory / f"pig_raw_{int(shot)}.csv", PIG_FORMAT_SHARE),
    ]


def pig_archive_exists(shot: int, data_root: str | Path | None) -> bool:
    """Whether a PIG file is archived for ``shot``; False when no root is given."""
    if data_root is None:
        return False
    return any(path.is_file() for path, _ in pig_file_candidates(shot, data_root))


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _scope_full_scale(header: dict[str, list[str]], channel: str = "CH1") -> float | None:
    """Top-of-screen level ``(5 div - position) * V/div`` of a scope export header."""
    try:
        scale = float(header["Vertical Scale"][0])
        position = float(header["Vertical Position"][0])
    except (KeyError, IndexError, ValueError):
        return None
    return (5.0 - position) * scale


def read_scope_csv(text: str) -> tuple[dict[str, list[str]], np.ndarray]:
    """Parse a Tektronix MDO3014 CSV export: 21 header rows, then numeric rows.

    Returns the header (first cell -> remaining cells) and the numeric block
    with the time column first and CH1 second, as ``readmatrix(..., 'Range',
    'A22')`` reads it in the donor MATLAB.
    """
    lines = text.splitlines()
    if len(lines) <= SCOPE_HEADER_ROWS:
        raise ValueError("scope export holds no data rows after its 21-row header")
    header: dict[str, list[str]] = {}
    for row in csv.reader(lines[:SCOPE_HEADER_ROWS]):
        if row and row[0]:
            header[row[0].strip()] = [cell.strip() for cell in row[1:]]
    data = np.genfromtxt(io.StringIO("\n".join(lines[SCOPE_HEADER_ROWS:])), delimiter=",", dtype=float)
    data = np.atleast_2d(data)
    if data.shape[1] < 2:
        raise ValueError("scope export needs a time column and a CH1 column")
    # The column-label row (``TIME,CH1,...``) says which channel is the second
    # column; another channel first, or CH1 disabled, is refused rather than
    # converted to pressure.
    channels = header.get("TIME")
    if not channels or channels[0].upper() != "CH1":
        raise ValueError(
            f"scope export's second column is {channels[0] if channels else 'unlabelled'!r}, "
            "not CH1 (the PIG shunt voltage)"
        )
    return header, data


def _read_provenance(directory: Path) -> dict[str, Any]:
    path = directory / PIG_PROVENANCE_NAME
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_pig_record(
    shot: int,
    data_root: str | Path | None,
    *,
    time_offset: float,
) -> PigRecord:
    """Read one shot's archived PIG record onto the VEST time base.

    The scope export's own time axis is trigger-relative and is shifted by
    ``time_offset``; the share-package CSV is already on the VEST clock and is
    read as is.  Raises :class:`BarometryPigUnavailableError` when nothing is
    archived.
    """
    candidates = pig_file_candidates(shot, data_root)
    for path, file_format in candidates:
        if not path.is_file():
            continue
        raw = path.read_bytes()
        try:
            return _parse_pig_record(path, raw, file_format, time_offset=time_offset)
        except (UnicodeDecodeError, ValueError) as error:
            # An unreadable archived file is a data condition (unavailable), not
            # a configuration error; BarometryPigUnavailableError is not a
            # ValueError, so it passes through unchanged.
            raise BarometryPigUnavailableError(f"{path}: {error}") from error
    searched = ", ".join(str(path) for path, _ in candidates)
    raise BarometryPigUnavailableError(f"No PIG record archived for shot {shot}. Searched: {searched}")


def _parse_pig_record(path: Path, raw: bytes, file_format: str, *, time_offset: float) -> PigRecord:
    """Parse one archived file; ValueError/UnicodeDecodeError on a malformed one."""
    text = raw.decode("utf-8-sig")
    provenance = _read_provenance(path.parent)
    if file_format == PIG_FORMAT_SCOPE:
        header, data = read_scope_csv(text)
        time = data[:, 0] + float(time_offset)
        voltage = data[:, 1]
        full_scale = _scope_full_scale(header)
    else:
        columns = next(csv.reader(io.StringIO(text.split("\n", 1)[0])), [])
        columns = [name.strip() for name in columns]
        if "time_s" not in columns or "pig_shunt_voltage_V" not in columns:
            raise ValueError("not a PIG share CSV (needs time_s and pig_shunt_voltage_V columns)")
        table = np.atleast_2d(np.genfromtxt(io.StringIO(text), delimiter=",", skip_header=1, dtype=float))
        time = table[:, columns.index("time_s")]
        voltage = table[:, columns.index("pig_shunt_voltage_V")]
        full_scale = provenance.get("ch1_full_scale_V")
        full_scale = None if full_scale is None else float(full_scale)
    if time.size < 2 or not np.all(np.isfinite(time)) or np.any(np.diff(time) <= 0.0):
        raise ValueError("PIG time axis is not finite and strictly increasing")
    if not np.any(np.isfinite(voltage)):
        raise ValueError("PIG CH1 holds no finite sample")
    return PigRecord(
        time=time, voltage=voltage, full_scale=full_scale, path=path,
        file_format=file_format, sha256=_sha256(raw),
    )


def _clipped_intervals(time: np.ndarray, mask: np.ndarray) -> list[list[float]]:
    """``[start, end]`` sample times of each run of clipped samples [s]."""
    if not mask.any():
        return []
    edges = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1) - 1
    return [[float(time[a]), float(time[b])] for a, b in zip(starts, ends)]


def barometry_pig(
    ods: object,
    shot: int,
    *,
    data_root: str | Path | None,
    gauge_index: int = PIG_GAUGE_INDEX,
) -> dict[str, Any]:
    """Map the archived VEST in-situ Penning gauge into ``barometry.gauge[gauge_index]``.

    The chain is ``vest.yaml`` ``barometry_pig``: shunt voltage -> current ->
    pressure through the power-law calibration (NaN where the current is not
    positive) -> centred moving mean ignoring NaN, written in Pa on the record's
    own sample times.  Only this gauge is written; gauge.0 is not touched.

    Returns a summary for the stage manifest: the archived file and its
    sha256, the calibration, the smoothing window, and the time intervals where
    the scope was at full scale -- there the pressure is a lower bound.

    Raises :class:`BarometryPigUnavailableError` when the shot is excluded in
    ``vest.yaml`` or has no archived record. Nothing is fabricated.
    """
    from vaft.process.barometry import (
        moving_mean_omitnan,
        odd_window_span,
        screen_clipping_mask,
    )

    if int(gauge_index) == 0:
        raise ValueError("gauge.0 is the routine main-chamber gauge; the PIG cannot be written there")
    shot = int(shot)
    config = resolve_vest_diagnostic(shot, "barometry_pig")
    excluded = {int(key): str(value) for key, value in (config.get("excluded_shots") or {}).items()}
    if shot in excluded:
        raise BarometryPigUnavailableError(f"PIG excluded for shot {shot} in vest.yaml: {excluded[shot]}")

    acquisition = config["acquisition"]
    record = load_pig_record(shot, data_root, time_offset=float(acquisition["time_offset_s"]))
    current = record.voltage / float(acquisition["shunt_resistance_ohm"])
    calibration = config["calibration"]
    pressure = calibrate_vest_signal(current, calibration)
    processing = config["processing"]
    span = odd_window_span(record.time, float(processing["width_s"]))
    inspected = moving_mean_omitnan(pressure, span)
    pressure_pa = inspected * PRESSURE_UNIT_TO_PA[str(calibration["pressure_unit"])]

    position = config["position"]
    phi = _pig_phi(position)

    from .utils import path_exists

    if not path_exists(ods, f"barometry.gauge.{int(gauge_index) - 1}"):
        raise BarometryPigUnavailableError(
            f"barometry.gauge.{int(gauge_index) - 1} must be written before the PIG goes to "
            f"gauge.{int(gauge_index)}; map the main gauge first"
        )
    gauge = f"barometry.gauge.{int(gauge_index)}"
    identity = config["gauge"]
    set_path(ods, f"{gauge}.name", str(identity["name"]))
    set_path(ods, f"{gauge}.type.index", PENNING_TYPE_INDEX)
    set_path(ods, f"{gauge}.type.name", str(identity["type_name"]))
    set_path(
        ods,
        f"{gauge}.type.description",
        (
            f"{identity['description']}; pressure from I = V/{acquisition['shunt_resistance_ohm']:g} ohm "
            f"through I = {calibration['coefficient']} * P[{calibration['pressure_unit']}]"
            f"**{calibration['exponent']} ({calibration.get('label', 'unlabelled')} calibration), "
            f"centred {float(processing['width_s']) * 1e3:g} ms moving mean ignoring NaN"
        ),
    )
    set_path(ods, f"{gauge}.position.r", float(position["r"]))
    set_path(ods, f"{gauge}.position.z", float(position["z"]))
    set_path(ods, f"{gauge}.position.phi", phi)
    set_path(ods, f"{gauge}.pressure.time", record.time)
    set_path(ods, f"{gauge}.pressure.data", pressure_pa)

    clipped = (
        screen_clipping_mask(record.voltage, record.full_scale)
        if record.full_scale is not None
        else np.zeros(record.voltage.shape, dtype=bool)
    )
    return {
        "gauge_index": int(gauge_index),
        "file": record.path.name,
        "file_format": record.file_format,
        "sha256": record.sha256,
        "samples": int(record.time.size),
        "smoothing_span_samples": int(span),
        "calibration": dict(calibration),
        "nonpositive_current_fraction": float(np.mean(current <= 0.0)),
        "full_scale_V": record.full_scale,
        "clipping_assessed": record.full_scale is not None,
        "clipped_samples": int(clipped.sum()),
        # Pressure inside these intervals is a lower bound (scope at full scale).
        "clipped_intervals_s": _clipped_intervals(record.time, clipped),
    }


def _pig_phi(position: dict[str, Any]) -> float:
    """IMAS phi of the PIG port, checked against the clock angle VEST operations gave."""
    from .registry import port_clock_angle, port_phi

    port = str(position["port"])
    stated = position.get("clock_angle_deg")
    if stated is not None:
        port_angle = port_clock_angle(port)
        if abs(((port_angle - float(stated)) + 180.0) % 360.0 - 180.0) > 1e-9:
            raise ValueError(
                f"PIG clock angle {stated} deg is not port {port}'s {port_angle:g} deg"
            )
    return float(port_phi(port))


def barometry(
    ods: object,
    shot: int,
    tstart: float,
    tend: float,
    dt: float,
    *,
    raw_source: raw_db.RawSource | None = None,
    target_time: np.ndarray | None = None,
    pig_data_root: str | Path | None = None,
    main_gauge_quality: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Map gauge.0 (main gauge) and, when archived, gauge.1 (PIG).

    ``pig_data_root`` is the ``legacy/barometry_pig`` tree.  When it is unset
    or holds nothing for ``shot`` -- the normal case -- only gauge.0 is written
    and None is returned.  Otherwise the PIG is mapped and its summary
    (:func:`barometry_pig`) is returned with ``status: success``; an archived
    record that cannot be mapped (an excluded shot, an unreadable file) leaves
    gauge.0 in place and is returned as ``status: unavailable`` with the reason.
    Pass an empty ``main_gauge_quality`` dict to receive details if gauge.0's
    raw waveform is rejected.
    """
    vfit_barometry_static(ods)
    vfit_barometry_dynamic(
        ods, shot, tstart, tend, dt, raw_source=raw_source, target_time=target_time,
        main_gauge_quality=main_gauge_quality,
    )
    if not pig_archive_exists(shot, pig_data_root):
        return None
    try:
        summary = barometry_pig(ods, shot, data_root=pig_data_root)
    except BarometryPigUnavailableError as error:
        # Only data conditions (excluded shot, unreadable file, no main gauge)
        # are "unavailable"; a configuration or code error raises.
        return {"status": "unavailable", "reason": str(error)}
    return {"status": "success", **summary}


def barometry_from_raw_database(
    ods: object,
    shot: int,
    tstart: float,
    tend: float,
    dt: float,
    options: dict | None = None,
) -> None:
    raw_source = options.get("raw_source") if options else None
    pig_data_root = options.get("pig_data_root") if options else None
    main_gauge_quality = options.get("main_gauge_quality") if options else None
    barometry(
        ods, shot, tstart, tend, dt, raw_source=raw_source, pig_data_root=pig_data_root,
        main_gauge_quality=main_gauge_quality,
    )


__all__ = [
    "BarometryPigUnavailableError",
    "GAUGE_TYPES",
    "PENNING_TYPE_INDEX",
    "PIG_GAUGE_INDEX",
    "PIG_TREE",
    "PigRecord",
    "barometry",
    "barometry_from_raw_database",
    "barometry_pig",
    "gauge_type",
    "load_pig_record",
    "main_gauge_identity",
    "main_gauge_port_reference",
    "pig_archive_dir",
    "pig_archive_exists",
    "pig_file_candidates",
    "read_scope_csv",
    "resolve_gauge_identity",
    "vfit_barometry_dynamic",
    "vfit_barometry_static",
]
