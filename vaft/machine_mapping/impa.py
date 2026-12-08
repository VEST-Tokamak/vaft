"""VEST IMPA mapping: raw fields 114-121 to the magnetics IDS.

The array is processed from raw data for a single shot.  No reference or
vacuum shot is required at any point: the legacy pairing existed only so that
VFIT could build a plasma-only residual for equilibrium fitting, which is not
part of diagnostic calibration.

Machine constants live in ``vaft/machine_mapping/vest.yaml`` under
``magnetics.impa``; the algorithms live in :mod:`vaft.process.impa`.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Mapping

import numpy as np

from vaft.database import raw as raw_db
from vaft.process.impa import (
    ImpaProcessingConfig,
    ImpaResult,
    TfWindowCriteria,
    process_impa,
)
from vaft.validation.impa import (
    bz_channel_validity,
    channel_validity,
    manifest_checks,
    manifest_label,
)

from .magnetics import PROBE_LENGTH, vfit_plasma_current
from .registry import port_phi
from .tf import vfit_tf_current
from .effective_config import impa_shot_era
from .utils import _deep_merge, _shot_block, _resolve_info_file_path, load_yaml, path_exists, set_path

__all__ = [
    "HALL_PROBE_TYPE_INDEX",
    "IMPA_IDENTIFIER_PREFIX",
    "IMPA_PROBE_NODES",
    "impa",
    "impa_expected_fields",
    "impa_from_raw_database",
    "impa_probe_indices",
    "impa_probe_node",
    "load_impa_inputs",
    "process_impa_shot",
    "resolve_impa_config",
    "resolve_upper_impa_geometry",
]

#: ``magnetics/magnetics_probe_type_identifier``: 2 = mirnov, 3 = hall.
HALL_PROBE_TYPE_INDEX = 3
#: Identifier prefix so consumers select IMPA semantically, never by index.
IMPA_IDENTIFIER_PREFIX = "impa:"
#: Both nodes can carry IMPA data: the Hall channels measure the toroidal
#: field and belong in ``b_field_tor_probe``, while the dedicated vertical-field
#: sensors map to ``b_field_pol_probe``.  The Hall node is listed first because
#: it carries the array's position calibration.
IMPA_PROBE_NODES = ("magnetics.b_field_tor_probe", "magnetics.b_field_pol_probe")
#: The IMPA Bz sensors measure the vertical field, so under the IMAS convention
#: -- ``poloidal_angle`` being a **clockwise** angle from ``+R``, hence a
#: sensitive axis of ``(cos(poloidal_angle), -sin(poloidal_angle))`` in
#: ``(R, Z)`` -- their nominal poloidal angle is ``3*pi/2``, matching the
#: equilibrium probes (:data:`vaft.machine_mapping.magnetics.POLOIDAL_ANGLE`).
#:
#: A signed Bphi leakage tilt uses the horizontal azimuth +pi/2. Its
#: poloidal angle is 3*pi/2 + delta, so cos(poloidal_angle)=sin(delta)
#: along +phi; the horizontal projection has zero radial component.
IMPA_POLOIDAL_ANGLE = 3 * math.pi / 2
#: A Hall channel wired for the toroidal field has no sensitive component in
#: the poloidal plane at all: its normal lies in the horizontal plane, which
#: the IMAS DD declares with ``poloidal_angle = 0``.
IMPA_TOROIDAL_PROBE_POLOIDAL_ANGLE = 0.0
#: The DD defines ``b_field_tor_probe.toroidal_angle`` as the angle of the
#: sensor normal's horizontal projection from grad(R), counter-clockwise from
#: above (COCOS-11 phi-like, taken modulo pi). A toroidal-field sensor's
#: normal is parallel to grad(phi), which is pi/2 -- writing 0 there declares
#: a *radial* (B_R) sensor instead.
IMPA_TOROIDAL_PROBE_TOROIDAL_ANGLE = math.pi / 2

#: The port the array is inserted through: ``11M12``, which the port-status
#: document lists as "Triple probe + internal magnetic probe array".  The IMAS
#: toroidal angle is derived from it rather than stored, so it cannot drift
#: from the port table.  ``phi = 0.0`` would not be a placeholder a reader
#: could recognise: 0.0 is 12 o'clock, a real and different place on the
#: machine.
IMPA_PORT = "11M12"


def resolve_upper_impa_geometry(shot: int, *, info_file: str | None = None) -> dict | None:
    """Return documented Upper IMPA settings without assigning individual sensor positions."""
    config = _vest_config(info_file).get("impa", {}).get("upper_geometry", {})
    placement = config.get("placements", {}).get(shot)
    if placement is None:
        return None
    alignment = config["alignment"]
    installation = None
    if shot in alignment["shots"]:
        installation = {key: value for key, value in alignment.items() if key != "shots"}
    return {
        "reported_r_m": placement["reported_r_m"],
        "placement_source": config["placement_sources"][placement["source_key"]],
        "installation_alignment": installation,
    }


def _safe_vest_load(shot: int, field: int, raw_source: raw_db.RawSource | None = None):
    return raw_db.vest_load(
        shot,
        field,
        sample_opt=False if raw_source is None else raw_source,
    )


def _vest_config(info_file: str | None) -> Mapping[str, Any]:
    # Deliberately uncached: the mapping file is small, this is not a hot path,
    # and a cache here would serve stale settings to anything that rewrites it.
    return load_yaml(_resolve_info_file_path(info_file))


def resolve_impa_config(shot: int, info_file: str | None = None) -> dict[str, Any]:
    """Return the IMPA block for ``shot``, merging shot overrides over defaults.

    The base lives at the top level of the machine mapping rather than under
    ``magnetics``: IMPA is not part of the baseline magnetics description but an
    insertable diagnostic with its own stage and HSDS source.  A
    shot-keyed block may still override it, which is the same merge this always
    did, one level up.
    """
    content = _vest_config(info_file)
    default_block = content.get("0") or content.get(0) or {}
    shot_block = _shot_block(content, shot) or {}
    # A leftover nested block would be a second source of truth that silently
    # wins or silently loses depending on the reader, so refuse it outright.
    for label, block in (("default", default_block), (f"shot {shot}", shot_block)):
        if isinstance((block.get("magnetics") or {}).get("impa"), Mapping):
            raise ValueError(
                f"The {label} block still defines magnetics.impa; the IMPA machine "
                "description moved to the top-level `impa` section (issue #305)."
            )
    merged = _deep_merge(
        {"impa": content.get("impa") or {}},
        {"impa": shot_block.get("impa") or {}},
    )
    impa_config = merged.get("impa")
    if not isinstance(impa_config, Mapping) or not impa_config:
        raise ValueError(
            f"No IMPA configuration for shot {shot}; expected a top-level `impa` "
            "section in the VEST machine mapping"
        )
    return dict(impa_config)


def impa_expected_fields(shot: int, config: Mapping[str, Any] | None = None) -> list[int]:
    """Return the raw Hall field codes this shot's era actually wires.

    Applies the same ``shot_era_overrides`` channel narrowing that
    :func:`impa`/:func:`process_impa_shot` use internally -- the 2022-04-23
    block wires seven channels, not eight -- so a preflight/availability check
    built from this agrees with what the mapper actually reads instead of
    assuming every era wires all eight and flagging an intentionally-absent
    channel as missing.
    """
    config = dict(config) if config is not None else resolve_impa_config(shot)
    return [int(spec["field"]) for spec in _channel_specs(config, int(shot))]


def _channel_specs(config: Mapping[str, Any], shot: int) -> list[dict[str, Any]]:
    """Return the channels wired for ``shot``, in array order.

    A campaign may not wire every position -- the 2022-04-23 block runs seven
    channels, without field 121 -- so an era may narrow the default set.
    """
    channels = config.get("channels") or {}
    specs = []
    for key in sorted(channels, key=lambda value: int(value)):
        entry = dict(channels[key])
        entry["index"] = int(key)
        specs.append(entry)
    if not specs:
        raise ValueError("The IMPA configuration defines no channels")

    era, _ = impa_shot_era(config.get("calibration") or {}, int(shot))
    wired = (era or {}).get("channels")
    if wired:
        allowed = {int(field) for field in wired}
        specs = [spec for spec in specs if int(spec["field"]) in allowed]
    return specs


def _resolve_gain(calibration: Mapping[str, Any], shot: int) -> float:
    """Return the Hall gain for ``shot``, honouring verified shot-era ranges."""
    gain = float(calibration.get("gain", -2.0 / 15.0))
    era, _ = impa_shot_era(calibration, int(shot))
    return gain if era is None else float(era.get("gain", gain))


def _bz_specs(config: Mapping[str, Any], shot: int) -> list[dict[str, Any]]:
    """Return the dedicated vertical-field channels wired for ``shot``."""
    channels = config.get("bz_channels") or {}
    specs = []
    for key in sorted(channels, key=lambda value: int(value)):
        entry = dict(channels[key])
        entry["index"] = int(key)
        specs.append(entry)
    era, _ = impa_shot_era(config.get("calibration") or {}, int(shot))
    wired = (era or {}).get("bz_channels")
    if wired:
        allowed = {int(field) for field in wired}
        specs = [spec for spec in specs if int(spec["field"]) in allowed]
    return specs


def _processing_config(config: Mapping[str, Any], shot: int) -> ImpaProcessingConfig:
    processing = config.get("processing") or {}
    calibration = config.get("calibration") or {}
    tf_compensation = config.get("tf_compensation") or {}
    bounds = tf_compensation.get("tilt_bounds_deg", (-10.0, 10.0))
    return ImpaProcessingConfig(
        sample_rate=float(processing.get("sample_rate", 25_000.0)),
        signal_lowpass_hz=float(processing.get("signal_lowpass_hz", 250.0)),
        position_lowpass_hz=float(processing.get("position_lowpass_hz", 2_500.0)),
        gain=_resolve_gain(calibration, shot),
        baseline=str(processing.get("baseline", "first_sample")),
        baseline_samples=int(processing.get("baseline_samples", 2_500)),
        tf_turns=int(tf_compensation.get("tf_turns", 24)),
        tilt_bounds_deg=(float(min(bounds)), float(max(bounds))),
        orientation=str(tf_compensation.get("orientation", "toroidal")),
        alpha_tolerance=float(tf_compensation.get("alpha_tolerance", 0.15)),
    )


def _window_criteria(config: Mapping[str, Any]) -> TfWindowCriteria:
    window = config.get("calibration_window") or {}
    defaults = TfWindowCriteria()
    return TfWindowCriteria(
        tf_current_min=float(window.get("tf_current_min", defaults.tf_current_min)),
        tf_current_min_fraction=float(
            window.get("tf_current_min_fraction", defaults.tf_current_min_fraction)
        ),
        ip_max=float(window.get("ip_max", defaults.ip_max)),
        pf_current_max=float(window.get("pf_current_max", defaults.pf_current_max)),
        min_duration=float(window.get("min_duration", defaults.min_duration)),
        tf_dynamic_range_min=float(window.get("tf_dynamic_range_min", defaults.tf_dynamic_range_min)),
        smoothing_samples=int(window.get("smoothing_samples", defaults.smoothing_samples)),
    )


def _resample(reference_time: np.ndarray, time: np.ndarray, values: np.ndarray) -> np.ndarray:
    time = np.asarray(time, dtype=float)
    values = np.asarray(values, dtype=float)
    if time.size == reference_time.size and np.allclose(time, reference_time):
        return values
    # anti-alias: channel alignment onto the first-loaded channel's grid, which
    # is the same DAQ rate; the allclose guard above makes the common case a
    # no-op.  Open: #432 (whether IMPA's configured sample_rate, defaulted to
    # 25 kHz, matches its channels).
    return np.interp(reference_time, time, values)


def load_impa_inputs(
    shot: int,
    config: Mapping[str, Any],
    *,
    raw_source: raw_db.RawSource | None = None,
) -> dict[str, Any]:
    """Load the raw IMPA channels plus the same-shot TF, Ip and PF context.

    A missing IMPA channel is recorded as invalid rather than aborting the
    shot; missing Ip or PF context only disables the corresponding
    clean-window criterion, which the returned notes make explicit.
    """
    specs = _channel_specs(config, int(shot))
    notes: list[str] = []

    reference_time: np.ndarray | None = None
    raw_signals: list[np.ndarray | None] = []
    for spec in specs:
        field = int(spec["field"])
        try:
            time, values = raw_db.require_signal(
                _safe_vest_load(shot, field, raw_source),
                shot=shot,
                field=field,
                signal_name=f"raw IMPA voltage ({spec.get('label', field)})",
            )
        except raw_db.RawSignalUnavailableError as error:
            notes.append(str(error))
            raw_signals.append(None)
            continue
        if reference_time is None:
            reference_time = np.asarray(time, dtype=float)
        raw_signals.append(_resample(reference_time, time, values))

    if reference_time is None:
        fields = [int(spec["field"]) for spec in specs]
        raise raw_db.RawSignalUnavailableError(
            shot,
            fields[0],
            f"none of the IMPA channels {fields} returned a waveform",
            signal_name="raw IMPA voltage",
        )

    n_samples = reference_time.size
    raw = np.full((len(specs), n_samples), np.nan)
    channel_valid = np.zeros(len(specs), dtype=bool)
    for index, values in enumerate(raw_signals):
        if values is None:
            continue
        raw[index] = values
        channel_valid[index] = True

    bz_specs = _bz_specs(config, shot)
    bz_raw = np.full((len(bz_specs), n_samples), np.nan) if bz_specs else None
    bz_valid = np.zeros(len(bz_specs), dtype=bool) if bz_specs else None
    for index, spec in enumerate(bz_specs):
        field = int(spec["field"])
        try:
            bz_time, values = raw_db.require_signal(
                _safe_vest_load(shot, field, raw_source),
                shot=shot,
                field=field,
                signal_name=f"raw IMPA Bz voltage ({spec.get('label', field)})",
            )
        except raw_db.RawSignalUnavailableError as error:
            notes.append(str(error))
            continue
        bz_raw[index] = _resample(reference_time, bz_time, values)
        bz_valid[index] = True

    tf_time, i_tf = vfit_tf_current(shot, raw_source=raw_source)
    i_tf = _resample(reference_time, tf_time, i_tf)

    ip: np.ndarray | None = None
    try:
        ip_time, ip_values = vfit_plasma_current(shot, raw_source=raw_source)
    except (raw_db.RawSignalUnavailableError, FileNotFoundError, ValueError) as error:
        notes.append(f"plasma current unavailable; Ip criterion skipped ({error})")
    else:
        ip = _resample(reference_time, ip_time, ip_values)

    pf_currents: np.ndarray | None = None
    try:
        from .pf_active import vfit_pf

        pf_time, pf_values = vfit_pf(shot, raw_source=raw_source)
    except Exception as error:  # noqa: BLE001 - PF context is optional here
        notes.append(f"PF currents unavailable; PF criterion skipped ({error})")
    else:
        pf_currents = np.vstack([_resample(reference_time, pf_time, values) for values in pf_values])

    return {
        "time": reference_time,
        "raw": raw,
        "channel_valid": channel_valid,
        "i_tf": i_tf,
        "ip": ip,
        "pf_currents": pf_currents,
        "specs": specs,
        "bz_specs": bz_specs,
        "bz_raw": bz_raw,
        "bz_channel_valid": bz_valid,
        "notes": notes,
    }


def _reindex_by_field(values: np.ndarray, indices: list[int | None], n_target: int) -> np.ndarray:
    """Reorder a per-channel array onto a target channel layout.

    Target positions with no matching source channel come back as the
    array's own "missing" value (``NaN`` for float arrays, ``False`` for
    bool), so those channels read as uncalibrated rather than borrowing a
    neighbour's number.
    """
    values = np.asarray(values)
    fill = False if values.dtype.kind == "b" else np.nan
    out = np.full(n_target, fill, dtype=values.dtype)
    for target_index, source_index in enumerate(indices):
        if source_index is not None and source_index < values.shape[0]:
            out[target_index] = values[source_index]
    return out


def _align_reference_to_target(
    reference: ImpaResult,
    reference_specs: list[dict[str, Any]],
    target_specs: list[dict[str, Any]],
) -> ImpaResult:
    """Reindex a reference calibration onto this shot's own channel layout.

    A reference shot may come from a different era with a different set of
    wired channels (the 2022 alignment block runs seven, later shots eight),
    so the two arrays cannot simply be broadcast against each other.  Align by
    field code instead: a target channel whose field the reference never
    wired is left uncalibrated rather than crashing the whole shot or silently
    reusing an unrelated neighbour's fit.
    """
    reference_field_to_index = {int(spec["field"]): index for index, spec in enumerate(reference_specs)}
    indices = [reference_field_to_index.get(int(spec["field"])) for spec in target_specs]
    n_target = len(target_specs)
    if all(index is None for index in indices):
        raise ValueError(
            "IMPA reference shares no raw field code with this shot's channels; "
            "its calibration cannot be transferred"
        )

    geometry = dataclasses.replace(
        reference.geometry,
        r=_reindex_by_field(reference.geometry.r, indices, n_target),
        z=_reindex_by_field(reference.geometry.z, indices, n_target),
    )
    coupling = reference.coupling
    if coupling is not None:
        coupling = dataclasses.replace(
            coupling,
            alpha=_reindex_by_field(coupling.alpha, indices, n_target),
            beta=_reindex_by_field(coupling.beta, indices, n_target),
            tilt_deg=_reindex_by_field(coupling.tilt_deg, indices, n_target),
            coupling_ratio=_reindex_by_field(coupling.coupling_ratio, indices, n_target),
            rmse=_reindex_by_field(coupling.rmse, indices, n_target),
            nrmse=_reindex_by_field(coupling.nrmse, indices, n_target),
            r_squared=_reindex_by_field(coupling.r_squared, indices, n_target),
            residual_trend=_reindex_by_field(coupling.residual_trend, indices, n_target),
            bound_hit=_reindex_by_field(coupling.bound_hit, indices, n_target),
        )
    return dataclasses.replace(reference, geometry=geometry, coupling=coupling)


def process_impa_shot(
    shot: int,
    *,
    raw_source: raw_db.RawSource | None = None,
    config: Mapping[str, Any] | None = None,
    reference_shot: int | None = None,
) -> tuple[ImpaResult, dict[str, Any]]:
    """Resolve configuration, load one shot and run the IMPA pipeline.

    ``reference_shot`` optionally names a TF reference taken with the array in
    the same position; its geometry and coupling are then applied to ``shot``
    instead of being re-fitted.  The reference is aligned onto this shot's own
    channel layout by raw field code first, so a reference from an era with a
    different wired-channel count still applies cleanly.  The single-shot path
    never requires one.
    """
    config = dict(config) if config is not None else resolve_impa_config(shot)
    reference = None
    reference_specs = None
    if reference_shot is not None:
        reference, reference_inputs = process_impa_shot(
            int(reference_shot), raw_source=raw_source, config=config
        )
        if not reference.quality.is_usable:
            raise ValueError(
                f"IMPA reference shot {reference_shot} is not usable as a calibration "
                f"({manifest_label(reference.quality.status)}): {'; '.join(reference.quality.reasons)}"
            )
        reference_specs = reference_inputs["specs"]
    inputs = load_impa_inputs(shot, config, raw_source=raw_source)
    if reference is not None:
        reference = _align_reference_to_target(reference, reference_specs, inputs["specs"])
    geometry = config.get("geometry") or {}
    quality = config.get("quality") or {}
    crosstalk_config = config.get("crosstalk") or {}
    r_bounds = geometry.get("r_bounds", (0.1, 0.8))
    configured_r = geometry.get("r")

    result = process_impa(
        inputs["time"],
        inputs["raw"],
        inputs["i_tf"],
        config=_processing_config(config, int(shot)),
        criteria=_window_criteria(config),
        ip=inputs["ip"],
        pf_currents=inputs["pf_currents"],
        channel_valid=inputs["channel_valid"],
        r=np.asarray(configured_r, dtype=float) if configured_r else None,
        z=float(geometry.get("z", 0.0)),
        pitch=float(geometry.get("radial_pitch", 0.05)),
        r_bounds=(float(min(r_bounds)), float(max(r_bounds))),
        r0_initial=float(geometry.get("r0_initial", 0.4)),
        max_normalized_rmse=float(quality.get("max_normalized_rmse", 0.15)),
        reference=reference,
        b_z_raw=inputs["bz_raw"],
        bz_channel_valid=inputs["bz_channel_valid"],
        fit_pitch=bool(geometry.get("fit_pitch", False)),
        max_crosstalk_angle_deg=float(crosstalk_config.get("max_angle_deg", 30.0)),
        min_crosstalk_r_squared=float(crosstalk_config.get("min_r_squared", 0.8)),
        bz_gain=config.get("calibration", {}).get("bz_gain"),
        bz_radial_offset=float(geometry.get("bz_radial_offset", 0.01)),
    )
    object.__setattr__(result, "provenance", {**result.provenance, "shot": int(shot)})
    return result, inputs


def _probe_node(orientation: str) -> str:
    return "magnetics.b_field_tor_probe" if orientation == "toroidal" else "magnetics.b_field_pol_probe"


def _existing_probe_count(ods: Any, node: str) -> int:
    """Return the current probe-array length without creating ODS branches."""
    leaf = node.split(".")[-1]
    try:
        probes = ods[node] if not isinstance(ods, dict) else ods["magnetics"][leaf]
        return len(probes)
    except (KeyError, IndexError, TypeError, ValueError):
        return 0


def impa_probe_node(ods: Any) -> str | None:
    """Return the primary magnetics node holding this ODS's IMPA channels.

    When both are populated this is the Hall node, which carries the array's
    resolved positions; pass an explicit node to :func:`impa_probe_indices` to
    address the vertical-field sensors.
    """
    for node in IMPA_PROBE_NODES:
        if _impa_indices_in(ods, node):
            return node
    return None


def _impa_indices_in(ods: Any, node: str) -> list[int]:
    leaf = node.split(".")[-1]
    indices = []
    for index in range(_existing_probe_count(ods, node)):
        path = f"{node}.{index}.identifier"
        if not path_exists(ods, path):
            continue
        value = ods[path] if not isinstance(ods, dict) else ods["magnetics"][leaf][index]["identifier"]
        if str(value).startswith(IMPA_IDENTIFIER_PREFIX):
            indices.append(index)
    return indices


def impa_probe_indices(ods: Any, node: str | None = None) -> list[int]:
    """Return the probe indices holding IMPA channels, located by identifier.

    Searches both magnetics probe nodes unless ``node`` names one, since the
    array lands in whichever matches its mounting.
    """
    if node is not None:
        return _impa_indices_in(ods, node)
    for candidate in IMPA_PROBE_NODES:
        found = _impa_indices_in(ods, candidate)
        if found:
            return found
    return []


def _target_time(source_time: np.ndarray, tstart: float, tend: float, dt: float) -> np.ndarray:
    source_time = np.asarray(source_time, dtype=float)
    if dt > 0 and source_time.size:
        start = max(float(tstart), float(source_time[0]))
        end = min(float(tend), float(source_time[-1]))
        if end > start:
            return np.arange(start, end, dt)
    return source_time


def _bz_channel_status(result: ImpaResult, index: int, wired: bool) -> tuple[int, str]:
    """Return the IDS validity flag and a reason for one vertical-field sensor."""
    calibrated = result.crosstalk is not None and bool(np.isfinite(result.crosstalk.sin_angle[index]))
    return bz_channel_validity(result.quality, wired=wired, calibrated=calibrated)


def _channel_status(result: ImpaResult, index: int) -> tuple[int, str]:
    """Return the IDS validity flag and a short reason for one channel."""
    return channel_validity(
        result.quality,
        wired=bool(result.channel_valid[index]),
        coupled=result.coupling is not None and bool(np.isfinite(result.coupling.alpha[index])),
        finite=bool(np.any(np.isfinite(result.b_z[index]))),
    )


def impa(
    ods: Any,
    shot: int,
    tstart: float = 0.26,
    tend: float = 0.36,
    dt: float = 4.0e-5,
    *,
    raw_source: raw_db.RawSource | None = None,
    reference_shot: int | None = None,
) -> dict[str, Any]:
    """Map one shot's calibrated IMPA measurement into the magnetics IDS.

    The eight channels are appended after the probes already present and are
    identified by ``identifier``; existing probe indices never move.  Returns a
    status dictionary carrying the calibration provenance and quality verdict.
    """
    result, inputs = process_impa_shot(
        int(shot), raw_source=raw_source, reference_shot=reference_shot
    )
    specs = inputs["specs"]
    orientation = str(result.provenance.get("orientation", "toroidal"))
    node = _probe_node(orientation)
    base = _existing_probe_count(ods, node)
    target_time = _target_time(result.time, tstart, tend, dt)

    channel_status: dict[str, Any] = {}
    for offset, spec in enumerate(specs):
        index = base + offset
        prefix = f"{node}.{index}"
        name = str(spec.get("label", f"IMPA {offset + 1:02d}"))
        validity, reason = _channel_status(result, offset)

        set_path(ods, f"{prefix}.name", name)
        set_path(ods, f"{prefix}.identifier", f"{IMPA_IDENTIFIER_PREFIX}{name}")
        set_path(ods, f"{prefix}.position.r", float(result.geometry.r[offset]))
        set_path(ods, f"{prefix}.position.z", float(result.geometry.z[offset]))
        set_path(ods, f"{prefix}.position.phi", port_phi(IMPA_PORT))
        set_path(ods, f"{prefix}.length", PROBE_LENGTH)
        set_path(
            ods,
            f"{prefix}.poloidal_angle",
            IMPA_TOROIDAL_PROBE_POLOIDAL_ANGLE if orientation == "toroidal" else IMPA_POLOIDAL_ANGLE,
        )
        if orientation == "toroidal":
            # Only a toroidal-facing sensor has a horizontal normal to measure
            # this angle from. A poloidal one's normal is vertical, so its
            # horizontal projection is the zero vector and the angle does not
            # exist -- writing 0.0 there declared a radial (B_R) sensor, which
            # is the error this constant's own docstring warns about.
            set_path(ods, f"{prefix}.toroidal_angle", IMPA_TOROIDAL_PROBE_TOROIDAL_ANGLE)
        set_path(ods, f"{prefix}.type.index", HALL_PROBE_TYPE_INDEX)
        set_path(ods, f"{prefix}.type.name", "hall")
        set_path(ods, f"{prefix}.type.description", "VEST internal magnetic probe array (Hall probe)")

        # Raw provenance is always meaningful, even for a rejected calibration.
        if bool(result.channel_valid[offset]):
            set_path(ods, f"{prefix}.voltage.time", np.asarray(result.time, dtype=float))
            set_path(ods, f"{prefix}.voltage.data", np.asarray(inputs["raw"][offset], dtype=float))
        set_path(ods, f"{prefix}.voltage.validity", int(validity))
        set_path(ods, f"{prefix}.field.validity", int(validity))

        # A failed channel is left without a field waveform: a zero-filled
        # trace would be indistinguishable from a real measurement.
        if validity >= 0:
            # ``b_field_tor_probe.field`` is the toroidal field the probe
            # measures; only a poloidal mounting yields a compensated Bz.
            measurement = result.b_measured if orientation == "toroidal" else result.b_z
            values = np.asarray(measurement[offset], dtype=float)
            finite = np.isfinite(values)
            if finite.any():
                # anti-alias: impa_lowpass (process/impa.py) band-limits the field
                # on the source grid before this projection.
                set_path(ods, f"{prefix}.field.time", target_time)
                set_path(
                    ods,
                    f"{prefix}.field.data",
                    np.interp(target_time, result.time[finite], values[finite]),
                )

        channel_status[name] = {
            "field": int(spec["field"]),
            "probe_index": index,
            "validity": int(validity),
            "reason": reason,
            "r": float(result.geometry.r[offset]),
            "z": float(result.geometry.z[offset]),
        }
        if result.coupling is not None:
            channel_status[name].update(
                {
                    "alpha": float(result.coupling.alpha[offset]),
                    "tilt_deg": float(result.coupling.tilt_deg[offset]),
                    "coupling_ratio": float(result.coupling.coupling_ratio[offset]),
                    # Only alpha/R is observable from a TF-only window, so the
                    # radius implied by assuming a toroidally aligned probe is
                    # what a future geometry survey can actually be checked
                    # against.
                    "implied_radius_alpha_unity": (
                        float(result.geometry.r[offset] / result.coupling.alpha[offset])
                        if np.isfinite(result.coupling.alpha[offset]) and result.coupling.alpha[offset] != 0
                        else float("nan")
                    ),
                    "nrmse": float(result.coupling.nrmse[offset]),
                    "r_squared": float(result.coupling.r_squared[offset]),
                    "bound_hit": bool(result.coupling.bound_hit[offset]),
                }
            )

    # The dedicated vertical-field sensors sit at the positions the Hall
    # channels just established, so they map as poloidal-field probes there.
    bz_status: dict[str, Any] = {}
    bz_specs = inputs["bz_specs"]
    if bz_specs and result.b_z_corrected is not None:
        bz_base = _existing_probe_count(ods, "magnetics.b_field_pol_probe")
        # A vertical-field sensor is only interpretable at a position the Hall
        # channels resolved, so never map more than the geometry covers.
        mappable = min(len(bz_specs), int(np.size(result.geometry.r)))
        for offset, spec in enumerate(bz_specs[:mappable]):
            index = bz_base + offset
            prefix = f"magnetics.b_field_pol_probe.{index}"
            name = str(spec.get("label", f"IMPA Bz {offset + 1:02d}"))
            wired = bool(result.bz_channel_valid[offset]) if result.bz_channel_valid is not None else False
            bz_validity, bz_reason = _bz_channel_status(result, offset, wired)

            # Fixed hardware offset from the Hall sensor in the same probe
            # housing; the two are not co-located.
            bz_r = float(result.bz_r[offset]) if result.bz_r is not None else float(result.geometry.r[offset])
            set_path(ods, f"{prefix}.name", name)
            set_path(ods, f"{prefix}.identifier", f"{IMPA_IDENTIFIER_PREFIX}{name}")
            set_path(ods, f"{prefix}.position.r", bz_r)
            set_path(ods, f"{prefix}.position.z", float(result.geometry.z[offset]))
            set_path(ods, f"{prefix}.position.phi", port_phi(IMPA_PORT))
            set_path(ods, f"{prefix}.length", PROBE_LENGTH)
            set_path(ods, f"{prefix}.type.index", HALL_PROBE_TYPE_INDEX)
            set_path(ods, f"{prefix}.type.name", "hall")
            set_path(
                ods,
                f"{prefix}.type.description",
                "VEST internal magnetic probe array (Hall probe, vertical field)",
            )
            tilt = 0.0
            if bz_validity >= 0 and result.crosstalk is not None:
                angle = float(result.crosstalk.angle_deg[offset])
                if np.isfinite(angle):
                    tilt = math.radians(angle)
            set_path(ods, f"{prefix}.poloidal_angle", (IMPA_POLOIDAL_ANGLE + tilt) % (2 * math.pi))
            if abs(tilt) > 1e-12:
                set_path(ods, f"{prefix}.toroidal_angle", math.pi / 2)

            if wired and inputs["bz_raw"] is not None:
                set_path(ods, f"{prefix}.voltage.time", np.asarray(result.time, dtype=float))
                set_path(ods, f"{prefix}.voltage.data", np.asarray(inputs["bz_raw"][offset], dtype=float))
            set_path(ods, f"{prefix}.voltage.validity", int(bz_validity))
            set_path(ods, f"{prefix}.field.validity", int(bz_validity))

            if bz_validity >= 0:
                values = np.asarray(result.b_z_corrected[offset], dtype=float)
                finite = np.isfinite(values)
                if finite.any():
                    # anti-alias: as above -- impa_lowpass has already band-limited
                    # this field on the source grid.
                    set_path(ods, f"{prefix}.field.time", target_time)
                    set_path(
                        ods,
                        f"{prefix}.field.data",
                        np.interp(target_time, result.time[finite], values[finite]),
                    )

            bz_status[name] = {
                "field": int(spec["field"]),
                "probe_index": index,
                "validity": int(bz_validity),
                "reason": bz_reason,
                "r": bz_r,
                "sensitive_axis_r_phi_z": [0.0, math.sin(tilt), math.cos(tilt)],
                "sensitive_axis_basis": "fitted TF leakage" if abs(tilt) > 1e-12 else "nominal vertical",
            }
            if result.crosstalk is not None:
                bz_status[name].update(
                    {
                        "crosstalk_slope_v_per_t": float(result.crosstalk.slope_v_per_t[offset]),
                        "crosstalk_r_squared": float(result.crosstalk.r_squared[offset]),
                        "crosstalk_angle_deg": float(result.crosstalk.angle_deg[offset]),
                    }
                )

    status: dict[str, Any] = {
        "shot": int(shot),
        # The manifest's spelling of the verdict: valid, warning or invalid.
        "status": manifest_label(result.quality.status),
        "orientation": orientation,
        "ids_node": node,
        "checks": manifest_checks(result.quality),
        "reasons": list(result.quality.reasons) + list(inputs["notes"]),
        "provenance": dict(result.provenance),
        "geometry_method": result.geometry.method,
        "channels": channel_status,
        "bz_channels": bz_status,
        "incident_angle_deg": result.geometry.incident_angle_deg,
        "fitted_pitch": result.geometry.pitch,
    }
    if result.geometry.r0 is not None:
        status["r0"] = float(result.geometry.r0)
    if result.geometry.nrmse is not None:
        status["geometry_nrmse"] = float(result.geometry.nrmse)
    upper_geometry = resolve_upper_impa_geometry(int(shot))
    if upper_geometry is not None:
        status["upper_geometry"] = upper_geometry
    return status


def impa_from_raw_database(
    ods: Any,
    shot: int,
    tstart: float = 0.26,
    tend: float = 0.36,
    dt: float = 4.0e-5,
    options: dict | None = None,
) -> dict[str, Any]:
    """Raw-database entry point matching the other VEST diagnostic mappers."""
    raw_source = options.get("raw_source") if options else None
    return impa(ods, shot, tstart, tend, dt, raw_source=raw_source)
