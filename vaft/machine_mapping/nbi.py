"""`nbi` IDS mapping for the VEST neutral beam.

The geometry here is **NUBEAM-derived, not as-built**: it
comes from ``mdescr_VEST_190307.dat``, the machine description the validated
VEST NUBEAM case runs with, and is stored natively in ``vest.yaml`` so the
provenance survives. Open: #265 (reconciliation against the real hardware);
until that happens the diagnostic registry keeps this mapping ``partial``.

Four conversions are needed, and each is a place the obvious reading is wrong:

* **Tangency radius.** NUBEAM signs it (``srtcen = -0.22129``). IMAS documents
  ``tangency_radius`` as a *major radius* -- a magnitude -- and carries the
  injection sense separately in ``direction`` (-1 clockwise seen from above).
  So the magnitude is taken and the direction written explicitly. The direction
  is not derived from the sign by a rule inferred from one case; it is recorded
  in ``vest.yaml`` from three agreeing observations of the run itself.
* **Widths.** ``mdescr`` gives half-widths. IMAS ``width_horizontal`` is the
  full width of "the smallest rectangle that surrounds the outer dimensions of
  the beamlets", so both are doubled.
* **Angles.** ``mdescr`` is in degrees, IMAS in radians. The two divergences
  are one Gaussian component carrying both axes, not one component per axis:
  IMAS components are populations with a particle fraction each, so a split
  would assert two populations of 100% of the beam.
* **Focal length.** NUBEAM spells "unfocused" as 1.2e11 m. Writing that into
  ``focus`` would be a fictitious hundred-million-kilometre focal length, so
  those fields are left absent instead.

For the audited 2024 shots, archived scope voltage estimates the full beam
energy during extraction. The mapping report provides the other scope
signals and the extraction-side electrical power. :func:`nbi_run_conditions`
is the separate entry point for NUBEAM input conditions.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
from typing import Any, Optional

import numpy as np
from omas import ODS

from vaft.database.filedb import FileDB
from vaft.database.raw import load_raw
from vaft.ods_access import path_count

from .nbi_shotlog import parse_nbi_shotlog
from .registry import port_phi
from .utils import load_yaml, package_data_path

__all__ = [
    "load_nbi_daq",
    "load_nbi_scope",
    "nbi",
    "nbi_daq_channels",
    "nbi_run_conditions",
    "parse_nbi_shotlog",
    "seed_settings",
]

#: Above this, NUBEAM's focal length means "unfocused" rather than a distance.
_UNFOCUSED_M = 1.0e9

_SCOPE_MAPPER = "vaft.machine_mapping.nbi"
_LEGACY_DAQ_MAPPER = "vaft.machine_mapping.nbi.legacy_daq"
_SEED_SETTINGS_MAPPER = "vaft.machine_mapping.nbi.seed_settings"
_SCOPE_COLUMNS = b"TIME,CH1,CH2,CH3,CH4,CH5,CH8,,TIME,MATH4"
_SCOPE_COMMENT = " Full-energy estimate from the archived NBI extraction voltage."


def _read_scope(shot: int, source: dict, options: dict) -> dict | None:
    explicit_root = options.get("filedb_root")
    configured = explicit_root is not None or FileDB.canonical_environment_variable in os.environ
    filedb = (
        FileDB.from_config({"filedb_root": explicit_root})
        if configured else FileDB("/srv/vest.filedb")
    )
    path = filedb.legacy("nbi", shot, artifact="input") / "scope" / f"{shot}_ALL.csv"
    try:
        original = path.read_bytes()
    except FileNotFoundError:
        if configured:
            raise
        return None
    digest = hashlib.sha256(original).hexdigest()
    if digest != source["sha256"]:
        raise ValueError(f"NBI scope archive does not match the audited SHA-256: {path}")

    stream = io.BytesIO(original)
    for line in stream:
        if line.strip() == _SCOPE_COLUMNS:
            break
    else:
        raise ValueError(f"NBI scope CSV has unexpected columns: {path}")
    values = np.loadtxt(
        (line.strip().replace(b"1.#INF00e+00", b"inf") for line in stream if line.strip()),
        delimiter=",", comments=None, usecols=(0, 1, 2, 3, 4, 5, 6, 8, 9),
    )
    if (
        values.shape != (50000, 9)
        or not np.array_equal(values[:, 0], values[:, 7])
        or not np.allclose(np.diff(values[:, 0]), 4e-7, rtol=0, atol=1e-10)
    ):
        raise ValueError(f"NBI scope CSV has an unexpected sample count or time grid: {path}")
    values[~np.isfinite(values)] = np.nan
    time, ch1, ch2, ch3, ch4, ch5, ch8, _, math4 = values.T

    reference = options.get("time_reference", "nominal")
    nominal = source["nominal_offset_ms"] * 1e-3
    offset = nominal if reference == "nominal" else 0.0

    # Restrict the CH1 energy estimate to the positive extraction pulse.
    # The 10% level uses the shot's own pre-trigger baseline and pulse height.
    beam_current = ch2 * 100.0
    baseline = np.nanmedian(beam_current[time < -1e-3])
    pulse_level = np.nanpercentile(beam_current[time >= 0], 95)
    threshold = baseline + 0.1 * (pulse_level - baseline)
    valid_energy = (time >= 0) & (beam_current > threshold) & (ch1 > 0)
    if not pulse_level > baseline or not np.any(valid_energy):
        raise ValueError(f"NBI scope CSV has no usable extraction pulse: {path}")

    return {
        "time_s": time + offset,
        "trigger_relative_time_s": time,
        "energy_samples": valid_energy,
        "extraction_voltage_V": ch1 * 10000.0,
        "beam_current_A": beam_current,
        "suppression_current_A": ch3 * 10.0,
        "trigger_V": ch4,
        "ch5_scope_V": ch5,
        "ch8_scope_V": ch8,
        "extracted_electrical_power_W": math4 * 1000.0,
        "provenance": {
            "shot": shot,
            "filedb_path": path.relative_to(filedb.root).as_posix(),
            "sha256": digest,
            "time_reference": "nominal_discharge" if reference == "nominal" else "scope_trigger",
            "applied_offset_s": offset,
            "nominal_offset_s": nominal,
            "measured_scope_to_daq_offset_s": None,
            "energy": "CH1 * 10000 eV on the positive CH2 extraction pulse",
            "energy_current_threshold_A": float(threshold),
            "current_conversion_A_per_V": {"CH2": 100.0, "CH3": 10.0},
            "raw_channels": {
                "CH5": "suppression voltage per NB ShotLog; scope-specific gain unverified",
                "CH8": "neutralizer gauge per NB ShotLog; pressure conversion unverified",
            },
            "power": "electrical extraction proxy from MATH4, in W",
            "nonfinite_samples": {
                "CH3": int(np.count_nonzero(np.isnan(ch3))),
                "MATH4": int(np.count_nonzero(np.isnan(math4))),
            },
        },
    }


def load_nbi_scope(shot: int, *, filedb_root=None, time_reference: str = "nominal") -> dict:
    """Load the verified native-rate scope signals and provenance for one shot."""
    if time_reference not in ("nominal", "archive"):
        raise ValueError("NBI time_reference must be 'nominal' or 'archive'")
    shot = int(shot)
    config = load_yaml(package_data_path("vest.yaml"))[0]["nbi"]["scope_archive"]
    source = config["shots"].get(shot)
    if source is None:
        raise ValueError(f"Shot {shot} has no audited NBI scope archive")
    scope = _read_scope(shot, source, {"filedb_root": filedb_root, "time_reference": time_reference})
    if scope is None:
        raise FileNotFoundError(f"NBI scope for shot {shot} is unavailable; set VAFT_FILEDB_DIR or filedb_root")
    return scope


def _legacy_daq_session(shot: int, config: dict) -> dict | None:
    return next((session for session in config["sessions"] if shot in session["shots"]), None)


def nbi_daq_channels(shot: int) -> tuple[int, ...]:
    """Return the audited DAQ field codes for a shot without opening FileDB."""
    config = load_yaml(package_data_path("vest.yaml"))[0]["nbi"]["legacy_daq"]
    session = _legacy_daq_session(int(shot), config)
    return tuple(session["codes"]) if session is not None else ()


def _read_legacy_daq(shot: int, config: dict, session: dict, filedb_root) -> dict:
    filedb = (
        FileDB.from_config({"filedb_root": filedb_root})
        if filedb_root is not None or FileDB.canonical_environment_variable in os.environ
        else FileDB("/srv/vest.filedb")
    )
    path = filedb.raw(shot) / f"vest_{shot}_daq_raw.json.gz"
    if not path.is_file():
        raise FileNotFoundError(f"NBI DAQ archive for shot {shot} is unavailable: {path}")

    channels = {}
    unavailable = {}
    for code in session["codes"]:
        loaded = load_raw(shot, code, sample_opt=str(path))
        if loaded is None or len(loaded[0]) < 2:
            unavailable[code] = "missing or empty archive channel"
            continue
        time, raw = loaded
        # A fast trace at a reused field ID does not match the audited slow DAQ.
        if not np.isclose(time[0], 0.0, rtol=0, atol=1e-8) or not np.allclose(
            np.diff(time), 40e-6, rtol=1e-4, atol=0
        ):
            unavailable[code] = "timebase differs from the audited 40 us DAQ"
            continue
        finite = raw[np.isfinite(raw)]
        if not finite.size:
            unavailable[code] = "no finite samples"
            continue
        channel = {"name": config["channels"][code], "time_s": time, "raw_data": raw}
        channels[code] = channel
        if np.ptp(finite) == 0:
            channel["quality"] = "constant"
            continue

        calibration = session.get("calibration", {}).get(code)
        if calibration is None:
            continue
        if "exponent" in calibration:
            slope, intercept = calibration["exponent"]
            channel["calibrated"] = {
                **calibration,
                "data": np.power(10.0, slope * raw + intercept),
            }
            continue
        baseline = 0.0
        if "baseline_s" in calibration:
            first, last = calibration["baseline_s"]
            # MATLAB's samples 5001:7501 include both endpoints.
            before = raw[(time >= first - 1e-9) & (time <= last + 1e-9)]
            if before.size != 2501 or not np.isfinite(before).all():
                channel["quality"] = "calibration baseline unavailable"
                continue
            baseline = float(np.mean(before))
        channel["calibrated"] = {
            **calibration,
            "baseline_raw": baseline,
            "data": (raw - baseline) * calibration["gain"],
        }

    return {
        "channels": channels,
        "unavailable": unavailable,
        "provenance": {
            "shot": shot,
            "session": session["session"],
            "filedb_path": path.relative_to(filedb.root).as_posix(),
            "evidence": session["evidence"],
            "wiring_evidence": config["wiring_evidence"],
            "calibration_evidence": session.get("calibration_evidence", session["evidence"]),
            "time_reference": "vest_daq",
            "scope_alignment": session.get("scope_alignment_by_shot", {}).get(
                shot, session.get("scope_alignment")
            ),
        },
    }


def load_nbi_daq(shot: int, *, filedb_root=None) -> dict:
    """Read audited legacy NBI DAQ channels on the native VEST timebase.

    Each result carries its raw samples. A channel has a ``calibrated`` entry
    when its physical conversion is supported for the requested shot.
    """
    shot = int(shot)
    config = load_yaml(package_data_path("vest.yaml"))[0]["nbi"]["legacy_daq"]
    session = _legacy_daq_session(shot, config)
    if session is None:
        raise ValueError(f"Shot {shot} has no audited legacy NBI DAQ mapping")
    return _read_legacy_daq(shot, config, session, filedb_root)


def _source_position(source: dict) -> Optional[tuple[float, float]]:
    """Major radius [m] and toroidal angle [rad] of the beam source, or ``None``.

    Seen from the machine axis, the tangency point, the port crossing and the
    source all lie on one straight line at perpendicular distance ``R_t``.  The
    source is ``atan(d / R_t)`` away from the tangency point in toroidal angle
    and the (near-side) port crossing ``acos(R_t / R_port)``; the beam runs from
    the source through the port to the tangency point, so the source is upstream
    of the port by the difference -- at larger phi for a clockwise
    (``direction = -1``) beam.
    """
    needed = ("port", "port_radius", "tangency_radius_signed", "direction", "distance_to_tangency")
    if any(source.get(key) is None for key in needed):
        return None
    tangency = abs(float(source["tangency_radius_signed"]))
    port_radius = float(source["port_radius"])
    distance = float(source["distance_to_tangency"])
    direction = int(source["direction"])
    if direction not in (-1, 1) or not 0.0 < tangency <= port_radius or distance <= 0.0:
        return None
    upstream = math.atan2(distance, tangency) - math.acos(tangency / port_radius)
    phi = (port_phi(str(source["port"])) - direction * upstream) % (2.0 * math.pi)
    return math.hypot(distance, tangency), phi


def _unit_position(ods: ODS, name: str) -> int:
    """Index of the named unit in ``nbi.unit``, appending if it is new."""
    count = path_count(ods, "nbi.unit")
    for index in range(count):
        if ods.get(f"nbi.unit.{index}.name", None) == name:
            return index
    return count


def _seed_settings(shot: int, config: dict) -> dict[str, Any] | None:
    for source in config.get("seed", []):
        settings = source["shots"].get(shot)
        if settings is not None:
            return {
                "shot": shot,
                "source": {key: source[key] for key in ("workbook", "sha256", "sheet")},
                **settings,
                "scope_capture_status": "unverified",
                "scope_to_vest_alignment": "unverified",
                "scope_signal_calibration": "unverified",
            }
    return None


def seed_settings(shot: int) -> dict[str, Any] | None:
    """Return the reviewed Secondary Electron Emission Detector settings for a shot.

    The source identifies the original ShotLog revision and sheet. Each setting
    carries its worksheet cell. The scope wiring maps the instrument channel to
    the detector number. An absent setting is unknown for that shot. Bias is a
    logged setpoint in volts and does not convert raw detector voltage.
    """
    document = load_yaml(package_data_path("vest.yaml"))
    return _seed_settings(int(shot), (document.get(0) or {}).get("nbi", {}))


def nbi(ods: ODS, shot: int = 0, options: Optional[dict] = None) -> dict[str, Any]:
    """Populate VEST NBI geometry and the full-energy proxy for audited shots.

    Set ``options["filedb_root"]`` or ``VAFT_FILEDB_DIR`` to the FileDB root.
    The on-server default is ``/srv/vest.filedb``. Shot zero and shots outside
    the audited scope set use the NUBEAM geometry. For audited historical shots
    the report also provides legacy DAQ signals, calibration and provenance.
    Reviewed SEED settings are returned in the report and, when this mapper owns
    the code metadata, recorded in ``nbi.code.parameters``.

    The default ``options["time_reference"] = "nominal"`` aligns scope time
    using the logged campaign NBI T0. Use ``"archive"`` for trigger-relative
    time. The scope report exposes the native-rate channels, extraction
    power and provenance. The scope-to-DAQ hardware delay is unmeasured.
    """
    document = load_yaml(package_data_path("vest.yaml"))
    config = (document.get(0) or {}).get("nbi")
    if not config:
        raise ValueError(
            f"no static NBI configuration for shot {shot} in vest.yaml; the "
            "VEST beam is described under the shot-0 defaults"
        )

    options = options or {}
    if options.get("time_reference", "nominal") not in ("nominal", "archive"):
        raise ValueError("NBI time_reference must be 'nominal' or 'archive'")
    archive = config.get("scope_archive", {})
    source = archive.get("shots", {}).get(int(shot))
    scope = _read_scope(int(shot), source, options) if source is not None else None
    legacy = config.get("legacy_daq")
    session = _legacy_daq_session(int(shot), legacy) if legacy else None
    legacy_report = {}
    if session is not None:
        try:
            legacy_report["legacy_daq"] = _read_legacy_daq(
                int(shot), legacy, session, options.get("filedb_root")
            )
        except FileNotFoundError:
            legacy_report["legacy_daq_status"] = "archive_unavailable"

    absent: list[str] = []
    written: list[str] = []

    for entry in config.get("unit", []):
        index = _unit_position(ods, entry["name"])
        base = f"nbi.unit.{index}"
        ods[f"{base}.name"] = entry["name"]
        ods[f"{base}.identifier"] = entry["name"]

        species = entry.get("species") or {}
        if species:
            ods[f"{base}.species.label"] = str(species.get("label", ""))
            if "a" in species:
                ods[f"{base}.species.a"] = float(species["a"])
            if "z_n" in species:
                ods[f"{base}.species.z_n"] = float(species["z_n"])
            written.append("species")

        source = entry.get("source") or {}
        grid = entry.get("grid") or {}
        group = f"{base}.beamlets_group.0"

        signed = source.get("tangency_radius_signed")
        if signed is not None:
            # A magnitude, per the schema; the sense goes in `direction`.
            ods[f"{group}.tangency_radius"] = abs(float(signed))
            written.append("tangency_radius")
        if source.get("direction") is not None:
            ods[f"{group}.direction"] = int(source["direction"])
            written.append("direction")
        if source.get("elevation") is not None:
            ods[f"{group}.position.z"] = float(source["elevation"])
            written.append("position.z")
        # IMAS `position` is the centre of the beamlet group -- the SOURCE --
        # while the port is where the beam line crosses the vessel, some 11 deg
        # of toroidal angle further along.  The source is placed from the
        # geometry the yaml states: it lies `distance_to_tangency` back from the
        # tangency point, and the port fixes where that line sits in phi.
        placed = _source_position(source)
        if placed is not None:
            ods[f"{group}.position.r"], ods[f"{group}.position.phi"] = placed
            written.extend(["position.r", "position.phi"])
        elif source.get("port") is not None:
            absent.append(
                "position.r and position.phi (the port angle is where the beam "
                "crosses the vessel, not the source; placing the source needs "
                "tangency_radius_signed, direction, distance_to_tangency and "
                "port_radius)"
            )

        if grid.get("half_width") is not None:
            # Full width of the enclosing rectangle, not the half-width stored.
            ods[f"{group}.width_horizontal"] = 2.0 * float(grid["half_width"])
            written.append("width_horizontal")
        if grid.get("half_height") is not None:
            ods[f"{group}.width_vertical"] = 2.0 * float(grid["half_height"])
            written.append("width_vertical")

        # One Gaussian component carrying both axes, not one component per
        # axis. IMAS describes divergence as a superposition of Gaussians, each
        # with its own horizontal *and* vertical divergence and a share of the
        # particles -- and notes that a positive-ion NBI is well described by a
        # single Gaussian. Splitting the axes across two components would claim
        # two populations each holding all the particles.
        horizontal = grid.get("horizontal_divergence")
        vertical = grid.get("vertical_divergence")
        if horizontal is not None or vertical is not None:
            if horizontal is not None:
                ods[f"{group}.divergence_component.0.horizontal"] = math.radians(
                    float(horizontal)
                )
            if vertical is not None:
                ods[f"{group}.divergence_component.0.vertical"] = math.radians(
                    float(vertical)
                )
            ods[f"{group}.divergence_component.0.particles_fraction"] = 1.0
            written.append("divergence_component")

        for key in ("horizontal_focal_length", "vertical_focal_length"):
            value = grid.get(key)
            if value is not None and float(value) >= _UNFOCUSED_M:
                absent.append(f"focus.{key} (NUBEAM says unfocused: {value:g} m)")

        aperture = entry.get("aperture") or {}
        if aperture.get("half_width") is not None:
            ods[f"{base}.aperture.0.geometry_type"] = 3  # rectangle
            ods[f"{base}.aperture.0.x1_width"] = 2.0 * float(aperture["half_width"])
            ods[f"{base}.aperture.0.x2_width"] = 2.0 * float(aperture["half_height"])
            written.append("aperture")

    _write_provenance(ods, config)
    report = {"written": written, "absent": absent, **legacy_report}
    seed = _seed_settings(int(shot), config)
    if seed is not None:
        report["seed"] = seed
    if scope is None:
        if ods.get("nbi.code.name", None) == _SCOPE_MAPPER:
            previous = json.loads(ods["nbi.code.parameters"])
            del ods[previous["energy_path"]]
            del ods["nbi.code.parameters"]
            del ods["nbi.code.name"]
        code_name = ods.get("nbi.code.name", None)
        if code_name in (None, _LEGACY_DAQ_MAPPER, _SEED_SETTINGS_MAPPER):
            if session is not None or seed is not None:
                ods["nbi.code.name"] = (
                    _LEGACY_DAQ_MAPPER if session is not None else _SEED_SETTINGS_MAPPER
                )
                parameters = {"shot": int(shot)}
                if seed is not None:
                    parameters["seed"] = seed
                ods["nbi.code.parameters"] = json.dumps(parameters)
            elif code_name is not None:
                del ods["nbi.code.parameters"]
                del ods["nbi.code.name"]
        absent.append("energy and power_launched (per-case modelling inputs outside the scope mapping)")
        if source is not None:
            report["scope_status"] = "archive_unavailable"
        return report

    unit = _unit_position(ods, archive["unit"])
    energy_path = f"nbi.unit.{unit}.energy"
    selected = scope["energy_samples"]
    # Singly charged hydrogen ions have full energy in eV equal to the
    # acceleration potential in V, subject to this extraction-side estimate.
    ods[f"{energy_path}.time"] = scope["time_s"][selected]
    ods[f"{energy_path}.data"] = scope["extraction_voltage_V"][selected]
    ods["nbi.ids_properties.homogeneous_time"] = 0
    ods["nbi.ids_properties.comment"] += _SCOPE_COMMENT
    ods["nbi.code.name"] = _SCOPE_MAPPER
    scope["provenance"]["energy_path"] = energy_path
    if seed is not None:
        scope["provenance"]["seed"] = seed
    ods["nbi.code.parameters"] = json.dumps(scope["provenance"], sort_keys=True)
    written.append("energy")
    absent.append("power_launched and neutral beam fractions (neutralization and transport unverified)")
    report["scope"] = scope
    return report


def nbi_run_conditions(ods: ODS, result: Any, *, unit: int = 0) -> dict[str, Any]:
    """Write the beam conditions a NUBEAM case actually ran with.

    Separate from :func:`nbi` on purpose. These are modelling inputs chosen for
    one case, not machine description, and a modelled NUBEAM input is not
    equivalent to a measured machine parameter.
    """
    native = getattr(result, "outputs_native", None) or result
    conditions = getattr(native, "beam_conditions", None) or {}
    if not conditions:
        raise ValueError(
            "this NUBEAM result carries no beam conditions; they are read from "
            "the Plasma State, which the run directory no longer holds"
        )

    base = f"nbi.unit.{unit}"
    written = []
    if "energy_keV" in conditions:
        if ods.get("nbi.code.name", None) == _SCOPE_MAPPER:
            provenance = json.loads(ods["nbi.code.parameters"])
            if provenance["energy_path"] == f"{base}.energy":
                del ods["nbi.code.parameters"]
                del ods["nbi.code.name"]
                comment = ods["nbi.ids_properties.comment"]
                ods["nbi.ids_properties.comment"] = comment.removesuffix(_SCOPE_COMMENT)
        # IMAS wants eV; NUBEAM's Plasma State states keV.
        ods[f"{base}.energy.data"] = [float(conditions["energy_keV"]) * 1.0e3]
        ods[f"{base}.energy.time"] = [float(conditions.get("time", 0.0))]
        written.append("energy")
    if "power_W" in conditions:
        ods[f"{base}.power_launched.data"] = [float(conditions["power_W"])]
        ods[f"{base}.power_launched.time"] = [float(conditions.get("time", 0.0))]
        written.append("power_launched")
    fractions = conditions.get("power_fractions")
    if fractions:
        ods[f"{base}.beam_power_fraction.data"] = [[float(f)] for f in fractions]
        ods[f"{base}.beam_power_fraction.time"] = [float(conditions.get("time", 0.0))]
        written.append("beam_power_fraction")
    return {"written": written}


def _write_provenance(ods: ODS, config: dict) -> None:
    ods["nbi.ids_properties.homogeneous_time"] = 1
    ods["nbi.ids_properties.comment"] = (
        "VEST NBI geometry derived from the NUBEAM machine description "
        f"{config.get('provenance', 'mdescr')}. Not as-built; pending "
        "reconciliation against the NBI hardware package (issue #265)."
    )
