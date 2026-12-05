"""Canonical spectrometer_uv builders integrated under machine_mapping."""

from __future__ import annotations

import json

import numpy as np

from vaft.database import raw as raw_db
from vaft.process.signal_processing import resample_to_time

from .machine_history import fast_trigger_offset_s
from .registry import port_phi
from .utils import resolve_vest_diagnostic, set_path

DEFAULT_DT = 4e-5

#: The port the filterscope collects through: ``6MR``, the Entrance.
#:
#: Two independent sources agree.  The port-status document lists 6MR as
#: "Entrance" and puts the fast camera, the H-alpha / O I filterscope and the
#: hard X-ray detector there together -- and "H-alpha / O I" is exactly
#: channels 0 and 1 below.  The VEST operators state the same thing: the
#: filterscope's toroidal position is the fast camera's.
#:
#: So this is the same port :data:`vaft.machine_mapping.camera_visible.CAMERA_PORT`
#: names, and unlike the provisional SXR, CES and camera-frame placements it is
#: documented rather than inferred.  The clock-to-phi conversion is the one in
#: :mod:`vaft.machine_mapping.conventions`.
FILTERSCOPE_PORT = "6MR"

CHANNEL_NAMES: dict[int, str] = {
    0: "H alpha Filterscope",
    1: "O-I Filterscope",
    2: "Versatile Filterscope",
}

#: Native digitizer rate per channel: channels 0 and 1 are on the slow DAQ,
#: the versatile filterscope (channel 2) on the fast DAQ.  Every policy grid
#: is 25 kHz, so channel 2 is resampled (see :func:`vfit_filterscope`).
CHANNEL_CADENCE_HZ: dict[int, float] = {
    0: 25e3,
    1: 25e3,
    2: 250e3,
}

#: Where a channel's digitizer rails, in stored units, for the channels whose
#: rail is documented: the versatile filterscope clips at 5.0 (41524).  A
#: channel absent here has no known rail and is not judged against one.
CHANNEL_RAIL_LEVEL: dict[int, float] = {
    2: 5.0,
}

#: ``(raw_field, channel, line, label, wavelength_m)``.
#:
#: ``label`` follows the syntax the IMAS Data Dictionary prescribes for
#: ``processed_line.label`` -- element with ionization state, then the
#: wavelength in Angstrom (``OI_7770``, ``CIII_1909``) -- because that string
#: is the only place the Data Dictionary lets a species be recorded: there is
#: no element, ion or transition field under ``processed_line``.  The hydrogen
#: entries name a Balmer series member instead of an ionization state, which
#: the Data Dictionary does not cover but spectroscopy does.
#: :mod:`vaft.data.spectroscopy` parses both forms, so a label written here is what
#: ``emission=`` resolves against.
SIGNALS: list[tuple[int, int, int, str, float]] = [
    (101, 0, 0, "H-alpha_6563", 656.3e-9),
    (214, 1, 0, "OI_7770", 777.0e-9),
    (144, 2, 0, "H-alpha_6563", 656.3e-9),
    (141, 2, 1, "H-beta_4861", 486.1e-9),
    (138, 2, 2, "H-gamma_4340", 434.0e-9),
    (142, 2, 3, "CII_4267", 426.7e-9),
    (140, 2, 4, "CIII_1909", 190.9e-9),
    (139, 2, 5, "OII_3726", 372.6e-9),
    (143, 2, 6, "OV_629", 62.9e-9),
]


def resolve_filterscope_geometry(shot: int, *, info_file: str | None = None) -> dict:
    """Resolve schematic optical paths, documented shot assignments, and LOS settings.

    Path coordinates are (R, Z) in metres with a separately derived IMAS port
    phi in radians when the port is identified. Estimated paths carry their
    assumed ports separately. ShotLog adjustments retain the recorded units
    alongside display estimates and do not identify a moved head. Survey
    fields of view are registered in R-Z only, with source shot and slide.
    """
    config = resolve_vest_diagnostic(shot, "filterscope_geometry", info_file=info_file)
    paths = {}
    survey_fields_of_view = {}
    for key, path in config["paths"].items():
        coordinates = np.asarray(path["rz_m"], dtype=float)
        if (coordinates.shape != (2, 2) or not np.isfinite(coordinates).all()
                or np.any(coordinates[:, 0] < 0) or np.array_equal(*coordinates)):
            raise ValueError(f"Invalid Filterscope reference coordinates for {key}")
        port = path.get("port")
        paths[key] = {
            **path,
            "phi_rad": port_phi(port, info_file) if port else None,
            "candidate_phi_rad": {candidate: port_phi(candidate, info_file)
                                  for candidate in path.get("candidate_ports", ())},
            "sources": {source: config["sources"][source] for source in path["source_keys"]},
        }
        if "fov_rz" in path:
            fov = path["fov_rz"]
            survey = config["survey_fov"]
            transform = survey["pixel_transform"]
            x, y = np.asarray(fov["polygon_pixels"], dtype=float).T
            digitized = np.column_stack((
                (x - transform["r0_px"]) / transform["r_pixels_per_m"],
                (transform["z0_px"] - y) / transform["z_pixels_per_m"],
            ))
            if not np.array_equal(np.round(digitized, 3), fov["polygon_m"]):
                raise ValueError(f"Filterscope FOV coordinates disagree with slide pixels for {key}")
            if key not in config["observations"].get(fov["shot"], ()):
                raise ValueError(f"Filterscope FOV source shot does not use path {key}")
            estimate = survey["toroidal_estimate"]
            survey_fields_of_view[key] = {
                **fov,
                "value_kind": "schematic R–Z field of view digitized from slide shading",
                "sources": {survey["source_key"]: config["sources"][survey["source_key"]]},
                "pixel_transform": transform,
                "toroidal_estimate": {
                    **estimate,
                    "half_angle_rad": float(np.deg2rad(estimate["half_angle_deg"])),
                },
            }
    observed = config["observations"].get(shot, ())
    for key in observed:
        if key not in paths:
            raise ValueError(f"Unknown Filterscope path {key!r} for shot {shot}")
    observation_sources = {
        source: config["sources"][source]
        for source in config.get("observation_sources", {}).get(shot, ())
    }
    adjustment = config["adjustments"].get(shot)
    estimates = {}
    model = config["estimate_models"].get(shot)
    if model is not None and model["use_candidate_ports"]:
        path = paths[model["path"]]
        for candidate, phi in path["candidate_phi_rad"].items():
            estimates[f"{model['path']}_{candidate}"] = {
                "label": f"HR4000 #{shot} bottom via {candidate}",
                "assumed_port": candidate, "phi_rad": phi, "rz_m": path["rz_m"],
                "value_kind": "port-hypothesis estimate",
                "basis": path["basis"],
                "sources": {**path["sources"], **observation_sources},
            }
    if adjustment is not None:
        adjustment = {**adjustment, "source": config["sources"]["los_scan"]}
        model = config["estimate_models"]["october_2025"]
        path = paths[model["path"]]
        (r_start, z_start), (r_end, z_end) = path["rz_m"]
        value_kind = "nominal reference for unquantified setting"
        if "angle_deg" in adjustment:
            angle = np.deg2rad(adjustment["angle_deg"])
            z_end = float(z_start + (r_start - r_end) * np.tan(angle))
            value_kind = "estimated LOS using reported angle"
        elif "reported_z_m" in adjustment:
            z_end = float(adjustment["reported_z_m"])
            value_kind = "estimated LOS using reported height"
        estimates["october_2025"] = {
            "label": f"Filterscope #{shot} 6MR",
            "assumed_port": path["port"], "phi_rad": path["phi_rad"],
            "rz_m": [[r_start, z_start], [r_end, z_end]],
            "value_kind": value_kind, "basis": model["basis"],
            "sources": {**path["sources"], "los_scan": adjustment["source"]},
        }
    return {
        "paths": paths,
        "observed_path_keys": tuple(observed),
        "observation_sources": observation_sources,
        "adjustment": adjustment,
        "estimated_paths": estimates,
        "survey_fields_of_view": survey_fields_of_view,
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


def _build_time_axis(t_start: float, t_end: float, dt: float) -> np.ndarray:
    start = max(t_start, 0.0)
    end = min(t_end, 1.0)
    step = dt if dt > 0 else DEFAULT_DT
    if end <= start:
        return np.array([start], dtype=float)
    return np.arange(start, end, step)


def legacy_time_shift_s(shot: int) -> float:
    """The offset the mapper adds to a filterscope record's own time axis.

    A fast-DAQ record starts at zero on its own clock and the mapper adds
    this to place it on the discharge clock.  The mapper applies it to any
    record whose axis ends before 0.1 s -- in practice the fast channel; a
    slow-DAQ record spans the full second -- so this is the value a shifted
    record received, not proof that a given record was shifted.

    It is the fast-DAQ trigger offset the raw loader also applies, vest.yaml's
    ``machine_history.daq.fast_trigger_offset`` (issue #2267).
    """
    return fast_trigger_offset_s(shot)


def vfit_filterscope(
    ods: object,
    shot: int,
    t_start: float,
    t_end: float,
    dt: float,
    *,
    raw_source: raw_db.RawSource | None = None,
    target_time: np.ndarray | None = None,
) -> None:
    geometry = resolve_filterscope_geometry(shot)
    reference = geometry["paths"]["midplane"]
    adjustment = geometry["adjustment"]
    comment = "VEST filterscope data"
    if adjustment is not None:
        comment += "; ShotLog LOS setting (moved head unspecified): " + json.dumps(
            adjustment, ensure_ascii=False, sort_keys=True,
        )
        estimate = geometry["estimated_paths"]["october_2025"]
        comment += "; display estimate: " + json.dumps(
            {key: value for key, value in estimate.items() if key != "sources"}, sort_keys=True,
        )
    set_path(ods, "spectrometer_uv.ids_properties.comment", comment)
    set_path(ods, "spectrometer_uv.ids_properties.homogeneous_time", 1)

    for channel, name in CHANNEL_NAMES.items():
        set_path(ods, f"spectrometer_uv.channel.{channel}.name", name)
        # Only the toroidal coordinate. The sightline's R and Z are a fan from
        # the collection optics into the plasma that no source here quantifies,
        # and the Data Dictionary gives spectrometer_uv no scalar toroidal
        # angle, so line_of_sight.first_point.phi is where the one thing we do
        # know belongs. Writing an invented R and Z beside it to look complete
        # would present a guess as geometry.
        if channel in reference["routine_channels"]:
            set_path(ods, f"spectrometer_uv.channel.{channel}.line_of_sight.first_point.phi", reference["phi_rad"])

    for _, channel, line, label, wavelength in SIGNALS:
        set_path(ods, f"spectrometer_uv.channel.{channel}.processed_line.{line}.label", label)
        set_path(
            ods,
            f"spectrometer_uv.channel.{channel}.processed_line.{line}.wavelength_central",
            wavelength,
        )

    time = (
        np.asarray(target_time, dtype=float)
        if target_time is not None
        else _build_time_axis(t_start, t_end, dt)
    )
    shift = legacy_time_shift_s(shot)

    loaded_signals = {
        field: raw_db.require_signal(
            _safe_vest_load(shot, field, raw_source),
            shot=shot,
            field=field,
            signal_name=label,
        )
        for field, _, _, label, _ in SIGNALS
    }

    for field, channel, line, _, _ in SIGNALS:
        intensity_key = f"spectrometer_uv.channel.{channel}.processed_line.{line}.intensity.data"
        source_time, source_data = loaded_signals[field]

        if source_time[-1] < 0.1:
            source_time = source_time + shift
        # The versatile filterscope (channel 2) is on the fast DAQ at 250 kHz
        # while every policy grid is 25 kHz, so this is a 10x decimation and a
        # bare np.interp would fold the filterscope's broadband noise into the
        # stored band.  resample_to_time low-passes first where the rate really
        # drops and is bit-for-bit np.interp for the slow-DAQ channels.
        set_path(ods, intensity_key, -resample_to_time(source_time, source_data, time))

    set_path(ods, "spectrometer_uv.time", time)


def spectrometer_uv(
    ods: object,
    shot: int,
    t_start: float,
    t_end: float,
    dt: float,
    *,
    raw_source: raw_db.RawSource | None = None,
    target_time: np.ndarray | None = None,
) -> None:
    """Canonical machine_mapping entry point for the spectrometer_uv IDS."""
    vfit_filterscope(
        ods, shot, t_start, t_end, dt, raw_source=raw_source, target_time=target_time
    )


def filterscope_from_raw_database(
    ods: object,
    shot: int,
    tstart: float,
    tend: float,
    dt: float,
    options: dict | None = None,
) -> None:
    raw_source = options.get("raw_source") if options else None
    spectrometer_uv(ods, shot, tstart, tend, dt, raw_source=raw_source)


__all__ = [
    "CHANNEL_CADENCE_HZ",
    "SIGNALS",
    "filterscope_from_raw_database",
    "legacy_time_shift_s",
    "resolve_filterscope_geometry",
    "spectrometer_uv",
    "vfit_filterscope",
]
