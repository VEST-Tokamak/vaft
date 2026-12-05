"""Regenerate the small, explicitly cross-shot VEST diagnostic fixture.

Run from a repository checkout. Source artifacts are intentionally not needed by
users of the generated fixture (and several are excluded from distributions).
"""

from __future__ import annotations

import copy
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from omas import ODS

from vaft.machine_mapping.camera_visible import CAMERA_PORT, calibrated_optical_axis
from vaft.machine_mapping.coils_non_axisymmetric import coils_non_axisymmetric
from vaft.machine_mapping.ec_launchers import resolve_ec_launcher_geometry
from vaft.machine_mapping.interferometer import interferometer
from vaft.machine_mapping.langmuir_probes import ASSEMBLIES
from vaft.machine_mapping.nbi import nbi
from vaft.machine_mapping.registry import port_phi
from vaft.machine_mapping.thomson_scattering import (
    LASER_DUMP_PORT, LASER_ENTRY_PORT, PORT_MAJOR_RADIUS_M,
    calibrated_polychromator_phi,
)


ROOT = Path(__file__).resolve().parents[2] / "vaft/data"
OUTPUT = ROOT / "unified/vest_diagnostics"
NOTICE = "Cross-shot composite fixture — not a physical VEST discharge"


def _file(name: str) -> Path:
    """``vaft/data``-relative file; registered sample files resolve via the cache.

    ``samples/<shot>/...`` files are released reference files (#2328): the
    checkout copy when present, else the verified cache or the published
    Release (``vaft data fetch``; #2331).
    """
    parts = PurePosixPath(name).parts
    if len(parts) > 2 and parts[0] == "samples" and parts[1].isdigit():
        from vaft.data import sample_file

        return sample_file(int(parts[1]), "/".join(parts[2:]))
    return ROOT / name


def _read(name: str) -> dict:
    with gzip.open(_file(name), "rt", encoding="utf-8") as handle:
        return json.load(handle)


def _hash(name: str) -> str:
    digest = hashlib.sha256()
    with _file(name).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _slice_signal(signal: dict, indices: list[int]) -> None:
    for key in ("time", "data"):
        if key not in signal:
            continue
        values = signal[key]
        if isinstance(values, list) and len(values) == 1 and isinstance(values[0], list):
            signal[key] = [[values[0][index] for index in indices]]
        else:
            signal[key] = [values[index] for index in indices]


def _indices(time: list[float], start: float, end: float, maximum: int) -> list[int]:
    candidates = [index for index, value in enumerate(time) if start <= value <= end]
    if not candidates:
        raise ValueError(f"source has no samples in [{start}, {end}] s")
    stride = max(1, (len(candidates) + maximum - 1) // maximum)
    return candidates[::stride]


def _source(shot: int, artifact: str, ids: list[str], time: str, processing: str,
            nature: str, geometry: str) -> dict:
    return {
        "source_shot": shot,
        "source_artifact": artifact,
        "source_sha256": _hash(artifact),
        "ids": ids,
        "source_time": time,
        "processing": processing,
        "value_kind": nature,
        "geometry_compatibility": geometry,
    }


def _geometry_records() -> list[dict]:
    """Small derived geometry with exact source coordinates and derivations."""
    records = []
    records.append({
        "family": "thomson_scattering", "semantic": "trajectory",
        "label": "Thomson laser 8MM10 to 1MM10 (derived port chord)",
        "r_m": [PORT_MAJOR_RADIUS_M] * 2, "z_m": [0.0, 0.0],
        "phi_rad": [port_phi(LASER_ENTRY_PORT), port_phi(LASER_DUMP_PORT)],
        "source_keys": ["thomson_scattering"],
        "value_kind": "derived geometry; not surveyed as-built trajectory",
        "derivation": "thomson_scattering.py entry/dump ports, vest port map, 0.803 m port-flange radius; midplane path",
    })
    center, direction = calibrated_optical_axis(39915)
    x, y, z = center
    records.append({
        "family": "camera_visible", "semantic": "directed_axis",
        "label": f"FAST camera {CAMERA_PORT} principal optical axis (#39915)",
        "r_m": [float(np.hypot(x, y))], "z_m": [float(z)],
        "phi_rad": [float(np.arctan2(y, x) % (2 * np.pi))],
        "direction_xyz": direction.tolist(), "source_keys": ["fast_camera_pose"],
        "value_kind": "calibration-derived effective pinhole and principal ray",
        "derivation": "Inverse OpenCV extrinsic and +Z camera direction. Legacy poses are rotated from 6MR at 270 deg to IMAS 180 deg. Display length is configurable.",
    })
    ec = resolve_ec_launcher_geometry(39915)
    if ec is None:
        raise ValueError("reference shot 39915 has no EC geometry revision")
    phi = float(ec["phi"])
    k_r, k_phi, k_z = ec["direction"]
    ec_direction = [float(k_r * np.cos(phi) - k_phi * np.sin(phi)),
                    float(k_r * np.sin(phi) + k_phi * np.cos(phi)), float(k_z)]
    records.append({
        "family": "ec_launchers", "semantic": "point", "label": "EC 6 kW launch position (provisional CAD)",
        "r_m": [ec["r"]], "z_m": [ec["z"]], "phi_rad": [phi],
        "source_keys": ["ec_launcher_geometry"], "value_kind": "provisional CAD-derived geometry",
        "derivation": f"resolve_ec_launcher_geometry(39915), port={ec['port']}, status={ec['status']}, revision={ec['revision']}; no power implication",
    })
    records.append({
        "family": "ec_launchers", "semantic": "directed_axis", "label": "EC launch axis (provisional; displayed extent only)",
        "r_m": [ec["r"]], "z_m": [ec["z"]], "phi_rad": [phi],
        "direction_xyz": ec_direction, "source_keys": ["ec_launcher_geometry"],
        "value_kind": "provisional CAD-derived launch direction; not wave propagation/absorption",
        "derivation": "resolve_ec_launcher_geometry(39915) stored R/phi/Z direction rotated to machine XYZ at stored launch phi",
    })

    mapped = ODS(consistency_check=False)
    nbi(mapped)
    group = "nbi.unit.0.beamlets_group.0"
    r = float(mapped[f"{group}.position.r"])
    phi = float(mapped[f"{group}.position.phi"])
    z = float(mapped[f"{group}.position.z"])
    tangent = float(mapped[f"{group}.tangency_radius"])
    sense = int(mapped[f"{group}.direction"])
    model_text = (ROOT / "nubeam/vest_case/mdescr_VEST_190307.dat").read_text()
    model = {}
    for key in ("Zbsc", "Zbap", "Lbsctan", "Lbscap"):
        match = re.search(rf"^\s*{key}\(1\)\s*=\s*([-+\d.]+)", model_text, re.M)
        if match is None:
            raise ValueError(f"NUBEAM beam B_001 has no {key} in mdescr_VEST_190307.dat")
        model[key] = float(match[1])
    distance = model["Lbsctan"]
    aperture_distance = model["Lbscap"]
    if (model["Zbsc"] != z or model["Zbap"] != z
            or not 0.0 < aperture_distance < distance
            or not np.isclose(np.hypot(distance, tangent), r, rtol=0, atol=1e-10)):
        raise ValueError("NUBEAM beam geometry disagrees with the mapped horizontal source")
    foot_phi = phi + sense * float(np.arctan2(distance, tangent))
    source_xy = r * np.array([np.cos(phi), np.sin(phi)])
    foot_xy = tangent * np.array([np.cos(foot_phi), np.sin(foot_phi)])
    aperture_xy = source_xy + (aperture_distance / distance) * (foot_xy - source_xy)
    beam_xy = np.stack((source_xy, aperture_xy, foot_xy))
    records.append({
        "family": "nbi", "semantic": "point", "label": "NBI B_001 source (NUBEAM model)",
        "r_m": [r], "z_m": [z], "phi_rad": [phi], "source_keys": ["nbi_model"],
        "value_kind": "NUBEAM model-derived geometry, not as-built",
        "derivation": "nbi mapper source position from vest.yaml/mdescr model",
    })
    records.append({
        "family": "nbi", "semantic": "trajectory", "label": "NBI B_001 beam axis (source to tangency)",
        "r_m": np.hypot(beam_xy[:, 0], beam_xy[:, 1]).tolist(),
        "z_m": [z, model["Zbap"], z],
        "phi_rad": np.mod(np.arctan2(beam_xy[:, 1], beam_xy[:, 0]), 2 * np.pi).tolist(),
        "source_keys": ["nbi_model"], "value_kind": "NUBEAM model-derived centreline, not as-built",
        "derivation": "NUBEAM source, aperture and tangency; Lbscap and Lbsctan from mdescr_VEST_190307.dat; clockwise in the IMAS frame.",
    })
    return records


def _apply_documented_toroidal_positions(fixture: dict) -> None:
    """Restore channel coordinates without projecting uncalibrated positions."""
    for index, channel in enumerate(fixture["thomson_scattering"]["channel"]):
        position = channel["position"]
        if (channel["name"] == f"Polychrometer {index + 1}"
                and np.isclose(position["z"], 0.0, rtol=0, atol=1e-12)):
            phi = calibrated_polychromator_phi(index, position["r"])
            if phi is not None:
                position.setdefault("phi", phi)

    assemblies = {assembly["name"]: assembly for assembly in ASSEMBLIES}
    for probe in fixture["langmuir_probes"]["embedded"]:
        position = probe["position"]
        assembly = assemblies.get(probe["name"])
        if assembly is not None and np.isclose(position["z"], assembly["z"], rtol=0, atol=1e-12):
            position.setdefault("phi", port_phi(assembly["port"]))


def main() -> None:
    machine = _read("samples/39915/omas.json.gz")
    kinetic = _read("samples/48224/omas.json.gz")
    langmuir = _read("legacy/langmuir_probes_42699.json.gz")
    sxr = _read("samples/45531/omas.json.gz")

    # Keep only the anchored machine outlines and sensor locations. No 39915
    # equilibrium is mixed with the internally consistent 48224 kinetic subset.
    fixture = {key: copy.deepcopy(machine[key]) for key in ("wall", "pf_active", "pf_passive")}
    fixture["magnetics"] = {
        "ids_properties": copy.deepcopy(machine["magnetics"]["ids_properties"]),
        "b_field_pol_probe": [
            {key: copy.deepcopy(value) for key, value in channel.items()
             if key in ("name", "identifier", "position", "poloidal_angle", "length", "type")}
            for channel in machine["magnetics"]["b_field_pol_probe"]
        ],
        "flux_loop": [
            {key: copy.deepcopy(value) for key, value in channel.items()
             if key in ("name", "identifier", "position")}
            for channel in machine["magnetics"]["flux_loop"]
        ],
    }
    for family in ("thomson_scattering", "charge_exchange", "core_profiles", "equilibrium"):
        fixture[family] = copy.deepcopy(kinetic[family])

    probes = copy.deepcopy(langmuir["langmuir_probes"])
    for probe in probes["embedded"]:
        indices = _indices(probe["time"], 0.35, 0.46, 160)
        probe["time"] = [probe["time"][index] for index in indices]
        for signal in ("n_e", "t_e"):
            _slice_signal(probe[signal], indices)
            if "validity_timed" in probe[signal]:
                probe[signal]["validity_timed"] = [
                    probe[signal]["validity_timed"][index] for index in indices
                ]
    fixture["langmuir_probes"] = probes

    channels = copy.deepcopy(sxr["soft_x_rays"]["channel"][:2])
    for channel in channels:
        indices = _indices(channel["brightness"]["time"], 0.299, 0.303, 192)
        _slice_signal(channel["brightness"], indices)
        if "validity_timed" in channel:
            _slice_signal(channel["validity_timed"], indices)
    fixture["soft_x_rays"] = {
        "ids_properties": copy.deepcopy(sxr["soft_x_rays"]["ids_properties"]),
        "channel": channels,
    }

    mapped = ODS(consistency_check=False)
    interferometer(
        mapped, 47230,
        mat_file_94ghz=ROOT / "legacy/47230_056789_LID_1_100.mat",
        mat_file_282ghz=ROOT / "legacy/47230_ALL_LID_1_100.mat",
    )
    with TemporaryDirectory() as temporary:
        artifact = Path(temporary) / "mapped.json"
        mapped.save(str(artifact))
        interferometer_data = json.loads(artifact.read_text(encoding="utf-8"))["interferometer"]
    interferometer_data["channel"] = [
        interferometer_data["channel"][index] for index in (0, 5)
    ]
    for channel in interferometer_data["channel"]:
        signal = channel["n_e_line"]
        indices = _indices(signal["time"], 0.299, 0.303, 192)
        _slice_signal(signal, indices)
    fixture["interferometer"] = interferometer_data

    # One exact mapped filament, with every stored element endpoint retained.
    coils_non_axisymmetric(mapped, options={"coil_sets": ["MID"]})
    with TemporaryDirectory() as temporary:
        artifact = Path(temporary) / "coils.json"
        mapped.save(str(artifact))
        mapped_coils = json.loads(artifact.read_text(encoding="utf-8"))["coils_non_axisymmetric"]
    mapped_coils["coil"] = mapped_coils["coil"][:1]
    fixture["coils_non_axisymmetric"] = mapped_coils

    fixture["dataset_description"] = {
        "data_entry": {"machine": "VEST", "pulse_type": "cross-shot diagnostic fixture", "user": "vaft"},
        "ids_properties": {"comment": NOTICE + "; geometry reference: shot 39915", "homogeneous_time": 0},
    }

    _apply_documented_toroidal_positions(fixture)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    artifact = OUTPUT / "omas.json.gz"
    encoded = json.dumps(fixture, separators=(",", ":"), allow_nan=True).encode("utf-8")
    with artifact.open("wb") as stream:
        with gzip.GzipFile(filename="", mode="wb", fileobj=stream, compresslevel=9, mtime=0) as handle:
            handle.write(encoded)

    manifest = {
        "schema_version": 1,
        "kind": "cross-shot-diagnostic-fixture",
        "machine": "VEST",
        "physical_discharge": False,
        "notice": NOTICE,
        "geometry_reference": {
            "source_shot": 39915, "pf_geometry_version": "1906", "wall_geometry_version": "1512",
            "meaning": "Other-shot diagnostic geometry is shown against this reference machine; operation was not simultaneous.",
        },
        "artifact": {"path": "omas.json.gz", "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
                     "size": artifact.stat().st_size},
        "sources": {
            "machine_geometry": _source(39915, "samples/39915/omas.json.gz", ["wall", "pf_active", "pf_passive"], "static geometry", "copied, geometry only", "mapped", "reference"),
            "magnetics": _source(39915, "samples/39915/omas.json.gz", ["magnetics"], "static sensor positions only", "geometry selection", "mapped", "reference"),
            "thomson_scattering": _source(48224, "samples/48224/omas.json.gz", ["thomson_scattering"], "native 0.298–0.307 s", "copied from the 48224 kinetic subset without refitting", "measured local n_e and T_e", "48224 positions projected on 39915 geometry reference"),
            "charge_exchange": _source(48224, "samples/48224/omas.json.gz", ["charge_exchange"], "native 0.297–0.301 s", "copied from the 48224 kinetic subset without refitting", "measured local impurity-ion T_i and V_phi", "48224 positions projected on 39915 geometry reference"),
            "core_profiles": _source(48224, "samples/48224/omas.json.gz", ["core_profiles"], "profile slice at 0.300 s", "copied together with its 48224 measurements and equilibrium", "fitted n_e, T_e, T_i and V_phi", "48224 PF era 2507; not a 39915 machine profile"),
            "equilibrium": _source(48224, "samples/48224/omas.json.gz", ["equilibrium"], "reconstruction slice at 0.300 s", "copied together with the 48224 kinetic subset", "reconstructed equilibrium", "48224 PF era 2507; never overlay as the 39915 equilibrium"),
            "interferometer_94ghz": _source(47230, "legacy/47230_056789_LID_1_100.mat", ["interferometer"], "native samples within 0.299–0.303 s", "vaft.machine_mapping.interferometer; one horizontal chord; sparse sample selection", "measured line-integrated density", "geometry projected on reference; no local density inference"),
            "interferometer_282ghz": _source(47230, "legacy/47230_ALL_LID_1_100.mat", ["interferometer"], "native samples within 0.299–0.303 s", "vaft.machine_mapping.interferometer; one vertical chord; sparse sample selection", "measured line-integrated density", "geometry projected on reference"),
            "langmuir_probes": _source(42699, "legacy/langmuir_probes_42699.json.gz", ["langmuir_probes"], "native samples within 0.35–0.46 s", "existing mapped triple-probe output; sparse sample selection", "derived local n_e and T_e", "positions projected on reference; shot-era compatibility to be checked before physical interpretation"),
            "soft_x_rays": _source(45531, "samples/45531/omas.json.gz", ["soft_x_rays"], "native samples within 0.299–0.303 s", "existing mapped output; first two vertical chords; sparse sample selection", "relative calibrated SXR chord signal proxy (not absolute brightness)", "LOS projected on reference; no local temperature inference"),
            "ec_launcher_geometry": {
                "source_shot": 39915,
                "source_artifact": "vaft/machine_mapping/vest.yaml",
                "source_sha256": hashlib.sha256((ROOT.parents[1] / "vaft/machine_mapping/vest.yaml").read_bytes()).hexdigest(),
                "ids": ["ec_launchers"], "source_time": "static revision from shot 29500",
                "processing": "resolve_ec_launcher_geometry(39915); provisional CAD and port map",
                "value_kind": "provisional CAD-derived launch geometry; no power",
                "geometry_compatibility": "mapped geometry compatible with shot-39915 reference era",
            },
        },
    }
    manifest["geometry_sources"] = {
        "fast_camera_pose": {
            "source_artifact": "geometry/camera_visible/pose_39915.json",
            "source_sha256": _hash("geometry/camera_visible/pose_39915.json"),
            "model_reference_shot": 39915, "ids": ["camera_visible"],
            "source_time": "shot-specific calibration",
            "processing": "calibrated_optical_axis(39915); legacy 2MR/10MR landmark azimuths aligned to the VEST clock by the CAD comparison in PR 2592",
            "value_kind": "principal optical ray of the effective pinhole; display axis only",
            "geometry_compatibility": "6MR entrance, shot 39915 reference; inherits the Z/scale of the packaged image fit",
        },
        "coil_filament_model": {
            "source_artifact": "gpec/vest_MID.dat", "source_sha256": _hash("gpec/vest_MID.dat"),
            "model_reference_shot": 48226,
            "ids": ["coils_non_axisymmetric"], "source_time": "static reference geometry",
            "processing": "coils_non_axisymmetric mapper; MID sector 1 only, exact conductor endpoints",
            "value_kind": "mapped 3-D filament; excitation absent",
            "geometry_compatibility": "shot-48226 reference model projected on 39915 geometry; no simultaneous operation claim",
        },
        "nbi_model": {
            "source_artifact": "nubeam/vest_case/mdescr_VEST_190307.dat",
            "source_sha256": _hash("nubeam/vest_case/mdescr_VEST_190307.dat"),
            "source_model_key": 0,
            "ids": ["nbi"], "source_time": "static NUBEAM case model",
            "processing": "nbi mapper and vest.yaml, source/aperture heights checked against mdescr",
            "value_kind": "model-derived; not as-built or discharge measurement",
            "geometry_compatibility": "model geometry projected on shot-39915 reference",
        },
    }
    manifest["geometry_records"] = _geometry_records()

    port_drawing = {
        "name": "20231124_PresentPortStatus_ForUpdate_rev8.pptx",
        "sha256": "2d265d3ccf8e151b5bd68c4709f1566e4c28c3c0714f23fac3a7f28a0a47544d",
    }
    manifest["sources"]["thomson_scattering"]["toroidal_geometry"] = {
        "channels": [1, 2, 3, 4, 5],
        "basis": "Calibrated polychromator radii in NeTe_48224.mat; R-Z midplane and the 8MM10–1MM10 laser chord viewed from 9MM10.",
        "value_kind": "derived from the optical layout with a 0.803 m flange-radius model; no as-built survey",
        "unresolved_slots": [6, 7],
        "evidence": [
            {**port_drawing, "locator": "slides 2 and 7"},
            {"name": "231006_VEST_Thomson_Jongmin.pptx", "locator": "slides 4 and 7",
             "sha256": "45acb0de499157a4570fd7511e41a7b7e3771c796721a31d69f5f07996491c68"},
            {"name": "kineticEfit/NeTe_48224.mat", "sha256": _hash("kineticEfit/NeTe_48224.mat")},
        ],
    }
    manifest["sources"]["langmuir_probes"]["toroidal_geometry"] = {
        "basis": "Mid and Upper assembly identities and heights match the archived shot-42699 diagnostics and the port assignments.",
        "ports": {assembly["name"]: assembly["port"] for assembly in ASSEMBLIES},
        "evidence": [{**port_drawing, "locator": "slides 6 and 8"}],
    }
    manifest["sources"]["charge_exchange"]["toroidal_geometry"] = {
        "view_port": "4MM10",
        "view_port_phi_deg_imas": 240,
        "basis": "The April 3 campaign log identifies the 4 o'clock setup; the MAT contains 40 radial profile points. The optical calibration table lists 10 channels.",
        "unresolved_profile_points": 40,
        "evidence": [
            {**port_drawing, "locator": "slide 4"},
            {"name": "20260403_Experiment.txt", "locator": "4 o'clock setup with NBI",
             "sha256": "224c28bee875f84a0a0948cf6d2f5171c6fb9fda4bacf9d001003a1c0ab70375"},
            {"name": "2025-11-14 IDS/CES calibration", "locator": "slides 3–4",
             "sha256": "2796a12d8f5509ada5865d83ec6d0cf7110a36ce0a7c27c8bd10e71de5c925ba"},
            {"name": "kineticEfit/IDS_48224.mat", "sha256": _hash("kineticEfit/IDS_48224.mat")},
        ],
    }
    manifest["sources"]["charge_exchange"]["optical_calibration"] = {
        "source_date": "2025-11-14",
        "optical_channel_order": list(range(1, 11)),
        "four_oclock_ids": {
            "port": "4MM10", "phi_deg_imas": 240, "quantity": "plan-view perpendicular distance r_perp",
            "previous_mm": [578.029, 548.778, 519.484, 488.366, 457.495, 424.371, 391.227, 359.091, 322.061, 290.293],
            "present_mm": [569.548, 542.421, 511.126, 481.246, 449.794, 413.878, 379.179, 345.066, 309.529, 271.464],
        },
        "four_oclock_ces": {
            "port": "4MM10", "phi_deg_imas": 240,
            "quantity": "tabulated CES viewing radius; distinct from the IDS perpendicular distance",
            "previous_mm": [582.630, 550.038, 519.490, 489.446, 461.243, 433.038, 407.676, 382.495, 357.851, 334.867],
            "present_mm": [748.943, 678.535, 604.578, 546.067, 492.559, 435.596, 388.332, 346.956, 309.628, 275.713],
            "processed_radius_match": {
                "order": "Ch 10 through Ch 1, ascending radius in the MAT variable LOS",
                "artifacts": [
                    {"name": "CES_47514.mat", "sha256": "0085e71fd4690bd7feaa9d87a881ecb27a4a52bc7505a3d45756158507086283"},
                    {"name": "CES_48388_300ms.mat", "sha256": "937a41ea91fc88cec11fb47ec01e423e20cd368c62fcd46dc6031e9bf8e5aac0"},
                    {"name": "CES_48390_300ms.mat", "sha256": "b891539f9c37c552682245a981fcd0695e91070f03ce6eac95d18a6b212390da"},
                ],
            },
        },
        "ten_oclock_ids": {
            "port": "10MR", "phi_deg_imas": 60,
            "quantity": "documented viewing port; no confirmed numerical channel geometry",
        },
        "historical_2024_ces": {
            "source_date": "2024-08-09",
            "optical_path": {
                "collecting_paths": {"CES": "4 o'clock (LOS 1)", "IDS": "10 o'clock (LOS 2)"},
                "spectrometer_input": "collection lens, fiber bundle, incident lens, dichroic splitter",
                "dichroic_crossover_nm": 550,
                "transmitted_branch": "VPG 656.3 nm to Andor iXon Ultra 888",
                "reflected_branch": "HDG 468.6 nm to Princeton Instruments PI-MAX4",
            },
            "viewing_radius_m": [0.407, 0.423, 0.451, 0.474, 0.499, 0.517, 0.537, 0.555, 0.581, 0.616],
            "viewing_angle_deg": [148.85, 151.85, 153.01, 154.76, 155.93, 156.37, 156.54, 157.37, 156.26, 154.91],
            "angle_reference": "Local angle theta as drawn in the slide; no IMAS azimuth implied",
        },
        "los_status": "Calibration values and port identities only. The archived tables omit surveyed chord endpoints and the 40-point IDS_48224 product has no fiber-channel correspondence.",
        "evidence": [
            {**port_drawing, "locator": "slides 2, 4, and 6"},
            {"name": "2025-11-14 IDS/CES calibration", "locator": "slides 3–4, Previous and Present tables",
             "sha256": "2796a12d8f5509ada5865d83ec6d0cf7110a36ce0a7c27c8bd10e71de5c925ba"},
            {"name": "2024-08-09 Development of CES", "locator": "PPTX slides 9, 11 and 12, optics photograph and two-position alignment",
             "sha256": "e2bfb8bcd8a1a71f88c0a618aac8a46d07f8d07cdeb25da46ea129991aeb7a67"},
        ],
    }
    for family in ("interferometer_94ghz", "interferometer_282ghz"):
        manifest["sources"][family]["mapping_sources"] = [
            {"path": path, "sha256": hashlib.sha256(
                (ROOT.parents[1] / path).read_bytes()
            ).hexdigest()}
            for path in (
                "vaft/machine_mapping/vest.yaml",
                "vaft/machine_mapping/interferometer.py",
            )
        ]
    mapping_sources = {
        "thomson_scattering": ("vaft/machine_mapping/thomson_scattering.py", "vaft/machine_mapping/registry.py"),
        "langmuir_probes": ("vaft/machine_mapping/langmuir_probes.py", "vaft/machine_mapping/vest.yaml"),
        "ec_launcher_geometry": ("vaft/machine_mapping/ec_launchers.py", "vaft/machine_mapping/registry.py"),
        "nbi_model": ("vaft/machine_mapping/nbi.py", "vaft/machine_mapping/vest.yaml", "vaft/machine_mapping/registry.py"),
        "coil_filament_model": ("vaft/machine_mapping/coils_non_axisymmetric.py",),
        "fast_camera_pose": ("vaft/machine_mapping/camera_visible.py", "vaft/machine_mapping/vest.yaml"),
    }
    for source_key, paths in mapping_sources.items():
        (manifest["sources"].get(source_key) or manifest["geometry_sources"][source_key])["mapping_sources"] = [
            {"path": path, "sha256": hashlib.sha256((ROOT.parents[1] / path).read_bytes()).hexdigest()}
            for path in paths
        ]
    manifest["camera_calibration_reference"] = {
        "camera_shot": 39915,
        "meaning": "Calibration for geometric projection only; no camera frame copied or simultaneous observation implied",
        "assets": [
            {"path": path, "sha256": _hash(path)}
            for path in ("geometry/camera_visible/intrinsics.json", "geometry/camera_visible/pose_39915.json")
        ],
    }
    (OUTPUT / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"{artifact}: {artifact.stat().st_size} bytes")


if __name__ == "__main__":
    main()
