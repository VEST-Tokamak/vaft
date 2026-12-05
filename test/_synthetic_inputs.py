"""Synthetic ODS factories for the canonical computed plots sample 39915 cannot build.

Every factory takes the packaged 39915 sample ODS (deep-copied before any edit) and
returns an ODS that `vaft.plot.backend.recipes.build_model(name, normalize_entries(ods))`
accepts.  Factories that do not need the sample ignore it.  OPTIONS lists the
build_model keyword options a name needs on top of the ODS.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Callable

import numpy as np
from omas import ODS

# ---------------------------------------------------------------------------
# nbi_profile_* -- adapted from test/test_nbi_registered_plots.py (fixture `ods`)
# ---------------------------------------------------------------------------
_ZONES = 4


def make_nbi(_sample: ODS) -> ODS:
    from vaft.code.nubeam.outputs import (
        NUBEAMFluxSurfaceAverages,
        NUBEAMOutputs,
        NUBEAMRadialGrid,
    )
    from vaft.machine_mapping.core_sources import core_sources_from_nubeam

    outputs = NUBEAMOutputs(
        workdir=Path("/nonexistent/nubeam-run"),  # only stored, never opened
        runid="TESTRUN",
        profiles={
            "pbe": np.array([100.0, 200.0, 300.0, 400.0]),
            "pbi": np.array([10.0, 20.0, 30.0, 40.0]),
            "curbeam": np.array([1.0, 2.0, 3.0, 4.0]),
        },
        grid=NUBEAMRadialGrid(
            rho=np.linspace(0.0, 1.0, _ZONES + 1),
            volume=np.linspace(0.0, 8.0, _ZONES + 1),
            area=np.linspace(0.0, 2.0, _ZONES + 1),
        ),
        flux_surface=NUBEAMFluxSurfaceAverages(
            f=np.full(_ZONES + 1, 1.0),
            gm1=np.full(_ZONES + 1, 2.0 * np.pi),
            gm5=np.full(_ZONES + 1, 4.0),
        ),
    )
    out = ODS()
    core_sources_from_nubeam(out, outputs, b0=2.0)
    return out


def make_nbi_geometry(_sample: ODS) -> ODS:
    from vaft.machine_mapping.nbi import nbi

    ods = ODS()
    nbi(ods)
    return ods


def make_nbi_scope(sample: ODS) -> ODS:
    ods = make_nbi_geometry(sample)
    ods["nbi.code.name"] = "vaft.machine_mapping.nbi"
    ods["nbi.code.parameters"] = json.dumps({"shot": 43873, "sha256": "a" * 64})
    return ods


def make_nbi_daq(sample: ODS) -> ODS:
    ods = make_nbi_geometry(sample)
    ods["nbi.code.name"] = "vaft.machine_mapping.nbi.legacy_daq"
    ods["nbi.code.parameters"] = json.dumps({"shot": 24560})
    ods["dataset_description.data_entry.pulse"] = 24560
    ods["dataset_description.data_entry.machine"] = "VEST"
    return ods


# ---------------------------------------------------------------------------
# interferometer_spectrogram -- no test builds a channel (test_spectrogram_methods.py
# only checks the option is honoured); shape from _build_interferometer_spectrogram.
# ---------------------------------------------------------------------------
def make_interferometer(_sample: ODS) -> ODS:
    ods = ODS(consistency_check=False)
    fs = 1.0e6
    t = np.arange(8192) / fs + 0.30
    trend = 1.0e19 * np.clip((t - 0.30) / 0.004, 0.0, 1.0)
    wiggle = 5.0e16 * np.sin(2 * np.pi * 20.0e3 * t)
    ods["interferometer.channel.0.n_e_line.data"] = trend + wiggle
    ods["interferometer.channel.0.n_e_line.time"] = t
    return ods


# ---------------------------------------------------------------------------
# passive_structure_time_current / magnetics_overview_* -- adapted from
# test/test_vacuum_field_map.py (`solved` fixture) and the tutorial session 02
# spine (test/test_tutorial_session_02.py): the sample with its eddy currents solved.
# ---------------------------------------------------------------------------
_SOLVED: ODS | None = None


def make_eddy_solved(sample: ODS) -> ODS:
    global _SOLVED
    if _SOLVED is None:
        import vaft.omas

        ods = copy.deepcopy(sample)
        vaft.omas.compute_eddy_currents(ods, [], [])
        _SOLVED = ods
    return _SOLVED


# ---------------------------------------------------------------------------
# impa_* -- IMPA left the diagnostics product for its own stage, so the
# regenerated 39915 sample no longer carries it.  Build the IMPA product from
# the packaged raw dump and append its channels the way
# vaft.database.composition.compose does: after the base probes, by IMPA identity.
# ---------------------------------------------------------------------------
_IMPA_COMPOSED: dict[int, ODS] = {}


def make_impa_composed(sample: ODS) -> ODS:
    shot = int(sample["dataset_description.data_entry.pulse"])
    if shot not in _IMPA_COMPOSED:
        import contextlib
        import io
        import warnings

        from vaft.data import resources
        from vaft.database.composition import impa_channels
        from vaft.omas.vest_upstream import build_impa_ods

        raw = resources.sample_file(shot, f"source/vest_{shot}_daq_raw.json.gz")
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            impa, _ = build_impa_ods(shot=shot, raw_source=raw, tstart=0.26, tend=0.36, dt=4e-5)
        composed = copy.deepcopy(sample)
        for node in ("magnetics.b_field_pol_probe", "magnetics.b_field_tor_probe"):
            if node not in impa:
                continue
            for source_index in impa_channels(impa, node):
                index = len(composed[node]) if node in composed else 0
                composed[f"{node}.{index}"] = copy.deepcopy(impa[f"{node}.{source_index}"])
        _IMPA_COMPOSED[shot] = composed
    return copy.deepcopy(_IMPA_COMPOSED[shot])


# ---------------------------------------------------------------------------
# soft_x_rays_geometry_lines_of_sight / chease_overview_profile_validity
# already build from the raw packaged sample (verified); identity factory.
# (test_layout_contract.py, test_plot_machine_overview.py, test_chease_validation_plots.py)
# ---------------------------------------------------------------------------
def make_identity(sample: ODS) -> ODS:
    return sample


# ---------------------------------------------------------------------------
# coil_3d_* -- adapted from test/test_machine_mapping_coils_non_axisymmetric.py
# (`geometry_ods` fixture)
# ---------------------------------------------------------------------------
def make_coils_3d(_sample: ODS) -> ODS:
    from vaft.machine_mapping.coils_non_axisymmetric import coils_non_axisymmetric

    ods = ODS()
    coils_non_axisymmetric(ods)
    return ods


# ---------------------------------------------------------------------------
# pf_plasma_geometry_poloidal -- adapted from test/test_pf_plasma.py (_four_filaments)
# ---------------------------------------------------------------------------
def make_pf_plasma(_sample: ODS) -> ODS:
    from vaft.omas.pf_plasma import set_plasma_elements

    ods = ODS()
    time = np.array([0.30, 0.31, 0.32])
    r = np.array([0.40, 0.40, 0.40, 0.55])
    z = np.array([0.00, 0.15, -0.15, 0.00])
    currents = np.outer([0.5, 0.15, 0.15, 0.2], [0.0, 8.0e4, 6.0e4])
    set_plasma_elements(
        ods, r, z, width=0.01, height=0.01, currents=currents, time=time,
        code_name="VFIT",
        code_parameters="<parameters><source>filament</source></parameters>",
        comment="four filaments",
    )
    ods["wall.description_2d.0.limiter.unit.0.outline.r"] = np.array([0.1, 0.8, 0.8, 0.1])
    ods["wall.description_2d.0.limiter.unit.0.outline.z"] = np.array([-1.0, -1.0, 1.0, 1.0])
    return ods


# ---------------------------------------------------------------------------
# core_profiles on the sample equilibrium -- shape after the packaged 48224 kinetic
# sample (vaft/data/kineticEfit/ods_48224_300ms.json, used by
# test/test_neoclassical_comparison.py); leaves are synthetic parabolas on the
# equilibrium's own rho_tor_norm grid, at the equilibrium slice time.
# ---------------------------------------------------------------------------
def _with_core_profiles(sample: ODS, *, zeff: bool) -> ODS:
    ods = copy.deepcopy(sample)
    eq = "equilibrium.time_slice.0"
    rho = np.asarray(ods[f"{eq}.profiles_1d.rho_tor_norm"], dtype=float)
    shape = np.clip(1.0 - rho**2, 0.0, None)
    cp = "core_profiles.profiles_1d.0"
    ods["core_profiles.ids_properties.homogeneous_time"] = 1
    ods["core_profiles.time"] = np.array([float(ods[f"{eq}.time"])])
    ods[f"{cp}.time"] = float(ods[f"{eq}.time"])
    ods[f"{cp}.grid.rho_tor_norm"] = rho
    ods[f"{cp}.grid.psi"] = np.asarray(ods[f"{eq}.profiles_1d.psi"], dtype=float)
    te = 20.0 + 180.0 * shape
    ne = 1.0e18 + 2.0e19 * shape
    ods[f"{cp}.electrons.temperature"] = te
    ods[f"{cp}.electrons.density"] = ne
    ods[f"{cp}.electrons.density_thermal"] = ne
    ods[f"{cp}.ion.0.label"] = "H"
    ods[f"{cp}.ion.0.z_ion"] = 1.0
    ods[f"{cp}.ion.0.element.0.a"] = 1.0
    ods[f"{cp}.ion.0.element.0.z_n"] = 1.0
    ods[f"{cp}.ion.0.element.0.atoms_n"] = 1
    ods[f"{cp}.ion.0.temperature"] = 0.8 * te
    ods[f"{cp}.ion.0.density"] = ne
    ods[f"{cp}.ion.0.density_thermal"] = ne
    ods[f"{cp}.pressure_thermal"] = 1.602e-19 * (ne * te + ne * 0.8 * te)
    if zeff:
        ods[f"{cp}.zeff"] = np.full(rho.size, 1.5)
    return ods


def make_core_profiles(sample: ODS) -> ODS:
    return _with_core_profiles(sample, zeff=False)


def make_power_balance(sample: ODS) -> ODS:
    """summary_time_power_balance -- shape after the packaged 48224 kinetic sample
    (test/test_omas_plot_adapters.py only asserts 39915 does NOT offer it).

    compute_power_balance integrates magnetic energy over every equilibrium slice,
    so the sample's trailing Ip=0 vacuum slice (psi_axis == psi_boundary, empty mask)
    is dropped; each kept slice gets profiles_1d.volume (the volume updater fills
    global_quantities.volume from its last point) and a core_profiles slice.
    """
    ods = copy.deepcopy(sample)
    n = len(ods["equilibrium.time_slice"])
    keep = [i for i in range(n) if float(ods[f"equilibrium.time_slice.{i}.global_quantities.ip"]) != 0.0]
    for i in reversed([i for i in range(n) if i not in keep]):
        del ods[f"equilibrium.time_slice.{i}"]
    ods["equilibrium.time"] = np.asarray(ods["equilibrium.time"], dtype=float)[keep]
    for leaf in ("equilibrium.vacuum_toroidal_field.b0",):
        if leaf in ods and np.asarray(ods[leaf]).size == n:
            ods[leaf] = np.asarray(ods[leaf], dtype=float)[keep]
    ods["core_profiles.ids_properties.homogeneous_time"] = 1
    ods["core_profiles.time"] = np.asarray(ods["equilibrium.time"], dtype=float)
    for k in range(len(keep)):
        eq = f"equilibrium.time_slice.{k}"
        rho = np.asarray(ods[f"{eq}.profiles_1d.rho_tor_norm"], dtype=float)
        # plasma volume from the boundary outline: shoelace area x 2 pi R_centroid
        br = np.asarray(ods[f"{eq}.boundary.outline.r"], dtype=float)
        bz = np.asarray(ods[f"{eq}.boundary.outline.z"], dtype=float)
        area = 0.5 * abs(np.dot(br, np.roll(bz, -1)) - np.dot(bz, np.roll(br, -1)))
        ods[f"{eq}.profiles_1d.volume"] = 2.0 * np.pi * float(br.mean()) * area * rho**2
        shape = np.clip(1.0 - rho**2, 0.0, None)
        cp = f"core_profiles.profiles_1d.{k}"
        te = 20.0 + 180.0 * shape
        ne = 1.0e18 + 2.0e19 * shape
        ods[f"{cp}.time"] = float(ods[f"{eq}.time"])
        ods[f"{cp}.grid.rho_tor_norm"] = rho
        ods[f"{cp}.grid.psi"] = np.asarray(ods[f"{eq}.profiles_1d.psi"], dtype=float)
        ods[f"{cp}.electrons.temperature"] = te
        ods[f"{cp}.electrons.density"] = ne
        ods[f"{cp}.electrons.density_thermal"] = ne
        ods[f"{cp}.ion.0.label"] = "H"
        ods[f"{cp}.ion.0.z_ion"] = 1.0
        ods[f"{cp}.ion.0.element.0.a"] = 1.0
        ods[f"{cp}.ion.0.element.0.z_n"] = 1.0
        ods[f"{cp}.ion.0.element.0.atoms_n"] = 1
        ods[f"{cp}.ion.0.temperature"] = 0.8 * te
        ods[f"{cp}.ion.0.density"] = ne
        ods[f"{cp}.ion.0.density_thermal"] = ne
        ods[f"{cp}.pressure_thermal"] = 1.602e-19 * (ne * te + ne * 0.8 * te)
    return ods


def make_neoclassical(sample: ODS) -> ODS:
    return _with_core_profiles(sample, zeff=True)


def make_zeff_profile(sample: ODS) -> ODS:
    """core_profiles_profile_zeff -- the stored Z_eff with the provenance record a
    vaft.process.impurity writer leaves beside it."""
    ods = _with_core_profiles(sample, zeff=True)
    ods["core_profiles.profiles_1d.0.zeff_fit.parameters"] = "origin=assumed; method=impurity_model_preset"
    return ods


# ---------------------------------------------------------------------------
# camera_visible_* -- adapted from test/test_camera_visible_image_api.py (_with_frames):
# 39915 has a packaged pose, so frames added at the equilibrium slice time project.
# ---------------------------------------------------------------------------
_ROWS, _COLS = 1024, 1280


def make_camera(sample: ODS) -> ODS:
    ods = copy.deepcopy(sample)
    times = [float(ods[f"equilibrium.time_slice.{i}.time"]) for i in range(len(ods["equilibrium.time_slice"]))]
    ods["camera_visible.channel.0.name"] = "Fast Camera"
    ods["camera_visible.channel.0.detector.0.lines_n"] = _ROWS
    ods["camera_visible.channel.0.detector.0.columns_n"] = _COLS
    for i, t in enumerate(times[:3]):
        ods[f"camera_visible.channel.0.detector.0.frame.{i}.image_raw"] = np.full((_ROWS, _COLS), 100.0 + i)
        ods[f"camera_visible.channel.0.detector.0.frame.{i}.time"] = t
    return ods


# ---------------------------------------------------------------------------
# ntms_time_delta_prime -- adapted from test/test_ntms_delta_prime_plot.py (_ods)
# ---------------------------------------------------------------------------
def make_ntms(_sample: ODS) -> ODS:
    surfaces_by_time = [[(1, 2, 0.5), (1, 3, -1.5)], [(1, 2, 0.8), (1, 3, -1.2)]]
    ods = ODS(consistency_check=False)
    ods["dataset_description.data_entry.pulse"] = 39915
    ods["ntms.ids_properties.homogeneous_time"] = 1
    ods["ntms.time"] = np.array([0.316, 0.317])
    for index, surfaces in enumerate(surfaces_by_time):
        for position, (n_tor, m_pol, value) in enumerate(surfaces):
            entry = ods["ntms"]["time_slice"][index]["mode"][position]
            entry["n_tor"] = int(n_tor)
            entry["m_pol"] = int(m_pol)
            entry["deltaw"][0]["name"] = "classical"
            entry["deltaw"][0]["value"] = float(value)
    return ods


# ---------------------------------------------------------------------------
# ntms_overview_delta_prime -- the real RDCON fixture of test_rdcon_ods_closure.py,
# mapped exactly as a run is
# ---------------------------------------------------------------------------
def make_rdcon_mapped(_sample: ODS) -> ODS:
    import shutil
    import tempfile

    from vaft.machine_mapping.mhd_linear import mhd_linear

    fixture = Path(__file__).resolve().parent / "data" / "gpec" / "rdcon_39915_319_n1"
    ods = ODS(consistency_check=False)
    ods["dataset_description.data_entry.pulse"] = 39915
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "rdcon"
        target.mkdir()
        shutil.copy(fixture / "rdcon_output_n1.nc", target / "rdcon_output_n1.nc")
        mhd_linear(ods, str(target), {"module": "rdcon", "modes": [1]})
    return ods


# ---------------------------------------------------------------------------
# mhd_linear_* -- adapted from test/test_mhd_linear_validation_plots.py
# (_mhd_linear_ods + _add_eigenfunction)
# ---------------------------------------------------------------------------
def _add_eigenfunction(ods, base, *, n_tor, harmonics=(-3.0, -2.0, -1.0), n_psi=16):
    psi_n = np.linspace(0.05, 0.98, n_psi)
    m = np.asarray(harmonics, dtype=float)
    envelope = np.exp(-((psi_n[:, None] - np.linspace(0.3, 0.8, m.size)[None, :]) ** 2) / 0.01)
    amplitude = envelope * np.linspace(1.0, 3.0, m.size)[None, :]
    ods[f"{base}.plasma.grid_type.index"] = -1
    ods[f"{base}.plasma.grid_type.name"] = "inverse_psi_hamada_fourier"
    ods[f"{base}.plasma.grid.dim1"] = psi_n
    ods[f"{base}.plasma.grid.dim2"] = m
    ods[f"{base}.plasma.displacement_perpendicular.real"] = amplitude
    ods[f"{base}.plasma.displacement_perpendicular.imaginary"] = np.zeros_like(amplitude)
    q = 1.0 + 7.0 * psi_n**2
    singular_factor = m[None, :] - n_tor * q[:, None]
    ods[f"{base}.plasma.b_field_perturbed.coordinate1.real"] = np.zeros_like(amplitude)
    ods[f"{base}.plasma.b_field_perturbed.coordinate1.imaginary"] = singular_factor * amplitude
    ods[f"{base}.m_pol_dominant"] = float(m[-1])


def make_mhd_linear(_sample: ODS) -> ODS:
    energies = {1: [-0.4, -0.5, -0.6], 2: [0.2, 0.15, 0.1]}
    times = (0.316, 0.317, 0.318)
    ods = ODS(consistency_check=False)
    ods["dataset_description.data_entry.pulse"] = 41234
    ods["mhd_linear.ids_properties.homogeneous_time"] = 1
    ods["mhd_linear.time"] = list(times)
    ods["mhd_linear.code.parameters"] = '<parameters><eigenfunction_grid radial_stride="4"/></parameters>'
    for slice_index in range(len(times)):
        for position, n_tor in enumerate(sorted(energies, reverse=True)):
            base = f"mhd_linear.time_slice.{slice_index}.toroidal_mode.{position}"
            ods[f"{base}.n_tor"] = n_tor
            ods[f"{base}.energy_perturbed"] = energies[n_tor][slice_index]
            _add_eigenfunction(ods, base, n_tor=n_tor)
    return ods


# ---------------------------------------------------------------------------
# chease_overview_refinement_summary -- adapted from test/test_chease_validation_plots.py
# (_chease_ods)
# ---------------------------------------------------------------------------
_COMPARISON_METRICS = {
    "0": {
        "q_rms_rel": 0.01, "pressure_rms_rel": 0.02, "pprime_rms_rel": 0.03,
        "ffprim_rms_rel": 0.04, "psi_axis_abs_diff": 1e-4, "psi_boundary_abs_diff": 2e-4,
        "boundary_r_rms": 1e-3, "boundary_z_rms": 2e-3, "boundary_rz_rms": 3e-3,
        "boundary_points": 64.0, "current_abs_diff": 10.0, "current_rel_diff": 0.001,
    },
    "1": {
        "q_rms_rel": 0.05, "pressure_rms_rel": 0.06, "pprime_rms_rel": 0.07,
        "ffprim_rms_rel": 0.08, "psi_axis_abs_diff": 3e-4, "psi_boundary_abs_diff": 4e-4,
        "boundary_r_rms": 4e-3, "boundary_z_rms": 5e-3, "boundary_rz_rms": 6e-3,
        "boundary_points": 64.0, "current_abs_diff": 20.0, "current_rel_diff": 0.002,
    },
}
_RECORDS_SUMMARY = [
    {"input": "g041234.00300", "status": "completed"},
    {"input": "g041234.00310", "status": "completed"},
]


def make_chease(_sample: ODS) -> ODS:
    ods = ODS(consistency_check=False)
    ods["dataset_description.data_entry.pulse"] = 41234
    ods["equilibrium.code.name"] = "chease"
    ods["equilibrium.code.library.0.name"] = "chease"
    ods["equilibrium.code.parameters"] = json.dumps(
        {"comparison_metrics": _COMPARISON_METRICS, "records_summary": _RECORDS_SUMMARY}
    )
    times = np.array([0.300, 0.310])
    ods["equilibrium.time"] = times
    for index, (q0, q95) in enumerate(((1.05, 3.2), (1.10, 3.5))):
        root = f"equilibrium.time_slice.{index}"
        ods[f"{root}.time"] = float(times[index])
        ods[f"{root}.profiles_1d.psi"] = np.linspace(0.0, 1.0, 33)  # the profiles' coordinate, so IMAS can write them
        ods[f"{root}.profiles_1d.q"] = np.linspace(q0, q95, 33)
        ods[f"{root}.profiles_1d.pressure"] = np.linspace(2.0e4, 0.0, 33)
        ods[f"{root}.global_quantities.q_axis"] = float(q0)
        ods[f"{root}.global_quantities.q_95"] = float(q95)
    return ods


# ---------------------------------------------------------------------------
# thomson_scattering_profile_fit / charge_exchange_profile_fit:
# the packaged kinetic-EFIT input of shot 48224 at 300 ms -- Thomson, CES and
# the equilibrium they are mapped through, in one loose ODS file.
# ---------------------------------------------------------------------------
def make_kinetic_48224(_sample: ODS) -> ODS:
    import omas
    from vaft.data import data_path

    return omas.load_omas_json(
        str(data_path("kineticEfit/ods_48224_300ms.json")), consistency_check=False
    )


def make_kinetic_state(_sample: ODS) -> ODS:
    """The 40326/322 ms archive case as a stored kinetic state."""
    from _kinetic_state_fixture import kinetic_state_ods

    return kinetic_state_ods(40326, "magnetics")


def make_unified_diagnostics(_sample: ODS) -> ODS:
    from vaft.data import unified_diagnostics_fixture

    return unified_diagnostics_fixture()


# ---------------------------------------------------------------------------
SYNTHETIC: dict[str, Callable[[ODS], ODS]] = {
    "kinetic_overview_profiles": make_unified_diagnostics,
    "kinetic_overview_state": make_kinetic_state,
    "thomson_scattering_profile_fit": make_kinetic_48224,
    "charge_exchange_profile_fit": make_kinetic_48224,
    "nbi_profile_electron_heating": make_nbi,
    "nbi_profile_ion_heating": make_nbi,
    "nbi_profile_current_drive": make_nbi,
    "nbi_geometry_topview": make_nbi_geometry,
    "nbi_time_scope": make_nbi_scope,
    "nbi_time_daq": make_nbi_daq,
    "interferometer_spectrogram": make_interferometer,
    "passive_structure_time_current": make_eddy_solved,
    "current_overview_reconstruction": make_eddy_solved,
    "impa_time_field": make_impa_composed,
    "impa_time_voltage": make_impa_composed,
    "impa_profile_field": make_impa_composed,
    "soft_x_rays_geometry_lines_of_sight": make_identity,
    "coil_3d_geometry3d": make_coils_3d,
    "coil_3d_geometry_topview": make_coils_3d,
    "pf_plasma_geometry_poloidal": make_pf_plasma,
    "neoclassical_profile_bootstrap_current": make_neoclassical,
    # 39915 carries no core_profiles; the gradient views read the
    # synthetic profiles through the equilibrium slice at their time.
    "electron_temperature_profile_gradient": make_core_profiles,
    "electron_density_profile_gradient": make_core_profiles,
    "ion_temperature_profile_gradient": make_core_profiles,
    "electron_temperature_field": make_core_profiles,
    "electron_density_field": make_core_profiles,
    "summary_time_power_balance": make_power_balance,
    # Same shape: every current-carrying 39915 slice gets electron profiles.
    "summary_time_resistive_zeff": make_power_balance,
    "core_profiles_profile_zeff": make_zeff_profile,
    # The sample's magnetics and UV lines time the plasma, so the coronal
    # check runs; the charge states come from synthetic ADF11 tables.
    "impurity_profile_composition": make_neoclassical,
    "impurity_profile_charge_state_fraction": make_core_profiles,
    "camera_visible_image": make_camera,
    "camera_visible_image_frame": make_camera,
    "camera_visible_image_efit_overlay": make_camera,
    "camera_visible_image_field_line": make_camera,
    "camera_visible_image_vacuum_field_line": make_camera,
    "camera_visible_animation_frames": make_camera,
    "ntms_time_delta_prime": make_ntms,
    "ntms_overview_delta_prime": make_rdcon_mapped,
    "mhd_linear_time_energy_perturbed": make_mhd_linear,
    "mhd_linear_profile_displacement": make_mhd_linear,
    "mhd_linear_profile_b_field_perturbed": make_mhd_linear,
    "magnetics_overview_vacuum": make_eddy_solved,
    "magnetics_overview_plasma_residual": make_eddy_solved,
    "chease_overview_refinement_summary": make_chease,
    "chease_overview_profile_validity": make_identity,
}

#: build_model options a name needs beyond the ODS (factories cannot pass options).
OPTIONS: dict[str, dict] = {
    "charge_exchange_profile_fit": {"order": 2},
    "camera_visible_image_field_line": {"field_line_start": (0.4, 0.0)},
    "camera_visible_image_vacuum_field_line": {"shot": 39915, "max_turns": 0.25, "resolution": 21},
    # The island separatrices take no default field -- the total and
    # vacuum resonant pairs are different objects drawn on the same axes.
    "mhd_linear_geometry_island": {"field": "total"},
}

from _adf11_synthetic import synthetic_adf11_tables  # noqa: E402

OPTIONS["impurity_profile_composition"] = {"adf11_tables": synthetic_adf11_tables()}
OPTIONS["impurity_profile_charge_state_fraction"] = {"adf11_tables": synthetic_adf11_tables()}

#: Names no factory could make build, with the exact error.
UNSUPPORTED: dict[str, str] = {}


# ---------------------------------------------------------------------------
# camera_visible_image_fluctuation / _mhd_power / camera_visible_spectrogram --
# adapted from test/test_camera_fluctuation_plots.py (fixture `camera_ods`):
# 200 frames at 50 kfps with a 6 kHz oscillation on the right half.
# ---------------------------------------------------------------------------


def make_camera_fluctuation(_sample: ODS) -> ODS:
    from vaft.machine_mapping.camera_visible import (
        vfit_camera_visible_dynamic,
        vfit_camera_visible_static,
    )

    rows, cols, n_frames, frame_rate = 8, 12, 200, 50_000.0
    time = np.arange(n_frames) / frame_rate + 0.3
    background = 80.0 + 20.0 * np.sin(2 * np.pi * 300.0 * time)
    frames = np.broadcast_to(background[:, None, None], (n_frames, rows, cols)).copy()
    frames[:, :, cols // 2:] += (15.0 * np.sin(2 * np.pi * 6_000.0 * time))[:, None, None]
    out = ODS()
    out["dataset_description.data_entry.pulse"] = 39915
    vfit_camera_visible_static(out, lines_n=rows, columns_n=cols, exposure_time_s=1.91e-5)
    vfit_camera_visible_dynamic(out, images=list(frames.astype(int)), times_s=list(time))
    return out


for _name in ("camera_visible_image_fluctuation", "camera_visible_image_mhd_power", "camera_visible_spectrogram"):
    SYNTHETIC[_name] = make_camera_fluctuation


# ---------------------------------------------------------------------------
# mhd_linear_profile_resonant_flux / _island_width -- adapted from
# test/test_gpec_resonant_plots.py (fixture `mapped`): an ODS built the way a
# real ideal-GPEC run reaches one, from the packaged netCDF fixtures.
# ---------------------------------------------------------------------------


def make_gpec_resonant(_sample: ODS) -> ODS:
    import tempfile

    from gpec_nc_fixtures import write_control_nc, write_cylindrical_nc, write_profile_nc
    from vaft.machine_mapping.gpec_ideal import gpec_ideal

    out = ODS(consistency_check=False)
    with tempfile.TemporaryDirectory() as workdir:
        path = Path(workdir)
        write_control_nc(path, n=1)
        write_cylindrical_nc(path, n=1)
        write_profile_nc(path, n=1, rational_q=(2.0, 3.0))
        # The island overlay is drawn on the flux-surface mesh, which the
        # mapper writes only when asked.
        gpec_ideal(out, str(path), {"modes": [1], "include_geometry": True})
    return out


for _name in (
    "mhd_linear_profile_resonant_flux", "mhd_linear_profile_island_width",
    "mhd_linear_profile_chirikov", "mhd_linear_field_spectrum",
    "mhd_linear_spectrum_b_field_perturbed", "mhd_linear_geometry_island",
):
    SYNTHETIC[_name] = make_gpec_resonant


# ---------------------------------------------------------------------------
# mirnov_spatial_phase -- the packaged 39915 sample has no toroidal array (it
# sits in the 35521-44155 gap, and the field-171 twin is no longer published),
# so the view is built on the shape of the modern outboard fluctuation array:
# one poloidal row at 135/225/315 deg carrying an n=1 band.
# ---------------------------------------------------------------------------
def make_mirnov_toroidal_array(_sample: ODS) -> ODS:
    time = 0.3 + np.arange(4096, dtype=float) / 1.0e6
    ods = ODS()
    ods["dataset_description.data_entry.pulse"] = 45531
    for index, degrees in enumerate((135.0, 225.0, 315.0)):
        probe = f"magnetics.b_field_pol_probe.{index}"
        angle = np.deg2rad(degrees)
        ods[f"{probe}.name"] = f"OutMirnov_{index}"
        ods[f"{probe}.identifier"] = f"OutMirnov_{index}"
        ods[f"{probe}.position.r"] = 0.796
        ods[f"{probe}.position.z"] = 0.0
        ods[f"{probe}.position.phi"] = float(angle)
        ods[f"{probe}.voltage.time"] = time
        ods[f"{probe}.voltage.data"] = np.sin(2 * np.pi * 20_000.0 * (time - 0.3) - angle)
    return ods


SYNTHETIC["mirnov_spatial_phase"] = make_mirnov_toroidal_array
OPTIONS["mirnov_spatial_phase"] = {"frequencies": [20_000.0], "window_size": 512, "preprocess": False}


# ---------------------------------------------------------------------------
# coil_3d_profile_current / coil_3d_spectrum_current -- the packaged VEST 3D
# coil geometry with an n = 2 excitation overlaid, which is how a GPEC run's
# coil currents reach the IDS.
# ---------------------------------------------------------------------------


def make_coil_3d_excitation(_sample: ODS) -> ODS:
    from vaft.machine_mapping.coils_non_axisymmetric import (
        apply_coil_excitation,
        coils_non_axisymmetric,
    )
    from vaft.machine_mapping.coils_non_axisymmetric_geometry import (
        CoilExcitation,
        load_vest_3d_coil_config,
    )

    out = ODS(consistency_check=False)
    coils_non_axisymmetric(out)
    config = load_vest_3d_coil_config()
    excitations = []
    for name, coil_set in config.coil_sets.items():
        angles = np.asarray([
            np.mean(np.unwrap(np.arctan2(
                filament.points_xyz[:, 1], filament.points_xyz[:, 0]
            )))
            for filament in coil_set.filaments
        ])
        excitations.append(
            CoilExcitation(coil_set=name, currents_a=list(1000.0 * np.cos(2.0 * angles)))
        )
    apply_coil_excitation(out, excitations, time_s=[0.0, 0.1])
    return out


for _name in ("coil_3d_profile_current", "coil_3d_spectrum_current"):
    SYNTHETIC[_name] = make_coil_3d_excitation


# ---------------------------------------------------------------------------
# field_line_topology_field_connection_length -- one traced plane written
# through the FLARE mapper, adapted from test/test_field_line_connection_plot.py
# (`traced`). The grid is deliberately not square, so a transposed read fails.
# ---------------------------------------------------------------------------


def make_field_line_plane(_sample: ODS) -> ODS:
    from vaft.machine_mapping.field_line_topology import write_b_field_lines

    grid_r = np.array([1.0, 1.5, 2.0, 2.5])
    grid_z = np.array([-1.0, 0.0])
    r, z = (a.ravel() for a in np.meshgrid(grid_r, grid_z))
    out = ODS()
    write_b_field_lines(
        out, grid_r=grid_r, grid_z=grid_z, starting_r=r, starting_z=z,
        lengths=100.0 * r + z, open_fraction=0.5, time=0.1, phi_deg=30.0,
    )
    return out


SYNTHETIC["field_line_topology_field_connection_length"] = make_field_line_plane


# ---------------------------------------------------------------------------
# gyrokinetics_*: a real CGYRO linear run (the packaged EM fixture) mapped
# with vaft.machine_mapping.gyrokinetics, plus a quasilinear ky-resolved flux block
# of the shape the TGLF mapping writes. turbulent_transport_*: two anomalous
# core_transport models (TGLF and CGYRO) on one radial grid.
# ---------------------------------------------------------------------------
def make_gyrokinetics_local(_sample: ODS) -> ODS:
    from vaft.code.gacode import cgyro
    from vaft.code.gacode.cgyro import collect_cgyro_outputs
    from vaft.machine_mapping.gyrokinetics import gyrokinetics_local_from_cgyro

    from test_cgyro_adapter import tglf_local

    local = cgyro.cgyro_input_from_tglf(tglf_local())
    run = collect_cgyro_outputs(Path(__file__).parent / "data" / "gacode" / "cgyro_linear_48224_r0.7_em")
    out = ODS()
    parameters = cgyro.cgyro_parameters(local, cgyro.CGYROConfig(field_model="em-aperp"))
    gyrokinetics_local_from_cgyro(out, local, run, provenance={"parameters": parameters}, time=0.3)
    ky = np.array([0.2, 0.4, 0.8, 1.6])
    out["gyrokinetics_local.non_linear.binormal_wavevector_norm"] = ky
    out["gyrokinetics_local.non_linear.quasi_linear"] = 1
    for quantity, scale in (("energy", 2.0), ("particles", 0.5)):
        out[f"gyrokinetics_local.non_linear.fluxes_2d_k_x_sum.{quantity}_phi_potential"] = (
            scale * np.outer([1.0, 0.6, 0.3], np.exp(-((ky - 0.6) / 0.4) ** 2)))
    return out


def make_turbulent_transport(_sample: ODS) -> ODS:
    out = ODS()
    rho = np.linspace(0.3, 0.8, 6)
    out["core_transport.ids_properties.homogeneous_time"] = 1
    out["core_transport.time"] = np.array([0.317])
    for m, (code, scale) in enumerate((("TGLF", 1.0), ("CGYRO", 0.4))):
        base = f"core_transport.model.{m}"
        out[f"{base}.identifier.index"] = 6
        out[f"{base}.identifier.name"] = "anomalous"
        out[f"{base}.code.name"] = code
        profile = f"{base}.profiles_1d.0"
        out[f"{profile}.time"] = 0.317
        out[f"{profile}.grid_flux.rho_tor_norm"] = rho
        out[f"{profile}.electrons.energy.flux"] = scale * 1e4 * rho**2
        out[f"{profile}.electrons.particles.flux"] = scale * 1e19 * rho
        out[f"{profile}.ion.0.label"] = "H+"
        out[f"{profile}.ion.0.energy.flux"] = scale * 5e3 * rho**2
        out[f"{profile}.ion.0.particles.flux"] = scale * 1e19 * rho
    return out


# transport_hierarchy_*: one state's classical (-1), Chang-Hinton and NEO (5) and
# TGLF (6) entries, each at its own surfaces, the shape the four mappers write.
def make_transport_hierarchy(_sample: ODS) -> ODS:
    out = ODS()
    out["core_transport.ids_properties.homogeneous_time"] = 0
    dense, neo, tglf = np.linspace(0.1, 0.8, 15), np.linspace(0.2, 0.7, 6), np.linspace(0.2, 0.7, 4)
    entries = (
        (-1, "classical", "vaft.process.transport_state.classical_heat_fluxes", dense, True, 1.0),
        (5, "neoclassical", "vaft.process.transport_state.chang_hinton_heat_flux", dense, False, 2.0),
        (5, "neoclassical", "NEO", neo, True, 3.0),
        (6, "anomalous", "TGLF", tglf, True, 1e3),
    )
    for m, (index, name, code, rho, electrons, scale) in enumerate(entries):
        base = f"core_transport.model.{m}"
        out[f"{base}.identifier.index"] = index
        out[f"{base}.identifier.name"] = name
        out[f"{base}.code.name"] = code
        profile = f"{base}.profiles_1d.0"
        out[f"{profile}.time"] = 0.3
        out[f"{profile}.grid_flux.rho_tor_norm"] = rho
        if electrons:
            out[f"{profile}.electrons.energy.flux"] = scale * np.cos(4.0 * rho)
        out[f"{profile}.ion.0.z_ion"] = 1.0
        out[f"{profile}.ion.0.energy.flux"] = scale * np.sin(5.0 * rho)
    return out


for _name in ("transport_hierarchy_profile_electron_energy_flux",
              "transport_hierarchy_profile_ion_energy_flux", "transport_hierarchy_overview"):
    SYNTHETIC[_name] = make_transport_hierarchy
for _name in ("gyrokinetics_spectrum_growth_rate", "gyrokinetics_spectrum_frequency",
              "gyrokinetics_spectrum_energy_flux", "gyrokinetics_spectrum_particle_flux",
              "gyrokinetics_profile_eigenfunction", "gyrokinetics_overview"):
    SYNTHETIC[_name] = make_gyrokinetics_local
for _name in ("turbulent_transport_profile_energy_flux", "turbulent_transport_profile_particle_flux",
              "turbulent_transport_overview"):
    SYNTHETIC[_name] = make_turbulent_transport
del _name


def make_waves(_sample: ODS) -> ODS:
    out = ODS()
    wave = "waves.coherent_wave.0"
    beam = f"{wave}.beam_tracing.0.beam.0"
    out[f"{beam}.position.r"] = np.array([0.8, 0.7])
    out[f"{beam}.position.z"] = np.array([0.0, 0.05])
    out[f"{beam}.position.phi"] = np.array([0.0, 0.2])
    out[f"{beam}.length"] = np.array([0.0, 0.2])
    out[f"{beam}.wave_vector.n_parallel"] = np.array([0.1, 0.2])
    out[f"{beam}.electrons.power"] = np.array([0.0, 1500.0])
    out[f"{beam}.power_initial"] = 3000.0
    out[f"{wave}.global_quantities.0.power"] = 1500.0
    out[f"{wave}.global_quantities.0.electrons.power_thermal"] = 1500.0
    return out


for _name in ("waves_geometry_poloidal", "waves_geometry_topview", "waves_geometry3d",
              "waves_profile_electron_absorption", "waves_profile_wavevector", "waves_overview_power_budget"):
    SYNTHETIC[_name] = make_waves
del _name
