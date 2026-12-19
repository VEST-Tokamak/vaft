"""Canonical and compatibility machine_mapping namespace for VEST."""

import warnings
from importlib import import_module


_LEGACY_REPLACEMENTS = {
    "VEST_DiamagneticFlux": "vest_diamagnetic_flux",
    "vfit_barometry_dynamic": None,
    "vfit_barometry_static": None,
    "vfit_camera_visible_dynamic": None,
    "vfit_camera_visible_static": None,
    "vfit_charge_exchange": "charge_exchange",
    "vfit_dataset_description": None,
    "vfit_filterscope": "spectrometer_uv",
    "vfit_ion_doppler_spectroscophy": "charge_exchange",
    "vfit_magnetics_dynamic": None,
    "vfit_magnetics_for_shot": "magnetics",
    "vfit_magnetics_static": None,
    "vfit_mirnov_raw_dynamic": None,
    "vfit_pf_active_dynamic": None,
    "vfit_pf_active_for_shot": "pf_active",
    "vfit_pf_active_static": None,
    "vfit_soft_x_rays_dynamic": None,
    "vfit_soft_x_rays_static": None,
    "vfit_tf_dynamic": None,
    "vfit_tf_static": None,
    "vfit_thomson_scattering_dynamic": None,
    "vfit_thomson_scattering_static": None,
    # These remain supported VEST source-policy functions while their canonical
    # physical-data replacements are still to be
    # designed.
    "vfit_PlasmaCurrent": None,
    "vfit_plasma_current": None,
    "vfit_pf": None,
    "vfit_tf_btR": None,
    "vfit_tf_bt_r": None,
    "vfit_tf_current": None,
    "vest_md_channel_definitions": "vest_equilibrium_magnetics_channel_definitions",
    # Pre-rename aliases with a removal milestone (scheduled for removal in vaft 0.11.0, see
    # _LEGACY_REMOVALS below; retirement register L5/L6, #2168).
    "vfit_md": "magnetics.vfit_equilibrium_magnetics",
}

#: Legacy names with a scheduled removal: the warning says when (both are
#: removed in vaft 0.11.0).
_LEGACY_REMOVALS = {
    "vfit_md": "0.11.0",
    "vest_md_channel_definitions": "0.11.0",
}

__all__ = [
    "BT_SIGN_VEST_TO_IMAS",
    "DEFAULT_CONSTRAINT_UNCERTAINTIES",
    "DEFAULT_CONSTRAINT_UNCERTAINTY_VECTOR",
    "IMAS_DISCHARGE_SIGNS",
    "IP_SIGN_VEST_TO_IMAS",
    "DischargeSignContract",
    "SignTransformation",
    "VEST_DiamagneticFlux",
    "apply_default_constraint_uncertainties",
    "equilibrium_orientation_is_resolved",
    "expected_q_sign",
    "sign_transformations",
    "to_imas_discharge_signs",
    "apply_magnetics_uncertainties",
    "apply_pf_active_current_uncertainties",
    "apply_tf_uncertainties",
    "b_field_pol_probe_from_raw_database",
    "barometry_from_raw_database",
    "calibrate_vest_signal",
    "calculate_em_coupling_from_raw_database",
    "CameraFrameSelectionError",
    "camera_visible_from_frame_dir",
    "camera_visible_from_raw_database",
    "dataset_description_from_raw_database",
    "diamagnetic_flux_rogowski_coil_from_raw_database",
    "ec_launchers_from_geometry",
    "ec_launchers_from_raw_database",
    "LHFWPowerProvenance",
    "write_lh_antenna_power",
    "estimate_dark_level",
    "filterscope_from_raw_database",
    "find_valid_frame_interval",
    "flux_loop_from_raw_database",
    "frame_time_ms",
    "get_metadata",
    "impa_from_raw_database",
    "impa_probe_indices",
    "interferometer_94ghz",
    "interferometer_282ghz",
    "ip_rogowski_coil_from_raw_database",
    "IP_INTEGRATOR_CORRECTION_KEY",
    "ip_integrator_correction_record",
    "is_near_black",
    "apply_langmuir_probe_measured_positions",
    "langmuir_probes_from_raw_database",
    "magnetics_from_raw_database",
    "normalize_constraint_uncertainties",
    "parse_frame_selection",
    "pf_active_from_raw_database",
    "pf_geometry_version_for_shot",
    "select_valid_frames",
    "vest_processing_provenance",
    "vest_ec_power",
    "vest_core_profiles_policy",
    "CoreProfilesPolicy",
    "DopplerAcquisition",
    "DopplerCalibration",
    "map_doppler_spectrum",
    "read_doppler_raw",
    "read_doppler_profile",
    "read_doppler_single",
    "resolve_vest_diagnostic",
    "RawField",
    "raw_field_name",
    "raw_sources",
    "resolve_geometry_asset",
    "vfit_soft_x_rays_static",
    "vfit_soft_x_rays_dynamic",
    "soft_x_rays_from_raw_database",
    "soft_x_rays_from_digitizer_csv",
    "narrow_image_storage",
    "save_camera_visible_ods",
    "save_soft_x_rays_ods",
    "hard_x_rays_from_flux_csv",
    "load_hxr_flux_csv",
    "load_hxr_raw_csv",
    "resolve_hxr_time_alignment",
    "tf_from_raw_database",
    "raw_database_info",
    "vfit_barometry_dynamic",
    "vfit_barometry_static",
    "vfit_camera_visible_dynamic",
    "vfit_camera_visible_static",
    "vfit_charge_exchange",
    "vfit_dataset_description",
    "vfit_filterscope",
    "vfit_ion_doppler_spectroscophy",
    "vfit_md",
    "vest_md_channel_definitions",
    "vfit_magnetics_dynamic",
    "vfit_magnetics_for_shot",
    "vfit_magnetics_static",
    "vfit_mirnov_raw_dynamic",
    "vfit_PlasmaCurrent",
    "vfit_plasma_current",
    "vfit_pf",
    "vfit_pf_active_dynamic",
    "vfit_pf_active_for_shot",
    "vfit_pf_active_static",
    "PlasmaWindowChoice",
    "detect_plasma_window",
    "diamagnetic_saturation_report",
    "vest_diamagnetic_flux",
    "vest_diamagnetic_flux_detailed",
    "vest_equilibrium_magnetics_channel_definitions",
    "known_magnetics_faults",
    "magnetics_wiring_for_shot",
    "vfit_tf_btR",
    "vfit_tf_bt_r",
    "vfit_tf_current",
    "vfit_tf_dynamic",
    "vfit_tf_static",
    "vfit_thomson_scattering_dynamic",
    "vfit_thomson_scattering_static",
]

_EXPORT_MAP = {
    "BT_SIGN_VEST_TO_IMAS": (".conventions", "BT_SIGN_VEST_TO_IMAS"),
    "DischargeSignContract": (".conventions", "DischargeSignContract"),
    "IMAS_DISCHARGE_SIGNS": (".conventions", "IMAS_DISCHARGE_SIGNS"),
    "IP_SIGN_VEST_TO_IMAS": (".conventions", "IP_SIGN_VEST_TO_IMAS"),
    "SignTransformation": (".conventions", "SignTransformation"),
    "equilibrium_orientation_is_resolved": (".conventions", "equilibrium_orientation_is_resolved"),
    "expected_q_sign": (".conventions", "expected_q_sign"),
    "sign_transformations": (".conventions", "sign_transformations"),
    "to_imas_discharge_signs": (".conventions", "to_imas_discharge_signs"),
    "DEFAULT_CONSTRAINT_UNCERTAINTIES": (".utils", "DEFAULT_CONSTRAINT_UNCERTAINTIES"),
    "DEFAULT_CONSTRAINT_UNCERTAINTY_VECTOR": (".utils", "DEFAULT_CONSTRAINT_UNCERTAINTY_VECTOR"),
    "VEST_DiamagneticFlux": (".magnetics", "VEST_DiamagneticFlux"),
    "apply_default_constraint_uncertainties": (".utils", "apply_default_constraint_uncertainties"),
    "apply_magnetics_uncertainties": (".utils", "apply_magnetics_uncertainties"),
    "apply_pf_active_current_uncertainties": (".utils", "apply_pf_active_current_uncertainties"),
    "apply_tf_uncertainties": (".utils", "apply_tf_uncertainties"),
    "b_field_pol_probe_from_raw_database": (".magnetics", "b_field_pol_probe_from_raw_database"),
    "barometry_from_raw_database": (".barometry", "barometry_from_raw_database"),
    "calculate_em_coupling_from_raw_database": (".em_coupling", "calculate_em_coupling_from_raw_database"),
    "calibrate_vest_signal": (".utils", "calibrate_vest_signal"),
    "CameraFrameSelectionError": (".camera_visible", "CameraFrameSelectionError"),
    "camera_visible_from_frame_dir": (".camera_visible", "camera_visible_from_frame_dir"),
    "camera_visible_from_raw_database": (".camera_visible", "camera_visible_from_raw_database"),
    "estimate_dark_level": (".camera_visible", "estimate_dark_level"),
    "find_valid_frame_interval": (".camera_visible", "find_valid_frame_interval"),
    "parse_frame_selection": (".camera_visible", "parse_frame_selection"),
    "select_valid_frames": (".camera_visible", "select_valid_frames"),
    "frame_time_ms": (".camera_visible", "frame_time_ms"),
    "is_near_black": (".camera_visible", "is_near_black"),
    "narrow_image_storage": (".camera_visible", "narrow_image_storage"),
    "save_camera_visible_ods": (".camera_visible", "save_camera_visible_ods"),
    "vfit_camera_visible_dynamic": (".camera_visible", "vfit_camera_visible_dynamic"),
    "vfit_camera_visible_static": (".camera_visible", "vfit_camera_visible_static"),
    "dataset_description_from_raw_database": (".dataset_description", "dataset_description_from_raw_database"),
    "diamagnetic_flux_rogowski_coil_from_raw_database": (".magnetics", "diamagnetic_flux_rogowski_coil_from_raw_database"),
    "ec_launchers_from_geometry": (".ec_launchers", "ec_launchers_from_geometry"),
    "ec_launchers_from_raw_database": (".ec_launchers", "ec_launchers_from_raw_database"),
    "LHFWPowerProvenance": (".lh_antennas", "LHFWPowerProvenance"),
    "write_lh_antenna_power": (".lh_antennas", "write_lh_antenna_power"),
    "filterscope_from_raw_database": (".spectrometer_uv", "filterscope_from_raw_database"),
    "flux_loop_from_raw_database": (".magnetics", "flux_loop_from_raw_database"),
    "get_metadata": (".utils", "get_metadata"),
    "impa_from_raw_database": (".impa", "impa_from_raw_database"),
    "impa_probe_indices": (".impa", "impa_probe_indices"),
    "interferometer_94ghz": (".interferometer", "interferometer_94ghz"),
    "interferometer_282ghz": (".interferometer", "interferometer_282ghz"),
    "ip_rogowski_coil_from_raw_database": (".magnetics", "ip_rogowski_coil_from_raw_database"),
    "IP_INTEGRATOR_CORRECTION_KEY": (".magnetics", "IP_INTEGRATOR_CORRECTION_KEY"),
    "ip_integrator_correction_record": (".magnetics", "ip_integrator_correction_record"),
    "apply_langmuir_probe_measured_positions": (".langmuir_probes", "apply_langmuir_probe_measured_positions"),
    "langmuir_probes_from_raw_database": (".langmuir_probes", "langmuir_probes_from_raw_database"),
    "magnetics_from_raw_database": (".magnetics", "magnetics_from_raw_database"),
    "normalize_constraint_uncertainties": (".utils", "normalize_constraint_uncertainties"),
    "pf_active_from_raw_database": (".pf_active", "pf_active_from_raw_database"),
    "pf_geometry_version_for_shot": (".pf_active", "pf_geometry_version_for_shot"),
    "vest_processing_provenance": (".provenance", "vest_processing_provenance"),
    "vest_ec_power": (".ec_launchers", "vest_ec_power"),
    "vest_core_profiles_policy": (".core_profiles", "vest_core_profiles_policy"),
    "CoreProfilesPolicy": (".core_profiles", "CoreProfilesPolicy"),
    "raw_database_info": (".utils", "raw_database_info"),
    "resolve_vest_diagnostic": (".utils", "resolve_vest_diagnostic"),
    "RawField": (".raw_daq_sources", "RawField"),
    "raw_field_name": (".raw_daq_sources", "raw_field_name"),
    "raw_sources": (".raw_daq_sources", "raw_sources"),
    "DopplerAcquisition": (".charge_exchange", "DopplerAcquisition"),
    "DopplerCalibration": (".charge_exchange", "DopplerCalibration"),
    "map_doppler_spectrum": (".charge_exchange", "map_doppler_spectrum"),
    "read_doppler_raw": (".charge_exchange", "read_doppler_raw"),
    "read_doppler_profile": (".charge_exchange", "read_doppler_profile"),
    "read_doppler_single": (".charge_exchange", "read_doppler_single"),
    "resolve_geometry_asset": (".pf_active", "resolve_geometry_asset"),
    "vfit_soft_x_rays_static": (".soft_x_rays", "vfit_soft_x_rays_static"),
    "vfit_soft_x_rays_dynamic": (".soft_x_rays", "vfit_soft_x_rays_dynamic"),
    "soft_x_rays_from_raw_database": (".soft_x_rays", "soft_x_rays_from_raw_database"),
    "soft_x_rays_from_digitizer_csv": (".soft_x_rays", "soft_x_rays_from_digitizer_csv"),
    "save_soft_x_rays_ods": (".soft_x_rays", "save_soft_x_rays_ods"),
    "hard_x_rays_from_flux_csv": (".hard_x_rays", "hard_x_rays_from_flux_csv"),
    "load_hxr_flux_csv": (".hard_x_rays", "load_hxr_flux_csv"),
    "load_hxr_raw_csv": (".hard_x_rays", "load_hxr_raw_csv"),
    "resolve_hxr_time_alignment": (".hard_x_rays", "resolve_hxr_time_alignment"),
    "tf_from_raw_database": (".tf", "tf_from_raw_database"),
    "vfit_barometry_dynamic": (".barometry", "vfit_barometry_dynamic"),
    "vfit_barometry_static": (".barometry", "vfit_barometry_static"),
    "vfit_charge_exchange": (".charge_exchange", "vfit_charge_exchange"),
    "vfit_dataset_description": (".dataset_description", "vfit_dataset_description"),
    "vfit_filterscope": (".spectrometer_uv", "vfit_filterscope"),
    "vfit_ion_doppler_spectroscophy": (".charge_exchange", "vfit_ion_doppler_spectroscophy"),
    "vfit_md": (".magnetics", "vfit_equilibrium_magnetics"),
    "vest_md_channel_definitions": (".magnetics", "vest_equilibrium_magnetics_channel_definitions"),
    "vfit_magnetics_dynamic": (".magnetics", "vfit_magnetics_dynamic"),
    "vfit_magnetics_for_shot": (".magnetics", "vfit_magnetics_for_shot"),
    "vfit_magnetics_static": (".magnetics", "vfit_magnetics_static"),
    "vfit_mirnov_raw_dynamic": (".magnetics", "vfit_mirnov_raw_dynamic"),
    "vfit_PlasmaCurrent": (".magnetics", "vfit_PlasmaCurrent"),
    "vfit_plasma_current": (".magnetics", "vfit_plasma_current"),
    "vfit_pf": (".pf_active", "vfit_pf"),
    "vfit_pf_active_dynamic": (".pf_active", "vfit_pf_active_dynamic"),
    "vfit_pf_active_for_shot": (".pf_active", "vfit_pf_active_for_shot"),
    "vfit_pf_active_static": (".pf_active", "vfit_pf_active_static"),
    "PlasmaWindowChoice": (".magnetics", "PlasmaWindowChoice"),
    "detect_plasma_window": (".magnetics", "detect_plasma_window"),
    "vest_diamagnetic_flux": (".magnetics", "vest_diamagnetic_flux"),
    "vest_diamagnetic_flux_detailed": (".magnetics", "vest_diamagnetic_flux_detailed"),
    "diamagnetic_saturation_report": (".magnetics", "diamagnetic_saturation_report"),
    "vest_equilibrium_magnetics_channel_definitions": (".magnetics", "vest_equilibrium_magnetics_channel_definitions"),
    "known_magnetics_faults": (".magnetics", "known_magnetics_faults"),
    "magnetics_wiring_for_shot": (".magnetics", "magnetics_wiring_for_shot"),
    "vfit_tf_btR": (".tf", "vfit_tf_btR"),
    "vfit_tf_bt_r": (".tf", "vfit_tf_bt_r"),
    "vfit_tf_current": (".tf", "vfit_tf_current"),
    "vfit_tf_dynamic": (".tf", "vfit_tf_dynamic"),
    "vfit_tf_static": (".tf", "vfit_tf_static"),
    "vfit_thomson_scattering_dynamic": (".thomson_scattering", "vfit_thomson_scattering_dynamic"),
    "vfit_thomson_scattering_static": (".thomson_scattering", "vfit_thomson_scattering_static"),
}

_LEGACY_EXPORT_MAP = {
    name: _EXPORT_MAP.pop(name) for name in _LEGACY_REPLACEMENTS
}
__all__ = [name for name in __all__ if name in _EXPORT_MAP]

# Canonical IDS entry points whose function name equals their module name.
# These are deliberately NOT exported from the package: a module's __getattr__
# only runs when normal lookup fails, so once anything imports the submodule
# the module object is bound here and would shadow the function -- silently,
# and depending only on which import happened first.  `vaft.machine_mapping.tf`
# therefore means the tf *module*, always; import the entry point explicitly.
_ENTRYPOINT_MODULES = frozenset(
    {
        "barometry",
        "camera_visible",
        "charge_exchange",
        "coils_non_axisymmetric",
        "dataset_description",
        "ec_launchers",
        "em_coupling",
        "equilibrium",
        "filterscope",
        "gpec_ideal",
        "hard_x_rays",
        "impa",
        "interferometer",
        "langmuir_probes",
        "lh_antennas",
        "magnetics",
        "mhd_linear",
        "pf_active",
        "pf_passive",
        "pulse_schedule",
        "soft_x_rays",
        "spectrometer_uv",
        "summary",
        "tf",
        "thomson_scattering",
        "wall",
    }
)

_collisions = set(_EXPORT_MAP) & _ENTRYPOINT_MODULES
assert not _collisions, (
    f"machine_mapping: {sorted(_collisions)} are both lazily exported and "
    "entry-point submodules; a submodule import would silently shadow the "
    "export. Remove them from _EXPORT_MAP."
)


#: Names removed outright, with where their behaviour went: a caller gets the
#: pointer, not a bare AttributeError.
_REMOVED_EXPORTS = {
    "vfit_plasma_mgods_startend": (
        "removed with evidence schema 3 (#409): the plasma window is "
        "vaft.omas.plasma_timing.plasma_timing(ods).window on an ODS, or "
        "vaft.machine_mapping.detect_plasma_window on raw arrays"
    ),
    "vfit_plasmaMGods_startend": (
        "removed with evidence schema 3 (#409): the plasma window is "
        "vaft.omas.plasma_timing.plasma_timing(ods).window on an ODS, or "
        "vaft.machine_mapping.detect_plasma_window on raw arrays"
    ),
}


def __getattr__(name: str):
    if name in _REMOVED_EXPORTS:
        raise AttributeError(f"vaft.machine_mapping.{name} was {_REMOVED_EXPORTS[name]}")
    if name in _EXPORT_MAP:
        module_name, attribute = _EXPORT_MAP[name]
    elif name in _LEGACY_EXPORT_MAP:
        replacement = _LEGACY_REPLACEMENTS[name]
        guidance = (
            f" use vaft.machine_mapping.{replacement}() instead."
            if replacement is not None
            else " import it from its diagnostic module while migration is in progress."
        )
        if name in _LEGACY_REMOVALS:
            guidance += f" It will be removed in vaft {_LEGACY_REMOVALS[name]}."
        warnings.warn(
            f"vaft.machine_mapping.{name} is a legacy compatibility API;{guidance}",
            DeprecationWarning,
            stacklevel=2,
        )
        module_name, attribute = _LEGACY_EXPORT_MAP[name]
    elif name in _ENTRYPOINT_MODULES:
        raise AttributeError(
            f"vaft.machine_mapping.{name} is the {name} submodule, not the mapping "
            f"entry point. Import it explicitly: "
            f"from vaft.machine_mapping.{name} import {name}"
        )
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(module_name, __name__)
    value = getattr(module, attribute)
    globals()[name] = value
    return value


def __dir__():
    return sorted(list(globals().keys()) + __all__)
