"""Every public processing function documents itself under the process docstring contract.

The contract is parsed by :mod:`vaft.process._docstring` and its structural
half -- parameters match the signature and carry units, there is a Returns
with units, Applicability declares a machine scope -- is checked by the
catalog itself, so a function's ``conforming`` flag means the same thing on
the documentation site as it does here.  This file adds the half that is
physics judgement rather than parseable content: which functions need no
Provenance because they are pure numerics, which are multi-stage and must
list their Processing steps, which change the processing state and must say
so, and which are convention-sensitive.

``PENDING`` names the submodules not yet brought under the contract.  A
submodule is removed from it when it conforms, and a test below refuses to let a
module leave early or stay once it conforms, so the split is enforceable
rather than aspirational.
"""

from __future__ import annotations

import pytest

import vaft.process
from vaft.process import catalog
from vaft.process._docstring import (
    CUSTOM_SECTIONS,
    MACHINE_INDEPENDENT,
    SECTION_VOCABULARY,
    VEST_SPECIFIC,
)

#: Submodules whose functions are not yet documented under the contract.
#: Every submodule is now under the contract, so PENDING is empty and the
#: gate below holds it that way: a module that stops conforming fails.
PENDING: frozenset[str] = frozenset()

#: Pure numerics and bookkeeping: no source adds anything.
DEFINITIONAL = frozenset({
    # machine_mesh: geometry on a triangle mesh -- no source adds anything
    "merge_meshes",
    "transform_mesh",
    "toroidal_section",
    "line_average_density",
    "linear_baseline",
    "quadratic_baseline",
    "exp_baseline",
    "describe_time_grid",
    "detrend_moving_average",
    "butterworth_lowpass",
    "butterworth_highpass",
    "butterworth_bandpass",
    "fir_filter",
    "fir_filter_coefficients",
    "apply_fir_filter",
    "is_signal_active",
    "signal_on_offset",
    "process_signal",
    "time_derivative",
    # Containment in the LCFS outline, or the flux threshold where there is none.
    "plasma_cell_weights",
    # one harmonic's sector currents, the inverse of toroidal_mode_decomposition
    "phased_sector_currents",
    "filter_dataframe",
    "log_transform",
    "analyze_significance",
    "compute_metrics",
    "get_residuals",
    "get_correlation_matrix",
    "get_individual_correlations",
    "confinement_time_histogram",
    # profile / atomic: pure numerics, bookkeeping, or synthetic constructions;
    # the mappers are a definition (normalize psi, derive rho_tor from q), not a ported method
    "equilibrium_mapping_thomson_scattering",
    "equilibrium_mapping_charge_exchange",
    "export_electron_profile_txt",
    "core_profiles_from_eq",
    "core_profiles_from_eq_ratio",
    # transport_state: readiness, identity and config bookkeeping; the
    # physics they gate lives in the GACODE adapters they call.
    "assess_tglf_readiness",
    "assess_neo_readiness",
    "run_identity",
    "physics_parameters",
    # transport_state: the resolved profile's species list read as a
    # canonical state -- a representation change, no physics of its own.
    "transport_species_state",
    # Signed sums and magnitude shares of fluxes the models already computed.
    "transport_partition",
    # A comparison of two solver inputs, no physics of its own.
    "inferred_ti_supported",
    # Deleting a sum-over-species leaf from a slice that has no ion species is
    # what the leaf means, not a method borrowed from anywhere.
    "strip_electron_only_pressure",
    # impurity: constructors and the provenance-record grammar --
    # validation and bookkeeping; the algebra they feed is vaft.formula.impurity.
    "composition_from_fractions",
    # mhd_stability: sign intervals of a sampled profile -- pure numerics.
    "criterion_intervals",
    "composition_from_model",
    "composition_record_origin",
    "composition_record_text",
    "compute_time_match_atol",
    "find_time_match_index",
    "normalize_atomic_symbol",
    "integrate_emissivity_profile",
    # line_of_sight: a sparse matrix product
    "project_emissivity",
    # ml: dataset assembly, hashing, metrics, a quantile and dispatch -- bookkeeping
    "build_dataset",
    "calibrate_threshold",
    "dataset_fingerprint",
    "evaluate_model",
    "load_dataset",
    "load_model",
    "load_model_bundle",
    "predict",
    "register_architecture",
    "register_augmentation",
    "register_loss",
    "save_dataset",
    # q_profile_context: connected |s| < threshold intervals -- pure geometry.
    "low_shear_regions",
    # mhd_stability: reading the atlas tables -- bookkeeping.
    "load_stability_atlas",
    # ntv_coil_response: phasors and the probe set -- pure bookkeeping.
    "coil_phasors",
    "quadratic_probe_design",
    "quadratic_torque",
})

#: Multi-stage routines: the order of operations decides what the output means.
PIPELINE = frozenset({
    # camera_geometry: PnP (+ LM refine), or offset-and-pose joint fit
    "solve_camera_pose",
    # gyrokinetics: peaks -> periods -> peak lag -> correlation lag -> verdict;
    # initial guess -> integrate -> log residual -> least squares
    "predator_prey_cycle_metrics",
    "fit_predator_prey_model",
    # ordering_state: inputs -> v_A, eta -> ratios; gradients -> gyroradii,
    # collision times -> Knudsen, magnetization, collisionality; columns -> rows
    "global_ordering_quantities",
    "time_history_ordering_quantities",
    "profile_ordering_quantities",
    "ordering_table",
    "ordering_margins",
    # equilibrium slice by time -> core_profiles by time -> means -> builders
    "ordering_inputs_from_ods",
    # mode_frequency: resolve q = m/n -> rotation at the root -> bracket in time
    "mode_frequency_tracks",
    # ntv_coil_response: probes -> Q; expected -> tolerance -> per-kind check;
    # drop failed -> compare -> status; generalized eigen -> scale; grid -> polish
    "ntv_operating_space",
    "hermitian_torque_matrix",
    "quadratic_invariance_checks",
    "qualify_torque_matrix",
    "fit_inhomogeneous_torque",
    "two_group_phase_extrema",
    "budgeted_torque_extrema",
    "fixed_amplitude_phase_extrema",
    # coil_operating_space: ratio against group 0 -> wrapped phase, NaN at A = 0
    "relative_coil_coordinates",
    # resonant_coil_response: set aside failed -> compare -> status; stack ->
    # lstsq -> SVD; eigvec at mu -> bisect; reduce per window -> model rows
    "qualify_response_operator",
    "match_resonant_target",
    "constrained_window_extremum",
    "resonant_operating_space",
    # local_mhd_criteria: trace -> averages -> derivatives -> indices;
    # read and convert the slice; interpolate -> differences -> implied H
    "mercier_ggj_profile",
    "mercier_ggj_from_ods",
    "interchange_comparison",
    "flux_surface_curvature",
    "curvature_map",
    "s_alpha_profile",
    "s_alpha_from_ods",
    # resistive_zeff: smooth -> balance -> resistance; sigma -> power -> R_p;
    # match -> scan -> minimise; nominal -> perturbed re-fits
    "smooth_local_polynomial",
    "observed_resistance",
    "model_resistance",
    "infer_resistive_zeff",
    "per_slice_resistive_zeff",
    "resistive_zeff_sensitivity",
    # transport_state: times -> Ti hierarchy -> geometry -> composition/convert
    "resolve_transport_state",
    # transport_state: canonical species -> projection -> projected profile
    "project_transport_state",
    # impurity: match time -> choose by precedence -> close at Z_eff -> reduce
    "resolve_impurity_composition",
    # impurity: ADF11 states -> moments -> S1/S2 -> one scale -> check
    "resolve_radial_composition",
    "populate_radial_impurity_profiles",
    # impurity (Lane L PR 5): main ion -> lumped charge at the surface -> densities
    "surface_composition_profile",
    # species: match -> nuclide/charge/population per ion -> state
    "species_state_from_core_profiles",
    "project_species_state",
    # kinetic_closure: v_c -> tau_s -> n_f, W_f -> p_f; slice -> composition -> pressures
    "fast_ion_slowing_down_estimate",
    "infer_kinetic_closure",
    # zeff_projection: R_p of the profile -> root / Lane Z's window objective
    "project_zeff_profile_to_resistive_scalar",
    "project_window_to_resistive_scalar",
    # impurity: match -> keep main ion -> dilute -> write species -> zeff
    "populate_impurity_profiles",
    # profile_gradient: slice -> coordinates -> differentiate -> chain rule -> scale -> place
    "radial_coordinate_map",
    "profile_gradient",
    # nbi: optical depth -> survival and birth -> shine-through -> power bookkeeping
    "neutral_beam_attenuation_along_path",
    # equilibrium / magnetic_island / line_of_sight / soft_x_rays:
    # map -> island -> emissivity -> chord integral
    "straight_field_line_map",
    "magnetic_island_topology",
    "build_line_integral_operator",
    "synthetic_island_soft_x_rays",
    # profile (V4/D-05): window, fit, accept-or-fall-back
    "pedestal_top",
    # profile (#2335): mask, multi-start fit, descriptors + covariance, qualify, status
    "characterize_pedestal",
    # profile: grid -> shapes -> normalization -> closure -> residuals
    "generate_synthetic_kinetic_profiles",
    # magnetics / electromagnetics / fluctuation
    "analyze_fluctuation_spectrum",
    "b_field_pol_probe_field",
    "flux_loop_flux",
    "mirnov_preprocess_signal",
    "rogowski_coil_ip",
    "rogowski_coil_quench_step_removal",
    "toroidal_mode_analysis",
    "toroidal_phase_fit_at_time",
    "vest_equilibrium_magnetics_detailed",
    "vest_flux_loop_flux_from_voltage",
    "vest_flux_loop_legacy",
    # impa
    "find_tf_calibration_window",
    "fit_impa_geometry",
    "impa_calibrate_signals",
    "legacy_impa_compensation",
    "legacy_impa_position",
    "process_impa",
    # soft_x_rays / langmuir
    "process_triple_probe",
    "sxr_band_signals",
    "sxr_electron_temperature",
    # equilibrium
    "calculate_q_profile_from_psi",
    "calculate_reconstructed_diamagnetic_flux",
    "convert_cocos",
    "derive_global_descriptors",
    "derive_radial_coordinates",
    "fit_miller_sequence",
    "fit_miller_surface",
    "flux_surface_quantities",
    "prepare_boundary_for_shafranov",
    "psi_to_radial",
    "psi_to_rz",
    "solve_solovev_constraints",
    "solovev_example",
    "solve_guazzotto_freidberg",
    "guazzotto_freidberg_parameters",
    "guazzotto_freidberg_to_equilibrium",
    "derive_current_moments",
    "fit_solovev",
    "fit_mxh_chebyshev",
    "connection_length_map",
    "ejiri_mirror_geometry",
    "romero_flux_balance",
    "integrate_romero_closure",
    "trace_field_line",
    # cocos
    "identify_flux_exponent",
    "identify_convention",
    "cocos_consistency_signs",
    # onset / wall_modes
    "active_window",
    "allocate_per_segment",
    "build_wall_mode_basis",
    "principal_pulse_onset",
    "robust_peak",
    "segment_eigenmodes",
    "sustained_excess_onset",
    "zero_crossing_after_excursion",
    "repair_clipped_interval",
    "vest_coil_current_noise_reduction",
    "anti_alias_filter",
    "resample_to_time",
    "process_signal",
    "subtract_baseline",
    "signal_on_offset",
    "time_derivative",
    "filter_dataframe",
    "generate_core_profiles_history_dataframe",
    "perform_ols_regression",
    "compute_metrics",
    # profile / atomic
    "fit_ti_te_ratio",
    "equilibrium_mapping_thomson_scattering",
    "equilibrium_mapping_charge_exchange",
    "profile_fitting_thomson_scattering",
    "profile_fitting_charge_exchange",
    "core_profiles",
    "core_profiles_from_eq",
    "core_profiles_from_eq_ratio",
    "integrate_emissivity_profile",
    "compute_line_radiation_power_series",

    # fluctuation / transients: common grid then Welch; floor, runs, path;
    # crossings then rate; trend, window, noise, threshold
    "cross_spectrum",
    "cross_spectrogram",
    "cross_spectral_matrix",
    "coherent_components",
    "track_dominant_frequency",
    "current_quench",
    "current_spike",
    # camera_fluctuation
    "mhd_band_power",
    "normalize_by_local_emission",
    "pixelwise_spectrogram",
    "subtract_temporal_background",
    # ml: the order decides leakage (split before window) and trust (hash before load)
    "fetch_model",
    "resolve_model",
    "save_model_bundle",
    "split_groups",
    "train_model",
    "window_dataset",
    # q_profile_context: |q| -> radius and shear -> landmarks and shape ->
    # rational crossings and pairs -> low-shear regions -> enclosed pressure
    "core_q_context_from_profiles",
    "core_q_context",
    # mhd_stability: ideal W_t -> per-slice Delta'_max -> local criteria -> counts
    "stability_atlas_populations",
})

#: Routines whose output sits at a different place in the processing chain
#: from their input, and must say so in Input/Output semantics.  Sub-issues
#: C and D add the equilibrium mappers, the profile fitters and the
#: reconstructions.
STATEFUL = frozenset({
    "s_alpha_from_ods",
    # local_mhd_criteria: ODS equilibrium in, raw indices out (no QA cut)
    "mercier_ggj_from_ods",
    # soft_x_rays: prescribed island -> synthetic chord signal
    "synthetic_island_soft_x_rays",
    # wall_modes: element space <-> mode space
    "combined_operators",
    "project",
    "reconstruct",
    "reduce_response",
    "reduced_operators",
    "solve_reduced_eddy",
    "repair_clipped_interval",
    # profile / atomic: measured -> mapped -> fitted -> stored; reconstructed -> synthetic
    "equilibrium_mapping_thomson_scattering",
    "equilibrium_mapping_charge_exchange",
    "profile_fitting_thomson_scattering",
    "profile_fitting_charge_exchange",
    "core_profiles",
    "core_profiles_from_eq",
    "core_profiles_from_eq_ratio",
    "compute_line_radiation_power_series",
    # profile: equilibrium + assumptions -> synthetic; synthetic -> stored slice
    "generate_synthetic_kinetic_profiles",
    "write_synthetic_core_profiles",

    # camera_fluctuation: power and frames arrive on different time bases
    "normalize_by_local_emission",
    # ml: record-level samples -> windows
    "window_dataset",
    # impurity: an electron-only or H+ slice -> an explicit, labelled species list
    "populate_impurity_profiles",
    "populate_radial_impurity_profiles",
    "surface_composition_profile",
    # species: a core_profiles slice -> canonical components
    "species_state_from_core_profiles",
    # kinetic_closure: a fitted slice -> derived kinetic densities and pressures
    "infer_kinetic_closure",
})

#: Sign, phase, coordinate or normalisation choices change the number.
CONVENTION_SENSITIVE = frozenset({
    # machine_mesh: component matching, rotation handedness, cut side,
    # GGD index base and coordinate identifiers, VTK units
    "merge_meshes", "transform_mesh", "toroidal_section",
    "write_wall_description_ggd", "read_wall_description_ggd", "write_vtk_polydata",
    # camera_geometry: which frame the clicked points were taken in
    "solve_camera_pose",
    # Hamada harmonics are not a fixed-phi section until zeta is shifted by q(theta_H - theta_PEST)
    "spectral_field_on_mesh",
    # profile: rho_tor_norm is never sqrt(psi_N); psi_N normalised by the
    # slice's own ends or the matched equilibrium's axis/boundary flux
    "equilibrium_rho_tor_norm_table", "map_rho_tor_profile_to_rz",
    "core_profiles_grid_coordinate",
    # profile/perturbation: V tabulated on the toroidal radius, never
    # the sqrt(psi_N) proxy; phase = arg(Phi_res), m takes the sign of q
    "volume_weights_on_grid", "equilibrium_volume_weights", "resonant_table",
    # signal_processing: zero-phase, so no filtered waveform lags another
    "apply_fir_filter",
    # gyrokinetics: |phi|^2 is a proxy, ky = 0 is zonal, positive lag = zonal
    # after turbulence, c1/c2 carry the intensity normalisation
    "zonal_turbulence_intensity",
    "zonal_shear_proxy",
    "predator_prey_cycle_metrics",
    "fit_predator_prey_model",
    # S and tau ratios on a, n_i = n_e, v_t = sqrt(T/m), L_T on r in metres
    "global_ordering_quantities",
    "time_history_ordering_quantities",
    "profile_ordering_quantities",
    # vacuum b0 r0/R0, r = rho_tor_norm a, cross-section means, beta_tor fraction
    "ordering_inputs_from_ods",
    # dRsep = R_lower - R_upper at the axis height (DIII-D/EFIT sign), EFIT
    # DRSEP in cm aligned only for SNT/SNB/DN
    "separatrix_balance_series", "native_efit_d_r_sep",
    "trace_guiding_center", "particle_to_guiding_center", "analyze_particle_orbit",
    "mirror_particle_field", "toroidal_particle_field",
    # COCOS source profiles versus full-weber Green response orientation.
    "fit_free_boundary_coils",
    # resistive_zeff: Romero's full-Wb V = -dpsi/dt, not Ejima's;
    # the parallel (not perpendicular) Spitzer coefficient; <J.B>, not j_tor
    "observed_resistance",
    "parallel_conductivity",
    "model_resistance",
    # transport_state: a positive flux runs down the gradient, as the TGLF/NEO mappers
    "classical_heat_fluxes",
    # transport_state: Chang-Hinton on NEO's collisionality, main-ion and B_unit conventions
    "chang_hinton_heat_flux",
    # transport_state: a run surface's input must not depend on the gap fill
    "inferred_ti_supported",
    # profile_gradient: midplane r_minor (not the contour half-width), the
    # reference length's definition, and each code's gradient normalization
    "radial_coordinate_map",
    "radial_coordinate_map_from_arrays",
    "resolve_reference_length",
    "resolve_convention",
    "profile_gradient",
    "dominant_mode",
    "finite_width_delta",
    "jump_width",
    "shielded_field",
    "lab_to_straight_field_line",
    "straight_field_line_tables",
    # the PEST angle's origin and direction, the island's width and
    # helicity, |q| resonance, the chord grid's cell convention
    "straight_field_line_angle_on_grid",
    "straight_field_line_map",
    # V5P / C-44: which straight-field-line angle, and whose toroidal partner
    "pest_angle_from_jacobian_angle",
    "equilibrium_safety_factor",
    "resolve_rational_surface",
    # |q| = |m/n| resonance; rho_tor_norm never rebuilt from psi_norm
    "rational_surfaces",
    # |q| = |m/n|, f_pred keeps the sign of n and of the stored rotation,
    # a velocity divided by R_out of the surface (never R_axis)
    "mode_frequency_tracks",
    # c_k = A_k exp(+i phi_k) and T = c^H Q c fix the sign of every Im Q_ij;
    # torques stay signed
    "coil_phasors",
    "quadratic_probe_design",
    "ntv_operating_space",
    "hermitian_torque_matrix",
    "quadratic_torque",
    "quadratic_invariance_checks",
    "qualify_torque_matrix",
    "fit_inhomogeneous_torque",
    "two_group_phase_extrema",
    "budgeted_torque_extrema",
    "fixed_amplitude_phase_extrema",
    # I_k = A cos(n phi_k + delta), relative phase of group g minus group 0
    "relative_coil_coordinates",
    # Phi = H conj(c) (GPEC's exp(-i n phi) coefficient); Q = conj(H^H W H)
    "resonant_response_operator",
    "qualify_response_operator",
    "window_weights",
    "match_resonant_target",
    "constrained_window_extremum",
    "resonant_operating_space",
    # DCON's sign (D_I < 0 stable), chi increasing outward, |F|, |q|
    "mercier_ggj_profile",
    "mercier_ggj_from_ods",
    "interchange_comparison",
    "flux_surface_curvature",
    "curvature_map",
    "s_alpha_profile",
    "s_alpha_from_ods",
    "magnetic_island_topology",
    "island_emissivity",
    "build_line_integral_operator",
    "clip_segment_to_polygon",
    "cocos_field_scales",
    "identify_flux_exponent_from_q",
    "resonant_delta",
    "resonant_geometric_factor",
    "align_surfaces_by_q",
    "composite_drive_at_q",
    "helical_phase_sweep",
    "q_composite_table",
    "reduce_delta_e",
    # perturbation: the resonant reductions state their radial window
    # convention and their tesla-not-gauss unit choice.
    "chirikov",
    "edge_overlap_metric",
    "energy_norm_matrix",
    "critical_island_width",
    "group_coincident_islands",
    "island_overlap_width",
    "island_pairs",
    "penetration_ratio",
    "reduce_resonant",
    "resonant_metrics",
    "resonant_windows",
    "rms_resonant_field",
    # field_line_topology: the node order a FLARE mesh lays its values
    # out in, the direction normalized flux increases, the angle alphaS is
    # measured from, and that the proxy is a density whose measure -- never
    # whose factor -- is the cell area.
    "toroidal_surface_cell_areas",
    "toroidal_surface_node_areas",
    "upstream_flux_weight",
    "incidence_factor",
    "connection_length_weight",
    "footprint_heat_load_proxy",
    "footprint_incident_total",
    "reduce_traced_directions",
    "target_incident_fractions",
    # perturbation (D-06): which reconstruction a stored harmonic belongs to.
    "toroidal_phase_audit",

    # profile (V4/D-05): the position is in the declared radial coordinate
    # and is never converted
    "pedestal_top",
    # profile (#2335): Groebner full width, top = x_c - Delta/2, foot = x_c + Delta/2,
    # positions in the declared coordinate with the LCFS at one
    "characterize_pedestal",
    # profile: analytic plasma states are defined in psi_norm with
    # full-width barriers, and the projection relies on the COCOS-free ratio
    "analytic_hmode_itb_state",
    "analytic_hmode_state",
    "analytic_itb_state",
    "analytic_lmode_state",
    "compose_analytic_profile",
    "compose_plasma_state",
    "evaluate_analytic_profile",
    "evaluate_plasma_state",
    "project_flux_function",
    "project_plasma_state",
    # profile: psi_norm of the source equilibrium, rho_tor from q, psi in
    # Wb / COCOS 11 only when the convention fixes it, the declared average chord
    "generate_synthetic_kinetic_profiles",
    "spec_from_plasma_state",
    "write_synthetic_core_profiles",
    # magnetics / electromagnetics / fluctuation: integration sign,
    # shot-era baselines, per-unit-current responses, and the toroidal mode-number
    # entry points harmonized under standard right-handed coordinates
    "analyze_fluctuation_spectrum",
    "b_field_pol_probe_field",
    "calc_grid",
    "compute_band_power",
    "compute_br_bz_phi",
    "compute_impedance_matrices",
    "compute_mutual_passive_active",
    "compute_point_response_matrices",
    "compute_psd",
    "compute_response_matrix",
    "compute_response_vector",
    "compute_spectrogram",
    "compute_vacuum_fields_1d",
    "find_spectral_break",
    "fit_power_law_spectrum",
    "flux_loop_flux",
    "magnetics_sensor_centre",
    "magnetics_sensor_poloidal_angle",
    "mirnov_preprocess_signal",
    "mirnov_spectrogram",
    "rogowski_coil_ip",
    "rogowski_coil_leak_inverse",
    "rogowski_coil_quench_step_removal",
    "solve_eddy_currents",
    "toroidal_mode_analysis",
    "toroidal_phase_fit_at_time",
    "vest_equilibrium_magnetics_detailed",
    "vest_equilibrium_magnetics_signals",
    "vest_flux_loop_flux_from_voltage",
    "vest_flux_loop_legacy",
    "vest_flux_loop_voltage",
    "vest_magnetics_time_window",
    "wall_propagator",
    # impa: calibration polarity, the geometry/coupling degeneracy,
    # filter phase, and the volts-not-tesla crosstalk slope
    "find_tf_calibration_window",
    "fit_impa_crosstalk",
    "fit_impa_geometry",
    "fit_impa_tf_coupling",
    "impa_calibrate_signals",
    "impa_lowpass",
    "legacy_impa_compensation",
    "legacy_impa_position",
    "process_impa",
    "remove_bz_crosstalk",
    "remove_tf_pickup",
    "toroidal_field",
    # soft_x_rays / langmuir / camera_geometry: filter phase, pixel and
    # world-frame order, probe geometry, and the mode-number degeneracy
    "electron_density",
    "hilbert_instantaneous_phase",
    "load_te_ratio_calibration",
    "median_filter_signal",
    "probe_surface_area",
    "process_triple_probe",
    "project_points",
    "rank_toroidal_mode_numbers",
    "remove_offset",
    "solve_electron_temperature",
    "sweep_toroidal",
    "sxr_band_signals",
    "sxr_baseline_correction",
    "sxr_cwt_spectrogram",
    "sxr_electron_temperature",
    "sxr_offset_baseline",
    "sxr_subtract_vacuum_reference",
    "sxr_te_pairs_from_ods",
    "toroidal_ring",
    "trajectory_world_points",
    # equilibrium: every function states a flux unit, a COCOS, a radial
    # coordinate or a contour orientation; the module is convention work
    "as_equilibrium",
    "calculate_average_boundary_poloidal_field",
    "calculate_diamagnetism",
    "calculate_q_profile_from_psi",
    "calculate_reconstructed_diamagnetic_flux",
    "check_equilibrium_requirements",
    "compare_contours",
    "computed_diamagnetism_from_phi",
    "contour_shape_parameters",
    "contour_shaping_observables",
    "convert_cocos",
    "derive_boundary_representation",
    "derive_global_descriptors",
    "derive_radial_coordinates",
    "efit_virial_volume_integrals",
    "evaluate_miller",
    "evaluate_solovev",
    "extract_flux_surface_contours",
    "find_stationary_points",
    "fit_miller_sequence",
    "fit_miller_surface",
    "flux_surface_quantities",
    "fractional_cell_weights_from_boundary",
    "grad_shafranov_operator",
    "grad_shafranov_residual",
    "equilibrium_field_on_grid",
    "make_equilibrium_field_interpolator",
    "parallel_current_from_toroidal",
    "poloidal_field_at_boundary",
    "prepare_boundary_for_shafranov",
    "psi_to_radial",
    "psi_to_rho",
    "psi_to_rz",
    "r_at_z_extremum",
    "radial_to_psi",
    "rho_to_psi",
    "scale_boundary_conformal",
    "shafranov_integrals",
    "virial_alpha_conformal_annulus",
    "virial_alpha_thin_annulus",
    "solovev_to_equilibrium",
    "solve_solovev_constraints",
    "solovev_example",
    "solovev_shape_constraints",
    "miller_surfaces",
    "evaluate_guazzotto_freidberg",
    "guazzotto_freidberg_parameters",
    "guazzotto_freidberg_to_equilibrium",
    "solve_guazzotto_freidberg",
    "current_centroid",
    "current_covariance",
    "current_moment",
    "derive_current_moments",
    "discrete_current_moments",
    "filament_flux_and_field",
    "evaluate_mxh_chebyshev",
    "fit_mxh_chebyshev",
    "fit_solovev",
    "evaluate_fourier_surface",
    "fit_fourier_surface",
    "fit_fourier_surface_sequence",
    "grad_shafranov_residual_modes",
    "connection_length_map",
    "ejiri_mirror_geometry",
    "romero_flux_balance",
    "integrate_romero_closure",
    "make_vacuum_field_interpolator",
    "trace_field_line",
    "volume_average",
    "plasma_cell_weights",
    # cocos: the module exists to reason about conventions
    "cocos_consistency_signs",
    "identify_flux_exponent",
    "identify_convention",
    # onset / wall_modes
    "active_window",
    "allocate_per_segment",
    "build_wall_mode_basis",
    "canonical_sign",
    "combined_operators",
    "global_time_constants",
    "median_smooth",
    "moment_patterns",
    "orthonormalize_r",
    "pickup_scale",
    "principal_pulse_onset",
    "project",
    "reconstruction_error",
    "reduced_operators",
    "robust_peak",
    "run_features",
    "segment_eigenmodes",
    "select_by_score",
    "subspace_angles_r",
    "sustained_excess_onset",
    "zero_crossing_after_excursion",
    "zero_phase_lowpass",
    "line_average_density",
    "smooth",
    # barometry: the shrink-not-pad end rule and NaN omission decide the edge
    # values; the window count rounds width/(2 dt); a non-positive current is
    # NaN, not a floor; full scale is a lower bound, not a value.
    "moving_mean_omitnan",
    "odd_window_span",
    "penning_pressure_from_current",
    "screen_clipping_mask",
    "butterworth_lowpass",
    "butterworth_highpass",
    "butterworth_bandpass",
    "pf_current_filter",
    "fir_filter",
    "fir_filter_coefficients",
    "detrend_moving_average",
    "vest_coil_current_noise_reduction",
    "describe_time_grid",
    "anti_alias_filter",
    "resample_to_time",
    "process_signal",
    "signal_on_offset",
    "infer_signal_orientation",
    "time_derivative",
    "filter_dataframe",
    "log_transform",
    "perform_ols_regression",
    "compute_metrics",
    # profile / atomic: three radial coordinates, none interchangeable
    "equilibrium_mapping_thomson_scattering",
    "equilibrium_mapping_charge_exchange",
    "profile_fitting_thomson_scattering",
    "profile_fitting_charge_exchange",
    "core_profiles",
    "core_profiles_from_eq",
    "core_profiles_from_eq_ratio",
    "integrate_emissivity_profile",
    "compute_line_radiation_power_series",
    "export_electron_profile_txt",
    "toroidal_mode_decomposition",
    "biot_savart_filaments",
    "phased_sector_currents",

    # camera_fluctuation: the frame axis comes first, band edges are
    # closed, pixel bounds are row-then-column while projected pixels are
    # column-then-row, and the reference frequency is tracked rather than fixed.
    "mhd_band_power",
    "normalize_by_local_emission",
    "pixelwise_spectrogram",
    "poisson_window",
    "subtract_temporal_background",
    "summed_region_signal",
    "track_reference_frequency",
    "import_data_roles",
    "record_data_use",
    # ml: train-only z-score; a stage alias is recorded, never substituted for the version
    "build_structured_dataset",
    "resolve_model",
    "train_model",
    # fluctuation / transients: the phase is y relative to x, the ridge
    # floor is relative to the map, and the current is measured on its magnitude.
    "cross_spectrum",
    "cross_spectrogram",
    "cross_spectral_matrix",
    "coherent_components",
    "track_dominant_frequency",
    "current_quench",
    "current_spike",
    # impurity: measured > explicit > derived > assumed, and an
    # unlabelled stored composition ranks with the assumed ones; the writers
    # label assumed vs derived, never measured.
    "resolve_impurity_composition",
    "populate_impurity_profiles",
    "populate_zeff_profile",
    "resolve_radial_composition",
    "populate_radial_impurity_profiles",
    "surface_composition_profile",
    # kinetic_closure: thermal and fast never share a field; the legacy fallback
    "assemble_pressure",
    "infer_kinetic_closure",
    # kinetic_closure: the propagation form and the lineage guard
    "infer_ti_pressure_partition",
    # zeff_projection: same model, states and objective on both sides
    "profile_conductivity_model",
    "spitzer_resistive_equivalent_zeff",
    "project_zeff_profile_to_resistive_scalar",
    "project_window_to_resistive_scalar",
    "flat_profile_from_resistive",
    "zeff_profile_for_state",
    # species: population labels, dilution bases and per-target projection policy
    "species_state_from_core_profiles",
    "species_state_from_composition",
    "composition_moments",
    "project_species_state",
    # transport_state: bundled lumps and the closure's density origin
    "transport_species_state",
    # mhd_stability: DCON's signs (D_I, D_R > 0 and C_A, dW < 0 unstable)
    # and its edge-scan peak search.
    "dcon_local_stability",
    "dcon_edge_scan",
    "dcon_edge_comparison",
    # q_profile_context: |q| resonance with the source sign kept, shear in the
    # named radial coordinate, q_boundary only on a limited boundary.
    "core_q_context_from_profiles",
    "core_q_context",
    # mhd_stability: which side of zero is unstable, and which resolution is read.
    "stability_atlas_populations",
})

SPECS = [spec for spec in catalog.list_processes() if spec.category not in PENDING]
IDS = [spec.qualname for spec in SPECS]


# --- the split ------------------------------------------------------------------


def test_pending_names_real_categories():
    assert PENDING <= set(catalog.CATEGORIES), sorted(PENDING - set(catalog.CATEGORIES))


def test_pending_is_exactly_the_set_of_non_conforming_categories():
    """A module may not leave PENDING early, nor linger once it conforms."""
    actual = {doc.name for doc in catalog.categories() if not doc.conforming}
    assert actual == PENDING, {
        "should be pending": sorted(actual - PENDING),
        "should be removed from PENDING": sorted(PENDING - actual),
    }


def test_something_is_under_the_contract():
    assert SPECS, "every category is pending; the contract enforces nothing"


# --- structural, per function ------------------------------------------------


@pytest.mark.parametrize("spec", SPECS, ids=IDS)
def test_has_a_summary_line(spec):
    assert spec.summary, "missing docstring or summary"
    assert spec.summary.endswith("."), spec.summary


@pytest.mark.parametrize("spec", SPECS, ids=IDS)
def test_conforms_structurally(spec):
    assert spec.conforming, "\n".join(spec.errors)


@pytest.mark.parametrize("spec", SPECS, ids=IDS)
def test_every_section_is_in_the_vocabulary(spec):
    for title, _ in spec.sections:
        assert title in SECTION_VOCABULARY, title


@pytest.mark.parametrize("spec", SPECS, ids=IDS)
def test_applicability_declares_exactly_one_scope(spec):
    if spec.deprecated:
        pytest.skip("deprecated shim: summary only")
    text = spec.section("Applicability") or ""
    assert text.startswith((MACHINE_INDEPENDENT, VEST_SPECIFIC)), text[:60]
    assert not (text.startswith(MACHINE_INDEPENDENT) and VEST_SPECIFIC in text[:40])
    assert spec.machine_scope in ("independent", "vest")


@pytest.mark.parametrize("spec", SPECS, ids=IDS)
def test_a_vest_specific_routine_says_which_data(spec):
    """`VEST-specific.` alone is not applicability; it must say for what."""
    if spec.machine_scope != "vest":
        pytest.skip("not VEST-specific")
    text = spec.section("Applicability") or ""
    assert len(text) > len(VEST_SPECIFIC) + 20, text


# --- policy, per function ------------------------------------------------------


@pytest.mark.parametrize("spec", SPECS, ids=IDS)
def test_ported_and_empirical_routines_record_their_provenance(spec):
    if spec.deprecated or spec.name in DEFINITIONAL:
        pytest.skip("definitional or deprecated")
    assert spec.references, "no Provenance section; a ported or empirical routine must name its source"
    for ref in spec.references:
        assert ref.text, f"empty provenance entry [{ref.label}]"


@pytest.mark.parametrize("spec", SPECS, ids=IDS)
def test_multi_stage_routines_list_their_processing_steps(spec):
    if spec.name not in PIPELINE:
        pytest.skip("single-step")
    steps = spec.section("Processing steps") or ""
    assert steps, "missing Processing steps"
    assert "1." in steps and "2." in steps, "Processing steps must be an ordered list"


@pytest.mark.parametrize("spec", SPECS, ids=IDS)
def test_stateful_routines_describe_input_and_output_semantics(spec):
    if spec.name not in STATEFUL:
        pytest.skip("state unchanged")
    assert spec.section("Input semantics"), "missing Input semantics"
    assert spec.section("Output semantics"), "missing Output semantics"


@pytest.mark.parametrize("spec", SPECS, ids=IDS)
def test_convention_sensitive_routines_state_their_convention(spec):
    if spec.name not in CONVENTION_SENSITIVE:
        assert not spec.convention_sensitive, (
            "carries a Convention section but is not in the CONVENTION_SENSITIVE policy list"
        )
        pytest.skip("not convention-sensitive")
    assert spec.convention_sensitive, "missing Convention section"
    assert len(spec.section("Convention") or "") > 20


@pytest.mark.parametrize("spec", SPECS, ids=IDS)
def test_defaults_that_matter_are_classified(spec):
    """A Defaults section must say what kind of value each default is."""
    text = spec.section("Defaults")
    if text is None:
        pytest.skip("no Defaults section")
    kinds = (
        "physical constant", "literature value", "diagnostic calibration",
        "empirical", "validated-workflow default", "validated workflow default",
        "machine-specific", "acquisition-era", "legacy compatibility",
        "numerical convenience", "assumed value", "hard-coded", "conventional",
    )
    assert any(kind in text for kind in kinds), text[:120]


@pytest.mark.parametrize("spec", SPECS, ids=IDS)
def test_documented_defects_are_tracked_by_issue(spec):
    text = spec.section("Limitations") or ""
    if "tracked in" in text.lower():
        assert "#" in text, "a tracked limitation must name its GitHub issue number"


def test_policy_lists_name_real_functions():
    known = {spec.name for spec in catalog.list_processes()}
    known |= {alias for spec in catalog.list_processes() for alias in spec.aliases}
    for name, policy in (
        ("DEFINITIONAL", DEFINITIONAL),
        ("PIPELINE", PIPELINE),
        ("STATEFUL", STATEFUL),
        ("CONVENTION_SENSITIVE", CONVENTION_SENSITIVE),
    ):
        assert policy <= known, (name, sorted(policy - known))


def test_policy_lists_only_govern_functions_under_the_contract():
    """A name on a policy list for a pending module is a promise nobody checks."""
    governed = {spec.name for spec in SPECS}
    for name, policy in (
        ("DEFINITIONAL", DEFINITIONAL),
        ("PIPELINE", PIPELINE),
        ("STATEFUL", STATEFUL),
        ("CONVENTION_SENSITIVE", CONVENTION_SENSITIVE),
    ):
        assert policy <= governed, (name, sorted(policy - governed))


# --- module docstrings ----------------------------------------------------------


@pytest.mark.parametrize(
    "doc", [d for d in catalog.categories() if d.name not in PENDING], ids=lambda d: d.name
)
def test_module_docstrings_carry_a_title_and_overview(doc):
    assert doc.title.endswith("."), doc.title
    assert doc.overview or doc.notation or doc.conventions


def test_vocabulary_lists_every_custom_section():
    assert set(CUSTOM_SECTIONS) <= set(SECTION_VOCABULARY)
