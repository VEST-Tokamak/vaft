from typing import List, Tuple, Dict, Any, Optional
from numpy import ndarray
import numpy as np
from omas import *
from pathlib import Path

from vaft.data.eqdsk import ods_psi_to_wb_per_radian_factor
from vaft.process import (
    calc_grid,
    compute_br_bz_phi,
    compute_response_matrix,
    compute_impedance_matrices,
    solve_eddy_currents,
    compute_vacuum_fields_1d,
    time_derivative,
    psi_to_rz,
    parallel_current_from_toroidal,
    volume_average,
    poloidal_field_at_boundary,
    calculate_average_boundary_poloidal_field,
    shafranov_integrals,
    efit_virial_volume_integrals,
    computed_diamagnetism_from_phi,
    fractional_cell_weights_from_boundary,
    calculate_reconstructed_diamagnetic_flux,
    calculate_diamagnetism,
    prepare_boundary_for_shafranov,
    virial_alpha_conformal_annulus,
    virial_alpha_thin_annulus,
    extract_flux_surface_contours,
    make_equilibrium_field_interpolator,
    project_points,
    sweep_toroidal,
    toroidal_ring,
    trace_field_line,
    trajectory_world_points,
)
from vaft.formula.equilibrium import poloidal_field_factor
from vaft.formula.green import green_r as _green_r
from vaft.omas.general import ods_cocos
from vaft.formula import (
    spitzer_resistivity_from_T_e_Z_eff_ln_Lambda,
    virial_alpha_approx_from_kappa,
    elongation_from_RZ_boundary,
    virial_bongard_from_S_alpha_mu,
    virial_lao_from_S_alpha_mu_rt,
    virial_beta_pd_from_S_mu_rt,
    kinetic_energy_from_beta_p_B_pa_V_p,
    magnetic_energy_from_li_B_pa_V_p,
    virial_beta_p_from_volume,
    virial_closure_denominators,
    virial_full_123_from_S_alpha_rt,
    virial_identity_residuals,
    virial_li_from_volume,
    virial_muihat_from_Bt_R0_dphi,
    virial_normalized_residual,
    virial_pair_12_from_S_mu_rt,
    virial_pair_13_from_S_alpha_mu,
    virial_pair_23_from_S_alpha_mu_rt,
    virial_residual_rms,
)
from vaft.omas import find_matching_time_indices
from vaft.omas.update import update_equilibrium_boundary
from scipy.interpolate import interp1d
import logging
import vaft.process

# The names defined here.  What this module imports (``omas``, NumPy, other
# VAFT modules) is not re-exported through it.
__all__ = [
    "ALPHA_METHODS",
    "COINCIDENT_SOURCE_TOL",
    "DT_SUB",
    "EC_FREQUENCY_VEST_HZ",
    "GEOMETRY_TYPE_POLYGON",
    "GEOMETRY_TYPE_RECTANGLE",
    "PREFILL_WINDOW_S",
    "camera_projection_for",
    "clear_vacuum_field_cache",
    "compute_camera_visible_efit_overlay",
    "compute_camera_visible_field_line_overlay",
    "compute_camera_visible_vacuum_field_lines",
    "compute_connection_length_map_ods",
    "compute_core_profile_2d",
    "compute_core_profile_psi",
    "compute_decay_index_ods",
    "compute_diamagnetic_flux_measured_vs_computed",
    "compute_diamagnetism",
    "compute_eddy_currents",
    "compute_ejiri_mirror_proxy_ods",
    "compute_field_line_trace",
    "compute_gpec_resonant_table",
    "compute_grad_shafranov_residual",
    "compute_grid_ods",
    "compute_grid_response_ods",
    "compute_impedance_matrices_ods",
    "compute_magnetic_energy",
    "compute_null_ods",
    "compute_ohmic_heating_power_from_core_profiles",
    "compute_parallel_current_from_toroidal",
    "compute_point_response_matrices_ods",
    "compute_point_response_ods",
    "compute_point_vacuum_fields_ods",
    "compute_prefill_pressure_ods",
    "compute_reconstructed_diamagnetic_flux",
    "compute_romero_flux_balance_ods",
    "compute_startup_loop_voltage_ods",
    "compute_startup_proxies_ods",
    "compute_vacuum_field_map",
    "compute_vacuum_midplane_profiles_ods",
    "compute_virial_equilibrium_quantities_ods",
    "compute_volume_averaged_pressure",
    "compute_wall_mode_basis_ods",
    "ensure_em_coupling",
]


# A library module must not configure the root logger (see vaft.database.raw).
logger = logging.getLogger(__name__)

GEOMETRY_TYPE_POLYGON = 1
GEOMETRY_TYPE_RECTANGLE = 2
DT_SUB = 5e-5
#: Observation-source separation [m] below which the exact response path
#: warns: the clamped elliptic integrals return finite artifacts there.
COINCIDENT_SOURCE_TOL = 1e-6

def compute_grid_ods(ods: Dict[str, Any], xvar: List[float], zvar: List[float]) -> Tuple[ndarray, ndarray, ndarray]:
    """Green's-function response of an ``(R, Z)`` grid to every coil and loop.

    These are **response matrices per unit source current**, not fields: each
    array is ``(n_grid_points, n_coils + n_loops)``, and a field follows from
    contracting one with the currents at a time of interest.  ``calc_grid``
    names them that way; this wrapper long said "magnetic field components",
    which is what a reader would reasonably act on and be wrong.

    Args:
        ods: OMAS data structure with PF coil and loop data
        xvar: Radial coordinates
        zvar: Vertical coordinates

    Returns:
        Tuple of ``(Br, Bz, Phi)`` response matrices, in that order.

    Raises:
        KeyError: If required ODS data is missing
        ValueError: If the coil or loop geometry cannot be read
    """
    try:
        pf = ods['pf_active']
        pfp = ods['pf_passive']

        # Extract coil data.  These stay plain lists: coils carry different
        # numbers of elements (VEST's ten hold 158, 100, 16, 16, 24, 24, 48,
        # 48, 48, 48), so np.array() on them raises on the ragged nesting --
        # and calc_grid asks for List[List[float]] anyway.
        coil_turns = [
            [pf[f'coil.{i}.element.{j}.turns_with_sign'] for j in range(len(pf[f'coil.{i}.element']))]
            for i in range(len(pf['coil']))
        ]
        coil_r = [
            [pf[f'coil.{i}.element.{j}.geometry.rectangle.r'] for j in range(len(pf[f'coil.{i}.element']))]
            for i in range(len(pf['coil']))
        ]
        coil_z = [
            [pf[f'coil.{i}.element.{j}.geometry.rectangle.z'] for j in range(len(pf[f'coil.{i}.element']))]
            for i in range(len(pf['coil']))
        ]

        # Extract loop data.  The outlines are ragged for the same reason: a
        # polygon loop carries its own vertex count, a rectangular one an
        # empty list.
        loop_geometry_type = np.array([
            pfp[f'loop.{i}.element[0].geometry.geometry_type'] for i in range(len(pfp['loop']))
        ])
        loop_outline_r = [
            pfp[f'loop.{i}.element[0].geometry.outline.r'] if loop_geometry_type[i] == GEOMETRY_TYPE_POLYGON else []
            for i in range(len(pfp['loop']))
        ]
        loop_outline_z = [
            pfp[f'loop.{i}.element[0].geometry.outline.z'] if loop_geometry_type[i] == GEOMETRY_TYPE_POLYGON else []
            for i in range(len(pfp['loop']))
        ]
        loop_rectangle_r = np.array([
            pfp[f'loop.{i}.element[0].geometry.rectangle.r'] if loop_geometry_type[i] == GEOMETRY_TYPE_RECTANGLE else 0.0
            for i in range(len(pfp['loop']))
        ])
        loop_rectangle_z = np.array([
            pfp[f'loop.{i}.element[0].geometry.rectangle.z'] if loop_geometry_type[i] == GEOMETRY_TYPE_RECTANGLE else 0.0
            for i in range(len(pfp['loop']))
        ])

        return calc_grid(
            xvar, zvar, coil_turns, coil_r, coil_z,
            loop_geometry_type, loop_outline_r, loop_outline_z,
            loop_rectangle_r, loop_rectangle_z
        )
    except (KeyError, ValueError) as e:
        # KeyError alone let a NameError and a ragged-array ValueError
        # escape a handler that looked like it was catching them.
        logger.error(f"Could not read the coil and loop geometry from the ODS: {e}")
        raise

def compute_point_response_ods(
    ods: ODS,
    rz: List[List[float]],
    plasma: List[List[float]] = None
    ) -> Tuple[ndarray, ndarray, ndarray]:
    """
    ODS wrapper for computing response matrix (Psi, Bz, Br).

    Args:
        ods: OMAS data structure containing `pf_active` & `pf_passive`
        plasma: List of [r, z] points for plasma elements (if any)
        rz: List of [r, z] observation points
    
    Returns:
        Tuple of (Psi, Bz, Br) arrays with shape (len(rz), nb_coil+nb_loop+nb_plasma)

    Raises:
        KeyError: If required ODS data is missing
    """
    # Process observation points
    if isinstance(rz, tuple) and len(rz) == 2 and all(isinstance(x, (float, int)) for x in rz):
        rz = [rz]

    try:
        # Extract coil data
        coil_data = []
        for ii in range(len(ods['pf_active']['coil'])):
            elements = []
            for jj in range(len(ods['pf_active'][f'coil.{ii}.element'])):
                elements.append({
                    'turns': ods['pf_active'][f'coil.{ii}.element.{jj}.turns_with_sign'],
                    'r': ods['pf_active'][f'coil.{ii}.element.{jj}.geometry.rectangle.r'],
                    'z': ods['pf_active'][f'coil.{ii}.element.{jj}.geometry.rectangle.z']
                })
            coil_data.append({'elements': elements})

        # Extract passive loop data
        passive_loop_data = []
        for ii in range(len(ods['pf_passive']['loop'])):
            loop = ods['pf_passive'][f'loop.{ii}.element[0].geometry']
            loop_data = {'geometry_type': loop['geometry_type']}
            
            if loop_data['geometry_type'] == GEOMETRY_TYPE_POLYGON:
                loop_data.update({
                    'outline_r': loop['outline.r'],
                    'outline_z': loop['outline.z']
                })
            else:
                loop_data.update({
                    'rectangle_r': loop['rectangle.r'],
                    'rectangle_z': loop['rectangle.z']
                })
            passive_loop_data.append(loop_data)

        # Process plasma points
        if plasma is None:
            plasma_points = []
        elif isinstance(plasma, (list, tuple)) and len(plasma) == 2 and all(isinstance(x, (float, int)) for x in plasma):
            plasma_points = [plasma]
        elif isinstance(plasma, (list, tuple)) and len(plasma) > 0 and all(isinstance(x, (list, tuple)) and len(x) == 2 for x in plasma):
            plasma_points = plasma
        else:
            raise ValueError("plasma must be None, a single [r, z] point, or a list of [r, z] points")

        Psi_matrix, Bz_matrix, Br_matrix = compute_response_matrix(
            coil_data=coil_data,
            passive_loop_data=passive_loop_data,
            plasma_points=plasma_points,
            observation_points=rz
        )

        return Psi_matrix, Bz_matrix, Br_matrix
    except KeyError as e:
        logger.error(f"Missing required data in ODS: {e}")
        raise


def _grid_flux(r, z, a, b):
    """Use direct flux when conservative sufficient bounds allow skipping Br and Bz.

    These bounds impose no physical restrictions. With the default 0.01 m
    radial shift, vertical separation keeps the direct and both shifted
    evaluations outside the near-filament mask. The bounds keep shifted
    radii positive and 1 - m above 1.38e-8, well clear of the 1e-15
    singularity floor, so skipping those evaluations preserves warnings.
    """
    if (
        type(a) in (float, np.float64)
        and type(b) in (float, np.float64)
        and type(r) is np.ndarray
        and type(z) is np.ndarray
        and r.dtype == z.dtype == np.dtype(float)
        and r.shape == z.shape
        and r.size
        and 0.001 <= a <= 10
        and abs(b) <= 10
        and r.min() > 0.011
        and r.max() <= 10
        and np.max(np.abs(z)) <= 10
        and np.min(np.abs(z - b)) > 0.01 / 3.0
    ):
        return _green_r(r, z, a, b)
    return compute_br_bz_phi(r, z, a, b)[2]


def compute_grid_response_ods(
    ods: ODS,
    plasma: List[List[float]] = None
    ) -> ndarray:
    """Compute Green's function response matrix (Psi) on equilibrium 2D grid.
    
    Args:
        ods: OMAS data structure with PF coil and loop data
        plasma: Optional list of [r, z] plasma element points
    
    Returns:
        ndarray: 2D response matrix mapping coil/wall/plasma -> grid

    Raises:
        KeyError: If required ODS data is missing
    """
    try:
        pf = ods['pf_active']
        pfp = ods['pf_passive']
        eq = ods['equilibrium']

        nbcoil = len(pf['coil'])
        nbloop = len(pfp['loop'])

        # Process plasma points
        if plasma is None:
            nbplas = 0
            plasma_points_arr = np.empty((0, 2))
        elif isinstance(plasma, (list, tuple)) and len(plasma) == 2 and all(isinstance(x, (float, int)) for x in plasma):
            nbplas = 1
            plasma_points_arr = np.array([plasma])
        elif isinstance(plasma, (list, tuple)) and len(plasma) > 0 and all(isinstance(x, (list, tuple)) and len(x) == 2 for x in plasma):
            nbplas = len(plasma)
            plasma_points_arr = np.array(plasma)
        else:
            raise ValueError("plasma must be None, a single [r, z] point, or a list of [r, z] points")

        # Get grid coordinates
        r_vals = eq['time_slice.0.profiles_2d.0.grid.dim1']
        z_vals = eq['time_slice.0.profiles_2d.0.grid.dim2']
        
        R_obs, Z_obs = np.meshgrid(r_vals, z_vals)
        R_obs_flat = R_obs.flatten()
        Z_obs_flat = Z_obs.flatten()
        n_grid_points = len(R_obs_flat)

        cpsi = np.zeros((n_grid_points, nbcoil + nbloop + nbplas))
        
        logger.info("Computing grid response (Psi)...")

        # Compute coil contributions
        logger.info(f"Processing {nbcoil} active coils...")
        temp_coil_psi_sum = np.zeros((n_grid_points, nbcoil))
        for ii in range(nbcoil):
            current_coil_total_phi = np.zeros(n_grid_points)
            for jj in range(len(pf[f'coil.{ii}.element'])):
                nbturns = pf[f'coil.{ii}.element.{jj}.turns_with_sign']
                r2_coil = pf[f'coil.{ii}.element.{jj}.geometry.rectangle.r']
                z2_coil = pf[f'coil.{ii}.element.{jj}.geometry.rectangle.z']
                
                phi_grid_flat_for_element = _grid_flux(R_obs_flat, Z_obs_flat, r2_coil, z2_coil)
                current_coil_total_phi += phi_grid_flat_for_element * nbturns
            temp_coil_psi_sum[:, ii] = current_coil_total_phi
        cpsi[:, :nbcoil] = temp_coil_psi_sum
        logger.info("Coil contributions complete.")

        # Compute loop contributions
        logger.info(f"Processing {nbloop} passive loops...")
        for ii in range(nbloop):
            if pfp[f'loop.{ii}.element[0].geometry.geometry_type'] == GEOMETRY_TYPE_POLYGON:
                r2_loop = np.mean(pfp[f'loop.{ii}.element[0].geometry.outline.r'])
                z2_loop = np.mean(pfp[f'loop.{ii}.element[0].geometry.outline.z'])
            else:
                r2_loop = pfp[f'loop.{ii}.element[0].geometry.rectangle.r']
                z2_loop = pfp[f'loop.{ii}.element[0].geometry.rectangle.z']
            
            phi_grid_flat = _grid_flux(R_obs_flat, Z_obs_flat, r2_loop, z2_loop)
            cpsi[:, nbcoil + ii] = phi_grid_flat
        logger.info("Loop contributions complete.")

        # Compute plasma contributions if any
        if nbplas > 0:
            logger.info(f"Processing {nbplas} plasma points...")
            for ii_plas in range(nbplas):
                r2_plas, z2_plas = plasma_points_arr[ii_plas]
                phi_grid_flat = _grid_flux(R_obs_flat, Z_obs_flat, r2_plas, z2_plas)
                cpsi[:, nbcoil + nbloop + ii_plas] = phi_grid_flat
            logger.info("Plasma contributions complete.")
        
        logger.info("Grid response computation complete.")
        return cpsi

    except KeyError as e:
        logger.error(f"Missing required data in ODS: {e}")
        raise
    except Exception as e: 
        logger.error(f"Error during computation: {e}")
        raise

def _vacuum_sources(ods: ODS) -> Tuple[List[float], List[float], List[float], List[int]]:
    """Every current-carrying filament of the machine, as the field sees it.

    Coil elements enter individually with their signed turns; a passive loop
    enters once, at its outline centroid (or its rectangle centre). ``groups``
    says which coil or loop each filament belongs to, so a response matrix can
    be summed back down to one column per source.

    This is exactly what a vacuum response depends on besides the observation
    points, which is why :func:`_machine_fingerprint` keys its cache on it.
    """
    pf, pfp = ods["pf_active"], ods["pf_passive"]
    nbcoil, nbloop = len(pf["coil"]), len(pfp["loop"])
    src_r, src_z, turns, groups = [], [], [], []
    for ii in range(nbcoil):
        for jj in range(len(pf[f"coil.{ii}.element"])):
            src_r.append(float(pf[f"coil.{ii}.element.{jj}.geometry.rectangle.r"]))
            src_z.append(float(pf[f"coil.{ii}.element.{jj}.geometry.rectangle.z"]))
            turns.append(float(pf[f"coil.{ii}.element.{jj}.turns_with_sign"]))
            groups.append(ii)
    for ii in range(nbloop):
        geometry = pfp[f"loop.{ii}.element[0].geometry"]
        if geometry["geometry_type"] == GEOMETRY_TYPE_POLYGON:
            src_r.append(float(np.mean(geometry["outline.r"])))
            src_z.append(float(np.mean(geometry["outline.z"])))
        else:
            src_r.append(float(geometry["rectangle.r"]))
            src_z.append(float(geometry["rectangle.z"]))
        turns.append(1.0)
        groups.append(nbcoil + ii)
    return src_r, src_z, turns, groups


def compute_point_response_matrices_ods(
    ods: ODS,
    rz: List[List[float]],
    plasma_points: Optional[List[List[float]]] = None,
    components: Tuple[str, ...] = ("psi", "bz", "br"),
    ) -> Tuple[ndarray, ...]:
    """Vectorized, exact-elliptic (Psi, Bz, Br) response matrices from an ODS.

    Fast alternative to :func:`compute_point_response_ods`:
    delegates to ``vaft.process.electromagnetics.compute_point_response_matrices``
    (scipy-exact Green's functions, full NumPy broadcasting) instead of the
    per-point Python loops over ``compute_br_bz_phi``. Column ordering matches
    :func:`compute_point_response_ods`: ``[coils..., loops..., plasma...]``,
    with coil columns summed over discretized elements weighted by
    ``turns_with_sign`` and passive loops reduced to their outline centroid
    (or rectangle centre).

    Two deliberate differences from the legacy path: exact elliptic integrals
    instead of the polynomial approximation (~1e-6 relative), and no 1 cm
    shift-averaging near sources. An observation point coincident with a
    source does NOT diverge or raise — the exact Green's functions clamp the
    elliptic parameter, so it returns finite but PHYSICALLY MEANINGLESS
    values; a UserWarning is emitted when any observation point sits within
    ``COINCIDENT_SOURCE_TOL`` of a source. Keep observation points off the
    source locations.

    :param ods: OMAS data structure with ``pf_active`` and ``pf_passive``
    :param rz: observation points, sequence of [r, z] pairs (shape (n, 2))
    :param plasma_points: optional plasma filament points, same shape rules
    :param components: which matrices to compute, a subset of
        ("psi", "bz", "br") in the desired order; "psi" alone skips the
        field-component elliptic passes (~3x cheaper)
    :return: matrices matching *components* (default (Psi, Bz, Br)),
        each (n_points, nbcoil + nbloop + nbplas)
    """
    import warnings

    from vaft.process.electromagnetics import compute_point_response_matrices

    rz = np.atleast_2d(np.asarray(rz, dtype=float))
    if rz.ndim != 2 or rz.shape[1] != 2:
        raise ValueError(f"rz must have shape (n, 2) of [r, z] pairs; got {rz.shape}")
    obs_r, obs_z = rz[:, 0], rz[:, 1]

    try:
        pf = ods["pf_active"]
        pfp = ods["pf_passive"]
        nbcoil = len(pf["coil"])
        nbloop = len(pfp["loop"])

        src_r, src_z, turns, groups = _vacuum_sources(ods)
    except KeyError as e:
        logger.error(f"Missing required data in ODS: {e}")
        raise

    n_groups = nbcoil + nbloop
    if plasma_points is not None and len(plasma_points) > 0:
        plasma = np.atleast_2d(np.asarray(plasma_points, dtype=float))
        if plasma.ndim != 2 or plasma.shape[1] != 2:
            raise ValueError(
                f"plasma_points must have shape (n, 2) of [r, z] pairs; "
                f"got {plasma.shape}"
            )
        for r_p, z_p in plasma:
            src_r.append(float(r_p))
            src_z.append(float(z_p))
            turns.append(1.0)
            groups.append(n_groups)
            n_groups += 1

    src_r = np.asarray(src_r)
    src_z = np.asarray(src_z)
    sep2 = (obs_r[:, None] - src_r[None, :]) ** 2 + (obs_z[:, None] - src_z[None, :]) ** 2
    n_coincident = int(np.count_nonzero(np.min(sep2, axis=1) < COINCIDENT_SOURCE_TOL**2))
    if n_coincident:
        warnings.warn(
            f"{n_coincident} observation point(s) coincide with a source "
            f"(within {COINCIDENT_SOURCE_TOL:g} m); the exact Green's "
            "functions return finite but physically meaningless values there",
            stacklevel=2,
        )

    return compute_point_response_matrices(
        obs_r,
        obs_z,
        src_r,
        src_z,
        turns=np.asarray(turns),
        groups=np.asarray(groups, dtype=int),
        n_groups=n_groups,
        components=components,
    )

def ensure_em_coupling(ods: ODS) -> None:
    """Populate ``em_coupling`` from the packaged asset when it is absent.

    The coupling matrices are a function of the shot's PF geometry version, not
    a measurement, so the compact samples ship the pf_active/pf_passive geometry
    and leave the matrices to be reconstructed. Rebuild them here rather than
    making every caller materialize them first.

    A partially populated ``em_coupling`` still needs reconstruction: the sample
    that shipped before the geometry-only change carried
    ``mutual_passive_active`` without ``mutual_passive_passive``, so gating on
    any single matrix lets such an ODS through to a bare ``KeyError`` in
    :func:`compute_impedance_matrices_ods`. Require every matrix that function
    reads, and leave a caller-supplied pair untouched.

    The only reconstruction VAFT has is VEST's packaged coupling asset, which
    accepts an ODS only when its PF coils and passive loops match that asset
    exactly (names, order and geometry).  When they do not -- another machine,
    or a VEST ODS whose geometry is of another era -- the error says so and
    names the two matrices the caller can supply instead, rather than leaving
    the asset's own mismatch message to suggest renaming the caller's coils.
    Whether the ODS "is VEST" is never guessed: the asset's
    full-geometry check is the only test, and it cannot pass a foreign machine.
    """
    existing = ods["em_coupling"] if "em_coupling" in ods else None
    if existing is not None and all(
        np.size(existing.get(matrix, []))
        for matrix in ("mutual_passive_passive", "mutual_passive_active")
    ):
        return

    from vaft.machine_mapping.em_coupling import CouplingGeometryMismatch
    from vaft.machine_mapping.em_coupling import em_coupling as _map_em_coupling

    from vaft.ods_access import path_value

    shot = None
    try:
        # read without subscripting: an OMAS subscript would leave an empty
        # dataset_description behind on an ODS that has none
        shot = int(path_value(ods, "dataset_description.data_entry.pulse"))
    except (ValueError, TypeError):
        pass
    try:
        _map_em_coupling(ods, shot=shot)
    except CouplingGeometryMismatch as error:
        # only a geometry mismatch: a corrupt asset or a bad matrix keeps its
        # own message, since supplying matrices would not be the remedy
        raise CouplingGeometryMismatch(
            "em_coupling.mutual_passive_passive / mutual_passive_active are missing "
            "or incomplete, and VAFT's only reconstruction -- VEST's packaged "
            "coupling asset -- does not fit this ODS's PF coils and passive loops: "
            f"{error}. For a machine other than VEST, supply both matrices in "
            "em_coupling before calling; for VEST, populate pf_active/pf_passive "
            "with vaft.machine_mapping for the ODS's own shot."
        ) from error




def compute_impedance_matrices_ods(
    ods: ODS,
    plasma: List[Tuple[float, float]]
    ) -> Tuple[ndarray, ndarray, ndarray]:
    """Compute R, L, M matrices for eddy current calculations.
    
    Args:
        ods: OMAS data structure with PF coil and loop data
        plasma: List of (r, z) tuples for plasma elements

    Returns:
        Tuple of (R_mat, L_mat, M_mat) arrays

    Raises:
        KeyError: If required ODS data is missing
    """
    try:
        ensure_em_coupling(ods)
        pf = ods["pf_active"]
        pfp = ods["pf_passive"]
        em = ods["em_coupling"]

        nbcoil = len(pf["coil"])
        nbloop = len(pfp["loop"])

        # Extract loop resistances
        loop_res = np.array([pfp[f"loop.{i_loop}.resistance"] for i_loop in range(nbloop)])

        # Get mutual inductances
        mutual_pp = em["mutual_passive_passive"]
        mutual_pa = em["mutual_passive_active"]
        if np.shape(mutual_pa) != (nbloop, nbcoil):
            raise ValueError(
                "em_coupling.mutual_passive_active must have shape "
                f"({nbloop}, {nbcoil}), got {np.shape(mutual_pa)}"
            )

        # Extract loop geometries
        passive_loop_geometry = []
        for i_loop in range(nbloop):
            loop_name = pfp[f"loop.{i_loop}.name"]
            geom_type = pfp[f"loop.{i_loop}.element.0.geometry.geometry_type"]
            
            if geom_type == GEOMETRY_TYPE_POLYGON:
                r_list = pfp[f"loop.{i_loop}.element.0.geometry.outline.r"]
                z_list = pfp[f"loop.{i_loop}.element.0.geometry.outline.z"]
                r_avg = np.mean(r_list)
                z_avg = np.mean(z_list)
            else:
                r_avg = pfp[f"loop.{i_loop}.element.0.geometry.rectangle.r"]
                z_avg = pfp[f"loop.{i_loop}.element.0.geometry.rectangle.z"]

            coef = 1.0 if loop_name == "W11" else 1.04
            passive_loop_geometry.append((loop_name, r_avg, z_avg, coef))

        # Compute impedance matrices
        R_mat, L_mat, M_mat = compute_impedance_matrices(
            loop_res,
            passive_loop_geometry,
            None,
            mutual_pp,
            mutual_pa,
            plasma
        )

        return R_mat, L_mat, M_mat
    except KeyError as e:
        logger.error(f"Missing required data in ODS: {e}")
        raise

def compute_wall_mode_basis_ods(
    ods: ODS,
    *,
    gap_factor: float | None = None,
    record: bool = False,
    remap_em_coupling: bool = False,
    **options: Any,
):
    """Segment-wise wall eigenmode basis of this ODS's passive structure.

    Segments come from :func:`vaft.machine_mapping.wall_segments.segment_loops`
    (by loop name, split at Z gaps), the matrices from
    :func:`compute_impedance_matrices_ods` with no plasma columns, and the
    basis from :func:`vaft.process.wall_modes.build_wall_mode_basis`; the
    keyword ``options`` go to the latter.

    The basis refuses a passive-passive inductance that is not symmetric to
    1e-6 (relative).  An ODS whose ``em_coupling`` was materialized before the
    mapper learned to symmetrize ``mutual_passive_passive`` carries a 1.27e-3
    asymmetry;
    ``remap_em_coupling=True`` rebuilds ``em_coupling`` through
    :func:`vaft.machine_mapping.em_coupling.em_coupling`, the sanctioned
    repair, before building.

    ``record=True`` appends the basis's identity to ``em_coupling.code.parameters``
    (``key=value`` lines, the convention the mapper itself uses) -- never under
    ``pf_passive``, whose loops are compared bitwise against the reference
    geometry.  Provenance carries the geometry/coupling description, the
    resistance calibration in force, the segmentation version and digest, and
    the basis digest, so a stored basis names the wall it was built on.
    """
    from vaft.machine_mapping.wall_segments import (
        GAP_FACTOR,
        SEGMENT_DEFINITION_VERSION,
        segment_digest,
        segment_loops,
    )
    from vaft.process.wall_modes import build_wall_mode_basis

    if remap_em_coupling:
        from vaft.machine_mapping.em_coupling import em_coupling as _map_em_coupling

        shot = None
        try:
            shot = int(ods["dataset_description.data_entry.pulse"])
        except (KeyError, ValueError, TypeError):
            pass
        _map_em_coupling(ods, shot=shot)

    R_mat, _L_mat, M_mat = compute_impedance_matrices_ods(ods, [])
    segments = segment_loops(ods, gap_factor=GAP_FACTOR if gap_factor is None else gap_factor)

    provenance: dict[str, str] = {
        "segment_definition_version": SEGMENT_DEFINITION_VERSION,
        "segment_digest": segment_digest(segments),
        "gap_factor": f"{GAP_FACTOR if gap_factor is None else gap_factor:g}",
        "n_elements": str(len(ods["pf_passive.loop"])),
    }
    try:
        import vaft

        provenance["vaft_version"] = str(vaft.__version__)
    except Exception:  # pragma: no cover
        pass
    comment = ods.get("em_coupling.ids_properties.comment", None) if "em_coupling" in ods else None
    if comment:
        provenance["em_coupling_comment"] = str(comment)
    code_parameters = ods.get("em_coupling.code.parameters", None) if "em_coupling" in ods else None
    if code_parameters:
        for line in str(code_parameters).splitlines():
            if line.startswith("passive_passive_input_asymmetry="):
                provenance["em_coupling_input_asymmetry"] = line.split("=", 1)[1]
    try:
        from vaft.machine_mapping.wall_resistance import identify_calibration

        calibration = identify_calibration(ods)
        key = calibration["key"] if isinstance(calibration, dict) else getattr(calibration, "key", None)
        provenance["resistance_calibration"] = str(key) if key is not None else "unidentified"
    except Exception as exc:  # a wall whose resistances match no vintage is still a wall
        provenance["resistance_calibration"] = f"unidentified ({type(exc).__name__})"

    basis = build_wall_mode_basis(R_mat, M_mat, segments, provenance=provenance, **options)

    if record:
        lines = [
            f"wall_mode_basis_digest={basis.digest()}",
            f"wall_mode_segment_definition_version={SEGMENT_DEFINITION_VERSION}",
            f"wall_mode_segment_digest={provenance['segment_digest']}",
            f"wall_mode_normalization={basis.provenance['normalization']}",
            f"wall_mode_sign_rule={basis.provenance['sign_rule']}",
            f"wall_mode_resistance_calibration={provenance['resistance_calibration']}",
            f"wall_mode_input_asymmetry={basis.provenance['input_asymmetry']}",
        ]
        existing = str(ods.get("em_coupling.code.parameters", "") or "")
        kept = [l for l in existing.splitlines() if l and not l.startswith("wall_mode_")]
        ods["em_coupling.code.parameters"] = "\n".join(kept + lines) + "\n"
    return basis


def compute_eddy_currents(
    ods: ODS,
    plasma: List[Tuple[float, float]],
    ip: List[ndarray],
    dt_sub: float = DT_SUB,
    ) -> None:
    """Solve eddy currents in passive loops using precomputed impedance matrices.
    
    Args:
        ods: OMAS data structure with PF coil and loop data
        plasma: List of (r, z) tuples for plasma elements
        ip: List of plasma current arrays

    Raises:
        KeyError: If required ODS data is missing
    """
    try:
        pf = ods["pf_active"]
        pfp = ods["pf_passive"]

        nbcoil = len(pf["coil"])
        nbloop = len(pfp["loop"])
        nbplas = len(plasma)
        time_arr = pf["time"]
        nbt = len(time_arr)

        # Get or compute impedance matrices
        R_mat, L_mat, M_mat = compute_impedance_matrices_ods(ods, plasma)

        # Construct current array
        coil_plasma_currents = np.array([
            pf[f"coil.{i_coil}.current.data"] for i_coil in range(nbcoil)
        ] + [ip[i_p] for i_p in range(nbplas)]).T

        # Solve eddy currents
        I_loop = solve_eddy_currents(
            R_mat, 
            L_mat, 
            M_mat, 
            coil_plasma_currents, 
            time_arr,
            dt_sub=dt_sub
        )

        # Store results
        pfp["time"] = time_arr
        for i_loop in range(nbloop):
            pfp[f"loop.{i_loop}.current"] = I_loop[:, i_loop]
    except KeyError as e:
        logger.error(f"Missing required data in ODS: {e}")
        raise

def compute_startup_loop_voltage_ods(
    ods: ODS,
    rz: Tuple[float, float] = (0.4, 0.0),
    mode: str = "vacuum",
) -> Tuple[ndarray, ndarray]:
    """Loop voltage at one point, from the vacuum flux it sees.

    ``V_loop = -dpsi/dt`` at ``rz``.  This is the electric-field drive available
    for Townsend breakdown, and it is a *model* quantity: it comes from the coil
    and eddy currents, not from a flux loop.  Compare it against the measured
    ``magnetics.flux_loop.{i}.voltage`` rather than substituting one for the other.

    Args:
        ods: structure carrying pf_active and pf_passive currents and geometry.
        rz: observation point ``(R, Z)`` in metres. VEST's startup reference is
            near the vessel centre, ``(0.4, 0.0)``.
        mode: ``'vacuum'`` (coils and eddy currents), ``'pf_active'`` or
            ``'pf_passive'`` to isolate one contribution.

    Returns:
        ``(time, v_loop)`` in seconds and volts.

    Raises:
        ValueError: if the flux solution is entirely non-finite, which happens
            when the eddy-current solve fell back to its NaN path.
    """
    from vaft.process import time_derivative

    time_arr, psi_out, _, _ = compute_point_vacuum_fields_ods(
        ods, rz=[(float(rz[0]), float(rz[1]))], mode=mode
    )
    psi = np.asarray(psi_out, dtype=float)[:, 0]
    if not np.isfinite(psi).any():
        raise ValueError(
            "the vacuum flux at this point is entirely non-finite; the eddy-current "
            "solve produced NaN (singular impedance matrix)"
        )
    return np.asarray(time_arr, dtype=float), -time_derivative(time_arr, psi)


def compute_decay_index_ods(
    ods: ODS,
    time: float,
    z: float = 0.0,
    r_range: Tuple[float, float] = (0.25, 0.65),
    n_points: int = 41,
    mode: str = "vacuum",
) -> Tuple[ndarray, ndarray]:
    """Field decay index along a radial line at one instant.

    ``n = -(R / B_z) * dB_z/dR`` -- the quantity that decides whether a startup
    configuration is vertically stable.  Conventionally ``0 < n < 1.5`` is the
    passively stable window: below zero the plasma is vertically unstable, above
    1.5 it loses radial position control.

    Args:
        ods: structure carrying pf_active and pf_passive currents and geometry.
        time: instant to evaluate, in seconds. Pass the identified breakdown
            time rather than relying on a default.
        z: height of the radial line [m].
        r_range: inclusive ``(R_min, R_max)`` span [m].
        n_points: samples across ``r_range``.
        mode: as :func:`compute_startup_loop_voltage_ods`.

    Returns:
        ``(r_line, n_index)``. Entries where ``B_z`` crosses zero are ``nan``:
        the index is undefined there, and dividing through would produce a
        spike that reads as physics.
    """
    r_line = np.linspace(float(r_range[0]), float(r_range[1]), int(n_points))
    time_arr, _, _, bz_out = compute_point_vacuum_fields_ods(
        ods, rz=[(float(r), float(z)) for r in r_line], mode=mode
    )
    time_arr = np.asarray(time_arr, dtype=float)
    index = int(np.argmin(np.abs(time_arr - float(time))))
    bz_line = np.asarray(bz_out, dtype=float)[index]
    if not np.isfinite(bz_line).any():
        raise ValueError(
            "the vertical field on this line is entirely non-finite; the "
            "eddy-current solve produced NaN (singular impedance matrix)"
        )
    with np.errstate(divide="ignore", invalid="ignore"):
        n_index = -r_line * np.gradient(bz_line, r_line) / bz_line
    return r_line, np.where(np.isfinite(n_index), n_index, np.nan)


def compute_point_vacuum_fields_ods(
    ods: ODS,
    rz: List[Tuple[float, float]] = [(0.4, 0.0)],
    plot_opt: bool = False,
    mode: str = 'vacuum'
    ) -> Tuple[ndarray, ndarray, ndarray, ndarray]:
    """Compute vacuum fields at observation points.
    
    Args:
        ods: OMAS data structure with PF coil and loop data
        rz: List of (r, z) observation points (default: [(0.4, 0.0)])
        plot_opt: Whether to plot results
        mode: Which contributions to include in calculation:
            - 'vacuum': Include both PF active and passive contributions (default)
            - 'pf_active': Include only PF active coil contributions
            - 'pf_passive': Include only PF passive loop contributions
    
    Returns:
        Tuple of (time_arr, psi_out, br_out, bz_out) arrays

    Raises:
        KeyError: If required ODS data is missing
        ValueError: If invalid mode is specified
    """
    try:
        if mode not in ['vacuum', 'pf_active', 'pf_passive']:
            raise ValueError(f"Invalid mode: {mode}. Must be one of: vacuum, pf_active, pf_passive")

        pf = ods["pf_active"]
        pfp = ods["pf_passive"]
        nbcoil = len(pf["coil"])
        nbloop = len(pfp["loop"])
        time_arr = pf["time"]
        nbt = len(time_arr)

        # Compute response matrix
        # compute_point_response_ods returns (Psi, Bz, Br) -- Bz before Br.
        # Unpacking it as (psi, br, bz) swapped the two field components for
        # every caller of this wrapper.
        psi_c, bz_c, br_c = compute_point_response_ods(ods, rz, plasma=None)
        
        # Verify response matrix shapes
        expected_sources = nbcoil + nbloop
        if psi_c.shape[1] != expected_sources or \
           br_c.shape[1] != expected_sources or \
           bz_c.shape[1] != expected_sources:
            raise RuntimeError(f"Response matrix shape mismatch. Expected: {expected_sources}, Got: {psi_c.shape[1]}")

        # Construct current array based on mode.  Each waveform is read once and
        # stacked, rather than subscripted per time sample: the per-sample form
        # cost 2.4 million IMAS path parses on a 2500-sample, 960-source shot to
        # read 960 arrays, which was ~26 s against 0.16 s for the response
        # matrices it feeds.  The two blocks stay under their own guards so that
        # ``mode="pf_active"`` still works on an ODS carrying no passive-loop
        # current -- reading everything and slicing afterwards would not.
        coil_loop_curr = np.zeros((nbt, nbcoil + nbloop))
        if mode in ['vacuum', 'pf_active']:
            coil_loop_curr[:, :nbcoil] = np.column_stack(
                [np.asarray(pf[f"coil.{i_coil}.current.data"], dtype=float)
                 for i_coil in range(nbcoil)]
            )
        if mode in ['vacuum', 'pf_passive']:
            coil_loop_curr[:, nbcoil:] = np.column_stack(
                [np.asarray(pfp[f"loop.{i_loop}.current"], dtype=float)
                 for i_loop in range(nbloop)]
            )

        # Compute vacuum fields
        psi_out, br_out, bz_out = vaft.process.compute_vacuum_fields_1d(
            coil_loop_curr,
            psi_c,
            br_c,
            bz_c
        )

        # Plot if requested.  Rendering is delegated to vaft.plot; this
        # namespace only shapes the data into the view model.
        if plot_opt:
            _plot_vacuum_field_quantities(time_arr, psi_out, br_out, bz_out, rz, mode)
        return time_arr, psi_out, br_out, bz_out
    except KeyError as e:
        logger.error(f"Missing required data in ODS: {e}")
        raise

#: Response matrices for one grid and one machine, keyed by both.  They are a
#: pure function of geometry, so a time slider pays for them once instead of on
#: every frame -- 2.4 s against 2.1 ms for the contraction that uses them.
_VACUUM_MAP_CACHE: dict[tuple, tuple] = {}

#: How many cached grids to keep.  Each is (n_points x n_sources) floats three
#: times over, ~97 MB at 65x65 on VEST, so this is deliberately small.
_VACUUM_MAP_CACHE_LIMIT = 4

#: Vessel currents solved from one PF programme, keyed by that programme and
#: the machine.  A plot that hands the evaluator a private copy of the ODS each
#: time -- which is how a recipe avoids mutating its caller's -- would otherwise
#: repeat the same two-second eddy solve on every frame.
_VACUUM_EDDY_CACHE: dict[tuple, tuple] = {}

#: Two entries: each holds one current per loop per sample, ~19 MB on VEST.
_VACUUM_EDDY_CACHE_LIMIT = 2


def clear_vacuum_field_cache() -> None:
    """Release the cached vacuum response matrices and eddy solves.

    Together they can hold a few hundred megabytes for a session; a notebook
    that is done sliding through a start-up can give that back without
    reaching into private names.
    """
    _VACUUM_MAP_CACHE.clear()
    _VACUUM_EDDY_CACHE.clear()
    _CONNECTION_LENGTH_CACHE.clear()


def _machine_fingerprint(ods: ODS, sources: Optional[tuple] = None) -> tuple:
    """What the response matrices depend on, besides the observation points.

    Derived from :func:`_vacuum_sources` rather than restated, so a cached
    matrix can never outlive a geometry change it did not notice.  ``sources``
    lets a caller that has already extracted them pass them in: the
    extraction is 1480 path reads on VEST, and one evaluation asks three
    times.
    """
    src_r, src_z, turns, groups = sources if sources is not None else _vacuum_sources(ods)
    return (
        np.asarray(src_r, dtype=float).tobytes(),
        np.asarray(src_z, dtype=float).tobytes(),
        np.asarray(turns, dtype=float).tobytes(),
        tuple(groups),
    )


def _vacuum_response(ods: ODS, r_axis: ndarray, z_axis: ndarray, sources: Optional[tuple] = None):
    """Cached ``(Psi, Bz, Br)`` response of one grid to every coil and loop."""
    key = (
        _machine_fingerprint(ods, sources),
        r_axis.tobytes(),
        z_axis.tobytes(),
    )
    cached = _VACUUM_MAP_CACHE.get(key)
    if cached is None:
        mesh_r, mesh_z = np.meshgrid(r_axis, z_axis, indexing="ij")
        points = np.column_stack([mesh_r.ravel(), mesh_z.ravel()]).tolist()
        cached = compute_point_response_matrices_ods(ods, points)
        if len(_VACUUM_MAP_CACHE) >= _VACUUM_MAP_CACHE_LIMIT:
            _VACUUM_MAP_CACHE.pop(next(iter(_VACUUM_MAP_CACHE)))
        _VACUUM_MAP_CACHE[key] = cached
    return cached


def _solve_or_recall_eddy_currents(ods: ODS, sources: Optional[tuple] = None) -> None:
    """Fill in ``pf_passive`` currents, reusing an identical earlier solve.

    The vessel's response is fixed by the machine and the PF programme, so two
    ODS objects carrying the same coil waveforms have the same answer.  Solving
    it again costs about two seconds, which is most of what an interactive
    frame would otherwise spend.
    """
    pf = ods["pf_active"]
    time_base = np.asarray(pf["time"], dtype=float)
    coil_currents = np.column_stack([
        np.asarray(pf[f"coil.{i}.current.data"], dtype=float)
        for i in range(len(pf["coil"]))
    ]) if len(pf["coil"]) else np.zeros((time_base.size, 0))
    key = (_machine_fingerprint(ods, sources), time_base.tobytes(), coil_currents.tobytes())

    cached = _VACUUM_EDDY_CACHE.get(key)
    if cached is None:
        compute_eddy_currents(ods, plasma=[], ip=[])
        pfp = ods["pf_passive"]
        cached = (
            np.asarray(pfp["time"], dtype=float),
            np.column_stack([np.asarray(pfp[f"loop.{i}.current"], dtype=float)
                             for i in range(len(pfp["loop"]))]),
        )
        if len(_VACUUM_EDDY_CACHE) >= _VACUUM_EDDY_CACHE_LIMIT:
            _VACUUM_EDDY_CACHE.pop(next(iter(_VACUUM_EDDY_CACHE)))
        _VACUUM_EDDY_CACHE[key] = cached
        return

    passive_time, loop_currents = cached
    ods["pf_passive.time"] = passive_time
    for index in range(loop_currents.shape[1]):
        ods[f"pf_passive.loop.{index}.current"] = loop_currents[:, index]


def _vacuum_currents(ods: ODS, indices) -> ndarray:
    """Coil and passive-loop currents at the given samples of the PF time base.

    Returns ``(len(indices), nbcoil + nbloop)``, ordered ``[coils..., loops...]``
    to match the response matrices' columns.

    Every waveform is read once and then indexed, rather than re-read per
    sample: on VEST that is 960 IMAS path parses instead of 960 per time, which
    is the difference between a slider that moves and one that stutters.

    ``indices`` are positions on ``pf_active.time``, and the three the map
    differences for ``dpsi_dt`` have to be read on that one base.  The passive
    loops are therefore paired by time, not by position: ``pf_passive.time``
    is its own base, and an input whose base is shifted, decimated or merely a
    different length (a hand-built or foreign ODS; every vaft producer writes
    equal bases) used to be indexed as if it were the coil base, silently
    taking the wrong sample or failing with an ``IndexError``.  An unequal
    base is resampled onto the coil base once (:func:`vaft.process.
    resample_to_time`, so a finer passive record is low-passed rather than
    aliased) and then indexed like the coils; a requested instant that the
    passive record does not cover, beyond one coil step, is refused rather
    than clamped to the record's end.
    """
    pf, pfp = ods["pf_active"], ods["pf_passive"]
    take = np.asarray(indices, dtype=int).ravel()
    columns = [np.asarray(pf[f"coil.{i}.current.data"], dtype=float)[take]
               for i in range(len(pf["coil"]))]
    coil_time = np.asarray(pf["time"], dtype=float)
    loop_time = np.asarray(pfp["time"], dtype=float)
    loops = [np.asarray(pfp[f"loop.{i}.current"], dtype=float) for i in range(len(pfp["loop"]))]
    if loop_time.shape != coil_time.shape or not np.array_equal(loop_time, coil_time):
        from vaft.process.signal_processing import resample_to_time

        wanted = coil_time[take]
        step = float(np.median(np.diff(coil_time))) if coil_time.size > 1 else 0.0
        if wanted.min() < loop_time[0] - step or wanted.max() > loop_time[-1] + step:
            raise ValueError(
                f"pf_passive.time ({loop_time[0]:.6g}..{loop_time[-1]:.6g} s, {loop_time.size} samples) "
                f"does not cover the requested instant(s) {wanted.min():.6g}..{wanted.max():.6g} s on "
                f"pf_active.time ({coil_time[0]:.6g}..{coil_time[-1]:.6g} s, {coil_time.size} samples)"
            )
        resampled = [resample_to_time(loop_time, current, coil_time) for current in loops]
        for index, (current, projected) in enumerate(zip(loops, resampled)):
            # resample_to_time returns NaN where a record too short to
            # anti-alias would otherwise have been decimated into an alias:
            # say so instead of handing EFIT a NaN column.
            if np.isfinite(current).all() and not np.isfinite(projected[take]).all():
                raise ValueError(
                    f"pf_passive loop {index}: {loop_time.size} samples are too few to anti-alias "
                    f"onto pf_active.time ({coil_time.size} samples); the resampled current is NaN"
                )
        loops = resampled
    columns += [current[take] for current in loops]
    return np.column_stack(columns)


#: How much one cached grid's response may occupy, in bytes.  Three dense
#: (n_points x n_columns) float64 matrices, one column per coil or loop, so it
#: grows with the fourth power of the resolution -- 97 MB at 65 on VEST's 960
#: columns, 383 MB at 129.
_VACUUM_RESPONSE_BUDGET = 200 * 1024 ** 2


def _refuse_oversized_grid(
    ods: ODS, r_axis: ndarray, z_axis: ndarray, sources: Optional[tuple] = None
) -> None:
    """Refuse a grid whose cached response would not fit, naming one that does.

    Silently allocating several hundred megabytes -- and then keeping it, since
    the point of the cache is to keep it -- is worse than saying no.

    The estimate counts what is cached: :func:`compute_point_response_matrices_ods`
    sums a coil's elements into one column, so the width is the number of
    coils and loops, not of filaments -- on VEST 960 against 1480.  Counting
    filaments overstated the cost by half and refused grids that fit.
    """
    groups = (sources if sources is not None else _vacuum_sources(ods))[3]
    columns = len(set(groups))
    needed = 3 * r_axis.size * z_axis.size * columns * 8
    if needed <= _VACUUM_RESPONSE_BUDGET:
        return
    affordable = int(np.sqrt(_VACUUM_RESPONSE_BUDGET / (3 * columns * 8)))
    raise ValueError(
        f"a {r_axis.size}x{z_axis.size} grid over {columns} coils and loops "
        f"needs {needed / 1024 ** 2:.0f} MB of cached response matrices, above "
        f"the {_VACUUM_RESPONSE_BUDGET / 1024 ** 2:.0f} MB budget; "
        f"resolution={affordable} fits"
    )


def _vacuum_map_grid(ods: ODS, resolution: int) -> Tuple[ndarray, ndarray]:
    """The default ``(R, Z)`` grid: the limiter's bounding box.

    The limiter is the region the field is being read for -- where breakdown
    happens and where a null has to sit -- so that is what the map covers.  It
    is not source-free: on VEST several hundred coil filaments lie inside it,
    and a grid point landing on one reads a meaningless spike.  That is a
    question for the contour levels, not for the extent.
    """
    # _limiter_outline, not ods[...]: reading a missing OMAS path does not raise,
    # it creates the path, so the except below never fired and every caller --
    # the connection-length and Ejiri wrappers among them -- was handed back an
    # ODS with an empty wall it did not have before.
    wall_r, wall_z = _limiter_outline(ods)
    if wall_r is None:
        wall_r = wall_z = np.asarray([])
    if wall_r.size < 3:
        # No wall: fall back to the filaments' own extent, which at least
        # brackets the machine.
        src_r, src_z, _, _ = _vacuum_sources(ods)
        wall_r, wall_z = np.asarray(src_r), np.asarray(src_z)
    return (
        np.linspace(max(float(wall_r.min()), 1e-3), float(wall_r.max()), int(resolution)),
        np.linspace(float(wall_z.min()), float(wall_z.max()), int(resolution)),
    )


def compute_vacuum_field_map(
    ods: ODS,
    *,
    time: float,
    grid: Optional[Tuple[ndarray, ndarray]] = None,
    resolution: int = 65,
) -> Dict[str, ndarray]:
    """Vacuum flux and poloidal field on an ``(R, Z)`` grid at one time.

    Everything the startup maps are drawn from -- the flux surfaces, |B_p|, the
    decay index, the breakdown figure of merit -- comes from this one
    evaluation, so they are guaranteed to describe the same field.

    The response of the grid to each coil and loop is a pure function of
    geometry, so it is built once and cached; a different ``time`` then costs
    only the contraction with that instant's currents.  On VEST that is seconds
    once against milliseconds a frame, which is what makes a time slider usable.

    Only vacuum sources contribute: coils and vessel eddy currents, no plasma.
    Above roughly 10 kA of plasma current the map stops describing the machine.

    Parameters
    ----------
    ods
        Needs ``pf_active`` currents; passive-loop currents are solved with
        :func:`compute_eddy_currents` if they are not already stored.
    time
        Seconds.  Snapped to the nearest stored sample, not interpolated; the
        sample actually used comes back in the result.
    grid
        ``(r_axis, z_axis)``.  Defaults to the limiter's bounding box at
        ``resolution`` points a side.
    resolution
        Points per axis for the default grid.  Cost grows as its square: the
        cached matrices are three arrays of ``resolution**2 x n_sources``.

    Returns
    -------
    dict
        ``r``, ``z`` (the axes), and ``psi`` [Wb], ``b_r``, ``b_z`` [T],
        ``dpsi_dt`` [Wb/s], each shaped ``(len(r), len(z))``; plus ``time``,
        the stored sample used, and ``time_index``, its position on the PF time
        base.

    Notes
    -----
    ``psi`` is full weber, as the Green's functions return it, not weber per
    radian -- see :func:`vaft.data.eqdsk.ods_psi_to_wb_per_radian_factor`.
    """
    # Extracted once and handed down: the eddy key, the budget and the
    # response key all derive from the same filaments.
    sources = _vacuum_sources(ods)
    if "time" not in ods["pf_passive"]:
        # Geometry-only samples carry no passive-loop waveform; solve it rather
        # than refusing, matching compute_null_ods.
        _solve_or_recall_eddy_currents(ods, sources)

    if grid is None:
        r_axis, z_axis = _vacuum_map_grid(ods, resolution)
    else:
        r_axis = np.asarray(grid[0], dtype=float).ravel()
        z_axis = np.asarray(grid[1], dtype=float).ravel()
        if r_axis.size == 0 or z_axis.size == 0:
            raise ValueError("grid axes must each hold at least one point")

    time_base = np.asarray(ods["pf_active.time"], dtype=float)
    index = int(np.argmin(np.abs(time_base - float(time))))

    _refuse_oversized_grid(ods, r_axis, z_axis, sources)
    psi_response, bz_response, br_response = _vacuum_response(ods, r_axis, z_axis, sources)
    width = len(ods["pf_active.coil"]) + len(ods["pf_passive.loop"])
    psi_response = psi_response[:, :width]
    shape = (r_axis.size, z_axis.size)

    # dpsi/dt comes from the model's own flux at the neighbouring samples, so
    # the induced electric field belongs to the same field as everything else
    # rather than being spliced in from a measured loop voltage.  All three
    # samples are read in one pass over the waveforms.
    lo, hi = max(index - 1, 0), min(index + 1, time_base.size - 1)
    behind, currents, ahead = _vacuum_currents(ods, (lo, index, hi))

    psi = (psi_response @ currents).reshape(shape)
    b_z = (bz_response[:, :width] @ currents).reshape(shape)
    b_r = (br_response[:, :width] @ currents).reshape(shape)

    span = float(time_base[hi] - time_base[lo])
    if span > 0.0:
        dpsi_dt = ((psi_response @ (ahead - behind)) / span).reshape(shape)
    else:
        dpsi_dt = np.zeros(shape)

    return {
        "r": r_axis,
        "z": z_axis,
        "psi": psi,
        "b_r": b_r,
        "b_z": b_z,
        "dpsi_dt": dpsi_dt,
        "time": float(time_base[index]),
        "time_index": index,
    }

#: Connection-length maps, keyed by the field they were traced through, the
#: toroidal product, the wall and the tracing settings.
#: One map is a few thousand traced lines and costs seconds; a reader comparing
#: two instants, or a recipe drawing the Lloyd margin beside the field it comes
#: from, would otherwise pay for the same trace twice.
_CONNECTION_LENGTH_CACHE: dict[tuple, Dict[str, ndarray]] = {}

#: Four entries. Each is five float or bool arrays over the grid -- small beside
#: the response matrices, so the limit is about staleness, not memory.
_CONNECTION_LENGTH_CACHE_LIMIT = 4


def _vacuum_toroidal_product(ods: ODS, instant: float) -> float:
    """``tf.b_field_tor_vacuum_r`` at the stored sample nearest ``instant``.

    The TF product is on its own time base, sampled far more slowly than the PF
    programme, so it is matched by time and not by index (the trap that
    ``vaft`` has hit most often).
    """
    missing = (
        "tf.b_field_tor_vacuum_r is required for a connection length; without "
        "the toroidal field a field line has no pitch to follow"
    )
    # `in` checks, never a bare subscript: an OMAS read of an absent path
    # materialises an empty node in the caller's ODS.
    if "tf.b_field_tor_vacuum_r.data" not in ods:
        raise ValueError(missing)
    try:
        product = np.asarray(ods["tf.b_field_tor_vacuum_r.data"], dtype=float).ravel()
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(missing) from error
    # The product's own time node first, the IDS time base as the fallback: the
    # order the plot layer reads (recipes.TF_PRODUCT_TIME_PATHS), so the
    # breakdown map and the Lloyd margin accept the same inputs (cold review
    # plot F6).
    tf_time = None
    for path in ("tf.b_field_tor_vacuum_r.time", "tf.time"):
        if path not in ods:
            continue
        try:
            candidate = np.asarray(ods[path], dtype=float).ravel()
        except (KeyError, TypeError, ValueError):
            continue
        if candidate.size and candidate.size == product.size:
            tf_time = candidate
            break
    if product.size == 0 or tf_time is None:
        raise ValueError(missing)
    return float(product[int(np.argmin(np.abs(tf_time - instant)))])


def compute_connection_length_map_ods(
    ods: ODS,
    *,
    time: float,
    resolution: int = 33,
    dphi_deg: float = 2.0,
    max_length_m: float = 150.0,
) -> Dict[str, ndarray]:
    """Connection length over the vacuum field's grid, at one instant.

    Traces a field line from every grid point in both directions until it
    strikes the limiter, which is the quantity a breakdown threshold needs.
    The field is the
    vacuum field -- coils and vessel, no plasma -- because before breakdown
    there is nothing else.

    Args:
        ods: OMAS data structure carrying ``pf_active``, ``pf_passive``, ``tf``
            and ``wall``, with the vessel currents already solved.
        time: Instant to evaluate, snapped to the nearest stored PF sample [s].
        resolution: Points per axis of the tracing grid [-].
        dphi_deg: Fixed step in toroidal angle [deg].
        max_length_m: Path length at which to stop each direction [m].

    Returns:
        The mapping :func:`vaft.process.equilibrium.connection_length_map`
        returns -- ``length_m``, ``forward_m``, ``backward_m``, ``saturated``
        and ``outside`` -- plus the ``r`` and ``z`` axes it was evaluated on and
        the ``time`` and ``time_index`` actually used.

    Raises:
        ValueError: The toroidal field product or the limiter outline is missing.

    Notes:
        A map is much more expensive than the field it is traced through: the
        field is one contraction of a cached response, milliseconds, while this
        steps thousands of lines and costs seconds.  The default grid is
        therefore coarser than the field map's, and the result is cached by the
        field it was traced through, the toroidal product, the wall and the
        tracing settings -- never by machine geometry alone, which every shot on
        one machine shares.  Measured on VEST's
        packaged shot at the breakdown onset: 6.5 s at 33x33, 22 s at 65x65.
    """
    grid = compute_vacuum_field_map(ods, time=time, resolution=resolution)
    product = _vacuum_toroidal_product(ods, grid["time"])

    # Read through _limiter_outline, not ods[...]: a missing OMAS path does not
    # raise, it returns an empty array and creates the path in the caller's ODS,
    # so a try/except KeyError here never fired and left an empty wall behind.
    wall_r, wall_z = _limiter_outline(ods)
    if wall_r is None:
        raise ValueError(
            "a limiter outline is required for a connection length; without a wall "
            "nothing terminates a field line"
        )

    # Keyed on what the length is a function of -- the field on this grid, the
    # toroidal product and the wall -- and not on the machine's geometry: every
    # VEST shot shares that geometry, so a geometry key hands one shot's lengths
    # to the next shot that asks at the same sample index.
    key = (
        grid["r"].tobytes(),
        grid["z"].tobytes(),
        np.ascontiguousarray(grid["b_r"]).tobytes(),
        np.ascontiguousarray(grid["b_z"]).tobytes(),
        product,
        wall_r.tobytes(),
        wall_z.tobytes(),
        float(dphi_deg),
        float(max_length_m),
    )
    cached = _CONNECTION_LENGTH_CACHE.get(key)
    if cached is None:
        from vaft.process.equilibrium import (
            connection_length_map,
            make_vacuum_field_interpolator,
        )

        b_field = make_vacuum_field_interpolator(
            grid["r"], grid["z"], grid["b_r"], grid["b_z"], product
        )
        mesh_r, mesh_z = np.meshgrid(grid["r"], grid["z"], indexing="ij")
        cached = connection_length_map(
            mesh_r,
            mesh_z,
            b_field,
            wall_r=wall_r,
            wall_z=wall_z,
            dphi=np.deg2rad(float(dphi_deg)),
            max_length_m=float(max_length_m),
        )
        if len(_CONNECTION_LENGTH_CACHE) >= _CONNECTION_LENGTH_CACHE_LIMIT:
            _CONNECTION_LENGTH_CACHE.pop(next(iter(_CONNECTION_LENGTH_CACHE)))
        _CONNECTION_LENGTH_CACHE[key] = cached

    return {
        **cached,
        "r": grid["r"],
        "z": grid["z"],
        "time": grid["time"],
        "time_index": grid["time_index"],
    }


def compute_ejiri_mirror_proxy_ods(
    ods: ODS,
    *,
    time: float,
    r_start: float,
    resolution: int = 65,
    z_fit: Optional[float] = None,
    dphi_deg: float = 1.0,
    max_length_m: float = 150.0,
) -> Dict[str, Any]:
    """Ejiri mirror-confinement proxy in the vacuum field, at one instant.

    Whether the configuration could hold an electron an EC wave produced at
    ``r_start`` -- the geometric half of the Ejiri EC start-up proxy.  The field is the vacuum
    field, coils and vessel with no plasma, because the model is for the
    configuration before breakdown.

    Args:
        ods: OMAS data structure carrying ``pf_active``, ``pf_passive``, ``tf``
            and ``wall``, with the vessel currents already solved.
        time: Instant to evaluate, snapped to the nearest stored PF sample [s].
        r_start: Major radius the electron starts at on the midplane [m].
            Deliberately required rather than defaulted: the usual choice is the
            electron-cyclotron resonance,
            :func:`vaft.formula.startup.electron_cyclotron_resonance_radius`, but
            which harmonic and which launcher is the caller's decision.
        resolution: Points per axis of the vacuum-field grid the line is traced
            through [-].
        z_fit: Half-height of the midplane parabola fit; ``None`` takes the
            process default [m].
        dphi_deg: Fixed step in toroidal angle [deg].
        max_length_m: Path length at which to stop each branch; the default
            matches the process function's, where VEST converges [m].

    Returns:
        The mapping :func:`vaft.process.equilibrium.ejiri_mirror_geometry`
        returns -- ``r_start``, ``r_inboard_limiter``, ``curvature_radius``,
        ``z_max``, ``alpha``, ``f3``, ``mirror`` and the per-branch diagnostics --
        plus the ``time`` and ``time_index`` actually used.

    Raises:
        ValueError: The toroidal field product or the limiter outline is
            missing, or the process function rejects the geometry.

    Notes:
        The wall is read from the same path as
        :func:`compute_connection_length_map_ods`, so the two agree on what
        terminates a line.  ``r_inboard_limiter`` is limiter-sensitive, so a
        stub outline gives a stub answer; this does not normalise the wall.
    """
    grid = compute_vacuum_field_map(ods, time=time, resolution=resolution)
    product = _vacuum_toroidal_product(ods, grid["time"])
    wall_r, wall_z = _limiter_outline(ods)
    if wall_r is None:
        raise ValueError(
            "a limiter outline is required for the Ejiri proxy; without a wall "
            "neither the inboard limiter nor the end of a field line exists"
        )

    # The private kernel rather than the public function, so its saturation
    # warning blames this function's caller instead of this line.
    from vaft.process.equilibrium import (
        _ejiri_mirror_geometry,
        make_vacuum_field_interpolator,
    )

    b_field = make_vacuum_field_interpolator(
        grid["r"], grid["z"], grid["b_r"], grid["b_z"], product
    )
    result = _ejiri_mirror_geometry(
        float(r_start),
        b_field,
        wall_r=wall_r,
        wall_z=wall_z,
        z_fit=z_fit,
        dphi=np.deg2rad(float(dphi_deg)),
        max_length_m=float(max_length_m),
    )
    return {**result, "time": grid["time"], "time_index": grid["time_index"]}


# ---------------------------------------------------------------------------
# Startup proxies: the vacuum quantities a startup tutorial reads, as arrays.
# Each is a reading of an evaluator above -- the point response,
# the cached vacuum map, the connection-length trace -- so they agree with the
# maps and the plot recipes by construction rather than by re-derivation.
# ---------------------------------------------------------------------------

#: The ECRH source VEST pre-ionises with [Hz].
EC_FREQUENCY_VEST_HZ = 2.45e9


#: Fill window read ahead of breakdown by :func:`compute_prefill_pressure_ods` [s].
PREFILL_WINDOW_S = 0.02


def compute_prefill_pressure_ods(ods: ODS, *, before: float, window_s: float = PREFILL_WINDOW_S) -> float:
    """The fill pressure a breakdown saw, from the barometry, in pascal.

    The median of ``barometry.gauge.0.pressure`` over the ``window_s`` ahead of
    ``before``, i.e. samples in ``[before - window_s, before)`` (all samples
    when none fall there). The window matters: the gauge is stored over the
    whole discharge, and a median over everything before breakdown is
    dominated by the base vacuum before the gas puff -- on shot 39915 that is
    0.28 mPa against a 2.9 mPa fill. A gauge with no sample inside the window
    gives its last reading ahead of ``before``. The window can still miss the
    fill on a shot whose puff comes late -- 41524 and 41672 read near base
    vacuum here -- so compare the value against the gauge trace before trusting
    a Lloyd threshold built on it. The median and not
    the mean: a Penning gauge spikes, and one spike moves a mean far enough to
    matter inside the logarithm of a Lloyd threshold. This is the definition
    the ``lloyd_margin`` vacuum-field plot uses; it is public here so every
    caller reads the same number.

    Args:
        ods: structure carrying ``barometry.gauge.0.pressure``.
        before: instant the fill is read ahead of [s], normally the breakdown
            onset.
        window_s: how far ahead of ``before`` the fill is read [s].

    Returns:
        The prefill pressure [Pa].

    Raises:
        ValueError: the gauge carries no samples.
    """
    from vaft.ods_access import path_value

    pressure = path_value(ods, "barometry.gauge.0.pressure.data")
    stamps = path_value(ods, "barometry.gauge.0.pressure.time")
    if pressure is None or stamps is None or len(pressure) == 0:
        raise ValueError(
            "barometry.gauge.0.pressure is required for a prefill pressure; "
            "without it there is no Townsend threshold"
        )
    pressure = np.asarray(pressure, dtype=float)
    stamps = np.asarray(stamps, dtype=float)
    if not window_s > 0:
        raise ValueError(f"window_s must be positive; got {window_s!r}")
    finite = np.isfinite(pressure)
    ahead = pressure[finite & (stamps < float(before)) & (stamps >= float(before) - float(window_s))]
    if ahead.size:
        return float(np.median(ahead))
    # A gauge slower than the window: the last reading ahead of the instant.
    # Never the whole record -- ahead of the puff that is base vacuum.
    earlier = np.flatnonzero(finite & (stamps < float(before)))
    if earlier.size == 0:
        raise ValueError(
            f"barometry.gauge.0.pressure has no finite sample before t = {float(before):.6g} s"
        )
    return float(pressure[earlier[-1]])


def _limiter_outline(ods: ODS) -> Tuple[Optional[ndarray], Optional[ndarray]]:
    """``(wall_r, wall_z)`` of limiter unit 0, or ``(None, None)`` without one.

    Read through :func:`vaft.ods_access.path_value` so an ODS without a wall is
    not given an empty one.
    """
    from vaft.ods_access import path_value

    wall_r = path_value(ods, "wall.description_2d.0.limiter.unit.0.outline.r")
    wall_z = path_value(ods, "wall.description_2d.0.limiter.unit.0.outline.z")
    if wall_r is None or wall_z is None:
        return None, None
    wall_r = np.asarray(wall_r, dtype=float)
    wall_z = np.asarray(wall_z, dtype=float)
    if wall_r.size < 3 or wall_r.shape != wall_z.shape:
        return None, None
    return wall_r, wall_z


def _inside_limiter(wall_r: Optional[ndarray], wall_z: Optional[ndarray], r, z) -> ndarray:
    """Which ``(r, z)`` points lie inside the limiter; all of them without one."""
    r = np.asarray(r, dtype=float)
    z = np.broadcast_to(np.asarray(z, dtype=float), r.shape)
    if wall_r is None:
        return np.ones(r.shape, dtype=bool)
    # Imported as a module rather than importing its Path class: this file
    # takes filesystem paths and must never shadow pathlib.Path.
    import matplotlib.path as _mpl_path

    polygon = _mpl_path.Path(np.column_stack([wall_r, wall_z]))
    return polygon.contains_points(np.column_stack([r.ravel(), z.ravel()])).reshape(r.shape)


def compute_startup_proxies_ods(
    ods: ODS,
    *,
    rz: Tuple[float, float] = (0.4, 0.0),
    dr: float = 0.01,
    mode: str = "vacuum",
) -> Dict[str, Any]:
    """Vertical field, loop voltage and decay index at one point, over the whole PF time base.

    The three vacuum proxies a startup is judged by, as time traces from one
    point response: ``(Psi, Bz, Br)`` at ``(R, Z)`` and ``B_z`` at
    ``(R - dr, Z)`` and ``(R + dr, Z)``, contracted with every sample's coil
    and vessel currents at once -- no per-time loop.

    * ``v_loop = -dpsi/dt`` at ``rz`` [V], the sign and the derivative
      (:func:`vaft.process.time_derivative`) of
      :func:`compute_startup_loop_voltage_ods`.
    * ``decay_index = -(R / B_z) dB_z/dR`` [-], with ``dB_z/dR`` the central
      difference across ``2 dr``. That is what
      :func:`compute_decay_index_ods` evaluates at an interior sample of its
      line (``np.gradient``), so at ``dr = 0.01`` it reproduces that function's
      default 41-point, 0.25-0.65 m line at R = 0.4 m. The index is a ratio of
      ``B_z`` to its own derivative, so it does not depend on the COCOS sign
      of ``B_z``; ``nan`` where ``B_z`` vanishes.

    Args:
        ods: structure carrying pf_active currents and pf_active/pf_passive
            geometry. With ``mode`` ``'vacuum'`` or ``'pf_passive'`` and no
            stored passive-loop currents, the vessel currents are solved
            (and stored) first, as :func:`compute_vacuum_field_map` does.
        rz: observation point ``(R, Z)`` [m].
        dr: half-width of the radial difference for the decay index [m].
        mode: ``'vacuum'`` (coils and eddy currents), ``'pf_active'`` or
            ``'pf_passive'``, as :func:`compute_point_vacuum_fields_ods`.

    Returns:
        ``time`` [s], ``b_z`` [T], ``b_r`` [T], ``psi`` [Wb, full weber],
        ``v_loop`` [V], ``decay_index`` [-], each one value per PF sample; and
        ``r``, ``z`` [m], ``dr`` [m], ``mode``.

    Raises:
        ValueError: an unknown ``mode``, a non-positive ``dr`` or ``R - dr``,
            or a flux that is entirely non-finite (a failed eddy solve).

    Notes:
        Uses the exact-elliptic response
        (:func:`compute_point_response_matrices_ods`), not the polynomial one
        behind :func:`compute_point_vacuum_fields_ods`; on VEST's packaged
        shot the two agree to ~1e-7 relative in ``B_z`` and ``psi``.
    """
    from vaft.process import time_derivative

    if mode not in ("vacuum", "pf_active", "pf_passive"):
        raise ValueError(f"Invalid mode: {mode}. Must be one of: vacuum, pf_active, pf_passive")
    r0, z0, dr = float(rz[0]), float(rz[1]), float(dr)
    if not dr > 0.0 or not r0 - dr > 0.0:
        raise ValueError(f"need dr > 0 and R - dr > 0; got R={r0}, dr={dr}")

    # Checked, not read: indexing an absent IDS on an OMAS ODS creates it in
    # the caller's structure.
    for ids_name in ("pf_active", "pf_passive"):
        if ids_name not in ods:
            raise ValueError(f"{ids_name} is required for the startup proxies; the ODS has none")
    sources = _vacuum_sources(ods)
    if mode != "pf_active" and "time" not in ods["pf_passive"]:
        _solve_or_recall_eddy_currents(ods, sources)

    pf, pfp = ods["pf_active"], ods["pf_passive"]
    time_arr = np.asarray(pf["time"], dtype=float)
    nbcoil, nbloop = len(pf["coil"]), len(pfp["loop"])
    currents = np.zeros((time_arr.size, nbcoil + nbloop))
    if mode in ("vacuum", "pf_active") and nbcoil:
        currents[:, :nbcoil] = np.column_stack(
            [np.asarray(pf[f"coil.{i}.current.data"], dtype=float) for i in range(nbcoil)]
        )
    if mode in ("vacuum", "pf_passive") and nbloop:
        currents[:, nbcoil:] = np.column_stack(
            [np.asarray(pfp[f"loop.{i}.current"], dtype=float) for i in range(nbloop)]
        )

    psi_response, bz_response, br_response = compute_point_response_matrices_ods(
        ods, [[r0, z0], [r0 - dr, z0], [r0 + dr, z0]]
    )
    psi = currents @ psi_response[0]
    b_z = currents @ bz_response.T  # (n_time, 3): centre, inner, outer
    b_r = currents @ br_response[0]
    if not np.isfinite(psi).any():
        raise ValueError(
            "the vacuum flux at this point is entirely non-finite; the eddy-current "
            "solve produced NaN (singular impedance matrix)"
        )

    with np.errstate(divide="ignore", invalid="ignore"):
        decay_index = -r0 * (b_z[:, 2] - b_z[:, 1]) / (2.0 * dr) / b_z[:, 0]
    return {
        "time": time_arr,
        "b_z": b_z[:, 0],
        "b_r": b_r,
        "psi": psi,
        "v_loop": -time_derivative(time_arr, psi),
        "decay_index": np.where(np.isfinite(decay_index), decay_index, np.nan),
        "r": r0,
        "z": z0,
        "dr": dr,
        "mode": mode,
    }


def compute_vacuum_midplane_profiles_ods(
    ods: ODS,
    *,
    time: float,
    z: float = 0.0,
    resolution: int = 65,
    p_Pa: Optional[float] = None,
    ec_frequency_Hz: float = EC_FREQUENCY_VEST_HZ,
    dphi_deg: float = 2.0,
    max_length_m: float = 150.0,
    trace_connection_length: bool = True,
) -> Dict[str, Any]:
    """Radial profiles of the vacuum startup quantities along one row of the vacuum map.

    Every profile is a row of :func:`compute_vacuum_field_map` at the grid
    height nearest ``z`` -- the same evaluation the vacuum-field plots draw --
    so a profile and a map at the same instant cannot disagree.

    * ``b_poloidal = sqrt(B_R^2 + B_Z^2)`` [T].
    * ``e_toroidal = |E_phi|``, ``E_phi = -(dpsi/dt) / (2 pi R)`` [V/m], the
      magnitude as the start-up chain takes it.
    * ``v_loop = 2 pi R E_phi = -dpsi/dt`` [V], signed as
      :func:`compute_startup_loop_voltage_ods`.
    * ``breakdown_figure = |E_phi| |B_phi| / |B_p|`` [V/m], the empirical
      Lloyd figure of merit the ``breakdown`` vacuum map draws, with
      ``B_phi = (R_0 B_0) / R`` from ``tf.b_field_tor_vacuum_r``.
    * ``lloyd_margin = |E_phi| / E_BD(p, L)`` [-], with ``L`` the connection
      length traced (both directions, to limiter unit 0) from each point of the
      row only, through the same field and with the same settings as
      :func:`compute_connection_length_map_ods`; ``nan`` where ``A p L <= 1``
      and no threshold exists.
    * ``r_ecr = |R_0 B_0| / B_ECR(f)`` [m], the fundamental electron-cyclotron
      resonance radius.

    Args:
        ods: structure carrying pf_active/pf_passive (vessel currents solved if
            absent), and, for the toroidal-field quantities, ``tf``; for the
            margin, ``wall`` and ``barometry`` (or ``p_Pa``).
        time: instant, snapped to the nearest stored PF sample [s].
        z: height of the row; the nearest grid row is used and returned [m].
        resolution: points per axis of the vacuum map [-].
        p_Pa: fill pressure for the Lloyd threshold [Pa]; defaults to
            :func:`compute_prefill_pressure_ods` before the map's instant.
        ec_frequency_Hz: ECRH source frequency [Hz].
        dphi_deg: toroidal step of the connection-length trace [deg].
        max_length_m: per-direction trace limit [m].
        trace_connection_length: trace the row's connection length; ``False``
            skips the seconds-long trace, leaving ``connection_length_m``,
            ``lloyd_threshold`` and ``lloyd_margin`` ``nan`` -- for a caller
            that draws only the field quantities.

    Returns:
        ``r`` [m] (the grid axis) and, one value per ``r``: ``b_z``, ``b_r``,
        ``b_poloidal``, ``b_toroidal`` [T], ``e_toroidal`` [V/m], ``v_loop``
        [V], ``breakdown_figure`` [V/m], ``connection_length_m`` [m],
        ``lloyd_threshold`` [V/m], ``lloyd_margin`` [-], ``inside`` [bool];
        scalars ``z`` [m] (row used), ``p_Pa`` [Pa], ``b_field_tor_vacuum_r``
        [T m], ``r_ecr`` [m], ``ec_frequency_Hz`` [Hz], ``time`` [s],
        ``time_index`` and ``row_index``.

    Notes:
        Points outside limiter unit 0 are ``nan`` in every profile, as the
        vacuum maps mask them: there the field is the conductors' own. Without
        ``tf`` the toroidal-field quantities and the margin are ``nan``;
        without a barometry (and no ``p_Pa``) the threshold and the margin are
        ``nan``; without a wall nothing is masked and the margin is ``nan``.
        No empirical threshold on ``breakdown_figure`` is applied here.
    """
    import warnings

    from vaft.formula.equilibrium import poloidal_field_magnitude, toroidal_electric_field
    from vaft.formula.startup import (
        breakdown_margin,
        electron_cyclotron_resonance_radius,
        lloyd_breakdown_field,
        lloyd_figure_of_merit,
    )

    grid = compute_vacuum_field_map(ods, time=time, resolution=int(resolution))
    r_axis = grid["r"]
    row = int(np.argmin(np.abs(grid["z"] - float(z))))
    z_row = float(grid["z"][row])

    b_z = grid["b_z"][:, row]
    b_r = grid["b_r"][:, row]
    dpsi_dt = grid["dpsi_dt"][:, row]
    b_poloidal = poloidal_field_magnitude(b_r, b_z)
    e_toroidal = np.abs(toroidal_electric_field(r_axis, dpsi_dt))
    v_loop = -dpsi_dt

    try:
        product = _vacuum_toroidal_product(ods, grid["time"])
    except ValueError:
        product = float("nan")
    b_toroidal = product / r_axis
    figure = lloyd_figure_of_merit(e_toroidal, b_toroidal, b_poloidal)
    r_ecr = (
        float(electron_cyclotron_resonance_radius(product, float(ec_frequency_Hz)))
        if np.isfinite(product) else float("nan")
    )

    wall_r, wall_z = _limiter_outline(ods)
    inside = _inside_limiter(wall_r, wall_z, r_axis, z_row)

    length = np.full(r_axis.shape, np.nan)
    if trace_connection_length and wall_r is not None and np.isfinite(product):
        from vaft.process.equilibrium import connection_length_map, make_vacuum_field_interpolator

        b_field = make_vacuum_field_interpolator(
            r_axis, grid["z"], grid["b_r"], grid["b_z"], product
        )
        traced = connection_length_map(
            r_axis, np.full(r_axis.shape, z_row), b_field,
            wall_r=wall_r, wall_z=wall_z,
            dphi=np.deg2rad(float(dphi_deg)), max_length_m=float(max_length_m),
        )
        length = np.asarray(traced["length_m"], dtype=float)

    if p_Pa is not None:
        pressure = float(p_Pa)
    else:
        try:
            pressure = compute_prefill_pressure_ods(ods, before=grid["time"])
        except ValueError:
            pressure = float("nan")
    if np.isfinite(pressure) and pressure > 0.0:
        with warnings.catch_warnings():
            # Below A p L = 1 there is no threshold; on a profile that is a
            # region, not an incident.
            warnings.simplefilter("ignore", RuntimeWarning)
            threshold = lloyd_breakdown_field(pressure, length)
        margin = breakdown_margin(e_toroidal, threshold)
    else:
        threshold = np.full(r_axis.shape, np.nan)
        margin = np.full(r_axis.shape, np.nan)

    def _masked(values):
        return np.where(inside, np.asarray(values, dtype=float), np.nan)

    return {
        "r": r_axis,
        "z": z_row,
        "b_z": _masked(b_z),
        "b_r": _masked(b_r),
        "b_poloidal": _masked(b_poloidal),
        "b_toroidal": _masked(b_toroidal),
        "e_toroidal": _masked(e_toroidal),
        "v_loop": _masked(v_loop),
        "breakdown_figure": _masked(figure),
        "connection_length_m": _masked(length),
        "lloyd_threshold": _masked(threshold),
        "lloyd_margin": _masked(margin),
        "inside": inside,
        "p_Pa": pressure,
        "b_field_tor_vacuum_r": product,
        "r_ecr": r_ecr,
        "ec_frequency_Hz": float(ec_frequency_Hz),
        "time": grid["time"],
        "time_index": grid["time_index"],
        "row_index": row,
    }


def compute_camera_visible_vacuum_field_lines(
    ods: ODS,
    *,
    shot: int,
    time: float,
    seeds,
    resolution: int = 65,
    phi0: float = 0.0,
    dphi_deg: float = 1.0,
    max_length_m: float = 30.0,
    max_turns: Optional[float] = None,
    pose_path: Optional[str] = None,
    intrinsics_path: Optional[str] = None,
    projection: Any = None,
    image_size: Optional[Tuple[int, int]] = None,
) -> List[Dict[str, Any]]:
    """Vacuum field lines from ``(R, Z)`` seeds, projected into FAST-camera pixels.

    For a discharge that has not broken down there is no equilibrium, so the
    field is the vacuum one: the poloidal part from the cached
    :func:`compute_vacuum_field_map` at ``resolution`` through
    :func:`vaft.process.equilibrium.make_vacuum_field_interpolator`, the
    toroidal part ``R_0 B_0 / R`` from ``tf.b_field_tor_vacuum_r`` at the same
    instant. It never falls back to an equilibrium. Each seed is traced in both
    directions (:func:`vaft.process.equilibrium.trace_field_line`) until it
    leaves limiter unit 0, the map's grid, or ``max_length_m`` per direction,
    then projected with :func:`camera_projection_for` -- the same calibrated
    model :func:`compute_camera_visible_field_line_overlay` uses.

    Args:
        ods: structure carrying pf_active/pf_passive, ``tf`` and (for wall
            termination) ``wall``.
        shot: shot whose packaged camera pose is used (ignored with
            ``projection``).
        time: instant, snapped to the nearest PF sample [s].
        seeds: sequence of ``(R, Z)`` starting points [m].
        resolution: points per axis of the vacuum map [-].
        phi0: starting toroidal angle [rad].
        dphi_deg: toroidal RK4 step [deg].
        max_length_m: path-length limit per direction [m].
        max_turns: optional limit on toroidal turns per direction [-]; the
            trace is cut to ``|phi - phi0| <= 2 pi max_turns``.
        pose_path, intrinsics_path: external calibration files.
        projection: a ready :class:`vaft.process.camera_geometry.CameraProjection`.
        image_size: ``(width, height)`` [px]; defaults to the packaged
            intrinsics' ``image_size``.

    Returns:
        One dict per seed: ``seed`` ``(R, Z)``; ``r``, ``z`` [m], ``phi``
        [rad] along the trace in increasing ``phi``; ``u``, ``v`` [px]
        (column, row; ``nan`` where the projection is not valid);
        ``valid`` (projection trusted) and ``in_image`` (valid and within
        ``image_size``) masks; ``termination_reason``; ``length_m`` [m], the
        total traced length; ``inside_wall`` whether the seed started inside
        the limiter; ``image_size``; ``time`` [s] and ``time_index``.

    Raises:
        ValueError: ``tf.b_field_tor_vacuum_r`` is missing -- a vacuum line
            has no pitch without it.
        FileNotFoundError: no pose is packaged for ``shot``.

    Notes:
        A seed outside the limiter is not traced: its record holds the seed
        alone with ``termination_reason = 'seed_outside_wall'``.
    """
    from vaft.process.equilibrium import make_vacuum_field_interpolator

    grid = compute_vacuum_field_map(ods, time=time, resolution=int(resolution))
    product = _vacuum_toroidal_product(ods, grid["time"])
    b_field = make_vacuum_field_interpolator(
        grid["r"], grid["z"], grid["b_r"], grid["b_z"], product
    )
    wall_r, wall_z = _limiter_outline(ods)
    r_bounds = (float(grid["r"].min()), float(grid["r"].max()))
    z_bounds = (float(grid["z"].min()), float(grid["z"].max()))

    if projection is None:
        projection = camera_projection_for(
            shot, pose_path=pose_path, intrinsics_path=intrinsics_path
        )
    if image_size is None:
        image_size = _load_camera_intrinsics(intrinsics_path)["image_size"]
    width, height = (int(image_size[0]), int(image_size[1]))

    records = []
    for seed in seeds:
        r_seed, z_seed = float(seed[0]), float(seed[1])
        inside = bool(_inside_limiter(wall_r, wall_z, np.array([r_seed]), z_seed)[0])
        in_grid = r_bounds[0] <= r_seed <= r_bounds[1] and z_bounds[0] <= z_seed <= z_bounds[1]
        if not inside or not in_grid:
            phi = np.array([float(phi0)])
            r_line, z_line = np.array([r_seed]), np.array([z_seed])
            reason = "seed_outside_wall" if not inside else "seed_outside_grid"
            length = 0.0
        else:
            trace = trace_field_line(
                r_seed, z_seed, float(phi0), b_field,
                dphi=np.deg2rad(float(dphi_deg)), max_length_m=float(max_length_m),
                direction="both", wall_r=wall_r, wall_z=wall_z,
                r_bounds=r_bounds, z_bounds=z_bounds,
            )
            phi, r_line, z_line = trace["phi"], trace["R"], trace["Z"]
            reason = trace["termination_reason"]
            if max_turns is not None:
                keep = np.abs(phi - float(phi0)) <= 2.0 * np.pi * float(max_turns) + 1e-12
                if not keep.all():
                    reason = f"{reason}; cut at max_turns={float(max_turns):g}"
                phi, r_line, z_line = phi[keep], r_line[keep], z_line[keep]
            if phi.size > 1:
                segments = np.sqrt(
                    np.diff(r_line) ** 2 + np.diff(z_line) ** 2
                    + (0.5 * (r_line[:-1] + r_line[1:]) * np.diff(phi)) ** 2
                )
                length = float(np.sum(segments))
            else:
                length = 0.0

        pixel_uv, valid = projection.project(trajectory_world_points(r_line, z_line, phi))
        u = np.where(valid, pixel_uv[:, 0], np.nan)
        v = np.where(valid, pixel_uv[:, 1], np.nan)
        with np.errstate(invalid="ignore"):
            in_image = valid & (u >= 0.0) & (u < width) & (v >= 0.0) & (v < height)
        records.append({
            "seed": (r_seed, z_seed),
            "r": r_line,
            "z": z_line,
            "phi": phi,
            "u": u,
            "v": v,
            "valid": valid,
            "in_image": in_image,
            "termination_reason": reason,
            "length_m": length,
            "inside_wall": inside,
            "image_size": (width, height),
            "time": grid["time"],
            "time_index": grid["time_index"],
        })
    return records


def compute_null_ods(ods, time):
    """Compute poloidal flux (psi) on grid at given time using coil and eddy currents.
    
    Args:
        ods: OMAS data structure with PF coil and loop data
        time: Time point for computation
    
    Returns:
        Tuple of (psi_reshaped, R_mesh, Z_mesh)
    """
    cpsi = compute_grid_response_ods(ods)
    if 'time' not in ods['pf_passive']:
        # Geometry-only samples carry no passive-loop waveform; solve it from
        # the active-coil currents instead of requiring it to be stored.
        compute_eddy_currents(ods, plasma=[], ip=[])
    time_eddy = ods['pf_passive']['time']
    time_idx = np.argmin(np.abs(time_eddy - time))
    coil_current = np.array([ods['pf_active'][f'coil.{i}.current.data'][time_idx] for i in range(len(ods['pf_active']['coil']))])
    eddy_current = np.array([ods['pf_passive'][f'loop.{i}.current'][time_idx] for i in range(len(ods['pf_passive']['loop']))])
    
    currents_combined = np.concatenate((coil_current, eddy_current))
    psi_flat = np.dot(cpsi, currents_combined)
    
    rgrid = ods['equilibrium']['time_slice.0.profiles_2d.0.grid.dim1']
    zgrid = ods['equilibrium']['time_slice.0.profiles_2d.0.grid.dim2']
    
    R_mesh, Z_mesh = np.meshgrid(rgrid, zgrid)
    psi_reshaped = psi_flat.reshape(len(zgrid), len(rgrid))

    return psi_reshaped, R_mesh, Z_mesh

def compute_core_profile_psi(
    ods: ODS,
    option: str = 'n_e',
    time_slice: Optional[int] = None
    ) -> Tuple[ndarray, ndarray, ndarray]:
    """Compute core profile in psi_norm coordinate system.
    
    Args:
        ods: OMAS data structure
        option: Profile option ('n_e', 't_e', 'n_i', 't_i')
        time_slice: Time slice index (None = use first available)
    
    Returns:
        Tuple of (psi_norm, profile_1d, time_value)
    """
    from vaft.omas.update import update_equilibrium_profiles_1d_normalized_psi
    
    # Basic availability checks
    if 'core_profiles.profiles_1d' not in ods:
        raise KeyError("core_profiles.profiles_1d not found in ODS")
    if 'equilibrium.time_slice' not in ods or not len(ods['equilibrium.time_slice']):
        raise KeyError("equilibrium.time_slice not found in ODS")
    
    # Determine time slice
    if time_slice is None:
        cp_idx = 0
    else:
        cp_idx = time_slice if time_slice < len(ods['core_profiles.profiles_1d']) else 0
    
    cp_ts = ods['core_profiles.profiles_1d'][cp_idx]
    
    # Get time
    if 'time' in cp_ts:
        cp_time = float(cp_ts['time'])
    elif 'core_profiles.time' in ods and cp_idx < len(ods['core_profiles.time']):
        cp_time = float(ods['core_profiles.time'][cp_idx])
    else:
        cp_time = float(cp_idx)
    
    # Find matching equilibrium time slice
    equil_times = []
    for idx in range(len(ods['equilibrium.time_slice'])):
        eq_ts = ods['equilibrium.time_slice'][idx]
        if 'time' in eq_ts:
            equil_times.append(float(eq_ts['time']))
        elif 'equilibrium.time' in ods and idx < len(ods['equilibrium.time']):
            equil_times.append(float(ods['equilibrium.time'][idx]))
        else:
            equil_times.append(float(idx))
    
    equil_times = np.asarray(equil_times)
    equil_idx = np.argmin(np.abs(equil_times - cp_time))
    eq_ts = ods['equilibrium.time_slice'][equil_idx]
    
    # Get core profile data
    grid = cp_ts['grid'] if 'grid' in cp_ts else (ods['core_profiles.grid'] if 'core_profiles.grid' in ods else ODS())
    if 'rho_tor_norm' not in grid:
        raise KeyError(f"rho_tor_norm grid missing for core_profiles.profiles_1d[{cp_idx}]")
    
    rho_tor_norm_cp = np.asarray(grid['rho_tor_norm'], float)
    
    # Get profile data based on option
    if option == 'n_e':
        if 'electrons.density' not in cp_ts:
            raise KeyError(f"electrons.density missing in core_profiles.profiles_1d[{cp_idx}]")
        profile_1d_rho = np.asarray(cp_ts['electrons.density'], float)
    elif option == 't_e':
        if 'electrons.temperature' not in cp_ts:
            raise KeyError(f"electrons.temperature missing in core_profiles.profiles_1d[{cp_idx}]")
        profile_1d_rho = np.asarray(cp_ts['electrons.temperature'], float)
    elif option == 'n_i':
        if 'ion' not in cp_ts or len(cp_ts['ion']) == 0:
            raise KeyError(f"ion array missing in core_profiles.profiles_1d[{cp_idx}]")
        # Sum all ion densities
        profile_1d_rho = np.zeros_like(rho_tor_norm_cp)
        for ion_ts in cp_ts['ion']:
            # Handle case where cp_ts['ion'] is a dictionary (OMAS arrays are often dicts)
            # In that case, iterating over it gives keys (int), not values
            if isinstance(ion_ts, (int, np.integer)):
                ion_ts = cp_ts['ion'][ion_ts]
            if 'density' in ion_ts:
                profile_1d_rho += np.asarray(ion_ts['density'], float)
    elif option == 't_i':
        if 'ion' not in cp_ts or len(cp_ts['ion']) == 0:
            raise KeyError(f"ion array missing in core_profiles.profiles_1d[{cp_idx}]")
        # Density-weighted ion temperature
        n_i_total = np.zeros_like(rho_tor_norm_cp)
        nT_i_total = np.zeros_like(rho_tor_norm_cp)
        for ion_ts in cp_ts['ion']:
            # Handle case where cp_ts['ion'] is a dictionary (OMAS arrays are often dicts)
            # In that case, iterating over it gives keys (int), not values
            if isinstance(ion_ts, (int, np.integer)):
                ion_ts = cp_ts['ion'][ion_ts]
            if 'density' in ion_ts and 'temperature' in ion_ts:
                n_i = np.asarray(ion_ts['density'], float)
                T_i = np.asarray(ion_ts['temperature'], float)
                n_i_total += n_i
                nT_i_total += n_i * T_i
        profile_1d_rho = nT_i_total / n_i_total if np.any(n_i_total > 0) else np.zeros_like(rho_tor_norm_cp)
    else:
        raise ValueError(f"Invalid option: {option}. Must be one of: 'n_e', 't_e', 'n_i', 't_i'")
    
    # Get equilibrium profiles_1d for coordinate conversion
    eq_profiles_1d = eq_ts['profiles_1d'] if 'profiles_1d' in eq_ts else ODS()
    
    # Ensure equilibrium has psi_norm
    if 'psi_norm' not in eq_profiles_1d:
        update_equilibrium_profiles_1d_normalized_psi(ods, time_slice=equil_idx)
        eq_profiles_1d = eq_ts['profiles_1d'] if 'profiles_1d' in eq_ts else ODS()
        if 'psi_norm' not in eq_profiles_1d:
            raise KeyError(f"Failed to create psi_norm for equilibrium.time_slice[{equil_idx}]")
    
    if 'rho_tor_norm' not in eq_profiles_1d:
        raise KeyError(f"rho_tor_norm missing in equilibrium.profiles_1d for time_slice[{equil_idx}]")
    
    rho_tor_norm_eq = np.asarray(eq_profiles_1d['rho_tor_norm'], float)
    psi_norm_eq = np.asarray(eq_profiles_1d['psi_norm'], float)
    
    # Ensure monotonicity
    if not np.all(np.diff(rho_tor_norm_eq) > 0):
        sort_idx = np.argsort(rho_tor_norm_eq)
        rho_tor_norm_eq_sorted = rho_tor_norm_eq[sort_idx]
        psi_norm_eq_sorted = psi_norm_eq[sort_idx]
        unique_mask = np.concatenate(([True], np.diff(rho_tor_norm_eq_sorted) > 1e-10))
        rho_tor_norm_eq_sorted = rho_tor_norm_eq_sorted[unique_mask]
        psi_norm_eq_sorted = psi_norm_eq_sorted[unique_mask]
    else:
        rho_tor_norm_eq_sorted = rho_tor_norm_eq
        psi_norm_eq_sorted = psi_norm_eq
    
    # Use equilibrium psi_norm grid as target coordinate system
    psiN_1d = psi_norm_eq_sorted
    
    # Create inverse mapping: psi_norm -> rho_tor_norm
    interp_psi_to_rho = interp1d(psi_norm_eq_sorted, rho_tor_norm_eq_sorted,
                                 kind='linear',
                                 bounds_error=False,
                                 fill_value=(rho_tor_norm_eq_sorted[0], rho_tor_norm_eq_sorted[-1]))
    rho_tor_norm_at_psiN = interp_psi_to_rho(psiN_1d)
    
    # Interpolate profile to psi_norm coordinate
    interp_func = interp1d(rho_tor_norm_cp, profile_1d_rho,
                          kind='linear',
                          bounds_error=False,
                          fill_value=(profile_1d_rho[0], profile_1d_rho[-1]))
    profile_1d = interp_func(rho_tor_norm_at_psiN)
    
    return psiN_1d, profile_1d, cp_time

def compute_core_profile_2d(
    ods: ODS,
    option: str = 'n_e',
    time_slice: Optional[int] = None
    ) -> Tuple[ndarray, ndarray, ndarray, ndarray, float]:
    """Compute core profile in 2D (R,Z) coordinate system.
    
    Args:
        ods: OMAS data structure
        option: Profile option ('n_e', 't_e', 'n_i', 't_i')
        time_slice: Time slice index (None = use first available)
    
    Returns:
        Tuple of (profile_RZ, R_grid, Z_grid, psiN_RZ, time_value)
    """
    from vaft.omas.update import update_equilibrium_profiles_1d_normalized_psi
    
    # Basic availability checks
    if 'core_profiles.profiles_1d' not in ods:
        raise KeyError("core_profiles.profiles_1d not found in ODS")
    if 'equilibrium.time_slice' not in ods or not len(ods['equilibrium.time_slice']):
        raise KeyError("equilibrium.time_slice not found in ODS")
    
    # Determine time slice
    if time_slice is None:
        cp_idx = 0
    else:
        cp_idx = time_slice if time_slice < len(ods['core_profiles.profiles_1d']) else 0
    
    cp_ts = ods['core_profiles.profiles_1d'][cp_idx]
    
    # Get time
    if 'time' in cp_ts:
        cp_time = float(cp_ts['time'])
    elif 'core_profiles.time' in ods and cp_idx < len(ods['core_profiles.time']):
        cp_time = float(ods['core_profiles.time'][cp_idx])
    else:
        cp_time = float(cp_idx)
    
    # Find matching equilibrium time slice
    equil_times = []
    for idx in range(len(ods['equilibrium.time_slice'])):
        eq_ts = ods['equilibrium.time_slice'][idx]
        if 'time' in eq_ts:
            equil_times.append(float(eq_ts['time']))
        elif 'equilibrium.time' in ods and idx < len(ods['equilibrium.time']):
            equil_times.append(float(ods['equilibrium.time'][idx]))
        else:
            equil_times.append(float(idx))
    
    equil_times = np.asarray(equil_times)
    equil_idx = np.argmin(np.abs(equil_times - cp_time))
    eq_ts = ods['equilibrium.time_slice'][equil_idx]
    
    # Get core profile data
    grid = cp_ts['grid'] if 'grid' in cp_ts else (ods['core_profiles.grid'] if 'core_profiles.grid' in ods else ODS())
    if 'rho_tor_norm' not in grid:
        raise KeyError(f"rho_tor_norm grid missing for core_profiles.profiles_1d[{cp_idx}]")
    
    rho_tor_norm_cp = np.asarray(grid['rho_tor_norm'], float)
    
    # Get profile data based on option
    if option == 'n_e':
        if 'electrons.density' not in cp_ts:
            raise KeyError(f"electrons.density missing in core_profiles.profiles_1d[{cp_idx}]")
        profile_1d_rho = np.asarray(cp_ts['electrons.density'], float)
    elif option == 't_e':
        if 'electrons.temperature' not in cp_ts:
            raise KeyError(f"electrons.temperature missing in core_profiles.profiles_1d[{cp_idx}]")
        profile_1d_rho = np.asarray(cp_ts['electrons.temperature'], float)
    elif option == 'n_i':
        if 'ion' not in cp_ts or len(cp_ts['ion']) == 0:
            raise KeyError(f"ion array missing in core_profiles.profiles_1d[{cp_idx}]")
        # Sum all ion densities
        profile_1d_rho = np.zeros_like(rho_tor_norm_cp)
        for ion_ts in cp_ts['ion']:
            # Handle case where cp_ts['ion'] is a dictionary (OMAS arrays are often dicts)
            # In that case, iterating over it gives keys (int), not values
            if isinstance(ion_ts, (int, np.integer)):
                ion_ts = cp_ts['ion'][ion_ts]
            if 'density' in ion_ts:
                profile_1d_rho += np.asarray(ion_ts['density'], float)
    elif option == 't_i':
        if 'ion' not in cp_ts or len(cp_ts['ion']) == 0:
            raise KeyError(f"ion array missing in core_profiles.profiles_1d[{cp_idx}]")
        # Density-weighted ion temperature
        n_i_total = np.zeros_like(rho_tor_norm_cp)
        nT_i_total = np.zeros_like(rho_tor_norm_cp)
        for ion_ts in cp_ts['ion']:
            # Handle case where cp_ts['ion'] is a dictionary (OMAS arrays are often dicts)
            # In that case, iterating over it gives keys (int), not values
            if isinstance(ion_ts, (int, np.integer)):
                ion_ts = cp_ts['ion'][ion_ts]
            if 'density' in ion_ts and 'temperature' in ion_ts:
                n_i = np.asarray(ion_ts['density'], float)
                T_i = np.asarray(ion_ts['temperature'], float)
                n_i_total += n_i
                nT_i_total += n_i * T_i
        profile_1d_rho = nT_i_total / n_i_total if np.any(n_i_total > 0) else np.zeros_like(rho_tor_norm_cp)
    else:
        raise ValueError(f"Invalid option: {option}. Must be one of: 'n_e', 't_e', 'n_i', 't_i'")
    
    # Get equilibrium profiles_1d for coordinate conversion
    eq_profiles_1d = eq_ts['profiles_1d'] if 'profiles_1d' in eq_ts else ODS()
    
    # Ensure equilibrium has psi_norm
    if 'psi_norm' not in eq_profiles_1d:
        update_equilibrium_profiles_1d_normalized_psi(ods, time_slice=equil_idx)
        eq_profiles_1d = eq_ts['profiles_1d'] if 'profiles_1d' in eq_ts else ODS()
        if 'psi_norm' not in eq_profiles_1d:
            raise KeyError(f"Failed to create psi_norm for equilibrium.time_slice[{equil_idx}]")
    
    if 'rho_tor_norm' not in eq_profiles_1d:
        raise KeyError(f"rho_tor_norm missing in equilibrium.profiles_1d for time_slice[{equil_idx}]")
    
    rho_tor_norm_eq = np.asarray(eq_profiles_1d['rho_tor_norm'], float)
    psi_norm_eq = np.asarray(eq_profiles_1d['psi_norm'], float)
    
    # Ensure monotonicity
    if not np.all(np.diff(rho_tor_norm_eq) > 0):
        sort_idx = np.argsort(rho_tor_norm_eq)
        rho_tor_norm_eq_sorted = rho_tor_norm_eq[sort_idx]
        psi_norm_eq_sorted = psi_norm_eq[sort_idx]
        unique_mask = np.concatenate(([True], np.diff(rho_tor_norm_eq_sorted) > 1e-10))
        rho_tor_norm_eq_sorted = rho_tor_norm_eq_sorted[unique_mask]
        psi_norm_eq_sorted = psi_norm_eq_sorted[unique_mask]
    else:
        rho_tor_norm_eq_sorted = rho_tor_norm_eq
        psi_norm_eq_sorted = psi_norm_eq
    
    # Use equilibrium psi_norm grid as target coordinate system
    psiN_1d = psi_norm_eq_sorted
    
    # Create inverse mapping: psi_norm -> rho_tor_norm
    interp_psi_to_rho = interp1d(psi_norm_eq_sorted, rho_tor_norm_eq_sorted,
                                 kind='linear',
                                 bounds_error=False,
                                 fill_value=(rho_tor_norm_eq_sorted[0], rho_tor_norm_eq_sorted[-1]))
    rho_tor_norm_at_psiN = interp_psi_to_rho(psiN_1d)
    
    # Interpolate profile to psi_norm coordinate
    interp_func = interp1d(rho_tor_norm_cp, profile_1d_rho,
                          kind='linear',
                          bounds_error=False,
                          fill_value=(profile_1d_rho[0], profile_1d_rho[-1]))
    profile_1d = interp_func(rho_tor_norm_at_psiN)
    
    # Get equilibrium 2D grid and ψ(R,Z)
    R_grid = np.asarray(eq_ts['profiles_2d.0.grid.dim1'], float)
    Z_grid = np.asarray(eq_ts['profiles_2d.0.grid.dim2'], float)
    psi_RZ = np.asarray(eq_ts['profiles_2d.0.psi'], float)
    
    # Ensure psi_RZ shape convention is (len(R), len(Z))
    # When R_grid and Z_grid have the same length, use physical properties:
    # R_grid: major radius, typically all positive (R >= 0)
    # Z_grid: vertical position, typically has negative values (up-down symmetry)
    if psi_RZ.shape != (len(R_grid), len(Z_grid)):
        if psi_RZ.shape == (len(Z_grid), len(R_grid)):
            psi_RZ = psi_RZ.T
        else:
            raise ValueError(
                f"Unexpected psi_RZ shape {psi_RZ.shape}; expected {(len(R_grid), len(Z_grid))} or {(len(Z_grid), len(R_grid))}"
            )
    
    psi_axis = float(eq_ts['global_quantities.psi_axis'])
    psi_lcfs = float(eq_ts['global_quantities.psi_boundary'])
    
    # Map to 2D (R,Z)
    profile_RZ, psiN_RZ = psi_to_rz(psiN_1d, profile_1d, psi_RZ, psi_axis, psi_lcfs)
    
    return profile_RZ, R_grid, Z_grid, psiN_RZ, cp_time


def _per_radian_cocos(ods):
    """The declared COCOS index re-expressed for psi already scaled to Wb/rad.

    Every field derivation here first multiplies psi by
    :func:`ods_psi_to_wb_per_radian_factor`, so the Sauter prefactor must carry
    the orientation sign only.  A declared 11-18 index would divide by 2*pi a
    second time; its 1-8 sibling has the same signs without the
    exponent.  ``None`` stays ``None``: the historical per-radian default.
    """
    index = ods_cocos(ods)
    if index is None:
        return None
    return index - 10 if index >= 11 else index


def compute_magnetic_energy(
    ods: ODS,
    time_slice: Optional[int] = None,
    *,
    components: str = "total",
    write_fields: bool = False,
    toroidal_field: str = "vacuum",
) -> float:
    """Magnetic field energy inside the last closed flux surface, by component.

    ``W = int B^2 / (2 mu0) dV`` over the inside of ``boundary.outline``,
    weighted by each grid cell's area fraction inside it, with ``B_R`` and ``B_Z`` from the stored psi map (Sauter Eq. 20) and,
    by default, ``B_phi = B0 R0 / R`` -- the *vacuum* toroidal field, ``F`` held constant
    (``toroidal_field="equilibrium"`` uses the real ``F(psi)/R`` instead).

    Which energy that is matters more than the arithmetic:

    ========== ========================================= ==================
    components integrand                                 39915, t = 0.316 s
    ========== ========================================= ==================
    "total"    B_R^2 + B_Z^2 + B_phi^2 (the default)     12.4 kJ
    "poloidal" B_R^2 + B_Z^2                             0.44 kJ
    "toroidal" B_phi^2, vacuum F                         12.0 kJ
    ========== ========================================= ==================

    The poloidal energy is the one the internal inductance, the virial
    ``W_mag = li B_pa^2 V / (2 mu0)`` and Romero's inductive voltage are made
    of (``L_i I_p^2 / 2``): on the packaged 39915 and 41672 slices it matches
    ``mu0 R0 li_3 I_p^2 / 4`` from the surface integral to 0.3-1.2 %.  The toroidal part is the vacuum field's energy
    over the plasma volume: it follows the volume, not the current, and it
    carries no diamagnetic or paramagnetic correction because ``F`` is not
    ``F(psi)``.  So the default total is dominated by a term that says nothing
    about the plasma current, and a time derivative of it is not
    an inductive voltage.

    Args:
        ods: OMAS data structure.
        time_slice: Time slice index (None = the first).
        components: ``"total"``, ``"poloidal"`` or ``"toroidal"``.
        toroidal_field: ``"vacuum"`` (the default, unchanged): ``B_phi = B0 R0 / R``,
            ``F`` held constant. ``"equilibrium"``: ``B_phi = F(psi) / R`` from
            ``profiles_1d.f``, clipped to its edge values outside the profile's psi
            range like :func:`vaft.omas.update.update_equilibrium_profiles_2d_b_field`
            -- the total field energy that the volume beta
            (:func:`vaft.formula.equilibrium.beta_volume_from_p_B2`) divides by.
        write_fields: When true, also store ``profiles_2d.0.b_field_r``,
            ``b_field_z`` and ``b_field_tor`` in ``ods`` -- the toroidal field of
            the chosen ``toroidal_field`` (constant ``F`` by default).  Off by default: the function used to do
            this silently. For the fields themselves prefer
            :func:`vaft.omas.update.update_equilibrium_profiles_2d_b_field`,
            which uses the real ``F(psi)``.

    Returns:
        float: Magnetic energy of the requested components [J].

    Raises:
        KeyError: Missing psi map, reference field or reference radius.
        ValueError: An unknown ``components``, an unexpected psi shape, or a
            zero plasma volume.
    """
    if components not in ("total", "poloidal", "toroidal"):
        raise ValueError(
            f"components must be 'total', 'poloidal' or 'toroidal'; got {components!r}"
        )
    if toroidal_field not in ("vacuum", "equilibrium"):
        raise ValueError(f"toroidal_field must be 'vacuum' or 'equilibrium'; got {toroidal_field!r}")
    from vaft.formula.constants import MU0

    if 'equilibrium.time_slice' not in ods or not len(ods['equilibrium.time_slice']):
        raise KeyError("equilibrium.time_slice not found in ODS")

    eq_idx = 0 if time_slice is None else int(time_slice)
    if eq_idx >= len(ods['equilibrium.time_slice']):
        raise IndexError(f"time_slice {eq_idx} is out of bounds for equilibrium.time_slice")

    eq_ts = ods['equilibrium.time_slice'][eq_idx]

    # Required equilibrium 2D psi grid
    try:
        R_grid = np.asarray(eq_ts['profiles_2d.0.grid.dim1'], float)
        Z_grid = np.asarray(eq_ts['profiles_2d.0.grid.dim2'], float)
        # B_pol comes from grad(psi)/R, so psi must be in Wb/rad regardless of
        # the ODS storage convention (Wb per the IMAS DD).
        _psi_factor = ods_psi_to_wb_per_radian_factor(ods, eq_idx)
        psi_RZ = np.asarray(eq_ts['profiles_2d.0.psi'], float) * _psi_factor
        psi_axis = float(eq_ts['global_quantities.psi_axis']) * _psi_factor
        psi_lcfs = float(eq_ts['global_quantities.psi_boundary']) * _psi_factor
    except KeyError as e:
        raise KeyError(f"Missing equilibrium keys for magnetic energy: {e}")

    # Reference toroidal field (B_phi) & reference radius for F = R * B_phi, needed by
    # the vacuum field only. Each leaf is tested with ``in`` before it is read: reading
    # a missing OMAS path creates it as an empty node in the caller's ODS.
    if toroidal_field == "vacuum":
        if 'global_quantities.b0' in eq_ts:
            B0 = float(eq_ts['global_quantities.b0'])  # [T]
        elif 'equilibrium.vacuum_toroidal_field.b0' in ods:
            b0_arr = np.asarray(ods['equilibrium.vacuum_toroidal_field.b0'], float)
            # If time array exists, use closest by index; else take first
            B0 = float(b0_arr[eq_idx]) if b0_arr.size > eq_idx else float(b0_arr.flat[0])
        else:
            raise KeyError("Missing reference toroidal field: equilibrium.time_slice[*].global_quantities.b0")
        if 'global_quantities.major_radius' in eq_ts:
            R0 = float(eq_ts['global_quantities.major_radius'])  # [m]
        elif 'equilibrium.vacuum_toroidal_field.r0' in ods:
            R0 = float(np.asarray(ods['equilibrium.vacuum_toroidal_field.r0'], float).flat[0])
        else:
            raise KeyError("Missing reference radius for toroidal field (major_radius or vacuum_toroidal_field.r0)")

    # Ensure psi_RZ shape convention is (len(R), len(Z))
    # When R_grid and Z_grid have the same length, use physical properties:
    # R_grid: major radius, typically all positive (R >= 0)
    # Z_grid: vertical position, typically has negative values (up-down symmetry)
    if psi_RZ.shape != (len(R_grid), len(Z_grid)):
        if psi_RZ.shape == (len(Z_grid), len(R_grid)):
            psi_RZ = psi_RZ.T
        else:
            raise ValueError(
                f"Unexpected psi_RZ shape {psi_RZ.shape}; expected {(len(R_grid), len(Z_grid))} or {(len(Z_grid), len(R_grid))}"
            )

    # Gradients: dpsi/dR and dpsi/dZ on (R,Z) grid
    dpsi_dR, dpsi_dZ = np.gradient(psi_RZ, R_grid, Z_grid, edge_order=2)

    # Build mesh for B components
    Rm, Zm = np.meshgrid(R_grid, Z_grid, indexing="ij")
    Rm_safe = np.where(Rm == 0.0, np.nan, Rm)

    # B field from poloidal flux psi, Sauter Eq. 20:
    # B_R = k (1/R) dpsi/dZ, B_Z = -k (1/R) dpsi/dR, with
    # k = sigma_RphiZ sigma_Bp / (2*pi)**e_Bp.  IMAS declares psi in weber
    # (COCOS 11), so a labelled ODS needs the 2*pi that a Wb/rad one does not.
    k = poloidal_field_factor(_per_radian_cocos(ods))
    B_R = k * (1.0 / Rm_safe) * dpsi_dZ
    B_Z = -k * (1.0 / Rm_safe) * dpsi_dR

    # Toroidal field: B_phi = F(psi) / R.
    if toroidal_field == "equilibrium":
        if 'profiles_1d.f' not in eq_ts or 'profiles_1d.psi' not in eq_ts:
            raise KeyError("toroidal_field='equilibrium' needs profiles_1d.f and profiles_1d.psi")
        f_1d = np.asarray(eq_ts['profiles_1d.f'], float).reshape(-1)
        psi_1d = np.asarray(eq_ts['profiles_1d.psi'], float).reshape(-1) * _psi_factor
        ok = np.isfinite(f_1d) & np.isfinite(psi_1d)
        if f_1d.size != psi_1d.size or ok.sum() < 2:
            raise ValueError("profiles_1d.f and profiles_1d.psi must be finite and of equal length")
        order = np.argsort(psi_1d[ok])
        # np.interp clips to the edge values outside the profile's psi range
        F_RZ = np.interp(psi_RZ, psi_1d[ok][order], f_1d[ok][order])
        B_PHI = F_RZ / Rm_safe
    else:
        # the vacuum field: F held constant at its reference value, F = B0 * R0
        F_ref = B0 * R0
        B_PHI = F_ref / Rm_safe

    if components == "poloidal":
        B2 = B_R**2 + B_Z**2
    elif components == "toroidal":
        B2 = B_PHI**2
    else:
        B2 = B_R**2 + B_Z**2 + B_PHI**2

    w_mag_RZ = B2 / (2.0 * MU0)  # [J/m^3]

    # The plasma is the inside of the boundary outline.  A normalised-flux
    # mask alone is not: every grid cell whose psi happens to lie between the
    # axis and boundary values passes it, including cells by the central
    # solenoid and the PF coils where B_p is large -- on 41672 at 0.338 s
    # that put 23.6 kJ of "poloidal plasma energy" where L_i I_p^2 / 2 is 0.6.
    outline_r = np.asarray(eq_ts['boundary.outline.r'], float) if 'boundary.outline.r' in eq_ts else np.asarray([])
    outline_z = np.asarray(eq_ts['boundary.outline.z'], float) if 'boundary.outline.z' in eq_ts else np.asarray([])
    finite = np.isfinite(outline_r) & np.isfinite(outline_z) if outline_r.size == outline_z.size else np.asarray([], bool)
    if finite.sum() >= 3:
        from vaft.process.equilibrium import fractional_cell_weights_from_boundary

        weights = fractional_cell_weights_from_boundary(
            Rm, Zm, outline_r[finite], outline_z[finite], samples_per_axis=5
        )
        cell_area = np.outer(np.gradient(R_grid), np.gradient(Z_grid))
        d_volume = 2.0 * np.pi * np.where(np.isfinite(Rm_safe), Rm_safe, 0.0) * cell_area * weights
        if not np.any(d_volume > 0.0):
            raise ValueError("Total plasma volume is zero.")
        W_B = float(np.nansum(w_mag_RZ * d_volume))  # [J]
    else:
        logger.warning(
            "time slice %s has no boundary outline; masking the plasma by normalised "
            "flux alone, which also admits cells outside the boundary.", eq_idx
        )
        psiN_RZ = (psi_RZ - psi_axis) / (psi_lcfs - psi_axis)
        w_avg, V = volume_average(w_mag_RZ, psiN_RZ, R_grid, Z_grid)
        W_B = float(w_avg * V)  # [J]

    if write_fields:
        eq_ts['profiles_2d.0.b_field_r'] = B_R
        eq_ts['profiles_2d.0.b_field_z'] = B_Z
        eq_ts['profiles_2d.0.b_field_tor'] = B_PHI

    return W_B


def _vest_toroidal_field_sign() -> float:
    """The direction of VEST's vacuum toroidal field, from the machine layer.

    Converting a *measured* diamagnetic flux into mu_i is linear in the toroidal
    field, so it needs that field's direction -- and the stored quantities cannot
    supply it. ``profiles_1d.f`` has a reliable magnitude and an unreliable sign
    (shot 39915 stores +0.0598 in the packaged sample and -0.0598 in the
    database, with an identical measurement, and the database declares no
    COCOS); ``vacuum_toroidal_field.b0`` is the reverse, uniformly positive
    across the history but drifting up to 39% in magnitude within one shot.
    So the magnitude comes from ``|F_boundary|`` and the direction from
    here.

    Read from :data:`vaft.machine_mapping.BT_SIGN_VEST_TO_IMAS` rather than
    restated: that record is the one place this machine fact lives, it carries
    the evidence behind it, and it is marked ``confirmed=False`` (Open: #298,
    confirmation from the IMPA Hall-array alignment shots). A second copy here
    would be a second thing to change if that confirmation comes back
    reversed -- and the copy would not know it was provisional.
    """
    from vaft.machine_mapping import BT_SIGN_VEST_TO_IMAS

    return float(BT_SIGN_VEST_TO_IMAS.sign)


def _virial_measured_diamagnetic_flux(ods, eq_idx: int) -> float:
    """The measured diamagnetic flux at one equilibrium slice time, or NaN.

    Never raises: the measured loop is optional evidence here, and an ODS
    without magnetics must still produce every equilibrium-derived quantity.
    The same linear interpolation and edge-clamping as
    :func:`compute_diamagnetic_flux_measured_vs_computed`, so the two agree on
    what "the measurement at this slice" means.
    """
    try:
        if (
            "magnetics.diamagnetic_flux.0.data" not in ods
            or "magnetics.time" not in ods
            or not len(ods["magnetics.diamagnetic_flux"])
        ):
            return np.nan
        t_mag = np.asarray(ods["magnetics.time"], float)
        flux = np.asarray(ods["magnetics.diamagnetic_flux.0.data"], float)
        if t_mag.size < 2 or flux.size != t_mag.size:
            return np.nan
        eq_ts = ods["equilibrium.time_slice"][eq_idx]
        t_eq = float(eq_ts["time"]) if "time" in eq_ts else np.nan
        if not np.isfinite(t_eq) and "equilibrium.time" in ods:
            times = np.asarray(ods["equilibrium.time"], float)
            if eq_idx < times.size:
                t_eq = float(times[eq_idx])
        if not np.isfinite(t_eq):
            return np.nan
        return float(
            interp1d(
                t_mag, flux, kind="linear", bounds_error=False,
                fill_value=(flux[0], flux[-1]),
            )(t_eq)
        )
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        # Only what a missing, short or malformed magnetics IDS raises. A bare
        # `except Exception` here would make a bug in this function look exactly
        # like an ODS with no diamagnetic loop, on every slice of every shot.
        logger.debug("Time slice %s: measured diamagnetic flux unavailable: %s", eq_idx, exc)
        return np.nan
    except OSError as exc:
        # A lazy database view answers a requested magnetics IDS the shot does
        # not store with a 404 on first access: that is a missing IDS too.
        if exc.errno != 404:
            raise
        logger.debug("Time slice %s: magnetics not stored: %s", eq_idx, exc)
        return np.nan


def _virial_tf_field_radius(ods, eq_idx: int) -> float:
    """``|R*B_phi|`` of the vacuum field from the tf IDS at one slice time, or NaN.

    The fallback for the measured diamagnetic conversion on a slice without
    ``profiles_1d.f``. On the packaged sample it agrees with
    ``|F_boundary|`` to under 0.3 % on every slice. Never raises, for the same
    reason as :func:`_virial_measured_diamagnetic_flux`.

    Unlike that function it does not clamp to the edge of the tf time base:
    outside it the coil current is not known, and a stale field would be
    wrong rather than approximate, so the caller falls through to the
    labelled axis field instead.
    """
    try:
        if "tf.b_field_tor_vacuum_r.data" not in ods or "tf.time" not in ods:
            return np.nan
        t_tf = np.asarray(ods["tf.time"], float)
        field_radius = np.asarray(ods["tf.b_field_tor_vacuum_r.data"], float)
        if t_tf.size < 2 or field_radius.size != t_tf.size:
            return np.nan
        eq_ts = ods["equilibrium.time_slice"][eq_idx]
        t_eq = float(eq_ts["time"]) if "time" in eq_ts else np.nan
        if not np.isfinite(t_eq) and "equilibrium.time" in ods:
            times = np.asarray(ods["equilibrium.time"], float)
            if eq_idx < times.size:
                t_eq = float(times[eq_idx])
        if not np.isfinite(t_eq) or not t_tf[0] <= t_eq <= t_tf[-1]:
            return np.nan
        return abs(float(np.interp(t_eq, t_tf, field_radius)))
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        logger.debug("Time slice %s: tf vacuum field unavailable: %s", eq_idx, exc)
        return np.nan
    except OSError as exc:
        # A lazy database view answers a requested tf IDS the shot does not
        # store with a 404 on first access: that is a missing IDS too, and the
        # caller falls through to the labelled axis field.
        if exc.errno != 404:
            raise
        logger.debug("Time slice %s: tf not stored: %s", eq_idx, exc)
        return np.nan


def _virial_disagreement_block(pairs):
    """Pairwise differences between the three closures, report-only.

    On consistent inputs all three agree exactly, so every difference is
    evidence about the inputs rather than about the closures. The 12-vs-13 and
    23-vs-13 differences are the informative ones at low aspect ratio: pair_13
    is the only closure that does not use RT/R0, so its distance from the other
    two is a direct measure of RT sensitivity.
    """
    out = {}
    for left, right in (("12", "13"), ("12", "23"), ("13", "23")):
        beta_l, li_l = pairs[left]
        beta_r, li_r = pairs[right]
        out[f"delta_beta_{left}_{right}"] = (
            float(beta_l - beta_r)
            if np.isfinite(beta_l) and np.isfinite(beta_r)
            else np.nan
        )
        out[f"delta_li_{left}_{right}"] = (
            float(li_l - li_r) if np.isfinite(li_l) and np.isfinite(li_r) else np.nan
        )
    return out


def _virial_pair_block(beta_p, li, mu_i, S1, S2, S3, alpha, rt_over_r0, omitted):
    """One pairwise closure plus the residual of the identity it left out.

    ``omitted`` is ``"e1"``, ``"e2"`` or ``"e3"``: the relation the pair did not
    use, and therefore the only one whose residual carries information. The two
    it did use close to machine precision by construction.
    """
    index = {"e1": 0, "e2": 1, "e3": 2}[omitted]
    if not (np.isfinite(beta_p) and np.isfinite(li)):
        return {
            "beta_p": np.nan,
            "li": np.nan,
            "omitted_identity": omitted.upper(),
            "residual": np.nan,
            "residual_normalized": np.nan,
        }
    residuals = virial_identity_residuals(
        beta_p, li, mu_i, S1, S2, S3, alpha, rt_over_r0
    )
    lhs, rhs = _virial_identity_sides(
        beta_p, li, mu_i, S1, S2, S3, alpha, rt_over_r0
    )[index]
    return {
        "beta_p": float(beta_p),
        "li": float(li),
        "omitted_identity": omitted.upper(),
        "residual": float(residuals[index]),
        "residual_normalized": float(
            virial_normalized_residual(residuals[index], lhs, rhs)
        ),
    }


def _virial_identity_sides(beta_p, li, mu_i, S1, S2, S3, alpha, rt_over_r0):
    """The two sides of each identity, for the residual normalization scale."""
    return (
        (3.0 * beta_p + li - mu_i, S1 + S2),
        (beta_p + li + mu_i, rt_over_r0 * S2),
        (beta_p - (alpha - 1.0) * li - mu_i, S3),
    )


def _virial_identity_block(beta_p, li, mu_i, S1, S2, S3, alpha, rt_over_r0):
    """Evaluate all three identities directly, without inverting anything.

    This is the closure-independent evidence: whether the
    equilibrium's own volume-integral beta_p, li and mu_i satisfy the three
    relations. A closure being singular says nothing about these.
    """
    # Only E2 involves RT/R0. Voiding E1 and E3 when the current centroid is
    # undetermined would silence the identities in exactly the ill-conditioned
    # case this evidence exists for, so each residual stands or falls on its own
    # inputs and the aggregate is taken over the ones that stand.
    residuals = virial_identity_residuals(beta_p, li, mu_i, S1, S2, S3, alpha, rt_over_r0)
    sides = _virial_identity_sides(beta_p, li, mu_i, S1, S2, S3, alpha, rt_over_r0)
    normalized = [
        virial_normalized_residual(r, lhs, rhs)
        for r, (lhs, rhs) in zip(residuals, sides)
    ]
    available = [value for value in normalized if np.isfinite(value)]
    rms = (
        float(np.sqrt(np.mean(np.asarray(available, float) ** 2)))
        if available
        else np.nan
    )
    return {
        "e1": float(residuals[0]), "e2": float(residuals[1]), "e3": float(residuals[2]),
        "e1_normalized": float(normalized[0]),
        "e2_normalized": float(normalized[1]),
        "e3_normalized": float(normalized[2]),
        "rms": rms,
        "identities_available": len(available),
    }


def _virial_conditioning_block(alpha, rt_denominator_ratio, rt_over_r0):
    """Which closures can be inverted here, and how far each is from failing.

    The identities themselves never become singular; only the inversions do.
    RT is the one whose conditioning is not a function of alpha:
    its denominator is an integral over a sign-changing integrand, so
    ``rt_denominator_ratio`` is what says whether RT/R0 means anything.

    ``pair_12`` is deliberately absent from the denominators: it is built from
    the two relations that never mention alpha and has nothing to divide by.
    """
    pair_13, pair_23, lao_li, full_123 = (
        virial_closure_denominators(alpha)
        if np.isfinite(alpha)
        else (np.nan, np.nan, np.nan, np.nan)
    )
    denominators = {
        "pair_13": float(pair_13),
        "pair_23": float(pair_23),
        "lao_li": float(lao_li),
        "full_123": float(full_123),
    }
    # Distance is measured in alpha, not in the raw denominator: lao_li divides
    # by (alpha-1) and full_123 by 4*(alpha-1), so comparing the denominators
    # directly would call one near-singular and the other safe at an alpha where
    # both are equally ill-conditioned.
    singular_at = {"pair_13": 2.0 / 3.0, "pair_23": 0.0, "lao_li": 1.0, "full_123": 1.0}
    return {
        "denominators": denominators,
        "distance_to_singularity": {
            name: (abs(alpha - root) if np.isfinite(alpha) else np.nan)
            for name, root in singular_at.items()
        },
        "singular_at": singular_at,
        "rt_denominator_ratio": float(rt_denominator_ratio),
        "rt_over_r0_available": bool(np.isfinite(rt_over_r0)),
    }


def _virial_empty_row(alpha_method: str = "volume"):
    """A row for a slice nothing could be computed for, with every key present.

    The shape a caller sees must not depend on whether the slice had a boundary:
    a consumer walking the documented structure would otherwise raise KeyError
    on exactly the slices it most needs to report as undecided.
    """
    nan = float("nan")
    pair = lambda omitted: {  # noqa: E731 - a literal, not a strategy
        "beta_p": nan, "li": nan, "omitted_identity": omitted,
        "residual": nan, "residual_normalized": nan,
    }
    return {
        "s_1": nan, "s_2": nan, "s_3": nan, "alpha": nan,
        "alpha_method": alpha_method,
        "alpha_sources": {
            "volume": nan, "kappa": nan, "annulus": nan, "annulus_thin": nan,
        },
        "kappa": nan,
        "B_pa": nan, "beta_p": nan, "li": nan,
        "W_mag": nan, "W_kin": nan, "V_p": nan,
        "mui_hat": nan, "mui_from_flux": nan, "mui": nan, "rt": nan, "phi_dia_comp": nan,
        "beta_p_vir": nan, "li_vir": nan, "beta_pd_vir": nan,
        "virial_lao": {"beta_p": nan, "li": nan},
        "virial_bongard": {"beta_p": nan, "li": nan},
        "beta_p_vir_lao": nan, "li_vir_lao": nan,
        "beta_p_vir_bongard": nan, "li_vir_bongard": nan,
        "volume": {"beta_p": nan, "li": nan, "mu_i": nan},
        "pair_12": pair("E3"), "pair_13": pair("E2"), "pair_23": pair("E1"),
        "full_123": {"beta_p": nan, "li": nan, "mu_i": nan},
        "identity": _virial_identity_block(nan, nan, nan, nan, nan, nan, nan, nan),
        "conditioning": _virial_conditioning_block(nan, nan, nan),
        "mu_i_sources": {
            "volume": nan, "full_123": nan, "measured": nan,
            "measured_diamagnetic_flux": nan, "measured_b_t_source": None,
        },
        "measured_mu_i_closures": {
            name: {"beta_p": nan, "li": nan}
            for name in ("pair_12", "pair_13", "pair_23")
        },
        "disagreement": _virial_disagreement_block(
            {"12": (nan, nan), "13": (nan, nan), "23": (nan, nan)}
        ),
    }


#: How the virial closure coefficient alpha is obtained.  ``"volume"`` is the
#: volume integral over the plasma -- exact, but it needs the internal poloidal
#: field, so a filament or current-element reconstruction cannot supply it.
#: The others are the Bongard (2016) approximations, which need only the
#: boundary shape or the field on and just inside the LCFS.
ALPHA_METHODS: tuple[str, ...] = ("volume", "kappa", "annulus", "annulus_thin")


def compute_virial_equilibrium_quantities_ods(
    ods: ODS,
    time_slice: Optional[int] = None,
    alpha_method: str = "volume",
    annulus_thickness: float = 0.1,
) -> Dict[str, Any]:
    """
    Compute Shafranov/virial equilibrium quantities from an arbitrary equilibrium.

    Uses equilibrium 2D psi, boundary outline, and
    vacuum toroidal field to compute:
    - Shafranov integrals S1, S2, S3 and alpha
    - Average boundary poloidal field B_pa
    - Approximated diamagnetism μ̂_i, then virial beta_p and l_i
    - Kinetic and magnetic energies W_kin, W_mag

    Args:
        ods: OMAS data structure with equilibrium.time_slice (with boundary.outline,
             profiles_2d.0.psi and grid; optional profiles_2d.0.b_field_r/z and
             global_quantities.b0, major_radius or magnetic_axis).
             For μ̂_i, delta_phi uses measured diamagnetic flux when present:
             magnetics.diamagnetic_flux.0.data interpolated at equilibrium time
        time_slice: Time slice index (None = all slices).
        alpha_method: Which alpha reaches the closures, one of ALPHA_METHODS.
             "volume" (default) is the volume integral over the plasma: exact,
             but it needs the internal poloidal field, so a filament or
             current-element reconstruction cannot supply it. "kappa" is the
             Bongard (2016) alpha_1 = 2 kappa^2/(1 + kappa^2) from the boundary
             elongation alone; "annulus" is alpha_2, from the field in a thin
             annulus conformal to the LCFS; "annulus_thin" is the analytic
             thickness -> 0 limit of "annulus". Every method is evaluated and
             reported under "alpha_sources" whatever this selects, so the
             alternatives stay visible.
        annulus_thickness: Annulus width for alpha_method="annulus", as a
             fraction of the distance from the boundary centre.

    Returns:
        Dict mapping time_slice index -> dict of computed quantities (s_1, s_2, s_3,
        alpha, B_pa, beta_p, li, W_mag, W_kin, V_p, mui_hat), plus "alpha_sources"
        holding every alpha method, the "kappa" they used, and the
        "alpha_method" actually applied.

    Raises:
        KeyError: If required equilibrium or boundary data is missing.
    """
    if "equilibrium.time_slice" not in ods or not len(ods["equilibrium.time_slice"]):
        raise KeyError("equilibrium.time_slice not found in ODS")
    if alpha_method not in ALPHA_METHODS:
        raise ValueError(
            f"alpha_method must be one of {ALPHA_METHODS}; got {alpha_method!r}."
        )

    slices_to_process = (
        list(range(len(ods["equilibrium.time_slice"])))
        if time_slice is None
        else [int(time_slice)]
    )
    if time_slice is not None and (
        time_slice < 0 or time_slice >= len(ods["equilibrium.time_slice"])
    ):
        raise IndexError(
            f"time_slice {time_slice} is out of bounds for equilibrium.time_slice"
        )
    # Always refresh boundary-derived geometry before virial calculations.
    try:
        update_equilibrium_boundary(
            ods,
            time_slice=None if time_slice is None else slices_to_process,
        )
    except Exception as exc:
        logger.warning("update_equilibrium_boundary failed before virial: %s", exc)

    out = {}
    for eq_idx in slices_to_process:
        eq_ts = ods["equilibrium.time_slice"][eq_idx]
        try:
            R_grid_1d = np.asarray(eq_ts["profiles_2d.0.grid.dim1"], float)
            Z_grid_1d = np.asarray(eq_ts["profiles_2d.0.grid.dim2"], float)
            # Convert to Wb/rad: the Shafranov/virial integrals build B_pol
            # from grad(psi)/R.
            _psi_factor = ods_psi_to_wb_per_radian_factor(ods, eq_idx)
            psi_RZ = np.asarray(eq_ts["profiles_2d.0.psi"], float) * _psi_factor
        except KeyError as e:
            raise KeyError(f"Missing equilibrium 2D grid/psi for time_slice {eq_idx}: {e}") from e

        # Ensure psi_RZ shape (nR, nZ) so RectBivariateSpline and shafranov mask align with grid
        nR, nZ = len(R_grid_1d), len(Z_grid_1d)
        if psi_RZ.shape != (nR, nZ):
            if psi_RZ.shape == (nZ, nR):
                psi_RZ = psi_RZ.T
            else:
                raise ValueError(
                    f"psi shape {psi_RZ.shape} does not match grid (nR={nR}, nZ={nZ})"
                )

        # Boundary outline (normalized to CCW + uniform 256-point arc-length sampling).
        R_bdry_raw = np.asarray(eq_ts["boundary.outline.r"], float)
        Z_bdry_raw = np.asarray(eq_ts["boundary.outline.z"], float)
        R_bdry, Z_bdry = prepare_boundary_for_shafranov(
            R_bdry_raw,
            Z_bdry_raw,
            n_points=256,
            enforce_ccw=True,
        )
        if R_bdry.size == 0 or Z_bdry.size == 0:
            logger.warning(
                "Time slice %s: empty boundary.outline, skipping virial computation", eq_idx
            )
            out[eq_idx] = _virial_empty_row(alpha_method)
            nans = [k for k in ("s_1", "s_2", "s_3", "alpha", "B_pa", "beta_p", "li", "W_mag", "W_kin")
                     if not np.isfinite(np.asarray(out[eq_idx][k], float))]
            if nans:
                logger.warning("Time slice %s: virial quantities are NaN or non-finite: %s", eq_idx, nans)
            continue

        B_p_bdry, B_R_bdry, B_Z_bdry = poloidal_field_at_boundary(
            R_grid_1d, Z_grid_1d, psi_RZ, R_bdry, Z_bdry, cocos=_per_radian_cocos(ods)
        )
        B_pa = float(calculate_average_boundary_poloidal_field(R_bdry, Z_bdry, B_p_bdry))

        use_ods_bfield = (
            "profiles_2d.0.b_field_r" in eq_ts and "profiles_2d.0.b_field_z" in eq_ts
        )
        if use_ods_bfield:
            B_R_grid = np.asarray(eq_ts["profiles_2d.0.b_field_r"], float)
            B_Z_grid = np.asarray(eq_ts["profiles_2d.0.b_field_z"], float)
            if B_R_grid.shape == (nZ, nR):
                B_R_grid = B_R_grid.T
                B_Z_grid = B_Z_grid.T
            elif B_R_grid.shape != (nR, nZ):
                use_ods_bfield = False
        if not use_ods_bfield:
            dpsi_dR, dpsi_dZ = np.gradient(psi_RZ, R_grid_1d, Z_grid_1d, edge_order=2)
            Rm, Zm = np.meshgrid(R_grid_1d, Z_grid_1d, indexing="ij")
            Rm_safe = np.where(Rm == 0.0, np.nan, Rm)
            # Same Eq. 20 coefficient as the boundary field a few lines above:
            # feeding shafranov_integrals one of each mixes conventions.
            k_grid = poloidal_field_factor(_per_radian_cocos(ods))
            B_R_grid = k_grid * (1.0 / Rm_safe) * dpsi_dZ
            B_Z_grid = -k_grid * (1.0 / Rm_safe) * dpsi_dR


        # Axis geometry: validate per-slice and fallback to boundary geometry when missing/invalid.
        R_0 = np.nan
        Z_0 = np.nan
        if "boundary.geometric_axis.r" in eq_ts:
            try:
                R_0 = float(eq_ts["boundary.geometric_axis.r"])
            except Exception:
                R_0 = np.nan
        if "boundary.geometric_axis.z" in eq_ts:
            try:
                Z_0 = float(eq_ts["boundary.geometric_axis.z"])
            except Exception:
                Z_0 = np.nan
        if not np.isfinite(R_0) or not np.isfinite(Z_0):
            R_0 = 0.5 * (float(np.min(R_bdry)) + float(np.max(R_bdry)))
            Z_0 = 0.5 * (float(np.min(Z_bdry)) + float(np.max(Z_bdry)))
            logger.warning(
                "Time slice %s: invalid boundary.geometric_axis; fallback to boundary center (R0=%.6f, Z0=%.6f).",
                eq_idx,
                R_0,
                Z_0,
            )
            try:
                eq_ts["boundary.geometric_axis.r"] = float(R_0)
                eq_ts["boundary.geometric_axis.z"] = float(Z_0)
            except Exception:
                logger.debug(
                    "Time slice %s: failed to write fallback boundary.geometric_axis into ODS.",
                    eq_idx,
                )

        # Build common (R,Z) mesh and internal cell-fraction weights.
        R_mesh, Z_mesh = np.meshgrid(R_grid_1d, Z_grid_1d, indexing="ij")
        cell_weights = fractional_cell_weights_from_boundary(
            R_mesh,
            Z_mesh,
            R_bdry,
            Z_bdry,
            samples_per_axis=5,
        )

        # Psi normalization for profile mapping (same Wb/rad frame as psi_RZ)
        psi_axis = float(eq_ts["global_quantities.psi_axis"]) * _psi_factor if "global_quantities.psi_axis" in eq_ts else np.nan
        psi_lcfs = float(eq_ts["global_quantities.psi_boundary"]) * _psi_factor if "global_quantities.psi_boundary" in eq_ts else np.nan
        if (not np.isfinite(psi_axis)) or (not np.isfinite(psi_lcfs)) or psi_lcfs == psi_axis:
            psi_axis = float(np.nanmin(psi_RZ))
            psi_lcfs = float(np.nanmax(psi_RZ))
        psiN_RZ = (psi_RZ - psi_axis) / (psi_lcfs - psi_axis)

        # F profile (R*B_phi)
        f_1d = np.asarray(eq_ts["profiles_1d.f"], float) if "profiles_1d.f" in eq_ts else np.asarray([], float)
        psiN_1d = None
        if f_1d.size:
            if "profiles_1d.psi" in eq_ts:
                psi_1d = np.asarray(eq_ts["profiles_1d.psi"], float) * _psi_factor
                if psi_1d.size == f_1d.size and psi_lcfs != psi_axis:
                    psiN_1d = (psi_1d - psi_axis) / (psi_lcfs - psi_axis)
            elif "profiles_1d.psi_norm" in eq_ts:
                psiN_arr = np.asarray(eq_ts["profiles_1d.psi_norm"], float)
                if psiN_arr.size == f_1d.size:
                    psiN_1d = psiN_arr

        # Non-rotating branch: p_tot = p(psi)
        p_2d = np.zeros_like(psi_RZ, dtype=float)
        p_boundary = 0.0
        pressure_is_mapped = False
        if "profiles_1d.pressure" in eq_ts:
            p_1d = np.asarray(eq_ts["profiles_1d.pressure"], float)
            if psiN_1d is not None and p_1d.size == psiN_1d.size:
                pressure_is_mapped = True
                p_2d, _ = psi_to_rz(psiN_1d, p_1d, psi_RZ, psi_axis, psi_lcfs)
                order_p = np.argsort(psiN_1d)
                p_boundary = float(np.interp(1.0, psiN_1d[order_p], p_1d[order_p]))

        R_safe = np.where(R_mesh == 0.0, np.nan, R_mesh)
        F_2d = np.full_like(psi_RZ, np.nan, dtype=float)
        F_boundary = np.nan
        # Only an F mapped from profiles_1d.f carries the plasma's diamagnetism.
        # The constant-F fallback below keeps the field grids usable, but every
        # mu_i computed from it is zero by construction, not by physics.
        f_is_profile = psiN_1d is not None
        if psiN_1d is not None:
            order_f = np.argsort(psiN_1d)
            psiN_sorted = psiN_1d[order_f]
            f_sorted = f_1d[order_f]
            psiN_clip = np.clip(psiN_RZ, psiN_sorted[0], psiN_sorted[-1])
            F_2d = np.interp(psiN_clip.ravel(), psiN_sorted, f_sorted).reshape(psi_RZ.shape)
            F_boundary = float(np.interp(1.0, psiN_sorted, f_sorted))
        else:
            # Fallback: use magnetic-axis toroidal field as constant F
            B_t_axis = float(eq_ts["global_quantities.magnetic_axis.b_field_tor"]) if "global_quantities.magnetic_axis.b_field_tor" in eq_ts else np.nan
            R_axis = float(eq_ts["global_quantities.magnetic_axis.r"]) if "global_quantities.magnetic_axis.r" in eq_ts else np.nan
            if np.isfinite(B_t_axis) and np.isfinite(R_axis):
                F_boundary = B_t_axis * R_axis
                F_2d = np.full_like(psi_RZ, F_boundary, dtype=float)

        B_phi_grid = np.where(np.isfinite(F_2d), F_2d / R_safe, np.nan)
        B_phi_vac_grid = np.where(np.isfinite(F_boundary), F_boundary / R_safe, np.nan)

        # Volume terms (alpha, RT, Phi_dia_comp, volume)
        vol_terms = efit_virial_volume_integrals(
            R_mesh,
            Z_mesh,
            R_bdry,
            Z_bdry,
            B_R_grid,
            B_Z_grid,
            p_tot_grid=p_2d,
            B_phi_grid=B_phi_grid,
            B_phi_vac_grid=B_phi_vac_grid,
            F_grid=F_2d,
            F_boundary=F_boundary if np.isfinite(F_boundary) else None,
            cell_weights=cell_weights,
        )
        alpha_volume = (
            float(vol_terms["alpha"]) if np.isfinite(vol_terms["alpha"]) else np.nan
        )
        RT = float(vol_terms["rt"]) if np.isfinite(vol_terms["rt"]) else np.nan
        phi_dia_comp = float(vol_terms["phi_dia_comp"]) if np.isfinite(vol_terms["phi_dia_comp"]) else np.nan
        V_p = float(vol_terms["volume"]) if np.isfinite(vol_terms["volume"]) else np.nan
        rt_den_ratio = float(vol_terms.get("rt_denominator_ratio", np.nan))

        # Boundary terms (S1,S2,S3), using same B_ref = B_pa and weighted volume
        S1, S2, S3, _alpha_check = shafranov_integrals(
            R_bdry,
            Z_bdry,
            B_p_bdry,
            R_mesh,
            Z_mesh,
            B_R_grid,
            B_Z_grid,
            R_0=R_0,
            Z_0=Z_0,
            p_boundary=p_boundary,
            B_ref=B_pa,
            cell_weights=cell_weights,
            volume=V_p if np.isfinite(V_p) and V_p > 0 else None,
        )
        S1, S2, S3 = float(S1), float(S2), float(S3)
        if not np.isfinite(alpha_volume):
            alpha_volume = float(_alpha_check)

        # The Bongard (2016) approximations. Both are evaluated whenever the
        # slice supports them, whatever `alpha_method` asks for, so a caller can
        # see the alternatives instead of trusting one blind -- they disagree by
        # more than the paper's spread suggests, and which is the better one is
        # a property of the geometry (vfit #36).
        # From the outline, not from `boundary.elongation`: that node is copied
        # from the last profiles_1d.elongation sample by
        # update_equilibrium_boundary, i.e. the outermost *resolved* flux
        # surface, which sits inside the LCFS on a coarse psi grid. alpha_1 is
        # defined on the boundary elongation and was validated against the
        # traced contour, so the outline is the definition here and the stored
        # node is only a fallback.
        kappa = np.nan
        try:
            kappa = float(elongation_from_RZ_boundary(R_bdry, Z_bdry))
        except (ValueError, ZeroDivisionError):
            kappa = np.nan
        if (not np.isfinite(kappa) or kappa <= 0.0) and "boundary.elongation" in eq_ts:
            try:
                kappa = float(eq_ts["boundary.elongation"])
            except (KeyError, TypeError, ValueError):
                kappa = np.nan
        alpha_kappa = (
            float(virial_alpha_approx_from_kappa(kappa)) if np.isfinite(kappa) else np.nan
        )

        annulus = virial_alpha_conformal_annulus(
            R_mesh, Z_mesh, B_R_grid, B_Z_grid, R_bdry, Z_bdry,
            thickness=annulus_thickness,
        )
        alpha_annulus = float(annulus["alpha"])
        if not annulus["valid"]:
            logger.warning(
                "Time slice %s: annulus alpha unavailable (%s)",
                eq_idx, annulus["reason"],
            )
        alpha_annulus_thin = float(
            virial_alpha_thin_annulus(R_bdry, Z_bdry, B_R_bdry, B_Z_bdry)
        )

        alpha_by_method = {
            "volume": alpha_volume,
            "kappa": alpha_kappa,
            "annulus": alpha_annulus,
            "annulus_thin": alpha_annulus_thin,
        }
        alpha = alpha_by_method[alpha_method]
        if not np.isfinite(alpha):
            logger.warning(
                "Time slice %s: alpha_method=%r is unavailable here; the closures "
                "that divide by alpha will abstain.",
                eq_idx, alpha_method,
            )

        # mu_i as the three virial relations define it, and as
        # docs/_guide/Equilibrium.md states it: the volume integral of
        # B_tv^2 - B_t^2, positive for a diamagnetic plasma.
        #
        # This is NOT computed_diamagnetism_from_phi, the EFIT xmui port, which
        # is its negative: B_tv^2 - B_t^2 ~ -2*F_b*(F - F_b)/R^2 while
        # Phi = int (B_t - B_tv) dA. Feeding the flux sign to the closures puts
        # a systematic 2*mu_i into every identity residual -- on an exact
        # Solov'ev equilibrium the residuals are (-0.675, +0.675, -0.675)
        # that way against (+0.0005, +0.0003, +0.0001) with this definition,
        # and on the packaged sample it turned every closure's l_i negative.
        # The flux quantity is kept beside it under a name that says so.
        mui = np.nan
        mui_from_flux = np.nan
        # The conversion needs B_t * R_0, which is F at the boundary -- not b0
        # times this slice's radius. b0 is defined at vacuum_toroidal_field.r0,
        # a fixed 0.4 m, while R_0 here is the geometric axis, which moves from
        # 0.3989 to 0.2426 within the packaged shot. Pairing the two made this
        # quantity drift away from the volume mu_i it is the negative of: the
        # ratio ran -0.974 to -0.594 across those eight slices instead of
        # holding near -1, a 41% error by the last one. With F at the boundary
        # the spread is -0.977 to -0.982, which is the genuine first-order
        # (F - F_b)/F_b term and all that a single flux can resolve.
        #
        # No fallback to b0: a slice without F at the boundary cannot have this
        # converted correctly, and the old pairing is what it would fall back to.
        if (
            f_is_profile
            and np.isfinite(phi_dia_comp)
            and np.isfinite(F_boundary)
            and np.isfinite(R_0) and R_0
            and np.isfinite(V_p) and V_p > 0.0
            and np.isfinite(B_pa) and B_pa > 0.0
        ):
            mui_from_flux = computed_diamagnetism_from_phi(
                phi_dia_comp, F_boundary / R_0, R_0, V_p, B_pa
            )
        if (
            f_is_profile
            and np.isfinite(B_pa) and B_pa > 0.0
            and np.isfinite(V_p) and V_p > 0.0
            and np.isfinite(F_boundary)
        ):
            _dV = np.nan_to_num(np.asarray(vol_terms["dV"], float), nan=0.0)
            # nan_to_num on the *difference*, so a cell whose F is NaN
            # contributes nothing rather than contributing its vacuum term alone.
            _diff = (F_boundary / R_safe) ** 2 - (F_2d / R_safe) ** 2
            mui = float(np.sum(np.nan_to_num(_diff, nan=0.0) * _dV) / (B_pa**2 * V_p))

        RT_over_R0 = np.nan
        if np.isfinite(RT) and R_0 != 0.0:
            rt_candidate = RT / R_0
            # Additional sanity guard on RT/R0 to avoid closure blow-up when RT denominator is near-singular.
            if np.isfinite(rt_candidate) and abs(rt_candidate) <= 10.0:
                RT_over_R0 = rt_candidate
            else:
                logger.warning(
                    "Time slice %s: RT/R0 is abnormal (%.6g); skipping Lao closure for this slice.",
                    eq_idx,
                    rt_candidate,
                )

        beta_p_lao = np.nan
        li_lao = np.nan
        beta_p_bongard = np.nan
        li_bongard = np.nan
        beta_pd_vir = np.nan
        if np.isfinite(alpha) and np.isfinite(mui) and np.isfinite(RT_over_R0):
            try:
                beta_p_lao, li_lao = virial_lao_from_S_alpha_mu_rt(
                    S1, S2, S3, alpha, mui, RT_over_R0
                )
                # The flux-sign quantity: virial_beta_pd_from_S_mu_rt is written
                # for mu_i_hat, so feeding it the volume mu_i would return
                # beta_p - 2*mu_i. This keeps the number develop computed.
                beta_pd_vir = virial_beta_pd_from_S_mu_rt(S1, S2, mui_from_flux, RT_over_R0)
            except ValueError:
                beta_p_lao, li_lao, beta_pd_vir = np.nan, np.nan, np.nan
        if np.isfinite(alpha) and np.isfinite(mui):
            try:
                beta_p_bongard, li_bongard = virial_bongard_from_S_alpha_mu(
                    S1, S2, S3, alpha, mui
                )
            except ValueError:
                beta_p_bongard, li_bongard = np.nan, np.nan

        # The three pairwise closures and the full solve. Unlike
        # the historical pair above these return NaN at a singular denominator
        # rather than raising or returning a large finite number, so no
        # try/except is needed and an indeterminate closure stays indeterminate.
        beta_p_12, li_12 = (
            virial_pair_12_from_S_mu_rt(S1, S2, mui, RT_over_R0)
            if np.isfinite(mui) and np.isfinite(RT_over_R0)
            else (np.nan, np.nan)
        )
        beta_p_13, li_13 = (
            virial_pair_13_from_S_alpha_mu(S1, S2, S3, alpha, mui)
            if np.isfinite(alpha) and np.isfinite(mui)
            else (np.nan, np.nan)
        )
        beta_p_23, li_23 = (
            virial_pair_23_from_S_alpha_mu_rt(S2, S3, alpha, mui, RT_over_R0)
            if np.isfinite(alpha) and np.isfinite(mui) and np.isfinite(RT_over_R0)
            else (np.nan, np.nan)
        )
        beta_p_full, li_full, mui_full = (
            virial_full_123_from_S_alpha_rt(S1, S2, S3, alpha, RT_over_R0)
            if np.isfinite(alpha) and np.isfinite(RT_over_R0)
            else (np.nan, np.nan, np.nan)
        )

        # Volume-integral beta_p, li and mu_i. These invert nothing,
        # so they are the one set of values a singular closure cannot spoil, and
        # the identity residuals built on them are the primary self-consistency
        # evidence.
        beta_p_volume = np.nan
        li_volume = np.nan
        if np.isfinite(B_pa) and B_pa > 0.0 and np.isfinite(V_p) and V_p > 0.0:
            # V_p is a nansum, so a non-finite cell contributes nothing to it.
            # The numerators use np.sum, so they must be given zeros there or a
            # single degenerate cell -- the R=0 column the field fallback marks
            # NaN on purpose -- would void the whole slice.
            dV_cells = np.nan_to_num(np.asarray(vol_terms["dV"], float), nan=0.0)
            b_p_sq = np.nan_to_num(
                np.asarray(vol_terms["b_p_squared"], float), nan=0.0
            )
            # b_p_squared is B_R^2 + B_Z^2, so the square root is exact and the
            # helper squares it straight back; the round trip buys the shared
            # definition of l_i and costs nothing else.
            li_volume = float(
                virial_li_from_volume(np.sqrt(b_p_sq), dV_cells, B_pa, V_p)
            )
            # p_2d is zeros when no pressure profile could be mapped. Zero is a
            # defensible default for the surface integrals, but as the headline
            # beta_p it would assert that this equilibrium has no pressure --
            # and virial_identity would grade that assertion as a force-balance
            # violation instead of reporting that it cannot be evaluated.
            if pressure_is_mapped:
                beta_p_volume = float(
                    virial_beta_p_from_volume(
                        np.nan_to_num(p_2d, nan=0.0), dV_cells, B_pa, V_p
                    )
                )
        # mu_i has three separable sources and they must not be collapsed:
        # the volume/equilibrium-derived one already computed above,
        # the one the full three-relation solve predicts, and the measured
        # diamagnetic loop.
        mui_measured = np.nan
        delta_phi_measured = _virial_measured_diamagnetic_flux(ods, eq_idx)
        # |F_boundary|, not b0*R_0: b0's magnitude drifts within a shot
        # and F's sign is not trustworthy across sources, so each contributes
        # only what it is good for. See _vest_toroidal_field_sign.
        #
        # A slice without profiles has no F_boundary, and that is exactly the
        # caller the measured route exists for. F at the boundary is the
        # vacuum R*B_phi, which the tf IDS measures from the coil current at the
        # slice time -- the same invariant, not b0 at a radius it was not
        # defined at. A zero F_boundary is a missing one, not a field.
        # The axis field times the axis radius is the last resort: it is not
        # the vacuum field, and is used only when neither a profile F_boundary
        # nor the tf field is available.
        _field_radius, measured_b_t_source = np.nan, None
        _tf_field_radius = _virial_tf_field_radius(ods, eq_idx)
        if f_is_profile and np.isfinite(F_boundary) and F_boundary != 0.0:
            _field_radius, measured_b_t_source = abs(F_boundary), "f_boundary"
        elif np.isfinite(_tf_field_radius) and _tf_field_radius > 0.0:
            _field_radius, measured_b_t_source = _tf_field_radius, "tf"
        elif np.isfinite(F_boundary) and F_boundary != 0.0:
            _field_radius, measured_b_t_source = abs(F_boundary), "magnetic_axis"
        _b_t_for_flux = (
            _vest_toroidal_field_sign() * _field_radius / R_0
            if np.isfinite(_field_radius) and R_0
            else np.nan
        )
        if (
            np.isfinite(delta_phi_measured)
            and np.isfinite(_b_t_for_flux)
            and np.isfinite(R_0)
            and np.isfinite(B_pa)
            and B_pa > 0.0
            and np.isfinite(V_p)
            and V_p > 0.0
        ):
            # Negated: virial_muihat_from_Bt_R0_dphi is the flux convention (the
            # `hat`), and the closures below now take the volume one, the same
            # as the equilibrium's own mu_i above. Leaving it on the flux sign
            # made the measured-vs-reconstructed comparison mixed-convention --
            # self-consistently wrong before this became a comparison of two
            # different things.
            #
            # The remaining approximation is first order in (F - F_b)/F_b,
            # which no single flux measurement can improve on -- not a sign
            # ambiguity. The sign is settled: the measurement carries it,
            # positive for a paramagnetic plasma, in the convention
            # test/integration/test_diamagnetic_flux_sign.py pins.
            mui_measured = -float(
                virial_muihat_from_Bt_R0_dphi(
                    _b_t_for_flux, R_0, delta_phi_measured, B_pa, V_p
                )
            )
        # The same three closures again, on the measured mu_i, so the comparison
        # against the reconstruction is like for like.
        beta_p_12_m, li_12_m = (
            virial_pair_12_from_S_mu_rt(S1, S2, mui_measured, RT_over_R0)
            if np.isfinite(mui_measured) and np.isfinite(RT_over_R0)
            else (np.nan, np.nan)
        )
        beta_p_13_m, li_13_m = (
            virial_pair_13_from_S_alpha_mu(S1, S2, S3, alpha, mui_measured)
            if np.isfinite(alpha) and np.isfinite(mui_measured)
            else (np.nan, np.nan)
        )
        beta_p_23_m, li_23_m = (
            virial_pair_23_from_S_alpha_mu_rt(S2, S3, alpha, mui_measured, RT_over_R0)
            if np.isfinite(alpha) and np.isfinite(mui_measured) and np.isfinite(RT_over_R0)
            else (np.nan, np.nan)
        )

        # Keep backward-compatible top-level beta_p/li mapped to Lao version.
        beta_p = float(beta_p_lao) if np.isfinite(beta_p_lao) else np.nan
        li = float(li_lao) if np.isfinite(li_lao) else np.nan

        if np.isfinite(beta_p) and np.isfinite(B_pa) and np.isfinite(V_p):
            W_kin = float(kinetic_energy_from_beta_p_B_pa_V_p(beta_p, B_pa, V_p))
        else:
            W_kin = np.nan
        if np.isfinite(li) and np.isfinite(B_pa) and np.isfinite(V_p):
            W_mag = float(magnetic_energy_from_li_B_pa_V_p(li, B_pa, V_p))
        else:
            W_mag = np.nan

        out[eq_idx] = {
            "s_1": S1, "s_2": S2, "s_3": S3, "alpha": alpha,
            "alpha_method": alpha_method,
            "alpha_sources": {
                "volume": alpha_volume,
                "kappa": alpha_kappa,
                "annulus": alpha_annulus,
                "annulus_thin": alpha_annulus_thin,
            },
            "kappa": float(kappa) if np.isfinite(kappa) else np.nan,
            "B_pa": B_pa, "beta_p": beta_p, "li": li,
            "W_mag": W_mag, "W_kin": W_kin, "V_p": V_p,
            # `hat` names the flux convention throughout this codebase, so this
            # key keeps the flux quantity it has always carried; `mui` is the
            # volume one the relations use. They are negatives of each other.
            "mui_hat": float(mui_from_flux) if np.isfinite(mui_from_flux) else np.nan,
            "mui_from_flux": float(mui_from_flux) if np.isfinite(mui_from_flux) else np.nan,
            "mui": float(mui) if np.isfinite(mui) else np.nan,
            "rt": RT,
            "phi_dia_comp": phi_dia_comp,
            "beta_p_vir": float(beta_p_lao) if np.isfinite(beta_p_lao) else np.nan,
            "li_vir": float(li_lao) if np.isfinite(li_lao) else np.nan,
            "beta_pd_vir": float(beta_pd_vir) if np.isfinite(beta_pd_vir) else np.nan,
            "virial_lao": {
                "beta_p": float(beta_p_lao) if np.isfinite(beta_p_lao) else np.nan,
                "li": float(li_lao) if np.isfinite(li_lao) else np.nan,
            },
            "virial_bongard": {
                "beta_p": float(beta_p_bongard) if np.isfinite(beta_p_bongard) else np.nan,
                "li": float(li_bongard) if np.isfinite(li_bongard) else np.nan,
            },
            "beta_p_vir_lao": float(beta_p_lao) if np.isfinite(beta_p_lao) else np.nan,
            "li_vir_lao": float(li_lao) if np.isfinite(li_lao) else np.nan,
            "beta_p_vir_bongard": float(beta_p_bongard) if np.isfinite(beta_p_bongard) else np.nan,
            "li_vir_bongard": float(li_bongard) if np.isfinite(li_bongard) else np.nan,
            # --- the closure-and-consistency structure -----------------------
            # Every key above is kept as it was; the summary preset, the plot
            # recipes and the validation layer all read them by name.
            "volume": {
                "beta_p": beta_p_volume,
                "li": li_volume,
                "mu_i": float(mui) if np.isfinite(mui) else np.nan,
            },
            "pair_12": _virial_pair_block(
                beta_p_12, li_12, mui, S1, S2, S3, alpha, RT_over_R0, "e3"
            ),
            "pair_13": _virial_pair_block(
                beta_p_13, li_13, mui, S1, S2, S3, alpha, RT_over_R0, "e2"
            ),
            "pair_23": _virial_pair_block(
                beta_p_23, li_23, mui, S1, S2, S3, alpha, RT_over_R0, "e1"
            ),
            "full_123": {
                "beta_p": float(beta_p_full) if np.isfinite(beta_p_full) else np.nan,
                "li": float(li_full) if np.isfinite(li_full) else np.nan,
                "mu_i": float(mui_full) if np.isfinite(mui_full) else np.nan,
            },
            "identity": _virial_identity_block(
                beta_p_volume, li_volume, mui, S1, S2, S3, alpha, RT_over_R0
            ),
            "conditioning": _virial_conditioning_block(alpha, rt_den_ratio, RT_over_R0),
            "mu_i_sources": {
                "volume": float(mui) if np.isfinite(mui) else np.nan,
                "full_123": float(mui_full) if np.isfinite(mui_full) else np.nan,
                "measured": mui_measured,
                "measured_diamagnetic_flux": delta_phi_measured,
                # Where the measured conversion's |B_t*R_0| came from:
                # "f_boundary", "tf" (no profile F, or a mapped F of exactly
                # zero), "magnetic_axis" (neither of those and no tf), or None.
                "measured_b_t_source": (
                    measured_b_t_source if np.isfinite(mui_measured) else None
                ),
            },
            "measured_mu_i_closures": {
                "pair_12": {"beta_p": beta_p_12_m, "li": li_12_m},
                "pair_13": {"beta_p": beta_p_13_m, "li": li_13_m},
                "pair_23": {"beta_p": beta_p_23_m, "li": li_23_m},
            },
            "disagreement": _virial_disagreement_block(
                {"12": (beta_p_12, li_12), "13": (beta_p_13, li_13), "23": (beta_p_23, li_23)}
            ),
        }
        nans = [k for k in ("s_1", "s_2", "s_3", "alpha", "B_pa", "beta_p", "li", "W_mag", "W_kin")
                 if not np.isfinite(np.asarray(out[eq_idx][k], float))]
        if nans:
            logger.warning("Time slice %s: virial quantities are NaN or non-finite: %s", eq_idx, nans)
    return out


def _slice_plasma_weights(eq_ts, R_grid, Z_grid, psiN_RZ):
    """Plasma cell fractions for one equilibrium slice.

    From ``boundary.outline`` when the slice has one, through
    :func:`vaft.process.equilibrium.plasma_cell_weights`; otherwise the
    normalized-flux threshold, which that function warns about.  Read by
    membership so a missing outline is not created on the slice.
    """
    from vaft.process.equilibrium import plasma_cell_weights

    outline_r = np.asarray(eq_ts['boundary.outline.r'], float) if 'boundary.outline.r' in eq_ts else None
    outline_z = np.asarray(eq_ts['boundary.outline.z'], float) if 'boundary.outline.z' in eq_ts else None
    return plasma_cell_weights(R_grid, Z_grid, psiN_RZ, outline_r, outline_z)


def compute_reconstructed_diamagnetic_flux(ods, time_index=0):
    """
    Compute reconstructed diamagnetic flux (CDFLUX) from ODS.

    Loads equilibrium data from ODS and calls
    :func:`vaft.process.equilibrium.calculate_reconstructed_diamagnetic_flux`
    with physical quantities only. Formula: Phi_dia = Integral_surf
    (B_phi_plasma - B_phi_vacuum) dA [Wb]. Returns negative for diamagnetic plasma.
    """
    if "equilibrium.time_slice" not in ods or not len(ods["equilibrium.time_slice"]):
        raise KeyError("equilibrium.time_slice not found in ODS")
    if time_index >= len(ods["equilibrium.time_slice"]):
        raise IndexError(
            f"time_index {time_index} is out of range for equilibrium.time_slice"
        )

    eq_slice = ods["equilibrium.time_slice"][time_index]

    def _ensure_rz_shape(arr: np.ndarray, R: np.ndarray, Z: np.ndarray) -> np.ndarray:
        arr = np.asarray(arr, float)
        if arr.shape == (len(R), len(Z)):
            return arr
        if arr.shape == (len(Z), len(R)):
            return arr.T
        raise ValueError(
            f"Unexpected 2D shape {arr.shape}, expected ({len(R)}, {len(Z)}) or transposed"
        )

    R_grid = np.asarray(eq_slice["profiles_2d.0.grid.dim1"], float)
    Z_grid = np.asarray(eq_slice["profiles_2d.0.grid.dim2"], float)
    psi_RZ = _ensure_rz_shape(
        np.asarray(eq_slice["profiles_2d.0.psi"], float), R_grid, Z_grid
    )

    psi_axis = float(eq_slice["global_quantities.psi_axis"]) if "global_quantities.psi_axis" in eq_slice else np.nan
    psi_lcfs = float(eq_slice["global_quantities.psi_boundary"]) if "global_quantities.psi_boundary" in eq_slice else np.nan
    if not np.isfinite(psi_axis) or not np.isfinite(psi_lcfs) or psi_lcfs == psi_axis:
        psi_axis = float(np.nanmin(psi_RZ))
        psi_lcfs = float(np.nanmax(psi_RZ))

    f_1d = np.asarray(eq_slice["profiles_1d.f"], float)
    if "profiles_1d.psi" in eq_slice:
        psi_1d = np.asarray(eq_slice["profiles_1d.psi"], float)
        psiN_1d = (psi_1d - psi_axis) / (psi_lcfs - psi_axis)
        idx = np.argsort(psi_1d)
        f_vac_val = float(np.interp(psi_lcfs, psi_1d[idx], f_1d[idx]))
    elif "profiles_1d.psi_norm" in eq_slice:
        psiN_1d = np.asarray(eq_slice["profiles_1d.psi_norm"], float)
        f_vac_val = float(np.interp(1.0, psiN_1d, f_1d))
    else:
        raise KeyError("Need profiles_1d.psi or profiles_1d.psi_norm for F profile")

    if psiN_1d.size != f_1d.size:
        raise ValueError("profiles_1d F and psi/psi_norm must have the same length")

    weights = _slice_plasma_weights(
        eq_slice, R_grid, Z_grid, (psi_RZ - psi_axis) / (psi_lcfs - psi_axis)
    )
    return calculate_reconstructed_diamagnetic_flux(
        R_grid, Z_grid, psi_RZ, psi_axis, psi_lcfs, psiN_1d, f_1d, f_vac_val,
        weights=weights,
    )


def compute_diamagnetic_flux_measured_vs_computed(
    ods: ODS,
    time_slice: Optional[int] = None,
) -> Dict[int, Dict[str, float]]:
    """
    Compare measured vs reconstructed diamagnetic flux at equilibrium time slices.

    - measured: magnetics.diamagnetic_flux interpolated at equilibrium time
    - computed: reconstructed diamagnetic flux from equilibrium fields
    """
    if "equilibrium.time_slice" not in ods or not len(ods["equilibrium.time_slice"]):
        raise KeyError("equilibrium.time_slice not found in ODS")

    # Measured diamagnetic flux (magnetics.diamagnetic_flux) interpolated at each equilibrium time
    delta_phi_interp = None
    if "magnetics.diamagnetic_flux.0.data" in ods and "magnetics.time" in ods and len(ods["magnetics.diamagnetic_flux"]) > 0:
        t_mag = np.asarray(ods["magnetics.time"], float)
        flux_mag = np.asarray(ods["magnetics.diamagnetic_flux.0.data"], float)
        if t_mag.size >= 2 and flux_mag.size == t_mag.size:
            delta_phi_interp = interp1d(
                t_mag, flux_mag,
                kind="linear",
                bounds_error=False,
                fill_value=(flux_mag[0], flux_mag[-1]),
            )
    else:
        raise KeyError("Missing magnetics.diamagnetic_flux.0.data or magnetics.time")

    if delta_phi_interp is None:
        raise ValueError("Unable to build measured diamagnetic-flux interpolator.")

    slices_to_process = (
        list(range(len(ods["equilibrium.time_slice"])))
        if time_slice is None
        else [int(time_slice)]
    )

    out: Dict[int, Dict[str, float]] = {}
    for eq_idx in slices_to_process:
        if eq_idx < 0 or eq_idx >= len(ods["equilibrium.time_slice"]):
            raise IndexError(f"time_slice {eq_idx} is out of bounds for equilibrium.time_slice")

        eq_ts = ods["equilibrium.time_slice"][eq_idx]
        t_eq = float(eq_ts["time"]) if "time" in eq_ts else np.nan
        if (not np.isfinite(float(t_eq))) and "equilibrium.time" in ods and eq_idx < len(ods["equilibrium.time"]):
            t_eq = float(ods["equilibrium.time"][eq_idx])
        t_eq = float(t_eq)
        if not np.isfinite(t_eq):
            raise ValueError(f"Missing finite equilibrium time for time_slice {eq_idx}")

        measured = float(delta_phi_interp(t_eq))
        computed = float(compute_reconstructed_diamagnetic_flux(ods, time_index=eq_idx))
        difference = computed - measured
        relative_error = np.nan if measured == 0.0 else difference / measured

        out[eq_idx] = {
            "time": t_eq,
            "measured": measured,
            "computed": computed,
            "difference": float(difference),
            "relative_error": float(relative_error) if np.isfinite(relative_error) else np.nan,
        }

    return out


def compute_diamagnetism(ods, time_index=0):
    """
    Compute diamagnetism μ_i from ODS using the volume-integral definition.

    μ_i = (1 / (B_pa² Ω)) ∫_Ω (B_tv² - B_t²) dV

    Loads equilibrium data, B_pa (average boundary poloidal field), V_p (plasma volume),
    and calls :func:`vaft.process.equilibrium.calculate_diamagnetism`.
    """
    if "equilibrium.time_slice" not in ods or not len(ods["equilibrium.time_slice"]):
        raise KeyError("equilibrium.time_slice not found in ODS")
    if time_index >= len(ods["equilibrium.time_slice"]):
        raise IndexError(
            f"time_index {time_index} is out of range for equilibrium.time_slice"
        )

    eq_slice = ods["equilibrium.time_slice"][time_index]

    def _ensure_rz_shape(arr: np.ndarray, R: np.ndarray, Z: np.ndarray) -> np.ndarray:
        arr = np.asarray(arr, float)
        if arr.shape == (len(R), len(Z)):
            return arr
        if arr.shape == (len(Z), len(R)):
            return arr.T
        raise ValueError(
            f"Unexpected 2D shape {arr.shape}, expected ({len(R)}, {len(Z)}) or transposed"
        )

    R_grid = np.asarray(eq_slice["profiles_2d.0.grid.dim1"], float)
    Z_grid = np.asarray(eq_slice["profiles_2d.0.grid.dim2"], float)
    # poloidal_field_at_boundary below needs psi in Wb/rad.
    # The whole ODS, not the bare slice: the declared COCOS lives at the root.
    _psi_factor = ods_psi_to_wb_per_radian_factor(ods, time_index)
    psi_RZ = _ensure_rz_shape(
        np.asarray(eq_slice["profiles_2d.0.psi"], float), R_grid, Z_grid
    ) * _psi_factor

    psi_axis = float(eq_slice["global_quantities.psi_axis"]) * _psi_factor if "global_quantities.psi_axis" in eq_slice else np.nan
    psi_lcfs = float(eq_slice["global_quantities.psi_boundary"]) * _psi_factor if "global_quantities.psi_boundary" in eq_slice else np.nan
    if not np.isfinite(psi_axis) or not np.isfinite(psi_lcfs) or psi_lcfs == psi_axis:
        psi_axis = float(np.nanmin(psi_RZ))
        psi_lcfs = float(np.nanmax(psi_RZ))

    f_1d = np.asarray(eq_slice["profiles_1d.f"], float)
    if "profiles_1d.psi" in eq_slice:
        psi_1d = np.asarray(eq_slice["profiles_1d.psi"], float) * _psi_factor
        psiN_1d = (psi_1d - psi_axis) / (psi_lcfs - psi_axis)
        idx = np.argsort(psi_1d)
        psi_1d_s = psi_1d[idx]
        f_1d_s = f_1d[idx]
        f_at_lcfs = float(np.interp(psi_lcfs, psi_1d_s, f_1d_s))
        # F_vac is defined at LCFS only (vacuum reference). If μ_i comes out with
        # unexpected sign, check F profile sign convention (F = R*B_φ) and that
        # psi_norm/psi ordering (axis vs boundary) matches the equilibrium.
        f_vac_val = f_at_lcfs
    elif "profiles_1d.psi_norm" in eq_slice:
        psiN_1d = np.asarray(eq_slice["profiles_1d.psi_norm"], float)
        # OMAS: psi_norm 0 = axis, 1 = LCFS → F_vac = F at psi_norm=1
        f_vac_val = float(np.interp(1.0, psiN_1d, f_1d))
    else:
        raise KeyError("Need profiles_1d.psi or profiles_1d.psi_norm for F profile")

    if psiN_1d.size != f_1d.size:
        raise ValueError("profiles_1d F and psi/psi_norm must have the same length")

    R_bdry = np.asarray(eq_slice["boundary.outline.r"], float)
    Z_bdry = np.asarray(eq_slice["boundary.outline.z"], float)
    B_p_bdry, _, _ = poloidal_field_at_boundary(
        R_grid, Z_grid, psi_RZ, R_bdry, Z_bdry, cocos=_per_radian_cocos(ods)
    )
    B_pa = float(calculate_average_boundary_poloidal_field(R_bdry, Z_bdry, B_p_bdry))

    V_p = None
    if "profiles_1d.volume" in eq_slice:
        # IMAS profiles_1d.volume is the volume ENCLOSED by each flux surface,
        # cumulative from 0 on the axis to the plasma volume at the LCFS; the
        # normaliser is its LCFS value (update_equilibrium_global_quantities_volume
        # reads the same profile's last point), not its mean.
        vol = np.asarray(eq_slice["profiles_1d.volume"], float)
        if vol.size >= 1 and np.isfinite(vol).any():
            V_p = float(np.nanmax(vol))
    if V_p is None or V_p <= 0:
        R_bc = np.append(R_bdry, R_bdry[0]) if (R_bdry[0] != R_bdry[-1] or Z_bdry[0] != Z_bdry[-1]) else R_bdry
        Z_bc = np.append(Z_bdry, Z_bdry[0]) if (R_bdry[0] != R_bdry[-1] or Z_bdry[0] != Z_bdry[-1]) else Z_bdry
        dR_b = np.diff(R_bc)
        dZ_b = np.diff(Z_bc)
        R_mid_b = 0.5 * (R_bc[:-1] + R_bc[1:])
        V_p = float(np.abs(-np.sum(np.pi * (R_mid_b**2) * dZ_b)))

    weights = _slice_plasma_weights(
        eq_slice, R_grid, Z_grid, (psi_RZ - psi_axis) / (psi_lcfs - psi_axis)
    )
    return calculate_diamagnetism(
        R_grid, Z_grid, psi_RZ, psi_axis, psi_lcfs,
        psiN_1d, f_1d, f_vac_val, B_pa, V_p=V_p, weights=weights,
    )


def compute_ohmic_heating_power_from_core_profiles(ods: ODS, time_slice: Optional[int] = None,
                                                    Z_eff: Optional[float] = None,
                                                    ln_Lambda: Optional[float] = None) -> float:
    """
    Compute ohmic heating power from core profiles.
    
    Calculates P_Ω,diss = ∫_V η J_φ² dV where:
    - η is Spitzer resistivity calculated from T_e
    - J_φ is toroidal current density from equilibrium
    - Integration is over plasma volume
    
    Args:
        ods: OMAS data structure
        time_slice: Time slice index for core profile (None = use first available)
        Z_eff: Effective charge for the NRL parallel Spitzer resistivity.
            Required: omitting it raises TypeError since 0.9.0 (#1188); the
            hidden fallback of 2.0 was deprecated in 0.7.0.
        ln_Lambda: Coulomb logarithm; as Z_eff (former fallback 17.0).
    
    Returns:
        P_ohm: Ohmic heating power [W]
    
    Raises:
        TypeError: If Z_eff or ln_Lambda is omitted
        KeyError: If required data is missing
        ValueError: If plasma volume is zero
    """
    from vaft.omas.update import update_equilibrium_profiles_1d_normalized_psi, update_equilibrium_profiles_2d_j_tor

    if Z_eff is None or ln_Lambda is None:
        missing = [name for name, value in (("Z_eff", Z_eff), ("ln_Lambda", ln_Lambda))
                   if value is None]
        raise TypeError(
            f"compute_ohmic_heating_power_from_core_profiles called without {', '.join(missing)}; "
            "Z_eff and ln_Lambda are physics inputs, not defaults -- the hidden fallbacks "
            "Z_eff=2, ln_Lambda=17 were removed in 0.9.0 (#1188). Pass them explicitly."
        )

    # Find matching time indices between core_profiles and equilibrium
    cp_idx, equil_idx, time = find_matching_time_indices(ods, time_slice)
    
    cp_ts = ods['core_profiles.profiles_1d'][cp_idx]
    eq_ts = ods['equilibrium.time_slice'][equil_idx]
    
    # Get core profile data: T_e and rho_tor_norm
    grid = cp_ts['grid'] if 'grid' in cp_ts else (ods['core_profiles.grid'] if 'core_profiles.grid' in ods else ODS())
    if 'rho_tor_norm' not in grid:
        raise KeyError(f"rho_tor_norm grid missing for core_profiles.profiles_1d[{cp_idx}]")
    
    rho_tor_norm_cp = np.asarray(grid['rho_tor_norm'], float)
    
    if 'electrons.temperature' not in cp_ts:
        raise KeyError(f"electrons.temperature missing in core_profiles.profiles_1d[{cp_idx}]")
    T_e_1d_rho = np.asarray(cp_ts['electrons.temperature'], float)
    
    # Get equilibrium profiles_1d for coordinate conversion
    eq_profiles_1d = eq_ts['profiles_1d'] if 'profiles_1d' in eq_ts else ODS()
    
    # Ensure equilibrium has psi_norm
    if 'psi_norm' not in eq_profiles_1d:
        update_equilibrium_profiles_1d_normalized_psi(ods, time_slice=equil_idx)
        eq_profiles_1d = eq_ts['profiles_1d'] if 'profiles_1d' in eq_ts else ODS()
        if 'psi_norm' not in eq_profiles_1d:
            raise KeyError(f"Failed to create psi_norm for equilibrium.time_slice[{equil_idx}]")
    
    if 'rho_tor_norm' not in eq_profiles_1d:
        raise KeyError(f"rho_tor_norm missing in equilibrium.profiles_1d for time_slice[{equil_idx}]")
    
    rho_tor_norm_eq = np.asarray(eq_profiles_1d['rho_tor_norm'], float)
    psi_norm_eq = np.asarray(eq_profiles_1d['psi_norm'], float)
    
    # Ensure monotonicity
    if not np.all(np.diff(rho_tor_norm_eq) > 0):
        sort_idx = np.argsort(rho_tor_norm_eq)
        rho_tor_norm_eq_sorted = rho_tor_norm_eq[sort_idx]
        psi_norm_eq_sorted = psi_norm_eq[sort_idx]
        unique_mask = np.concatenate(([True], np.diff(rho_tor_norm_eq_sorted) > 1e-10))
        rho_tor_norm_eq_sorted = rho_tor_norm_eq_sorted[unique_mask]
        psi_norm_eq_sorted = psi_norm_eq_sorted[unique_mask]
    else:
        rho_tor_norm_eq_sorted = rho_tor_norm_eq
        psi_norm_eq_sorted = psi_norm_eq
    
    # Use equilibrium psi_norm grid as target coordinate system
    psiN_1d = psi_norm_eq_sorted
    
    # Create inverse mapping: psi_norm -> rho_tor_norm
    interp_psi_to_rho = interp1d(psi_norm_eq_sorted, rho_tor_norm_eq_sorted,
                                 kind='linear',
                                 bounds_error=False,
                                 fill_value=(rho_tor_norm_eq_sorted[0], rho_tor_norm_eq_sorted[-1]))
    rho_tor_norm_at_psiN = interp_psi_to_rho(psiN_1d)
    
    # Interpolate T_e to psi_norm coordinate
    interp_func = interp1d(rho_tor_norm_cp, T_e_1d_rho,
                          kind='linear',
                          bounds_error=False,
                          fill_value=(T_e_1d_rho[0], T_e_1d_rho[-1]))
    T_e_1d = interp_func(rho_tor_norm_at_psiN)
    
    # Get equilibrium 2D grid and ψ(R,Z)
    R_grid = np.asarray(eq_ts['profiles_2d.0.grid.dim1'], float)
    Z_grid = np.asarray(eq_ts['profiles_2d.0.grid.dim2'], float)
    psi_RZ = np.asarray(eq_ts['profiles_2d.0.psi'], float)
    
    # Ensure psi_RZ shape convention is (len(R), len(Z))
    # When R_grid and Z_grid have the same length, use physical properties:
    # R_grid: major radius, typically all positive (R >= 0)
    # Z_grid: vertical position, typically has negative values (up-down symmetry)
    if psi_RZ.shape != (len(R_grid), len(Z_grid)):
        if psi_RZ.shape == (len(Z_grid), len(R_grid)):
            psi_RZ = psi_RZ.T
        else:
            raise ValueError(
                f"Unexpected psi_RZ shape {psi_RZ.shape}; expected {(len(R_grid), len(Z_grid))} or {(len(Z_grid), len(R_grid))}"
            )
    
    psi_axis = float(eq_ts['global_quantities.psi_axis'])
    psi_lcfs = float(eq_ts['global_quantities.psi_boundary'])
    
    # Map T_e to 2D (R,Z)
    T_e_RZ, psiN_RZ = psi_to_rz(psiN_1d, T_e_1d, psi_RZ, psi_axis, psi_lcfs, fill_outside="edge")
    
    # Calculate Spitzer resistivity 2D profile
    # Handle zero/negative temperatures (outside plasma)
    T_e_RZ_safe = np.where(T_e_RZ > 0, T_e_RZ, np.nan)
    eta_RZ = np.zeros_like(T_e_RZ)
    valid_mask = ~np.isnan(T_e_RZ_safe)
    eta_RZ[valid_mask] = spitzer_resistivity_from_T_e_Z_eff_ln_Lambda(
        T_e_RZ_safe[valid_mask], Z_eff=Z_eff, ln_Lambda=ln_Lambda
    )
    
    # Get J_tor from equilibrium profiles_2d
    J_phi_RZ = None
    for key in ['profiles_2d.0.j_tor']:
        if key in eq_ts:
            try:
                J_phi_RZ = np.asarray(eq_ts[key], float)
                # Ensure shape matches (len(R), len(Z))
                if J_phi_RZ.shape != (len(R_grid), len(Z_grid)):
                    if J_phi_RZ.shape == (len(Z_grid), len(R_grid)):
                        J_phi_RZ = J_phi_RZ.T
                    else:
                        raise ValueError(f"J_phi shape {J_phi_RZ.shape} doesn't match grid")
                break
            except Exception as e:
                logger.warning(f"Found {key} but could not use it: {e}")
    
    # If j_tor not found, try to build it from 1D profile
    if J_phi_RZ is None:
        try:
            update_equilibrium_profiles_2d_j_tor(ods, time_slice=equil_idx)
            # Try again after update
            if 'profiles_2d.0.j_tor' in eq_ts:
                J_phi_RZ = np.asarray(eq_ts['profiles_2d.0.j_tor'], float)
                # Ensure shape matches (len(R), len(Z))
                if J_phi_RZ.shape != (len(R_grid), len(Z_grid)):
                    if J_phi_RZ.shape == (len(Z_grid), len(R_grid)):
                        J_phi_RZ = J_phi_RZ.T
                    else:
                        raise ValueError(f"J_phi shape {J_phi_RZ.shape} doesn't match grid")
        except Exception as e:
            logger.warning(f"Could not build 2D j_tor from 1D profile: {e}")
    
    if J_phi_RZ is None:
        raise KeyError(f"Toroidal current density (j_tor/jtor/j) not found in equilibrium.time_slice[{equil_idx}].profiles_2d.0 and could not be built from profiles_1d.j_tor")
    
    # j_tor is NaN outside the confined region by design (update's
    # _inside_boundary); the outline weights below can still reach a sliver
    # edge cell just past psiN = 1 (86 cells on 39915 slice 0), where a NaN
    # would make the whole integral NaN.  There is no current there.
    J_phi_RZ = np.where(np.isfinite(J_phi_RZ), J_phi_RZ, 0.0)

    # Calculate eta * J_phi^2 2D profile
    eta_J2_RZ = eta_RZ * (J_phi_RZ ** 2)
    
    # Compute volume integral: P_ohm = ∫_V η J_φ² dV
    # Using volume_average: returns (average, volume), so integral = average * volume
    p_avg, V = volume_average(
        eta_J2_RZ, psiN_RZ, R_grid, Z_grid,
        weights=_slice_plasma_weights(eq_ts, R_grid, Z_grid, psiN_RZ),
    )
    P_ohm = float(p_avg * V)  # [W]
    
    return P_ohm

def compute_volume_averaged_pressure(ods: ODS, time_slice: Optional[int] = None, option: str = 'equilibrium') -> np.ndarray:
    """
    Compute volume-averaged pressure for equilibrium time slices.
    
    Two options available:
    - 'equilibrium': Uses profiles_1d.psi_norm and profiles_1d.pressure from equilibrium
    - 'core_profiles': Computes pressure from core_profiles as p = 2 * n_e * T_e * e
    
    Args:
        ods: OMAS data structure
        time_slice: If None, compute for all time slices. If int, compute for specific slice.
        option: 'equilibrium' or 'core_profiles' (default: 'equilibrium')
    
    Returns:
        np.ndarray: Volume-averaged pressure array (length = number of time slices processed)
    """
    from vaft.omas.update import update_equilibrium_profiles_1d_normalized_psi
    
    if 'equilibrium.time_slice' not in ods or not len(ods['equilibrium.time_slice']):
        raise KeyError("equilibrium.time_slice not found in ODS")
    
    def _ensure_rz_shape(arr: np.ndarray, R: np.ndarray, Z: np.ndarray) -> np.ndarray:
        """Ensure 2D array is shaped as (len(R), len(Z)) to match indexing='ij' mesh."""
        arr = np.asarray(arr)
        if arr.shape == (len(R), len(Z)):
            return arr
        if arr.shape == (len(Z), len(R)):
            return arr.T
        raise ValueError(f"Unexpected 2D array shape {arr.shape}, expected {(len(R), len(Z))} or {(len(Z), len(R))}")
    
    # Determine which time slices to process
    if time_slice is None:
        time_slices = list(range(len(ods['equilibrium.time_slice'])))
    else:
        time_slices = [int(time_slice)]
        if time_slice >= len(ods['equilibrium.time_slice']):
            raise IndexError(f"time_slice {time_slice} is out of bounds")

    if option == 'core_profiles':
        if 'core_profiles.profiles_1d' not in ods or len(ods['core_profiles.profiles_1d']) == 0:
            logger.warning(
                "core_profiles.profiles_1d not found; returning NaN volume-averaged pressure "
                "for %d equilibrium slices.",
                len(time_slices),
            )
            return np.full(len(time_slices), np.nan, dtype=float)
    
    pressure_vol_avg_list = []
    no_matching_cp_slices = []
    
    for eq_idx in time_slices:
        eq_ts = ods['equilibrium.time_slice'][eq_idx]
        update_equilibrium_profiles_1d_normalized_psi(ods, time_slice=eq_idx)
        try:
            # Load 2D grid + psi
            R_grid = np.asarray(eq_ts['profiles_2d.0.grid.dim1'], float)
            Z_grid = np.asarray(eq_ts['profiles_2d.0.grid.dim2'], float)
            psi_RZ = _ensure_rz_shape(np.asarray(eq_ts['profiles_2d.0.psi'], float), R_grid, Z_grid)
            
            # Get psi normalization constants
            psi_axis = float(eq_ts['global_quantities.psi_axis']) if 'global_quantities.psi_axis' in eq_ts else np.nan
            psi_lcfs = float(eq_ts['global_quantities.psi_boundary']) if 'global_quantities.psi_boundary' in eq_ts else np.nan
            if not np.isfinite(psi_axis) or not np.isfinite(psi_lcfs) or psi_lcfs == psi_axis:
                # Fallback: normalize by min/max of psi_RZ
                psi_axis = float(np.nanmin(psi_RZ))
                psi_lcfs = float(np.nanmax(psi_RZ))
            
            if option == 'equilibrium':
                # Extract 1D profiles: psi_norm and pressure from equilibrium
                psi_norm_1d = np.asarray(eq_ts['profiles_1d.psi_norm'], float)
                p_1d = np.asarray(eq_ts['profiles_1d.pressure'], float)
                
                # Check that arrays have same length
                if len(psi_norm_1d) != len(p_1d):
                    logger.warning(f"Time slice {eq_idx}: psi_norm and pressure have different lengths, skipping")
                    pressure_vol_avg_list.append(np.nan)
                    continue
                
            elif option == 'core_profiles':
                # Compute pressure from core_profiles: p = 2 * n_e * T_e * e
                if 'core_profiles.profiles_1d' not in ods or len(ods['core_profiles.profiles_1d']) == 0:
                    logger.warning(f"Time slice {eq_idx}: core_profiles.profiles_1d not found, skipping")
                    pressure_vol_avg_list.append(np.nan)
                    continue
                
                # Find matching core profile time slice using find_matching_time_indices
                # Iterate through core profiles to find one that matches this equilibrium index
                cp_idx = None
                for cp_idx_candidate in range(len(ods['core_profiles.profiles_1d'])):
                    try:
                        cp_idx_found, equil_idx_found, _ = find_matching_time_indices(ods, time_slice=cp_idx_candidate)
                        if equil_idx_found == eq_idx:
                            cp_idx = cp_idx_found
                            break
                    except (KeyError, ValueError):
                        # Continue searching if this core profile doesn't match
                        continue
                
                if cp_idx is None:
                    no_matching_cp_slices.append(eq_idx)
                    pressure_vol_avg_list.append(np.nan)
                    continue
                
                cp_ts = ods['core_profiles.profiles_1d'][cp_idx]
                
                # Get core profile grid
                grid = cp_ts['grid'] if 'grid' in cp_ts else (ods['core_profiles.grid'] if 'core_profiles.grid' in ods else ODS())
                if 'rho_tor_norm' not in grid:
                    logger.warning(f"Time slice {eq_idx}: rho_tor_norm grid missing in core_profiles, skipping")
                    pressure_vol_avg_list.append(np.nan)
                    continue
                
                rho_tor_norm_cp = np.asarray(grid['rho_tor_norm'], float)
                
                # Get n_e and T_e
                if 'electrons.density' not in cp_ts:
                    logger.warning(f"Time slice {eq_idx}: electrons.density missing in core_profiles, skipping")
                    pressure_vol_avg_list.append(np.nan)
                    continue
                n_e_1d_rho = np.asarray(cp_ts['electrons.density'], float)
                
                if 'electrons.temperature' not in cp_ts:
                    logger.warning(f"Time slice {eq_idx}: electrons.temperature missing in core_profiles, skipping")
                    pressure_vol_avg_list.append(np.nan)
                    continue
                T_e_1d_rho = np.asarray(cp_ts['electrons.temperature'], float)
                
                # Check array lengths
                if len(rho_tor_norm_cp) != len(n_e_1d_rho) or len(rho_tor_norm_cp) != len(T_e_1d_rho):
                    logger.warning(f"Time slice {eq_idx}: Array length mismatch in core_profiles, skipping")
                    pressure_vol_avg_list.append(np.nan)
                    continue
                
                # Get equilibrium profiles_1d for coordinate conversion
                eq_profiles_1d = eq_ts['profiles_1d'] if 'profiles_1d' in eq_ts else ODS()
                
                # Ensure equilibrium has psi_norm
                if 'psi_norm' not in eq_profiles_1d:
                    update_equilibrium_profiles_1d_normalized_psi(ods, time_slice=eq_idx)
                    eq_profiles_1d = eq_ts['profiles_1d'] if 'profiles_1d' in eq_ts else ODS()
                    if 'psi_norm' not in eq_profiles_1d:
                        logger.warning(f"Time slice {eq_idx}: Failed to create psi_norm, skipping")
                        pressure_vol_avg_list.append(np.nan)
                        continue
                
                if 'rho_tor_norm' not in eq_profiles_1d:
                    logger.warning(f"Time slice {eq_idx}: rho_tor_norm missing in equilibrium.profiles_1d, skipping")
                    pressure_vol_avg_list.append(np.nan)
                    continue
                
                rho_tor_norm_eq = np.asarray(eq_profiles_1d['rho_tor_norm'], float)
                psi_norm_eq = np.asarray(eq_profiles_1d['psi_norm'], float)
                
                # Ensure monotonicity
                if not np.all(np.diff(rho_tor_norm_eq) > 0):
                    sort_idx = np.argsort(rho_tor_norm_eq)
                    rho_tor_norm_eq_sorted = rho_tor_norm_eq[sort_idx]
                    psi_norm_eq_sorted = psi_norm_eq[sort_idx]
                    unique_mask = np.concatenate(([True], np.diff(rho_tor_norm_eq_sorted) > 1e-10))
                    rho_tor_norm_eq_sorted = rho_tor_norm_eq_sorted[unique_mask]
                    psi_norm_eq_sorted = psi_norm_eq_sorted[unique_mask]
                else:
                    rho_tor_norm_eq_sorted = rho_tor_norm_eq
                    psi_norm_eq_sorted = psi_norm_eq
                
                # Use equilibrium psi_norm grid as target coordinate system
                psiN_1d = psi_norm_eq_sorted
                
                # Create inverse mapping: psi_norm -> rho_tor_norm
                interp_psi_to_rho = interp1d(psi_norm_eq_sorted, rho_tor_norm_eq_sorted,
                                             kind='linear',
                                             bounds_error=False,
                                             fill_value=(rho_tor_norm_eq_sorted[0], rho_tor_norm_eq_sorted[-1]))
                rho_tor_norm_at_psiN = interp_psi_to_rho(psiN_1d)
                
                # Interpolate n_e and T_e to psi_norm coordinate
                interp_n_e = interp1d(rho_tor_norm_cp, n_e_1d_rho,
                                      kind='linear',
                                      bounds_error=False,
                                      fill_value=(n_e_1d_rho[0], n_e_1d_rho[-1]))
                n_e_1d = interp_n_e(rho_tor_norm_at_psiN)
                
                interp_T_e = interp1d(rho_tor_norm_cp, T_e_1d_rho,
                                      kind='linear',
                                      bounds_error=False,
                                      fill_value=(T_e_1d_rho[0], T_e_1d_rho[-1]))
                T_e_1d = interp_T_e(rho_tor_norm_at_psiN)
                
                # Calculate pressure: p = 2 * n_e * T_e * e
                # T_e is in eV, e = 1.602176634e-19 C (elementary charge)
                QE = 1.602176634e-19  # elementary charge [C]
                p_1d = 2.0 * n_e_1d * T_e_1d * QE  # [Pa]
                
                # Use psi_norm_1d from equilibrium
                psi_norm_1d = psiN_1d
                
            else:
                raise ValueError(f"Invalid option: {option}. Must be 'equilibrium' or 'core_profiles'")
            
            # Build 2D pressure map using psi_to_RZ
            p_RZ, psiN_RZ = psi_to_rz(
                psi_norm_1d, p_1d, psi_RZ, psi_axis, psi_lcfs, fill_outside="edge"
            )
            
            # Compute volume average
            p_avg, _ = volume_average(
                p_RZ, psiN_RZ, R_grid, Z_grid,
                weights=_slice_plasma_weights(eq_ts, R_grid, Z_grid, psiN_RZ),
            )
            pressure_vol_avg_list.append(float(p_avg))
            
        except Exception as e:
            logger.warning(f"Time slice {eq_idx}: Could not compute volume-averaged pressure: {e}")
            pressure_vol_avg_list.append(np.nan)
    
    if no_matching_cp_slices:
        preview = no_matching_cp_slices[:10]
        suffix = "..." if len(no_matching_cp_slices) > 10 else ""
        logger.warning(
            "No matching core profile time slice found for %d/%d equilibrium slices; "
            "skipping those slices (indices: %s%s)",
            len(no_matching_cp_slices),
            len(time_slices),
            preview,
            suffix,
        )

    return np.asarray(pressure_vol_avg_list, float)


# =====================================================================

# FAST-camera EFIT overlay: pinhole projection of equilibrium/wall geometry
# into camera pixel space. Read-only: computes and returns projected pixel
# coordinates, never writes them back into the ods.
# =====================================================================


_CAMERA_VISIBLE_CALIBRATED_SHOTS = (34764, 39915, 47518)
_DEFAULT_FLUX_SURFACE_LEVELS = (0.25, 0.5, 0.75, 0.95)


def _load_camera_intrinsics(intrinsics_path: str | Path | None = None) -> dict:
    """Load the shared VEST FAST-camera intrinsics (fx, fy, cx, cy, distortion)."""
    import json

    from vaft.machine_mapping import resolve_geometry_asset

    if intrinsics_path is not None:
        path = Path(intrinsics_path).expanduser()
    else:
        path = resolve_geometry_asset("camera_visible/intrinsics.json")
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    camera_matrix = np.array(
        [[data["fx"], 0.0, data["cx"]], [0.0, data["fy"], data["cy"]], [0.0, 0.0, 1.0]],
        dtype=float,
    )
    dist_coeffs = np.array(
        [data["k1"], data["k2"], data["p1"], data["p2"], data["k3"]], dtype=float
    )
    return {
        "camera_matrix": camera_matrix,
        "dist_coeffs": dist_coeffs,
        "image_size": tuple(data["image_size"]),
    }


def _load_camera_pose(shot: int, pose_path: str | Path | None = None) -> dict:
    """Load a calibrated FAST-camera pose (rvec, tvec) for one shot."""
    import json

    from vaft.machine_mapping import resolve_geometry_asset

    if pose_path is not None:
        path = Path(pose_path).expanduser()
    else:
        try:
            path = resolve_geometry_asset(f"camera_visible/pose_{int(shot)}.json")
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"No calibrated FAST-camera pose is packaged for shot {shot}. "
                f"Calibrated shots: {_CAMERA_VISIBLE_CALIBRATED_SHOTS}. "
                "Provide pose_path to use an external pose file."
            ) from exc
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    return {
        "rvec": np.array(data["rvec"], dtype=float),
        "tvec": np.array(data["tvec"], dtype=float),
        "convention": data.get("convention"),
    }


def _nearest_index(values: np.ndarray, target: float) -> int:
    return int(np.argmin(np.abs(np.asarray(values, dtype=float) - float(target))))


def _resolve_camera_frame(
    ods: Any,
    *,
    channel: int,
    detector: int,
    frame_index: int | None,
    frame_time: float | None,
) -> tuple[int, float, tuple[int, ...]]:
    """Resolve a camera_visible frame index/time by explicit index or nearest time."""
    frame_prefix = f"camera_visible.channel.{channel}.detector.{detector}.frame"
    n_frames = len(ods[frame_prefix])
    frame_times = np.asarray(
        [float(ods[f"{frame_prefix}.{i}.time"]) for i in range(n_frames)], dtype=float
    )
    if frame_index is not None and frame_time is not None:
        raise ValueError("Specify at most one of frame_index or frame_time.")
    if frame_index is not None:
        resolved_frame_index = int(frame_index)
    elif frame_time is not None:
        resolved_frame_index = _nearest_index(frame_times, frame_time)
    else:
        resolved_frame_index = 0
    resolved_frame_time = float(frame_times[resolved_frame_index])
    image_shape = np.asarray(ods[f"{frame_prefix}.{resolved_frame_index}.image_raw"]).shape
    return resolved_frame_index, resolved_frame_time, image_shape


def _resolve_equilibrium_time_slice(ods: Any, time: float) -> tuple[int, float, Any]:
    """Resolve the equilibrium time slice nearest to ``time``."""
    equilibrium_times = np.asarray(ods["equilibrium.time"], dtype=float)
    equilibrium_time_index = _nearest_index(equilibrium_times, time)
    equilibrium_time = float(equilibrium_times[equilibrium_time_index])
    time_slice = ods[f"equilibrium.time_slice.{equilibrium_time_index}"]
    return equilibrium_time_index, equilibrium_time, time_slice


def camera_projection_for(
    shot: int,
    *,
    pose_path: str | Path | None = None,
    intrinsics_path: str | Path | None = None,
) -> "CameraProjection":
    """The calibrated FAST-camera projection packaged for ``shot``.

    One place loads intrinsics and pose and records where they came from, so
    every overlay -- wall, LCFS, flux surfaces, field lines -- projects
    through the same model.  Raises the loaders'
    ``FileNotFoundError`` naming the shot when no pose is packaged.
    """
    from vaft.process.camera_geometry import CameraProjection

    intrinsics = _load_camera_intrinsics(intrinsics_path)
    pose = _load_camera_pose(shot, pose_path)
    provenance = {
        "shot": int(shot),
        "intrinsics": str(intrinsics_path) if intrinsics_path else "packaged camera_visible/intrinsics.json",
        "pose": str(pose_path) if pose_path else f"packaged camera_visible/pose_{int(shot)}.json",
    }
    for key in ("reproj_mean_px", "reproj_max_px", "created", "convention"):
        if key in pose:
            provenance[key] = pose[key]
    return CameraProjection(
        camera_matrix=intrinsics["camera_matrix"], dist_coeffs=intrinsics["dist_coeffs"],
        rvec=pose["rvec"], tvec=pose["tvec"], method="calibrated", provenance=provenance,
    )


def compute_camera_visible_efit_overlay(
    ods: Any,
    shot: int,
    *,
    channel: int = 0,
    detector: int = 0,
    frame_index: int | None = None,
    frame_time: float | None = None,
    theta_deg_range: tuple[float, float] = (-90.0, 90.0),
    n_theta: int = 181,
    flux_surface_levels: tuple[float, ...] = _DEFAULT_FLUX_SURFACE_LEVELS,
    pose_path: str | Path | None = None,
    intrinsics_path: str | Path | None = None,
    projection: "CameraProjection | None" = None,
) -> dict[str, Any]:
    """Project equilibrium/wall geometry into FAST-camera pixel space for one frame.

    Reads ``camera_visible`` (frame selection), ``equilibrium`` (LCFS, magnetic
    axis, psi grid, nearest time slice), and ``wall`` (limiter outline) from
    ``ods``; forward-projects each through the calibrated pinhole camera model
    for ``shot`` (see :mod:`vaft.process.camera_geometry`). Nothing is written
    back into ``ods`` -- this returns plain arrays only.

    Select the camera frame by ``frame_index`` or nearest ``frame_time``
    (defaults to the first frame if neither is given). Flux surfaces are
    derived from the equilibrium's 2D psi grid at the requested normalized-psi
    ``flux_surface_levels`` (not the LCFS-only ``boundary.outline``, which is
    used directly as the LCFS overlay).
    """
    if projection is None:
        projection = camera_projection_for(shot, pose_path=pose_path, intrinsics_path=intrinsics_path)

    resolved_frame_index, resolved_frame_time, image_shape = _resolve_camera_frame(
        ods, channel=channel, detector=detector, frame_index=frame_index, frame_time=frame_time
    )
    equilibrium_time_index, equilibrium_time, time_slice = _resolve_equilibrium_time_slice(
        ods, resolved_frame_time
    )

    theta_rad = np.deg2rad(np.linspace(theta_deg_range[0], theta_deg_range[1], n_theta))

    def _project_rz(r_m: np.ndarray, z_m: np.ndarray) -> np.ndarray:
        world_cm = sweep_toroidal(r_m, z_m, theta_rad)
        pixel_uv, valid_mask = project_points(
            world_cm, projection.rvec, projection.tvec, projection.camera_matrix, projection.dist_coeffs
        )
        return pixel_uv[valid_mask]

    wall_r = np.asarray(ods["wall.description_2d.0.limiter.unit.0.outline.r"], dtype=float)
    wall_z = np.asarray(ods["wall.description_2d.0.limiter.unit.0.outline.z"], dtype=float)
    wall_uv = _project_rz(wall_r, wall_z)

    lcfs_r = np.asarray(time_slice["boundary.outline.r"], dtype=float)
    lcfs_z = np.asarray(time_slice["boundary.outline.z"], dtype=float)
    lcfs_uv = _project_rz(lcfs_r, lcfs_z)

    mag_r = float(time_slice["global_quantities.magnetic_axis.r"])
    mag_z = float(time_slice["global_quantities.magnetic_axis.z"])
    mag_axis_uv_all, mag_axis_valid = project_points(
        toroidal_ring(mag_r, mag_z, theta_rad),
        projection.rvec, projection.tvec, projection.camera_matrix, projection.dist_coeffs,
    )
    magnetic_axis_uv = mag_axis_uv_all[mag_axis_valid]

    flux_surfaces_uv: dict[float, np.ndarray] = {}
    if flux_surface_levels:
        R_grid = np.asarray(time_slice["profiles_2d.0.grid.dim1"], dtype=float)
        Z_grid = np.asarray(time_slice["profiles_2d.0.grid.dim2"], dtype=float)
        psi_grid = _read_psi_grid(time_slice, R_grid, Z_grid)
        psi_axis = float(time_slice["global_quantities.psi_axis"])
        psi_boundary = float(time_slice["global_quantities.psi_boundary"])
        contours = extract_flux_surface_contours(
            psi_grid, R_grid, Z_grid, psi_axis, psi_boundary, flux_surface_levels
        )
        for level, segments in contours.items():
            projected_segments = [_project_rz(r_pts, z_pts) for r_pts, z_pts in segments]
            projected_segments = [seg for seg in projected_segments if seg.size > 0]
            flux_surfaces_uv[level] = (
                np.concatenate(projected_segments, axis=0)
                if projected_segments
                else np.empty((0, 2))
            )

    return {
        "frame_index": resolved_frame_index,
        "frame_time": resolved_frame_time,
        "equilibrium_time_index": equilibrium_time_index,
        "equilibrium_time": equilibrium_time,
        "image_shape": image_shape,
        "wall_uv": wall_uv,
        "lcfs_uv": lcfs_uv,
        "magnetic_axis_uv": magnetic_axis_uv,
        "flux_surfaces_uv": flux_surfaces_uv,
    }


# =====================================================================

# Magnetic field-line tracing from an equilibrium time slice, and its
# projection onto FAST-camera pixel space. Read-only, like the EFIT overlay
# above: computes and returns arrays, never writes back into ods.
# =====================================================================



def _read_psi_grid(time_slice: Any, R_grid: np.ndarray, Z_grid: np.ndarray) -> np.ndarray:
    """Read ``profiles_2d.0.psi``, asserting the ``(len(R), len(Z))`` orientation.

    ``vaft.data.eqdsk.to_omas`` (the only writer this pipeline uses) reliably
    stores this as ``(nw, nh) = (R.size, Z.size)`` -- see its
    ``prof2d["psi"] = PSIRZ.reshape(nw, nh)``. A shape-equality guess at
    whether to transpose is genuinely ambiguous for a square grid (EFIT's
    common 129x129/65x65 default), and silently transposing a
    correctly-oriented square array corrupts it without raising: verified
    against this exact 129x129 grid, psi_N at the magnetic axis reads
    ~0.0000 untransposed vs. 1.49 (badly wrong) if transposed. Raise instead
    of guessing.
    """
    psi_grid = np.asarray(time_slice["profiles_2d.0.psi"], dtype=float)
    expected_shape = (R_grid.size, Z_grid.size)
    if psi_grid.shape != expected_shape:
        raise ValueError(
            f"profiles_2d.0.psi has shape {psi_grid.shape}, expected {expected_shape} "
            "= (len(grid.dim1), len(grid.dim2)) per vaft.data.eqdsk.to_omas's convention."
        )
    return psi_grid


def _equilibrium_field_slice_data(time_slice: Any) -> dict[str, np.ndarray]:
    """Read psi grid + F(psi) profile data needed to build a field interpolator."""
    R_grid = np.asarray(time_slice["profiles_2d.0.grid.dim1"], dtype=float)
    Z_grid = np.asarray(time_slice["profiles_2d.0.grid.dim2"], dtype=float)
    psi_grid = _read_psi_grid(time_slice, R_grid, Z_grid)
    # The field interpolator forms B_R/B_Z from grad(psi)/R and expects
    # Wb/rad; psi_1d must stay in the same frame for F(psi).
    _psi_factor = ods_psi_to_wb_per_radian_factor(time_slice)
    return {
        "psi_grid": psi_grid * _psi_factor,
        "R_grid": R_grid,
        "Z_grid": Z_grid,
        "psi_1d": np.asarray(time_slice["profiles_1d.psi"], dtype=float) * _psi_factor,
        "f_1d": np.asarray(time_slice["profiles_1d.f"], dtype=float),
    }


def compute_field_line_trace(
    ods: Any,
    *,
    r0: float,
    z0: float,
    phi0: float = 0.0,
    time: float | None = None,
    time_index: int | None = None,
    dphi_deg: float = 1.0,
    max_length_m: float = 50.0,
    direction: str = "forward",
    use_wall_boundary: bool = True,
) -> dict[str, Any]:
    """Trace a magnetic field line from ``(r0, z0, phi0)`` using an equilibrium time slice.

    Reads the psi grid and ``F(psi) = R*B_phi`` profile from
    ``ods['equilibrium.time_slice.N']`` (nearest to ``time``, or ``time_index``
    directly, or the first slice if neither is given) and integrates
    ``dR/dphi = R*B_R/B_phi``, ``dZ/dphi = R*B_Z/B_phi`` with fixed-step RK4
    (see :func:`vaft.process.equilibrium.trace_field_line` for the full
    integration/termination contract). If ``use_wall_boundary`` and
    ``ods['wall...outline']`` is present, the trace also terminates on
    leaving the limiter polygon. Returns plain arrays; nothing is written
    back into ``ods``.
    """
    if time_index is not None and time is not None:
        raise ValueError("Specify at most one of time_index or time.")
    if time_index is not None:
        equilibrium_time_index = int(time_index)
        equilibrium_time = float(ods["equilibrium.time"][equilibrium_time_index])
        time_slice = ods[f"equilibrium.time_slice.{equilibrium_time_index}"]
    elif time is not None:
        equilibrium_time_index, equilibrium_time, time_slice = _resolve_equilibrium_time_slice(ods, time)
    else:
        equilibrium_time_index, equilibrium_time, time_slice = _resolve_equilibrium_time_slice(
            ods, float(ods["equilibrium.time"][0])
        )

    field_data = _equilibrium_field_slice_data(time_slice)
    per_radian_cocos = _per_radian_cocos(ods)
    if per_radian_cocos is None:
        # Nothing declared: take the index the slice's own signs resolve to, so
        # the orientation is not guessed.  Still None when they leave it open,
        # and the interpolator then warns that it assumes one.
        from vaft.omas.update import _per_radian_cocos as _resolved_per_radian_cocos
        from vaft.process.equilibrium import as_equilibrium

        try:
            per_radian_cocos = _resolved_per_radian_cocos(
                as_equilibrium(ods, time_index=equilibrium_time_index).convention
            )
        except Exception:  # noqa: BLE001 - identification is best effort here
            per_radian_cocos = None
    b_field = make_equilibrium_field_interpolator(
        field_data["R_grid"], field_data["Z_grid"], field_data["psi_grid"],
        field_data["psi_1d"], field_data["f_1d"], cocos=per_radian_cocos,
        # The slice data is already scaled to Wb/rad.
        psi_per_radian=True,
    )

    wall_r = wall_z = None
    if use_wall_boundary:
        try:
            wall_r = np.asarray(ods["wall.description_2d.0.limiter.unit.0.outline.r"], dtype=float)
            wall_z = np.asarray(ods["wall.description_2d.0.limiter.unit.0.outline.z"], dtype=float)
        except Exception:
            wall_r = wall_z = None

    r_bounds = (float(field_data["R_grid"].min()), float(field_data["R_grid"].max()))
    z_bounds = (float(field_data["Z_grid"].min()), float(field_data["Z_grid"].max()))

    trace = trace_field_line(
        r0, z0, phi0, b_field,
        dphi=np.deg2rad(dphi_deg),
        max_length_m=max_length_m,
        direction=direction,
        wall_r=wall_r, wall_z=wall_z,
        r_bounds=r_bounds, z_bounds=z_bounds,
    )

    return {
        "equilibrium_time_index": equilibrium_time_index,
        "equilibrium_time": equilibrium_time,
        "start_point": {"r0": float(r0), "z0": float(z0), "phi0": float(phi0)},
        "dphi_deg": float(dphi_deg),
        "max_length_m": float(max_length_m),
        "direction": direction,
        **trace,
    }


def compute_camera_visible_field_line_overlay(
    ods: Any,
    shot: int,
    *,
    r0: float,
    z0: float,
    phi0: float = 0.0,
    channel: int = 0,
    detector: int = 0,
    frame_index: int | None = None,
    frame_time: float | None = None,
    dphi_deg: float = 1.0,
    max_length_m: float = 50.0,
    direction: str = "forward",
    use_wall_boundary: bool = True,
    pose_path: str | Path | None = None,
    intrinsics_path: str | Path | None = None,
    projection: "CameraProjection | None" = None,
) -> dict[str, Any]:
    """Project a traced magnetic field line into FAST-camera pixel space for one frame.

    Combines :func:`compute_field_line_trace` (equilibrium time slice nearest
    the resolved camera frame's time) with the calibrated pinhole projection
    used by :func:`compute_camera_visible_efit_overlay`. Nothing is written
    back into ``ods``.
    """
    if projection is None:
        projection = camera_projection_for(shot, pose_path=pose_path, intrinsics_path=intrinsics_path)

    resolved_frame_index, resolved_frame_time, image_shape = _resolve_camera_frame(
        ods, channel=channel, detector=detector, frame_index=frame_index, frame_time=frame_time
    )

    trace = compute_field_line_trace(
        ods, r0=r0, z0=z0, phi0=phi0, time=resolved_frame_time,
        dphi_deg=dphi_deg, max_length_m=max_length_m, direction=direction,
        use_wall_boundary=use_wall_boundary,
    )

    world_cm = trajectory_world_points(trace["R"], trace["Z"], trace["phi"])
    pixel_uv, valid_mask = project_points(
        world_cm, projection.rvec, projection.tvec, projection.camera_matrix, projection.dist_coeffs
    )
    # Compacting with pixel_uv[valid_mask] would discard invalid samples'
    # positions in the trajectory, so a renderer drawing the remaining points
    # as one connected polyline would join two visible runs across a gap
    # (behind the camera / outside the distortion guard) with a fabricated
    # straight segment. Keep the full-length array and mark invalid samples
    # as NaN instead -- matplotlib breaks a plotted line at NaN, so the
    # discontinuity is preserved without any renderer-side changes.
    field_line_uv = pixel_uv.copy()
    field_line_uv[~valid_mask] = np.nan

    return {
        "frame_index": resolved_frame_index,
        "frame_time": resolved_frame_time,
        "equilibrium_time_index": trace["equilibrium_time_index"],
        "equilibrium_time": trace["equilibrium_time"],
        "image_shape": image_shape,
        "field_line_uv": field_line_uv,
        "field_line_valid": valid_mask,
        "trace": trace,
    }


def _point_label(rz, index: int) -> str:
    point = rz[index]
    if isinstance(point, (list, tuple)):
        return f"(r={point[0]:.3f}, z={point[1]:.3f})"
    return str(point)


def _plot_vacuum_field_quantities(time_arr, psi_out, br_out, bz_out, rz, mode):
    """Render the vacuum-field diagnostic panels through ``vaft.plot``."""
    from vaft.plot import LineSeries, Panels, Series, render_panels

    n_points = psi_out.shape[1] if psi_out.ndim == 2 else 1
    panels = []
    for values, label, unit in (
        (psi_out, "psi_out", "Wb"),
        (br_out, "B_r", "T"),
        (bz_out, "B_z", "T"),
    ):
        traces = []
        for index in range(n_points):
            column = values[:, index] if values.ndim == 2 else values
            traces.append(
                Series(x=time_arr, y=column, label=_point_label(rz, index))
            )
        panels.append(
            LineSeries(
                series=tuple(traces), x_label="Time", x_unit="s",
                y_label=label, y_unit=unit,
            )
        )
    return render_panels(
        Panels(
            models=tuple(panels),
            suptitle=f"Vacuum Field Quantities at Each Time Step (Mode: {mode})",
        ),
        figsize=(10, 8),
    )

def compute_parallel_current_from_toroidal(
    ods,
    shell_current_tor,
    rho_tor_norm,
    *,
    time_index: int = 0,
    b0: Optional[float] = None,
):
    """Convert a shell toroidal driven current using an equilibrium in *ods*.

    The ODS-facing counterpart of
    :func:`vaft.process.equilibrium.parallel_current_from_toroidal`: it pulls
    ``f``, ``gm1`` and ``gm5`` off ``equilibrium.time_slice[].profiles_1d``,
    interpolates them onto the shell centres implied by *rho_tor_norm*, and
    hands them over.

    This is the generic path, for any code that reports a toroidal driven
    current on its own radial grid. A solver that publishes its *own*
    flux-surface averages -- NUBEAM does -- should prefer those, since they
    describe the surfaces it actually integrated over; this path is then an
    independent cross-check rather than the primary source.

    Parameters
    ----------
    ods : ODS
        Must carry ``equilibrium.time_slice[time_index].profiles_1d`` with
        ``rho_tor_norm``, ``f``, ``gm1``, ``gm5``, ``volume`` and ``area``.
        Those averages are *derived* leaves: a raw g-file read does not have
        them until the flux-surface trace has run.
    shell_current_tor : array_like
        Toroidal current per shell [A], one value per interval of
        *rho_tor_norm*.
    rho_tor_norm : array_like
        Shell boundaries, ``len(shell_current_tor) + 1`` values.
    time_index : int, optional
        Equilibrium time slice.
    b0 : float, optional
        Overrides ``equilibrium.vacuum_toroidal_field.b0``.

    Returns
    -------
    ParallelCurrentResult

    Raises
    ------
    ValueError
        When the equilibrium lacks ``gm1``/``gm5``, rather than substituting a
        geometry-free approximation.
    """
    base = f"equilibrium.time_slice.{time_index}.profiles_1d"
    required = ("rho_tor_norm", "f", "gm1", "gm5", "volume", "area")
    missing = [name for name in required
               if ods.get(f"{base}.{name}", None) is None]
    if missing:
        raise ValueError(
            f"equilibrium slice {time_index} is missing {', '.join(missing)}; "
            "gm1 and gm5 are derived leaves that a flux-surface trace writes. "
            "Supply an equilibrium that carries them, or use the solver's own "
            "flux-surface averages."
        )

    rho_eq = np.asarray(ods[f"{base}.rho_tor_norm"], dtype=float)
    order = np.argsort(rho_eq)
    rho_eq = rho_eq[order]

    def _on(grid, name):
        values = np.asarray(ods[f"{base}.{name}"], dtype=float)[order]
        return np.interp(grid, rho_eq, values)

    edges = np.asarray(rho_tor_norm, dtype=float)
    dI = np.asarray(shell_current_tor, dtype=float)
    if edges.size != dI.size + 1:
        raise ValueError(
            f"rho_tor_norm has {edges.size} points; expected {dI.size + 1} "
            "boundaries for that many shells"
        )
    centres = 0.5 * (edges[:-1] + edges[1:])

    if b0 is None:
        raw = ods.get("equilibrium.vacuum_toroidal_field.b0", None)
        if raw is None:
            raise ValueError(
                "no b0: pass it, or set equilibrium.vacuum_toroidal_field.b0"
            )
        finite = np.atleast_1d(np.asarray(raw, dtype=float))
        finite = finite[np.isfinite(finite)]
        if not finite.size:
            raise ValueError("equilibrium.vacuum_toroidal_field.b0 is not finite")
        b0 = float(finite[0])

    return parallel_current_from_toroidal(
        dI,
        f=_on(centres, "f"),
        gm1=_on(centres, "gm1"),
        gm5=_on(centres, "gm5"),
        shell_volume=np.diff(_on(edges, "volume")),
        b0=b0,
        shell_area=np.diff(_on(edges, "area")),
    )



def compute_gpec_resonant_table(
    ods: Any,
    *,
    n_tor: Optional[int] = None,
    time_slice: Optional[int] = None,
) -> dict[str, Any]:
    """Per-surface resonant response of one ideal-GPEC mode, from the mapped IDS alone.

    An ideal-GPEC run mapped by :func:`vaft.machine_mapping.gpec_ideal.gpec_ideal`
    carries the total perturbed flux on a ``(psi_n, m)`` grid and, in
    ``mhd_linear.code.parameters``, the geometry of every rational surface with
    the *vacuum* resonant flux GPEC wrote there.  This returns both, surface by
    surface, so a caller can compare -- or linearly superpose -- coil sets
    without the solver's native files.

    Returns a dict with ``n_tor``, ``time_slice``, ``chi1`` and ``rows``; each
    row has ``psi_n``, ``q``, ``m_pol``, ``dq_dpsi_n``, ``area``, the total
    response ``Phi_res`` (complex, T), its ``phase`` (rad) and island width
    ``w_isl`` (psi_N), and the vacuum pair ``Phi_res_vacuum`` (complex, T) and
    ``w_isl_vacuum`` -- ``None`` where the mapping recorded no vacuum value.

    The total is *derived* from the mapped spectral field by
    :func:`vaft.process.perturbation.resonant_table`, the same derivation the
    registered ``mhd_linear_profile_resonant_flux`` plot draws (it reproduces
    GPEC's own ``w_isl`` to about a per cent on the DIII-D reference); the vacuum
    values are GPEC's own, copied by the mapper.  A run whose DCON namelist had
    ``con_flag=t`` carries no total: GPEC switches its singular-field output
    off then, the mapping writes no surface geometry, and this raises the same
    ``ValueError`` the plots do.

    ``n_tor`` / ``time_slice`` select the cell when the ODS holds several, as
    for the registered ``mhd_linear`` plots.
    """
    from vaft.plot.backend.recipes import _gpec_rational_surfaces, _gpec_resonant_table

    options: dict[str, Any] = {}
    if n_tor is not None:
        options["n_tor"] = int(n_tor)
    if time_slice is not None:
        options["time_slice"] = int(time_slice)
    table = _gpec_resonant_table(ods, **options)
    cell_slice = int(table["cell"]["time_slice"])
    _chi1, surfaces = _gpec_rational_surfaces(ods, int(table["n_tor"]), cell_slice)
    by_psi = {round(float(surface["psi_n"]), 10): surface for surface in surfaces}
    rows = []
    for row in table["rows"]:
        surface = by_psi.get(round(float(row["psi_n"]), 10), {})
        real, imag = surface.get("phi_res_v_real"), surface.get("phi_res_v_imag")
        rows.append({
            "psi_n": float(row["psi_n"]),
            "q": float(row["q"]),
            "m_pol": int(row["m_pol"]),
            "dq_dpsi_n": surface.get("dq_dpsi_n"),
            "area": surface.get("area"),
            "Phi_res": complex(row["Phi_res"]),
            "phase": float(row["phase"]),
            "w_isl": float(row["w_isl"]),
            "Phi_res_vacuum": None if real is None or imag is None else complex(float(real), float(imag)),
            "w_isl_vacuum": surface.get("w_isl_v"),
        })
    return {
        "n_tor": int(table["n_tor"]),
        "time_slice": cell_slice,
        "chi1": float(table["chi1"]),
        "rows": rows,
    }


def compute_grad_shafranov_residual(
    ods: Any,
    *,
    time_slice: int = 0,
    n_surfaces: int = 32,
    psi_norm_max: float = 0.99,
):
    """How well one stored equilibrium satisfies its own Grad-Shafranov equation.

    Reads ``profiles_2d.0`` and the ``dpressure_dpsi``/``f_df_dpsi`` profiles of
    ``time_slice`` and returns a
    :class:`~vaft.process.equilibrium.GradShafranovResidual`.

    This is a different question from the one EFIT's ``a``-file answers.  What
    VAFT elsewhere calls the "Grad-Shafranov error" is EFIT's own
    iteration-to-iteration delta, ``max|psi - psi_prev|`` over the grid -- a
    statement about convergence.  This measures whether the flux map that came
    out is consistent with the ``p'`` and ``FF'`` that went in, which a
    comfortably converged reconstruction can still fail.

    The flux convention is handled here rather than left to the caller: the
    equation takes its textbook form only for per-radian psi, so a
    DD-conformant ODS storing full weber is converted first (psi scaled by
    ``ods_psi_to_wb_per_radian_factor``, each psi-derivative by its reciprocal).
    Getting that wrong moves the two sides apart by ``(2*pi)**2``, which is why
    it is not an option.
    """
    from vaft.process.equilibrium import grad_shafranov_residual

    slice_node = ods["equilibrium.time_slice"][int(time_slice)]
    grid = slice_node["profiles_2d.0.grid"]
    r_grid = np.asarray(grid["dim1"], dtype=float).ravel()
    z_grid = np.asarray(grid["dim2"], dtype=float).ravel()
    psi_grid = _read_psi_grid(slice_node, r_grid, z_grid)

    profiles = slice_node["profiles_1d"]
    missing = [
        leaf for leaf in ("psi", "dpressure_dpsi", "f_df_dpsi") if leaf not in profiles
    ]
    if missing:
        raise ValueError(
            f"equilibrium slice {time_slice} is missing {', '.join(missing)}; the "
            "residual needs the flux map and the p' and FF' profiles that produced it"
        )

    # Everything into Wb/rad, where Delta* psi = -mu0 R^2 p' - FF' holds as written.
    factor = ods_psi_to_wb_per_radian_factor(ods, int(time_slice))
    globals_node = slice_node["global_quantities"] if "global_quantities" in slice_node else {}
    psi_axis = globals_node.get("psi_axis") if hasattr(globals_node, "get") else None
    psi_boundary = globals_node.get("psi_boundary") if hasattr(globals_node, "get") else None

    boundary = slice_node["boundary"] if "boundary" in slice_node else {}
    outline = boundary["outline"] if "outline" in boundary else {}

    return grad_shafranov_residual(
        psi_grid * factor,
        r_grid,
        z_grid,
        boundary_r=outline["r"] if "r" in outline else None,
        boundary_z=outline["z"] if "z" in outline else None,
        psi_1d=np.asarray(profiles["psi"], dtype=float) * factor,
        pprime=np.asarray(profiles["dpressure_dpsi"], dtype=float) / factor,
        ffprime=np.asarray(profiles["f_df_dpsi"], dtype=float) / factor,
        psi_axis=None if psi_axis is None else float(psi_axis) * factor,
        psi_boundary=None if psi_boundary is None else float(psi_boundary) * factor,
        n_surfaces=n_surfaces,
        psi_norm_max=psi_norm_max,
    )


def _romero_boundary_histories(
    ods: ODS, time_range: Optional[Tuple[float, float]]
) -> Dict[str, Any]:
    """Plasma current, Romero boundary flux and ``li_3`` of the selected slices.

    The slice reading shared by :func:`compute_romero_flux_balance_ods` and
    :func:`vaft.omas.resistive_zeff.romero_boundary_flux_ods`: the flux comes
    back in full webers and Romero's sign, ``L_i = mu0 R0 li_3 / 2`` with
    ``li_3`` recomputed from ``int B_p^2 dV`` on a copy of ``ods``.
    """
    import copy

    from vaft.formula.constants import MU0
    from vaft.omas.update import (
        resolve_reference_major_radius,
        update_equilibrium_global_quantities_beta_li,
    )
    from vaft.process.equilibrium import as_equilibrium

    # Read by membership: on a consistency_check=False ODS a bare subscript
    # of a missing leaf attaches an empty node that `in` and flat() then hide
    # but keys() and save() show. Slices that carry their own `time` are the
    # fallback; a slice without either is NaN and falls out of the selection.
    if "equilibrium.time" in ods:
        times = np.asarray(ods["equilibrium.time"], dtype=float).reshape(-1)
    elif "equilibrium.time_slice" in ods:
        slices = ods["equilibrium.time_slice"]
        times = np.asarray(
            [
                float(slices[i]["time"]) if "time" in slices[i] else np.nan
                for i in range(len(slices))
            ],
            dtype=float,
        )
    else:
        times = np.asarray([], dtype=float)
    selected = [
        i for i, t in enumerate(times)
        if np.isfinite(t) and (time_range is None or (time_range[0] <= t <= time_range[1]))
    ]
    if len(selected) < 3:
        raise ValueError(
            f"{len(selected)} equilibrium slices in {time_range}; the balance needs three"
        )

    # Copy only what the inductance and R0 derivations read: a whole-ODS copy
    # would touch every IDS the caller carries (the plot read declarations).
    from omas import ODS as _ODS

    work = _ODS(consistency_check=False)
    for ids in ("equilibrium", "tf", "wall"):
        if ids in ods:
            work[ids] = copy.deepcopy(ods[ids])
    for idx in selected:
        # A stored li_3 has an unrecorded normalising radius; if the updater
        # skips a slice it must show up as missing, not as that stale leaf.
        slice_gq = work["equilibrium.time_slice"][idx]
        if "global_quantities.li_3" in slice_gq:
            del slice_gq["global_quantities.li_3"]
    update_equilibrium_global_quantities_beta_li(work, time_slice=selected)
    r0 = float(resolve_reference_major_radius(work))

    ip, psi_b, li_3, signs, per_radian = [], [], [], [], []
    for idx in selected:
        ts = work["equilibrium.time_slice"][idx]
        current = float(ts["global_quantities.ip"]) if "global_quantities.ip" in ts else np.nan
        if not np.isfinite(current) or current == 0.0:
            raise ValueError(
                f"equilibrium slice {idx} (t = {times[idx]:.4f} s) has no plasma current; "
                "restrict time_range to the flux-closure window"
            )
        if "global_quantities.li_3" not in ts:
            raise ValueError(f"li_3 could not be derived for equilibrium slice {idx}")
        axis = float(ts["global_quantities.psi_axis"])
        boundary = float(ts["global_quantities.psi_boundary"])
        stored_per_radian = bool(as_equilibrium(work, time_index=idx).convention.psi_per_radian)
        ip.append(current)
        psi_b.append(boundary * (2.0 * np.pi if stored_per_radian else 1.0))
        li_3.append(float(ts["global_quantities.li_3"]))
        signs.append(np.sign((axis - boundary) * current))
        per_radian.append(stored_per_radian)

    if len(set(signs)) != 1 or signs[0] == 0.0 or len(set(per_radian)) != 1:
        raise ValueError(
            "the equilibrium slices disagree on the flux convention "
            f"(sign {sorted(set(signs))}, per-radian {sorted(set(per_radian))})"
        )
    flux_sign = float(signs[0])
    ip_arr, li_arr = np.asarray(ip), np.asarray(li_3)
    psi_b_romero = flux_sign * np.asarray(psi_b)
    return {
        "time": times[selected],
        "time_index": np.asarray(selected),
        "I_p": ip_arr,
        "psi_boundary": psi_b_romero,
        "li_3": li_arr,
        "L_i": 0.5 * MU0 * r0 * li_arr,
        "R0": r0,
        "flux_sign": flux_sign,
        "psi_per_radian": per_radian[0],
    }



def compute_romero_flux_balance_ods(
    ods: ODS,
    *,
    R_p,
    I_ni,
    time_range: Optional[Tuple[float, float]] = None,
) -> Dict[str, Any]:
    """Romero's voltage and volt-second balance over the equilibrium slices of a shot.

    Reads the plasma current and boundary flux of every ``equilibrium``
    time slice in ``time_range``, brings the flux to Romero's convention, takes
    the internal inductance from the poloidal-field energy, and hands the
    histories to :func:`vaft.process.equilibrium.romero_flux_balance`.

    Args:
        ods: OMAS data structure with an ``equilibrium`` carrying
            ``profiles_2d.0.psi`` on each slice. Not modified: the inductance is
            derived on a copy.
        R_p: Plasma resistance, one value or one per selected slice [Ohm].
        I_ni: Non-inductively driven current, one value or one per selected
            slice; ``0`` asserts a purely Ohmic discharge [A]. Required, as in
            the process function.
        time_range: ``(t_start, t_end)`` inclusive, in seconds. ``None`` takes
            every slice; a slice with zero or missing current then raises, so
            the flux-closure window must be chosen, not assumed.

    Returns:
        The process function's mapping, plus ``time_index`` (the slices used),
        ``psi_per_radian`` (the stored convention detected), ``flux_sign``
        (the factor, ``+1`` or ``-1``, that brought the stored flux to
        Romero's sign), ``R0`` (the radius ``li_3`` was normalised by),
        ``li_3``, and ``R_closing`` -- the resistance that would close the
        instantaneous balance, ``(V_B - V_I) / (I_p - I_ni)``.

    Raises:
        ValueError: Fewer than three usable slices, a slice with no current or
            no derivable ``li_3``, slices that disagree on the flux sign, or any
            rejection by the process function.

    Notes:
        ``psi_C`` is not integrated from a current density, which the packaged
        equilibria do not carry: it is ``psi_B + L_i I_p``, Romero's exact
        eqs. (35)-(36), with ``L_i = mu0 R0 li_3 / 2`` and ``li_3`` recomputed
        from ``int B_p^2 dV`` by
        :func:`vaft.omas.update.update_equilibrium_global_quantities_beta_li`
        rather than read from the stored leaf, whose normalising radius is not
        recorded. The flux sign is set per slice from
        ``(psi_axis - psi_boundary) * I_p``, which has the sign of
        ``psi_C - psi_B`` for any monotonic profile -- the data decide it, not
        an assumed COCOS.

        On the packaged samples ``R_closing`` is 2-50 micro-ohm and falls
        through each discharge, the size of a Spitzer estimate at a few tens of
        eV. Two symptoms mark slices to cut from the window: ``li_3`` running
        away (41672 reaches 2.4-12 after 0.345 s, as the reconstruction
        collapses) and a negative ``R_closing``. ``Phi_B`` and
        ``Phi_B_direct`` differ by a few percent at 1 ms sampling with gaps,
        which is the differencing and not the physics.
    """
    from vaft.process.equilibrium import romero_flux_balance

    hist = _romero_boundary_histories(ods, time_range)
    ip_arr, l_i = hist["I_p"], hist["L_i"]
    psi_b_romero = hist["psi_boundary"]
    psi_c_romero = psi_b_romero + l_i * ip_arr

    out = romero_flux_balance(
        hist["time"], ip_arr, psi_b_romero, psi_c_romero, R_p, I_ni
    )
    driven = np.broadcast_to(np.asarray(I_ni, dtype=float), ip_arr.shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        closing = (out["V_B"] - out["V_I"]) / (ip_arr - driven)
    out.update(
        time_index=hist["time_index"],
        psi_per_radian=hist["psi_per_radian"],
        flux_sign=hist["flux_sign"],
        R0=hist["R0"],
        li_3=hist["li_3"],
        R_closing=closing,
    )
    return out
