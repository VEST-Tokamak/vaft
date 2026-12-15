"""Preset-based tabular summaries and database-independent exports."""

from __future__ import annotations

from vaft.data.eqdsk import TWO_PI, ods_psi_to_wb_per_radian_factor

from dataclasses import dataclass
import hashlib
import json
import logging
import os
from pathlib import Path
import tempfile
from typing import Callable, Mapping, Sequence
import warnings

import numpy as np
import pandas as pd

import vaft

from . import _summary_provenance as _provenance
from ._summary_contract import PresetContract, TimeAxis, contract_attrs


logger = logging.getLogger(__name__)


EQUILIBRIUM_GLOBAL_COLUMNS = (
    "shot",
    "eq_index",
    "time_s",
    "ip_kA",
    "psi_axis_Wb",
    "q_axis",
    "q_95",
    "q_min",
    "beta_pol",
    # The EFIT/OMFIT convention, kept alongside the DD-normative beta_pol above
    # for continuity with the CHEASE history summaries. These are *different
    # definitions* of a quantity that shares a name, not two estimates of one:
    # they differ by the exact geometric factor R0*L_pol^2/(2V) -- 26% on the
    # packaged reference.
    "beta_pol_circumference",
    "beta_tor",
    "beta_normal",
    # The volume beta 2 mu0 <p>_V / <B^2>_V over the total field with the
    # real F(psi) (Troyon's beta, Menard's aspect-ratio-robust normalization) and
    # its normalized form; a different definition from beta_tor/beta_normal, which
    # divide by the vacuum b0 at one radius.
    "beta_volume_B2",
    "beta_normal_B2",
    "normalized_plasma_current",
    "li_3",
    "energy_mhd_J",
    "area_m2",
    "volume_m3",
    "major_radius_m",
    "minor_radius_m",
    "aspect_ratio",
    "elongation",
    "triangularity",
    "triangularity_upper",
    "triangularity_lower",
    "magnetic_axis_r_m",
    "magnetic_axis_z_m",
    "magnetic_axis_btor_T",
    "vacuum_b0_T",
    "vacuum_r0_m",
    "dia_flux_Wb",
    "virial_s1",
    "virial_s2",
    "virial_s3",
    "virial_alpha",
    "virial_b_pa_T",
    "virial_mui",
    "virial_rt_m",
    "virial_phi_dia_comp_Wb",
    "virial_volume_m3",
    "virial_beta_pd_vir",
    "virial_beta",
    "virial_li",
    "virial_beta_lao",
    "virial_li_lao",
    "virial_beta_bongard",
    "virial_li_bongard",
    # The three pairwise closures, the identity residuals evaluated on
    # the equilibrium's own volume integrals, and the conditioning that says
    # whether the RT-dependent ones mean anything. Report-only: no threshold
    # here gates anything.
    "virial_beta_pair_12",
    "virial_li_pair_12",
    "virial_beta_pair_13",
    "virial_li_pair_13",
    "virial_beta_pair_23",
    "virial_li_pair_23",
    "virial_beta_full_123",
    "virial_li_full_123",
    "virial_mui_full_123",
    "virial_beta_volume",
    "virial_li_volume",
    "virial_mui_measured",
    "virial_residual_e1",
    "virial_residual_e2",
    "virial_residual_e3",
    "virial_residual_rms",
    "virial_omitted_residual_pair_12",
    "virial_omitted_residual_pair_13",
    "virial_omitted_residual_pair_23",
    "virial_rt_denominator_ratio",
)

# These paths cover both directly exported values and inputs consumed by the
# boundary, stored-energy, diamagnetic-flux, and virial calculations.  The lazy
# ODS backend fetches only leaves actually touched below or by those helpers.
EQUILIBRIUM_GLOBAL_PATHS = (
    "equilibrium.time",
    "equilibrium.time_slice",
    "equilibrium.vacuum_toroidal_field",
    # The diamagnetic update interpolates the measured flux from magnetics, and
    # the virial mu_i columns are built on it; without it they are NaN.
    "magnetics",
    # beta_pol and li_3 divide by R_0, and the VEST database's
    # equilibrium.vacuum_toroidal_field.r0 is not trustworthy: b0*r0 disagrees
    # with tf by 1.15-2.1x on affected shots. The
    # resolver cross-checks it against tf, so tf has to be loaded or the check
    # is blind and the corrupt value is used silently.
    "tf",
)

VACUUM_REFERENCE_RADIUS_M = 0.4
ELEMENTARY_CHARGE_C = 1.602176634e-19

CORE_PROFILES_COLUMNS = (
    "shot",
    "cp_index",
    "eq_index",
    "time_s",
    "ip_kA",
    "b_t_T",
    "p_loss_MW",
    "tau_e_s",
    "tau_e_ipb89_s",
    "tau_e_h98y2_s",
    "tau_e_nstx_s",
    "tau_e_nstx2006l_s",
    "tau_e_kurskiev2022_s",
    "v_res_V",
    "p_ohm_MW",
    "p_net_MW",
    "w_mhd_kJ",
    "tau_e_net_s",
    "ne_line_1e19_m3",
    "ne_volume_1e19_m3",
    "te_mean_eV",
    "major_radius_m",
    "inverse_aspect_ratio",
    "elongation",
)

CORE_PROFILES_PATHS = (
    "equilibrium",
    "core_profiles",
    "magnetics",
    "tf",
)

#: The neoclassical product's queryable face. Deliberately small:
#: what a campaign question asks of a bootstrap-current profile is how much current
#: there is, where it sits, and over how much of the radius the solver was asked --
#: and the last of those is what stops a partial run reading as a small current.
NEOCLASSICAL_COLUMNS = (
    "shot",
    "cp_index",
    "time_s",
    "i_bootstrap_kA",
    "j_bootstrap_peak_A_m2",
    "rho_at_peak",
    "rho_solved_min",
    "rho_solved_max",
    "points_solved",
    "b0_T",
    "has_core_transport",
    # The NEO core_transport slice this bootstrap current corresponds to.
    # Flux descriptors are filled only when ``transport_match_status`` is
    # ``matched``; every other status names why there is no correspondence.
    "source",
    "transport_match_status",
    "transport_model_index",
    "transport_profile_index",
    "transport_code_version",
    "transport_rho_grid_min",
    "transport_rho_grid_max",
    "transport_ion_count",
    "q_e_points",
    "q_i_points",
    "gamma_e_points",
    "rho_q_e_min",
    "rho_q_e_max",
    "rho_q_i_min",
    "rho_q_i_max",
    "rho_gamma_e_min",
    "rho_gamma_e_max",
    "q_e_peak_abs_W_m2",
    "q_i_peak_abs_W_m2",
    "gamma_e_peak_abs_m2_s",
)

#: ``core_transport_identifier`` index of a neoclassical model (data dictionary).
NEOCLASSICAL_MODEL_INDEX = 5
#: Closed-form neoclassical entries share identifier 5 but are no NEO flux product;
#: equal to ``vaft.machine_mapping.neoclassical.CHANG_HINTON_CODE_NAME``.
_CLOSED_FORM_NEOCLASSICAL_PRODUCERS = ("vaft.process.transport_state.chang_hinton_heat_flux",)

NEOCLASSICAL_PATHS = (
    "core_profiles",
    "core_transport",
    "equilibrium",
)


# One row per canonical anomalous core_transport model and time slice. The
# model index is part of the identity: two configurations must not be averaged
# into one population simply because they predict flux at the same time.
TURBULENT_TRANSPORT_COLUMNS = (
    "shot",
    "model_index",
    "profile_index",
    "time_s",
    "source",
    "model_name",
    "code_name",
    "code_version",
    "configuration_status",
    "parameters_text_sha256",
    "rho_grid_min",
    "rho_grid_max",
    "points_on_grid",
    "ion_count",
    "q_e_points",
    "q_i_points",
    "gamma_e_points",
    "rho_q_e_min",
    "rho_q_e_max",
    "rho_q_i_min",
    "rho_q_i_max",
    "rho_gamma_e_min",
    "rho_gamma_e_max",
    "q_e_peak_abs_W_m2",
    "q_i_peak_abs_W_m2",
    "gamma_e_peak_abs_m2_s",
)

# One row per classical core_transport entry and time slice. The entry holds
# one formulation and one EFIT lineage, and each slice names its resolved state, so a
# row never mixes states, lineages or formulations. Flux columns read only
# ``energy.flux``; the model's diffusivities are reported as ``chi_*`` coefficients
# and never as fluxes, and the model evaluates no particle flux.
CLASSICAL_TRANSPORT_COLUMNS = (
    "shot",
    "model_index",
    "profile_index",
    "time_s",
    "source",
    "state_identity",
    "efit_lineage",
    "model_name",
    "code_name",
    "code_version",
    "configuration_status",
    "formulation_sha256",
    "rho_grid_min",
    "rho_grid_max",
    "points_on_grid",
    "main_ion_z",
    "q_e_points",
    "q_i_points",
    "rho_q_e_min",
    "rho_q_e_max",
    "rho_q_i_min",
    "rho_q_i_max",
    "q_e_peak_abs_W_m2",
    "q_i_peak_abs_W_m2",
    "chi_e_max_m2_s",
    "chi_i_max_m2_s",
    "particle_flux_status",
)

#: ``vaft.machine_mapping.classical`` writes these; they are repeated rather than
#: imported because ``vaft.machine_mapping`` imports ``vaft.database``.
#: ``test_classical_transport_summary.py`` pins the two together.
CLASSICAL_MODEL_INDEX = -1
CLASSICAL_MODEL_NAME = "classical"

VOLUME_AVERAGED_COLUMNS = (
    "shot",
    "cp_index",
    "eq_index",
    "time_core_s",
    "time_equilibrium_s",
    "time_diff_s",
    "ne_volume_m3",
    "te_volume_eV",
    "electron_pressure_volume_Pa",
    "equilibrium_pressure_volume_Pa",
    "electron_to_equilibrium_pressure_ratio",
)

VOLUME_AVERAGED_PATHS = ("equilibrium", "core_profiles")

EFIT_RELIABILITY_COLUMNS = (
    "shot",
    "eq_index",
    "time_s",
    "ip_kA",
    "measurement_index",
    "measurement_type",
    "identifier",
    "constraint_source",
    "measured",
    "reconstructed",
    "residual",
    "absolute_residual",
    "uncertainty",
    "normalized_residual",
    "weight",
    "chi_squared",
    "exact",
    "disabled",
    "chi_squared_reduced",
    "convergence_iterations_n",
    "convergence_deviation",
    "equilibrium_source",
    "equilibrium_lineage",
    # Which EFIT configuration produced the row: chi-square, weight and the
    # iteration counts mean different things under the routine legacy weights
    # and the statistical default of 2026-10-01 (constraint uncertainty as the
    # only continuous fit scale, binary inclusion weights), so rows of both must
    # not be read as one population.  "name@sha12", or "unrecorded".
    "efit_configuration",
)

EFIT_MAGNETIC_FAMILIES = (
    ("bpol_probe", True),
    ("flux_loop", True),
    ("pf_current", True),
    ("ip", False),
    ("diamagnetic_flux", False),
)

EFIT_KINETIC_FAMILIES = (
    ("pressure", True),
    ("pressure_rotational", True),
    ("j_tor", True),
    ("mse_polarisation_angle", True),
)

SHOT_OVERVIEW_COLUMNS = (
    "shot",
    "plasma_onset_time_s",
    "plasma_onset_source",
    "pulse_duration_s",
    # The window is the envelope of the detector's segments, so its extent is
    # not how long the plasma was there.  Reported beside the duration rather
    # than folded into it: changing what `pulse_duration_s` means would move a
    # published column under its readers.
    "pulse_duty_cycle",
    "max_ip_kA",
    "mean_b_t_T",
    "shot_class",
)


@dataclass(frozen=True)
class SummaryPreset:
    columns: tuple[str, ...]
    paths: tuple[str, ...]
    key_columns: tuple[str, ...]
    replace_groups: tuple[str, ...]
    sort_columns: tuple[str, ...]
    extractor: Callable[[object, int], list[dict]]
    #: The declared row contract (grain, identity, time axis, column meaning);
    #: see :mod:`vaft.database._summary_contract`. It changes no value.
    contract: PresetContract | None = None


def _safe_get(container, key: str, default=np.nan):
    try:
        return container[key]
    except Exception as exc:
        from .history import _fatal
        if _fatal(exc):
            raise
        return default


def _pulse_time_begin(ods) -> str | None:
    """Return the recorded acquisition time as ISO 8601 text, if usable.

    Keep its timezone offset, when present.  Shot numbers and numeric values
    are not timestamps and must never be interpreted as epoch offsets.
    """
    value = _safe_get(ods, "dataset_description.pulse_time_begin", None)
    if value is None or isinstance(value, (bool, int, float, np.number)):
        return None
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    try:
        parsed = pd.Timestamp(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return None if pd.isna(parsed) else parsed.isoformat()


def _as_float(value) -> float:
    try:
        array = np.asarray(value, dtype=float)
        if array.size == 0:
            return np.nan
        return float(array.reshape(-1)[0])
    except Exception:
        return np.nan


def _extract_time(eq_slice, eq_times, index: int) -> float:
    if "time" in eq_slice:
        return _as_float(eq_slice["time"])
    if eq_times is not None and index < len(eq_times):
        return _as_float(eq_times[index])
    return float(index)


def _extract_q_min(eq_slice) -> float:
    # q_min is a structure in the DD; its value is the q of smallest magnitude,
    # kept with its sign, in q_min.value.
    return _as_float(_safe_get(eq_slice, "global_quantities.q_min.value", np.nan))


def _virial_values(outputs: dict, index: int) -> dict[str, float]:
    values = outputs.get(index, {})

    def get(*names):
        value = next((values[name] for name in names if name in values), np.nan)
        return _as_float(value)

    return {
        "virial_s1": get("s_1"),
        "virial_s2": get("s_2"),
        "virial_s3": get("s_3"),
        "virial_alpha": get("alpha"),
        "virial_b_pa_T": get("B_pa"),
        "virial_mui": get("mui", "mui_hat"),
        "virial_rt_m": get("rt"),
        "virial_phi_dia_comp_Wb": get("phi_dia_comp"),
        "virial_volume_m3": get("V_p"),
        "virial_beta_pd_vir": get("beta_pd_vir"),
        "virial_beta_lao": get("beta_p_vir_lao", "beta_p_vir"),
        "virial_li_lao": get("li_vir_lao", "li_vir"),
        "virial_beta_bongard": get("beta_p_vir_bongard"),
        "virial_li_bongard": get("li_vir_bongard"),
        **_virial_structured_values(values),
    }


def _virial_structured_values(values: dict) -> dict[str, float]:
    """Flatten the virial closure structure into the sheet's flat columns.

    The wrapper returns nested blocks; a spreadsheet row is flat. Missing
    blocks yield NaN rather than a KeyError, so a row computed by an older
    wrapper still populates the columns it can.
    """

    def block(name: str, key: str) -> float:
        entry = values.get(name)
        if not isinstance(entry, dict):
            return np.nan
        return _as_float(entry.get(key, np.nan))

    conditioning = values.get("conditioning")
    rt_ratio = np.nan
    if isinstance(conditioning, dict):
        rt_ratio = _as_float(conditioning.get("rt_denominator_ratio", np.nan))
    return {
        "virial_beta_pair_12": block("pair_12", "beta_p"),
        "virial_li_pair_12": block("pair_12", "li"),
        "virial_beta_pair_13": block("pair_13", "beta_p"),
        "virial_li_pair_13": block("pair_13", "li"),
        "virial_beta_pair_23": block("pair_23", "beta_p"),
        "virial_li_pair_23": block("pair_23", "li"),
        "virial_beta_full_123": block("full_123", "beta_p"),
        "virial_li_full_123": block("full_123", "li"),
        "virial_mui_full_123": block("full_123", "mu_i"),
        "virial_beta_volume": block("volume", "beta_p"),
        "virial_li_volume": block("volume", "li"),
        "virial_mui_measured": block("mu_i_sources", "measured"),
        "virial_residual_e1": block("identity", "e1_normalized"),
        "virial_residual_e2": block("identity", "e2_normalized"),
        "virial_residual_e3": block("identity", "e3_normalized"),
        "virial_residual_rms": block("identity", "rms"),
        "virial_omitted_residual_pair_12": block("pair_12", "residual_normalized"),
        "virial_omitted_residual_pair_13": block("pair_13", "residual_normalized"),
        "virial_omitted_residual_pair_23": block("pair_23", "residual_normalized"),
        "virial_rt_denominator_ratio": rt_ratio,
    }


def _value_at(value, index: int) -> float:
    try:
        array = np.asarray(value, dtype=float).reshape(-1)
        if not array.size:
            return np.nan
        return float(array[index] if index < array.size else array[0])
    except Exception:
        return np.nan



def _beta_pol_circumference(eq_slice, *, pressure_volume=None) -> float:
    """The EFIT/OMFIT poloidal beta, for continuity with the old summaries.

    ``2 mu0 <p>_V / (mu0 Ip / L_pol)^2`` -- not the DD's ``beta_pol``, and not an
    estimate of it. It reproduces what OMFIT reported to 0.1% where the DD form
    is 26% away, because the two normalize by different fields. The DD leaf keeps
    the DD definition; this column keeps the number the CHEASE history carried.
    """
    import numpy as np

    from vaft.compat import trapz_compat
    from vaft.formula.equilibrium import beta_poloidal_from_circumference

    try:
        length_pol = float(eq_slice["global_quantities.length_pol"])
        ip = float(eq_slice["global_quantities.ip"])
        if pressure_volume is None:
            pressure = np.asarray(eq_slice["profiles_1d.pressure"], float).reshape(-1)
            volume = np.asarray(eq_slice["profiles_1d.volume"], float).reshape(-1)
            if pressure.size != volume.size or pressure.size < 2:
                return float("nan")
            pressure_volume = float(trapz_compat(pressure, x=volume)), float(volume[-1])
    except Exception:
        return float("nan")
    pressure_integral, plasma_volume = pressure_volume
    if not np.isfinite(plasma_volume) or plasma_volume <= 0.0:
        return float("nan")
    if not np.isfinite(length_pol) or length_pol <= 0.0 or not np.isfinite(ip) or ip == 0.0:
        return float("nan")
    p_average = pressure_integral / plasma_volume
    return float(beta_poloidal_from_circumference(p_average, ip, length_pol))


def _beta_volume(ods, index: int, eq_slice, minor_radius: float, b0: float, *, pressure_volume=None) -> tuple[float, float]:
    """The volume beta and its normalized form, or NaNs where they cannot be formed.

    ``beta_B = 2 mu0 int p dV / int B^2 dV``: the pressure integral from the 1-D
    profiles, the field integral over the inside of the boundary outline with
    ``B_phi = F(psi)/R`` (not the vacuum field). Both are averaged over the
    profile volume so the ratio is the ratio of the integrals; a slice without an
    outline reports NaN, since the flux-mask fallback integrates a different volume.

    ``beta_normal_B2`` normalizes by ``b0`` at ``vacuum_toroidal_field.r0``, the
    reference ``beta_normal`` uses, so the two columns differ only in the beta.
    Menard et al. take ``B_T0`` at the plasma's geometric centre instead: on VEST,
    whose geometric centre moves inward of ``r0``, the column is not directly the
    quantity behind their 3.2.
    """
    import numpy as np

    from vaft.compat import trapz_compat
    from vaft.formula.constants import MU0
    from vaft.formula.equilibrium import beta_normal_from_beta_volume, beta_volume_from_p_B2
    from vaft.omas.process_wrapper import compute_magnetic_energy

    nan = (float("nan"), float("nan"))
    # tested with `in` first: reading a missing OMAS path creates it in the caller's ODS
    needed = ("global_quantities.ip", "boundary.outline.r", "boundary.outline.z")
    if pressure_volume is None:
        needed += ("profiles_1d.pressure", "profiles_1d.volume")
    if not all(name in eq_slice for name in needed):
        return nan
    try:
        if pressure_volume is None:
            pressure = np.asarray(eq_slice["profiles_1d.pressure"], float).reshape(-1)
            volume = np.asarray(eq_slice["profiles_1d.volume"], float).reshape(-1)
            if pressure.size != volume.size or pressure.size < 2:
                return nan
            pressure_volume = float(trapz_compat(pressure, x=volume)), float(volume[-1])
        ip = float(eq_slice["global_quantities.ip"])
        if np.count_nonzero(np.isfinite(np.asarray(eq_slice["boundary.outline.r"], float))) < 3:
            return nan
        energy = float(compute_magnetic_energy(ods, time_slice=index, toroidal_field="equilibrium"))
    except Exception as exc:  # noqa: BLE001 - a slice without the inputs reports NaN
        logger.debug("slice %s: volume beta unavailable: %s", index, exc)
        recorder = _provenance.active()
        if recorder is not None:
            recorder.note(index, ("beta_volume_B2", "beta_normal_B2"),
                          f"volume beta raised {type(exc).__name__}: {exc}")
        return nan
    pressure_integral, plasma_volume = pressure_volume
    if not (np.isfinite(plasma_volume) and plasma_volume > 0 and np.isfinite(energy) and energy > 0):
        return nan
    p_average = pressure_integral / plasma_volume
    b2_average = 2.0 * MU0 * energy / plasma_volume
    beta_volume = float(beta_volume_from_p_B2(p_average, b2_average))
    if not (np.isfinite(minor_radius) and np.isfinite(b0) and b0 != 0 and np.isfinite(ip) and ip != 0):
        return beta_volume, float("nan")
    return beta_volume, float(beta_normal_from_beta_volume(beta_volume, minor_radius, b0, ip))


def _normalize_vacuum_field(ods, shot: int) -> str | None:
    """Rebuild ``b0`` from ``profiles_1d.f``, which the database gets right.

    Returns ``None`` when ``b0`` was rebuilt, otherwise why the stored ``b0``
    was kept (the run record reports it as the fallback branch).

    The stored ``b0`` drifts by up to 101% within a shot while ``f`` at the
    boundary -- the vacuum ``R*B_phi``, since no poloidal current flows outside
    the plasma -- holds flat to under 1%. ``beta_tor`` and
    ``beta_normal`` are computed from ``b0`` per time slice and ``vacuum_b0_T``
    reports it, so all three inherit that drift.

    The producer is fixed, but only for data ingested after the fix. The shots
    already in HSDS keep their corrupt ``b0``, and re-ingesting them is not in
    scope, so the history sheet normalizes on the way past. This is a
    legacy-data repair, not the fix.

    ``r0`` comes from :func:`resolve_reference_major_radius`, so the pair ends
    up referenced to the machine's real major radius rather than the
    back-solved value the database stores.
    """
    edges: list[float] = []
    edge_signs: set[float] = set()
    slices = ods["equilibrium.time_slice"]
    for index in range(len(slices)):
        try:
            f = np.asarray(slices[index]["profiles_1d.f"], float).reshape(-1)
        except Exception:
            edges.append(np.nan)
            continue
        if f.size and np.isfinite(f[-1]):
            edges.append(abs(float(f[-1])))
            if f[-1] != 0.0:
                edge_signs.add(float(np.sign(f[-1])))
        else:
            edges.append(np.nan)
    if not any(np.isfinite(edge) and edge != 0.0 for edge in edges):
        return "no finite profiles_1d.f at the boundary"

    r0 = _as_float(vaft.omas.resolve_reference_major_radius(ods))
    if not np.isfinite(r0) or r0 <= 0.0:
        r0 = _as_float(_safe_get(ods, "equilibrium.vacuum_toroidal_field.r0"))
    if not np.isfinite(r0) or r0 <= 0.0:
        return "no usable reference radius to divide f by"

    stored = _safe_get(ods, "equilibrium.vacuum_toroidal_field.b0")
    # The magnitude comes from |f_edge| because the stored b0's magnitude is
    # what drifts; the sign is the stored b0's, so this repair changes
    # magnitudes only and the sheet's vacuum_b0_T keeps the sign it always had.
    # f and b0 transform identically under a COCOS change (both TOR in OMAS's
    # table), so they cannot "follow different COCOS": a file whose f_edge and
    # b0 disagree in sign is internally inconsistent under every COCOS. Which of
    # the two is physical is not decided here -- the disagreement is logged and
    # the stored sign kept.
    sign = 1.0
    stored_has_sign = False
    try:
        first = np.asarray(stored, float).reshape(-1)
        finite = first[np.isfinite(first)]
        stored_has_sign = bool(finite.size) and finite[0] != 0.0
        if finite.size and finite[0] < 0:
            sign = -1.0
    except Exception:
        pass

    # DEBUG, not INFO: a summary run covers thousands of shots, and a legacy
    # database with one systematic sign split would otherwise log every one.
    if stored_has_sign and edge_signs and edge_signs != {sign}:
        logger.debug(
            "Shot %s: stored vacuum_toroidal_field.b0 has sign %+d but profiles_1d.f "
            "at the boundary has sign(s) %s; f and b0 share a COCOS transformation, "
            "so the pair is inconsistent. Keeping the stored b0 sign (#692).",
            shot,
            int(sign),
            sorted(int(value) for value in edge_signs),
        )

    corrected = np.array(
        [sign * edge / r0 if np.isfinite(edge) and edge != 0.0 else np.nan for edge in edges],
        dtype=float,
    )
    previous = np.full(corrected.size, np.nan)
    try:
        raw = np.asarray(stored, float).reshape(-1)
        previous[: min(raw.size, corrected.size)] = raw[: corrected.size]
    except Exception:
        pass

    ods["equilibrium.vacuum_toroidal_field.r0"] = float(r0)
    ods["equilibrium.vacuum_toroidal_field.b0"] = corrected

    both = np.isfinite(previous) & np.isfinite(corrected) & (corrected != 0.0)
    if both.any():
        worst = float(np.max(np.abs(previous[both] / corrected[both] - 1.0)))
        if worst > 0.01:
            logger.info(
                "Shot %s: rebuilt vacuum_toroidal_field.b0 from profiles_1d.f "
                "(worst slice moved %.0f%%, r0 = %.4f m); see issue #325.",
                shot,
                100.0 * worst,
                r0,
            )
    return None


def extract_equilibrium_global(ods, shot: int) -> list[dict]:
    """Extract the legacy equilibrium-global history schema from one lazy ODS."""
    from vaft.formula.equilibrium import normalized_plasma_current
    from ._equilibrium_scalars import stored_equilibrium_scalars

    if "equilibrium.time_slice" not in ods or not len(ods["equilibrium.time_slice"]):
        return []
    slices = ods["equilibrium.time_slice"]
    eq_times = np.asarray(ods["equilibrium.time"], dtype=float) if "equilibrium.time" in ods else None
    times = [_extract_time(slices[index], eq_times, index) for index in range(len(slices))]
    stored_scalars = stored_equilibrium_scalars(ods, times)

    # Only when summary(..., provenance=True) asked for it; None otherwise, and
    # then nothing below differs from a run without the record.
    recorder = _provenance.active()
    if recorder is not None:
        from vaft.omas.update import reference_major_radius_source

        # before the repair below writes the resolved r0 back into the ODS
        recorder.facts["r0_value"], recorder.facts["r0_source"] = reference_major_radius_source(ods, log=False)
        stored_r0 = "equilibrium.vacuum_toroidal_field.r0"
        # tested first: item access would create the leaf in the ODS
        recorder.facts["r0_stored"] = _as_float(ods[stored_r0]) if stored_r0 in ods else np.nan
        _provenance.snapshot_equilibrium(recorder, ods, "stored")

    # Before anything reads b0: the stored one drifts, profiles_1d.f does not.
    try:
        kept = _normalize_vacuum_field(ods, shot)
    except Exception as exc:
        logger.debug("Shot %s: vacuum field normalization failed: %s", shot, exc)
        kept = f"the rebuild raised {type(exc).__name__}: {exc}"
    if recorder is not None:
        recorder.facts["b0_fallback"] = kept is not None
        recorder.facts["b0_source"] = (
            "rebuilt as |profiles_1d.f| at the boundary / R0, with the stored b0's sign"
            if kept is None else f"stored equilibrium.vacuum_toroidal_field.b0 ({kept})"
        )

    # The flux-surface geometry comes first: an EFIT-sourced ODS stores no
    # profiles_1d.volume/area, and without them the volume, area and
    # stored-energy columns below are empty no matter what runs after. Its trace
    # is the expensive step and is handed to the beta updater rather than repeated
    # -- over a shot range that doubling is the whole equilibrium cost.
    required = (
        "beta_li_bundle", "volume_m3", "area_m2", "energy_mhd_J",
        "elongation", "triangularity", "triangularity_upper", "triangularity_lower",
    )
    stored_geometry = set.intersection(*(stored_scalars.get(name, set()) for name in required))
    missing_geometry = [index for index in range(len(slices)) if index not in stored_geometry]
    surfaces = _run_step(
        recorder, ods, shot, vaft.omas.update_equilibrium_profiles_1d_geometry,
        time_slice=missing_geometry if stored_geometry else None, return_surfaces=True,
    ) if missing_geometry else None

    _run_step(recorder, ods, shot, vaft.omas.update_equilibrium_boundary, time_slice=None)
    reused = {}
    for column, updater in (
        ("q_min", vaft.omas.update_equilibrium_global_quantities_q_min),
        ("volume_m3", vaft.omas.update_equilibrium_global_quantities_volume),
        ("area_m2", vaft.omas.update_equilibrium_global_quantities_area),
        ("energy_mhd_J", vaft.omas.update_equilibrium_stored_energy),
    ):
        reused[column] = stored_scalars.get(column, set())
        pending = [index for index in range(len(slices)) if index not in reused[column]]
        if pending:
            _run_step(recorder, ods, shot, updater, time_slice=pending if reused[column] else None)

    # beta_normal reads boundary.minor_radius, so this follows the boundary updater.
    reused_beta_li = stored_scalars.get("beta_li_bundle", set())
    pending_beta_li = [index for index in range(len(slices)) if index not in reused_beta_li]
    if pending_beta_li:
        _run_step(
            recorder, ods, shot, vaft.omas.update_equilibrium_global_quantities_beta_li,
            time_slice=pending_beta_li if reused_beta_li else None, surfaces=surfaces,
        )
    _run_step(recorder, ods, shot, vaft.omas.update_equilibrium_constraints_diamagnetic_flux,
              time_slice=None)
    virial_outputs = _run_step(
        recorder, ods, shot, vaft.omas.compute_virial_equilibrium_quantities_ods, time_slice=None,
    ) or {}
    b0_source = _safe_get(ods, "equilibrium.vacuum_toroidal_field.b0")
    r0_source = _as_float(_safe_get(ods, "equilibrium.vacuum_toroidal_field.r0"))
    rows: list[dict] = []
    for index in range(len(ods["equilibrium.time_slice"])):
        eq_slice = ods["equilibrium.time_slice"][index]
        major_radius = _as_float(_safe_get(eq_slice, "boundary.geometric_axis.r"))
        minor_radius = _as_float(_safe_get(eq_slice, "boundary.minor_radius"))
        aspect_ratio = (
            major_radius / minor_radius
            if np.isfinite(major_radius)
            and np.isfinite(minor_radius)
            and minor_radius != 0
            else np.nan
        )
        virial = _virial_values(virial_outputs, index)
        source_b0 = _value_at(b0_source, index)
        # r0_source is the leaf the VEST database gets wrong, and rescaling a
        # correct b0 by it lands vacuum_b0_T off by the same 1.15-2.1x that it
        # cost beta_pol and li_3. Cross-check it against tf the same way.
        reference_r0 = vaft.omas.resolve_reference_major_radius(ods)
        if not np.isfinite(reference_r0):
            reference_r0 = r0_source
        normalized_b0 = (
            source_b0 * reference_r0 / VACUUM_REFERENCE_RADIUS_M
            if np.isfinite(source_b0) and np.isfinite(reference_r0)
            else np.nan
        )
        pressure_volume = None
        if index in stored_geometry:
            # energy_mhd = (3/2) integral(p dV), under the same DD convention.
            pressure_volume = (
                float(eq_slice["global_quantities.energy_mhd"]) / 1.5,
                float(eq_slice["global_quantities.volume"]),
            )
        beta_volume, beta_normal_volume = _beta_volume(
            ods, index, eq_slice, minor_radius, source_b0, pressure_volume=pressure_volume,
        )
        ip_value = _as_float(_safe_get(eq_slice, "global_quantities.ip"))
        # on magnitudes, like beta_normal: I_N is the x axis the Troyon line runs through the origin on
        normalized_current = (
            float(normalized_plasma_current(abs(ip_value), major_radius, minor_radius, abs(source_b0)))
            if np.isfinite(ip_value) and np.isfinite(minor_radius) and minor_radius > 0
            and np.isfinite(source_b0) and source_b0 != 0
            else np.nan
        )
        row = {
            "shot": int(shot),
            "eq_index": int(index),
            "time_s": _extract_time(eq_slice, eq_times, index),
            "ip_kA": _as_float(_safe_get(eq_slice, "global_quantities.ip")) / 1e3,
            # Column is labeled Wb: convert from the storage convention
            # (Wb for DD-conformant files, Wb/rad for legacy ones written before
            # the native writer followed the DD).
            "psi_axis_Wb": _as_float(_safe_get(eq_slice, "global_quantities.psi_axis"))
            * ods_psi_to_wb_per_radian_factor(ods, index) * TWO_PI,
            "q_axis": _as_float(_safe_get(eq_slice, "global_quantities.q_axis")),
            "q_95": _as_float(_safe_get(eq_slice, "global_quantities.q_95")),
            "q_min": _extract_q_min(eq_slice),
            "beta_pol": _as_float(_safe_get(eq_slice, "global_quantities.beta_pol")),
            "beta_pol_circumference": _beta_pol_circumference(eq_slice, pressure_volume=pressure_volume),
            "beta_tor": _as_float(_safe_get(eq_slice, "global_quantities.beta_tor")),
            "beta_normal": _as_float(
                _safe_get(eq_slice, "global_quantities.beta_normal")
            ),
            "beta_volume_B2": beta_volume,
            "beta_normal_B2": beta_normal_volume,
            "normalized_plasma_current": normalized_current,
            "li_3": _as_float(_safe_get(eq_slice, "global_quantities.li_3")),
            "energy_mhd_J": _as_float(
                _safe_get(eq_slice, "global_quantities.energy_mhd")
            ),
            "area_m2": _as_float(_safe_get(eq_slice, "global_quantities.area")),
            "volume_m3": _as_float(_safe_get(eq_slice, "global_quantities.volume")),
            "major_radius_m": major_radius,
            "minor_radius_m": minor_radius,
            "aspect_ratio": float(aspect_ratio),
            "elongation": _as_float(_safe_get(eq_slice, "boundary.elongation")),
            "triangularity": _as_float(_safe_get(eq_slice, "boundary.triangularity")),
            "triangularity_upper": _as_float(
                _safe_get(eq_slice, "boundary.triangularity_upper")
            ),
            "triangularity_lower": _as_float(
                _safe_get(eq_slice, "boundary.triangularity_lower")
            ),
            "magnetic_axis_r_m": _as_float(
                _safe_get(eq_slice, "global_quantities.magnetic_axis.r")
            ),
            "magnetic_axis_z_m": _as_float(
                _safe_get(eq_slice, "global_quantities.magnetic_axis.z")
            ),
            "magnetic_axis_btor_T": _as_float(
                _safe_get(eq_slice, "global_quantities.magnetic_axis.b_field_tor")
            ),
            "vacuum_b0_T": normalized_b0,
            "vacuum_r0_m": VACUUM_REFERENCE_RADIUS_M,
            "dia_flux_Wb": _as_float(
                _safe_get(eq_slice, "constraints.diamagnetic_flux.reconstructed")
            ),
            **virial,
        }
        row["virial_beta"] = row["virial_beta_lao"]
        row["virial_li"] = row["virial_li_lao"]
        rows.append(row)
    if recorder is not None:
        recorder.facts["b0"] = b0_source
        _provenance.classify_equilibrium_rows(
            recorder, rows, [_time_source(ods["equilibrium.time_slice"][i], eq_times, i)
                             for i in range(len(rows))],
        )
        for column, indices in reused.items():
            for index in indices:
                recorder.set(index, column, "copied", reason="verified EFIT scalar projection")
        for index in reused_beta_li:
            for column in ("beta_pol", "beta_tor", "beta_normal", "li_3"):
                recorder.set(index, column, "copied", reason="verified EFIT scalar projection")
    return rows


def _run_step(recorder, ods, shot: int, updater, **kwargs):
    """One updater; a failure is logged at DEBUG and the run goes on (result ``None``).

    With a run recorder active the failure, the warnings the step logs and the
    leaves it changed are recorded too.
    """
    name = updater.__name__
    with _provenance.capture_step_warnings(recorder, name):
        try:
            result = updater(ods, **kwargs)
        except Exception as exc:
            logger.debug("Shot %s: %s failed: %s", shot, name, exc)
            if recorder is not None:
                recorder.step_errors[name] = f"{type(exc).__name__}: {exc}"
            result = None
    _provenance.snapshot_equilibrium(recorder, ods, name)
    return result


def _time_source(eq_slice, eq_times, index: int) -> str:
    """Where :func:`_extract_time` took the slice's time from."""
    if "time" in eq_slice:
        return "equilibrium.time_slice[:].time"
    if eq_times is not None and index < len(eq_times):
        return "equilibrium.time"
    return "no time stored; the slice index stands in for it"


def _producer(ods, prefix: str) -> tuple[str | None, str | None]:
    name = _stored_value(ods, f"{prefix}.code.name")
    version = _stored_value(ods, f"{prefix}.code.version")
    return (None if name is None else str(name).strip().upper(),
            None if version is None else str(version).strip())


def _neoclassical_transport(ods, time_s: float) -> dict:
    """The NEO core_transport slice that corresponds to one bootstrap slice.

    The correspondence is unambiguous only when all of these hold, and every
    failure is a named status rather than a fallback:

    - the slice time is known (``bootstrap_time_unknown``);
    - exactly one ``core_transport`` model is neoclassical, identifier 5, not
      counting a closed-form entry VAFT evaluated itself (Chang-Hinton)
      (``no_neoclassical_model`` / ``ambiguous_models``; never the first);
    - exactly one of its slices is within 1 us of that time
      (``no_slice_at_time`` / ``ambiguous_slices``; never the nearest);
    - both products name NEO as producer with the same revision when both record
      one (``producer_mismatch``). The flux producer is the model's ``code`` when
      it has one, else the IDS's.

    The ODS is one source occurrence of one shot, so source and shot hold by
    construction. The NEO mappers store no resolved-state identity in either
    IDS (only the stage manifest carries ``state_sha256``), so the state is
    matched through time and producer, which is what this contract can see.
    """
    # Unmatched rows leave every descriptor missing, counts included: a 0 count is a
    # matched slice without that channel (an adiabatic-electron run), not "no slice".
    out: dict = {column: np.nan for column in NEOCLASSICAL_COLUMNS[
        NEOCLASSICAL_COLUMNS.index("transport_rho_grid_min"):]}
    out.update(transport_model_index=np.nan, transport_profile_index=np.nan,
               transport_code_version=None)
    if not np.isfinite(time_s):
        return {**out, "transport_match_status": "bootstrap_time_unknown"}
    count = len(ods["core_transport.model"]) if "core_transport.model" in ods else 0
    models = [
        index for index in range(count)
        if _as_float(_stored_value(ods, f"core_transport.model.{index}.identifier.index"))
        == NEOCLASSICAL_MODEL_INDEX
        and _stored_value(ods, f"core_transport.model.{index}.code.name")
        not in _CLOSED_FORM_NEOCLASSICAL_PRODUCERS
    ]
    if not models:
        return {**out, "transport_match_status": "no_neoclassical_model"}
    if len(models) > 1:
        return {**out, "transport_match_status": "ambiguous_models"}
    model = models[0]
    prefix = f"core_transport.model.{model}"
    profiles_path = f"{prefix}.profiles_1d"
    slices = len(ods[profiles_path]) if profiles_path in ods else 0
    # A slice's own time, else -- in a homogeneous IDS -- its entry of the shared
    # core_transport.time, the same fallback the bootstrap side uses.
    shared = None
    if _as_float(_stored_value(ods, "core_transport.ids_properties.homogeneous_time")) == 1:
        stored = _stored_value(ods, "core_transport.time")
        if stored is not None:
            shared = np.asarray(stored, dtype=float).reshape(-1)

    def slice_time(index):
        own = _as_float(_stored_value(ods, f"{profiles_path}.{index}.time"))
        if np.isfinite(own) or shared is None or index >= shared.size:
            return own
        return float(shared[index])

    matches = [
        index for index in range(slices)
        if abs(slice_time(index) - time_s) <= _SLICE_TIME_TOLERANCE_S
    ]
    if not matches:
        return {**out, "transport_match_status": "no_slice_at_time"}
    if len(matches) > 1:
        return {**out, "transport_match_status": "ambiguous_slices"}
    bootstrap_name, bootstrap_version = _producer(ods, "core_profiles")
    flux_name, flux_version = _producer(ods, prefix)
    ids_name, ids_version = _producer(ods, "core_transport")
    if flux_name is None:
        flux_name, flux_version = ids_name, ids_version
    elif flux_version is None and flux_name == ids_name:
        flux_version = ids_version
    if (bootstrap_name != "NEO" or flux_name != "NEO"
            or (bootstrap_version and flux_version and bootstrap_version != flux_version)):
        return {**out, "transport_match_status": "producer_mismatch"}
    base = f"{profiles_path}.{matches[0]}"
    grid = _flux_profile(ods, f"{base}.grid_flux.rho_tor_norm")
    if grid is None or not np.isfinite(grid).any():
        return {**out, "transport_match_status": "no_flux_grid"}
    descriptors = _flux_descriptors(ods, base, grid)
    out.update({key: value for key, value in descriptors.items() if key in out})
    out.update(
        transport_match_status="matched",
        transport_model_index=model,
        transport_profile_index=matches[0],
        transport_code_version=flux_version,
        transport_rho_grid_min=descriptors["rho_grid_min"],
        transport_rho_grid_max=descriptors["rho_grid_max"],
        transport_ion_count=descriptors["ion_count"],
    )
    return out


def extract_neoclassical(ods, shot: int) -> list[dict]:
    """Summarize a mapped neoclassical result, one row per core_profiles slice.

    Reads the canonical product -- `core_profiles.j_bootstrap` as the NEO mapping
    wrote it -- and never a native `out.neo.*` file: the standardized product is
    the long-term query contract, and a summary that
    parsed solver output would be a second, divergent one.

    The profile is NaN outside the surfaces NEO solved. That is carried into the
    row as `points_solved` and the solved span rather than being filled or averaged
    over, so a seven-surface run and a full-profile one cannot be compared as if
    they were the same measurement.
    """
    if "core_profiles.profiles_1d" not in ods or not len(
        ods["core_profiles.profiles_1d"]
    ):
        return []

    rows: list[dict] = []
    field = _safe_get(ods, "core_profiles.vacuum_toroidal_field.b0", None)
    times = _safe_get(ods, "core_profiles.time", None)
    has_transport = bool(
        "core_transport.model" in ods and len(ods["core_transport.model"])
    )

    for cp_index in range(len(ods["core_profiles.profiles_1d"])):
        cp_slice = ods["core_profiles.profiles_1d"][cp_index]
        if "j_bootstrap" not in cp_slice or "grid.rho_tor_norm" not in cp_slice:
            continue
        current = np.asarray(_safe_get(cp_slice, "j_bootstrap"), dtype=float)
        rho = np.asarray(_safe_get(cp_slice, "grid.rho_tor_norm"), dtype=float)
        if current.size != rho.size or current.size == 0:
            continue
        solved = np.isfinite(current)
        if not solved.any():
            continue

        b0 = np.nan
        if field is not None:
            values = np.asarray(field, dtype=float).reshape(-1)
            # One stored value genuinely applies to every slice; anything shorter
            # than the slice list does not, and clamping to its last entry would
            # let slice 0's field answer for every slice.
            if values.size == 1:
                b0 = float(values[0])
            elif cp_index < values.size:
                b0 = float(values[cp_index])

        time_s = np.nan
        if times is not None:
            stamps = np.asarray(times, dtype=float).reshape(-1)
            if cp_index < stamps.size:
                time_s = float(stamps[cp_index])
        # The slice's own time, when stored, is what it was computed at; the
        # homogeneous time base is the fallback the row has always reported.
        slice_time = _as_float(_stored_value(ods, f"core_profiles.profiles_1d.{cp_index}.time"))
        match_time = slice_time if np.isfinite(slice_time) else time_s

        peak = int(np.nanargmax(np.abs(np.where(solved, current, np.nan))))
        rows.append(
            {
                "shot": int(shot),
                "cp_index": int(cp_index),
                "time_s": time_s,
                "i_bootstrap_kA": _bootstrap_current_kA(ods, cp_index, current, rho, solved),
                "j_bootstrap_peak_A_m2": float(current[peak]),
                "rho_at_peak": float(rho[peak]),
                "rho_solved_min": float(np.min(rho[solved])),
                "rho_solved_max": float(np.max(rho[solved])),
                "points_solved": int(np.count_nonzero(solved)),
                "b0_T": b0,
                "has_core_transport": has_transport,
                **_neoclassical_transport(ods, match_time),
            }
        )
    return rows


def _flux_profile(ods, path: str, size: int | None = None) -> np.ndarray | None:
    values = _stored_value(ods, path)
    if values is None:
        return None
    try:
        array = np.asarray(values, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return None
    return array if size is None or array.size == size else None


def _stored_value(ods, path: str):
    """Read only a stored leaf; OMAS may return an empty node for a missing one."""
    return _safe_get(ods, path, None) if path in ods else None


def _peak_abs(values: np.ndarray | None) -> float:
    if values is None or not np.isfinite(values).any():
        return np.nan
    return float(np.max(np.abs(values[np.isfinite(values)])))


def _rho_coverage(grid: np.ndarray, values: np.ndarray | None) -> tuple[float, float]:
    if values is None:
        return np.nan, np.nan
    covered = grid[np.isfinite(grid) & np.isfinite(values)]
    if not covered.size:
        return np.nan, np.nan
    return float(np.min(covered)), float(np.max(covered))


def _flux_descriptors(ods, base: str, grid: np.ndarray) -> dict:
    """Point counts, finite coverage and |peak| of one core_transport slice's fluxes.

    ``q_i`` sums every recorded ion species at each point only when each ion's flux
    is present; no radial gap is filled and nothing outside the finite grid counts.
    """
    size = grid.size
    valid_grid = np.isfinite(grid)

    def flux(path):
        values = _flux_profile(ods, path, size)
        return None if values is None else np.where(valid_grid, values, np.nan)

    q_e = flux(f"{base}.electrons.energy.flux")
    gamma_e = flux(f"{base}.electrons.particles.flux")
    ions_path = f"{base}.ion"
    ion_count = len(ods[ions_path]) if ions_path in ods else 0
    ion_fluxes = [flux(f"{ions_path}.{index}.energy.flux") for index in range(ion_count)]
    q_i = (
        np.sum(np.vstack(ion_fluxes), axis=0)
        if ion_count and all(values is not None for values in ion_fluxes)
        else None
    )
    finite_grid = grid[valid_grid]
    rho_q_e_min, rho_q_e_max = _rho_coverage(grid, q_e)
    rho_q_i_min, rho_q_i_max = _rho_coverage(grid, q_i)
    rho_gamma_e_min, rho_gamma_e_max = _rho_coverage(grid, gamma_e)
    return {
        "rho_grid_min": float(np.min(finite_grid)),
        "rho_grid_max": float(np.max(finite_grid)),
        "points_on_grid": int(finite_grid.size),
        "ion_count": ion_count,
        "q_e_points": 0 if q_e is None else int(np.count_nonzero(np.isfinite(q_e))),
        "q_i_points": 0 if q_i is None else int(np.count_nonzero(np.isfinite(q_i))),
        "gamma_e_points": 0 if gamma_e is None else int(np.count_nonzero(np.isfinite(gamma_e))),
        "rho_q_e_min": rho_q_e_min,
        "rho_q_e_max": rho_q_e_max,
        "rho_q_i_min": rho_q_i_min,
        "rho_q_i_max": rho_q_i_max,
        "rho_gamma_e_min": rho_gamma_e_min,
        "rho_gamma_e_max": rho_gamma_e_max,
        "q_e_peak_abs_W_m2": _peak_abs(q_e),
        "q_i_peak_abs_W_m2": _peak_abs(q_i),
        "gamma_e_peak_abs_m2_s": _peak_abs(gamma_e),
    }


def extract_turbulent_transport(ods, shot: int) -> list[dict]:
    """Summarize canonical anomalous ``core_transport`` fluxes by model and time.

    The fluxes are the SI values already mapped by the authoritative producer;
    neither solver files nor an atlas table is read here. No radial gap is
    filled, and an incomplete ion species set has no fabricated total.
    """
    if "core_transport.model" not in ods:
        return []
    rows: list[dict] = []
    for model_index in range(len(ods["core_transport.model"])):
        prefix = f"core_transport.model.{model_index}"
        if _as_float(_stored_value(ods, f"{prefix}.identifier.index")) != 6:
            continue
        profiles_path = f"{prefix}.profiles_1d"
        if profiles_path not in ods:
            continue
        parameters = _stored_value(ods, f"{prefix}.code.parameters")
        configuration = None if parameters is None else str(parameters)
        parameters_hash = (
            hashlib.sha256(configuration.encode("utf-8")).hexdigest()
            if configuration else None
        )
        for profile_index in range(len(ods[profiles_path])):
            base = f"{profiles_path}.{profile_index}"
            time_s = _as_float(_stored_value(ods, f"{base}.time"))
            grid = _flux_profile(ods, f"{base}.grid_flux.rho_tor_norm")
            if not np.isfinite(time_s) or grid is None or not np.isfinite(grid).any():
                continue
            rows.append({
                "shot": int(shot),
                "model_index": model_index,
                "profile_index": profile_index,
                "time_s": time_s,
                "model_name": _stored_value(ods, f"{prefix}.identifier.name"),
                "code_name": _stored_value(ods, f"{prefix}.code.name"),
                "code_version": _stored_value(ods, f"{prefix}.code.version"),
                # code.parameters has no standardized configuration-only
                # schema: it may also contain state identity or static notes.
                "configuration_status": "not_standardized",
                "parameters_text_sha256": parameters_hash,
                **_flux_descriptors(ods, base, grid),
            })
    return rows


def _classical_parameters(text) -> dict | None:
    """The classical entry's ``code.parameters`` envelope, or None if absent or foreign."""
    import xml.etree.ElementTree as ET

    if not text:
        return None
    try:
        root = ET.fromstring(str(text))
    except ET.ParseError:
        return None
    node = root.find("classical")
    if root.tag != "parameters" or node is None:
        return None
    slices = []
    for entry in node.findall("slice"):
        try:
            slice_time = float(entry.get("time", "nan"))
        except ValueError:
            slice_time = np.nan
        slices.append((slice_time, entry.get("state_identity") or None))
    return {
        "formulation_sha256": node.get("formulation_sha256") or None,
        "efit_lineage": node.get("efit_lineage") or None,
        "slices": slices,
    }


def extract_classical_transport(ods, shot: int) -> list[dict]:
    """Summarize classical ``core_transport`` entries by entry and time slice.

    An entry is classical when its identifier is index -1 *and* name ``classical``:
    a negative index is private, so the index alone identifies nothing. Each row
    carries the slice's resolved ``state_identity`` and the entry's EFIT lineage
    and formulation, read from ``code.parameters``. A slice whose time the envelope
    does not list has no state identity and is reported ``state_unrecorded``.

    Only ``energy.flux`` feeds the ``q_*`` columns. ``energy.d`` is the model's
    diffusivity, reported as ``chi_*``. ``particle_flux_status`` is
    ``not_evaluated`` unless a particle flux is actually stored.
    """
    if "core_transport.model" not in ods:
        return []
    rows: list[dict] = []
    for model_index in range(len(ods["core_transport.model"])):
        prefix = f"core_transport.model.{model_index}"
        if (_as_float(_stored_value(ods, f"{prefix}.identifier.index")) != CLASSICAL_MODEL_INDEX
                or _stored_value(ods, f"{prefix}.identifier.name") != CLASSICAL_MODEL_NAME):
            continue
        profiles_path = f"{prefix}.profiles_1d"
        if profiles_path not in ods:
            continue
        envelope = _classical_parameters(_stored_value(ods, f"{prefix}.code.parameters"))
        for profile_index in range(len(ods[profiles_path])):
            base = f"{profiles_path}.{profile_index}"
            time_s = _as_float(_stored_value(ods, f"{base}.time"))
            grid = _flux_profile(ods, f"{base}.grid_flux.rho_tor_norm")
            if not np.isfinite(time_s) or grid is None or not np.isfinite(grid).any():
                continue
            size = grid.size
            valid_grid = np.isfinite(grid)

            def flux(path):
                values = _flux_profile(ods, path, size)
                return None if values is None else np.where(valid_grid, values, np.nan)

            q_e = flux(f"{base}.electrons.energy.flux")
            ions_path = f"{base}.ion"
            ion_count = len(ods[ions_path]) if ions_path in ods else 0
            # One main ion is the model's whole ion content; more than one stored ion is
            # not this mapping, and summing them would invent a total.
            q_i = flux(f"{base}.ion.0.energy.flux") if ion_count == 1 else None
            d_grid = _flux_profile(ods, f"{base}.grid_d.rho_tor_norm")
            chi_e = chi_i = None
            if d_grid is not None:
                valid_d = np.isfinite(d_grid)

                def coefficient(path):
                    values = _flux_profile(ods, path, d_grid.size)
                    return None if values is None else np.where(valid_d, values, np.nan)

                chi_e = coefficient(f"{base}.electrons.energy.d")
                if ion_count == 1:
                    chi_i = coefficient(f"{base}.ion.0.energy.d")
            particle_paths = [f"{base}.electrons.particles.flux",
                              *(f"{ions_path}.{i}.particles.flux" for i in range(ion_count))]
            particle_stored = any(_flux_profile(ods, path) is not None for path in particle_paths)
            if envelope is None:
                status, identity = "unrecorded", None
            else:
                matches = [state for t, state in envelope["slices"]
                           if np.isfinite(t) and abs(t - time_s) <= _SLICE_TIME_TOLERANCE_S]
                identity = matches[0] if len(matches) == 1 else None
                status = "recorded" if identity else "state_unrecorded"
            finite_grid = grid[valid_grid]
            rho_q_e_min, rho_q_e_max = _rho_coverage(grid, q_e)
            rho_q_i_min, rho_q_i_max = _rho_coverage(grid, q_i)
            rows.append({
                "shot": int(shot),
                "model_index": model_index,
                "profile_index": profile_index,
                "time_s": time_s,
                "state_identity": identity,
                "efit_lineage": None if envelope is None else envelope["efit_lineage"],
                "model_name": _stored_value(ods, f"{prefix}.identifier.name"),
                "code_name": _stored_value(ods, f"{prefix}.code.name"),
                "code_version": _stored_value(ods, f"{prefix}.code.version"),
                "configuration_status": status,
                "formulation_sha256": None if envelope is None else envelope["formulation_sha256"],
                "rho_grid_min": float(np.min(finite_grid)),
                "rho_grid_max": float(np.max(finite_grid)),
                "points_on_grid": int(finite_grid.size),
                "main_ion_z": (_as_float(_stored_value(ods, f"{ions_path}.0.z_ion"))
                               if ion_count == 1 else np.nan),
                "q_e_points": 0 if q_e is None else int(np.count_nonzero(np.isfinite(q_e))),
                "q_i_points": 0 if q_i is None else int(np.count_nonzero(np.isfinite(q_i))),
                "rho_q_e_min": rho_q_e_min,
                "rho_q_e_max": rho_q_e_max,
                "rho_q_i_min": rho_q_i_min,
                "rho_q_i_max": rho_q_i_max,
                "q_e_peak_abs_W_m2": _peak_abs(q_e),
                "q_i_peak_abs_W_m2": _peak_abs(q_i),
                "chi_e_max_m2_s": _peak_abs(chi_e),
                "chi_i_max_m2_s": _peak_abs(chi_i),
                "particle_flux_status": "stored" if particle_stored else "not_evaluated",
            })
    return rows


def _bootstrap_current_kA(ods, cp_index: int, current, rho, solved) -> float:
    """Integrate j_bootstrap over the cross-section, in kA, where an area exists.

    The equilibrium's own `area(rho)` is the weight; without one there is no
    honest integral and the column is NaN rather than a number computed from an
    assumed geometry.
    """
    from vaft.omas.general import find_matching_time_indices

    area = None
    if "equilibrium.time_slice" in ods and len(ods["equilibrium.time_slice"]):
        # By time, never by position. This product carries one core_profiles slice
        # while a shot's equilibrium carries dozens, so `min(cp_index, last)` would
        # integrate over the cross-section of whatever instant happened to sit at
        # that index -- a factor of several when the plasma is still growing.
        try:
            _, index, _ = find_matching_time_indices(ods, time_slice=cp_index)
        except Exception:
            return float("nan")
        prefix = f"equilibrium.time_slice.{index}.profiles_1d"
        grid = _safe_get(ods, f"{prefix}.rho_tor_norm", None)
        values = _safe_get(ods, f"{prefix}.area", None)
        if grid is not None and values is not None:
            grid = np.asarray(grid, dtype=float)
            values = np.asarray(values, dtype=float)
            if grid.size == values.size and grid.size > 1:
                # anti-alias: spatial -- the equilibrium's area onto NEO's radii.
                area = np.interp(np.asarray(rho, dtype=float), grid, values)
    if area is None:
        return float("nan")
    usable = np.asarray(solved, dtype=bool)
    if int(np.count_nonzero(usable)) < 2:
        return float("nan")
    return float(
        np.trapezoid(np.asarray(current)[usable], area[usable]) / 1e3
    )


#: What the confinement columns of the ``core_profiles`` preset mean.
#: Two definitions live side by side and are never merged: the legacy modelled
#: budget keeps ``p_loss_MW`` / ``tau_e_s`` as they always were, and the
#: experimental Ohmic chain of :func:`vaft.omas.confinement.ohmic_confinement_ods`
#: fills the five columns after them.
CORE_PROFILES_DEFINITIONS = {
    "p_loss_MW": ("legacy modelled loss power: Spitzer int eta J^2 dV (Z_eff = 2, ln Lambda = 17) - dW/dt - "
                  "modelled P_rad (line + bremsstrahlung + synchrotron), W = (3/2) <p> V with p = 2 n_e T_e"),
    "tau_e_s": "legacy W_th / p_loss on that modelled budget (compute_tau_E_exp)",
    "v_res_V": ("inferred resistive loop voltage: measured inboard-midplane flux-loop voltage minus the "
                "internal-inductive voltage (Romero 2010 eq. 24); a loop off the LCFS keeps the external flux"),
    "p_ohm_MW": "P_OH = measured I_p * V_res",
    "p_net_MW": "P_net = P_OH - dW_MHD/dt; radiation not subtracted (unmeasured), as DB5 PLTH",
    "w_mhd_kJ": "W_MHD = (3/2) int p_EFIT dV of the matched equilibrium slice (reconstruction-derived)",
    "tau_e_net_s": ("W_MHD / P_net; rates over every equilibrium slice with finite positive W_MHD (3 ms "
                    "local linear fit), validated or not: the summary knows no study labels, so an "
                    "unreconstructed slice with positive W can bias its neighbours' rate (the Tier A table "
                    "of workflow/confinement_scaling uses labelled slices only); NaN with no rate, never "
                    "dW/dt = 0"),
}


def _ohmic_columns(ods, shot: int) -> dict:
    """``eq_index -> {v_res_V, p_ohm_MW, p_net_MW, w_mhd_kJ, tau_e_net_s}`` from the shared chain; {} if it cannot run."""
    try:
        from vaft.omas.confinement import ohmic_confinement_ods

        result = ohmic_confinement_ods(ods, w_source="efit_pressure", require_positive_energy=True)
    except Exception as exc:  # noqa: BLE001 - the columns stay NaN; the legacy ones are unaffected
        logger.info("Shot %s: experimental Ohmic chain unavailable (%s)", shot, exc)
        return {}
    chain = result.chain
    return {
        int(k): {"v_res_V": float(chain.v_res[j]), "p_ohm_MW": float(chain.p_ohmic[j]) / 1e6,
                 "p_net_MW": float(chain.p_net[j]) / 1e6, "w_mhd_kJ": float(chain.w[j]) / 1e3,
                 "tau_e_net_s": float(chain.tau_e_net[j])}
        for j, k in enumerate(result.eq_index)
    }


def extract_core_profiles(ods, shot: int) -> list[dict]:
    """Extract confinement and engineering parameters on core-profile slices.

    The confinement columns carry two definitions side by side, see
    :data:`CORE_PROFILES_DEFINITIONS`.
    """
    from vaft.omas import formula_wrapper
    from vaft.omas.general import find_matching_time_indices

    if "equilibrium.time_slice" not in ods or not len(ods["equilibrium.time_slice"]):
        return []
    if "core_profiles.profiles_1d" not in ods or not len(
        ods["core_profiles.profiles_1d"]
    ):
        return []
    try:
        vaft.omas.update_equilibrium_boundary(ods)
    except Exception as exc:
        logger.debug("Shot %s: boundary update failed: %s", shot, exc)

    ohmic = _ohmic_columns(ods, shot)
    nan_ohmic = dict.fromkeys(("v_res_V", "p_ohm_MW", "p_net_MW", "w_mhd_kJ", "tau_e_net_s"), float("nan"))
    rows: list[dict] = []
    for cp_index in range(len(ods["core_profiles.profiles_1d"])):
        try:
            matched_cp, eq_index, time_s = find_matching_time_indices(
                ods, time_slice=cp_index
            )
            cp_slice = ods["core_profiles.profiles_1d"][matched_cp]
            engineering = formula_wrapper.compute_tau_E_engineering_parameters(
                ods, eq_index, Z_eff=2.0, M=1.0
            )
            ne_line = float(
                engineering.get("n_e_line_avg", engineering.get("n_e", np.nan))
            )
            ne_volume = float(engineering.get("n_e_vol_avg", np.nan))
            temperature = float(
                np.nanmean(np.asarray(cp_slice["electrons.temperature"], dtype=float))
            )
            if not all(
                np.isfinite(value) and value > 0
                for value in (ne_line, ne_volume, temperature)
            ):
                raise ValueError("density and temperature must be finite and positive")
            (
                tau_ipb89,
                tau_h98y2,
                tau_nstx,
                tau_nstx2006l,
                tau_kurskiev2022,
                _h_factor,
                tau_e,
            ) = formula_wrapper.compute_confiment_time_paramters(
                ods, eq_index, Z_eff=2.0, M=1.0
            )
            rows.append(
                {
                    "shot": int(shot),
                    "cp_index": int(matched_cp),
                    "eq_index": int(eq_index),
                    "time_s": float(time_s),
                    "ip_kA": float(engineering["I_p"]) / 1e3,
                    "b_t_T": float(engineering["B_t"]),
                    "p_loss_MW": float(engineering["P_loss"]) / 1e6,
                    "tau_e_s": float(tau_e),
                    "tau_e_ipb89_s": float(tau_ipb89),
                    "tau_e_h98y2_s": float(tau_h98y2),
                    "tau_e_nstx_s": float(tau_nstx),
                    "tau_e_nstx2006l_s": float(tau_nstx2006l),
                    "tau_e_kurskiev2022_s": float(tau_kurskiev2022),
                    **ohmic.get(int(eq_index), nan_ohmic),
                    "ne_line_1e19_m3": ne_line / 1e19,
                    "ne_volume_1e19_m3": ne_volume / 1e19,
                    "te_mean_eV": temperature,
                    "major_radius_m": float(engineering["R"]),
                    "inverse_aspect_ratio": float(engineering["epsilon"]),
                    "elongation": float(engineering["kappa"]),
                }
            )
        except Exception as exc:
            logger.warning(
                "Shot %s core_profiles[%s]: extraction failed; skipping: %s",
                shot,
                cp_index,
                exc,
            )
    return rows


def _slice_times(ods, slice_path: str, time_path: str, count: int) -> np.ndarray:
    values = []
    for index in range(count):
        data_slice = ods[slice_path][index]
        if "time" in data_slice:
            values.append(float(data_slice["time"]))
        elif time_path in ods and index < len(ods[time_path]):
            values.append(float(ods[time_path][index]))
        else:
            values.append(float(index))
    return np.asarray(values, dtype=float)


def _pad_values(values, count: int) -> np.ndarray:
    result = np.full(count, np.nan, dtype=float)
    array = np.asarray(values, dtype=float).reshape(-1)
    result[: min(count, array.size)] = array[:count]
    return result


def extract_volume_averaged(ods, shot: int) -> list[dict]:
    """Extract matched core/equilibrium volume-averaged quantities."""
    if "core_profiles.profiles_1d" not in ods or not len(
        ods["core_profiles.profiles_1d"]
    ):
        return []
    if "equilibrium.time_slice" not in ods or not len(ods["equilibrium.time_slice"]):
        return []
    core_count = len(ods["core_profiles.profiles_1d"])
    equilibrium_count = len(ods["equilibrium.time_slice"])
    vaft.omas.update_core_profiles_global_quantities_volume_average(ods)
    global_quantities = ods["core_profiles"].get("global_quantities", {})
    density = _pad_values(global_quantities.get("n_e_volume_average", []), core_count)
    temperature = _pad_values(
        global_quantities.get("t_e_volume_average", []), core_count
    )
    electron_pressure = 2.0 * density * temperature * ELEMENTARY_CHARGE_C
    try:
        equilibrium_pressure = vaft.omas.compute_volume_averaged_pressure(
            ods, time_slice=None, option="equilibrium"
        )
    except Exception as exc:
        logger.warning(
            "Shot %s: equilibrium volume-averaged pressure failed: %s", shot, exc
        )
        equilibrium_pressure = np.full(equilibrium_count, np.nan)
    equilibrium_pressure = _pad_values(equilibrium_pressure, equilibrium_count)
    core_times = _slice_times(
        ods, "core_profiles.profiles_1d", "core_profiles.time", core_count
    )
    equilibrium_times = _slice_times(
        ods, "equilibrium.time_slice", "equilibrium.time", equilibrium_count
    )

    rows: list[dict] = []
    for cp_index, core_time in enumerate(core_times):
        eq_index = int(np.argmin(np.abs(equilibrium_times - core_time)))
        eq_time = float(equilibrium_times[eq_index])
        pressure_core = float(electron_pressure[cp_index])
        pressure_equilibrium = float(equilibrium_pressure[eq_index])
        ratio = (
            pressure_core / pressure_equilibrium
            if np.isfinite(pressure_core)
            and np.isfinite(pressure_equilibrium)
            and pressure_equilibrium != 0
            else np.nan
        )
        rows.append(
            {
                "shot": int(shot),
                "cp_index": int(cp_index),
                "eq_index": int(eq_index),
                "time_core_s": float(core_time),
                "time_equilibrium_s": eq_time,
                "time_diff_s": abs(eq_time - float(core_time)),
                "ne_volume_m3": float(density[cp_index]),
                "te_volume_eV": float(temperature[cp_index]),
                "electron_pressure_volume_Pa": pressure_core,
                "equilibrium_pressure_volume_Pa": pressure_equilibrium,
                "electron_to_equilibrium_pressure_ratio": ratio,
            }
        )
    return rows


def _efit_collection(ods) -> dict:
    """The EFIT collection payload, parsed out of the one string that replicates.

    ``equilibrium.code.parameters`` is a `STR_0D`, so this is where the EFIT
    stage puts the provenance that has to survive an entry.  Everything else it
    writes under that field is a local parser cache that is deliberately not
    replicated, which is why the lineage below reads the string rather than the
    cache.
    """
    raw = _safe_get(ods, "equilibrium.code.parameters", None)
    if not isinstance(raw, str):
        return {}
    try:
        return dict(json.loads(raw).get("efit_collection") or {})
    except (TypeError, ValueError, AttributeError):
        return {}  # CHEASE writes its own payload here, and XML is not ours


def _efit_configuration(ods, collection: dict) -> str:
    """``"name@sha12"`` of the EFIT configuration that built this product.

    The magnetic collection records it as ``efit_collection.efit_preset``;
    a kinetic product as ``kinetic_efit.efit_preset``.  ``"unrecorded"`` is a
    product written before configurations were recorded (on the production
    database, the routine configuration), or one whose k-files came from an
    explicit ``--config`` payload or a legacy ``--npprime/--nffprime`` basis,
    which name no preset.
    """
    record = collection.get("efit_preset")
    if not record:
        raw = _safe_get(ods, "equilibrium.code.parameters", None)
        try:
            record = (json.loads(raw).get("kinetic_efit") or {}).get("efit_preset") if isinstance(raw, str) else None
        except (TypeError, ValueError, AttributeError):
            record = None
    if not isinstance(record, dict) or not record.get("name"):
        return "unrecorded"
    from vaft.code.efit.presets import canonical_preset_name

    # A product built before a preset was renamed records the old name for
    # the same configuration (same sha): label both by the current name.
    name = canonical_preset_name(str(record["name"]))
    return f"{name}@{str(record.get('scientific_sha256', ''))[:12]}"


def _slice_artifacts(collection: dict, eq_time) -> dict:
    """The artifact hashes of the slice at ``eq_time``, from the payload.

    A slice status carries the time it was reconstructed at and the paths of
    the files that run produced; ``artifact_hashes`` is keyed by those same
    paths.  Matching on time rather than on position is what makes this safe:
    a rejected slice is in ``slice_statuses`` and not in ``equilibrium``, so
    the two are not index-aligned.
    """
    if eq_time is None or not np.isfinite(_as_float(eq_time)):
        return {}
    hashes = collection.get("artifact_hashes") or {}
    best, best_delta = None, None
    for status in collection.get("slice_statuses") or []:
        if not isinstance(status, dict):
            continue
        delta = abs(_as_float(status.get("time")) - _as_float(eq_time))
        if not np.isfinite(delta):
            continue
        if best_delta is None or delta < best_delta:
            best, best_delta = status, delta
    if best is None or best_delta > _SLICE_TIME_TOLERANCE_S:
        return {}
    outputs = (best.get("provenance") or {}).get("outputs") or {}
    found = {}
    for kind in ("gfile", "mfile"):
        path = outputs.get(kind)
        if not path:
            # The run recorded that it produced no such file -- an optional
            # m-file, a slice that never converged.  That is an answer, not a
            # gap, and saying "not replicated" would send a reader after a
            # file nobody wrote.
            found[f"{kind}_sha256"] = _NOT_PRODUCED
        elif path in hashes:
            found[f"{kind}_sha256"] = hashes[path]
    return found


#: How far a payload slice time may sit from an equilibrium slice time and
#: still be the same reconstruction.  The two come from the same run, so this
#: is a float-comparison margin, not a search window.
_SLICE_TIME_TOLERANCE_S = 1.0e-6

#: Recorded in place of a lineage field a replica cannot carry.  A field that
#: cannot be filled is named rather than dropped: an absent key reads the same
#: as an artifact nobody hashed, so a field that cannot be filled would
#: otherwise go missing from every summary unnoticed.
_UNAVAILABLE = "not replicated"

#: Recorded when the payload says that run produced no such artifact.  The
#: distinction from :data:`_UNAVAILABLE` is the whole point of this field
#: existing: one is a gap in what travelled, the other is a fact about the run.
_NOT_PRODUCED = "not produced"


def _slice_time(ods, eq_index: int):
    """The time of one equilibrium slice, or ``None`` when it is not recorded.

    :func:`_extract_time` falls back to the slice's own index, which is right
    for a column of times and wrong here: an index used as a time would match
    whatever status happens to sit near that many seconds.
    """
    eq_slice = _safe_get(ods, f"equilibrium.time_slice.{eq_index}", None)
    if eq_slice is not None:
        try:
            if "time" in eq_slice:
                return _as_float(eq_slice["time"])
        except Exception:
            pass
    if "equilibrium.time" in ods:
        times = np.asarray(ods["equilibrium.time"], dtype=float)
        if eq_index < len(times):
            return float(times[eq_index])
    return None


def _equilibrium_lineage(ods, eq_index: int, collection: dict | None = None) -> str:
    """The lineage blob for one equilibrium slice.

    ``collection`` is the parsed EFIT payload.  The caller loops over slices and
    the payload is one string per shot carrying a hash per artifact, so it is
    parsed once there and passed in; parsed here it would be a six-figure-byte
    parse per slice.
    """
    values = {}
    for name, path in (
        ("machine", "dataset_description.data_entry.machine"),
        ("pulse", "dataset_description.data_entry.pulse"),
        ("run", "dataset_description.data_entry.run"),
        ("comment", "equilibrium.ids_properties.comment"),
        ("code_name", "equilibrium.code.name"),
        ("code_version", "equilibrium.code.version"),
    ):
        value = _safe_get(ods, path, None)
        if value is not None:
            try:
                if isinstance(value, np.generic):
                    value = value.item()
                json.dumps(value)
            except (TypeError, ValueError):
                value = str(value)
            values[name] = value

    collection = _efit_collection(ods) if collection is None else collection
    revision = collection.get("mapping_source_revision")
    if revision is not None:
        values["mapping_source_revision"] = str(revision)
    artifacts = _slice_artifacts(collection, _slice_time(ods, eq_index))
    for name in ("gfile_sha256", "mfile_sha256"):
        if name in artifacts:
            values[name] = artifacts[name]
        elif collection:
            values[name] = _UNAVAILABLE
    return json.dumps(values, sort_keys=True, separators=(",", ":"))


def _constraint_indexes(constraint, is_array: bool) -> list[int]:
    if not is_array:
        return [0]
    try:
        if hasattr(constraint, "keys"):
            return sorted(
                int(index) for index in constraint.keys() if str(index).isdigit()
            )
        return list(range(len(constraint)))
    except Exception:
        return []


def _constraint_measurement(
    ods,
    equilibrium_slice,
    eq_index: int,
    family: str,
    measurement_index: int,
    is_array: bool,
):
    constraint = _safe_get(equilibrium_slice, f"constraints.{family}", None)
    if constraint is None:
        return None
    if is_array and hasattr(constraint, "location"):
        return (
            ods,
            f"equilibrium.time_slice.{eq_index}.constraints.{family}."
            f"{measurement_index}",
        )
    try:
        if not is_array:
            return (constraint, "")
        try:
            item = constraint[measurement_index]
        except (KeyError, TypeError, IndexError):
            item = constraint[str(measurement_index)]
        return (item, "")
    except Exception:
        return None


def _measurement_value(measurement, field: str, default=np.nan):
    container, base = measurement
    path = f"{base}.{field}" if base else field
    return _safe_get(container, path, default)


def _ip_chi_squared(equilibrium_slice) -> dict | None:
    """Plasma-current chi-square recomputed without the vessel term, or None."""
    from vaft.omas.efit_quality import ip_chi_squared_record

    if "constraints.ip" not in equilibrium_slice:
        return None
    values = {
        name: _as_float(_safe_get(equilibrium_slice, f"constraints.ip.{name}"))
        for name in ("measured", "reconstructed", "measured_error_upper", "chi_squared")
    }
    record = ip_chi_squared_record(
        values["measured"],
        values["reconstructed"],
        values["measured_error_upper"],
        values["chi_squared"],
    )
    return record if record["source"] != "unavailable" else None


def _extract_efit_reliability_families(
    ods,
    shot: int,
    families: Sequence[tuple[str, bool]],
) -> list[dict]:
    """Extract fitted constraints from finalized equilibrium IDS content."""
    if "equilibrium.time_slice" not in ods or not len(ods["equilibrium.time_slice"]):
        return []
    equilibrium_times = _safe_get(ods, "equilibrium.time", [])
    collection = _efit_collection(ods)
    configuration = _efit_configuration(ods, collection)
    rows: list[dict] = []
    for eq_index in range(len(ods["equilibrium.time_slice"])):
        equilibrium_slice = ods["equilibrium.time_slice"][eq_index]
        lineage = _equilibrium_lineage(ods, eq_index, collection)
        time_s = _extract_time(equilibrium_slice, equilibrium_times, eq_index)
        ip_kA = _as_float(_safe_get(equilibrium_slice, "global_quantities.ip")) / 1e3
        aggregate_chi_squared = _as_float(
            _safe_get(equilibrium_slice, "constraints.chi_squared_reduced")
        )
        # EFIT's reported Ip chi-square adds the prescribed vessel current,
        # which VEST's inner Rogowski does not link; the slice aggregate is
        # built from the same total.  Both are recomputed from the plasma-only
        # residual EFIT fitted (vaft.omas.efit_quality.IP_CHI_SQUARED_CONVENTION).
        ip_record = _ip_chi_squared(equilibrium_slice)
        if (
            ip_record is not None
            and np.isfinite(ip_record["vessel_accounting_term"])
            and ip_record["vessel_accounting_term"] != 0.0
        ):
            freedom = _as_float(
                _safe_get(equilibrium_slice, "constraints.freedom_degrees_n")
            )
            # The reported aggregate is per degree of freedom; the vessel term
            # is a raw chi-square.  Without the degree count the two cannot be
            # combined, so the aggregate is unavailable rather than the raw
            # term subtracted whole (which gave -47.8 for a 1.2 fit).
            aggregate_chi_squared = (
                aggregate_chi_squared - ip_record["vessel_accounting_term"] / freedom
                if np.isfinite(freedom) and freedom > 0
                else np.nan
            )
        convergence_iterations = _as_float(
            _safe_get(equilibrium_slice, "convergence.iterations_n")
        )
        convergence_deviation = _as_float(
            _safe_get(
                equilibrium_slice,
                "convergence.grad_shafranov_deviation_value",
            )
        )
        for label, is_array in families:
            path = f"constraints.{label}"
            if path not in equilibrium_slice:
                continue
            constraint = equilibrium_slice[path]
            for measurement_index in _constraint_indexes(constraint, is_array):
                measurement = _constraint_measurement(
                    ods,
                    equilibrium_slice,
                    eq_index,
                    label,
                    measurement_index,
                    is_array,
                )
                if measurement is None:
                    continue
                measured = _as_float(_measurement_value(measurement, "measured"))
                reconstructed = _as_float(
                    _measurement_value(measurement, "reconstructed")
                )
                if not (np.isfinite(measured) and np.isfinite(reconstructed)):
                    continue
                uncertainty = _as_float(
                    _measurement_value(measurement, "measured_error_upper")
                )
                weight = _as_float(_measurement_value(measurement, "weight"))
                chi_squared = _as_float(_measurement_value(measurement, "chi_squared"))
                if label == "ip" and ip_record is not None:
                    chi_squared = ip_record["chi_squared"]
                exact_value = _as_float(_measurement_value(measurement, "exact"))
                residual = reconstructed - measured
                normalized = (
                    residual / uncertainty
                    if np.isfinite(uncertainty) and uncertainty != 0.0
                    else np.nan
                )
                identifier = _measurement_value(measurement, "identifier", "")
                if (
                    identifier is None
                    or isinstance(identifier, float)
                    and np.isnan(identifier)
                ):
                    identifier = ""
                source = _measurement_value(measurement, "source", "")
                if source is None or isinstance(source, float) and np.isnan(source):
                    source = ""
                rows.append(
                    {
                        "shot": int(shot),
                        "eq_index": int(eq_index),
                        "time_s": float(time_s),
                        "ip_kA": float(ip_kA),
                        "measurement_index": int(measurement_index),
                        "measurement_type": label,
                        "identifier": str(identifier),
                        "constraint_source": str(source),
                        "measured": measured,
                        "reconstructed": reconstructed,
                        "residual": residual,
                        "absolute_residual": abs(residual),
                        "uncertainty": uncertainty,
                        "normalized_residual": normalized,
                        "weight": weight,
                        "chi_squared": chi_squared,
                        "exact": bool(exact_value)
                        if np.isfinite(exact_value)
                        else np.nan,
                        "disabled": bool(np.isfinite(weight) and weight == 0.0),
                        "chi_squared_reduced": aggregate_chi_squared,
                        "convergence_iterations_n": convergence_iterations,
                        "convergence_deviation": convergence_deviation,
                        "equilibrium_source": "",
                        "equilibrium_lineage": lineage,
                        "efit_configuration": configuration,
                    }
                )
    return rows


def extract_efit_magnetic_reliability(ods, shot: int) -> list[dict]:
    """Extract fitted magnetic constraints from a finalized equilibrium ODS."""
    return _extract_efit_reliability_families(
        ods,
        shot,
        EFIT_MAGNETIC_FAMILIES,
    )


def extract_efit_kinetic_reliability(ods, shot: int) -> list[dict]:
    """Extract fitted kinetic constraints from a finalized equilibrium ODS."""
    return _extract_efit_reliability_families(
        ods,
        shot,
        EFIT_KINETIC_FAMILIES,
    )


def extract_efit_reliability(ods, shot: int) -> list[dict]:
    """Deprecated alias for :func:`extract_efit_magnetic_reliability`."""
    warnings.warn(
        "extract_efit_reliability() is deprecated; use "
        "extract_efit_magnetic_reliability()",
        DeprecationWarning,
        stacklevel=2,
    )
    return extract_efit_magnetic_reliability(ods, shot)


def _plasma_timing(ods):
    """The shared plasma timing (lazy: ``vaft.database`` does not import ``vaft.omas`` at load)."""
    from vaft.omas.plasma_timing import plasma_timing

    return plasma_timing(ods)


def _ip_peak(ods, timing):
    """The plasma-current feature inside the window ``timing`` found (lazy, as above)."""
    from vaft.omas.plasma_features import ip_peak

    return ip_peak(ods, timing=timing)


def _shot_class(ods, timing):
    """The shot class decided from ``timing`` and the gas response (lazy, as above)."""
    from vaft.omas.shot_class import shot_class

    return shot_class(ods, timing=timing)


def extract_shot_overview(ods, shot: int) -> list[dict]:
    """Extract one operational overview row from canonical diagnostic signals.

    The plasma window comes from ``vaft.omas.plasma_timing`` (H-alpha by
    label, the current as fallback) and its source is a column; the peak
    current is the representative peak inside that window
    (``vaft.omas.plasma_features``) and the shot class the verdict of
    ``vaft.omas.shot_class``.  A shot with no window keeps its row -- onset,
    duration, peak current and mean field are NaN, ``plasma_onset_source``
    is ``none`` and ``shot_class`` says why -- rather than vanishing from
    the table; the analysis range is never reported as a window.  A
    ``BD failure`` row may carry a window: the light saw one while a usable
    current showed no pulse, so the optical window and its duration are
    reported and the peak current is NaN.
    """
    from .history import _fatal

    recorder = _provenance.active()

    def record(columns, status, reason="", inputs=""):
        if recorder is not None:
            for column in columns:
                recorder.set(0, column, status, step="shot_overview", reason=reason, inputs=inputs)

    timing_columns = ("plasma_onset_time_s", "plasma_onset_source", "pulse_duration_s", "pulse_duty_cycle")
    try:
        timing = _plasma_timing(ods)
        found = bool(timing.found)
        record(timing_columns, "computed" if found else "missing",
               "" if found else str(getattr(timing, "fallback_reason", "no plasma timing evidence")))
    except Exception as exc:
        if _fatal(exc):
            raise
        found = False
        timing = None
        timing_failure = f"plasma timing failed: {type(exc).__name__}: {exc}"
        record(timing_columns, "failed", f"{type(exc).__name__}: {exc}")
    onset, offset = (float(timing.onset), float(timing.offset)) if found else (float("nan"),) * 2
    max_ip = float("nan")
    try:
        if timing is None:
            raise ValueError(timing_failure)
        ip = _ip_peak(ods, timing)
        if ip.found:
            max_ip = float(ip.value)
        record(("max_ip_kA",), "computed" if ip.found else "missing",
               "" if ip.found else str(getattr(ip, "reason", "no qualified current peak")),
               json.dumps({"path": "magnetics.ip", "peak_time_s": getattr(ip, "time", None),
                           "timing_source": getattr(timing, "source", None)}))
    except Exception as exc:
        if _fatal(exc):
            raise
        record(("max_ip_kA",), "failed", f"{type(exc).__name__}: {exc}", "magnetics.ip")
    shot_class = "Unassessed"
    try:
        if timing is None:
            raise ValueError(timing_failure)
        shot_class = str(_shot_class(ods, timing).label)
        record(("shot_class",), "computed")
    except Exception as exc:
        if _fatal(exc):
            raise
        record(("shot_class",), "failed", f"{type(exc).__name__}: {exc}")
    mean_field = float("nan")
    if not found:
        record(("mean_b_t_T",), "missing", "no qualified plasma window", "tf; plasma timing")
    else:
        try:
            tf_time = np.asarray(ods["tf.time"], dtype=float)
            field = np.asarray(ods["tf.b_field_tor_vacuum_r.data"], dtype=float)
            tf_r0 = _as_float(ods["tf.r0"])
            if tf_time.ndim != 1 or field.ndim != 1 or field.size != tf_time.size or not np.isfinite(tf_r0) or tf_r0 <= 0:
                raise ValueError("invalid tf time, field, or reference radius")
            in_pulse = np.isfinite(tf_time) & (tf_time >= onset) & (tf_time <= offset) & np.isfinite(field)
            if not np.any(in_pulse):
                raise ValueError("no valid toroidal-field samples fall inside the plasma pulse")
            mean_field = float(np.mean(field[in_pulse] / tf_r0))
            record(("mean_b_t_T",), "computed", inputs="tf.b_field_tor_vacuum_r.data; tf.r0; tf.time; plasma timing")
        except Exception as exc:
            if _fatal(exc):
                raise
            record(("mean_b_t_T",), "missing" if isinstance(exc, (KeyError, FileNotFoundError)) or (isinstance(exc, OSError) and exc.args and exc.args[0] in (404, 410)) else "failed",
                   f"{type(exc).__name__}: {exc}", "tf")
    return [{
        "shot": int(shot), "plasma_onset_time_s": onset,
        "plasma_onset_source": str(timing.source) if found else "none",
        "pulse_duration_s": offset - onset,
        "pulse_duty_cycle": getattr(timing, "duty_cycle", np.nan) if found else float("nan"),
        "max_ip_kA": max_ip / 1e3, "mean_b_t_T": mean_field, "shot_class": shot_class,
    }]


def _summary_columns(columns: tuple[str, ...]) -> tuple[str, ...]:
    """Add shot-level acquisition metadata without changing extractor schemas."""
    return ("shot", "pulse_time_begin", *(column for column in columns if column != "shot"))


PRESETS = {
    "equilibrium_global": SummaryPreset(
        columns=_summary_columns(EQUILIBRIUM_GLOBAL_COLUMNS),
        paths=EQUILIBRIUM_GLOBAL_PATHS,
        key_columns=("shot", "eq_index", "time_s"),
        replace_groups=("shot",),
        sort_columns=("shot", "time_s", "eq_index"),
        extractor=extract_equilibrium_global,
    ),
    "core_profiles": SummaryPreset(
        columns=_summary_columns(CORE_PROFILES_COLUMNS),
        paths=CORE_PROFILES_PATHS,
        key_columns=("shot", "cp_index", "time_s"),
        replace_groups=("shot",),
        sort_columns=("shot", "time_s", "cp_index"),
        extractor=extract_core_profiles,
    ),
    "volume_averaged": SummaryPreset(
        columns=_summary_columns(VOLUME_AVERAGED_COLUMNS),
        paths=VOLUME_AVERAGED_PATHS,
        key_columns=("shot", "cp_index", "time_core_s"),
        replace_groups=("shot",),
        sort_columns=("shot", "time_core_s", "cp_index"),
        extractor=extract_volume_averaged,
    ),
    "efit_magnetic_reliability": SummaryPreset(
        columns=_summary_columns(EFIT_RELIABILITY_COLUMNS),
        paths=("equilibrium",),
        key_columns=("shot", "eq_index", "measurement_type", "measurement_index"),
        replace_groups=("shot",),
        sort_columns=(
            "shot",
            "time_s",
            "eq_index",
            "measurement_type",
            "measurement_index",
        ),
        extractor=extract_efit_magnetic_reliability,
    ),
    "efit_kinetic_reliability": SummaryPreset(
        columns=_summary_columns(EFIT_RELIABILITY_COLUMNS),
        paths=("equilibrium",),
        key_columns=("shot", "eq_index", "measurement_type", "measurement_index"),
        replace_groups=("shot",),
        sort_columns=(
            "shot",
            "time_s",
            "eq_index",
            "measurement_type",
            "measurement_index",
        ),
        extractor=extract_efit_kinetic_reliability,
    ),
    "efit_reliability": SummaryPreset(
        columns=_summary_columns(EFIT_RELIABILITY_COLUMNS),
        paths=("equilibrium",),
        key_columns=("shot", "eq_index", "measurement_type", "measurement_index"),
        replace_groups=("shot",),
        sort_columns=(
            "shot",
            "time_s",
            "eq_index",
            "measurement_type",
            "measurement_index",
        ),
        extractor=extract_efit_magnetic_reliability,
    ),
    "neoclassical": SummaryPreset(
        columns=_summary_columns(NEOCLASSICAL_COLUMNS),
        paths=NEOCLASSICAL_PATHS,
        key_columns=("shot", "cp_index"),
        replace_groups=("shot",),
        sort_columns=("shot", "time_s", "cp_index"),
        extractor=extract_neoclassical,
    ),
    "turbulent_transport": SummaryPreset(
        columns=_summary_columns(TURBULENT_TRANSPORT_COLUMNS),
        paths=("core_transport",),
        key_columns=("source", "shot", "model_index", "profile_index", "time_s"),
        replace_groups=("source", "shot"),
        sort_columns=("source", "shot", "time_s", "model_index", "profile_index"),
        extractor=extract_turbulent_transport,
    ),
    "classical_transport": SummaryPreset(
        columns=_summary_columns(CLASSICAL_TRANSPORT_COLUMNS),
        paths=("core_transport",),
        key_columns=("source", "shot", "model_index", "profile_index", "time_s"),
        replace_groups=("source", "shot"),
        sort_columns=("source", "shot", "time_s", "model_index", "profile_index"),
        extractor=extract_classical_transport,
    ),
    "shot_overview": SummaryPreset(
        columns=_summary_columns(SHOT_OVERVIEW_COLUMNS),
        paths=("spectrometer_uv", "magnetics", "tf", "barometry", "dataset_description"),
        key_columns=("shot",),
        replace_groups=("shot",),
        sort_columns=("shot",),
        extractor=extract_shot_overview,
    ),
}


def _attach_contracts() -> None:
    """Give every preset its declared row contract (no value or column changes)."""
    from dataclasses import replace

    from ._summary_specs import CORE_PROFILES_SPECS, EQUILIBRIUM_GLOBAL_SPECS, SHOT_OVERVIEW_SPECS

    contracts = {
        "shot_overview": PresetContract(
            name="shot_overview", version=1, grain="shot", identity=("shot",), time=None,
            columns=SHOT_OVERVIEW_SPECS,
        ),
        "equilibrium_global": PresetContract(
            name="equilibrium_global", version=1, grain="slice", identity=("shot",),
            time=TimeAxis("time_s", "equilibrium.time"), columns=EQUILIBRIUM_GLOBAL_SPECS,
            notes=("rows carry no source or EFIT lineage column: main and public, magnetics-only and kinetic "
                   "reconstructions of one shot share a key",),
        ),
        "core_profiles": PresetContract(
            name="core_profiles", version=1, grain="slice", identity=("shot",),
            time=TimeAxis("time_s", "core_profiles.time", tolerance_s=1e-9), columns=CORE_PROFILES_SPECS,  # enforced by compute_tau_E_engineering_parameters
            notes=("each row is a core_profiles slice matched by time to the equilibrium slice eq_index",),
        ),
    }
    from ._summary_specs import PULSE_TIME_BEGIN
    from ._summary_specs_transport import (
        CLASSICAL_TRANSPORT_SPECS,
        EFIT_RELIABILITY_SPECS,
        NEOCLASSICAL_SPECS,
        TURBULENT_TRANSPORT_SPECS,
        VOLUME_AVERAGED_SPECS,
    )

    def with_pulse_time(specs):
        # the preset columns are ("shot", "pulse_time_begin", ...): see _summary_columns
        return (specs[0], PULSE_TIME_BEGIN, *specs[1:])

    contracts["volume_averaged"] = PresetContract(
        name="volume_averaged", version=1, grain="slice", identity=("shot",),
        time=TimeAxis("time_core_s", "core_profiles.time"), columns=with_pulse_time(VOLUME_AVERAGED_SPECS),
        notes=("eq_index is the nearest equilibrium slice in time, with no tolerance; time_diff_s says how far",),
    )
    for name in ("efit_magnetic_reliability", "efit_kinetic_reliability", "efit_reliability"):
        contracts[name] = PresetContract(
            name=name, version=1, grain="measurement", identity=("shot", "measurement_type", "measurement_index"),
            time=TimeAxis("time_s", "equilibrium.time"), columns=with_pulse_time(EFIT_RELIABILITY_SPECS),
            notes=("the unit of measured, reconstructed, residual and uncertainty is that of measurement_type",),
        )
    contracts["neoclassical"] = PresetContract(
        name="neoclassical", version=1, grain="model_output", identity=("shot",),
        time=TimeAxis("time_s", "core_profiles.time"), columns=with_pulse_time(NEOCLASSICAL_SPECS),
        notes=("the export key (shot, cp_index) has no time column",),
    )
    for name, specs in (("turbulent_transport", TURBULENT_TRANSPORT_SPECS),
                        ("classical_transport", CLASSICAL_TRANSPORT_SPECS)):
        contracts[name] = PresetContract(
            name=name, version=1, grain="model_output",
            identity=("source", "shot", "model_index", "profile_index"),
            time=TimeAxis("time_s", "core_transport.model[:].profiles_1d[:].time"),
            columns=with_pulse_time(specs),
        )
    for name, contract in contracts.items():
        PRESETS[name] = replace(PRESETS[name], contract=contract)


_attach_contracts()


def get_summary_preset(name: str) -> SummaryPreset:
    if name == "efit_reliability":
        warnings.warn(
            "summary preset 'efit_reliability' is deprecated; use "
            "'efit_magnetic_reliability'",
            DeprecationWarning,
            stacklevel=2,
        )
    try:
        return PRESETS[name]
    except KeyError as exc:
        available = ", ".join(sorted(PRESETS))
        raise ValueError(
            f"unknown summary preset {name!r}; available presets: {available}"
        ) from exc


def summary_contract(preset: str | None = None) -> pd.DataFrame:
    """The declared row contract of one preset, or an overview of all of them.

    With ``preset``, one row per column: ``column``, ``unit`` (``"-"``
    dimensionless, ``""`` not a physical quantity), ``quantity`` (the
    :mod:`vaft.formula.boundaries` identity, when the column is exactly it),
    ``definition``, ``formula`` and ``ids_path``. Without it, one row per
    preset: grain, identity, time column and its IDS time base, the number of
    columns and of columns that declare a quantity, and notes. The deprecated
    ``efit_reliability`` alias is left out of the overview.
    """
    from ._summary_contract import contract_table

    if preset is not None:
        return contract_table(get_summary_preset(preset).contract)
    rows = []
    for name, definition in PRESETS.items():
        if name == "efit_reliability":
            continue
        contract = definition.contract
        rows.append({
            "preset": name,
            "version": contract.version,
            "grain": contract.grain,
            "identity": ", ".join(contract.identity),
            "time": contract.time.column if contract.time else "",
            "time_reference": contract.time.reference if contract.time else "",
            "columns": len(contract.columns),
            "with_quantity": sum(spec.quantity is not None for spec in contract.columns),
            "notes": "; ".join(contract.notes),
        })
    return pd.DataFrame(rows)


#: Exception families raised by the transport under the HSDS client (requests,
#: urllib3, the socket layer) and the builtins they derive from.  h5pyd folds
#: every failure into a bare ``IOError`` whose *message* says what happened, so
#: the type alone cannot tell "server unreachable" from "domain not found"; the
#: chained cause/context the ``except`` block left behind can.
_TRANSPORT_MODULES = frozenset({"requests", "urllib3", "socket", "ssl", "http"})


def _is_connection_error(exc: BaseException) -> bool:
    """Whether ``exc`` or anything it was raised from says the source is unreachable.

    A connection error is a property of the *source*, not of one shot: the next
    shot will fail the same way after the same retry budget, so :func:`summary`
    must stop at the first one instead of paying it for every shot in the range.
    A data error (a missing IDS, a shot that does not exist, an extractor that
    finds no plasma) stays a per-shot condition and is skipped as before.
    """
    seen: set[int] = set()
    node: BaseException | None = exc
    while node is not None and id(node) not in seen:
        seen.add(id(node))
        if isinstance(node, (ConnectionError, TimeoutError)):
            return True
        if (type(node).__module__ or "").split(".")[0] in _TRANSPORT_MODULES:
            return True
        node = node.__cause__ or node.__context__
    return False


def summary(
    shot_range: tuple[int, int] | None = None,
    *,
    preset: str = "equilibrium_global",
    source: str | None = None,
    directory: str | None = None,
    provenance: bool = False,
    shots: Sequence[int] | None = None,
) -> pd.DataFrame:
    """Return a canonical preset summary for a range or every available shot.

    ``provenance=True`` also records how every value was obtained (see
    :mod:`vaft.database._summary_provenance`) in ``result.attrs["provenance"]``.
    """
    definition = get_summary_preset(preset)
    from .sources import resolve

    source = resolve(source, directory=directory)
    if shots is not None:
        if shot_range is not None:
            raise ValueError("pass shots or shot_range, not both")
        if any(isinstance(s, bool) or not isinstance(s, (int, np.integer)) or s < 0 for s in shots):
            raise TypeError("shots must contain non-negative integers")
        shots = sorted(set(int(s) for s in shots))
    elif shot_range is None:
        from .utils import exist_shot

        # strict: an unreachable server must not read as "no shots" and return
        # an empty table.
        discovered = exist_shot(source=source, sort=1, strict=True) or []
        shots = sorted({int(value) for value in discovered if str(value).isdigit()})
    else:
        if (
            not isinstance(shot_range, (tuple, list))
            or len(shot_range) != 2
            or any(
                isinstance(value, bool) or not isinstance(value, (int, np.integer))
                for value in shot_range
            )
        ):
            raise TypeError("shot_range must be a pair of integer shot numbers")
        start, end = (int(value) for value in shot_range)
        if start > end:
            raise ValueError("shot_range start must be less than or equal to end")
        shots = list(range(start, end + 1))
    frames: list[pd.DataFrame] = []
    skipped: list[dict] = []
    records: list[pd.DataFrame] = []
    from . import open as open_shot

    for shot in shots:
        try:
            paths = _preset_paths(definition)
            try:
                with open_shot(shot, source=source, paths=paths) as ods, \
                        _provenance.recording(provenance) as recorder:
                    rows = definition.extractor(ods, shot)
                    pulse_time_begin = _pulse_time_begin(ods)
            except FileNotFoundError as exc:
                # Older archives can lack dataset_description altogether. Its
                # absence must not erase otherwise valid summary quantities.
                if "dataset_description" not in str(exc) or "dataset_description" not in paths:
                    raise
                remaining_paths = [path for path in paths if path != "dataset_description"]
                with open_shot(shot, source=source, paths=remaining_paths) as ods, \
                        _provenance.recording(provenance) as recorder:
                    rows = definition.extractor(ods, shot)
                pulse_time_begin = None
            frame = _shot_frame(rows, definition, preset, shot, source, pulse_time_begin)
            if frame is not None:
                # built first: a record that fails must not leave the shot both kept and skipped
                record = _shot_record(recorder, frame, definition, pulse_time_begin) if provenance else None
                frames.append(frame)
                if record is not None:
                    records.append(record)
        except Exception as exc:
            from .history import _fatal
            if _is_connection_error(exc):
                raise ConnectionError(
                    f"Shot {shot}: source {source!r} is unreachable while summarising "
                    f"preset {preset}; stopped before trying the remaining shots"
                ) from exc
            if _fatal(exc):
                raise
            _skip(skipped, shot, preset, exc)

    return _assemble(frames, definition, skipped, records if provenance else None)


def _preset_paths(definition: SummaryPreset) -> list[str]:
    """The IDS paths one preset reads (``dataset_description`` for the pulse time)."""
    paths = list(definition.paths)
    if "pulse_time_begin" in definition.columns and "dataset_description" not in paths:
        paths.append("dataset_description")
    return paths


def _shot_frame(
    rows: list[dict],
    definition: SummaryPreset,
    preset: str,
    shot: int,
    source: str,
    pulse_time_begin: str | None,
) -> pd.DataFrame | None:
    """One shot's rows with the shot-level columns every preset carries."""
    if "pulse_time_begin" in definition.columns:
        for row in rows:
            row["pulse_time_begin"] = pulse_time_begin
    if not rows:
        logger.warning("Shot %s: preset %s produced no rows; skipping", shot, preset)
        return None
    if "equilibrium_source" in definition.columns:
        for row in rows:
            row["equilibrium_source"] = source
    if "source" in definition.columns:
        for row in rows:
            row["source"] = source
    return pd.DataFrame(rows)


def _skip(skipped: list[dict], shot: int, preset: str, exc: BaseException) -> None:
    logger.warning("Shot %s: preset %s failed; skipping: %s", shot, preset, exc)
    skipped.append({"shot": int(shot), "reason": f"{type(exc).__name__}: {exc}"})


def _shot_record(recorder, frame: pd.DataFrame, definition: SummaryPreset,
                 pulse_time_begin) -> pd.DataFrame:
    """One shot's run-record rows, with the columns ``_shot_frame`` fills in."""
    if recorder is not None:
        for position in range(len(frame)):
            for column in ("source", "equilibrium_source"):
                if column in definition.columns:
                    recorder.set(position, column, "copied", reason="the source the shot was read from")
            if "pulse_time_begin" in definition.columns:
                if pulse_time_begin is not None:
                    recorder.set(position, "pulse_time_begin", "copied",
                                 reason="dataset_description.pulse_time_begin")
                else:
                    recorder.set(position, "pulse_time_begin", "missing",
                                 reason="no pulse_time_begin in dataset_description")
    return _provenance.shot_table(recorder, frame, definition.columns, definition.key_columns)


def _assemble(
    frames: list[pd.DataFrame],
    definition: SummaryPreset,
    skipped: list[dict],
    records: list[pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """The canonical table: preset columns in order, sorted, skipped shots in ``attrs``."""
    if not frames:
        result = pd.DataFrame(columns=definition.columns)
    else:
        result = pd.concat(frames, ignore_index=True)
        for column in definition.columns:
            if column not in result:
                result[column] = np.nan
        result = (
            result.loc[:, definition.columns]
            .sort_values(list(definition.sort_columns), kind="stable")
            .reset_index(drop=True)
        )
    if definition.contract is not None:
        result.attrs.update(contract_attrs(definition.contract))
    result.attrs["skipped"] = list(skipped)
    if records is not None:
        result.attrs["provenance"] = _provenance.run_record(
            records, definition.key_columns, definition.columns
        )
    return result


def _preset_view(ods, definition: SummaryPreset):
    """A private copy of the IDS one preset may read, and nothing else.

    The database path opens a shot with ``paths=`` and its lazy view exposes
    only those root IDS (``"magnetics" in view`` is false for a preset that did
    not ask for it), so an extractor that would use another IDS when present
    -- the diamagnetic-flux update reads ``magnetics`` -- must not see it here
    either, or the two paths would give different tables. The copy also keeps
    the caller's ODS unchanged: the extractors write derived quantities into
    the ODS they are given, and OMAS item access creates a missing path.
    """
    import copy

    from omas import ODS

    view = ODS(imas_version=getattr(ods, "imas_version", None), consistency_check=False)
    for name in dict.fromkeys(
        path.split(".", 1)[0].split("[", 1)[0] for path in _preset_paths(definition)
    ):
        if name in ods:
            view[name] = copy.deepcopy(ods[name])
    return view


def _ods_shot(ods, key) -> int:
    if key is not None:
        return int(key)
    # Test before reading: item access on a missing path would create it in
    # the caller's ODS.
    if "dataset_description.data_entry.pulse" in ods:
        try:
            return int(ods["dataset_description.data_entry.pulse"])
        except (TypeError, ValueError):
            pass
    raise ValueError(
        "an ODS without dataset_description.data_entry.pulse needs its shot: "
        "pass a {shot: ods} mapping"
    )


def summary_from_ods(
    odss,
    *,
    preset: str = "equilibrium_global",
    source: str = "local",
    provenance: bool = False,
) -> pd.DataFrame:
    """The same canonical preset table as :func:`summary`, from in-memory ODS.

    ``odss`` is a ``{shot: ods}`` mapping, or ODS objects that record their
    shot in ``dataset_description.data_entry.pulse``. Each shot goes through
    exactly what :func:`summary` does with a database shot -- the preset's
    extractor on the preset's IDS only (see :func:`_preset_view`),
    ``pulse_time_begin``, the source columns,
    then the preset's column order and sort -- so the two paths give the same
    table for the same data. ``source`` fills the ``source`` and
    ``equilibrium_source`` columns where the preset has them.

    A shot whose extractor fails is skipped with a warning, as on the database
    path; ``result.attrs["skipped"]`` lists ``{"shot", "reason"}`` for each.
    The caller's ODS objects are not modified. A shot that cannot be
    determined, or appears twice, raises ``ValueError`` before any extractor
    runs; ``source=None`` means ``"local"``. ``provenance=True`` adds the run
    record, as on :func:`summary`.
    """
    definition = get_summary_preset(preset)
    source = "local" if source is None else source
    if isinstance(odss, Mapping):
        items = [(_ods_shot(ods, shot), ods) for shot, ods in odss.items()]
    else:
        items = [(_ods_shot(ods, None), ods) for ods in odss]
    shots = [shot for shot, _ in items]
    repeated = sorted({shot for shot in shots if shots.count(shot) > 1})
    if repeated:
        raise ValueError(f"shot(s) given more than once: {repeated}")
    frames: list[pd.DataFrame] = []
    skipped: list[dict] = []
    records: list[pd.DataFrame] = []
    for shot, ods in items:
        try:
            view = _preset_view(ods, definition)
            with _provenance.recording(provenance) as recorder:
                rows = definition.extractor(view, shot)
            pulse_time_begin = _pulse_time_begin(view)
            frame = _shot_frame(rows, definition, preset, shot, source, pulse_time_begin)
            if frame is not None:
                # built first: a record that fails must not leave the shot both kept and skipped
                record = _shot_record(recorder, frame, definition, pulse_time_begin) if provenance else None
                frames.append(frame)
                if record is not None:
                    records.append(record)
        except Exception as exc:
            _skip(skipped, shot, preset, exc)
    return _assemble(frames, definition, skipped, records if provenance else None)


def _columns(values: Sequence[str] | None, label: str) -> tuple[str, ...]:
    if values is None:
        return ()
    if isinstance(values, str):
        values = (values,)
    result = tuple(values)
    if not result or any(not isinstance(value, str) or not value for value in result):
        raise ValueError(f"{label} must contain non-empty column names")
    return tuple(dict.fromkeys(result))


def _read_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_excel(path)


def _write_table(df: pd.DataFrame, path: Path) -> None:
    if path.suffix.lower() == ".csv":
        df.to_csv(path, index=False)
    else:
        df.to_excel(path, index=False)
        from openpyxl import load_workbook
        from openpyxl.styles import Font, PatternFill

        workbook = load_workbook(path)
        sheet = workbook.active
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
        for cell in sheet[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="17365D")
        for column_index, column in enumerate(df.columns, start=1):
            if pd.api.types.is_numeric_dtype(df[column]):
                is_integer = pd.api.types.is_integer_dtype(df[column])
                number_format = "0" if is_integer else "0.000"
                for row_index in range(2, sheet.max_row + 1):
                    sheet.cell(
                        row=row_index, column=column_index
                    ).number_format = number_format
            header_width = len(str(column)) + 2
            sheet.column_dimensions[
                sheet.cell(1, column_index).column_letter
            ].width = min(max(header_width, 12), 24)
        workbook.save(path)


def export_summary(
    df: pd.DataFrame,
    path: str | os.PathLike,
    *,
    mode: str = "replace",
    key_columns: Sequence[str] | None = None,
    replace_groups: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Serialize a DataFrame to CSV/XLSX, optionally merging an existing table."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    destination = Path(path)
    if destination.suffix.lower() not in {".csv", ".xlsx"}:
        raise ValueError("export path must end in .csv or .xlsx")
    if mode not in {"replace", "upsert"}:
        raise ValueError("mode must be 'replace' or 'upsert'")

    incoming = df.copy()
    keys = _columns(key_columns, "key_columns")
    groups = _columns(replace_groups, "replace_groups")
    if mode == "replace":
        output = incoming
    else:
        if not keys:
            raise ValueError("key_columns are required for mode='upsert'")
        required = tuple(dict.fromkeys((*keys, *groups)))
        missing = [column for column in required if column not in incoming]
        if missing:
            raise ValueError(f"incoming DataFrame is missing merge columns: {missing}")
        if incoming.loc[:, required].isna().any().any():
            raise ValueError("upsert key and replacement-group values cannot be null")
        if destination.exists():
            existing = _read_table(destination)
            missing_existing = [column for column in required if column not in existing]
            if missing_existing:
                raise ValueError(
                    f"existing export is missing merge columns: {missing_existing}"
                )
            for column in incoming.columns:
                if column not in existing:
                    existing[column] = pd.NA
            existing = existing.loc[:, incoming.columns]
        else:
            existing = pd.DataFrame(columns=incoming.columns)

        if groups and not incoming.empty and not existing.empty:
            incoming_groups = pd.MultiIndex.from_frame(
                incoming.loc[:, groups].drop_duplicates()
            )
            existing_groups = pd.MultiIndex.from_frame(existing.loc[:, groups])
            existing = existing.loc[~existing_groups.isin(incoming_groups)]
        combined = pd.concat([existing, incoming], ignore_index=True)
        output = combined.drop_duplicates(subset=list(keys), keep="last")
        sort_columns = list(dict.fromkeys((*groups, *keys)))
        if not output.empty:
            output = output.sort_values(sort_columns, kind="stable").reset_index(
                drop=True
            )

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix=f".{destination.stem}.",
            suffix=destination.suffix,
            delete=False,
        ) as temporary:
            temporary_name = temporary.name
        _write_table(output, Path(temporary_name))
        os.replace(temporary_name, destination)
    finally:
        if temporary_name and os.path.exists(temporary_name):
            os.unlink(temporary_name)
    return output


__all__ = [
    "CORE_PROFILES_COLUMNS",
    "CORE_PROFILES_DEFINITIONS",
    "EFIT_RELIABILITY_COLUMNS",
    "EQUILIBRIUM_GLOBAL_COLUMNS",
    "SummaryPreset",
    "export_summary",
    "extract_efit_kinetic_reliability",
    "extract_efit_magnetic_reliability",
    "extract_equilibrium_global",
    "extract_core_profiles",
    "extract_efit_reliability",
    "extract_shot_overview",
    "extract_turbulent_transport",
    "extract_classical_transport",
    "extract_volume_averaged",
    "get_summary_preset",
    "summary",
    "SHOT_OVERVIEW_COLUMNS",
    "TURBULENT_TRANSPORT_COLUMNS",
    "CLASSICAL_TRANSPORT_COLUMNS",
    "VOLUME_AVERAGED_COLUMNS",
]
