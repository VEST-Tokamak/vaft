"""Prepare opt-in VEST launcher studies for the standard GENRAY adapter."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np

from vaft.machine_mapping.ec_launchers import ec_launchers_geometry, steering_angles_from_direction
from vaft.machine_mapping.ec_scenarios import resolve_ec_scenario
from vaft.ods_access import path_value

from .config import GENRAYConfig

__all__ = ["prepare_vest_ec_scenario"]


def prepare_vest_ec_scenario(
    ods: Any,
    config: GENRAYConfig,
    *,
    scenario: str,
    shot: int,
    port: str | None = None,
    plasma_reference: str | None = None,
) -> tuple[Any, GENRAYConfig]:
    """Return a modelling ODS and configuration for one VEST EC hypothesis.

    The returned ODS carries the selected geometry and source frequency in
    beam 0. Supply the launch power explicitly with `config.power_w`.
    `shot` selects the launcher era. When the equilibrium/profiles are
    substituted, supply `plasma_reference` to identify the origin of both
    inputs, e.g. "VEST sample 48224 at 300 ms" or a synthetic case identifier.
    Without a reference, the input ODS pulse must match `shot`.
    """
    if config.beam_index != 0 or config.power_w is None or not math.isfinite(config.time):
        raise ValueError("VEST EC scenarios require beam_index=0, explicit power_w and a finite time")
    if any(group.lower() in {"eccone", "wave"} for group in config.namelist_overrides):
        raise ValueError("VEST EC scenarios set eccone and wave from the evidence and selected mode")

    record = resolve_ec_scenario(scenario, shot, config.mode, port=port)
    pulse = path_value(ods, "dataset_description.data_entry.pulse")
    plasma_reference = None if plasma_reference is None else plasma_reference.strip()
    if not plasma_reference and pulse != shot:
        raise ValueError("Identify the substitute equilibrium and profiles with plasma_reference")
    record.update(
        analysis_type="sensitivity" if plasma_reference else "assumed_launcher",
        plasma_input={
            "status": "substitute" if plasma_reference else "same_shot",
            "ods_pulse": None if pulse is None else int(pulse),
            "reference": plasma_reference,
        },
    )
    fields = record["fields"]
    fields["power_w"] = {
        "value": float(config.power_w),
        "status": "assumed",
        "source": "User-selected aperture power in GENRAYConfig.power_w.",
    }
    pol, tor = steering_angles_from_direction(fields["direction_r_phi_z"]["value"])
    geometry = {
        "r": fields["r_m"]["value"],
        "z": fields["z_m"]["value"],
        "phi": math.radians(fields["phi_deg"]["value"]),
        "steering_angle_pol": pol,
        "steering_angle_tor": tor,
    }

    case = ods.copy()
    for ids in ("ec_launchers", "waves"):
        if ids in case:
            del case[ids]
    time = np.array([config.time])
    case["ec_launchers.ids_properties.homogeneous_time"] = 0
    case["ec_launchers.ids_properties.comment"] = (
        f"VEST EC scenario {scenario} for shot {shot}. Analysis type: {record['analysis_type']}."
    )
    case["ec_launchers.beam.0.name"] = record["name"]
    case["ec_launchers.beam.0.identifier"] = fields["port"]["selected"]
    case["ec_launchers.beam.0.frequency.time"] = time
    case["ec_launchers.beam.0.frequency.data"] = np.array([fields["frequency_hz"]["value"]], dtype=float)
    ec_launchers_geometry(case, geometry, time)
    return case, replace(config, case_provenance={**config.case_provenance, "vest_ec_scenario": record})
