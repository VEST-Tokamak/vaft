"""Opt-in VEST EC launch hypotheses for GENRAY sensitivity studies.

The cases in ``scenarios.yaml`` are study assumptions, not machine facts: the
production mapping keeps its shot-resolved launcher in ``vest.yaml``
(``0: ec_launchers: beams``) and never reads this table.  Each field records
its value, an evidence ``status`` (``documented`` when a source states it,
``derived`` when it converts a documented value, ``assumed`` when it is a
study choice) and the ``source`` it rests on.

Run ``python -m workflow.ec_launcher_scenarios.scenarios`` from the checkout
root to list the cases.
"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import replace
from operator import index
from pathlib import Path
from typing import Any

import numpy as np

from vaft.code.genray import GENRAYConfig
from vaft.machine_mapping.ec_launchers import ec_launchers_geometry, steering_angles_from_direction
from vaft.machine_mapping.registry import port_phi
from vaft.machine_mapping.utils import load_yaml
from vaft.ods_access import path_value, set_path

_CATALOG = Path(__file__).with_name("scenarios.yaml")


def ec_scenario_catalog() -> dict[str, Any]:
    """Return every scenario with its per-field evidence records.

    Returns
    -------
    dict
        ``{scenario: {"name": str, "fields": {field: record}}}``, a fresh copy.
        Each record holds ``value``, ``status`` and ``source``.  The fields are
        ``shots`` (inclusive first/last shot) [-], ``port`` (one port or the
        candidate list) [-], ``frequency_hz`` [Hz], ``r_m`` and ``z_m``
        [m], ``direction_r_phi_z`` (unit ``(k_R, k_phi, k_Z)``) [-],
        ``mode`` (allowed ``"O"``/``"X"``) [-] and, when the port clock does
        not set it, ``phi_deg`` [deg].
    """
    return deepcopy(load_yaml(_CATALOG))


def resolve_ec_scenario(name: str, shot: int, mode: str, *, port: str | None = None) -> dict[str, Any]:
    """Select one scenario for a shot, an O/X mode and a candidate port.

    Parameters
    ----------
    name : str
        Key of the scenario in ``scenarios.yaml`` [-].
    shot : int
        VEST shot the launcher era is chosen for; it must lie inside the
        scenario's ``shots`` bounds [-].
    mode : {"O", "X"}
        Wave mode, one of the scenario's allowed modes [-].
    port : str or None, optional
        Candidate port.  Required when the scenario lists more than one [-].

    Returns
    -------
    dict
        ``scenario``, ``shot``, ``name`` and ``fields``.  ``fields["mode"]``
        and ``fields["port"]`` gain a ``selected`` entry, and ``phi_deg``
        [deg] is filled from the port clock when the table does not give it.

    Raises
    ------
    ValueError
        For an unknown scenario, a shot outside its bounds, an unsupported
        mode or a missing or unlisted port.
    """
    shot = index(shot)
    catalog = ec_scenario_catalog()
    if name not in catalog:
        raise ValueError(f"Unknown VEST EC scenario {name!r}; choose from {', '.join(catalog)}")
    scenario = catalog[name]
    fields = scenario["fields"]
    first, last = fields["shots"]["value"]
    if not first <= shot <= last:
        raise ValueError(f"{name} covers study shots {first}–{last}; received {shot}")
    allowed_modes = fields["mode"]["value"]
    if mode not in allowed_modes:
        raise ValueError(f"{name} supports modes {', '.join(allowed_modes)}; received {mode}")
    fields["mode"]["selected"] = mode

    ports = fields["port"]["value"]
    if isinstance(ports, str):
        ports = [ports]
    if port is None and len(ports) == 1:
        port = ports[0]
    if port not in ports:
        raise ValueError(f"{name} requires an explicit candidate port from {', '.join(ports)}")
    fields["port"]["selected"] = port
    if "phi_deg" not in fields:
        fields["phi_deg"] = {
            "value": round(math.degrees(port_phi(port)), 10),
            "status": "assumed" if fields["port"]["status"] == "assumed" else "derived",
            "source": "VAFT operational port clock converted to nominal IMAS azimuth.",
        }
    return {"scenario": name, "shot": shot, "name": scenario["name"], "fields": fields}


def prepare_vest_ec_scenario(
    ods: Any,
    config: GENRAYConfig,
    *,
    scenario: str,
    shot: int,
    port: str | None = None,
    plasma_reference: str | None = None,
) -> tuple[Any, GENRAYConfig]:
    """Return a modelling ODS and GENRAY configuration for one VEST EC hypothesis.

    The input ODS is not changed.  Its copy loses any ``ec_launchers`` and
    ``waves`` and receives the hypothesis in ``ec_launchers.beam.0``: name,
    port as identifier, source frequency and the fixed launch condition.  The
    full scenario record goes to ``config.case_provenance["vest_ec_scenario"]``
    so GENRAY's input JSON, its result and ``waves.code.parameters`` carry it.

    Parameters
    ----------
    ods : ODS
        Equilibrium and core profiles to trace through.
    config : GENRAYConfig
        Must use ``beam_index=0``, a finite ``time`` [s] and an explicit
        aperture ``power_w`` [W], and must not override the ``eccone`` or
        ``wave`` namelists that the scenario sets.
    scenario : str
        Key in ``scenarios.yaml`` [-].
    shot : int
        Shot that selects the launcher era [-].
    port : str or None, optional
        Candidate port, see :func:`resolve_ec_scenario` [-].
    plasma_reference : str or None, optional
        Origin of a substitute equilibrium and profiles, e.g. ``"VEST sample
        48224 at 300 ms"``.  Required unless the ODS pulse equals ``shot``;
        when given, the case is marked ``sensitivity`` instead of
        ``assumed_launcher`` [-].

    Returns
    -------
    tuple
        The modelling ODS and the configuration with the scenario record.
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
    set_path(case, "ec_launchers.ids_properties.homogeneous_time", 0)
    set_path(
        case,
        "ec_launchers.ids_properties.comment",
        f"VEST EC scenario {scenario} for shot {shot}. Analysis type: {record['analysis_type']}.",
    )
    set_path(case, "ec_launchers.beam.0.name", record["name"])
    set_path(case, "ec_launchers.beam.0.identifier", fields["port"]["selected"])
    set_path(case, "ec_launchers.beam.0.frequency.time", time)
    set_path(case, "ec_launchers.beam.0.frequency.data", np.array([fields["frequency_hz"]["value"]], dtype=float))
    ec_launchers_geometry(case, geometry, time)
    return case, replace(config, case_provenance={**config.case_provenance, "vest_ec_scenario": record})


def main() -> None:
    """Print each scenario with its study shots, ports and modes."""
    for key, scenario in ec_scenario_catalog().items():
        fields = scenario["fields"]
        first, last = fields["shots"]["value"]
        ports = fields["port"]["value"]
        ports = ", ".join(ports) if isinstance(ports, list) else ports
        print(f"{key}: {scenario['name']} | shots {first}–{last} | ports {ports} | modes {', '.join(fields['mode']['value'])}")


if __name__ == "__main__":
    main()
