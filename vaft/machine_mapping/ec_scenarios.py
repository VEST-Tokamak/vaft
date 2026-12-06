"""Opt-in VEST EC launch hypotheses backed by the packaged evidence table."""

from __future__ import annotations

from copy import deepcopy
from math import degrees
from operator import index
from pathlib import Path

from .registry import port_phi
from .utils import load_yaml

__all__ = ["ec_scenario_catalog", "resolve_ec_scenario"]

_CATALOG = Path(__file__).with_name("ec_scenarios.yaml")


def ec_scenario_catalog() -> dict:
    """Return the selectable cases and per-field evidence records."""
    return deepcopy(load_yaml(_CATALOG))


def resolve_ec_scenario(name: str, shot: int, mode: str, *, port: str | None = None) -> dict:
    """Resolve one scenario for an explicit shot, O/X mode and any candidate port."""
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
            "value": round(degrees(port_phi(port)), 10),
            "status": "assumed" if fields["port"]["status"] == "assumed" else "derived",
            "source": "VAFT operational port clock converted to nominal IMAS azimuth.",
        }
    return {"scenario": name, "shot": shot, "name": scenario["name"], "fields": fields}
