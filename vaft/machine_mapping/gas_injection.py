"""VEST gas-injection pipe geometry for the IMAS ``gas_injection`` IDS (static).

VEST fuels through three independent systems: low-field-side (LFS) and
high-field-side (HFS) gas injection, and supersonic molecular beam injection
(SMBI, earlier called "SGI").  Only where each pipe ends is mapped here,
from ``vest.yaml`` ``0: gas_injection``: ``pipe[i].name``, ``identifier`` and
``exit_position.{r, phi, z}``.  Gas species, valves, programmed timing and flow
calibration are not mapped -- that is issue #228, after authoritative
gas-system documentation is available -- so nothing here implies them.

The positions were given by VEST operations as (R, clock angle, Z), with the
clock angle measured clockwise from 12 o'clock, the frame of the port map.
IMAS phi is counter-clockwise from above, so the angle is converted with
:func:`vaft.machine_mapping.conventions.clock_angle_to_toroidal_angle` -- a
reflection, not an offset.  A pipe that names its ``port`` must sit at that
port's clock angle.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from .conventions import clock_angle_to_toroidal_angle
from .registry import PortMapError, port_clock_angle
from .utils import VestConfigurationError, _resolve_info_file_path, load_yaml, set_path

__all__ = ["gas_injection_pipes", "gas_injection_static"]

#: Order the pipes are written in; ``pipe[i]`` indices are stable across shots.
PIPE_ORDER: tuple[str, ...] = ("lfs", "hfs", "smbi")


def gas_injection_pipes(*, info_file: str | None = None) -> list[dict[str, Any]]:
    """The configured gas-injection pipe exits, in :data:`PIPE_ORDER`.

    Each entry carries ``key``, ``name``, ``identifier``, ``r``/``z`` [m],
    ``clock_angle_deg`` [deg, clockwise from 12 o'clock], ``phi`` [rad, IMAS],
    ``port`` (or None), ``geometry_status`` and ``source``.
    """
    content = load_yaml(_resolve_info_file_path(info_file))
    defaults = content.get("0") or content.get(0) or {}
    block = (defaults.get("gas_injection") or {}) if isinstance(defaults, Mapping) else {}
    pipes = block.get("pipes") or {}
    if not isinstance(pipes, Mapping) or not pipes:
        raise VestConfigurationError("vest.yaml gas_injection.pipes is not configured")
    unknown = sorted(set(pipes) - set(PIPE_ORDER))
    if unknown:
        raise VestConfigurationError(f"vest.yaml gas_injection.pipes: unknown pipes {unknown}")
    out: list[dict[str, Any]] = []
    for key in PIPE_ORDER:
        if key not in pipes:
            continue
        config = pipes[key]
        context = f"vest.yaml gas_injection.pipes.{key}"
        try:
            r = float(config["exit_position"]["r"])
            z = float(config["exit_position"]["z"])
            clock = float(config["clock_angle_deg"])
        except (KeyError, TypeError, ValueError) as exc:
            raise VestConfigurationError(f"{context}: needs exit_position.r, exit_position.z and clock_angle_deg") from exc
        if not (np.isfinite(r) and np.isfinite(z) and r > 0.0 and np.isfinite(clock)):
            raise VestConfigurationError(f"{context}: exit position must be finite with r > 0")
        port = config.get("port")
        if port is not None:
            try:
                port_angle = port_clock_angle(str(port))
            except PortMapError as exc:
                raise VestConfigurationError(f"{context}: {exc}") from exc
            if abs(((port_angle - clock) + 180.0) % 360.0 - 180.0) > 1e-9:
                raise VestConfigurationError(
                    f"{context}: clock angle {clock:g} deg is not port {port}'s {port_angle:g} deg"
                )
        out.append(
            {
                "key": key,
                "name": str(config["name"]),
                "identifier": str(config["identifier"]),
                "r": r,
                "z": z,
                "clock_angle_deg": clock,
                "phi": float(clock_angle_to_toroidal_angle(clock)),
                "port": None if port is None else str(port),
                "geometry_status": str(config.get("geometry_status", "unspecified")),
                "source": str(config.get("source", block.get("source", ""))),
            }
        )
    return out


def gas_injection_static(ods: object, *, info_file: str | None = None) -> None:
    """Write the gas-injection pipe exits into ``gas_injection.pipe[:]``."""
    pipes = gas_injection_pipes(info_file=info_file)
    provisional = [pipe["identifier"] for pipe in pipes if pipe["geometry_status"] == "provisional"]
    set_path(
        ods,
        "gas_injection.ids_properties.comment",
        "VEST gas-injection pipe exits (LFS, HFS, SMBI); static geometry only, from "
        f"{pipes[0]['source']}. Species, valves, timing and flow are not mapped."
        + (f" Provisional position: {', '.join(provisional)}." if provisional else ""),
    )
    set_path(ods, "gas_injection.ids_properties.homogeneous_time", 2)
    for index, pipe in enumerate(pipes):
        node = f"gas_injection.pipe.{index}"
        set_path(ods, f"{node}.name", pipe["name"])
        set_path(ods, f"{node}.identifier", pipe["identifier"])
        set_path(ods, f"{node}.exit_position.r", pipe["r"])
        set_path(ods, f"{node}.exit_position.z", pipe["z"])
        set_path(ods, f"{node}.exit_position.phi", pipe["phi"])
