"""Canonical static source profiles for TokaMaker's piecewise-linear input.

Public normalized coordinates run from axis (0) to boundary (1). OFT reverses
these internally. Native derivatives have opposite sign to COCOS 11 and use
flux per radian. The solver adjusts source amplitudes using global targets;
the tables preserve shape, while Ip and relative axis pressure set the scales.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from inspect import getattr_static
from typing import Any

import numpy as np

from vaft.data.equilibrium import EquilibriumData
from vaft.process._equilibrium_parametric import convert_cocos


def _checked_psi_grids(psi_n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Detach the public grid and check the reversal OFT performs in the table dtype."""
    if np.ma.is_masked(psi_n):
        raise ValueError("psi_n must not contain masked values")
    values = np.asarray(psi_n)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("psi_n must be a 1D vector with at least two points")
    if values.dtype.kind not in "iuf" or not np.isfinite(values).all():
        raise ValueError("psi_n must contain only finite real numeric values")
    with np.errstate(over="ignore"):
        public = np.array(values, dtype=np.float64, order="C", copy=True)
    if not np.isfinite(public).all():
        raise ValueError("psi_n must be finite in float64")
    if not np.all(public[1:] > public[:-1]):
        raise ValueError("psi_n must be strictly increasing in float64")
    reversed_grid = 1.0 - public
    if not np.all(reversed_grid[1:] < reversed_grid[:-1]):
        raise ValueError("1.0 - psi_n must be strictly decreasing in float64")
    return public, reversed_grid


@dataclass(frozen=True)
class TokaMakerProfiles:
    """Native per-radian derivatives sampled axis to edge; pressure in Pa."""

    psi_n: np.ndarray
    pprime: np.ndarray
    ffprime: np.ndarray
    axis_pressure_Pa: float
    edge_pressure_Pa: float = 0.0
    ip_A: float | None = None

    def solver_tables(self) -> dict[str, dict[str, Any]]:
        """Return OFT linterp definitions; its normalization sets amplitudes."""
        grid, _ = _checked_psi_grids(self.psi_n)
        return {"pp_prof": {"type": "linterp", "x": grid, "y": self.pprime},
                "ffp_prof": {"type": "linterp", "x": grid, "y": self.ffprime}}


def _normalized_grid(x, pp, ffp):
    """Check the supplied table before snapping, then check the solver grid."""
    if (x.ndim != 1 or len(x) < 2 or pp.shape != x.shape or ffp.shape != x.shape
            or not np.isfinite(np.r_[x, pp, ffp]).all()
            or np.any(np.diff(x) <= 0) or not np.isclose(x[0], 0, atol=1e-10, rtol=0)
            or not np.isclose(x[-1], 1, atol=1e-10, rtol=0)):
        raise ValueError("profiles need finite distinct axis-to-edge psi_n spanning [0,1]")
    x = x.copy()
    x[0], x[-1] = 0.0, 1.0
    if np.any(np.diff(x) <= 0):
        raise ValueError("axis-to-edge psi_n must remain strictly increasing after endpoint normalization")
    return x


def _validate_sources(x, pp, ffp, pax):
    if not np.isfinite(pax):
        raise ValueError("relative axis pressure must be finite")
    if not np.any(pp) and not np.any(ffp):
        raise ValueError("both Grad-Shafranov sources are zero")
    if np.any(pp):
        integral = float(np.sum((pp[1:] + pp[:-1]) * np.diff(x) / 2))
        scale = float(np.sum((np.abs(pp[1:]) + np.abs(pp[:-1])) * np.diff(x) / 2))
        if abs(integral) <= 1e-12 * scale:
            raise ValueError("pressure source needs nonzero integrated shape for OFT normalization")
    if np.any(pp) and pax <= 0:
        raise ValueError("pressure source needs positive relative axis pressure for OFT normalization")
    if not np.any(pp) and pax != 0:
        raise ValueError("zero pressure source requires zero relative axis pressure")


def equilibrium_to_tokamaker_profiles(equilibrium: EquilibriumData) -> TokaMakerProfiles:
    """Convert canonical static source profiles to native OFT table shapes.

    The equilibrium must declare COCOS, a nonzero axis-to-boundary flux span,
    and complete pprime/ffprime tables. It is converted to COCOS 11; both
    derivatives are multiplied by -2*pi to obtain native per-radian units.
    Public table coordinates remain axis=0 and edge=1 because OFT performs
    the internal reversal. Ip must be finite and positive after conversion,
    matching the installed OFT target API. Bt sign does not change FFprime.

    Relative axis pressure is the integral of pprime from edge to axis; a
    stored pressure profile supplies only its edge offset. This keeps the
    derivative table authoritative. OFT uses zero edge pressure internally.
    Surface-current sheets and flow cannot be represented by these tables.
    """
    if equilibrium.convention.contradicted:
        raise ValueError("equilibrium COCOS declaration contradicts observed signs")
    model = equilibrium.metadata.get("model") if equilibrium.metadata.get("source_type") == "guazzotto_freidberg" else None
    if model is not None and (model.pressure_pedestal or model.bootstrap_fraction or model.mach_number):
        raise ValueError("surface-current or flow terms are unsupported by static OFT profiles")
    eq = convert_cocos(equilibrium, 11)
    if eq.ip is None or not np.isfinite(eq.ip) or eq.ip <= 0:
        raise ValueError("OFT profile normalization requires finite positive canonical Ip")
    if any(getattr(eq, name) is None for name in ("psi_1d", "pprime", "ffprime", "psi_axis", "psi_boundary")):
        raise ValueError("flux coordinates and pprime/ffprime profiles are required")
    span = float(eq.psi_boundary - eq.psi_axis)
    if not np.isfinite(span) or span == 0:
        raise ValueError("nonzero axis-to-boundary flux span is required")
    x = (np.asarray(eq.psi_1d, dtype=float) - eq.psi_axis) / span
    if x.ndim != 1 or np.shape(eq.pprime) != x.shape or np.shape(eq.ffprime) != x.shape:
        raise ValueError("source profile lengths must match psi_1d")
    if eq.pressure is not None and (np.shape(eq.pressure) != x.shape or not np.isfinite(eq.pressure).all()):
        raise ValueError("stored pressure must be finite and match psi_1d")
    order = np.argsort(x)
    pp = np.asarray(eq.pprime, dtype=float)[order]
    ffp = np.asarray(eq.ffprime, dtype=float)[order]
    native_pp, native_ffp = -2 * np.pi * pp, -2 * np.pi * ffp
    x = _normalized_grid(x[order], native_pp, native_ffp)
    # Trapezoidal integration of the declared piecewise-linear derivative.
    pax = -float(np.sum((pp[1:] + pp[:-1]) * np.diff(x) / 2) * span)
    _validate_sources(x, native_pp, native_ffp, pax)
    edge_pressure = 0.0 if eq.pressure is None else float(np.asarray(eq.pressure)[order[-1]])
    return TokaMakerProfiles(x, native_pp, native_ffp, pax, edge_pressure, float(eq.ip))


def profiles_for_config(config, equilibrium=None) -> TokaMakerProfiles | None:
    """Resolve power-law, canonical-equilibrium, or explicit native tables."""
    if config.profile_mode == "power_law":
        return None
    if config.profile_mode == "equilibrium":
        eq = equilibrium if equilibrium is not None else config.profile_equilibrium
        if eq is None:
            raise ValueError("profile_mode='equilibrium' requires an EquilibriumData")
        return equilibrium_to_tokamaker_profiles(eq)
    if config.profile_mode != "explicit":
        raise ValueError("profile_mode must be 'power_law', 'equilibrium', or 'explicit'")
    table: Mapping = config.profile_tables or {}
    if not {"psi_n", "pprime", "ffprime", "axis_pressure_Pa"} <= set(table):
        raise ValueError("explicit profiles require psi_n/pprime/ffprime and axis_pressure_Pa")
    x, pp, ffp = (np.asarray(table[name], dtype=float) for name in ("psi_n", "pprime", "ffprime"))
    pax = float(table["axis_pressure_Pa"])
    x = _normalized_grid(x, pp, ffp)
    _validate_sources(x, pp, ffp, pax)
    # Explicit tables use native derivatives per radian, with declared
    # axis-to-edge coordinates; no silent units or convention inference.
    return TokaMakerProfiles(x, pp.copy(), ffp.copy(), pax)


def validate_power_law_targets(targets: Mapping[str, float]) -> None:
    """Reject competing hard targets for the single pressure scale before solve."""
    # OFT gs_solve (v26.9:2241, 9951971d:2402) discards competing targets.
    # Dflux and Ip_ratio pass through unscaled and can be zero or negative.
    active = [
        name for name, threshold in (
            ("R0", 0.), ("pax", 0.), ("estore", 0.),
            ("Dflux", -1e98), ("Ip_ratio", -1e98),
        )
        if targets.get(name) is not None and targets[name] > threshold
    ]
    if len(active) > 1:
        raise ValueError(
            f"Conflicting power-law pressure normalization targets {', '.join(active)}. "
            "Enable at most one of these targets."
        )


def profile_targets(profiles: TokaMakerProfiles | None, targets: Mapping[str, float]) -> dict[str, float]:
    """Check power-law targets or bind tabulated source amplitudes for solve."""
    result = dict(targets)
    if profiles is None:
        validate_power_law_targets(result)
        return result
    if profiles.ip_A is not None:
        result.setdefault("Ip", profiles.ip_A)
    if "R0" in result or "Ip_ratio" in result:
        raise ValueError("tabulated pressure normalization conflicts with R0/Ip_ratio targets")
    has_pressure = np.any(profiles.pprime)
    if has_pressure:
        result.setdefault("pax", profiles.axis_pressure_Pa)
    elif result.get("pax") == 0:
        result.pop("pax")

    active = []
    for name in ("pax", "estore", "Dflux"):
        value = result.get(name)
        if value is None:
            continue
        if not np.isfinite(value):
            raise ValueError(f"tabulated {name} target must be finite")
        # OFT 26.9 checks Dflux in Fortran and pax/estore via Python float_is_disabled.
        if name == "Dflux":
            if value > -1e98:
                active.append(name)
            continue
        if value < -1e98:
            continue
        if name == "pax" and not has_pressure:
            raise ValueError("nonzero axis pressure target conflicts with zero pressure source")
        if value > 0:
            active.append(name)
    if active and not has_pressure:
        # Zero pprime leaves no stored energy or independent pressure scale for Dflux.
        raise ValueError(f"zero pressure source conflicts with active {', '.join(active)}. "
                         "Remove these targets or supply nonzero pprime.")
    if len(active) > 1:
        raise ValueError(
            f"tabulated pressure normalization conflicts with multiple active targets ({', '.join(active)}). "
            "Keep only one active target. Tables supply pax by default."
        )

    if not np.any(profiles.ffprime):
        # With FF'=0, Ip+pax gives two equations for one source amplitude.
        # Pressure fixes the unique source; Ip is an independently checked output.
        result.pop("Ip", None)
    if "Dflux" in active:
        # Without Ip the first hard equation fixes the same FF scale as Dflux.
        ip = result.get("Ip")
        if ip is None or not np.isfinite(ip) or ip <= 0:
            raise ValueError("active Dflux requires an active Ip target and nonzero ffprime and pprime")
    return result


def _diagnostic_vector(name, values, shape):
    """Validate and detach a returned profile from solver-owned storage."""
    if np.ma.is_masked(values):
        raise ValueError(f"get_profiles {name} must not contain masked values")
    try:
        vector = np.array(values, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"get_profiles {name} must be a real numeric vector of shape {shape}") from exc
    if vector.ndim != 1 or vector.shape != shape:
        raise ValueError(f"get_profiles {name} must be 1D with shape {shape}, got {vector.shape}")
    if vector.dtype.kind not in "iuf":
        raise ValueError(f"get_profiles {name} must be real numeric, got {vector.dtype}")
    if not np.isfinite(vector).all():
        raise ValueError(f"get_profiles {name} must contain only finite values")
    return vector


def _diagnostic_psi_convention(solver) -> int:
    """Use the equilibrium that handles get_profiles, even if its parent changed."""
    # Probe statically so legacy doubles such as Mock cannot invent attributes.
    missing = object()
    has_equilibrium_attr = getattr_static(solver, "_tMaker_equil", missing) is not missing
    equilibrium = solver._tMaker_equil if has_equilibrium_attr else None
    owner = solver if equilibrium is None else equilibrium
    if getattr_static(owner, "psi_convention", missing) is missing:
        if not has_equilibrium_attr:
            return 0
        raise ValueError("missing psi_convention for get_profiles")
    convention = owner.psi_convention
    # bool and timedelta64 inherit from int and np.integer respectively.
    if (isinstance(convention, (bool, np.timedelta64)) or not isinstance(convention, (int, np.integer))
            or convention not in (0, 1)):
        raise ValueError("get_profiles psi_convention must be integer 0 or 1")
    return int(convention)


def source_profile_diagnostics(solver, profiles: TokaMakerProfiles) -> dict[str, Any]:
    """Sample in native coordinates and report sources in axis-to-LCFS order."""
    grid, reversed_grid = _checked_psi_grids(profiles.psi_n)
    # Only the normalized locations change. Dimensional derivatives keep their signs.
    native_grid = reversed_grid if _diagnostic_psi_convention(solver) == 1 else grid
    # OFT can return the request itself. Keep the expected coordinates independent.
    result = solver.get_profiles(native_grid.copy())
    try:
        x, f, fp, pressure, pp = result
    except (TypeError, ValueError) as exc:
        raise ValueError("get_profiles must return 5 vectors (psi_n, F, Fprime, pressure, pprime)") from exc

    x = _diagnostic_vector("psi_n", x, grid.shape)
    if not np.array_equal(x, native_grid):
        raise ValueError("get_profiles psi_n must exactly match the requested native grid")
    f = _diagnostic_vector("F", f, grid.shape)
    fp = _diagnostic_vector("Fprime", fp, grid.shape)
    pressure = _diagnostic_vector("pressure", pressure, grid.shape)
    pp = _diagnostic_vector("pprime", pp, grid.shape)

    # Integer multiplication can wrap to a finite but incorrect value.
    dtype = np.float64 if np.result_type(f, fp).kind in "iu" else None
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        ffp = np.multiply(f, fp, dtype=dtype)
    if not np.isfinite(ffp).all():
        raise ValueError("get_profiles F*Fprime must be finite on the requested grid")
    # Inexact subnormal products can also signal underflow. Keep them if nonzero.
    if np.any((ffp == 0) & (f != 0) & (fp != 0)):
        raise ValueError("get_profiles F*Fprime underflowed to zero on the requested grid")

    return {"psi_n": grid, "requested_native_pprime": profiles.pprime.copy(),
            "requested_native_ffprime": profiles.ffprime.copy(),
            "realized_native_pprime": pp, "realized_native_ffprime": ffp,
            "realized_pressure_Pa": pressure,
            "target_relative_axis_pressure_Pa": profiles.axis_pressure_Pa,
            "target_edge_pressure_Pa": profiles.edge_pressure_Pa,
            "target_Ip_A": profiles.ip_A}


__all__ = ["TokaMakerProfiles", "equilibrium_to_tokamaker_profiles"]
