"""Run a TokaMaker forward free-boundary solve on prepared inputs.

Unlike the subprocess adapters there is no external binary: TokaMaker is
driven in-process through its Python API. The subprocess result conventions
are kept — ``returncode`` 0/1 with the solver message in ``error`` — and all
run artefacts (g-file, ``tokamaker_result.json`` sidecar) are written to the
working directory so ``collect_tokamaker_outputs`` can rebuild the result
from disk alone, exactly like the other adapters.

``OFT_env`` is a per-interpreter singleton and TokaMaker holds one mesh at a
time, so the runner always releases the solver with ``reset()`` in a
``finally`` block; sequential runs and same-process scans then work in one
Python kernel.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from collections.abc import Mapping
from inspect import getattr_static

import numpy as np

from vaft.formula.constants import MU0

from ._oft import (
    get_oft_env,
    import_oft,
    oft_version,
    require_negative_f0_support,
    setup_model,
)
from .config import TokaMakerConfig, TokaMakerInputs, TokaMakerResult
from .mesh import build_tokamaker_mesh
from .outputs import (
    _EQDSK_RTOL,
    _EQDSK_TRUNCATE,
    _lcfs_record,
    collect_tokamaker_outputs,
)

_log = logging.getLogger(__name__)

SIDECAR_NAME = "tokamaker_result.json"
_PF_CURRENT_ATOL_A = 1e-6


def _pf_snapshot(currents) -> dict:
    """Copy native or collected evidence without coercing invalid values."""
    from collections.abc import Mapping

    return dict(currents) if isinstance(currents, Mapping) else {}


def _measured_pf_currents(mygs) -> dict:
    """Require a current mapping in the first slot for frozen verification."""
    reading = mygs.get_coil_currents()
    if not isinstance(reading, (tuple, list)) or not reading:
        return {}
    return _pf_snapshot(reading[0])


def _finite_pf_current(value) -> bool:
    from numbers import Real

    if not isinstance(value, Real) or isinstance(value, (bool, np.timedelta64)):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, TypeError, ValueError):
        return False


def _valid_pf_currents(currents, required=()) -> bool:
    """Require the prescribed circuits and validate every native current."""
    from collections.abc import Mapping

    return (isinstance(currents, Mapping) and bool(currents)
            and set(required).issubset(currents)
            and all(isinstance(name, str) and name.strip() and _finite_pf_current(value)
                    for name, value in currents.items()))


def _pf_json_currents(currents) -> dict:
    """Keep invalid PF evidence invalid after JSON round-trip."""
    # Stringifying circuit keys could alias a real circuit or hide a bad one.
    if any(not isinstance(name, str) for name in currents):
        return {}

    def encode(value):
        if isinstance(value, (np.ndarray, complex, np.complexfloating)):
            # Even a zero-dimensional array must remain distinguishable from a scalar.
            return repr(value)
        if isinstance(value, (str, bool, np.bool_)):
            return value
        if not _finite_pf_current(value):
            return None
        return value if isinstance(value, (int, np.integer)) else float(value)

    return {name: encode(value) for name, value in currents.items()}


def _pf_current_delta(expected, actual, *, allow_zero_defaults=False) -> float | None:
    """Maximum absolute change in A, or None for invalid or incomplete data."""
    if not _valid_pf_currents(expected) or not _valid_pf_currents(actual, expected):
        return None
    # Only an initial prescription can omit native coil sets (default 0 A).
    # Once measured, all circuits must remain present in both snapshots.
    if not allow_zero_defaults and len(actual) != len(expected):
        return None
    return max(abs(float(value) - float(expected.get(name, 0.0))) for name, value in actual.items())


def _json_safe(value: Any, *, finite_only: bool = False) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v, finite_only=finite_only) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v, finite_only=finite_only) for v in value]
    # item() and tolist() can turn NumPy times into unitless integer observations.
    if isinstance(value, (np.generic, np.ndarray)) and value.dtype.kind in "mM":
        return None
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist(), finite_only=finite_only)
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        value = value.item()
    if finite_only and isinstance(value, (float, np.floating)):
        return _finite_scalar(value)
    return value


def _write_sidecar(workdir: Path, payload: dict[str, Any]) -> Path:
    if "coil_currents_A" in payload:
        payload = {**payload, "coil_currents_A": _pf_json_currents(payload["coil_currents_A"])}
    path = workdir / SIDECAR_NAME
    # Legacy fields retain NaN and infinities, even for values also in diagnostics.
    data = {key: _json_safe(value, finite_only=(key == "target_diagnostics"))
            for key, value in payload.items()}
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    return path


def _finite_scalar(value: Any) -> float | None:
    if (isinstance(value, (bool, np.bool_, np.timedelta64))
            or not isinstance(value, (int, float, np.integer, np.floating))):
        return None
    try:
        value = float(value)
    except OverflowError:
        return None
    return value if np.isfinite(value) else None


def _validate_target_atol(target_atol: Mapping[str, float] | None) -> dict[str, float]:
    """Snapshot explicit SI tolerances before any solver or mesh setup."""
    if target_atol is None:
        return {}
    if not isinstance(target_atol, Mapping):
        raise TypeError("target_atol must be a mapping")
    selected = {}
    for name, value in target_atol.items():
        if name not in ("Ip", "R0", "V0", "Z0", "pax", "Ip_ratio"):
            raise ValueError(f"unknown target_atol key: {name!r}")
        atol = _finite_scalar(value)
        if atol is None or atol < 0:
            raise ValueError(f"target_atol[{name!r}] must be a finite nonnegative number")
        selected[name] = atol
    return selected


def _sample_axis_pressure(solver, prescribed, target_atol) -> tuple[float, float] | None:
    """Snapshot (psi_n, P in Pa) from this solve before native views can change."""
    if "pax" not in target_atol:
        return None
    target = _finite_scalar(prescribed.get("pax"))
    if target is None or target <= 0:
        return None
    try:
        # OFT copies the convention at equilibrium creation. The parent can be stale.
        try:
            equilibrium = solver._tMaker_equil
        except AttributeError:
            # A property can raise AttributeError even when the equilibrium exists.
            if getattr_static(solver, "_tMaker_equil", None) is not None:
                return None
            equilibrium = solver
        convention = equilibrium.psi_convention
        if isinstance(convention, bool) or not isinstance(convention, (int, np.integer)):
            return None
        if convention not in (0, 1):
            return None
        axis = float(convention)
        psi = np.array([axis], dtype=np.float64)
        echoed, _, _, pressure, _ = solver.get_profiles(psi=psi)
        # The echo may alias the input. Compare both to the original scalar.
        for values in (psi, echoed, pressure):
            if not isinstance(values, np.ndarray) or values.shape != (1,):
                return None
            if values.dtype.kind not in "iuf" or np.ma.is_masked(values):
                return None
        if psi[0] != axis or echoed[0] != axis:
            return None
        value = _finite_scalar(pressure[0])
        return (axis, value) if value is not None else None
    except Exception:  # noqa: BLE001 - OFT raises plain Exception on native errors.
        _log.debug("TokaMaker axis pressure unavailable", exc_info=True)
        return None


def _target_diagnostics(sidecar, requested, prescribed, *, setter_attempted: bool,
                        target_atol: Mapping[str, float],
                        axis_pressure: tuple[float, float] | None,
                        setter_failure: str | None = None) -> dict[str, Any]:
    """Compare post-solve observations with the non-seed set_targets kwargs."""
    stats = sidecar.get("stats")
    axis = sidecar.get("o_point")
    ip = stats.get("Ip") if isinstance(stats, dict) else None
    # Both coordinates must describe a single valid O-point, even for one selected target.
    r = z = None
    if isinstance(axis, list) and len(axis) == 2:
        r, z = _finite_scalar(axis[0]), _finite_scalar(axis[1])
        if r is None or r <= 0 or z is None:
            r = z = None
    # P_ax is padded in OFT 26.9. q_95 does not measure the FF'/P' current split.
    psi_n, pax = axis_pressure or (None, None)
    observations = {
        "Ip": ("A", "stats.Ip", ip),
        "R0": ("m", "o_point[0]", r),
        "V0": ("m", "o_point[1]", z),
        "Z0": ("m", "o_point[1]", z),
        "pax": ("Pa", "get_profiles.P" if axis_pressure is not None else None, pax),
        "Ip_ratio": ("1", None, None),
    }
    evidence = {}
    for name in requested.keys() | (prescribed or {}).keys():
        unit, source, value = observations.get(name, (None, None, None))
        entry = {"unit": unit, "source": source, "status": "unavailable",
                 "achieved": None, "residual": None}
        evidence[name] = entry
        if name == "pax" and axis_pressure is not None:
            entry["psi_n"] = psi_n
        if prescribed is None:
            entry["reason"] = "setter_failed" if setter_attempted else "setter_not_reached"
        elif name not in prescribed:
            entry["reason"] = "not_prescribed"
        elif name == "Z0" and prescribed.get("V0") is not None:
            # OFT replaces Z0 with V0 even when V0 disables the target.
            entry["reason"] = "overridden_by_V0"
        elif not sidecar["converged"]:
            # Only an explicit None indicates that the frozen solve was skipped.
            gs_converged = sidecar.get("gs_converged", False)
            if setter_failure:
                entry["reason"] = setter_failure
            elif gs_converged is None:
                entry["reason"] = "solve_not_attempted"
            elif gs_converged is True:
                entry["reason"] = "post_solve_verification_failed"
            else:
                entry["reason"] = "solve_failed"
        elif source is None:
            entry["reason"] = "unsupported_observation"
            # The sampler skips invalid or inactive pax before calling get_profiles.
            if name == "pax" and name in target_atol:
                target = _finite_scalar(prescribed[name])
                if target is None:
                    entry["reason"] = "invalid_prescription"
                elif target <= 0.:
                    entry["reason"] = "inactive_prescription"
        elif (target := _finite_scalar(prescribed[name])) is None:
            entry["reason"] = "invalid_prescription"
        elif ((name in ("Ip", "R0") and target <= 0.)
              or (name in ("Z0", "V0") and target <= -1.e98)):
            # OFT 26.9 gs_solve (grad_shaf.F90) uses strict lower bounds.
            entry["reason"] = "inactive_prescription"
        elif (achieved := _finite_scalar(value)) is None:
            entry["reason"] = "missing_or_nonfinite_observation"
        elif not np.isfinite(achieved - target):
            entry["reason"] = "nonfinite_residual"
        else:
            entry.update(status="available", achieved=achieved, residual=achieved - target)
    diagnostics = {
        "requested": requested, "prescribed": prescribed, "evidence": evidence,
        "residual_convention": "achieved - prescribed",
        "native_enforcement": "unassessed", "tolerance": "unassessed", "acceptance": "unassessed",
    }
    if target_atol:
        checks = {}
        for name, atol in target_atol.items():
            residual = evidence.get(name, {}).get("residual")
            if residual is None:
                checks[name] = "unavailable"
            else:
                checks[name] = "within" if abs(residual) <= atol else "outside"
        if "outside" in checks.values():
            acceptance = "fail"
        elif "unavailable" in checks.values():
            acceptance = "unavailable"
        else:
            acceptance = "pass"
        diagnostics.update(tolerance=target_atol, checks=checks, acceptance=acceptance,
                           acceptance_scope="selected_targets_only")
    return diagnostics


# --------------------------------------------------------------------------- #
#  Shared lifecycle helpers (also used by evolve.py / stability.py)
# --------------------------------------------------------------------------- #
def _configure_tokamaker(oft, mygs, inputs, config: TokaMakerConfig) -> dict[str, dict]:
    """Load the mesh into ``mygs`` and run the common setup sequence.

    Returns a snapshot of the conductor-region entries ``{name: {reg_id, eta,
    ...}}`` taken BEFORE the model setup — whose region step mutates the passed
    ``cond_dict`` (vacuum entries are moved out) — so callers can integrate
    per-region eddy currents later.  The settings are assigned before the
    model is set up, because ``setup_model`` (and the legacy ``setup``) applies
    them during the FE setup.
    """
    pts, lc, reg, coil_dict, cond_dict = oft.meshing.load_gs_mesh(str(inputs.mesh_file))
    cond_regions = {
        str(name): dict(entry)
        for name, entry in cond_dict.items()
        if isinstance(entry, dict) and "eta" in entry
    }
    if config.quiet:
        mygs.settings.pm = False
    if config.maxits is not None:
        mygs.settings.maxits = int(config.maxits)
    if config.urf is not None:
        mygs.settings.urf = float(config.urf)
    if config.nl_tol is not None:
        mygs.settings.nl_tol = float(config.nl_tol)
    if config.lim_zmax is not None:
        mygs.settings.lim_zmax = float(config.lim_zmax)
        points = neck_limiter_points(inputs.geometry["limiter"], config)
        if len(points):
            path = Path(inputs.workdir) / LIMITER_POINTS_NAME
            try:
                c_path = mygs._oft_env.path2c(str(path))
            except ValueError:
                # OFT caps paths at OFT_PATH_SLEN (200) characters
                import tempfile
                handle, short = tempfile.mkstemp(prefix="oft_lim_", suffix=".dat")
                os.close(handle)
                path = Path(short)
                c_path = mygs._oft_env.path2c(str(path))
            _write_limiter_points(path, points)
            mygs.settings.limiter_file = _limiter_file_setting(mygs.settings, path, c_path)
    require_negative_f0_support(inputs.f0)
    setup_model(mygs, pts, lc, reg, cond_dict=cond_dict, coil_dict=coil_dict, order=config.order, F0=inputs.f0)
    return cond_regions


LIMITER_POINTS_NAME = "limiter_points.dat"


def neck_limiter_points(limiter: Any, config: TokaMakerConfig) -> np.ndarray:
    """Limiter points on the wall from one cell below ``lim_zmax`` up to
    ``neck_limiter_zmax``.

    OFT keeps a mesh limiter node only through a cell that lies entirely at
    or below ``lim_zmax`` (``grad_shaf.F90``: a cell with ANY node above it
    is skipped), so the cut is per cell, not per node: wall nodes within one
    cell height below ``lim_zmax`` can lose every cell they belong to and
    drop out of the candidate set. The band from ``lim_zmax`` minus the
    largest cell edge that can touch the wall (``dx_plasma`` on the plasma
    side, ``dx_conductor`` when the vessel is meshed) up to
    ``neck_limiter_zmax`` is therefore sampled along the limiter polygon
    every ``dx_plasma`` and returned as an ``(n, 2)`` array of (R, Z) for
    OFT's explicit limiter points. Points that duplicate a surviving mesh
    node are harmless.
    """
    if config.lim_zmax is None or config.neck_limiter_zmax is None:
        return np.zeros((0, 2))
    hi = float(config.neck_limiter_zmax)
    if hi <= float(config.lim_zmax):
        return np.zeros((0, 2))
    lo = float(config.lim_zmax) - max(float(config.dx_plasma), float(config.dx_conductor))
    poly = np.asarray(limiter, dtype=float)
    if len(poly) > 1 and np.allclose(poly[0], poly[-1]):
        poly = poly[:-1]
    points = []
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        n = max(1, int(np.ceil(np.hypot(*(b - a)) / config.dx_plasma)))
        t = np.arange(n + 1)[:, None] / n
        segment = a + t * (b - a)
        keep = (np.abs(segment[:, 1]) > lo) & (np.abs(segment[:, 1]) <= hi)
        points.append(segment[keep])
    points = np.concatenate(points) if points else np.zeros((0, 2))
    return np.unique(np.round(points, 9), axis=0)


def _limiter_file_setting(settings: Any, path: Path, c_path: Any) -> Any:
    """The value ``settings.limiter_file`` takes in this OFT version.

    Up to OFT v1.0.0-beta7 ``mygs.settings`` was the raw ctypes settings
    struct, so the field held the ``c_char_p`` from ``OFT_env.path2c``.  From
    v26.6 it is a ``tokamaker_settings`` object whose ``get_c_struct`` calls
    ``path2c`` itself, so it must hold the plain path string (a ``c_char_p``
    there fails with "object of type 'c_char_p' has no len()").  ``path2c`` is
    still called by the caller first, for its OFT_PATH_SLEN length check.
    """
    return str(path) if hasattr(settings, "get_c_struct") else c_path


def _write_limiter_points(path: Path, points: np.ndarray) -> None:
    """OFT ``limiter_file`` format: the point count, then one ``R Z`` per line."""
    lines = [str(len(points))] + [f"{r:.9f} {z:.9f}" for r, z in points]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _wall_check(mygs, limiter: Any, tolerance: float = 1.0e-3) -> dict[str, Any]:
    """Does the native LCFS stay inside the full limiter polygon?

    The limiting-point search ignores the chambers above ``lim_zmax`` and any
    wall between explicit points, so this is checked on the result instead:
    the solver's own trace of the psi_N = 0.999 surface against the whole
    first wall. Returns ``lcfs_inside_wall`` and the largest excursion outside
    it [m]; both are None when the trace fails.
    """
    from matplotlib.path import Path as PolygonPath

    # just inside the boundary flux: OFT's own boundary statistics trace
    # 1 - pad, because the exact separatrix of a diverted plasma does not close
    try:
        lcfs = mygs.trace_surf(1.0 - 1.0e-3)
    except Exception:  # pragma: no cover - solver-side trace failure
        lcfs = None
    if lcfs is None or len(lcfs) == 0:
        return {"lcfs_inside_wall": None, "lcfs_wall_excursion_m": None}
    lcfs = np.asarray(lcfs, dtype=float)[:, :2]
    poly = np.asarray(limiter, dtype=float)
    outside = ~PolygonPath(poly).contains_points(lcfs)
    excursion = 0.0
    if outside.any():
        from .topology import _min_distance_to_polyline

        excursion = max(
            _min_distance_to_polyline(np.array([r]), np.array([z]), poly[:, 0], poly[:, 1])[0]
            for r, z in lcfs[outside]
        )
    inside = bool(excursion <= tolerance)
    if not inside:
        _log.warning("TokaMaker LCFS leaves the first wall by %.1f mm", excursion * 1e3)
    return {"lcfs_inside_wall": inside, "lcfs_wall_excursion_m": float(excursion)}


def _apply_vessel_currents(mygs, inputs) -> dict[str, float]:
    """Impose the eddy-stage wall currents on the vessel coil regions.

    Each vessel region is a one-turn coil driven at 1 A. OFT spreads a coil's
    current as ``I * dist / area`` over the region, so the distribution is set
    to ``J * area``. Each cell takes the current density of its nearest
    pf_passive loop (the loop current over the mesh area that loop owns), and
    each node the area-weighted density of the cells around it. The region
    then carries the sum of its loop currents, distributed along the wall loop
    by loop, and mixed-sign loops need no normalisation. Returns the total
    current imposed per region [A].
    """
    if not inputs.vessel_loop_currents:
        return {}
    oft = import_oft()
    coil_dict = oft.meshing.load_gs_mesh(str(inputs.mesh_file))[3]
    r = np.asarray(mygs.r, dtype=float)[:, :2]
    lc = np.asarray(mygs.lc, dtype=int)
    reg = np.asarray(mygs.reg, dtype=int)
    tri = r[lc]                                                    # (nc, 3, 2)
    area = 0.5 * np.abs(
        (tri[:, 1, 0] - tri[:, 0, 0]) * (tri[:, 2, 1] - tri[:, 0, 1])
        - (tri[:, 2, 0] - tri[:, 0, 0]) * (tri[:, 1, 1] - tri[:, 0, 1])
    )
    centroid = tri.mean(axis=1)
    totals: dict[str, float] = {}
    for region, loop_currents in inputs.vessel_loop_currents.items():
        cells = np.flatnonzero(reg == int(coil_dict[region]["reg_id"]))
        loops = inputs.geometry["vessel"][region]["loops"]
        centres = np.array([[loop["r"], loop["z"]] for loop in loops], dtype=float)
        current = np.array([loop_currents[int(loop["index"])] for loop in loops], dtype=float)

        def nearest(points: np.ndarray) -> np.ndarray:
            d2 = ((points[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
            return np.argmin(d2, axis=1)

        owner = nearest(centroid[cells])
        owned_area = np.bincount(owner, weights=area[cells], minlength=len(loops))
        density = np.divide(current, owned_area, out=np.zeros_like(current), where=owned_area > 0)
        # a loop owning no cell (thinner than the mesh) hands its current to
        # the nearest loop that does
        has = np.flatnonzero(owned_area > 0)
        for k in np.flatnonzero(owned_area <= 0):
            j = has[np.argmin(((centres[has] - centres[k]) ** 2).sum(axis=1))]
            density[j] += current[k] / owned_area[j]
        region_area = float(area[cells].sum())
        # a node takes the area-weighted density of the cells around it, so a
        # node on the border of two loops does not hand one of them both sides
        weight = np.zeros(r.shape[0])
        value = np.zeros(r.shape[0])
        cell_density = density[owner] * area[cells]
        for corner in range(lc.shape[1]):
            np.add.at(weight, lc[cells, corner], area[cells])
            np.add.at(value, lc[cells, corner], cell_density)
        dist = np.divide(value, weight, out=np.zeros_like(value), where=weight > 0) * region_area
        mygs.set_coil_current_dist(region, dist)
        totals[region] = float(current.sum())
    return totals


def _apply_vsc(mygs, config: TokaMakerConfig) -> None:
    """Wire the Vertical Stability Coil pair when ``config.vsc_coil`` is set.

    The named coil's halves are separate coil sets (see the geometry builder);
    they get gains +1/-1 and the virtual ``'#VSC'`` amplitude is regularized
    toward zero. TokaMaker ignores a hard ``Z0`` target (alias ``V0``) with
    isoflux or flux constraints. The forward solve sets neither constraint.
    """
    if config.vsc_coil is None:
        return
    parent = str(config.vsc_coil).upper()
    mygs.set_coil_vsc({f"{parent}_U": 1.0, f"{parent}_L": -1.0})
    term = mygs.coil_reg_term({"#VSC": 1.0}, target=0.0, weight=config.vsc_weight)
    mygs.set_coil_reg(reg_terms=[term])


def _apply_profiles(oft, mygs, config: TokaMakerConfig, profiles=None) -> None:
    if config.profile_mode != "power_law":
        from .profiles import profiles_for_config
        profiles = profiles if profiles is not None else profiles_for_config(config)
        mygs.set_profiles(**profiles.solver_tables())
        if not np.any(profiles.pprime):
            mygs.pnorm = 0.0
        return
    mygs.set_profiles(
        ffp_prof=oft.util.create_power_flux_fun(config.nprof, config.alpha_f_a, config.alpha_f_b),
        pp_prof=oft.util.create_power_flux_fun(config.nprof, config.alpha_p_a, config.alpha_p_b),
    )


class _LCFSValidationError(ValueError):
    """The GS solve converged but its raw g-file failed the LCFS check."""


def _finite_array(name, value, shape):
    data = np.asarray(value)
    if data.shape != shape or data.dtype.kind not in "iuf" or np.ma.is_masked(value):
        raise ValueError(f"{name} expected finite real values of shape {shape}, "
                         f"observed shape {data.shape} and dtype {data.dtype}")
    if not np.isfinite(data).all():
        raise ValueError(f"{name} contains nonfinite values")
    return data


def _check_eqdsk_records(path: Path, nr: int) -> None:
    """Guard the native 5E16.9 records through the last source profile.

    read_geqdsk tokenizes across lines and skips NaN/overflow markers. A
    missing endpoint could otherwise be supplied by the following record.
    """
    from vaft.data.eqdsk import _numbers_from_text

    with path.open(encoding="utf-8") as stream:
        next(stream)  # case and dimensions
        for name in ("header", "FPOL", "PRES", "FFPRIM", "PPRIME"):
            size = 20 if name == "header" else nr
            for start in range(0, size, 5):
                count = len(_numbers_from_text(stream.readline()))
                expected = min(5, size - start)
                if count != expected:
                    raise ValueError(f"{name} record expected {expected} numbers, observed {count}")


def _validate_eqdsk_lcfs(mygs, path: Path, config: TokaMakerConfig) -> dict[str, Any]:
    """Return the comparisons of the untruncated export with the live solver before reset.

    This checks only the writer's flux and derivative signs for cocos=2/7.
    It cannot establish the COCOS convention of the entire file.
    """
    cocos = config.eqdsk_cocos
    convention = None
    version = getattr(sys.modules.get("OpenFUSIONToolkit"), "__version__", None)
    if not isinstance(version, str) or not version.strip() or version.startswith("@CMAKE_PROJECT_VERSION@"):
        version = "unknown"
    try:
        from vaft.data.eqdsk import read_geqdsk

        if not isinstance(cocos, (int, np.integer)) or cocos not in (2, 7):
            raise ValueError(f"unsupported OFT cocos={cocos!r}")
        sign = -1.0 if cocos == 2 else 1.0
        # OFT copies psi_convention at equilibrium creation. get_profiles
        # delegates to that object, so the parent's setting can be stale.
        active = getattr(mygs, "_tMaker_equil", mygs)
        convention = active.psi_convention
        if (isinstance(convention, bool) or not isinstance(convention, (int, np.integer))
                or convention not in (0, 1)):
            raise ValueError(f"unsupported active psi_convention={convention!r}")
        edge = 1.0 if convention == 0 else 0.0
        boundary, axis = _finite_array("psi_bounds", mygs.psi_bounds, (2,))
        if boundary == axis:
            raise ValueError("psi_bounds has zero axis-to-LCFS flux span")

        data = read_geqdsk(path)
        nr, nz = config.eqdsk_nr, config.eqdsk_nz
        grid = (data["NW"], data["NH"])
        if grid != (nr, nz) or min(nr, nz) < 2:
            raise ValueError(f"NW/NH expected {(nr, nz)}, observed {grid}")
        _check_eqdsk_records(path, nr)
        simag = float(_finite_array("SIMAG", data["SIMAG"], ()))
        sibry = float(_finite_array("SIBRY", data["SIBRY"], ()))
        if simag == sibry:
            raise ValueError("SIMAG and SIBRY have zero flux span")

        sample = mygs.get_profiles(np.array([edge]))
        names = ("psi", "F", "Fprime", "P", "Pprime")
        if len(sample) != len(names):
            raise ValueError("get_profiles must return psi, F, Fprime, P, Pprime")
        psi, f, fp, _, pp = (
            float(_finite_array(f"get_profiles {name}", values, (1,))[0])
            for name, values in zip(names, sample)
        )
        if psi != edge:
            raise ValueError(f"get_profiles LCFS psi expected {edge}, observed {psi}")
        # get_profiles already returns P' in Pa/(Wb/rad).
        ffp = f * fp
        if not np.isfinite(ffp) or (ffp == 0 and f != 0 and fp != 0):
            raise ValueError(f"unrepresentable F*Fprime from F={f}, Fprime={fp}")

        mismatches = []
        comparisons = {}
        for name, native, observed, unit in (
            ("SIMAG", axis, simag, "Wb/rad"),
            ("SIBRY", boundary, sibry, "Wb/rad"),
            ("PPRIME", pp, _finite_array("PPRIME", data["PPRIME"], (nr,))[-1], "Pa/(Wb/rad)"),
            ("FFPRIM", ffp, _finite_array("FFPRIM", data["FFPRIM"], (nr,))[-1], "(T m)^2/(Wb/rad)"),
        ):
            expected = sign * float(native)
            observed = float(observed)
            comparisons[name] = {"expected": expected, "observed": observed, "unit": unit}
            if abs(observed - expected) > _EQDSK_RTOL * abs(expected):
                mismatches.append(f"{name} expected {expected}, observed {observed}")
        if mismatches:
            raise ValueError(", ".join(mismatches))
        return {
            "oft_version": version,
            "psi_convention": int(convention),
            "sample_psi_n": edge,
            "writer_cocos": int(cocos),
            "truncate_eq": _EQDSK_TRUNCATE,
            "nr": int(nr),
            "nz": int(nz),
            "lcfs_pad": float(config.eqdsk_lcfs_pad),
            "rtol": _EQDSK_RTOL,
            "atol": 0.0,
            "comparisons": comparisons,
        }
    except Exception as exc:
        raise _LCFSValidationError(
            f"LCFS validation failed after GS convergence for {path} (OFT {version}, cocos={cocos}, "
            f"active psi_convention={convention}, truncate_eq=False): {exc}"
        ) from exc


def _save_eqdsk(mygs, path: Path, config: TokaMakerConfig, run_info: str) -> str | None:
    """Export the equilibrium and return its SHA-256 only after LCFS acceptance.

    ``truncate_eq=False`` keeps ``lcfs_pad`` for tracing but extrapolates the
    contour back to the true boundary flux. OFT's default (``True``) writes the
    ``1 - lcfs_pad`` surface as RBBBS/ZBBBS and as the boundary flux, so a
    limited plasma never shows wall contact in the export.
    """
    def write(target: Path) -> None:
        mygs.save_eqdsk(
            str(target),
            nr=config.eqdsk_nr,
            nz=config.eqdsk_nz,
            lcfs_pad=config.eqdsk_lcfs_pad,
            truncate_eq=_EQDSK_TRUNCATE,
            run_info=run_info,
            cocos=config.eqdsk_cocos,
        )

    record = _lcfs_record(path)
    if not config.eqdsk_validate_lcfs and not record.exists():
        write(path)
        return None

    # Invalidate prior acceptance before a possible partial write. On reuse
    # require a fresh output even if OFT silently returns without writing.
    record.write_text(json.dumps({"accepted": False}), encoding="utf-8")
    if path.is_file():
        with TemporaryDirectory(dir=path.parent) as directory:
            fresh = Path(directory) / path.name
            try:
                write(fresh)
                if not fresh.is_file():
                    raise RuntimeError(f"OFT did not write a new g-file for {path}")
            finally:
                if fresh.is_file():
                    fresh.replace(path)  # retain even a partial native export
    else:
        write(path)
    if config.eqdsk_validate_lcfs:
        validation = _validate_eqdsk_lcfs(mygs, path, config)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        verdict = {"accepted": True, "sha256": digest, "validation": validation}
        record.write_text(json.dumps(verdict, allow_nan=False), encoding="utf-8")
        return digest
    record.unlink()  # successful unchecked replacement
    return None


def _boundary_state(mygs) -> dict[str, Any]:
    """Native boundary bookkeeping: what set the boundary flux, and where.

    OFT's ``lim_point`` is the limiting wall point of a limited plasma and the
    active X-point of a diverted one, so it is recorded under the matching
    name. OFT leaves it at ``(-1, 1e99)`` when no bound was found.
    """
    diverted = bool(mygs.diverted)
    state: dict[str, Any] = {"diverted": diverted}
    point = getattr(mygs, "lim_point", None)
    if point is not None:
        point = [float(v) for v in np.asarray(point).ravel()[:2]]
        if len(point) == 2 and point[0] >= 0.0 and abs(point[1]) < 1.0e98:
            state["active_x_point" if diverted else "lim_point"] = point
    return state


def _native_active_x_points(mygs) -> dict[str, Any]:
    """Retain native FE saddles on the active boundary flux before g-file export."""
    points, diverted = mygs.get_xpoints()
    if not diverted or points is None:
        return {"native_active_x_points_m": []}
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    reference = np.asarray(mygs.lim_point, dtype=float).reshape(-1)[:2]
    field = mygs.get_field_eval("psi")
    reference_psi = float(np.asarray(field.eval(reference)).ravel()[0])
    span = abs(float(mygs.get_stats().get("dflux", 1.)))
    if not np.isfinite(span) or span <= 0:
        return {"native_active_x_points_m": [], "native_x_points_reason": "invalid flux span"}
    active = []
    all_points = []
    for point in points:
        residual = abs(float(np.asarray(field.eval(point)).ravel()[0]) - reference_psi) / span
        all_points.append({"rz_m": point.tolist(), "relative_boundary_flux_residual": residual})
        if np.isfinite(residual) and residual <= 1e-4:
            active.append(point.tolist())
    return {"native_active_x_points_m": active, "native_all_x_points": all_points,
            "native_x_flux_tolerance_fraction": 1e-4}


def _initial_current_density(equilibrium, points):
    """Physical Jphi [A/m²] seed on native nodes; no plasma Green integration."""
    from matplotlib.path import Path as PolygonPath
    from scipy.interpolate import RegularGridInterpolator
    from vaft.process.equilibrium import convert_cocos
    eq = convert_cocos(equilibrium, 11)
    inside = PolygonPath(eq.lcfs.points).contains_points(points)
    psi = RegularGridInterpolator((eq.r, eq.z), eq.psi, bounds_error=False,
                                  fill_value=np.nan)(points[inside])
    order = np.argsort(eq.psi_1d)
    pp = np.interp(psi, eq.psi_1d[order], eq.pprime[order])
    ffp = np.interp(psi, eq.psi_1d[order], eq.ffprime[order])
    r = points[inside, 0]
    current = np.zeros(len(points))
    current[inside] = -2*np.pi*(r*pp + ffp/(4e-7*np.pi*r))
    if not np.isfinite(current).all():
        raise ValueError("initial equilibrium grid must cover its LCFS")
    return current


def _seed_rhs_source(equilibrium, points):
    """Supply nodal Jphi so exactly one mu0 reaches OFT's source assembly.

    OFT 36e5578c (#212, first released in v26.6) added rhs_vec%scale(mu0),
    the native set_vcoil symbol and two coil arguments to set_psi_dt together.
    Both sides of that change can report 1.0.0-beta7.dev builds or no version.
    Check the loaded library against the Python binding before choosing units.
    """
    try:
        from OpenFUSIONToolkit.TokaMaker._interface import (
            oftpy_lib,
            tokamaker_set_psi_dt,
        )
    except ImportError as exc:
        raise RuntimeError("Cannot determine vac_solve(rhs_source) units from this OFT binding.") from exc

    nargs = len(getattr(tokamaker_set_psi_dt, "argtypes", None) or ())
    has_vcoil = hasattr(oftpy_lib, "tokamaker_set_vcoil")
    if has_vcoil and nargs == 6:
        return _initial_current_density(equilibrium, points)
    version = oft_version()
    if not has_vcoil and nargs == 4 and version in (None, (1, 0)):
        return MU0 * _initial_current_density(equilibrium, points)
    raise RuntimeError(
        "Cannot determine vac_solve(rhs_source) units. Check that the OpenFUSIONToolkit "
        f"Python bindings and library match (version={version}, set_psi_dt arguments={nargs}, "
        f"set_vcoil={has_vcoil})."
    )


def run_tokamaker(inputs: TokaMakerInputs, config: TokaMakerConfig, *, refinement=None,
                  verify_refinement: bool = False,
                  target_atol: Mapping[str, float] | None = None) -> TokaMakerResult:
    """Execute a forward solve and collect the produced outputs.

    ``target_atol`` selects absolute residual checks by exact prescription
    name (Ip in A, R0/V0/Z0 in m, pax in Pa). The signed residual is the
    achieved value minus the normalized prescription. A check is within
    tolerance when ``abs(residual) <= atol``. Requested values alone and
    seed-only targets cannot supply a prescription. Each solve reports
    acceptance for the selected keys in ``target_diagnostics``. Any miss
    fails the selection. Every check must be available and within tolerance
    to pass. Missing residuals, including Ip_ratio, are unavailable. Omitting
    checks leaves acceptance unassessed. Checks never affect the solve or result.ok.

    Only an explicit ``pax`` check with a finite positive prescription samples
    ``get_profiles`` after each successful primary or frozen solve. Evidence
    records ``get_profiles.P`` in Pa and the exact axis coordinate ``psi_n``
    (0 or 1, matching the active equilibrium's ``psi_convention``).
    Missing or invalid samples are unavailable.
    Neither profile inputs nor padded statistics establish achieved pressure.
    Residuals do not establish native target enforcement.

    Builds the mesh on a cache miss, then runs the canonical TokaMaker
    sequence (mesh → regions → setup → coil currents → targets → profiles →
    ``init_psi`` → ``solve``) and exports the equilibrium as an EFIT g-file
    named ``g<shot>.<time_ms>`` (COCOS per ``config.eqdsk_cocos``). A failed
    solve is reported through ``result.ok``/``result.error`` rather than
    raised, mirroring the subprocess adapters.

    Shape refinement always installs isoflux constraints, so an active
    hard vertical target in ``inputs.targets`` raises ``ValueError`` before
    setup. The ``init_z0`` initial guess remains independent of this target.
    """
    target_atol = _validate_target_atol(target_atol)
    if verify_refinement and refinement is None:
        raise ValueError("frozen verification requires shape refinement")
    if refinement is not None:
        delta = _pf_current_delta(refinement.reference_currents_A, inputs.coil_currents)
        if delta is None or delta > _PF_CURRENT_ATOL_A:
            raise ValueError("refinement reference currents must match prescribed initial PF circuits")
        if config.vsc_coil or inputs.vessel_loop_currents:
            raise ValueError("shape refinement requires no VSC or imposed vessel currents")
        # OFT set_targets gives the deprecated V0 alias precedence, even at zero.
        z0 = inputs.targets.get("V0")
        if z0 is None:
            z0 = inputs.targets.get("Z0")
        # Match grad_shaf.F90's active-target check (disabled sentinel -1e99).
        if z0 is not None and z0 > -1e98:
            raise ValueError(
                "The hard vertical target (Z0/V0) is incompatible with shape refinement's "
                "isoflux constraints. Remove the target or run without refinement."
            )
    oft = import_oft()
    env = get_oft_env(config.nthreads)

    if not inputs.mesh_file.is_file():
        build_tokamaker_mesh(inputs.geometry, inputs.mesh_file, config)

    shot = int(inputs.shot)
    ctime = int(round(inputs.time * 1000))
    gpath = inputs.workdir / f"g{shot:06d}.{ctime:05d}"

    returncode = 1
    error = ""
    verified_error = None
    verified_sidecar = None
    verified_dir = inputs.workdir / "verified_free"
    requested = dict(inputs.targets)
    setter_attempted = False
    pre_solve_failure = None
    prescribed = None
    axis_pressure = None
    sidecar: dict[str, Any] = {
        "converged": False,
        "gfile": None,
        "eqdsk_validate_lcfs": config.eqdsk_validate_lcfs,
        "shot": shot,
        "time_s": inputs.time,
        "targets": requested,
        "coil_currents_A": dict(inputs.coil_currents),
        "f0": inputs.f0,
        "cocos": config.eqdsk_cocos,
    }
    if config.include_vessel:
        sidecar["vessel_regions"] = sorted((inputs.geometry.get("vessel") or {}).keys())

    mygs = oft.TokaMaker(env)
    try:
        _configure_tokamaker(oft, mygs, inputs, config)
        mygs.settings.free_boundary = True
        sidecar["free_boundary"] = True
        _apply_vsc(mygs, config)

        mygs.set_coil_currents(dict(inputs.coil_currents))
        vessel_totals = _apply_vessel_currents(mygs, inputs)
        if vessel_totals:
            sidecar["vessel_currents_A"] = vessel_totals
            sidecar["vessel_current_total_A"] = float(sum(vessel_totals.values()))
        from .profiles import profiles_for_config, profile_targets
        profiles = profiles_for_config(config)
        effective_targets = profile_targets(profiles, inputs.targets)
        setter_attempted = True
        mygs.set_targets(**effective_targets)
        prescribed = dict(effective_targets)
        pre_solve_failure = "solve_not_attempted"
        _apply_profiles(oft, mygs, config, profiles)
        sidecar["targets"] = effective_targets
        sidecar["profile_mode"] = config.profile_mode

        # Pure-pressure normalization omits Ip during nonlinear iterations,
        # but its initial uniform plasma must still have a physical amplitude.
        seed_ip = profiles.ip_A if profiles is not None and "Ip" not in effective_targets else None
        if seed_ip is not None:
            try:
                mygs.set_targets(Ip=seed_ip)
            except Exception:
                pre_solve_failure = "seed_setter_failed"
                raise
        if config.init_equilibrium is not None:
            # curr_source in init_psi is an assembled FE load, not nodal J.
            seed = mygs.vac_solve(rhs_source=_seed_rhs_source(config.init_equilibrium, mygs.r[:, :2]))
            psi = seed.get_psi(normalized=False) if hasattr(seed, "get_psi") else seed
            mygs.set_psi(psi, update_bounds=True)
        else:
            mygs.init_psi(
                config.init_r0, config.init_z0, config.init_a0,
                config.init_kappa, config.init_delta,
            )
        if seed_ip is not None:
            try:
                mygs.set_targets(**effective_targets)
            except Exception:
                pre_solve_failure = "restore_setter_failed"
                raise
        if refinement is not None:
            from .refinement import apply_shape_refinement
            sidecar["shape_refinement"] = apply_shape_refinement(mygs, refinement)
        pre_solve_failure = None
        mygs.solve()

        sidecar["converged"] = True
        # Native views can change in place during frozen verification or reset.
        axis_pressure = _sample_axis_pressure(mygs, prescribed, target_atol)
        sidecar["stats"] = _json_safe(mygs.get_stats())
        if profiles is not None:
            from .profiles import source_profile_diagnostics
            sidecar["source_profiles"] = _json_safe(source_profile_diagnostics(mygs, profiles))
        # vessel regions run as 1 A coils; their real currents are vessel_currents_A
        measured = _measured_pf_currents(mygs) if verify_refinement else dict(mygs.get_coil_currents()[0])
        sidecar["coil_currents_A"] = {
            name: value for name, value in measured.items()
            if name not in inputs.vessel_loop_currents
        }
        sidecar["o_point"] = _json_safe(mygs.o_point)
        sidecar.update(_boundary_state(mygs))
        sidecar.update(_wall_check(mygs, inputs.geometry["limiter"]))
        digest = _save_eqdsk(mygs, gpath, config, f"# {shot} {ctime}ms")
        sidecar["gfile"] = gpath.name
        if digest is not None:
            sidecar["gfile_sha256"] = digest
        returncode = 0
        if verify_refinement:
            try:
                verified_dir.mkdir(parents=True, exist_ok=False)
            except OSError as exc:
                verified_error = str(exc)
        if verify_refinement and verified_error is None:
            # Keep the converged native FE state. Reconstructing it from a
            # coarse g-file can select another free-boundary solution branch.
            currents = dict(sidecar["coil_currents_A"])
            verified_sidecar = {key: sidecar[key] for key in ("shot", "time_s", "targets", "f0", "cocos")}
            verified_sidecar.update(converged=False, free_boundary=True, gfile=None,
                                    eqdsk_validate_lcfs=config.eqdsk_validate_lcfs,
                                    shape_constraints_cleared=True, coil_currents_A=currents)
            verified_pressure = None
            try:
                cleared = False
                verified_sidecar["gs_converged"] = None
                if not _valid_pf_currents(currents, inputs.coil_currents):
                    raise RuntimeError("Missing or invalid refined PF currents for frozen verification "
                                       "(expected finite real scalars for every circuit)")
                isoflux = getattr(mygs, "set_isoflux_constraints", None)
                if isoflux is None:
                    isoflux = mygs.set_isoflux
                saddles = getattr(mygs, "set_saddle_constraints", None)
                if saddles is None:
                    saddles = mygs.set_saddles
                isoflux(None)
                saddles(None)
                cleared = True
                mygs.set_coil_currents(dict(currents))
                verified_sidecar["gs_converged"] = False
                mygs.solve()
                verified_sidecar["gs_converged"] = True
                realized = _measured_pf_currents(mygs)
                delta = _pf_current_delta(currents, realized)
                if delta is None or delta > _PF_CURRENT_ATOL_A:
                    verified_sidecar["coil_currents_A"] = realized
                    if delta is None:
                        raise RuntimeError("Invalid PF currents or inconsistent circuits during frozen verification")
                    raise RuntimeError(f"PF currents changed during frozen verification (max change {delta:g} A)")
                verified_sidecar.update(converged=True, coil_currents_A=realized,
                                        stats=_json_safe(mygs.get_stats()), o_point=_json_safe(mygs.o_point))
                verified_pressure = _sample_axis_pressure(mygs, prescribed, target_atol)
                verified_sidecar.update(_boundary_state(mygs))
                verified_sidecar.update(_native_active_x_points(mygs))
                verified_sidecar.update(_wall_check(mygs, inputs.geometry["limiter"]))
                digest = _save_eqdsk(mygs, verified_dir / gpath.name, config, f"# {shot} {ctime}ms frozen")
                verified_sidecar["gfile"] = gpath.name
                if digest is not None:
                    verified_sidecar["gfile_sha256"] = digest
            except Exception as exc:
                verified_sidecar["shape_constraints_cleared"] = cleared
                verified_error = str(exc) or type(exc).__name__
                verified_sidecar["error"] = verified_error
            verified_sidecar["target_diagnostics"] = _target_diagnostics(
                verified_sidecar, requested, prescribed, setter_attempted=setter_attempted,
                target_atol=target_atol, axis_pressure=verified_pressure)
            _write_sidecar(verified_dir, verified_sidecar)
    except Exception as exc:
        error = str(exc)
        sidecar["error"] = error
        stage = "post-solve" if sidecar["converged"] else "solve"
        _log.warning("TokaMaker %s failed for shot %s @ %s ms: %s", stage, shot, ctime, exc)
    finally:
        try:
            mygs.reset()
        except Exception:  # pragma: no cover - defensive
            _log.warning("TokaMaker reset failed; the kernel may need a restart", exc_info=True)

    sidecar["target_diagnostics"] = _target_diagnostics(
        sidecar, requested, prescribed, setter_attempted=setter_attempted,
        target_atol=target_atol, axis_pressure=axis_pressure, setter_failure=pre_solve_failure)
    _write_sidecar(inputs.workdir, sidecar)

    result = collect_tokamaker_outputs(inputs.workdir, config)
    result.returncode = returncode
    result.error = error
    result.mesh_file = inputs.mesh_file if inputs.mesh_file.is_file() else None
    if verified_sidecar is not None:
        verified = collect_tokamaker_outputs(verified_dir, config)
        verified.returncode = 1 if verified_error is not None else 0
        verified.error = verified_error or ""
        verified.mesh_file = result.mesh_file
        result.verified_free = verified
    elif verified_error is not None:
        # A pre-existing directory belongs to an earlier run. Never collect it.
        result.verified_free = TokaMakerResult(
            returncode=1, workdir=verified_dir,
            error=f"Cannot create frozen verification directory: {verified_error}",
        )
    return result


__all__ = [
    "run_tokamaker",
]
