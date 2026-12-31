"""Collect and parse TokaMaker outputs from a working directory.

The runner leaves an EFIT g-file (``g<shot>.<time_ms>``) and a
``tokamaker_result.json`` sidecar with convergence status, global statistics,
and the solved coil currents. Opt-in LCFS checks also leave a per-file
``.g<shot>.<time_ms>.lcfs.json`` verdict. The g-file round-trips into an ODS equilibrium
subtree through ``vaft.data.eqdsk`` — exactly like the EFIT/TES adapters —
and the sidecar is flattened into ``TokaMakerResult.scalars``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from pathlib import Path
from typing import Any, Optional

from .config import (
    TokaMakerConfig,
    TokaMakerEvolutionResult,
    TokaMakerResult,
    TokaMakerStabilityResult,
    TokaMakerStepRecord,
)

_log = logging.getLogger(__name__)

SIDECAR_NAME = "tokamaker_result.json"
EVOLUTION_SIDECAR_NAME = "tokamaker_evolution.json"
STABILITY_SIDECAR_NAME = "tokamaker_stability.json"

# OFT 26.9 rounds to REAL4 and then writes E16.9. Use file units and no
# absolute tolerance: even a tiny nonzero derivative lost to zero must fail.
_EQDSK_RTOL = 2**-24 + 5e-9
_EQDSK_TRUNCATE = False
_LCFS_UNITS = {
    "SIMAG": "Wb/rad",
    "SIBRY": "Wb/rad",
    "PPRIME": "Pa/(Wb/rad)",
    "FFPRIM": "(T m)^2/(Wb/rad)",
}

# get_stats() keys surfaced as flat scalars when present in the sidecar.
_STATS_KEYS = (
    "Ip", "Ip_centroid", "kappa", "kappaU", "kappaL", "delta", "deltaU", "deltaL",
    "R_geo", "a_geo", "vol", "q_0", "q_95", "P_ax", "P_max", "W_MHD", "beta_pol",
    "dflux", "tflux", "l_i", "beta_tor", "beta_n",
)


def _find_one(workdir: Path, patterns: list[str], last: bool = False) -> Optional[Path]:
    for pat in patterns:
        hits = sorted(workdir.glob(pat))
        if hits:
            return hits[-1] if last else hits[0]
    return None


def _lcfs_record(gfile: Path) -> Path:
    # The same filename can be written by static, evolution, scan or stability
    # runs. Keep its verdict beside the raw file, outside the legacy g* glob.
    return gfile.with_name(f".{gfile.name}.lcfs.json")


def _finite_number(value: Any) -> bool:
    # JSON booleans compare equal to 0 and 1. Oversized integers can overflow
    # math.isfinite's float conversion and are rejected by _usable_gfile.
    return type(value) in (int, float) and math.isfinite(value)


def _consistent_lcfs_validation(validation: Any) -> bool:
    """Replay the writer's checks in file units without parsing the export."""
    if not isinstance(validation, dict):
        return False
    version = validation.get("oft_version")
    if not isinstance(version, str) or not version.strip():
        return False
    for key in ("nr", "nz"):
        size = validation.get(key)
        if type(size) is not int or size < 2 or not math.isfinite(size):
            return False
    if not _finite_number(validation.get("lcfs_pad")):
        return False

    cocos = validation.get("writer_cocos")
    if type(cocos) is not int or cocos not in (2, 7) or validation.get("truncate_eq") is not _EQDSK_TRUNCATE:
        return False
    convention = validation.get("psi_convention")
    sample = validation.get("sample_psi_n")
    if type(convention) is not int or convention not in (0, 1):
        return False
    if not _finite_number(sample) or sample != 1 - convention:
        return False

    rtol, atol = validation.get("rtol"), validation.get("atol")
    if not _finite_number(rtol) or not 0 <= rtol <= _EQDSK_RTOL:
        return False
    if not _finite_number(atol) or atol != 0:
        return False
    comparisons = validation.get("comparisons")
    if not isinstance(comparisons, dict):
        return False
    for name, unit in _LCFS_UNITS.items():
        pair = comparisons.get(name)
        if not isinstance(pair, dict) or pair.get("unit") != unit:
            return False
        expected, observed = pair.get("expected"), pair.get("observed")
        if not _finite_number(expected) or not _finite_number(observed):
            return False
        if abs(observed - expected) > rtol * abs(expected):
            return False
    return all(comparisons["SIMAG"][key] != comparisons["SIBRY"][key] for key in ("expected", "observed"))


class _DuplicateJSONKeyError(ValueError):
    """A JSON object repeated a key, so no single reading of it is trustworthy."""


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build one JSON object, refusing any key repeated within that object."""
    record: dict[str, Any] = {}
    for key, value in pairs:
        if key in record:
            raise _DuplicateJSONKeyError(f"duplicate JSON key {key!r}")
        record[key] = value
    return record


def _usable_gfile(gfile: Path | None, require_validation: bool, run: dict[str, Any]) -> bool:
    """Check the run, current verdict and file contents before parsing or reuse."""
    if gfile is None or not gfile.is_file():
        return False
    # A later producer can replace both the file and its verdict. Older checked
    # runs without their own digest cannot establish which bytes they exported.
    bound = require_validation or "gfile_sha256" in run
    record = _lcfs_record(gfile)
    if not record.exists():
        return not bound
    try:
        # A later duplicate must not hide an earlier rejection or comparison.
        verdict = json.loads(record.read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicate_keys)
        if not isinstance(verdict, dict) or verdict.get("accepted") is not True:
            return False
        digest = verdict.get("sha256")
        if bound and run.get("gfile_sha256") != digest:
            return False
        # Legacy verdicts have only an acceptance flag and digest.
        if "validation" in verdict and not _consistent_lcfs_validation(verdict["validation"]):
            return False
        return isinstance(digest, str) and digest == hashlib.sha256(gfile.read_bytes()).hexdigest()
    except (OSError, ValueError, OverflowError) as exc:
        _log.warning("Could not verify LCFS export %s: %s", gfile, exc)
        return False


def _collect_gfile(
    base: Path, record: dict[str, Any], config: Optional[TokaMakerConfig], *, stability=False
) -> Optional[Path]:
    """A recorded null means no export. Only legacy runs need discovery."""
    required = bool(record.get("eqdsk_validate_lcfs") or (config and config.eqdsk_validate_lcfs))
    if "gfile" in record:
        name = record["gfile"]
        if not isinstance(name, str) or not name or Path(name).name != name:
            return None
        gfile = base / name
    elif not stability and (record.get("converged") is False or record.get("error")):
        # A failed legacy static run may have left an older export in place.
        return None
    elif required or any(base.glob(".g*.lcfs.json")):
        # No run-specific selection. A glob could pick another run's export.
        return None
    else:
        patterns = ["g[0-9]*.[0-9]*"] if stability else ["g[0-9]*.[0-9]*", "g[0-9]*"]
        gfile = _find_one(base, patterns, last=not stability)
    return gfile if _usable_gfile(gfile, required, record) else None


def _parse_gfile(gfile: Path):
    """Parse one g-file into ``(geqdsk_tuple, ods, error_message)`` best-effort."""
    try:
        from vaft.data.eqdsk import read_geqdsk

        parsed = read_geqdsk(gfile)
        return (parsed,), parsed.to_omas(ods=None, time_index=0), None
    except Exception as exc:
        _log.warning("Could not parse TokaMaker g-file %s: %s", gfile, exc)
        return (), None, f"{gfile.name}: {exc}"


def parse_stats_sidecar(path: Path) -> dict[str, Any]:
    """Flatten the ``tokamaker_result.json`` sidecar into a scalar dict.

    ``stats`` entries listed in ``_STATS_KEYS`` are promoted to top-level keys;
    coil currents, targets, target diagnostics and run metadata keep their own keys.
    """
    return _flatten_stats(_read_stats_sidecar(path))


def _read_stats_sidecar(path: Path) -> Any:
    # A later duplicate must not hide an earlier failure, digest or gfile name.
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicate_keys)


def _flatten_stats(payload: dict[str, Any]) -> dict[str, Any]:
    scalars: dict[str, Any] = {}
    stats = payload.get("stats") or {}
    for key in _STATS_KEYS:
        if key in stats:
            scalars[key] = stats[key]
    for key in ("converged", "free_boundary", "profile_mode", "source_profiles", "shape_refinement",
                "shape_constraints_cleared", "coil_currents_A", "targets", "target_diagnostics", "f0", "cocos",
                "o_point", "diverted", "lim_point", "active_x_point", "native_active_x_points_m",
                "gs_converged", "native_x_flux_tolerance_fraction", "native_x_points_reason", "native_all_x_points",
                "lcfs_inside_wall", "lcfs_wall_excursion_m",
                "vessel_currents_A", "vessel_current_total_A", "error", "shot", "time_s",
                "gfile", "gfile_sha256", "eqdsk_validate_lcfs"):
        if key in payload:
            # Frozen gs_converged records only the native solve outcome (null if
            # skipped, false if it raised, true if it returned), regardless of
            # later checks. Older sidecars leave it absent.
            scalars[key] = payload[key]
    return scalars


def collect_tokamaker_outputs(
    workdir: str | Path, config: Optional[TokaMakerConfig] = None
) -> TokaMakerResult:
    """Collect TokaMaker output files from a working directory and parse them.

    The g-file is converted to an ODS equilibrium subtree via
    ``vaft.data.eqdsk.read_geqdsk(...).to_omas()``; the JSON sidecar is
    flattened into ``TokaMakerResult.scalars``.

    Parsing is best-effort. Failures are recorded under the ``_geqdsk_error``
    and ``_parse_error`` keys of ``TokaMakerResult.scalars`` instead of
    raising.

    Direct collection sets ``returncode=None``, so ``ok=False`` is not a
    solve verdict. An ODS can coexist with ``scalars["_parse_error"]``, and
    convergence and target diagnostics may then be missing. A parsed
    equilibrium alone establishes neither convergence nor target acceptance.

    A decoded sidecar object still governs g-file selection when stats
    flattening fails. Duplicate JSON keys block g-file discovery. Unreadable
    or non-object records may allow legacy discovery, subject to validation
    safeguards.
    """
    base = Path(workdir).expanduser()

    stats_file = _find_one(base, [SIDECAR_NAME])
    mesh_file = _find_one(base, ["vest_gs_mesh_*.h5"])
    logs = tuple(sorted(p for p in base.glob("*.log") if p.is_file()))

    scalars: dict[str, Any] = {}
    run: dict[str, Any] = {}
    ambiguous = False
    if stats_file is not None:
        try:
            payload = _read_stats_sidecar(stats_file)
            # Keep run metadata even when malformed stats prevent flattening.
            if isinstance(payload, dict):
                run = payload
            scalars = _flatten_stats(payload)
        except Exception as exc:
            scalars = {"_parse_error": f"{stats_file.name}: {exc}"}
            ambiguous = isinstance(exc, _DuplicateJSONKeyError)
            _log.warning("Could not parse TokaMaker sidecar %s: %s", stats_file, exc)

    # An ambiguous run record must not fall back to legacy g-file discovery.
    gfile = None if ambiguous else _collect_gfile(base, run, config)
    geqdsk: tuple[Any, ...] = ()
    ods = None
    if gfile is not None:
        geqdsk, ods, geqdsk_error = _parse_gfile(gfile)
        if geqdsk_error is not None:
            scalars["_geqdsk_error"] = geqdsk_error

    return TokaMakerResult(
        returncode=None,
        workdir=base,
        gfile=gfile,
        stats_file=stats_file,
        mesh_file=mesh_file,
        logs=logs,
        geqdsk=geqdsk,
        ods=ods,
        scalars=scalars,
    )


def _merge_equilibrium(gfiles, times):
    """Best-effort multi-slice equilibrium merge via the standard mapping.

    Returns ``(ods_or_None, error_message)``. Explicit ``times`` [s] are
    passed so the merge never depends on millisecond rounding of filenames.
    """
    if not gfiles:
        return None, ""
    try:
        from omas import ODS

        from vaft.machine_mapping.equilibrium import equilibrium as merge_equilibrium

        ods = ODS(consistency_check=False)
        merge_equilibrium(ods, [str(path) for path in gfiles], options={"times": list(times)})
        return ods, ""
    except Exception as exc:
        _log.warning("Could not merge TokaMaker g-files into an equilibrium IDS: %s", exc)
        return None, str(exc)


def collect_tokamaker_evolution_outputs(
    workdir: str | Path, config: Optional[TokaMakerConfig] = None
) -> TokaMakerEvolutionResult:
    """Rebuild an evolution result from a working directory (collect-only).

    Parses ``tokamaker_evolution.json`` back into step records, re-resolves
    the per-slice g-file paths, and re-merges the multi-slice equilibrium IDS
    best-effort (failures land in ``scalars['_merge_error']``/``'_parse_error'``).
    """
    base = Path(workdir).expanduser()
    sidecar_file = _find_one(base, [EVOLUTION_SIDECAR_NAME])
    mesh_file = _find_one(base, ["vest_gs_mesh_*.h5"])

    records: list[TokaMakerStepRecord] = []
    times: tuple[float, ...] = ()
    scalars: dict[str, Any] = {}
    vacuum = False
    if sidecar_file is not None:
        try:
            payload = json.loads(sidecar_file.read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicate_keys)
            times = tuple(float(t) for t in payload.get("times", ()))
            vacuum = bool(payload.get("vacuum", False))
            required = bool(payload.get("eqdsk_validate_lcfs") or (config and config.eqdsk_validate_lcfs))
            for entry in payload.get("steps", ()):
                gfile_name = entry.get("gfile")
                gfile = base / gfile_name if gfile_name else None
                records.append(TokaMakerStepRecord(
                    index=int(entry["index"]),
                    time=float(entry["time"]),
                    converged=bool(entry["converged"]),
                    error=str(entry.get("error", "")),
                    gfile=gfile if _usable_gfile(gfile, required, entry) else None,
                    stats=entry.get("stats", {}),
                    coil_currents_A=entry.get("coil_currents_A", {}),
                    vessel_currents_A=entry.get("vessel_currents_A", {}),
                    probe_fields=entry.get("probe_fields", {}),
                ))
        except Exception as exc:
            if isinstance(exc, _DuplicateJSONKeyError):
                # Nothing from an ambiguous record may reach the merge.
                records, times, vacuum = [], (), False
            scalars["_parse_error"] = f"{sidecar_file.name}: {exc}"
            _log.warning("Could not parse evolution sidecar %s: %s", sidecar_file, exc)

    gfiles = tuple(rec.gfile for rec in records if rec.gfile is not None)
    gtimes = tuple(rec.time for rec in records if rec.gfile is not None)
    ods, merge_error = _merge_equilibrium(gfiles, gtimes)
    if merge_error:
        scalars["_merge_error"] = merge_error

    scalars.setdefault("n_steps", len(records))
    scalars.setdefault("n_failed", sum(1 for rec in records if not rec.converged))
    scalars.setdefault("vacuum", vacuum)

    return TokaMakerEvolutionResult(
        returncode=None,
        workdir=base,
        times=times,
        steps=tuple(records),
        gfiles=gfiles,
        sidecar_file=sidecar_file,
        mesh_file=mesh_file,
        ods=ods,
        scalars=scalars,
    )


def collect_tokamaker_stability_outputs(
    workdir: str | Path, config: Optional[TokaMakerConfig] = None
) -> TokaMakerStabilityResult:
    """Rebuild a stability result from the sidecar and .npz files (collect-only)."""
    base = Path(workdir).expanduser()
    stats_file = _find_one(base, [STABILITY_SIDECAR_NAME])
    eig_file = _find_one(base, ["tokamaker_eig_td.npz", "tokamaker_eig_wall.npz"])
    vertical = {}

    tau_wall: tuple[float, ...] = ()
    gamma = None
    scalars: dict[str, Any] = {}
    ambiguous = False
    if stats_file is not None:
        try:
            payload = json.loads(stats_file.read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicate_keys)
            wall = payload.get("wall", {})
            if isinstance(payload.get("vertical"), dict):
                vertical = payload["vertical"]
            if "gs_converged" in vertical:
                scalars["gs_converged"] = vertical["gs_converged"]
            tau_wall = tuple(float(t) for t in wall.get("tau_wall_s", ()))
            if tau_wall:
                scalars["tau_wall_s"] = list(tau_wall)
                scalars["tau_wall_max_s"] = tau_wall[0]
            if vertical.get("gamma_s") is not None:
                gamma = float(vertical["gamma_s"])
                scalars["gamma_s"] = gamma
                scalars["stable"] = gamma <= 0.0
            for section in (wall, vertical):
                if section.get("error"):
                    scalars.setdefault("_errors", []).append(section["error"])
        except Exception as exc:
            if isinstance(exc, _DuplicateJSONKeyError):
                ambiguous, vertical, tau_wall, gamma, scalars = True, {}, (), None, {}
            scalars["_parse_error"] = f"{stats_file.name}: {exc}"
            _log.warning("Could not parse stability sidecar %s: %s", stats_file, exc)

    # An ambiguous run record must not fall back to legacy g-file discovery.
    gfile = None if ambiguous else _collect_gfile(base, vertical, config, stability=True)
    return TokaMakerStabilityResult(
        returncode=None,
        workdir=base,
        tau_wall_s=tau_wall,
        gamma_s=gamma,
        eig_file=eig_file,
        stats_file=stats_file,
        gfile=gfile,
        scalars=scalars,
    )


__all__ = [
    "EVOLUTION_SIDECAR_NAME",
    "SIDECAR_NAME",
    "STABILITY_SIDECAR_NAME",
    "parse_stats_sidecar",
    "collect_tokamaker_outputs",
    "collect_tokamaker_evolution_outputs",
    "collect_tokamaker_stability_outputs",
]
