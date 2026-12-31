"""Free-boundary PF-coil-current scans with TokaMaker.

A TokaMaker-only realization of the free-boundary scan contract, mirroring the
fixed-boundary CHEASE scan conventions (:mod:`vaft.code.chease_scan`: control axes, case status
taxonomy, atomic scan/case manifests with config and mesh hashes, continuation with
explicit break marking) without sharing code yet — the common core is deferred
until both implementations are mature.

    scan(ods,
         controls={"PF6": {"offset_A": [-400, -200, 0, 200]},
                   "PF5_L": {"scale": [1.0, 1.2, 1.4]}},
         mode="product",              # or "zip" for a current trajectory
         hold=("ip", "profile_shape"),
         continuation=True,
         config=TokaMakerConfig(shot=..., time=..., include_vessel=..., ...),
         workdir="fb_scan").run(resume=True)

Every case records BOTH the commanded coil currents (baseline measured
currents with the control applied) and the materialized ones reported by the
solver, all prescribed targets, the requested holds, achieved global quantities,
the scan-grade topology classification of the solved equilibrium (limited / near-null /
single-null / double-null / ambiguous, X-points, dRsep, limiter contact), and
discontinuity flags relative to the previous converged case. Failed and
non-converged cases stay visible in the manifests; nothing is bridged.

Resume requires the full resolved limiter digest for both the LCFS wall check
and optional neck points. Legacy cases without it are solved again once.
Matching mesh and limiter digests does not verify mesh compatibility with the wall.

Continuation warm-starts each case from the previous converged case's flux
state inside ONE TokaMaker instance. After a failure the solver restores the
last converged state. If capture or restoration fails, the next case records
a continuation break and cold-starts. ``continuation=False`` cold-starts
every case from ``init_psi`` for branch comparison. ``refine_on_failure=N``
inserts up to N bisection steps between the last converged and a failed
commanded state before giving up on that case.
"""

from __future__ import annotations

import hashlib
import json
import logging
import numbers
import os
import pathlib
import re
import stat
import tempfile
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from numbers import Integral, Real
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional, Sequence

import numpy as np

from ._oft import get_oft_env, import_oft
from .config import TokaMakerConfig, TokaMakerInputs
from .inputs import prepare_tokamaker_inputs
from .mesh import build_tokamaker_mesh
from .outputs import _reject_duplicate_keys, _usable_gfile
from .runner import (
    _apply_profiles,
    _apply_vsc,
    _configure_tokamaker,
    _json_safe,
    _save_eqdsk,
    _wall_check,
)
from .topology import ScanTopology, TopologyReport, classify_boundary

if TYPE_CHECKING:
    from .profiles import TokaMakerProfiles

_log = logging.getLogger(__name__)

SCAN_MANIFEST_NAME = "scan_manifest.json"
CASE_MANIFEST_NAME = "case_manifest.json"
CASE_EXPORT_MARKER = ".export_in_progress"
SCAN_SCHEMA_VERSION = 1

CONTROL_MODES = ("absolute_A", "offset_A", "scale")
HOLDABLE = ("ip", "profile_shape", "pax", "axis_position")

_NOT_CONVERGED_MARKERS = ("maxits", "matrix solve", "converge")


class CaseStatus(str, Enum):
    PENDING = "pending"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    NOT_CONVERGED = "not_converged"
    SKIPPED = "skipped"


@dataclass(frozen=True)
class CoilControl:
    """One scan axis: a coil set varied in one mode."""

    coil: str
    mode: str                                # absolute_A | offset_A | scale
    values: tuple[float, ...]

    def apply(self, baseline_A: float, value: float) -> float:
        if self.mode == "absolute_A":
            return float(value)
        if self.mode == "offset_A":
            return float(baseline_A + value)
        return float(baseline_A * value)


@dataclass(frozen=True)
class ScanCase:
    case_id: str
    index: int
    requested: Mapping[str, Mapping[str, float]]     # {coil: {mode: value}}
    commanded: Mapping[str, float]                   # full {coil_set: A}
    workdir: Path
    config: TokaMakerConfig
    config_sha: str


@dataclass
class FreeBoundaryCaseResult:
    case_id: str
    index: int
    status: CaseStatus
    requested: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    commanded_currents: Mapping[str, float] = field(default_factory=dict)
    materialized_currents: Mapping[str, float] = field(default_factory=dict)
    held: Mapping[str, Any] = field(default_factory=dict)
    achieved: Mapping[str, Any] = field(default_factory=dict)    # solver stats
    topology: Optional[Mapping[str, Any]] = None                 # TopologyReport.to_dict()
    solver_x_points: tuple[tuple[float, float], ...] = ()
    solver_diverted: Optional[bool] = None
    discontinuity: Mapping[str, Any] = field(default_factory=dict)
    continuation_from: Optional[str] = None
    continuation_break: bool = False
    refinement_history: tuple[Mapping[str, Any], ...] = ()
    gfile: Optional[Path] = None
    manifest: Optional[Path] = None
    error: str = ""
    report: Optional[TopologyReport] = field(default=None, repr=False, compare=False)

    @property
    def ok(self) -> bool:
        return self.status is CaseStatus.SUCCEEDED

    def _set_topology(self, report: TopologyReport) -> None:
        """Keep the live report and manifest consistent before computing jumps."""
        if report.d_r_sep is not None and not np.isfinite(report.d_r_sep):
            report = replace(report, d_r_sep=None)
        self.report = report
        self.topology = report.to_dict()


@dataclass
class FreeBoundaryScanResult:
    workdir: Path
    cases: tuple[FreeBoundaryCaseResult, ...]
    manifest: Path

    @property
    def succeeded(self) -> tuple[FreeBoundaryCaseResult, ...]:
        return tuple(case for case in self.cases if case.ok)

    @property
    def failed(self) -> tuple[FreeBoundaryCaseResult, ...]:
        return tuple(case for case in self.cases if not case.ok)


# --------------------------------------------------------------------------- #
#  Helpers
# --------------------------------------------------------------------------- #
def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_json_safe(dict(payload)), indent=2, sort_keys=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return path


def _config_sha(config: TokaMakerConfig) -> str:
    # NOTE: the sha covers the resolved per-case config INCLUDING its
    # workdir/mesh_file paths, so moving or renaming a scan directory (or
    # switching between relative and absolute workdir spellings) invalidates
    # resume and re-solves the affected cases.
    fields = asdict(config)
    # Preserve pre-validation scan keys, but never resume an unchecked case
    # when the caller requires LCFS validation.
    if not config.eqdsk_validate_lcfs:
        del fields["eqdsk_validate_lcfs"]
    payload = json.dumps(
        _json_safe(fields), sort_keys=True, separators=(",", ":"), default=str
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _mesh_sha256(path: Path) -> str:
    """Hash the mesh bytes once per scan invocation, even when the path is unchanged."""
    digest = hashlib.sha256()
    with path.open("rb") as mesh:
        while chunk := mesh.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _limiter_sha256(limiter: Any) -> str | None:
    """Hash every ordered (R, Z) pair as little-endian float64 without rounding."""
    points = np.array(limiter, dtype="<f8", copy=True)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        return None
    if not np.isfinite(points).all():
        return None
    points[points == 0] = 0.0  # Normalize signed zero only on the copy.
    return hashlib.sha256(points.tobytes()).hexdigest()


def _valid_f0(value: Any) -> bool:
    # JSON booleans compare equal to 0 and 1 in Python.
    if isinstance(value, (int, np.integer)):
        return not isinstance(value, bool) and value != 0
    return isinstance(value, (float, np.floating)) and np.isfinite(value) and value != 0


def _capture_psi(mygs, case_id: str):
    """Return a restorable flux snapshot without changing the solve outcome."""
    try:
        psi = mygs.get_psi(False)
    except Exception:
        logging.getLogger(__name__).warning(
            "Could not capture flux for case %s", case_id, exc_info=True,
        )
        return None
    if psi is None:
        _log.warning("No flux snapshot returned for case %s", case_id)
    return psi


def _finite_json_number(value: Any) -> bool:
    try:
        return type(value) in (int, float) and np.isfinite(float(value))
    except OverflowError:
        return False


def _matches_prescription(recorded: Any, expected: Any) -> bool:
    """Compare nested JSON dicts (holds, targets, discontinuity flags) without
    treating JSON booleans as numbers; compatible numbers still compare equal."""
    if isinstance(expected, dict):
        return (
            isinstance(recorded, dict)
            and recorded.keys() == expected.keys()
            and all(_matches_prescription(recorded[k], v) for k, v in expected.items())
        )
    if isinstance(recorded, bool) or isinstance(expected, bool):
        return recorded is expected
    return recorded == expected


def _checked_materialized_currents(
    currents: Any, commanded: Mapping[str, float]
) -> dict[str, float]:
    """Check every circuit and snapshot the solver's actual currents for JSON."""
    if not isinstance(currents, Mapping) or not commanded.keys() <= currents.keys():
        raise ValueError("materialized currents must map every commanded coil to a current")
    checked = {}
    for name, value in currents.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("materialized currents require nonblank circuit names")
        # NumPy registers timedelta64 as an integer despite its time units.
        if not isinstance(value, Real) or isinstance(value, (bool, np.timedelta64)):
            raise TypeError(f"invalid materialized current for {name}")
        number = int(value) if isinstance(value, Integral) else float(value)
        if not _finite_json_number(number):
            raise ValueError(f"nonfinite materialized current for {name}")
        checked[name] = number
    return checked


def _blank_success_error(error: Any) -> bool:
    """Whether a success record's error is absent: only None or exactly ""."""
    # Falsy non-strings such as false, 0, [] or {} and whitespace are contradictory.
    return error is None or (type(error) is str and error == "")


def _valid_refinement_history(history: Any, case: ScanCase, continuation: bool) -> bool:
    """Check recorded attempts against a successful case, independent of today's budget."""
    if not isinstance(history, list):
        return False
    if not history:
        return True
    if not continuation or case.index == 0:
        return False

    complete = True
    for index, attempt in enumerate(history):
        if not isinstance(attempt, dict):
            return False
        if "step" in attempt and (type(attempt["step"]) is not int or attempt["step"] < 1):
            return False
        retry = attempt.get("target_retry", False)
        if type(retry) is not bool:
            return False
        if "converged" in attempt:
            if type(attempt["converged"]) is not bool:
                return False
            # A converged attempt cannot also have failed; failed ones keep any error.
            if attempt["converged"] and not _blank_success_error(attempt.get("error")):
                return False
            # A converged target ends refinement immediately, even in a sparse log.
            if retry and attempt["converged"] != (index == len(history) - 1):
                return False
        if "commanded" in attempt:
            currents = attempt["commanded"]
            if not isinstance(currents, dict) or currents.keys() != case.commanded.keys():
                return False
            if not all(map(_finite_json_number, currents.values())):
                return False
            if retry and currents != case.commanded:
                return False
        if not {"step", "commanded", "converged"} <= attempt.keys():
            complete = False

    # Only complete logs establish the midpoint/retry sequence in _refine_toward.
    if not complete:
        return True
    step = 1
    expect_retry = False
    for attempt in history:
        retry = attempt.get("target_retry", False)
        if attempt["step"] != step or retry != expect_retry:
            return False
        if retry and attempt["converged"]:
            return True  # Already checked that this is the final attempt.
        expect_retry = attempt["converged"]
        if not expect_retry:
            step += 1
    return False


def _valid_result_fields(payload: Mapping[str, Any], commanded: Mapping[str, float]) -> bool:
    """Check the structures used by reload and discontinuity refresh."""
    # A succeeded record cannot carry a top-level error. Missing, null and the
    # empty string written by successful runs stay compatible; any other value,
    # including falsy non-strings such as false, 0, [] or {}, is contradictory.
    if not _blank_success_error(payload.get("error")):
        return False
    for key in ("achieved", "discontinuity"):
        if not isinstance(payload.get(key, {}), dict):
            return False
    # Missing or null Ip is a legacy unavailable diagnostic. The writer and legacy
    # runner also record non-finite float diagnostics (NaN/+-inf) as unavailable, so
    # any float is accepted; every other type must be a finite JSON number, which
    # rejects booleans, strings, containers, and integers too large for a float.
    ip = payload.get("achieved", {}).get("Ip")
    if ip is not None and type(ip) is not float and not _finite_json_number(ip):
        return False
    if "materialized_currents_A" in payload:
        try:
            _checked_materialized_currents(payload["materialized_currents_A"], commanded)
        except (TypeError, ValueError):
            return False

    topology = payload.get("topology")
    if topology is not None:
        if not isinstance(topology, dict):
            return False
        drsep = topology.get("d_r_sep")
        if drsep is not None and not _finite_json_number(drsep):
            return False
        # Check the type before set membership so unhashable tags cannot raise.
        tag = topology.get("topology")
        if tag is not None and (
            type(tag) is not str or tag not in {item.value for item in ScanTopology}
        ):
            return False

    diverted = payload.get("solver_diverted")
    if diverted is not None and type(diverted) is not bool:
        return False

    points = payload.get("solver_x_points", [])
    return isinstance(points, list) and all(
        isinstance(point, list) and len(point) == 2 and all(map(_finite_json_number, point))
        for point in points
    )


def _profile_shape(
    config: TokaMakerConfig, profiles: Optional[TokaMakerProfiles]
) -> dict[str, Any]:
    """Identify the prescribed shape independently of the amplitude targets."""
    if profiles is None:
        return {
            "alpha_f_a": config.alpha_f_a, "alpha_f_b": config.alpha_f_b,
            "alpha_p_a": config.alpha_p_a, "alpha_p_b": config.alpha_p_b,
        }

    # Hash the resolved axis-to-edge grid and both native derivative tables,
    # so equivalent explicit and converted equilibrium tables share an ID.
    derivatives = "native_per_radian"
    tables = profiles.solver_tables()
    for table in tables.values():
        for key in ("x", "y"):
            values = table[key]
            # Canonicalize signed zero only in the digest, never in solver inputs.
            table[key] = np.where(values == 0, 0.0, values)
    payload = json.dumps(
        {"derivatives": derivatives, "tables": _json_safe(tables)},
        sort_keys=True, separators=(",", ":"),
    )
    return {
        "profile_mode": config.profile_mode,
        "derivatives": derivatives,
        "npoints": len(profiles.psi_n),
        "table_sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
    }


def _value_slug(value: float) -> str:
    return re.sub(r"[^0-9a-zA-Z+.-]", "", f"{value:g}").replace("+", "")


def _coerce_scan_scalar(raw: Any, label: str, *, threshold: bool = False) -> float:
    """Coerce real scalars. An absolute command can replace a nonfinite baseline."""
    seen: set[int] = set()
    while isinstance(raw, np.ndarray):
        if id(raw) in seen:
            raise ValueError(f"{label} must not be a cyclic object array")
        seen.add(id(raw))
        if raw.ndim != 0 or np.ma.is_masked(raw):
            raise ValueError(f"{label} must be an unmasked scalar")
        raw = raw[()]
        if threshold:
            break  # nested ndarray thresholds stay rejected as non-numeric
    if isinstance(raw, (bool, np.bool_)):
        raise ValueError(f"{label} must not be a boolean")  # noqa: TRY004
    if isinstance(raw, (np.datetime64, np.timedelta64)):
        raise ValueError(f"{label} must not be a datetime or timedelta")  # noqa: TRY004
    if isinstance(raw, (complex, np.complexfloating)):
        raise ValueError(f"{label} must be real")  # noqa: TRY004
    if threshold and not isinstance(raw, numbers.Number):
        raise ValueError(f"{label} must be numeric")
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be representable as a finite float") from exc
    if threshold and (not np.isfinite(value) or value < 0):
        raise ValueError(f"{label} must be finite and nonnegative")
    return value


def _parse_explicit_currents(currents: Mapping[str, float]) -> dict[str, float]:
    if not isinstance(currents, Mapping):
        raise ValueError("config.coil_currents must be a mapping")  # noqa: TRY004
    normalized = {}
    for name, raw in currents.items():
        coil = str(name).upper()
        if coil in normalized:
            raise ValueError(f"Duplicate coil {coil!r} in config.coil_currents")
        normalized[coil] = _coerce_scan_scalar(raw, f"config.coil_currents[{coil!r}]")
    return normalized


def _case_id(index: int, requested: Mapping[str, Mapping[str, float]]) -> str:
    parts = [
        f"{coil}_{mode.split('_')[0]}_{_value_slug(value)}"
        for coil, spec in sorted(requested.items())
        for mode, value in spec.items()
    ]
    return f"case_{index:03d}_" + "-".join(parts) if parts else f"case_{index:03d}"


def _valid_checked_gfile_name(name: object) -> bool:
    """Reject path separators and drive prefixes even on POSIX."""
    return (
        isinstance(name, str)
        and name not in ("", ".", "..")
        and "\x00" not in name
        and pathlib.PureWindowsPath(name).name == name
    )


def _load_case_manifest(manifest: Path) -> Any:
    """Parse a case manifest; contradictory duplicate keys make it malformed."""
    return json.loads(
        manifest.read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicate_keys
    )


def _gs_allows_success(record: Mapping[str, Any]) -> bool:
    """Legacy manifests omit the flag. An explicit value must be JSON true."""
    return record.get("gs_converged", True) is True


def _checked_export_usable(manifest: Path, record: dict[str, Any]) -> bool:
    """Verify a successful case's own export without restoring solver state."""
    name = record.get("gfile")
    if not _valid_checked_gfile_name(name):
        return False
    return _usable_gfile(manifest.parent / name, require_validation=True, run=record)


def _preview_success_usable(manifest: Path, validate_lcfs: bool) -> bool:
    try:
        record = _load_case_manifest(manifest)
        if not isinstance(record, dict) or record.get("status") != CaseStatus.SUCCEEDED.value:
            return False
        if not _gs_allows_success(record):
            return False
        return not validate_lcfs or _checked_export_usable(manifest, record)
    except (OSError, ValueError):
        return False


def _parse_controls(controls: Mapping[str, Mapping[str, Sequence[float]]]) -> tuple[CoilControl, ...]:
    axes = []
    seen = set()
    for coil, spec in controls.items():
        coil = str(coil).upper()
        if coil in seen:
            raise ValueError(f"Duplicate control axis for coil {coil!r}")
        seen.add(coil)
        if not isinstance(spec, Mapping) or len(spec) != 1:
            raise ValueError(
                f"Control for coil {coil!r} must be a single-entry mapping "
                f"{{mode: values}} with mode in {CONTROL_MODES}; got {spec!r}"
            )
        (mode, values), = spec.items()
        if mode not in CONTROL_MODES:
            raise ValueError(
                f"Unknown control mode {mode!r} for coil {coil!r}; "
                f"valid modes: {', '.join(CONTROL_MODES)}"
            )
        if isinstance(values, (str, bytes, bytearray, memoryview, Mapping)):
            raise ValueError(  # noqa: TRY004 - scan validation consistently raises ValueError
                f"Control for coil {coil!r} cannot use text, bytes or a mapping as values"
            )
        try:
            iterator = iter(values)
        except TypeError as exc:
            raise ValueError(f"Control for coil {coil!r} requires an iterable of values") from exc
        parsed = []
        for index, raw in enumerate(iterator):
            label = f"Control {mode}[{index}] for coil {coil!r}"
            value = _coerce_scan_scalar(raw, label)
            if not np.isfinite(value):
                raise ValueError(f"{label} must be finite")
            parsed.append(value)
        if not parsed:
            raise ValueError(f"Control for coil {coil!r} has no values")
        axes.append(CoilControl(coil=coil, mode=mode, values=tuple(parsed)))
    if not axes:
        raise ValueError("At least one coil control is required")
    return tuple(sorted(axes, key=lambda axis: axis.coil))


def _midpoint(left: float, right: float) -> float:
    """Midpoint of two currents without overflowing finite endpoints.

    The ordinary ``0.5 * (left + right)`` is kept whenever the sum is finite
    (exact for equal subnormals and opposite extremes); half-left plus
    half-right is used only when that sum of finite endpoints overflows.
    """
    total = left + right
    if np.isfinite(total) or not (np.isfinite(left) and np.isfinite(right)):
        return 0.5 * total
    return 0.5 * left + 0.5 * right


def _status_for_error(exc: Exception) -> CaseStatus:
    # matched on the message alone: TokaMaker raises ValueError for solver
    # non-convergence today, but the distinction must survive a type change
    message = str(exc).lower()
    if any(m in message for m in _NOT_CONVERGED_MARKERS):
        return CaseStatus.NOT_CONVERGED
    return CaseStatus.FAILED


def _axis_of(stats: Mapping[str, Any]) -> Optional[tuple[float, float]]:
    centroid = stats.get("Ip_centroid")
    if centroid is not None:
        try:
            return float(centroid[0]), float(centroid[1])
        except Exception:
            pass
    return None


# --------------------------------------------------------------------------- #
#  Scan object
# --------------------------------------------------------------------------- #
class FreeBoundaryScan:
    """Materialized scan: inspect ``.cases``, then ``.run()`` or ``.dry_run()``.

    Resume re-solves legacy cases missing ``mesh_sha256`` or a boolean
    ``continuation`` request once. A cold start can occur in either mode.
    The mesh must remain unchanged throughout the run.
    """

    def __init__(
        self,
        ods: Any,
        *,
        axes: tuple[CoilControl, ...],
        mode: str,
        hold: tuple[str, ...],
        continuation: bool,
        refine_on_failure: int,
        jump_thresholds: Mapping[str, float],
        config: TokaMakerConfig,
        workdir: Path,
        classify_kwargs: Mapping[str, Any],
    ):
        self._ods = ods
        self.axes = axes
        self.mode = mode
        self.hold = hold
        self.continuation = continuation
        self.refine_on_failure = int(refine_on_failure)
        self.jump_thresholds = dict(jump_thresholds)
        self.workdir = workdir
        self.classify_kwargs = dict(classify_kwargs)
        for name, raw in self.jump_thresholds.items():
            if name in ("axis_m", "d_r_sep_m"):
                self.jump_thresholds[name] = _coerce_scan_scalar(raw, name, threshold=True)
        for name, raw in self.classify_kwargs.items():
            if name in ("active_tolerance", "near_null_band") or (
                name == "contact_tolerance" and raw is not None
            ):
                self.classify_kwargs[name] = _coerce_scan_scalar(raw, name, threshold=True)

        if config.vessel_currents:
            raise ValueError(
                "free-boundary scans do not support vessel_currents=True yet: a static "
                "scan point holds the wall current fixed while a coil changes (see #1535)."
            )
        # Baseline inputs at config.time: measured coil currents + prescribed targets.
        base_config = replace(config, workdir=workdir)
        if base_config.coil_currents is not None:
            base_config = replace(
                base_config, coil_currents=_parse_explicit_currents(base_config.coil_currents)
            )
        self.base_inputs: TokaMakerInputs = prepare_tokamaker_inputs(ods, base_config)
        self.baseline_currents: dict[str, float] = dict(self.base_inputs.coil_currents)
        for axis in self.axes:
            if axis.coil not in self.baseline_currents:
                raise ValueError(
                    f"Controlled coil {axis.coil!r} is not a coil set of this "
                    "machine model. Available sets: "
                    + ", ".join(sorted(self.baseline_currents))
                )
        from .profiles import profiles_for_config

        # The config still references caller-owned tables or equilibrium data.
        # Keep the detached native tables for every run, even without a shape hold.
        self._profiles = profiles_for_config(config)
        self.held: dict[str, Any] = self._resolve_hold(config)
        self.config = replace(config, mesh_file=self.base_inputs.mesh_file)
        self.cases: tuple[ScanCase, ...] = self._materialize_cases()

    def _resolve_hold(self, config: TokaMakerConfig) -> dict[str, Any]:
        """Record only requested prescriptions, without changing the solve.

        Profile normalization can add or remove targets. Use the same
        resolved arguments as ``_solve_currents``, before any solver output exists.
        """
        unknown = sorted(set(self.hold) - set(HOLDABLE))
        if unknown:
            raise ValueError(
                f"Unknown hold quantities: {', '.join(unknown)}. "
                f"Holdable: {', '.join(HOLDABLE)}"
            )
        targets = self.base_inputs.targets

        def active_target(key: str) -> Optional[float]:
            # OFT 26.9 gs_solve permits zero and negative vertical positions.
            lower_bound = -1e98 if key == "V0" else 0.0
            value = targets.get(key)
            if value is not None and np.isfinite(value) and value > lower_bound:
                return value
            return None

        held: dict[str, Any] = {}
        for name, key in (("ip", "Ip"), ("pax", "pax")):
            if name not in self.hold:
                continue
            if key not in targets:
                raise ValueError(
                    f"hold {name!r} requires a prescribed {key} target, which is "
                    f"absent after profile resolution (profile_mode={config.profile_mode!r}). "
                    f"Remove {name!r} from hold or choose a prescription that targets {key}."
                )
            value = active_target(key)
            if value is None:
                raise ValueError(
                    f"hold {name!r} requires a finite {key} target > 0, "
                    f"got {targets[key]!r}. Remove {name!r} from hold or set a positive target."
                )
            held[name] = value
        if "profile_shape" in self.hold:
            held["profile_shape"] = _profile_shape(config, self._profiles)
        if "axis_position" in self.hold:
            if "R0" not in targets and "V0" not in targets:
                raise ValueError(
                    "hold 'axis_position' requires r0_target and/or v0_target "
                    "to prescribe R0 or V0"
                )
            for key in ("R0", "V0"):
                value = targets.get(key)
                if value is not None and not np.isfinite(value):
                    raise ValueError(
                        f"hold 'axis_position' requires a finite {key} when provided, "
                        f"got {value!r}. Set {key.lower()}_target to a finite value "
                        "or remove 'axis_position' from hold."
                    )
            r0, v0 = active_target("R0"), active_target("V0")
            if r0 is None and v0 is None:
                raise ValueError(
                    "hold 'axis_position' requires a finite R0 > 0 or V0 > -1e98. "
                    "Set r0_target or v0_target accordingly, or remove 'axis_position' from hold."
                )
            held["axis_position"] = {"r0": r0, "v0": v0}
        return held

    def _materialize_cases(self) -> tuple[ScanCase, ...]:
        if self.mode == "product":
            import itertools

            combos = itertools.product(*[
                [(axis, value) for value in axis.values] for axis in self.axes
            ])
            points = [dict(combo) for combo in combos]
        elif self.mode == "zip":
            lengths = {len(axis.values) for axis in self.axes}
            if len(lengths) != 1:
                raise ValueError(
                    "mode='zip' requires every control to carry the same number "
                    f"of values; got lengths {sorted(len(a.values) for a in self.axes)}"
                )
            points = [
                {axis: axis.values[k] for axis in self.axes}
                for k in range(lengths.pop())
            ]
        else:
            raise ValueError(f"Unknown scan mode {self.mode!r}; use 'product' or 'zip'")

        cases = []
        for index, point in enumerate(points):
            requested = {
                axis.coil: {axis.mode: value} for axis, value in point.items()
            }
            commanded = dict(self.baseline_currents)
            for axis, value in point.items():
                commanded[axis.coil] = axis.apply(self.baseline_currents[axis.coil], value)
            for coil, current in commanded.items():
                if not np.isfinite(current):
                    raise ValueError(
                        f"Commanded current for coil {coil!r} in case {index} "
                        f"must be finite, got {current!r} A"
                    )
            case_id = _case_id(index, requested)
            case_dir = self.workdir / case_id
            case_config = replace(
                self.config, workdir=case_dir, coil_currents=dict(commanded)
            )
            cases.append(ScanCase(
                case_id=case_id,
                index=index,
                requested=requested,
                commanded=commanded,
                workdir=case_dir,
                config=case_config,
                config_sha=_config_sha(case_config),
            ))
        return tuple(cases)

    # ----------------------------------------------------------------- #
    def _scan_manifest_payload(self, statuses: Mapping[str, str]) -> dict[str, Any]:
        return {
            "schema_version": SCAN_SCHEMA_VERSION,
            "solver": "tokamaker",
            "shot": self.base_inputs.shot,
            "time": self.base_inputs.time,
            "mode": self.mode,
            "hold": list(self.hold),
            "held": self.held,
            "prescribed_targets": self.base_inputs.targets,
            "F0_T_m": self.base_inputs.f0,
            "continuation": self.continuation,
            "refine_on_failure": self.refine_on_failure,
            "jump_thresholds": self.jump_thresholds,
            # Finite absolute commands can replace a nonfinite baseline in every case.
            "baseline_currents_A": {
                coil: current if np.isfinite(current) else None
                for coil, current in self.baseline_currents.items()
            },
            "axes": [
                {"coil": axis.coil, "mode": axis.mode, "values": list(axis.values)}
                for axis in self.axes
            ],
            "cases": [
                {
                    "case_id": case.case_id,
                    "index": case.index,
                    "config_sha256": case.config_sha,
                    "status": statuses.get(case.case_id, CaseStatus.PENDING.value),
                }
                for case in self.cases
            ],
        }

    def _matches_case(
        self, case: ScanCase, payload: Any, mesh_sha256: str | None
    ) -> bool:
        if not isinstance(payload, dict):
            return False
        # An interrupted export may have replaced the g-file under the old manifest.
        if (case.workdir / CASE_EXPORT_MARKER).exists():
            return False

        # The config hash omits continuation, the hold selection and ODS-derived inputs.
        if payload.get("config_sha256") != case.config_sha:
            return False
        continuation = payload.get("continuation")
        if type(continuation) is not bool or continuation != self.continuation:
            return False

        # The original warm start can differ from today's discontinuity reference.
        parent = payload.get("continuation_from")
        broken = payload.get("continuation_break", False)
        if type(broken) is not bool or (broken and parent is not None):
            return False
        if (broken or parent is not None) and (not continuation or case.index == 0):
            return False
        if parent is not None:
            if not isinstance(parent, str) or not parent.strip():
                return False
            # Only generated IDs establish ordering. Compare decimal strings
            # without converting arbitrarily long manifest values to integers.
            match = re.match(r"case_([0-9]{3,})(?:_|\Z)", parent)
            if match:
                digits = match.group(1).lstrip("0") or "0"
                current = str(case.index)
                if (len(digits), digits) >= (len(current), current):
                    return False

        if not _matches_prescription(payload.get("held"), self.held):
            return False
        # The config pins only the mesh path. A missing mesh or digest proves nothing.
        if mesh_sha256 is None or payload.get("mesh_sha256") != mesh_sha256:
            return False
        # An explicit mesh can stay byte-identical while the ODS wall changes.
        limiter_sha256 = _limiter_sha256(self.base_inputs.geometry["limiter"])
        if limiter_sha256 is None or payload.get("limiter_sha256") != limiter_sha256:
            return False

        # Legacy records may omit these fields, but cannot contradict the scan.
        index = payload.get("index", case.index)
        if type(index) is not int or index != case.index:
            return False
        if payload.get("case_id", case.case_id) != case.case_id:
            return False
        requested = payload.get("requested", case.requested)
        commanded = payload.get("commanded_currents_A", case.commanded)
        if requested != case.requested or commanded != case.commanded:
            return False
        # JSON booleans can otherwise match zero or one in either mapping.
        if any(isinstance(v, bool) for spec in requested.values() for v in spec.values()):
            return False
        if any(isinstance(v, bool) for v in commanded.values()):
            return False

        # Only pinned values in the hashed config can fill legacy gaps.
        # A slice index takes precedence over time and depends on the ODS.
        base = self.base_inputs
        shot = payload.get("shot", case.config.shot)
        pinned_time = case.config.time if case.config.time_index is None else None
        time = payload.get("time", pinned_time)
        if isinstance(shot, bool) or not isinstance(shot, (int, np.integer)) or shot != base.shot:
            return False
        if isinstance(time, bool) or not isinstance(time, (int, float, np.integer, np.floating)):
            return False
        # Compare full seconds before checking the millisecond-rounded basename.
        if not np.isfinite(base.time) or time != base.time:
            return False
        if payload.get("status") == CaseStatus.SUCCEEDED.value:
            expected = f"g{base.shot:06d}.{round(base.time * 1000):05d}"
            if payload.get("gfile") != expected:
                return False
            try:
                gfile_stat = (case.workdir / expected).stat()
            except OSError:
                return False
            if not stat.S_ISREG(gfile_stat.st_mode) or gfile_stat.st_size <= 0:
                return False
            if not _valid_result_fields(payload, case.commanded):
                return False
            if not _valid_refinement_history(payload.get("refinement_history", []), case, continuation):
                return False

        # F0 is a signed setup input. Only a missing legacy field can fall
        # back to the explicit prescription covered by the matched config hash.
        if "F0_T_m" in payload:
            recorded_f0 = payload["F0_T_m"]
        elif case.config.f0 is not None:
            recorded_f0 = case.config.f0
        elif _valid_f0(case.config.bt0) and _valid_f0(case.config.major_r):
            recorded_f0 = float(case.config.bt0) * float(case.config.major_r)
        else:
            return False
        f0 = self.base_inputs.f0
        if not _valid_f0(recorded_f0) or not _valid_f0(f0) or recorded_f0 != f0:
            return False

        if "prescribed_targets" in payload:
            return _matches_prescription(payload["prescribed_targets"], self.base_inputs.targets)

        # Legacy cases can prove only the targets recorded in their holds.
        # Achieved values are solver outputs and cannot fill gaps here.
        held = payload["held"]
        axis = held.get("axis_position", {})
        recorded = {
            "Ip": held.get("ip"), "pax": held.get("pax"),
            "R0": axis.get("r0"), "V0": axis.get("v0"),
        }
        return {k: v for k, v in recorded.items() if v is not None} == self.base_inputs.targets

    def dry_run(self) -> FreeBoundaryScanResult:
        """Materialize case directories and manifests without solving.

        Report recorded status only for matching configurations, continuation
        mode, mesh content, resolved limiter, shot, time, holds, prescribed
        targets and F0. Preserve existing scan and case manifests, writing a
        separate preview when the scan manifest exists.
        """
        mesh = self.base_inputs.mesh_file
        mesh_sha256 = _mesh_sha256(mesh) if mesh.is_file() else None
        results = []
        statuses: dict[str, str] = {}
        for case in self.cases:
            manifest = case.workdir / CASE_MANIFEST_NAME
            status = CaseStatus.PENDING
            if manifest.is_file():
                try:
                    payload = _load_case_manifest(manifest)
                    if self._matches_case(case, payload, mesh_sha256):
                        status = CaseStatus(payload["status"])
                    else:
                        manifest = None
                except Exception:
                    manifest = None
            else:
                manifest = _write_json_atomic(
                    manifest, self._case_payload_base(case, CaseStatus.PENDING, mesh_sha256)
                )
            if (
                status is CaseStatus.SUCCEEDED
                and not _preview_success_usable(manifest, self.config.eqdsk_validate_lcfs)
            ):
                # Keep the original evidence on disk for resume and diagnostics.
                status = CaseStatus.PENDING
                manifest = None
            statuses[case.case_id] = status.value
            results.append(FreeBoundaryCaseResult(
                case_id=case.case_id, index=case.index, status=status,
                requested=case.requested, commanded_currents=case.commanded,
                held=self.held, manifest=manifest,
            ))
        manifest = self.workdir / SCAN_MANIFEST_NAME
        if manifest.exists():
            manifest = self.workdir / "dry_run_manifest.json"
        _write_json_atomic(manifest, self._scan_manifest_payload(statuses))
        return FreeBoundaryScanResult(self.workdir, tuple(results), manifest)

    def _case_payload_base(
        self, case: ScanCase, status: CaseStatus, mesh_sha256: str | None
    ) -> dict[str, Any]:
        return {
            "schema_version": SCAN_SCHEMA_VERSION,
            "case_id": case.case_id,
            "index": case.index,
            "status": status.value,
            "shot": self.base_inputs.shot,
            "time": self.base_inputs.time,
            "config_sha256": case.config_sha,
            "mesh_sha256": mesh_sha256,
            "limiter_sha256": _limiter_sha256(self.base_inputs.geometry["limiter"]),
            "continuation": self.continuation,
            "requested": case.requested,
            "commanded_currents_A": case.commanded,
            "held": self.held,
            "prescribed_targets": self.base_inputs.targets,
            "F0_T_m": self.base_inputs.f0,
        }

    def _resumable(
        self, case: ScanCase, mesh_sha256: str
    ) -> tuple[FreeBoundaryCaseResult, dict[str, Any]] | None:
        manifest = case.workdir / CASE_MANIFEST_NAME
        if not manifest.is_file():
            return None
        try:
            payload = _load_case_manifest(manifest)
        except Exception:
            return None
        if not self._matches_case(case, payload, mesh_sha256):
            return None
        if payload.get("status") != CaseStatus.SUCCEEDED.value:
            return None
        gfile_name = payload.get("gfile")
        if not _gs_allows_success(payload):
            return None
        if self.config.eqdsk_validate_lcfs and not _valid_checked_gfile_name(gfile_name):
            return None
        gfile = case.workdir / gfile_name if gfile_name else None
        if not _usable_gfile(gfile, self.config.eqdsk_validate_lcfs, payload):
            return None
        result = FreeBoundaryCaseResult(
            case_id=case.case_id,
            index=case.index,
            status=CaseStatus.SUCCEEDED,
            requested=payload.get("requested", case.requested),
            commanded_currents=payload.get("commanded_currents_A", case.commanded),
            materialized_currents=payload.get("materialized_currents_A", {}),
            held=payload["held"],
            achieved=payload.get("achieved", {}),
            topology=payload.get("topology"),
            solver_x_points=tuple(
                tuple(p) for p in payload.get("solver_x_points", [])
            ),
            solver_diverted=payload.get("solver_diverted"),
            discontinuity=payload.get("discontinuity", {}),
            continuation_from=payload.get("continuation_from"),
            continuation_break=payload.get("continuation_break", False),
            refinement_history=tuple(payload.get("refinement_history", [])),
            gfile=gfile,
            manifest=manifest,
        )
        return result, payload

    # ----------------------------------------------------------------- #
    def run(
        self,
        resume: bool = True,
        on_case: Optional[Callable[[FreeBoundaryCaseResult], None]] = None,
    ) -> FreeBoundaryScanResult:
        """Execute the scan with one TokaMaker instance across all cases."""
        if self.config.profile_mode == "power_law":
            from .profiles import validate_power_law_targets
            validate_power_law_targets(self.base_inputs.targets)
        oft = import_oft()
        env = get_oft_env(self.config.nthreads)
        base = self.base_inputs
        if not base.mesh_file.is_file():
            build_tokamaker_mesh(base.geometry, base.mesh_file, self.config)
        mesh_sha256 = _mesh_sha256(base.mesh_file)

        results: list[FreeBoundaryCaseResult] = []
        statuses: dict[str, str] = {}
        shot = int(base.shot)
        ctime = int(round(base.time * 1000))

        mygs = oft.TokaMaker(env)
        try:
            _configure_tokamaker(oft, mygs, base, self.config)
            _apply_vsc(mygs, self.config)
            _apply_profiles(oft, mygs, self.config, profiles=self._profiles)

            # A case remains the discontinuity reference even if its flux is lost.
            psi_good: Any = None
            last_good: Optional[FreeBoundaryCaseResult] = None

            for case in self.cases:
                if resume:
                    resumed = self._resumable(case, mesh_sha256)
                    if resumed is not None:
                        reloaded, payload = resumed
                        # resumed cases do not warm the live solver chain
                        self._refresh_resumed(reloaded, last_good, payload)
                        results.append(reloaded)
                        statuses[case.case_id] = reloaded.status.value
                        last_good = reloaded
                        psi_good = None
                        if on_case is not None:
                            on_case(reloaded)
                        continue

                result = self._run_case(
                    oft, mygs, case, shot, ctime,
                    mesh_sha256=mesh_sha256,
                    psi_good=psi_good,
                    solver_is_warm=psi_good is not None,
                    last_good=last_good,
                )
                if result.ok:
                    last_good = result
                    psi_good = _capture_psi(mygs, case.case_id)
                elif psi_good is not None:
                    # drop the diverged iterate before the next case
                    try:
                        mygs.set_psi(psi_good)
                    except Exception:
                        psi_good = None
                        logging.getLogger(__name__).warning(
                            "Could not restore the last converged flux after case %s",
                            case.case_id, exc_info=True,
                        )
                results.append(result)
                statuses[case.case_id] = result.status.value
                _write_json_atomic(
                    self.workdir / SCAN_MANIFEST_NAME,
                    self._scan_manifest_payload(statuses),
                )
                if on_case is not None:
                    on_case(result)
        finally:
            try:
                mygs.reset()
            except Exception:  # pragma: no cover - defensive
                _log.warning("TokaMaker reset failed after the scan", exc_info=True)

        manifest = _write_json_atomic(
            self.workdir / SCAN_MANIFEST_NAME, self._scan_manifest_payload(statuses)
        )
        return FreeBoundaryScanResult(self.workdir, tuple(results), manifest)

    # ----------------------------------------------------------------- #
    def _refresh_resumed(
        self,
        reloaded: FreeBoundaryCaseResult,
        previous: Optional[FreeBoundaryCaseResult],
        payload: dict[str, Any],
    ) -> None:
        """Reconcile a disk-reloaded case with the CURRENT scan thresholds.

        The config sha covers the solver configuration, not the scan-level
        classification/discontinuity knobs, so a resumed manifest may carry a
        topology report and jump flags computed under different tolerances
        than this scan records. Re-classify from the retained g-file when the
        stored tolerances differ, recompute the discontinuity flags against
        the reloaded chain, and rewrite the case manifest if anything moved.
        """
        changed = False
        stored = dict(reloaded.topology or {})
        contact_tolerance = self.classify_kwargs.get("contact_tolerance")
        # A legacy effective value can confirm an explicit threshold, but
        # cannot establish that the classifier chose it automatically.
        request_changed = (
            payload["requested_contact_tolerance"] != contact_tolerance
            if "requested_contact_tolerance" in payload
            else contact_tolerance is None
        )
        # JSON booleans compare equal to 0/1 in Python but are not tolerances.
        stored_bool_tolerance = any(
            type(value) is bool
            for value in (
                payload.get("requested_contact_tolerance"),
                stored.get("active_tolerance"),
                stored.get("near_null_band"),
                stored.get("contact_tolerance"),
            )
        )
        if stored_bool_tolerance or (
            stored.get("active_tolerance"),
            stored.get("near_null_band"),
        ) != (
            self.classify_kwargs.get("active_tolerance"),
            self.classify_kwargs.get("near_null_band"),
        ) or request_changed or (
            # reports written before limiter-contact detection called a
            # contact-free boundary LIMITED and carry no contact tolerance
            stored and "contact_tolerance" not in stored
        ) or (
            contact_tolerance is not None
            and stored.get("contact_tolerance") != contact_tolerance
        ):
            report = classify_boundary(reloaded.gfile, **self.classify_kwargs)
            if (
                report.topology is ScanTopology.UNKNOWN
                and stored.get("topology") not in (None, ScanTopology.UNKNOWN.value)
            ):
                # a transient read/classification failure must not permanently
                # replace a good stored report: keep it (with its old
                # tolerances, so the next resume re-classifies again)
                _log.warning(
                    "Re-classification of resumed case %s failed (%s); "
                    "keeping the stored topology", reloaded.case_id, report.reason,
                )
            else:
                reloaded._set_topology(report)
                if report.topology is not ScanTopology.UNKNOWN:
                    payload["requested_contact_tolerance"] = contact_tolerance
                changed = True

        discontinuity = self._discontinuity(previous, reloaded)
        # JSON false/true must not stand in for numeric 0/1 (or vice versa).
        if not _matches_prescription(dict(reloaded.discontinuity), discontinuity):
            reloaded.discontinuity = discontinuity
            changed = True

        if changed and reloaded.manifest is not None:
            payload["topology"] = reloaded.topology
            payload["discontinuity"] = reloaded.discontinuity
            _write_json_atomic(reloaded.manifest, payload)

    # ----------------------------------------------------------------- #
    def _solve_currents(
        self, mygs, currents: Mapping[str, float], *, cold: bool
    ) -> None:
        """One solve at the given commanded currents (raises on failure)."""
        mygs.set_coil_currents(dict(currents))
        mygs.set_targets(**self.base_inputs.targets)
        if cold:
            cfg = self.config
            mygs.init_psi(cfg.init_r0, cfg.init_z0, cfg.init_a0,
                          cfg.init_kappa, cfg.init_delta)
        mygs.solve()

    def _run_case(
        self, oft, mygs, case: ScanCase, shot: int, ctime: int, *,
        mesh_sha256: str, psi_good, solver_is_warm: bool,
        last_good: Optional[FreeBoundaryCaseResult],
    ) -> FreeBoundaryCaseResult:
        case.workdir.mkdir(parents=True, exist_ok=True)
        export_marker = case.workdir / CASE_EXPORT_MARKER
        cold = (not self.continuation) or not solver_is_warm
        continuation_from = (
            last_good.case_id if (self.continuation and not cold and last_good) else None
        )
        refinements: list[dict[str, Any]] = []

        status = CaseStatus.PENDING
        error = ""
        try:
            self._solve_currents(mygs, case.commanded, cold=cold)
            status = CaseStatus.SUCCEEDED
        except Exception as exc:
            status = _status_for_error(exc)
            error = str(exc)
            _log.warning("Scan case %s failed: %s", case.case_id, exc)
            if (
                self.continuation
                and self.refine_on_failure > 0
                and last_good is not None
                and psi_good is not None
            ):
                status, error = self._refine_toward(
                    mygs, case, last_good, psi_good, refinements, error
                )

        result = FreeBoundaryCaseResult(
            case_id=case.case_id,
            index=case.index,
            status=status,
            requested=case.requested,
            commanded_currents=case.commanded,
            held=self.held,
            continuation_from=continuation_from,
            continuation_break=bool(
                self.continuation and last_good is not None and not solver_is_warm
            ),
            refinement_history=tuple(refinements),
            error=error,
        )

        gs_converged = status is CaseStatus.SUCCEEDED
        digest = None
        if gs_converged:
            # post-solve bookkeeping must not abort the scan: a case whose
            # results cannot be extracted/exported is recorded FAILED and the
            # chain continues (its manifest below stays visible either way)
            try:
                stats = dict(mygs.get_stats())
                result.achieved = stats
                stats.update(_wall_check(mygs, self.base_inputs.geometry["limiter"]))
                materialized = _checked_materialized_currents(
                    mygs.get_coil_currents()[0], case.commanded
                )
                export_marker.touch()
                try:
                    xp_array, diverted = mygs.get_xpoints()
                    solver_xp = tuple(
                        (float(p[0]), float(p[1])) for p in np.atleast_2d(xp_array)
                    ) if xp_array is not None and len(xp_array) else ()
                    if not np.isfinite(solver_xp).all():
                        solver_xp, diverted = (), None
                except Exception:
                    solver_xp, diverted = (), None
                result.materialized_currents = materialized
                result.solver_x_points = solver_xp
                result.solver_diverted = None if diverted is None else bool(diverted)
                gfile = case.workdir / f"g{shot:06d}.{ctime:05d}"
                try:
                    before = None if self.config.eqdsk_validate_lcfs else gfile.stat()
                except FileNotFoundError:
                    before = None
                digest = _save_eqdsk(mygs, gfile, self.config, f"# {shot} {ctime}ms")
                after = gfile.stat() if gfile.is_file() else None
                if after is None or after.st_size == 0:
                    raise RuntimeError(f"OFT did not write a nonempty g-file at {gfile}")
                # Coarse timestamps can hide a real rewrite. Fail conservatively
                # when unchanged. Metadata changes do not prove content integrity.
                if (
                    before is not None
                    and before.st_dev == after.st_dev
                    and before.st_ino == after.st_ino
                    and before.st_size == after.st_size
                    and before.st_mtime_ns == after.st_mtime_ns
                    and before.st_ctime_ns == after.st_ctime_ns
                ):
                    raise RuntimeError(f"Unchanged g-file at {gfile}, cannot confirm freshness")
                report = classify_boundary(gfile, **self.classify_kwargs)
                result.gfile = gfile
                result._set_topology(report)
                result.discontinuity = self._discontinuity(last_good, result)
            except Exception as exc:
                status = result.status = CaseStatus.FAILED
                error = result.error = f"post-solve bookkeeping failed: {exc}"
                _log.warning("Scan case %s: %s", case.case_id, result.error)

        payload = self._case_payload_base(case, status, mesh_sha256)
        if result.report is not None:
            payload["requested_contact_tolerance"] = self.classify_kwargs.get("contact_tolerance")
        payload.update({
            "gs_converged": gs_converged,
            "materialized_currents_A": result.materialized_currents,
            "achieved": result.achieved,
            "topology": result.topology,
            "solver_x_points": [list(p) for p in result.solver_x_points],
            "solver_diverted": result.solver_diverted,
            "discontinuity": result.discontinuity,
            "continuation_from": result.continuation_from,
            "continuation_break": result.continuation_break,
            "refinement_history": refinements,
            "gfile": result.gfile.name if result.gfile else None,
            "error": error,
        })
        if digest is not None:
            payload["gfile_sha256"] = digest
        result.manifest = _write_json_atomic(case.workdir / CASE_MANIFEST_NAME, payload)
        # Only the committed case status supersedes an interrupted export.
        export_marker.unlink(missing_ok=True)
        return result

    def _refine_toward(
        self, mygs, case: ScanCase,
        last_good: FreeBoundaryCaseResult, psi_good,
        refinements: list[dict[str, Any]], error: str,
    ) -> tuple[CaseStatus, str]:
        """Bisect between the last converged and the failed commanded currents."""
        origin = dict(last_good.commanded_currents)
        target = dict(case.commanded)
        probe = dict(target)          # shrinks toward origin while midpoints fail
        for step in range(1, self.refine_on_failure + 1):
            if psi_good is None:
                break
            try:
                mygs.set_psi(psi_good)
            except Exception:  # pragma: no cover - defensive
                break
            # march half the remaining distance, then retry the target
            midpoint = {
                name: _midpoint(origin.get(name, value), value)
                for name, value in probe.items()
            }
            entry: dict[str, Any] = {"step": step, "commanded": midpoint}
            try:
                self._solve_currents(mygs, midpoint, cold=False)
                entry["converged"] = True
                origin = midpoint
                probe = dict(target)
            except Exception as exc:
                entry["converged"] = False
                entry["error"] = str(exc)
                refinements.append(entry)
                probe = midpoint
                continue
            refinements.append(entry)
            # The live midpoint can seed one target retry even without a snapshot.
            psi_good = _capture_psi(mygs, case.case_id)
            try:
                self._solve_currents(mygs, target, cold=False)
                refinements.append({"step": step, "commanded": target, "converged": True,
                                    "target_retry": True})
                return CaseStatus.SUCCEEDED, ""
            except Exception as exc:
                refinements.append({"step": step, "commanded": target, "converged": False,
                                    "target_retry": True, "error": str(exc)})
                error = str(exc)
        return _status_for_error(ValueError(error)), error

    def _discontinuity(
        self,
        previous: Optional[FreeBoundaryCaseResult],
        current: FreeBoundaryCaseResult,
    ) -> dict[str, Any]:
        if previous is None or not previous.ok:
            return {"reference": None, "flagged": False}
        info: dict[str, Any] = {"reference": previous.case_id, "flagged": False}

        prev_axis = _axis_of(previous.achieved)
        curr_axis = _axis_of(current.achieved)
        if prev_axis and curr_axis:
            jump = float(np.hypot(curr_axis[0] - prev_axis[0], curr_axis[1] - prev_axis[1]))
            info["axis_jump_m"] = jump
            if jump > self.jump_thresholds["axis_m"]:
                info["flagged"] = True

        prev_drsep = (previous.topology or {}).get("d_r_sep")
        curr_drsep = (current.topology or {}).get("d_r_sep")
        if prev_drsep is not None and curr_drsep is not None:
            jump = abs(float(curr_drsep) - float(prev_drsep))
            info["d_r_sep_jump_m"] = jump
            if jump > self.jump_thresholds["d_r_sep_m"]:
                info["flagged"] = True

        prev_topology = (previous.topology or {}).get("topology")
        curr_topology = (current.topology or {}).get("topology")
        info["topology_changed"] = (
            prev_topology is not None and curr_topology is not None
            and prev_topology != curr_topology
        )
        return info


# --------------------------------------------------------------------------- #
#  Entry point
# --------------------------------------------------------------------------- #
def scan(
    ods: Any,
    *,
    controls: Mapping[str, Mapping[str, Sequence[float]]],
    mode: str = "product",
    hold: Sequence[str] = ("ip", "profile_shape"),
    continuation: bool = True,
    refine_on_failure: int = 0,
    jump_thresholds: Optional[Mapping[str, float]] = None,
    config: Optional[TokaMakerConfig] = None,
    workdir: Optional[Path | str] = None,
    active_tolerance: float = 2.0e-3,
    near_null_band: float = 5.0e-2,
    contact_tolerance: Optional[float] = None,
) -> FreeBoundaryScan:
    """Materialize a TokaMaker free-boundary PF-coil-current scan.

    Coil names must be unique ignoring case within each of ``controls`` and
    ``config.coil_currents``. All final commanded currents must be finite,
    including those of uncontrolled coils.

    ``controls`` maps coil-set names (use ``TokaMakerConfig.split_coils`` for
    independent upper/lower halves) to a single ``{mode: values}`` entry with
    mode ``absolute_A`` | ``offset_A`` | ``scale``. ``mode="product"`` crosses
    the axes; ``mode="zip"`` marches them together as one current trajectory
    (target-assisted continuation without an optimizer).

    ``hold`` selects prescribed quantities to record. It does not change the
    solver targets. For a pure-pressure table (zero FF'), use e.g.
    ``hold=("pax", "profile_shape")`` because Ip is not prescribed. Resume
    requires matching case configuration, continuation mode, resolved shot
    and time, F0, holds and all prescribed targets, including targets omitted
    from ``hold``.
    """
    if config is None:
        raise ValueError(
            "A TokaMakerConfig is required (shot/time identify the baseline state)"
        )
    root = Path(workdir if workdir is not None else Path(config.workdir) / "fb_scan").expanduser()
    thresholds = {"axis_m": 0.05, "d_r_sep_m": 0.02}
    thresholds.update(dict(jump_thresholds or {}))
    return FreeBoundaryScan(
        ods,
        axes=_parse_controls(controls),
        mode=mode,
        hold=tuple(hold),
        continuation=continuation,
        refine_on_failure=refine_on_failure,
        jump_thresholds=thresholds,
        config=config,
        workdir=root,
        classify_kwargs={
            "active_tolerance": active_tolerance,
            "near_null_band": near_null_band,
            "contact_tolerance": contact_tolerance,
        },
    )


# Exported alias: `scan` stays the natural name inside this module, but the
# package-level export needs an unambiguous name.
free_boundary_scan = scan


__all__ = [
    "CaseStatus",
    "CoilControl",
    "ScanCase",
    "FreeBoundaryCaseResult",
    "FreeBoundaryScanResult",
    "FreeBoundaryScan",
    "scan",
    "free_boundary_scan",
]
