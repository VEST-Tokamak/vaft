"""Shared orchestration helpers for `vaft.machine_mapping`."""

from __future__ import annotations

import copy
import os
import datetime
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import yaml

# Dotted-path access lives in `vaft.ods_access`, a leaf module with
# no VAFT dependencies, so layers that must not import the database -- notably
# `vaft.validation` -- can reach the same non-mutating primitives this module
# uses. Re-exported here because these names have always been imported from
# `vaft.machine_mapping.utils`.
from vaft.ods_access import get_path, path_count, path_exists, path_value, set_path
from vaft.database import raw as raw_db
from vaft.process.signal_processing import process_signal as process_signal_impl


DEFAULT_CONSTRAINT_UNCERTAINTY_VECTOR = (
    1.0e-4,
    1.0e-4,
    5.0e-2,
    3.0e-2,
    1.0e-2,
    1.0e-1,
    1.0e-2,
    1.0e-1,
    1.0e-2,
)

DEFAULT_CONSTRAINT_UNCERTAINTIES = {
    "pf_active_current": DEFAULT_CONSTRAINT_UNCERTAINTY_VECTOR[0],
    "tf_b_field_tor_vacuum_r": DEFAULT_CONSTRAINT_UNCERTAINTY_VECTOR[1],
    "magnetics_ip": DEFAULT_CONSTRAINT_UNCERTAINTY_VECTOR[2],
    "magnetics_diamagnetic_flux": DEFAULT_CONSTRAINT_UNCERTAINTY_VECTOR[3],
    "magnetics_bpol_inboard": DEFAULT_CONSTRAINT_UNCERTAINTY_VECTOR[4],
    "magnetics_bpol_side": DEFAULT_CONSTRAINT_UNCERTAINTY_VECTOR[5],
    "magnetics_bpol_outboard": DEFAULT_CONSTRAINT_UNCERTAINTY_VECTOR[6],
    "magnetics_flux_loop_inboard": DEFAULT_CONSTRAINT_UNCERTAINTY_VECTOR[7],
    "magnetics_flux_loop_outboard": DEFAULT_CONSTRAINT_UNCERTAINTY_VECTOR[8],
}


def package_data_path(filename: str) -> str:
    """Return an absolute path to a file shipped with `vaft.machine_mapping`."""
    return os.path.join(os.path.dirname(__file__), filename)


def resolve_data_root(data_root: str | Path | None = None) -> Path:
    """Resolve the default on-disk data root for donor-style assets."""
    if data_root is not None:
        return Path(data_root)
    return Path(__file__).resolve().parents[1] / "data"


class VestConfigurationError(ValueError):
    """Raised when VEST machine-mapping configuration is invalid."""


def load_yaml(path: str | os.PathLike[str]) -> Dict[str, Any]:
    """Parse one VEST configuration file.

    An empty file is an empty mapping. A file that is not valid YAML, or whose
    top level is not a mapping, raises :class:`VestConfigurationError` naming
    the file, so a broken campaign configuration fails where it is read rather
    than as an ``AttributeError`` in whichever resolver touches it first.
    """
    with open(path, "r", encoding="utf-8") as handle:
        try:
            data = yaml.safe_load(handle)
        except yaml.YAMLError as exc:
            raise VestConfigurationError(
                f"VEST configuration {os.fspath(path)!r} is not valid YAML: {exc}"
            ) from exc
    if data is None:
        return {}
    if not isinstance(data, Mapping):
        raise VestConfigurationError(
            f"VEST configuration {os.fspath(path)!r} must be a mapping at the top level, "
            f"not {type(data).__name__}"
        )
    return data


@lru_cache(maxsize=8)
def _cached_document(path: str, mtime_ns: int, size: int) -> Mapping[str, Any]:
    """The parsed VEST configuration, cached per file, modification time and size.

    The cached object is shared; nothing outside this module may see it.
    :func:`_policy_document` hands out a private deep copy.
    """
    return load_yaml(path)


def _policy_document(info_file: str | os.PathLike[str] | None) -> Dict[str, Any]:
    """The VEST configuration, parsed once per edit, as a caller-owned copy.

    Parsing the ~2900-line document costs ~0.1 s, a deep copy ~1 ms, so the
    parse is cached by ``(path, st_mtime_ns, st_size)`` and every caller gets
    its own deep copy: mutating the returned mapping -- or anything resolved
    from it -- can never change what a later call, for another shot, sees.
    An edit that changes the file's mtime or size re-parses it; a same-size
    rewrite inside the filesystem's mtime granularity (1-2 s on HFS+/exFAT,
    nanoseconds on APFS/ext4) is not detected.
    """
    path = _resolve_info_file_path(info_file)
    stat = os.stat(path)
    return copy.deepcopy(_cached_document(path, stat.st_mtime_ns, stat.st_size))


def _resolve_info_file_path(filename: str | os.PathLike[str] | None) -> str:
    """Resolve the VEST configuration file a resolver reads.

    * ``None`` selects the packaged ``vest.yaml``.
    * An existing path -- absolute, or relative to the working directory --
      is used as given.
    * Otherwise a bare name is looked up among the files shipped with
      ``vaft.machine_mapping`` (so ``"vest.yaml"`` is the packaged file).
    * Anything else raises :class:`VestConfigurationError`. An explicit path
      that does not exist never falls back to the packaged file: a mistyped
      campaign configuration would otherwise run with production policy and
      record nothing.
    """
    if filename is None:
        return package_data_path("vest.yaml")

    candidate = Path(filename)
    if candidate.exists():
        if not candidate.is_file():
            raise VestConfigurationError(
                f"VEST configuration path {os.fspath(filename)!r} is not a file"
            )
        return str(candidate if candidate.is_absolute() else candidate.resolve())

    packaged = Path(package_data_path(os.fspath(filename)))
    if not candidate.is_absolute() and packaged.is_file():
        return str(packaged)

    raise VestConfigurationError(
        f"VEST configuration file {os.fspath(filename)!r} does not exist (looked relative to "
        f"{os.getcwd()!r} and among the packaged machine-mapping files); pass info_file=None "
        "for the packaged vest.yaml"
    )


def _deep_merge(base: Any, override: Any, *, context: str = "configuration") -> Any:
    """Merge ``override`` over ``base`` into a new, fully independent structure.

    The rules:

    * mapping over mapping merges key by key, recursively; keys only in
      ``base`` are kept, keys only in ``override`` are added;
    * any other value -- scalar, list, explicit ``null`` -- replaces the base
      value whole. Lists are never concatenated or merged by index, and an
      explicit ``null`` is a value ("not applicable"), not an omitted key;
    * a ``null`` base value is a placeholder any override may fill;
    * a mapping against a non-null non-mapping, in either direction, is a
      structural conflict and raises :class:`VestConfigurationError` naming
      the dotted key path -- an override must not silently change a block's
      shape.

    The result shares no mutable object with either argument, so mutating a
    resolved block can never reach a cached document.
    """
    base_is_mapping = isinstance(base, Mapping)
    override_is_mapping = isinstance(override, Mapping)
    if base_is_mapping and override_is_mapping:
        merged = {key: copy.deepcopy(value) for key, value in base.items()}
        for key, value in override.items():
            if key in merged:
                merged[key] = _deep_merge(merged[key], value, context=f"{context}.{key}")
            else:
                merged[key] = copy.deepcopy(value)
        return merged
    if base is not None and override is not None and base_is_mapping != override_is_mapping:
        expected, found = ("a mapping", type(override).__name__) if base_is_mapping else (
            type(base).__name__,
            "a mapping",
        )
        raise VestConfigurationError(
            f"{context}: cannot merge {found} over {expected}; an override must keep the "
            "configured structure (use null to clear a value)"
        )
    return copy.deepcopy(override)


def _shot_number(value: Any, *, name: str, context: str) -> int:
    """``value`` as a non-negative integral shot number, or a configuration error.

    Booleans, non-integral numbers (``41446.5`` would otherwise truncate
    silently) and negative numbers are refused.
    """
    message = f"{context}: {name} must be a non-negative integer shot number, not {value!r}"
    if isinstance(value, bool):
        raise VestConfigurationError(message)
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise VestConfigurationError(message) from exc
    try:
        integral = float(value) == number
    except (TypeError, ValueError, OverflowError):
        integral = True
    if not integral or number < 0:
        raise VestConfigurationError(message)
    return number


def _revision_bound(value: Any, *, name: str, context: str) -> int | None:
    if value is None:
        return None
    return _shot_number(value, name=name, context=context)


def _match_revision(
    revisions: Sequence[Mapping[str, Any]] | None,
    shot: int,
    *,
    context: str,
) -> tuple[Mapping[str, Any] | None, int | None, dict[str, int | None] | None]:
    """Validate a revision table and return the single entry matching ``shot``.

    Returns ``(revision, index, bounds)``, or ``(None, None, None)`` when the
    shot falls outside every declared era. Shared by `resolve_shot_revisions`
    and its provenance-reporting counterpart so overlap validation cannot
    drift between them.
    """
    if revisions is None:
        return None, None, None
    if not isinstance(revisions, Sequence) or isinstance(revisions, (str, bytes)):
        raise VestConfigurationError(f"{context}: revisions must be a list")

    parsed_revisions: list[tuple[Mapping[str, Any], int | None, int | None]] = []
    matching: list[tuple[Mapping[str, Any], int, int | None, int | None]] = []
    numeric_shot = _shot_number(shot, name="shot", context=context)
    for index, revision in enumerate(revisions):
        revision_context = f"{context} revision {index}"
        if not isinstance(revision, Mapping):
            raise VestConfigurationError(f"{revision_context}: entry must be a mapping")
        first = _revision_bound(revision.get("from_shot"), name="from_shot", context=revision_context)
        last = _revision_bound(revision.get("to_shot"), name="to_shot", context=revision_context)
        if first is None and last is None:
            raise VestConfigurationError(
                f"{revision_context}: at least one of from_shot or to_shot is required"
            )
        if first is not None and last is not None and first > last:
            raise VestConfigurationError(f"{revision_context}: from_shot must not exceed to_shot")
        parsed_revisions.append((revision, first, last))
        if (first is None or numeric_shot >= first) and (last is None or numeric_shot <= last):
            matching.append((revision, index, first, last))

    for index, (_, first, last) in enumerate(parsed_revisions):
        for other_index, (_, other_first, other_last) in enumerate(parsed_revisions[index + 1 :], index + 1):
            lower = max(
                float("-inf") if first is None else first,
                float("-inf") if other_first is None else other_first,
            )
            upper = min(
                float("inf") if last is None else last,
                float("inf") if other_last is None else other_last,
            )
            if lower <= upper:
                raise VestConfigurationError(
                    f"{context}: revisions {index} and {other_index} overlap"
                )

    if len(matching) > 1:
        raise VestConfigurationError(f"{context}: overlapping revisions apply to shot {numeric_shot}")
    if not matching:
        return None, None, None
    revision, index, first, last = matching[0]
    return revision, index, {"from_shot": first, "to_shot": last}


#: The bounds of a revision entry; every other key of an entry is configuration.
REVISION_BOUND_KEYS = frozenset({"from_shot", "to_shot"})

#: Reserved base key declaring the keys that exist only inside shot eras.
#: The resolver consumes it; it never reaches the resolved configuration.
ERA_ONLY_KEYS = "era_only_keys"


def _era_only_keys(base: Mapping[str, Any], *, context: str) -> frozenset[str]:
    declared = base.get(ERA_ONLY_KEYS)
    if declared is None:
        return frozenset()
    if isinstance(declared, (str, bytes)) or not isinstance(declared, Sequence):
        raise VestConfigurationError(f"{context}: {ERA_ONLY_KEYS} must be a list of key names")
    keys: list[str] = []
    for key in declared:
        if not isinstance(key, str) or not key:
            raise VestConfigurationError(
                f"{context}: {ERA_ONLY_KEYS} entries must be non-empty key names, not {key!r}"
            )
        if key in REVISION_BOUND_KEYS or key == ERA_ONLY_KEYS or key == "revisions":
            raise VestConfigurationError(f"{context}: {ERA_ONLY_KEYS} may not name {key!r}")
        if key in base:
            raise VestConfigurationError(
                f"{context}: {ERA_ONLY_KEYS} names {key!r}, which the base also defines; "
                "a key is either a base key or an era-only key"
            )
        keys.append(key)
    if len(set(keys)) != len(keys):
        raise VestConfigurationError(f"{context}: {ERA_ONLY_KEYS} lists a key twice")
    return frozenset(keys)


def _validate_revision_keys(
    base_keys: frozenset[Any],
    era_only: frozenset[str],
    revisions: Sequence[Mapping[str, Any]] | None,
    *,
    context: str,
) -> None:
    """Refuse a revision key that is neither a base key nor a declared era-only key.

    Checked for every revision, not only the one matching the shot, so a
    typo in any era fails for every shot (audit gap G5: a misspelt
    ``probe_baseline_ned`` used to merge in as a key nothing reads, leaving
    the base value in force). Only a revision's own top-level keys are
    checked: nested mappings are merged by :func:`_deep_merge`'s rules, and
    some of them are data tables keyed by index (``coil_field_codes``), not
    schemas.
    """
    allowed = base_keys | era_only
    used: set[str] = set()
    for index, revision in enumerate(revisions or ()):
        unknown = sorted(
            str(key) for key in revision if key not in REVISION_BOUND_KEYS and key not in allowed
        )
        if unknown:
            raise VestConfigurationError(
                f"{context} revision {index}: unknown key"
                f"{'s' if len(unknown) > 1 else ''} {', '.join(repr(k) for k in unknown)}; "
                f"a revision may set only keys of its base ({', '.join(sorted(map(str, base_keys))) or '<none>'})"
                f" or keys declared in {ERA_ONLY_KEYS}"
            )
        used.update(key for key in revision if key in era_only)
    unused = sorted(era_only - used)
    if unused:
        raise VestConfigurationError(
            f"{context}: {ERA_ONLY_KEYS} declares {', '.join(repr(k) for k in unused)}, "
            "which no revision sets"
        )


def resolve_shot_revisions(
    base: Mapping[str, Any],
    revisions: Sequence[Mapping[str, Any]] | None,
    shot: int,
    *,
    context: str,
) -> dict[str, Any]:
    """Merge the one unambiguous configuration revision applicable to ``shot``.

    Bounds are inclusive. A revision needs at least one bound; unrestricted
    defaults belong in ``base``. This helper is intentionally also usable for
    nested processing eras such as plasma-current baseline windows. See
    :func:`resolve_shot_revisions_with_provenance` for the full rules.
    """
    resolved, _provenance = resolve_shot_revisions_with_provenance(
        base, revisions, shot, context=context
    )
    return resolved


def resolve_shot_revisions_with_provenance(
    base: Mapping[str, Any],
    revisions: Sequence[Mapping[str, Any]] | None,
    shot: int,
    *,
    context: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Like `resolve_shot_revisions`, but also report which era was applied.

    The second return value records the matched revision's index and its
    inclusive shot bounds (or ``None`` for both when the shot falls back to
    ``base``), so a shot's effective processing era is recoverable without
    re-deriving it from scattered conditionals.

    Rules:

    * bounds are inclusive, a revision needs at least one bound, a missing
      bound is open-ended, ``from_shot <= to_shot``, and bounds and ``shot``
      are non-negative integers;
    * no two revisions may overlap, whether or not ``shot`` lies in them;
    * exactly one revision applies over ``base`` -- revisions never chain;
    * every key a revision sets must be a key of ``base`` or be declared in
      the base's reserved ``era_only_keys`` list (keys that only exist inside
      eras, such as a Langmuir tip geometry whose gaps must fail). The list
      is consumed here and is never part of the resolved configuration;
    * the revision is merged by :func:`_deep_merge`: nested mappings
      recursively, lists and explicit nulls replace, a mapping/non-mapping
      conflict raises.

    Only the table being resolved consumes its declaration: a nested table
    inside the resolved block keeps its own ``revisions`` *and*
    ``era_only_keys`` until it is resolved in turn, so an unresolved nested
    block is recognisable by both.

    The resolved mapping is a fresh deep copy: it shares nothing with
    ``base`` or ``revisions``.
    """
    if not isinstance(base, Mapping):
        raise VestConfigurationError(f"{context}: base configuration must be a mapping")
    era_only = _era_only_keys(base, context=context)
    resolved = _deep_merge(
        {}, {key: value for key, value in base.items() if key != ERA_ONLY_KEYS}, context=context
    )
    revision, index, bounds = _match_revision(revisions, shot, context=context)
    _validate_revision_keys(frozenset(resolved), era_only, revisions, context=context)
    provenance: dict[str, Any] = {
        "context": context,
        "revision_index": index,
        "revision_bounds": bounds,
    }
    if revision is not None:
        override = {
            key: value
            for key, value in revision.items()
            if key not in REVISION_BOUND_KEYS
        }
        resolved = _deep_merge(resolved, override, context=f"{context} revision {index}")
    return resolved, provenance


def _required_number(mapping: Mapping[str, Any], key: str, *, context: str) -> float:
    if key not in mapping:
        raise VestConfigurationError(f"{context}: missing required parameter {key!r}")
    try:
        return float(mapping[key])
    except (TypeError, ValueError) as exc:
        raise VestConfigurationError(f"{context}: parameter {key!r} must be numeric") from exc


#: Pressure units a VEST calibration may be stated in, and their value in Pa.
#: The Torr factor is the one the main-gauge processing has always used.
PRESSURE_UNIT_TO_PA: dict[str, float] = {
    "Pa": 1.0,
    "mbar": 100.0,
    "Torr": 133.3223684211,
}


def validate_calibration(calibration: Mapping[str, Any]) -> None:
    """Validate a declarative, named VEST calibration definition."""
    if not isinstance(calibration, Mapping):
        raise VestConfigurationError("calibration must be a mapping")
    calibration_type = calibration.get("type")
    context = f"calibration {calibration_type!r}"
    if calibration_type == "linear":
        operation = calibration.get("operation")
        if operation not in {"multiply", "divide"}:
            raise VestConfigurationError(f"{context}: operation must be 'multiply' or 'divide'")
        factor = _required_number(calibration, "factor", context=context)
        if operation == "divide" and factor == 0:
            raise VestConfigurationError(f"{context}: factor must be non-zero for division")
        return
    if calibration_type == "exponential_pressure":
        for key in ("scale", "slope", "offset", "base"):
            _required_number(calibration, key, context=context)
        if float(calibration["base"]) <= 0:
            raise VestConfigurationError(f"{context}: base must be positive")
        return
    if calibration_type == "logarithmic_power":
        for key in ("scale", "input_offset", "slope", "exponent_offset", "base"):
            _required_number(calibration, key, context=context)
        if float(calibration["base"]) <= 0 or float(calibration["slope"]) == 0:
            raise VestConfigurationError(f"{context}: base must be positive and slope non-zero")
        return
    if calibration_type == "penning_power_law":
        # I = coefficient * P**exponent, P in `pressure_unit`; the input is the
        # discharge current [A], inverted by vaft.process.barometry.
        for key in ("coefficient", "exponent"):
            if _required_number(calibration, key, context=context) <= 0:
                raise VestConfigurationError(f"{context}: {key} must be positive")
        if calibration.get("pressure_unit") not in PRESSURE_UNIT_TO_PA:
            raise VestConfigurationError(
                f"{context}: pressure_unit must be one of {sorted(PRESSURE_UNIT_TO_PA)}"
            )
        return
    raise VestConfigurationError(f"Unsupported VEST calibration type {calibration_type!r}")


def calibrate_vest_signal(data: Any, calibration: Mapping[str, Any]) -> np.ndarray:
    """Apply one named calibration to a raw VEST waveform."""
    validate_calibration(calibration)
    values = np.asarray(data, dtype=float)
    calibration_type = calibration["type"]
    if calibration_type == "penning_power_law":
        from vaft.process.barometry import penning_pressure_from_current

        return penning_pressure_from_current(
            values, float(calibration["coefficient"]), float(calibration["exponent"])
        )
    if calibration_type == "linear":
        factor = float(calibration["factor"])
        return values * factor if calibration["operation"] == "multiply" else values / factor
    if calibration_type == "exponential_pressure":
        return float(calibration["scale"]) * float(calibration["base"]) ** (
            float(calibration["slope"]) * values + float(calibration["offset"])
        )
    return float(calibration["scale"]) * float(calibration["base"]) ** (
        (values - float(calibration["input_offset"])) / float(calibration["slope"])
        + float(calibration["exponent_offset"])
    )


def resolve_vest_diagnostic(
    shot: int,
    diagnostic: str,
    *,
    info_file: str | None = None,
    with_provenance: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, Any]]:
    """Return the effective, validated canonical configuration for one diagnostic.

    With ``with_provenance=True`` the return value becomes
    ``(config, provenance)``, where ``provenance`` records which top-level
    revision was applied. The default single-value return is unchanged for
    existing callers.

    The file is parsed once per edit (see :func:`_policy_document`) and the
    returned configuration is the caller's own copy.
    """
    content = _policy_document(info_file)
    defaults = content.get("0") or content.get(0) or {}
    diagnostics = defaults.get("diagnostics", {}) if isinstance(defaults, Mapping) else {}
    if not isinstance(diagnostics, Mapping) or diagnostic not in diagnostics:
        raise VestConfigurationError(f"No canonical VEST diagnostic configuration for {diagnostic!r}")
    config = diagnostics[diagnostic]
    if not isinstance(config, Mapping):
        raise VestConfigurationError(f"VEST diagnostic {diagnostic!r} must be a mapping")
    base = {key: value for key, value in config.items() if key != "revisions"}
    resolved, provenance = resolve_shot_revisions_with_provenance(
        base, config.get("revisions"), shot, context=f"VEST diagnostic {diagnostic!r}"
    )
    calibration = resolved.get("calibration")
    if calibration is not None:
        validate_calibration(calibration)
    if with_provenance:
        return resolved, provenance
    return resolved


DIAGNOSTICS_TIME_POLICIES_KEY = "diagnostics_time_policies"


@dataclass(frozen=True)
class DiagnosticsTimePolicy:
    """One named temporal coverage for a mapped diagnostics component.

    Windows are half-open -- ``tstart <= t < tend`` -- on a uniform ``dt``
    grid.  The same convention applies to every policy, so a component's
    coverage is fully described by these three numbers plus the policy name.
    """

    name: str
    tstart: float
    tend: float
    dt: float

    def as_dict(self) -> Dict[str, Any]:
        return {
            "policy": self.name,
            "tstart": self.tstart,
            "tend": self.tend,
            "dt": self.dt,
        }


class DiagnosticsTimePolicyTable(dict):
    """``component -> DiagnosticsTimePolicy`` with an explicit missing-key error.

    A component that reaches the mapping stage without a configured policy is a
    configuration bug, not a ``KeyError`` to be caught somewhere downstream.

    ``windows`` keeps every configured window (including ones no component
    currently uses) and ``default`` is the window the stage's own
    ``tstart``/``tend``/``dt`` arguments retune, so the manifest can report the
    whole policy document rather than only the components that were mapped.
    """

    def __init__(
        self,
        *args: Any,
        windows: Mapping[str, "DiagnosticsTimePolicy"] | None = None,
        default: "DiagnosticsTimePolicy | None" = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.windows: Dict[str, DiagnosticsTimePolicy] = dict(windows or {})
        self.default = default

    def __missing__(self, key: Any) -> "DiagnosticsTimePolicy":
        known = ", ".join(sorted(str(name) for name in self)) or "<none>"
        raise VestConfigurationError(
            f"No diagnostics time policy is configured for component {key!r}; "
            f"configured components: {known}"
        )


def _diagnostics_time_window(
    name: Any, window: Any, *, context: str
) -> DiagnosticsTimePolicy:
    if not isinstance(window, Mapping):
        raise VestConfigurationError(f"{context}: window {name!r} must be a mapping")
    window_context = f"{context}: window {name!r}"
    policy = DiagnosticsTimePolicy(
        name=str(name),
        tstart=_required_number(window, "tstart", context=window_context),
        tend=_required_number(window, "tend", context=window_context),
        dt=_required_number(window, "dt", context=window_context),
    )
    if not all(np.isfinite([policy.tstart, policy.tend, policy.dt])):
        raise VestConfigurationError(f"{window_context}: tstart, tend, and dt must be finite")
    if policy.tend <= policy.tstart:
        raise VestConfigurationError(f"{window_context}: tend must be greater than tstart")
    if policy.dt <= 0.0:
        raise VestConfigurationError(
            f"{window_context}: dt must be positive; a native timebase is an explicit mapper mode"
        )
    return policy


def resolve_diagnostics_time_policies(
    *,
    analysis_override: Mapping[str, Any] | None = None,
    overrides: Mapping[str, Any] | None = None,
    info_file: str | None = None,
    full_discharge_diagnostics: bool = False,
) -> DiagnosticsTimePolicyTable:
    """Return the effective per-component diagnostics time policy.

    The processed diagnostics product does not share one temporal coverage.
    Equilibrium magnetics intentionally use a short analysis window, while TF,
    barometry, and EC power must retain the full discharge history; this
    resolves which named window each component uses.

    ``analysis_override`` retunes the *default* window only -- that is what the
    stage's long-standing ``tstart``/``tend``/``dt`` arguments have always
    meant.  ``overrides`` is deep-merged over the whole configured document and
    can add windows or re-point components.
    """
    content = _policy_document(info_file)
    document = content.get(DIAGNOSTICS_TIME_POLICIES_KEY)
    context = DIAGNOSTICS_TIME_POLICIES_KEY
    if not isinstance(document, Mapping):
        raise VestConfigurationError(
            f"VEST configuration defines no {DIAGNOSTICS_TIME_POLICIES_KEY!r} section"
        )
    if full_discharge_diagnostics:
        document = _deep_merge(document, {
            "components": {
                component: "full_discharge"
                for component in ("magnetics", "spectrometer_uv", "langmuir_probes")
            },
        })
    if overrides is not None:
        if not isinstance(overrides, Mapping):
            raise VestConfigurationError(f"{context}: overrides must be a mapping")
        document = _deep_merge(document, overrides)

    default_name = document.get("default")
    if not isinstance(default_name, str) or not default_name:
        raise VestConfigurationError(f"{context}: 'default' must name a configured window")

    raw_windows = document.get("windows")
    if not isinstance(raw_windows, Mapping) or not raw_windows:
        raise VestConfigurationError(f"{context}: 'windows' must be a non-empty mapping")
    # Checked before the override is applied: otherwise a `default` naming a
    # window that does not exist would be materialized out of the override's
    # own tstart/tend/dt, and the "not configured" guard below could never
    # fire for the callers that always pass them (the Snakemake rule does).
    if default_name not in raw_windows:
        raise VestConfigurationError(
            f"{context}: default window {default_name!r} is not configured; "
            f"configured windows: {', '.join(sorted(str(n) for n in raw_windows))}"
        )
    if analysis_override:
        merged = dict(raw_windows.get(default_name) or {})
        merged.update(
            {
                key: value
                for key, value in analysis_override.items()
                if key in ("tstart", "tend", "dt") and value is not None
            }
        )
        raw_windows = dict(raw_windows)
        raw_windows[default_name] = merged
    windows = {
        str(name): _diagnostics_time_window(name, window, context=context)
        for name, window in raw_windows.items()
    }
    if default_name not in windows:
        raise VestConfigurationError(
            f"{context}: default window {default_name!r} is not configured"
        )

    components = document.get("components")
    if not isinstance(components, Mapping):
        raise VestConfigurationError(f"{context}: 'components' must be a mapping")
    table = DiagnosticsTimePolicyTable(
        windows=windows, default=windows[default_name]
    )
    for component, window_name in components.items():
        if not isinstance(window_name, str) or window_name not in windows:
            raise VestConfigurationError(
                f"{context}: component {str(component)!r} names unknown window "
                f"{window_name!r}; configured windows: {', '.join(sorted(windows))}"
            )
        table[str(component)] = windows[window_name]
    return table


PLASMA_TIMING_KEY = "plasma_timing"


@dataclass(frozen=True)
class CroppedRecord:
    """One record cropped to the plasma-analysis span, split into baseline and search.

    ``baseline_mask`` is handed to the detectors as their ``reference_mask``
    (the process layer speaks of a reference stretch, the policy of the
    plasma baseline); it is ``None`` when the record carries less than
    ``min_baseline_s`` before ``tstart`` -- the detector then falls back to its
    own leading fraction of the cropped record, which lies inside the search
    stretch, and ``flags`` says ``baseline_inside_search``.
    """

    t: np.ndarray
    y: np.ndarray
    baseline_mask: np.ndarray | None
    search: np.ndarray
    flags: tuple[str, ...]

    def detect(self, rule: Mapping[str, Any]):
        """Run :func:`vaft.process.onset.active_window` with ``rule`` on this record."""
        from vaft.process.onset import active_window

        return active_window(
            self.t, self.y, reference_mask=self.baseline_mask, search_mask=self.search, **rule
        )


def crop_to_span(
    time: Any,
    values: Any,
    *,
    baseline_start: float,
    tstart: float,
    tend: float,
    min_baseline_s: float | None = None,
) -> CroppedRecord:
    """Crop a record to ``[baseline_start, tend)`` and split it at ``tstart``.

    The one crop rule every reader of the plasma-timing policy applies -- the
    ODS-side composer and the raw-side mapper -- so the two cannot drift.
    Raises :class:`ValueError` when ``time`` and ``values`` differ in length.
    """
    if min_baseline_s is None:
        min_baseline_s = MIN_BASELINE_S
    t = np.asarray(time, dtype=float).reshape(-1)
    y = np.asarray(values, dtype=float).reshape(-1)
    if t.size != y.size:
        raise ValueError(f"time has {t.size} samples but the signal has {y.size}")
    keep = (t >= float(baseline_start)) & (t < float(tend))
    t, y = t[keep], y[keep]
    baseline = t < float(tstart)
    covered = float(t[baseline][-1] - t[baseline][0]) if baseline.sum() > 1 else 0.0
    if covered < float(min_baseline_s):
        return CroppedRecord(t, y, None, ~baseline, ("baseline_inside_search",))
    return CroppedRecord(t, y, baseline, ~baseline, ())

#: A baseline stretch shorter than this (a product built from the plasma
#: range onward) is not trusted on its own: the detectors then use their own
#: leading fraction of the cropped record, which lies inside the search
#: stretch, and the consumer flags ``baseline_inside_search``.
MIN_BASELINE_S = 5.0e-3

#: The rule blocks of ``plasma_timing`` whose keys are keyword arguments of
#: :func:`vaft.process.onset.active_window`.
_PLASMA_TIMING_RULE_BLOCKS = ("h_alpha", "ip")


@dataclass(frozen=True)
class PlasmaTimingPolicy:
    """The configured plasma-timing policy.

    ``window`` is the shared plasma-analysis range every consumer searches
    inside; ``baseline_lead_s`` the stretch before it whose samples are the
    baseline.  ``h_alpha``, ``ip`` and each ``lines[label]`` entry
    are keyword arguments of :func:`vaft.process.onset.active_window`, keyed
    by the signal they were tuned on; ``usability`` and ``agreement`` are the
    channel checks and cross-check tolerances ``vaft.omas.plasma_timing``
    applies.  The generic detectors carry none of these numbers.
    """

    window: DiagnosticsTimePolicy
    baseline_lead_s: float
    h_alpha: Mapping[str, Any]
    lines: Mapping[str, Mapping[str, Any]]
    ip: Mapping[str, Any]
    usability: Mapping[str, float]
    agreement: Mapping[str, float]

    @property
    def baseline_start(self) -> float:
        """Where the baseline stretch begins: ``window.tstart - baseline_lead_s``."""
        return float(self.window.tstart - self.baseline_lead_s)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "window": self.window.as_dict(),
            "baseline_lead_s": self.baseline_lead_s,
            "h_alpha": dict(self.h_alpha),
            "lines": {label: dict(rule) for label, rule in self.lines.items()},
            "ip": dict(self.ip),
            "usability": dict(self.usability),
            "agreement": dict(self.agreement),
        }


#: ``active_window`` arguments every call site supplies from the record
#: itself; a rule may not set them.
_ACTIVE_WINDOW_RESERVED = frozenset({"reference_mask", "search_mask", "fs"})


def _coerce_rule_value(key: str, value: Any, annotation: str, *, context: str) -> Any:
    """Coerce one yaml value to the parameter's annotated type, or refuse."""
    kinds = {part.strip() for part in annotation.split("|")}
    if value is None:
        if "None" in kinds:
            return None
        raise VestConfigurationError(f"{context}: parameter {key!r} may not be null")
    if "str" in kinds:
        if isinstance(value, str) and value:
            return value
        raise VestConfigurationError(f"{context}: parameter {key!r} must be a non-empty string")
    if "bool" in kinds:
        if isinstance(value, bool):
            return value
        raise VestConfigurationError(f"{context}: parameter {key!r} must be true or false")
    if isinstance(value, bool):
        raise VestConfigurationError(f"{context}: parameter {key!r} must be numeric, not a boolean")
    number = _required_number({key: value}, key, context=context)
    if not np.isfinite(number):
        raise VestConfigurationError(f"{context}: parameter {key!r} must be finite")
    if "int" in kinds:
        if number != int(number):
            raise VestConfigurationError(f"{context}: parameter {key!r} must be an integer")
        return int(number)
    return number


def _signature_rule(func: Any, rule: Any, *, reserved: frozenset, context: str) -> Dict[str, Any]:
    """Validate one rule block against ``func``'s keyword-only parameters.

    Every key must be a keyword-only parameter of the detector other than the
    ones the caller derives from the record (``reserved``), and every value is
    coerced to the parameter's annotated type -- a boolean for a numeric
    parameter, a fraction for an integer count, a null for a required number
    are configuration errors.
    """
    import inspect

    if not isinstance(rule, Mapping) or not rule:
        raise VestConfigurationError(f"{context}: must be a non-empty mapping")
    parameters = inspect.signature(func).parameters
    allowed = {
        name
        for name, p in parameters.items()
        if p.kind is inspect.Parameter.KEYWORD_ONLY and name not in reserved
    }
    unknown = sorted(set(rule) - allowed)
    if unknown:
        raise VestConfigurationError(
            f"{context}: {', '.join(repr(k) for k in unknown)} "
            f"{'is' if len(unknown) == 1 else 'are'} not a configurable keyword argument of "
            f"{func.__module__}.{func.__name__}"
        )
    return {
        key: _coerce_rule_value(key, value, str(parameters[key].annotation), context=context)
        for key, value in rule.items()
    }


def _active_window_rule(rule: Any, *, context: str) -> Dict[str, Any]:
    """Validate one rule block against :func:`vaft.process.onset.active_window`."""
    from vaft.process.onset import active_window

    return _signature_rule(active_window, rule, reserved=_ACTIVE_WINDOW_RESERVED, context=context)


#: ``zero_crossing_after_excursion`` arguments the caller supplies from the
#: record and the anchoring event; a rule may not set them.
_ZERO_CROSSING_RESERVED = frozenset({"anchor_time", "reference_mask", "search_mask"})


#: ``robust_peak`` arguments the caller supplies from the record; a rule may not set them.
_ROBUST_PEAK_RESERVED = frozenset({"reference_mask", "search_mask", "fs"})


def _robust_peak_rule(rule: Any, *, context: str) -> Dict[str, Any]:
    """Validate one rule block against :func:`vaft.process.onset.robust_peak`."""
    from vaft.process.onset import PEAK_POLARITIES, robust_peak

    out = _signature_rule(robust_peak, rule, reserved=_ROBUST_PEAK_RESERVED, context=context)
    polarity = out.get("polarity")
    if polarity is not None and polarity not in PEAK_POLARITIES:
        raise VestConfigurationError(
            f"{context}: 'polarity' must be one of {', '.join(PEAK_POLARITIES)}, not {polarity!r}"
        )
    return out


def _zero_crossing_rule(rule: Any, *, context: str) -> Dict[str, Any]:
    """Validate one rule block against
    :func:`vaft.process.onset.zero_crossing_after_excursion`."""
    from vaft.process.onset import zero_crossing_after_excursion

    return _signature_rule(
        zero_crossing_after_excursion, rule, reserved=_ZERO_CROSSING_RESERVED, context=context
    )


def _number_block(block: Any, keys: Sequence[str], *, context: str) -> Dict[str, float]:
    """Read the named non-negative numbers; a ``*_fraction`` must lie in [0, 1]
    and a ``*_level`` or ``min_samples`` must be positive."""
    if not isinstance(block, Mapping):
        raise VestConfigurationError(f"{context}: must be a mapping")
    out = {key: _required_number(block, key, context=context) for key in keys}
    for key, value in out.items():
        if not np.isfinite(value) or value < 0.0:
            raise VestConfigurationError(f"{context}: parameter {key!r} must be finite and >= 0")
        if key.endswith("_fraction") and value > 1.0:
            raise VestConfigurationError(f"{context}: parameter {key!r} is a fraction and must be <= 1")
        if (key.endswith("_level") or key == "min_samples") and value <= 0.0:
            raise VestConfigurationError(f"{context}: parameter {key!r} must be positive")
    return out


PLASMA_TIMING_USABILITY_KEYS = (
    "min_samples",
    "min_finite_fraction",
    "rail_level",
    "rail_fraction",
    "max_railed_fraction",
    "min_baseline_mad",
    "min_valid_fraction",
)
PLASMA_TIMING_AGREEMENT_KEYS = ("onset_tolerance_s", "lag_tolerance_s", "offset_tolerance_s")


def resolve_plasma_timing_policy(*, info_file: str | None = None) -> PlasmaTimingPolicy:
    """Return the configured plasma-timing policy.

    ``window`` names one of the ``diagnostics_time_policies`` windows -- the
    shared plasma-analysis range -- and is resolved without any analysis
    override, so the stage's ``tstart``/``tend`` arguments never move it.
    Every rule block is checked against ``active_window``'s signature here,
    so a misspelled parameter is a configuration error at load time rather
    than a ``TypeError`` inside a detector.
    """
    content = _policy_document(info_file)
    document = content.get(PLASMA_TIMING_KEY)
    context = PLASMA_TIMING_KEY
    if not isinstance(document, Mapping):
        raise VestConfigurationError(
            f"VEST configuration defines no {PLASMA_TIMING_KEY!r} section"
        )
    window_name = document.get("window")
    windows = resolve_diagnostics_time_policies(info_file=info_file).windows
    if not isinstance(window_name, str) or window_name not in windows:
        raise VestConfigurationError(
            f"{context}: 'window' must name a configured diagnostics time window; "
            f"configured windows: {', '.join(sorted(windows))}"
        )
    lead = _required_number(document, "baseline_lead_s", context=context)
    if not np.isfinite(lead) or lead < 0.0:
        raise VestConfigurationError(f"{context}: 'baseline_lead_s' must be finite and >= 0")
    rules = {
        name: _active_window_rule(document.get(name), context=f"{context}: {name}")
        for name in _PLASMA_TIMING_RULE_BLOCKS
    }
    raw_lines = document.get("lines", {})
    if raw_lines is None:
        raw_lines = {}
    if not isinstance(raw_lines, Mapping):
        raise VestConfigurationError(f"{context}: 'lines' must be a mapping of label -> rule")
    lines = {
        str(label): _active_window_rule(rule, context=f"{context}: lines[{label!r}]")
        for label, rule in raw_lines.items()
    }
    return PlasmaTimingPolicy(
        window=windows[window_name],
        baseline_lead_s=lead,
        h_alpha=rules["h_alpha"],
        lines=lines,
        ip=rules["ip"],
        usability=_number_block(
            document.get("usability"), PLASMA_TIMING_USABILITY_KEYS, context=f"{context}: usability"
        ),
        agreement=_number_block(
            document.get("agreement"), PLASMA_TIMING_AGREEMENT_KEYS, context=f"{context}: agreement"
        ),
    )


DISCHARGE_TIMING_KEY = "discharge_timing"
DISCHARGE_TIMING_LOOP_SELECTIONS = ("inboard_midplane",)


@dataclass(frozen=True)
class DischargeTimingPolicy:
    """The configured discharge-timing policy.

    Actuator events, independent of :class:`PlasmaTimingPolicy`: ``coil``
    is the per-coil onset rule (keyword arguments of
    :func:`vaft.process.onset.active_window`, run on ``|I - baseline|``),
    ``ohmic_coil`` names the solenoid drive whose onset anchors the
    loop-voltage excursion, ``loop_voltage`` says which flux loop is read and
    whether a stored voltage is preferred to ``-d(flux)/dt``, and ``vloop`` is
    the zero-crossing rule (keyword arguments of
    :func:`vaft.process.onset.zero_crossing_after_excursion`).  ``window``
    and ``baseline_lead_s`` have the same meaning as in the plasma policy so
    :func:`vaft.omas.plasma_timing.analysis_span` accepts either.
    """

    window: DiagnosticsTimePolicy
    baseline_lead_s: float
    ohmic_coil: str
    loop_voltage: Mapping[str, Any]
    coil: Mapping[str, Any]
    vloop: Mapping[str, Any]

    @property
    def baseline_start(self) -> float:
        """Where the baseline stretch begins: ``window.tstart - baseline_lead_s``."""
        return float(self.window.tstart - self.baseline_lead_s)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "window": self.window.as_dict(),
            "baseline_lead_s": self.baseline_lead_s,
            "ohmic_coil": self.ohmic_coil,
            "loop_voltage": dict(self.loop_voltage),
            "coil": dict(self.coil),
            "vloop": dict(self.vloop),
        }


def resolve_discharge_timing_policy(*, info_file: str | None = None) -> DischargeTimingPolicy:
    """Return the configured discharge-timing policy.

    Validated like :func:`resolve_plasma_timing_policy`: the window must be a
    configured diagnostics time window, ``ohmic_coil`` a non-empty name,
    ``loop_voltage.selection`` one of ``inboard_midplane``, and the two rule
    blocks are checked against their detectors' signatures at load time.
    """
    content = _policy_document(info_file)
    document = content.get(DISCHARGE_TIMING_KEY)
    context = DISCHARGE_TIMING_KEY
    if not isinstance(document, Mapping):
        raise VestConfigurationError(
            f"VEST configuration defines no {DISCHARGE_TIMING_KEY!r} section"
        )
    window_name = document.get("window")
    windows = resolve_diagnostics_time_policies(info_file=info_file).windows
    if not isinstance(window_name, str) or window_name not in windows:
        raise VestConfigurationError(
            f"{context}: 'window' must name a configured diagnostics time window; "
            f"configured windows: {', '.join(sorted(windows))}"
        )
    lead = _required_number(document, "baseline_lead_s", context=context)
    if not np.isfinite(lead) or lead < 0.0:
        raise VestConfigurationError(f"{context}: 'baseline_lead_s' must be finite and >= 0")
    ohmic_coil = document.get("ohmic_coil")
    if not isinstance(ohmic_coil, str) or not ohmic_coil.strip():
        raise VestConfigurationError(f"{context}: 'ohmic_coil' must name a pf_active coil")
    loop_voltage = document.get("loop_voltage")
    if not isinstance(loop_voltage, Mapping):
        raise VestConfigurationError(f"{context}: 'loop_voltage' must be a mapping")
    selection = loop_voltage.get("selection")
    if selection not in DISCHARGE_TIMING_LOOP_SELECTIONS:
        raise VestConfigurationError(
            f"{context}: loop_voltage.selection must be one of "
            f"{', '.join(DISCHARGE_TIMING_LOOP_SELECTIONS)}, not {selection!r}"
        )
    prefer = loop_voltage.get("prefer_measured_voltage", True)
    if not isinstance(prefer, bool):
        raise VestConfigurationError(
            f"{context}: loop_voltage.prefer_measured_voltage must be true or false"
        )
    unknown = sorted(set(loop_voltage) - {"selection", "prefer_measured_voltage"})
    if unknown:
        raise VestConfigurationError(
            f"{context}: loop_voltage has unknown keys {', '.join(repr(k) for k in unknown)}"
        )
    return DischargeTimingPolicy(
        window=windows[window_name],
        baseline_lead_s=lead,
        ohmic_coil=ohmic_coil.strip(),
        loop_voltage={"selection": str(selection), "prefer_measured_voltage": prefer},
        coil=_active_window_rule(document.get("coil"), context=f"{context}: coil"),
        vloop=_zero_crossing_rule(document.get("vloop"), context=f"{context}: vloop"),
    )


PLASMA_FEATURES_KEY = "plasma_features"
PLASMA_FEATURES_WINDOWS = ("plasma_timing",)
#: The H-alpha label; ``lines`` may not carry it (it is the ``h_alpha`` block).
#: ``vaft.omas.plasma_timing.HALPHA_LABEL`` is the same string; the omas
#: composer asserts so at import.
PLASMA_FEATURES_HALPHA_LABEL = "H-alpha_6563"
_PLASMA_FEATURES_RULE_BLOCKS = ("ip", "h_alpha", "diamagnetic")


@dataclass(frozen=True)
class PlasmaFeaturesPolicy:
    """The configured plasma-features policy.

    ``window`` names where the peaks are measured -- ``plasma_timing``, the
    window :func:`vaft.omas.plasma_timing.plasma_timing` found, is the only
    value; nothing is measured over the analysis range.  ``ip``, ``h_alpha``,
    each ``lines[label]`` and ``diamagnetic`` are keyword arguments of
    :func:`vaft.process.onset.robust_peak`, keyed by the signal they were
    tuned on.  ``ip_ramp_end`` is optional and reserved: ``None`` unless a
    block is configured, and never required by any consumer.
    """

    window: str
    ip: Mapping[str, Any]
    h_alpha: Mapping[str, Any]
    lines: Mapping[str, Mapping[str, Any]]
    diamagnetic: Mapping[str, Any]
    ip_ramp_end: Mapping[str, Any] | None = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "window": self.window,
            "ip": dict(self.ip),
            "h_alpha": dict(self.h_alpha),
            "lines": {label: dict(rule) for label, rule in self.lines.items()},
            "diamagnetic": dict(self.diamagnetic),
            "ip_ramp_end": None if self.ip_ramp_end is None else dict(self.ip_ramp_end),
        }


def resolve_plasma_features_policy(*, info_file: str | None = None) -> PlasmaFeaturesPolicy:
    """Return the configured plasma-features policy.

    Every rule block is checked against ``robust_peak``'s signature at load
    time; ``lines`` may not carry the H-alpha label (that is the ``h_alpha``
    block); ``ip_ramp_end`` is validated only when present.
    """
    content = _policy_document(info_file)
    document = content.get(PLASMA_FEATURES_KEY)
    context = PLASMA_FEATURES_KEY
    if not isinstance(document, Mapping):
        raise VestConfigurationError(
            f"VEST configuration defines no {PLASMA_FEATURES_KEY!r} section"
        )
    window = document.get("window")
    if window not in PLASMA_FEATURES_WINDOWS:
        raise VestConfigurationError(
            f"{context}: 'window' must be one of {', '.join(PLASMA_FEATURES_WINDOWS)}, not {window!r}"
        )
    rules = {
        name: _robust_peak_rule(document.get(name), context=f"{context}: {name}")
        for name in _PLASMA_FEATURES_RULE_BLOCKS
    }
    raw_lines = document.get("lines", {})
    if raw_lines is None:
        raw_lines = {}
    if not isinstance(raw_lines, Mapping):
        raise VestConfigurationError(f"{context}: 'lines' must be a mapping of label -> rule")
    if PLASMA_FEATURES_HALPHA_LABEL in raw_lines:
        raise VestConfigurationError(
            f"{context}: lines may not carry {PLASMA_FEATURES_HALPHA_LABEL!r}; H-alpha is the 'h_alpha' block"
        )
    lines = {
        str(label): _robust_peak_rule(rule, context=f"{context}: lines[{label!r}]")
        for label, rule in raw_lines.items()
    }
    ramp_end = document.get("ip_ramp_end")
    return PlasmaFeaturesPolicy(
        window=str(window),
        ip=rules["ip"],
        h_alpha=rules["h_alpha"],
        lines=lines,
        diamagnetic=rules["diamagnetic"],
        ip_ramp_end=None if ramp_end is None else _robust_peak_rule(
            ramp_end, context=f"{context}: ip_ramp_end"
        ),
    )


AGREEMENT_CONSISTENT = "consistent"
AGREEMENT_IP_BEFORE_HALPHA = "ip_before_halpha"
AGREEMENT_HALPHA_LEADS_IP_LARGE = "halpha_leads_ip_large"


def onset_agreement(onset_delta: float, tolerances: Mapping[str, float]) -> str:
    """How the current's onset relates to the light's, in the one vocabulary both readers use.

    ``onset_delta`` is the current's onset minus the light's; the policy's
    ``agreement`` block sets how much earlier (``onset_tolerance_s``) or later
    (``lag_tolerance_s``) the current may start before the pair disagrees.
    """
    if onset_delta < -float(tolerances["onset_tolerance_s"]):
        return AGREEMENT_IP_BEFORE_HALPHA
    if onset_delta > float(tolerances["lag_tolerance_s"]):
        return AGREEMENT_HALPHA_LEADS_IP_LARGE
    return AGREEMENT_CONSISTENT


def build_window_time_axis(
    source_time: Any,
    tstart: float,
    tend: float,
    dt: float,
) -> np.ndarray:
    """Build the half-open target grid for one window, clipped to real coverage.

    The result never extrapolates: it is confined to
    ``[max(tstart, source[0]), min(tend, source[-1]))``.  A component whose
    acquisition is shorter than its configured window therefore realizes a
    narrower span rather than a fabricated one, and the caller can report that
    clipping honestly.
    """
    source = np.asarray(source_time, dtype=float).reshape(-1)
    tstart, tend, dt = float(tstart), float(tend), float(dt)
    if not all(np.isfinite([tstart, tend, dt])):
        raise VestConfigurationError("Time window tstart, tend, and dt must be finite")
    if tend <= tstart:
        raise VestConfigurationError("Time window tend must be greater than tstart")
    if dt <= 0.0:
        raise VestConfigurationError(
            "Time window dt must be positive; a native timebase is an explicit mapper mode"
        )
    if source.size == 0:
        raise VestConfigurationError("Cannot build a time axis from an empty source timebase")
    start = max(tstart, float(source[0]))
    end = min(tend, float(source[-1]))
    if end <= start:
        raise VestConfigurationError(
            f"Requested window [{tstart}, {tend}) does not overlap the source coverage "
            f"[{float(source[0])}, {float(source[-1])}]"
        )
    axis = np.arange(start, end, dt, dtype=float)
    if axis.size == 0:
        raise VestConfigurationError(
            f"Requested window [{tstart}, {tend}) produces an empty grid at dt={dt}"
        )
    return axis


def _normalize_shot_key(source: Any) -> str:
    try:
        return str(int(source))
    except Exception:
        return str(source)


def _shot_block(content: Mapping[Any, Any], shot: Any) -> Any:
    """The shot-keyed override block of a loaded mapping, or ``None``.

    ``yaml.safe_load`` keeps an unquoted ``39915:`` key as an ``int`` and a
    quoted one as a ``str``, and vest.yaml's own shot blocks are unquoted, so
    a lookup by the string :func:`_normalize_shot_key` returns alone never
    finds them.  Both spellings are tried, the file's own first.
    """
    try:
        number = int(shot)
    except (TypeError, ValueError):
        return content.get(_normalize_shot_key(shot))
    block = content.get(number)
    return block if block is not None else content.get(str(number))


def raw_database_info(file: str, shot: int, key: str) -> Dict[str, Dict[str, Any]]:
    """
    Return channel metadata for a system key from a YAML source.

    The returned structure is normalized as
    ``{"labels": {...}, "fields": {...}, "gains": {...}}``
    where channel indices are string keys.
    """
    info_file = _resolve_info_file_path(file)
    content = load_yaml(info_file)

    default_block = content.get("0") or content.get(0) or content.get("static") or {}
    shot_block = _shot_block(content, shot) or {}
    merged_block = _deep_merge(default_block, shot_block)

    key_block = merged_block.get(key, {})
    if not isinstance(key_block, Mapping):
        raise ValueError(f"No valid mapping found for key '{key}' in '{info_file}'")

    labels: Dict[str, Any] = {}
    fields: Dict[str, Any] = {}
    gains: Dict[str, Any] = {}

    for channel_index, channel_info in key_block.items():
        channel_key = str(channel_index)
        if not isinstance(channel_info, Mapping):
            continue
        label = channel_info.get("label", channel_info.get("name", channel_key))
        field = channel_info.get("field")
        gain = channel_info.get("gain", 1.0)
        labels[channel_key] = label
        fields[channel_key] = field
        gains[channel_key] = gain

    if not fields:
        raise ValueError(f"No channel definitions for key '{key}' in '{info_file}'")

    return {"labels": labels, "fields": fields, "gains": gains}


def load_raw_data(
    source: str, field: str | int, options: Optional[Dict[str, Any]] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Load raw data by delegating DB access to `vaft.database.raw`."""
    if options is None:
        options = {}

    source_type = options.get("source_type", "shot")

    if source_type == "shot":
        try:
            numeric_field = int(field)
            loaded = raw_db.load(int(source), numeric_field)
        except (TypeError, ValueError):
            loaded = raw_db.vest_load_by_name(int(source), str(field))
        return raw_db.require_signal(
            loaded,
            shot=int(source),
            field=field,
            signal_name=str(field),
        )

    file_format = options.get("file_format", "mat")
    if file_format != "mat":
        raise ValueError(f"Unsupported file format: {file_format}")

    from scipy.io import loadmat

    mat_data = loadmat(source)
    time = np.asarray(mat_data.get("time", np.array([]))).reshape(-1)
    data = np.asarray(mat_data.get(str(field), np.array([]))).reshape(-1)
    return time, data


def process_signal(
    time: np.ndarray, data: np.ndarray, options: Optional[Dict[str, Any]] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Deprecated wrapper for :func:`vaft.process.process_signal`."""
    warnings.warn(
        "vaft.machine_mapping.utils.process_signal() is deprecated; it will be removed in vaft 0.11.0. "
        "Use vaft.process.process_signal().",
        DeprecationWarning,
        stacklevel=2,
    )
    return process_signal_impl(time, data, options)


def get_diagnostic_info(
    source: str, diagnostic_type: str, options: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    if options is None:
        options = {}

    source_type = options.get("source_type", "shot")
    info_file = _resolve_info_file_path(options.get("info_file"))
    info = load_yaml(info_file)

    if source_type == "shot":
        shot_block = _shot_block(info, source)
        default_block = info.get("0") or info.get(0) or info.get("static") or info
        # A shot block is a sparse override (vest.yaml's carry `pf_active`
        # gains only), so it answers only for what it holds; everything else
        # is still the default block's.
        if isinstance(shot_block, Mapping) and diagnostic_type in shot_block:
            block = shot_block
        else:
            block = default_block
    else:
        block = info

    if diagnostic_type not in block:
        raise ValueError(
            f"No information found for diagnostic '{diagnostic_type}' in '{info_file}'"
        )

    return block[diagnostic_type]


def get_static_info(
    source: str, diagnostic_type: str, options: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    if options is None:
        options = {}

    source_type = options.get("source_type", "shot")
    info_file = _resolve_info_file_path(options.get("info_file"))
    info = load_yaml(info_file)

    def pick_block() -> Dict[str, Any]:
        if source_type != "shot":
            return info
        shot_block = _shot_block(info, source)
        # A sparse shot override answers only for what it holds (see
        # get_diagnostic_info); otherwise the default block does.
        if isinstance(shot_block, Mapping) and (
            diagnostic_type in shot_block
            or diagnostic_type in (shot_block.get("static") or {})
        ):
            return shot_block
        return info.get("0") or info.get(0) or info

    block = pick_block()

    if isinstance(block, dict) and "static" in block:
        static = block.get("static") or {}
        if diagnostic_type not in static:
            raise ValueError(
                f"No static information for '{diagnostic_type}' in '{info_file}'"
            )
        return static[diagnostic_type]

    if diagnostic_type in block:
        return block[diagnostic_type]

    for _, group in (block or {}).items():
        if isinstance(group, dict) and diagnostic_type in group:
            return group[diagnostic_type]

    raise ValueError(f"No static information found for '{diagnostic_type}' in '{info_file}'")


def process_static_geometry(ods: Any, diagnostic_type: str, static_info: Dict[str, Any]) -> None:
    if "geometry" not in static_info:
        return

    geometry = static_info["geometry"]

    if diagnostic_type == "flux_loop":
        for i, loop in enumerate(geometry.get("loops", [])):
            set_path(ods, f"flux_loop.loop.{i}.position.r", loop.get("r", 0.0))
            set_path(ods, f"flux_loop.loop.{i}.position.z", loop.get("z", 0.0))
            # No toroidal angle: a flux loop is a continuous loop encircling
            # the machine axis, so it has no scalar phi to write (see
            # FLUX_LOOP_IS_AXISYMMETRIC in .magnetics). A 0.0 here would be a
            # placeholder indistinguishable from a sensor genuinely sitting at
            # 12 o'clock.
            set_path(ods, f"flux_loop.loop.{i}.area", loop.get("area", 0.0))

    elif diagnostic_type == "b_field_pol_probe":
        for i, probe in enumerate(geometry.get("probes", [])):
            set_path(ods, f"b_field_pol_probe.probe.{i}.position.r", probe.get("r", 0.0))
            set_path(ods, f"b_field_pol_probe.probe.{i}.position.z", probe.get("z", 0.0))
            if probe.get("phi") is not None:
                set_path(ods, f"b_field_pol_probe.probe.{i}.position.phi", probe["phi"])
            set_path(ods, f"b_field_pol_probe.probe.{i}.orientation.r", probe.get("orientation_r", 0.0))
            set_path(ods, f"b_field_pol_probe.probe.{i}.orientation.z", probe.get("orientation_z", 0.0))
            set_path(ods, f"b_field_pol_probe.probe.{i}.orientation.phi", probe.get("orientation_phi", 0.0))

    elif diagnostic_type == "rogowski_coil":
        # These legacy helpers write a top-level
        # `rogowski_coil.coil.<i>.*` path that is not the canonical IMAS
        # location (`magnetics.rogowski_coil.<i>.*`) and does not match the DD
        # geometry convention (`position[:]` contour, `turns_per_metre`).
        # Refuse rather than silently populating the wrong structure; the
        # canonical mapping lives in vaft.machine_mapping.magnetics.
        raise VestConfigurationError(
            "Legacy rogowski_coil static helpers write the non-canonical "
            "'rogowski_coil.coil.*' path; use "
            "vaft.machine_mapping.magnetics._map_rogowski_coils, which writes "
            "magnetics.rogowski_coil.* (issue #215)"
        )


def process_static_channels(ods: Any, diagnostic_type: str, static_info: Dict[str, Any]) -> None:
    if "channels" not in static_info:
        return

    channels = static_info["channels"]

    if diagnostic_type == "flux_loop":
        for i, channel in enumerate(channels):
            set_path(ods, f"flux_loop.loop.{i}.name", channel.get("name", f"FL{i}"))
            set_path(ods, f"flux_loop.loop.{i}.gain", channel.get("gain", 1.0))
            set_path(ods, f"flux_loop.loop.{i}.offset", channel.get("offset", 0.0))
            set_path(
                ods,
                f"flux_loop.loop.{i}.calibration_factor",
                channel.get("calibration_factor", 1.0),
            )

    elif diagnostic_type == "b_field_pol_probe":
        for i, channel in enumerate(channels):
            set_path(ods, f"b_field_pol_probe.probe.{i}.name", channel.get("name", f"BP{i}"))
            set_path(ods, f"b_field_pol_probe.probe.{i}.gain", channel.get("gain", 1.0))
            set_path(ods, f"b_field_pol_probe.probe.{i}.offset", channel.get("offset", 0.0))
            set_path(
                ods,
                f"b_field_pol_probe.probe.{i}.calibration_factor",
                channel.get("calibration_factor", 1.0),
            )

    elif diagnostic_type == "rogowski_coil":
        # These legacy helpers write a top-level
        # `rogowski_coil.coil.<i>.*` path that is not the canonical IMAS
        # location (`magnetics.rogowski_coil.<i>.*`) and does not match the DD
        # geometry convention (`position[:]` contour, `turns_per_metre`).
        # Refuse rather than silently populating the wrong structure; the
        # canonical mapping lives in vaft.machine_mapping.magnetics.
        raise VestConfigurationError(
            "Legacy rogowski_coil static helpers write the non-canonical "
            "'rogowski_coil.coil.*' path; use "
            "vaft.machine_mapping.magnetics._map_rogowski_coils, which writes "
            "magnetics.rogowski_coil.* (issue #215)"
        )


def get_metadata(source: str, options: dict | None = None) -> dict[str, Any]:
    if options is None:
        options = {}

    source_type = options.get("source_type", "shot")
    metadata_type = options.get("metadata_type", "all")
    _ = metadata_type  # Reserved for future metadata filtering.

    if source_type == "shot":
        return {
            "shot": int(source),
            "timestamp": datetime.datetime.now().isoformat(),
            "source_type": "shot",
        }
    return {
        "file": source,
        "timestamp": datetime.datetime.now().isoformat(),
        "source_type": "file",
    }


def _scaled_uncertainty(values: Any, relative_error: float):
    array = np.abs(float(relative_error) * np.asarray(values, dtype=float))
    if array.ndim == 0:
        return float(array)
    return array


def _annotate_series(
    ods: Any,
    base_path: str,
    relative_error: float,
    time_source_path: str | None = None,
) -> None:
    data_path = f"{base_path}.data"
    if not path_exists(ods, data_path):
        return
    if time_source_path is not None and path_exists(ods, time_source_path):
        set_path(ods, f"{base_path}.time", get_path(ods, time_source_path))
    set_path(ods, f"{base_path}.data_error_upper", _scaled_uncertainty(get_path(ods, data_path), relative_error))


def _load_magnetics_channel_groups() -> dict[str, list[int]]:
    """Constraint groups of the registry sensors, by IDS index within each kind.

    Positions come from the ``vest.yaml`` sensor registry and the
    family boundaries are the mapper's own constants, so neither is restated
    here. A fresh dict is returned each call.
    """
    # Imported here: vaft.machine_mapping.magnetics imports this module.
    from .magnetics import (
        INBOARD_FLUX_LOOP_MAX_R,
        INBOARD_PROBE_MAX_R,
        OUTBOARD_FLUX_LOOP_MIN_R,
        OUTBOARD_PROBE_MIN_R,
        SIDE_PROBE_MIN_ABS_Z,
    )
    from .magnetics_registry import FLUX_LOOP_KIND, resolve_equilibrium_magnetics_sensors

    groups: dict[str, list[int]] = {
        "magnetics_bpol_inboard": [],
        "magnetics_bpol_side": [],
        "magnetics_bpol_outboard": [],
        "magnetics_flux_loop_inboard": [],
        "magnetics_flux_loop_outboard": [],
    }
    for sensor in resolve_equilibrium_magnetics_sensors(None):
        radial, vertical = sensor.r, sensor.z
        if sensor.kind == FLUX_LOOP_KIND:
            if radial < INBOARD_FLUX_LOOP_MAX_R:
                groups["magnetics_flux_loop_inboard"].append(sensor.kind_index)
            elif radial > OUTBOARD_FLUX_LOOP_MIN_R:
                groups["magnetics_flux_loop_outboard"].append(sensor.kind_index)
            continue
        if radial < INBOARD_PROBE_MAX_R:
            groups["magnetics_bpol_inboard"].append(sensor.kind_index)
        elif abs(vertical) > SIDE_PROBE_MIN_ABS_Z:
            groups["magnetics_bpol_side"].append(sensor.kind_index)
        elif radial > OUTBOARD_PROBE_MIN_R:
            groups["magnetics_bpol_outboard"].append(sensor.kind_index)
    return groups


def normalize_constraint_uncertainties(
    uncertainty: Sequence[float] | Mapping[str, float] | None = None,
) -> dict[str, float]:
    if uncertainty is None:
        return dict(DEFAULT_CONSTRAINT_UNCERTAINTIES)

    if isinstance(uncertainty, Mapping):
        normalized = dict(DEFAULT_CONSTRAINT_UNCERTAINTIES)
        unknown = set(uncertainty) - set(normalized)
        if unknown:
            unknown_text = ", ".join(sorted(str(item) for item in unknown))
            raise KeyError(f"Unknown uncertainty keys: {unknown_text}")
        normalized.update({key: float(value) for key, value in uncertainty.items()})
        return normalized

    values = tuple(float(value) for value in uncertainty)
    if len(values) != len(DEFAULT_CONSTRAINT_UNCERTAINTY_VECTOR):
        raise ValueError(
            "Constraint uncertainty vector must contain "
            f"{len(DEFAULT_CONSTRAINT_UNCERTAINTY_VECTOR)} entries"
        )

    return dict(zip(DEFAULT_CONSTRAINT_UNCERTAINTIES.keys(), values))


def apply_pf_active_current_uncertainties(ods: Any, relative_error: float | None = None) -> None:
    if not path_exists(ods, "pf_active.coil"):
        return
    if relative_error is None:
        relative_error = DEFAULT_CONSTRAINT_UNCERTAINTIES["pf_active_current"]
    for coil_index, _ in enumerate(get_path(ods, "pf_active.coil")):
        _annotate_series(
            ods,
            f"pf_active.coil.{coil_index}.current",
            relative_error,
            time_source_path="pf_active.time",
        )


def apply_tf_uncertainties(ods: Any, relative_error: float | None = None) -> None:
    if relative_error is None:
        relative_error = DEFAULT_CONSTRAINT_UNCERTAINTIES["tf_b_field_tor_vacuum_r"]
    _annotate_series(
        ods,
        "tf.b_field_tor_vacuum_r",
        relative_error,
        time_source_path="tf.time",
    )


def apply_magnetics_uncertainties(
    ods: Any,
    *,
    ip_relative_error: float | None = None,
    diamagnetic_flux_relative_error: float | None = None,
    bpol_inboard_relative_error: float | None = None,
    bpol_side_relative_error: float | None = None,
    bpol_outboard_relative_error: float | None = None,
    flux_loop_inboard_relative_error: float | None = None,
    flux_loop_outboard_relative_error: float | None = None,
    fl_correct_coeff: Sequence[float] | None = None,
) -> None:
    groups = _load_magnetics_channel_groups()

    if ip_relative_error is None:
        ip_relative_error = DEFAULT_CONSTRAINT_UNCERTAINTIES["magnetics_ip"]
    if diamagnetic_flux_relative_error is None:
        diamagnetic_flux_relative_error = DEFAULT_CONSTRAINT_UNCERTAINTIES["magnetics_diamagnetic_flux"]
    if bpol_inboard_relative_error is None:
        bpol_inboard_relative_error = DEFAULT_CONSTRAINT_UNCERTAINTIES["magnetics_bpol_inboard"]
    if bpol_side_relative_error is None:
        bpol_side_relative_error = DEFAULT_CONSTRAINT_UNCERTAINTIES["magnetics_bpol_side"]
    if bpol_outboard_relative_error is None:
        bpol_outboard_relative_error = DEFAULT_CONSTRAINT_UNCERTAINTIES["magnetics_bpol_outboard"]
    if flux_loop_inboard_relative_error is None:
        flux_loop_inboard_relative_error = DEFAULT_CONSTRAINT_UNCERTAINTIES["magnetics_flux_loop_inboard"]
    if flux_loop_outboard_relative_error is None:
        flux_loop_outboard_relative_error = DEFAULT_CONSTRAINT_UNCERTAINTIES["magnetics_flux_loop_outboard"]

    _annotate_series(ods, "magnetics.ip.0", ip_relative_error)
    _annotate_series(
        ods,
        "magnetics.diamagnetic_flux.0",
        diamagnetic_flux_relative_error,
        time_source_path="magnetics.time",
    )

    if fl_correct_coeff is not None and path_exists(ods, "magnetics.flux_loop"):
        for flux_index, coeff in enumerate(fl_correct_coeff):
            flux_data_path = f"magnetics.flux_loop.{flux_index}.flux.data"
            if not path_exists(ods, flux_data_path):
                continue
            set_path(ods, flux_data_path, np.asarray(get_path(ods, flux_data_path), dtype=float) / float(coeff))

    for probe_index in groups["magnetics_bpol_inboard"]:
        _annotate_series(
            ods,
            f"magnetics.b_field_pol_probe.{probe_index}.field",
            bpol_inboard_relative_error,
            time_source_path="magnetics.time",
        )
    for probe_index in groups["magnetics_bpol_side"]:
        _annotate_series(
            ods,
            f"magnetics.b_field_pol_probe.{probe_index}.field",
            bpol_side_relative_error,
            time_source_path="magnetics.time",
        )
    for probe_index in groups["magnetics_bpol_outboard"]:
        _annotate_series(
            ods,
            f"magnetics.b_field_pol_probe.{probe_index}.field",
            bpol_outboard_relative_error,
            time_source_path="magnetics.time",
        )

    for flux_index in groups["magnetics_flux_loop_inboard"]:
        _annotate_series(
            ods,
            f"magnetics.flux_loop.{flux_index}.flux",
            flux_loop_inboard_relative_error,
            time_source_path="magnetics.time",
        )
    for flux_index in groups["magnetics_flux_loop_outboard"]:
        _annotate_series(
            ods,
            f"magnetics.flux_loop.{flux_index}.flux",
            flux_loop_outboard_relative_error,
            time_source_path="magnetics.time",
        )


def apply_default_constraint_uncertainties(
    ods: Any,
    uncertainty: Sequence[float] | Mapping[str, float] | None = None,
    *,
    fl_correct_coeff: Sequence[float] | None = None,
) -> None:
    normalized = normalize_constraint_uncertainties(uncertainty)
    apply_pf_active_current_uncertainties(ods, normalized["pf_active_current"])
    apply_tf_uncertainties(ods, normalized["tf_b_field_tor_vacuum_r"])
    apply_magnetics_uncertainties(
        ods,
        ip_relative_error=normalized["magnetics_ip"],
        diamagnetic_flux_relative_error=normalized["magnetics_diamagnetic_flux"],
        bpol_inboard_relative_error=normalized["magnetics_bpol_inboard"],
        bpol_side_relative_error=normalized["magnetics_bpol_side"],
        bpol_outboard_relative_error=normalized["magnetics_bpol_outboard"],
        flux_loop_inboard_relative_error=normalized["magnetics_flux_loop_inboard"],
        flux_loop_outboard_relative_error=normalized["magnetics_flux_loop_outboard"],
        fl_correct_coeff=fl_correct_coeff,
    )


__all__ = [
    "AGREEMENT_CONSISTENT",
    "AGREEMENT_HALPHA_LEADS_IP_LARGE",
    "AGREEMENT_IP_BEFORE_HALPHA",
    "DEFAULT_CONSTRAINT_UNCERTAINTIES",
    "DEFAULT_CONSTRAINT_UNCERTAINTY_VECTOR",
    "DIAGNOSTICS_TIME_POLICIES_KEY",
    "DISCHARGE_TIMING_KEY",
    "DiagnosticsTimePolicy",
    "DischargeTimingPolicy",
    "CroppedRecord",
    "DiagnosticsTimePolicyTable",
    "PRESSURE_UNIT_TO_PA",
    "MIN_BASELINE_S",
    "PLASMA_FEATURES_KEY",
    "PLASMA_TIMING_KEY",
    "PlasmaFeaturesPolicy",
    "PlasmaTimingPolicy",
    "VestConfigurationError",
    "apply_default_constraint_uncertainties",
    "apply_magnetics_uncertainties",
    "apply_pf_active_current_uncertainties",
    "apply_tf_uncertainties",
    "build_window_time_axis",
    "crop_to_span",
    "get_diagnostic_info",
    "get_metadata",
    "get_path",
    "get_static_info",
    "load_raw_data",
    "raw_database_info",
    "load_yaml",
    "normalize_constraint_uncertainties",
    "onset_agreement",
    "package_data_path",
    "path_count",
    "path_exists",
    "path_value",
    "process_signal",
    "process_static_channels",
    "process_static_geometry",
    "resolve_data_root",
    "resolve_diagnostics_time_policies",
    "resolve_discharge_timing_policy",
    "resolve_plasma_features_policy",
    "resolve_plasma_timing_policy",
    "set_path",
]
