"""Map the verified 2014 VEST AXUV DAQ CSVs into the SXR IDS."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np

from vaft.database.filedb import FileDB

from .utils import path_count, path_exists, path_value, set_path


AXUV_FIELDS = (210, 211, 212, 213)
_AXUV_IDENTIFIERS = tuple(f"axuv:1:{field}" for field in AXUV_FIELDS)
_AXUV_POLICY = "AXUV 1 DAQ fields 210-213, archival time (s), timebase policy: "
_AXUV_CONFLICT = "Conflicting AXUV channels already present in soft_x_rays IDS"


@dataclass(frozen=True)
class _AXUVRecord:
    traces: list[np.ndarray]
    source_paths: list[str]
    timebase: str

    @property
    def homogeneous(self) -> bool:
        time = self.traces[0][:, 0]
        return all(np.array_equal(time, trace[:, 0]) for trace in self.traces[1:])


def _axuv_shot_dir(db: FileDB, shot: int) -> Path:
    """Prefer the consolidated SXR archive and support the older AXUV layout."""
    canonical = db.legacy("soft_x_rays", shot) / "axuv"
    if canonical.exists() or canonical.is_symlink():
        return canonical
    return db.legacy("axuv", shot)


def _read_axuv(shot_dir: Path, shot: int) -> _AXUVRecord:
    """Load all channels after verifying provenance, identity, and CSV hashes."""
    shot = int(shot)
    manifest_path = shot_dir / "provenance.json"
    record = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(record, dict) or record.get("shot") != shot or record.get("diagnostic") != "axuv":
        raise ValueError(f"{manifest_path}: expected verified AXUV provenance for shot {shot}")
    channels = record.get("channels")
    if (not isinstance(channels, list) or len(channels) != len(AXUV_FIELDS)
            or not all(isinstance(item, dict) and item.get("field_code") in AXUV_FIELDS for item in channels)):
        raise ValueError(f"{manifest_path}: expected AXUV DAQ field codes 210–213")

    traces = []
    source_paths = []
    for logical_channel, (field, item) in enumerate(
        zip(AXUV_FIELDS, sorted(channels, key=lambda entry: entry["field_code"])), start=1
    ):
        filename = f"{field}.csv"
        expected = {
            "field_code": field, "file": filename, "array": "AXUV 1",
            "logical_channel": logical_channel, "unit": "V", "time_unit": "s",
        }
        if any(item.get(key) != value for key, value in expected.items()):
            raise ValueError(f"{manifest_path}: inconsistent AXUV field {field} metadata")
        source = shot_dir / filename
        payload = source.read_bytes()
        if hashlib.sha256(payload).hexdigest() != item.get("source_sha256"):
            raise ValueError(f"{source}: SHA-256 differs from AXUV provenance")
        trace = np.loadtxt(io.BytesIO(payload), delimiter=",", ndmin=2)
        if (not trace.size or trace.shape != (item.get("samples"), 2)
                or not np.isfinite(trace).all() or np.any(np.diff(trace[:, 0]) <= 0)):
            raise ValueError(f"{source}: expected finite time and voltage with a strictly increasing time axis")
        traces.append(trace)
        source_paths.append(str(source))

    source_paths.append(str(manifest_path))
    return _AXUVRecord(traces, source_paths, record.get("trigger", {}).get("timebase_policy", "unverified"))


def _validate_axuv_repeat(
    ods: Any, record: _AXUVRecord, stored_ids: list[str], sources: list[str], comment: str,
) -> None:
    """Require a complete, unambiguous match before reusing archived signals."""
    axuv_ids = [identifier for identifier in stored_ids if identifier.startswith("axuv:")]
    source_names = {Path(path).name for path in record.source_paths}
    axuv_sources = [path for path in sources if Path(path).name in source_names]
    if (sorted(axuv_ids) != sorted(_AXUV_IDENTIFIERS)
            or sorted(axuv_sources) != sorted(record.source_paths)
            or comment.count("timebase policy: ") != 1
            or f"{_AXUV_POLICY}{record.timebase}. Brightness" not in comment):
        raise ValueError(_AXUV_CONFLICT)

    homogeneous = len(stored_ids) == len(record.traces) and record.homogeneous
    stored_mode = path_value(ods, "soft_x_rays.ids_properties.homogeneous_time")
    if (not np.array_equal(stored_mode, int(homogeneous))
            or path_exists(ods, "soft_x_rays.time") != homogeneous
            or (homogeneous and not np.array_equal(path_value(ods, "soft_x_rays.time"), record.traces[0][:, 0]))):
        raise ValueError(_AXUV_CONFLICT)

    for identifier, trace in zip(_AXUV_IDENTIFIERS, record.traces):
        channel = f"soft_x_rays.channel.{stored_ids.index(identifier)}"
        if (not np.array_equal(path_value(ods, f"{channel}.brightness.data"), trace[None, :, 1])
                or not np.array_equal(path_value(ods, f"{channel}.brightness.time"), trace[:, 0])
                or not np.array_equal(path_value(ods, f"{channel}.validity_timed.time"), trace[:, 0])):
            raise ValueError(_AXUV_CONFLICT)


def _preflight_axuv(ods: Any, record: _AXUVRecord) -> _AXUVRecord | None:
    """Validate repeats against the original IDS and return only a new record."""
    from .soft_x_rays import _existing_sxr_source_files

    offset = path_count(ods, "soft_x_rays.channel")
    existing_sources = _existing_sxr_source_files(ods)
    comment = str(path_value(ods, "soft_x_rays.ids_properties.comment", ""))
    stored_ids = [str(path_value(ods, f"soft_x_rays.channel.{i}.identifier", "")) for i in range(offset)]
    if (any(identifier.startswith("axuv:") for identifier in stored_ids)
            or _AXUV_POLICY in comment or set(record.source_paths).intersection(existing_sources)):
        _validate_axuv_repeat(ods, record, stored_ids, existing_sources, comment)
        return None
    return record


def _append_axuv(ods: Any, record: _AXUVRecord) -> None:
    """Append a new record at the current offset after any digitizer writes."""
    from .soft_x_rays import (
        _clear_sxr_global_time,
        _existing_sxr_source_files,
        vfit_soft_x_rays_dynamic,
    )

    prefix = "soft_x_rays"
    offset = path_count(ods, f"{prefix}.channel")
    existing_sources = _existing_sxr_source_files(ods)
    comment_path = f"{prefix}.ids_properties.comment"
    comment = str(path_value(ods, comment_path, ""))
    traces = record.traces
    homogeneous = not offset and record.homogeneous
    existing_comment = f"{comment} " if offset and comment else ""
    set_path(ods, f"{prefix}.ids_properties.name", "VEST soft X-ray arrays" if offset else "VEST AXUV 1")
    set_path(ods, f"{prefix}.ids_properties.homogeneous_time", int(homogeneous))
    source_paths = dict.fromkeys([*existing_sources, *record.source_paths])
    set_path(ods, f"{prefix}.ids_properties.source", "; ".join(source_paths))
    set_path(ods, f"{prefix}.ids_properties.creation_date", datetime.now(timezone.utc).isoformat())
    set_path(
        ods, comment_path,
        f"{existing_comment}{_AXUV_POLICY}{record.timebase}. "
        "Brightness stores measured detector voltage (V) as a signal proxy. "
        "Channel identity is documented in the source provenance.",
    )
    if homogeneous:
        set_path(ods, f"{prefix}.time", traces[0][:, 0])
    else:
        _clear_sxr_global_time(ods)
    for index, (identifier, trace) in enumerate(zip(_AXUV_IDENTIFIERS, traces)):
        channel = f"{prefix}.channel.{offset + index}"
        set_path(ods, f"{channel}.name", f"AXUV 1 Ch {index + 1}")
        set_path(ods, f"{channel}.identifier", identifier)
        vfit_soft_x_rays_dynamic(
            ods, data=trace[:, 1:], time=trace[:, 0], channel_map=[{"source_column": 0}],
            channel_offset=offset + index, set_global_time=False,
        )


def axuv(ods: Any, shot: int, *, filedb_root: str | Path | None = None) -> None:
    """Map the verified AXUV archive into the soft X-ray IDS."""
    db = FileDB.from_config() if filedb_root is None else FileDB(filedb_root)
    record = _preflight_axuv(ods, _read_axuv(_axuv_shot_dir(db, shot), shot))
    if record is not None:
        _append_axuv(ods, record)


def axuv_from_filedb(
    shot: int, *, filedb_root: str | Path | None = None, consistency_check: bool = True
):
    """Build a shot-level AXUV ODS from the verified FileDB archive."""
    from omas import ODS

    ods = ODS(consistency_check=consistency_check)
    axuv(ods, shot, filedb_root=filedb_root)
    return ods
