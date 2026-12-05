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

from .utils import path_exists, set_path


AXUV_FIELDS = (210, 211, 212, 213)


@dataclass(frozen=True)
class _AXUVRecord:
    traces: list[np.ndarray]
    source_paths: list[str]
    timebase: str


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


def _append_axuv(ods: Any, record: _AXUVRecord) -> None:
    from .soft_x_rays import (
        _clear_sxr_global_time,
        _existing_sxr_channel_count,
        _existing_sxr_channel_identifiers,
        _existing_sxr_source_files,
        vfit_soft_x_rays_dynamic,
    )

    offset = _existing_sxr_channel_count(ods)
    existing_sources = _existing_sxr_source_files(ods)
    identifiers = [f"axuv:1:{field}" for field in AXUV_FIELDS]
    overlap = _existing_sxr_channel_identifiers(ods).intersection(identifiers)
    if overlap:
        if len(overlap) == len(identifiers) and set(record.source_paths).issubset(existing_sources):
            return
        raise ValueError("Conflicting AXUV channels already present in soft_x_rays IDS")

    traces = record.traces
    homogeneous = not offset and all(np.array_equal(traces[0][:, 0], trace[:, 0]) for trace in traces[1:])
    prefix = "soft_x_rays"
    comment_path = f"{prefix}.ids_properties.comment"
    existing_comment = ""
    if offset and path_exists(ods, comment_path):
        value = ods[prefix]["ids_properties"]["comment"] if isinstance(ods, dict) else ods[comment_path]
        existing_comment = f"{value} "
    set_path(ods, f"{prefix}.ids_properties.name", "VEST soft X-ray arrays" if offset else "VEST AXUV 1")
    set_path(ods, f"{prefix}.ids_properties.homogeneous_time", int(homogeneous))
    source_paths = dict.fromkeys([*existing_sources, *record.source_paths])
    set_path(ods, f"{prefix}.ids_properties.source", "; ".join(source_paths))
    set_path(ods, f"{prefix}.ids_properties.creation_date", datetime.now(timezone.utc).isoformat())
    set_path(
        ods, comment_path,
        f"{existing_comment}AXUV 1 DAQ fields 210-213, archival time (s), timebase policy: {record.timebase}. "
        "Brightness stores measured detector voltage (V) as a signal proxy. "
        "Channel identity is documented in the source provenance.",
    )
    if homogeneous:
        set_path(ods, f"{prefix}.time", traces[0][:, 0])
    else:
        _clear_sxr_global_time(ods)
    for index, (identifier, trace) in enumerate(zip(identifiers, traces)):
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
    _append_axuv(ods, _read_axuv(_axuv_shot_dir(db, shot), shot))


def axuv_from_filedb(
    shot: int, *, filedb_root: str | Path | None = None, consistency_check: bool = True
):
    """Build a shot-level AXUV ODS from the verified FileDB archive."""
    from omas import ODS

    ods = ODS(consistency_check=consistency_check)
    axuv(ods, shot, filedb_root=filedb_root)
    return ods
