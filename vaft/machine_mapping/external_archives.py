"""VEST diagnostics recorded outside the DAQ, as external-archive registrations.

Each entry here is an :class:`vaft.database.external_archive.ExternalArchive`:
the FileDB ``legacy/`` tree it lives in, the files it accepts, and -- where
the diagnostic has them -- a lossless converter and a per-shot product
updater. Everything else (verified copy, provenance, superseded bytes, lookup,
locking, logging, replication) is the generic API's.

``barometry_pig``
    The in-situ Penning gauge, ``barometry.gauge.1`` (#894): a Tektronix
    MDO3014 export ``{shot}.csv`` or a share-package ``pig_raw_{shot}.csv``.
    The updater adds it to the shot's existing diagnostics product
    (:func:`vaft.database.barometry_update.update_diagnostics_barometry`) and
    only ``barometry`` is replicated.
``soft_x_rays``
    Digitizer CSVs ``digitizer_{daq}_{shot}.csv``, packed into lossless HDF5
    containers (:mod:`vaft.database.digitizer_hdf5`, #1186).

Calibration and processing settings stay in ``vest.yaml``; these
registrations only say where the files are and how to recognise them.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path
import re
from typing import Any, Mapping

from vaft.database import digitizer_hdf5 as dh
from vaft.database.barometry_update import BarometryUpdateError
from vaft.database.external_archive import (
    ArchiveCandidate,
    ArchiveConverter,
    ArchiveFormat,
    ConversionResult,
    ExternalArchive,
    register_external_archive,
)

from .barometry import PIG_FORMAT_SCOPE, PIG_FORMAT_SHARE, PIG_TREE, _scope_full_scale, read_scope_csv

#: Provenance fields an archived PIG file determines (dropped when it is replaced).
PIG_FULL_SCALE_KEYS = ("ch1_full_scale_V", "ch1_full_scale_source")
SXR_TREE = "soft_x_rays"
SXR_DIGITIZER_PATTERN = re.compile(r"^digitizer_(?P<daq>\d+)_(?P<shot>\d+)\.csv$")


# ---------------------------------------------------------------- barometry_pig


def inspect_pig_scope_export(path: Path) -> dict[str, Any]:
    """Check a Tektronix export and return its CH1 full-scale level."""
    header, _ = read_scope_csv(Path(path).read_text(encoding="utf-8-sig"))
    full_scale = _scope_full_scale(header)
    if full_scale is None:
        raise ValueError(f"{path}: no Vertical Scale/Position in the scope header")
    return {
        "ch1_full_scale_V": float(full_scale),
        "ch1_full_scale_source": "scope header (5 div - position) * V/div",
    }


def inspect_pig_share_csv(path: Path) -> dict[str, Any]:
    """Check that a share-package CSV has the PIG columns; it carries no level."""
    first_line = Path(path).read_text(encoding="utf-8-sig").split("\n", 1)[0]
    columns = [name.strip() for name in next(csv.reader(io.StringIO(first_line)), [])]
    if "time_s" not in columns or "pig_shunt_voltage_V" not in columns:
        raise ValueError(f"{path}: not a PIG share CSV (needs time_s and pig_shunt_voltage_V)")
    return {}


def read_pig_summary(path: str | Path | None) -> dict[int, float]:
    """``shot -> ch1_screen_top_V`` from a share package's ``pig_summary.csv``."""
    if path is None:
        return {}
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return {
            int(row["shot"]): float(row["ch1_screen_top_V"])
            for row in csv.DictReader(handle)
            if row.get("shot") and row.get("ch1_screen_top_V")
        }


def pig_summary_provenance(summary: Mapping[int, float]):
    """Provenance callback giving share-package files their summary full-scale level.

    A scope export reads its level from its own header, so the summary is
    only used for the share format.
    """

    def provenance(candidate: ArchiveCandidate) -> dict[str, Any] | None:
        level = summary.get(candidate.shot)
        if candidate.format.name == PIG_FORMAT_SCOPE or level is None:
            return None
        return {"ch1_full_scale_V": float(level), "ch1_full_scale_source": "pig_summary.csv ch1_screen_top_V"}

    return provenance


BAROMETRY_PIG = register_external_archive(
    ExternalArchive(
        name="barometry_pig",
        tree=PIG_TREE,
        description="in-situ Penning gauge oscilloscope exports, mapped as barometry.gauge.1",
        formats=(
            ArchiveFormat(
                name=PIG_FORMAT_SCOPE,
                pattern=re.compile(r"^(?P<shot>\d{5,6})\.csv$"),
                inspect=inspect_pig_scope_export,
                derived_keys=PIG_FULL_SCALE_KEYS,
                glob="*.csv",
            ),
            ArchiveFormat(
                name=PIG_FORMAT_SHARE,
                pattern=re.compile(r"^pig_raw_(?P<shot>\d{5,6})\.csv$"),
                inspect=inspect_pig_share_csv,
                derived_keys=PIG_FULL_SCALE_KEYS,
                note=(
                    "Share-package CSV derived from the Tektronix export (time shifted to the VEST "
                    "clock, CH1 kept); the original scope export was not supplied."
                ),
                glob="*.csv",
            ),
        ),
        updater="vaft.database.barometry_update:update_diagnostics_barometry",
        update_errors=(BarometryUpdateError,),
        replicate=("diagnostics", ("barometry",)),
    )
)


# ---------------------------------------------------------------- soft_x_rays


def _pack_digitizer(source: Path, target: Path) -> ConversionResult:
    result = dh.pack_digitizer_csv(source, target)
    return ConversionResult(
        source_sha256=result.source_sha256,
        source_size=result.source_size,
        details={"shape": list(result.shape), "ratio": round(result.ratio, 4)},
    )


def _verify_digitizer(target: Path, expected_sha256: str) -> str:
    return dh.verify_container(target, expected_sha256=expected_sha256)


SOFT_X_RAYS = register_external_archive(
    ExternalArchive(
        name="soft_x_rays",
        tree=SXR_TREE,
        description="soft X-ray digitizer CSVs, packed into lossless HDF5 containers",
        formats=(ArchiveFormat(name="digitizer_csv", pattern=SXR_DIGITIZER_PATTERN, glob="*.csv"),),
        converter=ArchiveConverter(
            source_pattern=SXR_DIGITIZER_PATTERN,
            target_for=dh.container_path,
            convert=_pack_digitizer,
            verify=_verify_digitizer,
            provenance_key="containers",
            entry_fields={"schema": dh.SCHEMA, "schema_version": dh.SCHEMA_VERSION},
            timestamp_key="packed_at",
            lock_name=".sxr_pack.lock",
            log_name="_sxr_pack_log.jsonl",
        ),
    )
)


__all__ = [
    "BAROMETRY_PIG",
    "PIG_FULL_SCALE_KEYS",
    "SOFT_X_RAYS",
    "SXR_DIGITIZER_PATTERN",
    "SXR_TREE",
    "inspect_pig_scope_export",
    "inspect_pig_share_csv",
    "pig_summary_provenance",
    "read_pig_summary",
]
