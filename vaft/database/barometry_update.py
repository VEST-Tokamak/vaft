"""Corrective update of a diagnostics product's barometry with the in-situ Penning gauge.

The VEST in-house Penning ion gauge (PIG) is recorded on an oscilloscope only on
some shots, and its exports reach FileDB ``legacy/barometry_pig/{shot}/`` after
the routine pipeline has already built the shot.  This applies such an upload
to the product that already exists, rather than rebuilding the whole shot:

1. load ``omas/diagnostics/{shot}`` and keep ``barometry.gauge.0`` -- the
   routine main gauge -- exactly as it is;
2. write the PIG as ``barometry.gauge.1`` (:func:`vaft.machine_mapping.barometry.barometry_pig`);
3. refuse unless gauge.0 and every other IDS are unchanged;
4. save the product and its manifest, recording the file it replaced under
   ``revisions`` -- with ``changed_ids: ["barometry"]`` -- so a downstream
   stage computed from the earlier file (the eddy solve) still joins it
   (:func:`vaft.database.composition.compose_stage_products`).

``barometry`` keeps one owner, the ``diagnostics`` stage: no new stage or source
is created.  Publishing is :func:`vaft.database.replication.replicate_stage`
with ``ids=("barometry",)``, which rewrites only ``main/{shot}/barometry.h5``.

A routine rebuild of the shot keeps the PIG on its own: the diagnostics stage
maps gauge.1 whenever the archive exists (``barometry_pig_root``).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from .filedb import FileDB

__all__ = [
    "BAROMETRY_UPDATE_REASON",
    "BarometryUpdateError",
    "BarometryUpdateResult",
    "update_diagnostics_barometry",
]

#: ``revisions[].reason`` of an update made here.
BAROMETRY_UPDATE_REASON = "barometry_pig update"


class BarometryUpdateError(RuntimeError):
    """The update would change something other than ``barometry.gauge[1:]``."""


@dataclass
class BarometryUpdateResult:
    """What one shot's update did."""

    shot: int
    status: str
    """``success``, ``unchanged`` (already applied), ``unavailable`` or ``dry_run``."""
    reason: str = ""
    product: str = ""
    previous_sha256: str = ""
    sha256: str = ""
    pig: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "shot": self.shot,
            "status": self.status,
            "reason": self.reason,
            "product": self.product,
            "previous_sha256": self.previous_sha256,
            "sha256": self.sha256,
            "pig": self.pig,
        }


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _flat(ods: Any, prefix: str) -> dict[str, Any]:
    """Every leaf under ``prefix`` as ``path -> value``; empty when absent."""
    if prefix not in ods:
        return {}
    return {f"{prefix}.{key}": value for key, value in ods[prefix].flat().items()}


def _same_leaves(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
    """Paths whose value differs (NaN equal to NaN, arrays bitwise)."""
    changed = sorted(set(before) ^ set(after))
    for path in set(before) & set(after):
        a, b = before[path], after[path]
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            a, b = np.asarray(a), np.asarray(b)
            if a.shape != b.shape or a.dtype.kind != b.dtype.kind:
                changed.append(path)
            elif a.dtype.kind in "fc":
                if not np.array_equal(a, b, equal_nan=True):
                    changed.append(path)
            elif not np.array_equal(a, b):
                changed.append(path)
        elif isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
            continue
        elif a != b:
            changed.append(path)
    return sorted(changed)


def update_diagnostics_barometry(
    filedb: FileDB,
    shot: int,
    *,
    pig_root: str | Path | None = None,
    dry_run: bool = False,
) -> BarometryUpdateResult:
    """Add the archived PIG to one shot's existing diagnostics product as gauge.1.

    ``pig_root`` defaults to ``filedb``'s ``legacy/barometry_pig`` tree.  A shot
    with no diagnostics product, or no PIG that can be mapped, is returned as
    ``unavailable``; a product that already carries this exact PIG file is
    ``unchanged``.  Raises :class:`BarometryUpdateError` -- writing nothing --
    if anything other than ``barometry.gauge[1:]`` would change.
    """
    from vaft.machine_mapping.barometry import (
        PIG_GAUGE_INDEX,
        PIG_TREE,
        BarometryPigUnavailableError,
        barometry_pig,
        pig_archive_exists,
    )
    from vaft.omas import load, save
    from vaft.omas.vest_upstream import sha256_file

    shot = int(shot)
    root = Path(pig_root) if pig_root is not None else filedb.root / "legacy" / PIG_TREE
    product = filedb.omas_product("diagnostics", shot=shot)
    manifest_path = filedb.omas_manifest("diagnostics", shot=shot)
    result = BarometryUpdateResult(shot=shot, status="unavailable", product=str(product))
    if not product.is_file() or not manifest_path.is_file():
        result.reason = f"no diagnostics product at {product}"
        return result
    if not pig_archive_exists(shot, root):
        result.reason = f"no PIG archived under {root / str(shot)}"
        return result

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    previous_sha256 = sha256_file(product)
    result.previous_sha256 = previous_sha256
    recorded = (manifest.get("output") or {}).get("sha256")
    if recorded is not None and recorded != previous_sha256:
        raise BarometryUpdateError(
            f"{product} hashes to {previous_sha256}, but its manifest records {recorded}; "
            "refusing to update a product its manifest does not describe"
        )

    ods = load(product)
    if "barometry.gauge.0" not in ods:
        result.reason = "the diagnostics product has no barometry.gauge.0 (main gauge unavailable)"
        return result

    before = {name: _flat(ods, name) for name in ods.keys()}
    gauges = len(ods["barometry.gauge"])
    if gauges > PIG_GAUGE_INDEX + 1:
        raise BarometryUpdateError(
            f"shot {shot}: barometry has {gauges} gauges; only gauge.0 (main) and "
            f"gauge.{PIG_GAUGE_INDEX} (PIG) are known, so nothing is replaced"
        )
    updated = copy.deepcopy(ods)
    # Drop an earlier PIG so the update replaces it rather than appending.
    if gauges == PIG_GAUGE_INDEX + 1:
        del updated["barometry.gauge"][PIG_GAUGE_INDEX]
    try:
        summary = barometry_pig(updated, shot, data_root=root, gauge_index=PIG_GAUGE_INDEX)
    except BarometryPigUnavailableError as error:
        result.reason = str(error)
        if gauges == PIG_GAUGE_INDEX + 1:
            # Not removed here: an unreadable file is no reason to drop a gauge
            # mapped earlier.  An excluded shot's stale gauge.1 needs a rebuild.
            result.reason += (
                f"; the product still carries an earlier barometry.gauge.{PIG_GAUGE_INDEX}, left in place"
            )
        return result
    result.pig = {"status": "success", **summary}

    after = {name: _flat(updated, name) for name in updated.keys()}
    changed_ids = sorted(name for name in set(before) | set(after) if _same_leaves(before.get(name, {}), after.get(name, {})))
    if set(changed_ids) - {"barometry"}:
        raise BarometryUpdateError(f"shot {shot}: the update would change {changed_ids}, not only barometry")
    gauge0_before = {k: v for k, v in before["barometry"].items() if k.startswith("barometry.gauge.0.")}
    gauge0_after = {k: v for k, v in after["barometry"].items() if k.startswith("barometry.gauge.0.")}
    gauge0_changed = _same_leaves(gauge0_before, gauge0_after)
    if gauge0_changed:
        raise BarometryUpdateError(f"shot {shot}: barometry.gauge.0 would change at {gauge0_changed[:5]}")

    if not changed_ids:
        # The product already carries exactly this PIG.
        result.status = "unchanged"
        result.sha256 = previous_sha256
        return result
    if dry_run:
        result.status = "dry_run"
        return result

    # Write the new product and manifest beside the old ones, check the written
    # product, then swap both back to back, so a failure before the swap leaves
    # the previous pair in place and leaves no temporary behind.
    temporary = product.with_name(f".{product.name}.tmp-{os.getpid()}{''.join(product.suffixes)}")
    manifest_temporary = manifest_path.with_name(f".{manifest_path.name}.tmp-{os.getpid()}")
    try:
        save(updated, temporary)
        sha256 = sha256_file(temporary)
        # Compare what was written, not what is in memory: a load/save round
        # trip that altered another IDS on disk would otherwise go unseen.
        written = load(temporary)
        written_leaves = {name: _flat(written, name) for name in written.keys()}
        drift = sorted(
            name
            for name in set(before) | set(written_leaves)
            if name != "barometry" and _same_leaves(before.get(name, {}), written_leaves.get(name, {}))
        )
        gauge0_written = {
            k: v for k, v in written_leaves.get("barometry", {}).items() if k.startswith("barometry.gauge.0.")
        }
        if drift or _same_leaves(gauge0_before, gauge0_written):
            raise BarometryUpdateError(
                f"shot {shot}: the written product differs from the original beyond barometry.gauge.1 "
                f"({drift or ['barometry.gauge.0']})"
            )
        _write_manifest(manifest, manifest_temporary, product=product, previous_sha256=previous_sha256,
                        sha256=sha256, pig=result.pig, pig_sha256=summary["sha256"])
        os.replace(temporary, product)
        os.replace(manifest_temporary, manifest_path)
    finally:
        temporary.unlink(missing_ok=True)
        manifest_temporary.unlink(missing_ok=True)
    result.status = "success"
    result.sha256 = sha256
    return result


def _write_manifest(
    manifest: dict[str, Any],
    temporary: Path,
    *,
    product: Path,
    previous_sha256: str,
    sha256: str,
    pig: dict[str, Any],
    pig_sha256: str,
) -> None:
    """Write ``manifest`` with the update recorded to ``temporary``."""
    manifest.setdefault("channel_status", {}).setdefault("barometry", {})["pig"] = pig
    manifest.setdefault("input", {})["barometry_pig_sha256"] = pig_sha256
    manifest["output"] = {"name": product.name, "sha256": sha256}
    manifest.setdefault("revisions", []).append(
        {
            "reason": BAROMETRY_UPDATE_REASON,
            "at": _now(),
            "changed_ids": ["barometry"],
            "previous_output": {"name": product.name, "sha256": previous_sha256},
            "barometry_pig_sha256": pig_sha256,
        }
    )
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
