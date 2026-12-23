"""IMAS projection of the canonical EFIT scalar quantities."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

# Values in these canonical columns already use the corresponding DD units.
EQUILIBRIUM_SCALARS = {
    "volume_m3": "global_quantities.volume",
    "area_m2": "global_quantities.area",
    "energy_mhd_J": "global_quantities.energy_mhd",
    "beta_pol": "global_quantities.beta_pol",
    "beta_tor": "global_quantities.beta_tor",
    "beta_normal": "global_quantities.beta_normal",
    "li_3": "global_quantities.li_3",
    "q_min": "global_quantities.q_min.value",
    "major_radius_m": "boundary.geometric_axis.r",
    "minor_radius_m": "boundary.minor_radius",
    "elongation": "boundary.elongation",
    "triangularity": "boundary.triangularity",
    "triangularity_upper": "boundary.triangularity_upper",
    "triangularity_lower": "boundary.triangularity_lower",
}

SUMMARY_SCALARS = {
    "volume_m3": "global_quantities.volume",
    "energy_mhd_J": "global_quantities.energy_mhd",
    "beta_pol": "global_quantities.beta_pol_mhd",
    "beta_tor": "global_quantities.beta_tor_mhd",
    "beta_normal": "global_quantities.beta_tor_norm_mhd",
    "li_3": "global_quantities.li",
    "minor_radius_m": "boundary.minor_radius",
    "elongation": "boundary.elongation",
    "q_95": "global_quantities.q_95",
}

SCALAR_SCHEMA = "vaft.efit_equilibrium_scalars.v1"
IMAS_EMPTY_FLOAT = -9e40


def materialize_efit_scalars(ods, shot, *, diagnostics=None):
    """Derive once from the same inputs used by the canonical summary.

    Project only the definition-matched leaves. In particular, geometry
    arrays created by the extractor stay in its private analysis view.
    """
    from omas import ODS
    from vaft.database._summary import _preset_view, get_summary_preset
    from vaft.database._summary_provenance import code_revision, recording, shot_table
    from vaft.omas.update import reference_major_radius_source

    if "equilibrium.time_slice" not in ods:
        return None
    parameters_path = "equilibrium.code.parameters"
    if parameters_path in ods:
        try:
            parameters = json.loads(ods[parameters_path])
        except (TypeError, ValueError):
            return None
        if not isinstance(parameters, dict):
            return None
    else:
        parameters = {}
    view = ODS(imas_version=ods.imas_version, consistency_check=False)
    view["equilibrium"] = ods["equilibrium"]
    if diagnostics is not None and "tf" in diagnostics:
        view["tf"] = diagnostics["tf"]
    preset = get_summary_preset("equilibrium_global")
    view = _preset_view(view, preset)
    reference_r0, _ = reference_major_radius_source(view, log=False)
    with recording() as recorder:
        frame = pd.DataFrame(preset.extractor(view, shot))
    if frame.empty:
        return None
    provenance = shot_table(recorder, frame, preset.columns, preset.key_columns)
    confirmed = provenance.loc[
        provenance.status.isin(("computed", "fallback")) & provenance.step.ne("")
    ]
    qualified = set(zip(confirmed.eq_index, confirmed.column))
    eq_indices = frame.eq_index.to_numpy(dtype=int)
    times = frame.time_s.to_numpy(dtype=float)
    if (
        len(frame) != len(ods["equilibrium.time_slice"])
        or not np.array_equal(eq_indices, np.arange(len(frame)))
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        return None

    time_status = provenance.loc[provenance.column.eq("time_s"), "status"]
    if len(time_status) != len(frame) or not time_status.eq("copied").all():
        return None

    stored = {}
    for column, leaf in EQUILIBRIUM_SCALARS.items():
        values = frame[column].to_numpy(dtype=float)
        accepted = [
            (int(index), float(value))
            for index, value in zip(eq_indices, values)
            if np.isfinite(value) and value != IMAS_EMPTY_FLOAT and (index, column) in qualified
        ]
        if not accepted:
            continue
        for index, value in accepted:
            ods[f"equilibrium.time_slice.{index}.{leaf}"] = value
        stored[column] = [index for index, _ in accepted]

    if not stored:
        return None
    # The beta/li updater also supplies the circumference needed by the
    # separately defined legacy beta. Keep that DD scalar with its bundle.
    for index in stored.get("li_3", ()):
        leaf = f"equilibrium.time_slice.{index}.global_quantities.length_pol"
        if leaf in view:
            length = float(view[leaf])
            if np.isfinite(length) and length > 0:
                ods[leaf] = length
    ods["summary.ids_properties.homogeneous_time"] = 1
    ods["summary.time"] = times
    for column, leaf in SUMMARY_SCALARS.items():
        indices = stored.get(column)
        if column == "q_95":
            indices = range(len(times))
        if not indices:
            continue
        values = np.full(len(times), np.nan)
        values[indices] = frame[column].to_numpy(dtype=float)[indices]
        values[~np.isfinite(values) | (values == IMAS_EMPTY_FLOAT)] = np.nan
        if np.isfinite(values).any():
            ods[f"summary.{leaf}.value"] = values
            ods[f"summary.{leaf}.source"] = (
                f"EFIT, VAFT equilibrium_global; equilibrium.time_slice[]."
                f"{EQUILIBRIUM_SCALARS.get(column, 'global_quantities.q_95')}"
            )
    record = {
        "schema": SCALAR_SCHEMA,
        "producer": code_revision(),
        "time_s": times.tolist(),
        "stored": stored,
        "reference_r0_m": float(reference_r0) if np.isfinite(reference_r0) else None,
        "tf_reference_available": diagnostics is not None and "tf.r0" in diagnostics,
    }
    ods["summary.code.name"] = "VAFT"
    ods["summary.code.parameters"] = json.dumps(record, sort_keys=True)
    parameters["vaft_equilibrium_scalars"] = record
    ods[parameters_path] = json.dumps(parameters, sort_keys=True)
    return record


def stored_equilibrium_scalars(ods, times):
    """Accept marked finite values only for the time axis they were derived on."""
    path = "equilibrium.code.parameters"
    if path not in ods:
        return {}
    try:
        record = json.loads(ods[path])["vaft_equilibrium_scalars"]
        if (
            record["schema"] != SCALAR_SCHEMA
            or len(record["time_s"]) != len(times)
            or not np.allclose(record["time_s"], times, rtol=0.0, atol=1e-9)
        ):
            return {}
        declared = record["stored"]
    except (KeyError, TypeError, ValueError, AttributeError):
        return {}
    if not isinstance(declared, dict):
        return {}
    accepted = {}
    for column, indices in declared.items():
        if column not in EQUILIBRIUM_SCALARS or not isinstance(indices, list):
            continue
        leaf = EQUILIBRIUM_SCALARS[column]
        for index in indices:
            if type(index) is not int or not 0 <= index < len(times):
                continue
            path = f"equilibrium.time_slice.{index}.{leaf}"
            if path in ods:
                try:
                    value = float(ods[path])
                except (TypeError, ValueError):
                    continue
                if np.isfinite(value) and value != IMAS_EMPTY_FLOAT:
                    accepted.setdefault(column, set()).add(index)
    bundle = ("beta_pol", "beta_tor", "beta_normal", "li_3")
    if all(name in accepted for name in bundle):
        from vaft.omas.update import reference_major_radius_source

        actual_r0, _ = reference_major_radius_source(ods, log=False)
        recorded_r0 = record.get("reference_r0_m")
        if isinstance(recorded_r0, (int, float)) and np.isclose(actual_r0, recorded_r0, rtol=1e-9, atol=1e-12):
            common = set.intersection(*(accepted[name] for name in bundle))
            for index in common:
                leaf = f"equilibrium.time_slice.{index}.global_quantities.length_pol"
                if leaf in ods:
                    length = float(ods[leaf])
                    if np.isfinite(length) and length > 0:
                        accepted.setdefault("beta_li_bundle", set()).add(index)
    return accepted


def plan_legacy_scalar_fill(root, candidates):
    """Check a flat AL5 equilibrium group and return checked array patches.

    Each candidate is a canonical row with a real time and a slice index.
    This function never mutates the group or invents a time from an index.
    The caller must independently qualify product revision and lineage.
    """
    candidates = tuple(candidates)
    shape_name = "time_slice[]&AOS_SHAPE"
    if shape_name not in root:
        raise ValueError("equilibrium time slices lack the native AL5 shape")
    shape = np.asarray(root[shape_name][()])
    if shape.shape != (1,) or shape.dtype.kind not in "iu" or shape[0] < 1:
        raise ValueError("invalid native AL5 equilibrium time-slice shape")
    size = int(shape[0])
    time_name = "time_slice[]&time"
    time_data = root[time_name] if time_name in root else root["time"]
    times = np.asarray(time_data[()], dtype=float)
    if times.shape != (size,):
        raise ValueError("time coordinates do not match the AL5 time-slice shape")

    seen = set()
    for row in candidates:
        index = row["eq_index"]
        time = float(row["time_s"])
        if (
            not isinstance(index, (int, np.integer)) or isinstance(index, (bool, np.bool_))
            or not 0 <= index < size or index in seen
            or not np.isfinite(time) or time == IMAS_EMPTY_FLOAT
            or not np.isclose(time, times[index], rtol=0.0, atol=1e-9)
        ):
            raise ValueError(f"invalid or mismatched equilibrium state index {index!r}")
        seen.add(index)

    updates = {}
    conflicts = []
    unchanged = 0
    for column, path in EQUILIBRIUM_SCALARS.items():
        values = {
            int(row["eq_index"]): float(row[column])
            for row in candidates if row.get(column) is not None
        }
        values = {index: v for index, v in values.items() if np.isfinite(v) and v != IMAS_EMPTY_FLOAT}
        if not values:
            continue
        name = f"time_slice[]&{path.replace('.', '&')}"
        if name in root:
            dataset = root[name]
            if dataset.shape != (size,) or dataset.dtype.kind != "f":
                raise ValueError(f"incompatible native scalar array: {name}")
            before = np.asarray(dataset[()])
            fill = dataset.fillvalue
        else:
            before = np.full(size, IMAS_EMPTY_FLOAT, dtype=np.float64)
            fill = IMAS_EMPTY_FLOAT
        after = before.copy()
        changed = []
        for index, candidate in values.items():
            old = float(before[index])
            missing = np.isnan(old) or old == IMAS_EMPTY_FLOAT or (
                fill is not None and float(fill) == IMAS_EMPTY_FLOAT and before[index] == fill
            )
            if missing:
                if not np.isfinite(np.asarray(candidate, dtype=after.dtype)):
                    raise ValueError(f"candidate exceeds native scalar range: {name}")
                after[index] = candidate
                changed.append(index)
            elif np.isclose(old, candidate, rtol=1e-9, atol=1e-12):
                unchanged += 1
            else:
                conflicts.append({"field": column, "index": index, "stored": old, "candidate": candidate})
        if changed:
            updates[name] = {
                "after": after,
                "indices": changed,
                "previous": [None if np.isnan(before[index]) else float(before[index]) for index in changed],
                "existed": name in root,
            }
    return updates, conflicts, unchanged


def patch_legacy_equilibrium_scalars(
    shot,
    candidates,
    *,
    source,
    expected_revision,
    evidence,
    journal,
    dry_run=True,
    settle_timeout=90.0,
):
    """Apply a missing-only AL5 patch to an already existing equilibrium IDS.

    The expected revision is the source-shot fingerprint from before the
    candidate extraction. The caller must verify the candidate lineage and
    capture the fingerprint again after extracting. A snapshot without source
    revisions can nominate shots for re-extraction but cannot authorize values.
    """
    from time import monotonic, sleep

    import h5pyd

    from vaft.machine_mapping.utils import _shot_number
    from ._master_lock import shot_master_lock
    from .metadata import _domain, _journal
    from .ods import _source_revision
    from .sources import resolve

    source = resolve(source, writable=not dry_run)
    shot = _shot_number(shot, name="shot", context="equilibrium scalar patch")
    if not expected_revision or not evidence or journal is None or settle_timeout <= 0:
        raise ValueError("candidate revision, evidence, journal and a positive timeout are required")
    uri = f"hdf5://{source}/{shot}/equilibrium.h5"
    record = {
        "operation": "fill_missing_equilibrium_scalars",
        "source": source,
        "shot": shot,
        "revision_before": expected_revision,
        "evidence": evidence,
    }
    with shot_master_lock(source, shot):
        revision, domains = _source_revision(source, shot)
        if revision != expected_revision:
            raise ValueError(f"shot {shot}: source product revision changed before patch")
        with _domain(uri, "r" if dry_run else "r+") as handle:
            root = handle["equilibrium"]
            code_name = root["code&name"][()] if "code&name" in root else ""
            if isinstance(code_name, bytes):
                code_name = code_name.decode("utf-8")
            parameters = None
            if "code&parameters" in root:
                try:
                    parsed = json.loads(root["code&parameters"][()])
                    if isinstance(parsed, dict):
                        parameters = parsed
                except (TypeError, ValueError):
                    pass
            collection = parameters.get("efit_collection") if parameters is not None else None
            producer = str(code_name).strip().lower()
            if producer != "efit" and (producer or not isinstance(collection, dict)):
                record.update(status="efit_lineage_unverified", updates={})
                _journal(journal, record)
                return record
            updates, conflicts, unchanged = plan_legacy_scalar_fill(root, candidates)
            marker_text = None
            if updates and parameters is not None:
                from ._summary_provenance import code_revision

                time_name = "time_slice[]&time" if "time_slice[]&time" in root else "time"
                times = np.asarray(root[time_name][()], dtype=float)
                if np.isfinite(times).all() and (times != IMAS_EMPTY_FLOAT).all():
                    old_marker = parameters.get("vaft_equilibrium_scalars")
                    same_axis = (
                        isinstance(old_marker, dict)
                        and old_marker.get("schema") == SCALAR_SCHEMA
                        and old_marker.get("time_s") == times.tolist()
                        and isinstance(old_marker.get("stored"), dict)
                    )
                    marker = dict(old_marker) if same_axis else {
                        "schema": SCALAR_SCHEMA, "time_s": times.tolist(), "stored": {}
                    }
                    stored = dict(marker["stored"])
                    for column, path in EQUILIBRIUM_SCALARS.items():
                        name = f"time_slice[]&{path.replace('.', '&')}"
                        if name in updates:
                            indices = stored.get(column, [])
                            previous = {i for i in indices if type(i) is int} if isinstance(indices, list) else set()
                            stored[column] = sorted(previous | set(updates[name]["indices"]))
                    marker.update(stored=stored, last_patch_producer=code_revision())
                    parameters["vaft_equilibrium_scalars"] = marker
                    proposed = json.dumps(parameters, sort_keys=True)
                    dtype = root["code&parameters"].dtype
                    if dtype.kind == "O" or (dtype.kind == "S" and len(proposed.encode()) <= dtype.itemsize):
                        marker_text = proposed
            record.update(
                conflicts=conflicts,
                unchanged=unchanged,
                compatibility_marker=marker_text is not None,
                updates={
                    name: {
                        "indices": item["indices"],
                        "values": item["after"][item["indices"]].tolist(),
                        "previous": item["previous"],
                        "exists": item["existed"],
                    }
                    for name, item in updates.items()
                },
            )
            if dry_run or not updates:
                record["status"] = "would_fill" if updates else "no_missing_updates"
                _journal(journal, record)
                return record
            record["status"] = "prepared"
            _journal(journal, record)
            try:
                for name, item in updates.items():
                    if item["existed"]:
                        root[name][:] = item["after"]
                    else:
                        root.create_dataset(name, data=item["after"], fillvalue=IMAS_EMPTY_FLOAT)
                if marker_text is not None:
                    root["code&parameters"][()] = marker_text
                handle.flush()
            except Exception as error:
                _journal(journal, dict(record, status="write_error", error=str(error)))
                raise

        deadline = monotonic() + settle_timeout
        try:
            while True:
                with h5pyd.File(uri, "r") as check:
                    readback = check["equilibrium"]
                    for name, item in updates.items():
                        if not np.array_equal(readback[name][()], item["after"], equal_nan=True):
                            raise RuntimeError(f"scalar patch readback differs for {name}")
                    if marker_text is not None:
                        actual = readback["code&parameters"][()]
                        if isinstance(actual, bytes):
                            actual = actual.decode("utf-8")
                        if actual != marker_text:
                            raise RuntimeError("scalar compatibility marker differs on readback")
                    modified = str(check.modified)
                if modified != domains["equilibrium.h5"]["last_modified"]:
                    record.update(status="verified", equilibrium_modified_after=modified)
                    _journal(journal, record)
                    return record
                if monotonic() >= deadline:
                    raise RuntimeError("equilibrium revision did not settle after patch")
                sleep(min(2.0, max(0.0, deadline - monotonic())))
        except Exception as error:
            _journal(journal, dict(record, status="verification_error", error=str(error)))
            raise
