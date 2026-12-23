#!/usr/bin/env python3
"""Generate EFIT OMAS ODS from collected EFIT files."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from omas import ODS, load_omas_json

from vaft.code.efit import (
    EFITConfig,
    EFITScientificConfig,
    collect_efit_outputs,
    unrecorded_efit_configuration,
)
from vaft.code.efit.applicability import kfile_manifest_not_applicable_reason, kfile_manifest_paths
from vaft.code.efit.presets import PRESET_RECORD, efit_preset
from vaft.code.efit.rampup_ladder import LADDER_RECORD
from vaft.data.meqdsk import EFIT_MAPPING_SOURCE_REVISION
from vaft.omas import load as load_ods, save as save_ods
from vaft.omas.vest_upstream import write_manifest


LOGGER = logging.getLogger("vaft.generate_efit_ods")


def _minimal_efit_ods(shot: int, run: int, status: str) -> ODS:
    ods = ODS()
    ods["dataset_description.data_entry.machine"] = "VEST"
    ods["dataset_description.data_entry.pulse"] = int(shot)
    ods["dataset_description.data_entry.run"] = int(run)
    ods["equilibrium.ids_properties.comment"] = f"EFIT output unavailable: {status}"
    return ods


def efit_collection_parameters(
    *,
    status: str,
    slice_statuses,
    mapping_diagnostics,
    artifact_hashes,
    artifact_manifest,
    mapping_source_revision=EFIT_MAPPING_SOURCE_REVISION,
    efit_preset=None,
    rampup_ladder=None,
) -> str:
    """Serialize the EFIT collection payload for `equilibrium.code.parameters`.

    The DD types that field as a single string, so everything the collection
    records has to travel inside one serialized document. Kept as a function so
    a reader can recover the payload with `json.loads` and a test can pin the
    round trip without running the stage.

    `mapping_source_revision` is the revision of the m-file mapper that built
    this product. It is also written into the per-slice parser cache, but that
    cache stays on the local product (it does not replicate), and a revision read back from the
    reader's own constant would describe the reader rather than the run -- so
    it is recorded here, where it replicates.

    `efit_preset` is the record the k-file stage wrote when a named EFIT
    configuration built the k-files.  The k-file stage writes one on
    every run since 2026-10-01; a product from before presets existed has none,
    and then the payload is exactly what it was.  A record also
    states the uncertainty model the constraints were fitted under, which is
    written once more as the top-level `uncertainty_model` --  the key
    `vaft.omas.efit_quality.constraint_uncertainty_model` reads, and what
    decides whether a sigma-normalized fit grade means anything.
    """
    collection = {
        "status": status,
        "slice_statuses": [s.to_dict() for s in slice_statuses],
        "mapping_diagnostics": list(mapping_diagnostics),
        "artifact_hashes": dict(artifact_hashes),
        "artifact_manifest": artifact_manifest,
        "mapping_source_revision": str(mapping_source_revision),
    }
    if rampup_ladder is not None:
        # Per slice, which preset built it: the shot-level `efit_preset` no
        # longer describes every slice once the ladder replaced some (#2546).
        collection["rampup_ladder"] = rampup_ladder
    payload: dict = {"efit_collection": collection}
    if efit_preset is not None:
        collection["efit_preset"] = efit_preset
        model = preset_uncertainty_model(efit_preset)
        if model is not None:
            payload["uncertainty_model"] = model
    return json.dumps(payload, sort_keys=True)


def preset_uncertainty_model(record) -> str | None:
    """The ``uncertainty_mode`` a preset record's scientific configuration names."""
    try:
        model = record["scientific"]["constraints"]["uncertainty_mode"]
    except (KeyError, TypeError):
        return None
    return str(model) if model else None


def _preset_record(kfile_manifest: Path):
    """The preset record the k-file stage left beside its manifest, if any."""
    path = kfile_manifest.parent / PRESET_RECORD
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _ladder_record(kfile_manifest: Path):
    """The current-ramp ladder record the run stage left beside the k-file manifest, if any."""
    path = kfile_manifest.parent / LADDER_RECORD
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def apply_ladder_provenance(slice_statuses, ladder):
    """Stamp each slice the ladder touched with the preset that built it and the ladder's verdict.

    A slice the ladder reconstructed carries that preset's name and its
    scientific configuration (sha) in ``provenance["configuration"]``, not the
    primary's; every slice the ladder judged carries ``provenance["rampup_ladder"]``
    (steps tried, the status -- ``primary``, ``reconstructed``, ``gap``,
    ``undetermined`` or ``withdrawn_*`` -- and the phase rule's ``selection``).  Slices the ladder
    did not touch are returned unchanged.
    """
    from dataclasses import replace

    from vaft.code.efit.magnetic import _efit_case_key

    if not ladder:
        return tuple(slice_statuses)
    by_case = {_efit_case_key(Path(name)): entry for name, entry in ladder.get("slices", {}).items()}
    out = []
    for status in slice_statuses:
        entry = by_case.get(status.provenance.get("case"))
        if entry is None:
            out.append(status)
            continue
        provenance = dict(status.provenance)
        provenance["rampup_ladder"] = {"status": entry["status"], "preset": entry["preset"],
                                       "primary": entry.get("primary"), "steps": entry.get("steps", [])}
        for key in ("phase", "selected", "selection", "flags"):
            if key in entry:
                provenance["rampup_ladder"][key] = entry[key]
        if ladder.get("ladder_version"):
            provenance["rampup_ladder"]["ladder_version"] = ladder["ladder_version"]
        if entry["preset"]:
            preset = efit_preset(entry["preset"])
            configuration = dict(provenance.get("configuration") or {})
            configuration["efit_preset"] = preset.name
            configuration["scientific"] = preset.scientific.to_dict()
            configuration["scientific_sha256"] = preset.scientific.sha256
            if preset.in1_overrides:
                # The k-file is the scientific configuration's with these &IN1 keys replaced.
                configuration["in1_overrides"] = preset.overrides
            else:
                configuration.pop("in1_overrides", None)
            provenance["configuration"] = configuration
        out.append(replace(status, provenance=provenance))
    return tuple(out)


def _collection_config(preset, workdir: Path, shot: int) -> tuple[EFITConfig, dict | None]:
    """The ``EFITConfig`` to collect under, and the configuration record to stamp.

    Each slice status records the configuration it was collected under: the
    one the k-file stage recorded, so a ``routine`` run does not claim the
    default.  Without a record (a workdir whose k-files predate the record,
    or came from ``--config`` or a legacy basis) nothing is known, and the
    statuses say ``unrecorded`` rather than the sha of today's default
    (cold review 0.8.0 delta-absorb-11b F4).
    """
    if preset and "scientific" in preset:
        scientific = EFITScientificConfig.from_dict(preset["scientific"])
        config = EFITConfig(workdir=workdir, shot=shot, profile=scientific.profile,
                            initialization=scientific.initialization,
                            numerics=scientific.numerics, constraints=scientific.constraints)
        return config, None
    config = EFITConfig(workdir=workdir, shot=shot)
    return config, unrecorded_efit_configuration(config)


def _ladder_summary(ladder):
    """The ladder record without its per-step metrics (they stay in each slice's provenance)."""
    if not ladder:
        return None
    return {
        "policy": ladder.get("policy"),
        "ladder_version": ladder.get("ladder_version"),
        "phases": ladder.get("phases"),
        "ladder": ladder.get("ladder"),
        "acceptance": ladder.get("acceptance"),
        "eligible": ladder.get("eligible"),
        "reconstructed": ladder.get("reconstructed"),
        "slice_presets": {name: entry.get("preset") for name, entry in ladder.get("slices", {}).items()},
        "selected": ladder.get("selected"),
        "gaps": ladder.get("gaps"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shot", required=True, type=int, help="VEST shot number.")
    parser.add_argument("--gfile-manifest", required=True, type=Path, help="Input gfile manifest.")
    parser.add_argument("--status", required=True, type=Path, help="Input EFIT status file.")
    parser.add_argument("--constraints-ods", required=True, type=Path, help="Submitted EFIT constraints ODS.")
    parser.add_argument("--diagnostics-ods", type=Path, help="Diagnostic TF reference for derived equilibrium scalars.")
    parser.add_argument("--kfile-manifest", required=True, type=Path, help="Input kfile manifest.")
    parser.add_argument("--artifact-manifest", required=True, type=Path, help="Structured EFIT artifact manifest.")
    parser.add_argument("--output", required=True, type=Path, help="Output EFIT ODS JSON.")
    parser.add_argument("--metadata", required=True, type=Path, help="Output stage manifest.")
    parser.add_argument("--run", default=1, type=int, help="Dataset run number.")
    args = parser.parse_args()

    # force=True: vaft.database.raw installs a root handler at import time, which makes
    # basicConfig() a no-op without this, silently dropping our INFO logs.
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s", force=True
    )
    workdir = args.gfile_manifest.parent.parent
    status_text = args.status.read_text(encoding="utf-8").strip() if args.status.exists() else "unknown"
    constraints_ods = load_omas_json(str(args.constraints_ods), consistency_check=False)
    manifest_text = args.kfile_manifest.read_text(encoding="utf-8")
    kfiles = tuple(Path(line) for line in kfile_manifest_paths(manifest_text))
    preset = _preset_record(args.kfile_manifest)
    ladder = _ladder_record(args.kfile_manifest)
    if kfile_manifest_not_applicable_reason(manifest_text) is not None:
        # EFIT does not apply to the shot: nothing was submitted, so
        # nothing is collected; the manifest says no_output with the reason.
        result = None
    else:
        config, configuration = _collection_config(preset, workdir, args.shot)
        result = collect_efit_outputs(
            workdir, config, expected_kfiles=kfiles, constraints_ods=constraints_ods,
            configuration=configuration,
        )

    slice_statuses = apply_ladder_provenance(result.slice_statuses, ladder) if result is not None else ()
    collected = result.ods if result is not None else None
    ods = collected if collected is not None else _minimal_efit_ods(args.shot, args.run, status_text)
    scalar_record = None
    scalar_error = None
    if collected is not None:
        ods["dataset_description.data_entry.machine"] = "VEST"
        ods["dataset_description.data_entry.pulse"] = int(args.shot)
        ods["dataset_description.data_entry.run"] = int(args.run)
        # `code.parameters` is a STR_0D in the DD, so the whole payload is one
        # serialized string. Writing it as a nested tree looks right locally and
        # is dropped entirely on the way through the Access Layer -- 4096 paths
        # of collection provenance vanished between the FileDB product and its
        # HSDS replica while it was a tree. CHEASE serializes this field the
        # same way.
        #
        # Arbitrary case and path keys stay inside the JSON rather than becoming
        # ODS path components: a numeric label such as `039915.00316` is not a
        # path segment.
        ods["equilibrium.code.parameters"] = efit_collection_parameters(
            status=status_text,
            slice_statuses=slice_statuses,
            mapping_diagnostics=result.mapping_diagnostics,
            artifact_hashes=result.artifact_hashes,
            artifact_manifest=json.loads(
                args.artifact_manifest.read_text(encoding="utf-8")
            ),
            efit_preset=preset,
            rampup_ladder=_ladder_summary(ladder),
        )
        if args.diagnostics_ods is not None:
            from vaft.database._equilibrium_scalars import materialize_efit_scalars

            try:
                scalar_record = materialize_efit_scalars(
                    ods, args.shot, diagnostics=load_ods(args.diagnostics_ods)
                )
            except (OSError, KeyError, ValueError, TypeError) as error:
                scalar_error = f"{type(error).__name__}: {error}"
                LOGGER.warning("EFIT scalar materialization failed for shot %s: %s", args.shot, scalar_error)

    from vaft.machine_mapping.dataset_description import inherit_pulse_time_begin
    acquisition_time = inherit_pulse_time_begin(ods, constraints_ods)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # `vaft.omas.save`, not `save_omas_json`: the container is the product
    # name's suffix, which `FileDB.omas_product` chose. A writer that picks
    # the encoding itself can only produce a file the resolver misreads.
    save_ods(ods, args.output)

    # The stage manifest is what tells a consumer whether this product is a
    # result or a placeholder. A run that collected nothing still leaves its
    # ODS on disk for inspection, but says so here rather than letting a hollow
    # equilibrium look like a reconstruction.
    write_manifest(
        {
            "schema_version": 1,
            "stage": "efit",
            "shot": int(args.shot),
            "run": int(args.run),
            "status": "success" if collected is not None else "no_output",
            "efit_status": status_text,
            "slice_statuses": [status.to_dict() for status in slice_statuses],
            "acquisition_time": {"source": "constraints_ods", "pulse_time_begin": acquisition_time},
            "mapping_diagnostics": list(result.mapping_diagnostics) if result else [],
            "equilibrium_scalars": scalar_record,
            "equilibrium_scalar_error": scalar_error,
        },
        args.metadata,
    )
    LOGGER.info("EFIT ODS saved to %s", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
