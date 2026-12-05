#!/usr/bin/env python3
"""Generate the diagnostics OMAS ODS from an archived VEST raw DAQ dump.

Components are mapped independently by
:func:`vaft.omas.vest_upstream.build_diagnostics_ods`: a diagnostic whose raw
signals are absent is recorded as ``unavailable`` in the stage manifest instead
of aborting the shot or, as the legacy workflow did, silently contributing a
zero-filled waveform. Valid siblings survive either way.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

from vaft.omas.vest_upstream import build_diagnostics_ods, write_diagnostics_product


LOGGER = logging.getLogger("vaft.generate_diagnostics_ods")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shot", required=True, type=int, help="VEST shot number.")
    parser.add_argument("--raw-dump", required=True, type=Path, help="Archived raw DAQ JSON gzip file.")
    parser.add_argument("--static-ods", required=True, type=Path, help="Versioned static machine ODS.")
    parser.add_argument("--output", required=True, type=Path, help="Output diagnostics ODS JSON file.")
    parser.add_argument("--metadata", required=True, type=Path, help="Output stage manifest JSON.")
    parser.add_argument(
        "--full-discharge-diagnostics", action="store_true",
        help="Request 0-1 s for magnetics, filterscope, and Langmuir probes.",
    )
    parser.add_argument(
        "--ec-power-output", type=Path,
        help="Write native 6 kW forward/reflected power to a sibling JSON[.gz] file.",
    )
    # Unset means "use the plasma-analysis window configured in vest.yaml".
    parser.add_argument(
        "--tstart",
        default=None,
        type=float,
        help="Start time of the plasma-analysis window.",
    )
    parser.add_argument(
        "--tend",
        default=None,
        type=float,
        help="End time of the plasma-analysis window.",
    )
    parser.add_argument(
        "--dt", default=None, type=float, help="Plasma-analysis window time step."
    )
    parser.add_argument("--run", default=1, type=int, help="Dataset run number.")
    parser.add_argument(
        "--vest-magnetics-processing-json",
        default="",
        help="JSON object overriding VEST magnetics processing defaults.",
    )
    parser.add_argument(
        "--time-policies-json",
        default="",
        help=(
            "JSON object overriding the per-component diagnostics time policies "
            "configured in vest.yaml. TF, barometry, and EC power follow the "
            "full-discharge window; --tstart/--tend/--dt retune the "
            "plasma-analysis window only."
        ),
    )
    parser.add_argument(
        "--barometry-pig-root",
        default=os.environ.get("VAFT_BAROMETRY_PIG_ROOT", ""),
        help=(
            "FileDB legacy/barometry_pig tree (default: $VAFT_BAROMETRY_PIG_ROOT, which "
            "the Snakefile sets). A shot archived there also gets the in-situ Penning "
            "gauge as barometry.gauge.1; empty or absent maps gauge.0 only."
        ),
    )
    args = parser.parse_args()

    # force=True: vaft.database.raw (imported transitively via build_diagnostics_ods)
    # already calls logging.basicConfig() at import time, and whichever call runs
    # first normally wins -- silently dropping this script's own INFO-level log
    # lines depending on import order otherwise.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s", force=True)
    LOGGER.info("Generating diagnostics ODS for shot %s from %s", args.shot, args.raw_dump)
    ods, manifest = build_diagnostics_ods(
        shot=args.shot,
        raw_source=args.raw_dump,
        static_ods=args.static_ods,
        tstart=args.tstart,
        tend=args.tend,
        dt=args.dt,
        run=args.run,
        vest_magnetics_processing=json.loads(args.vest_magnetics_processing_json)
        if args.vest_magnetics_processing_json.strip()
        else None,
        time_policies=json.loads(args.time_policies_json)
        if args.time_policies_json.strip()
        else None,
        barometry_pig_root=args.barometry_pig_root.strip() or None,
        full_discharge_diagnostics=args.full_discharge_diagnostics,
    )

    write_diagnostics_product(
        ods, manifest, output=args.output, metadata=args.metadata,
        raw_source=args.raw_dump, ec_power_output=args.ec_power_output,
    )
    unavailable = manifest["quality_summary"]["unavailable"]
    if unavailable:
        LOGGER.warning(
            "Shot %s has unavailable diagnostic components: %s",
            args.shot,
            ", ".join(unavailable),
        )
    LOGGER.info(
        "Diagnostics ODS saved to %s (status=%s)", args.output, manifest["status"]
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
