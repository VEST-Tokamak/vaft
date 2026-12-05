#!/usr/bin/env python3
"""Build one shot's local HXR archive product and manifest."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import traceback

from omas import ODS

from vaft.omas.vest_upstream import build_hard_x_rays_ods, write_stage_product


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shot", required=True, type=int)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--metadata", required=True, type=Path)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    try:
        ods, manifest = build_hard_x_rays_ods(shot=args.shot, data_root=args.data_root)
    except Exception as error:  # noqa: BLE001 - pipeline 2 records failures in the stage manifest
        logging.exception("HXR stage failed for shot %s", args.shot)
        ods = ODS(consistency_check=False)
        manifest = {
            "schema_version": 1,
            "stage": "hard_x_rays",
            "shot": args.shot,
            "status": "failed",
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(),
        }
    write_stage_product(ods, manifest, output=args.output, metadata=args.metadata)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
