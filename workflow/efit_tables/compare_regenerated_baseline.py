#!/usr/bin/env python3
"""Regeneration validation of the EFIT baseline (#2330, #695; storage policy §5.3).

    PYTHONPATH=$PWD EFITHOME=~/git/efit/vaft-install \\
        python workflow/efit_tables/compare_regenerated_baseline.py --generate /scratch/regen \\
        --json workflow/efit_tables/reference/regenerated_vs_baseline.json

A table regenerated with EFUND for the baseline's calculation identity may stand
in for the published baseline in a regression test only after this comparison
has passed and been reported. The script

1. regenerates the baseline era with the baseline's EFUND configuration
   (``--generate``), or takes an existing table (``--candidate``);
2. checks that the candidate's calculation identity *is* the baseline's -- a
   different identity is a different calculation and is not compared;
3. resolves the baseline itself (checkout or verified download);
4. compares every Green-table record with
   :func:`vaft.code.efit.tables.compare_green_tables` at an explicit tolerance;
5. writes a record with both identities, the tolerance, every per-record
   metric and the provenance of the candidate (EFUND executable, platform).

Exit status 0 only when the comparison passed.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from vaft.code.efit import tables  # noqa: E402
from vaft.code.efit.efund import (  # noqa: E402
    efund_config_from_manifest,
    generate_era_table,
    read_table_manifest,
    table_calculation_identity,
)


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return "<outside the repository>"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--generate", type=Path, help="regenerate the baseline era into this (new) directory")
    source.add_argument("--candidate", type=Path, help="an existing regenerated table directory")
    parser.add_argument("--tolerance", type=float, default=tables.SUBSTITUTION_TOLERANCE)
    parser.add_argument("--json", type=Path, help="write the record here")
    parser.add_argument("--no-download", action="store_true", help="only use a local or cached baseline")
    args = parser.parse_args(argv)

    lock = tables.load_baseline_lock()
    baseline = lock["baseline"]
    if args.generate:
        config = efund_config_from_manifest({"efund": {"config": baseline["efund_config"]}})
        result = generate_era_table(baseline["era"], args.generate, config=config, label=f"{baseline['label']}-regenerated")
        if not result.ok:
            print(f"error: EFUND failed: {result.reason}", file=sys.stderr)
            return 1
        candidate = args.generate.expanduser()
    else:
        candidate = args.candidate.expanduser()

    identity = table_calculation_identity(candidate)
    if identity != baseline["calculation_identity"]:
        print(
            f"error: the candidate's calculation identity is {identity}, the baseline's "
            f"{baseline['calculation_identity']}: a different calculation, not a regeneration",
            file=sys.stderr,
        )
        return 1
    reference = tables.resolve_green_table(baseline["calculation_identity"], download=not args.no_download, lock=lock)
    report = tables.compare_green_tables(candidate, reference.directory, tolerance=args.tolerance)
    executable = ((read_table_manifest(candidate) or {}).get("efund") or {}).get("executable") or {}
    record = {
        "issue": "#2330",
        "contract": "regeneration validation (storage policy section 5.3)",
        "compared_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "baseline": {
            "label": baseline["label"],
            "calculation_identity": baseline["calculation_identity"],
            "table_digest": baseline["table_digest"],
            "resolved_from": reference.source,
        },
        "candidate": {
            "calculation_identity": identity,
            "directory": _relative(candidate),
            "efund_executable": {k: executable.get(k) for k in ("sha256", "size", "build_revision")},
            "platform": {"system": platform.system(), "machine": platform.machine()},
        },
        "tolerance": report["tolerance"],
        "metric": report["metric"],
        "max_rel": report["max_rel"],
        "passed": report["passed"],
        "files": report["files"],
    }
    for name, block in report["files"].items():
        rels = [r["max_rel"] for r in block.get("records", []) if "max_rel" in r]
        print(f"  {name}: {'pass' if block['passed'] else 'FAIL'}  max_rel {max(rels) if rels else 'n/a'}"
              f"{'  (identical bytes)' if block.get('identical_bytes') else ''}")
    print(f"max_rel {report['max_rel']:.3e} at tolerance {report['tolerance']:.1e}: "
          f"{'PASSED' if report['passed'] else 'FAILED'}")
    if args.json:
        args.json.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.json}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
