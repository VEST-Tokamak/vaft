"""Fetch, verify and locate the files of registered reference samples.

``vaft data fetch [SHOT ...]`` makes every Release-published file of the given
samples (default: all) local, downloading into the shared cache only what is
neither in the checkout nor already cached; run it before going offline, on a
cluster login node, or in CI. ``vaft data verify [SHOT ...]`` re-hashes every
local copy (checkout and cache) against the Release lock and the manifests; it
fails only on corrupt copies, since a file that is simply not local yet is
what ``fetch`` is for.
``vaft data where SHOT`` prints where each registered file of one sample
resolves (checkout, cache or missing) without touching the network.

Downloads come only from the Release recorded in
``vaft/data/samples/release_lock.yaml`` and only for ``published`` entries;
``VAFT_OFFLINE=1`` forbids them. See :mod:`vaft.data.reference_resolver`.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Iterable


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vaft data", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("fetch", "download the published files of SHOTs (default: all) into the cache"),
        ("verify", "re-hash local copies of SHOTs' registered files (default: all)"),
    ):
        command = sub.add_parser(name, help=help_text)
        command.add_argument("shots", nargs="*", type=int, metavar="SHOT")
        command.add_argument("--cache", default=None, help="explicit references/samples directory")
        command.add_argument("--json", action="store_true", help="machine-readable output")
    where = sub.add_parser("where", help="where each registered file of SHOT resolves (no network)")
    where.add_argument("shot", type=int, metavar="SHOT")
    where.add_argument("--cache", default=None, help="explicit references/samples directory")
    where.add_argument("--json", action="store_true", help="machine-readable output")
    return parser


def _fetch(arguments, out) -> int:
    from vaft.data import reference_resolver as resolver

    results = resolver.fetch(arguments.shots or None, cache=arguments.cache)
    rows = []
    failed = 0
    for item in results:
        if isinstance(item, Exception):
            failed += 1
            rows.append({"source": "unavailable", "error": str(item)})
        else:
            rows.append(
                {
                    "shot": item.shot,
                    "path": item.relative_path,
                    "reference_id": item.reference_id,
                    "source": item.source,
                    "local_path": str(item.path),
                }
            )
    if arguments.json:
        json.dump(rows, out, indent=2)
        out.write("\n")
    else:
        for row in rows:
            if row["source"] == "unavailable":
                print(f"unavailable  {row['error']}", file=out)
            else:
                print(f"{row['source']:<11}  {row['shot']} {row['path']}  {row['local_path']}", file=out)
        print(f"{len(rows) - failed} available, {failed} unavailable", file=out)
    return 1 if failed else 0


def _location_rows(locations) -> list[dict]:
    return [
        {
            "shot": loc.shot,
            "path": loc.path,
            "reference_id": loc.reference_id,
            "source": loc.source,
            "local_path": str(loc.local_path) if loc.local_path else None,
            "release_status": loc.status,
            "problem": loc.problem,
        }
        for loc in locations
    ]


def _print_locations(rows, out) -> None:
    for row in rows:
        status = f" [{row['release_status']}]" if row["release_status"] else ""
        print(f"{row['source']:<8}  {row['shot']} {row['path']}{status}  {row['local_path'] or ''}", file=out)
        if row["problem"]:
            print(f"          problem: {row['problem']}", file=out)


def _verify(arguments, out) -> int:
    from vaft.data import reference_resolver as resolver

    rows = _location_rows(resolver.verify(arguments.shots or None, cache=arguments.cache))
    if arguments.json:
        json.dump(rows, out, indent=2)
        out.write("\n")
    else:
        _print_locations(rows, out)
        bad = sum(bool(r["problem"]) for r in rows)
        missing = sum(r["source"] == "missing" for r in rows)
        print(f"{len(rows) - bad - missing} verified, {missing} missing, {bad} corrupt", file=out)
    return 1 if any(r["problem"] for r in rows) else 0


def _where(arguments, out) -> int:
    from vaft.data import reference_resolver as resolver

    rows = _location_rows(resolver.where(arguments.shot, cache=arguments.cache))
    if arguments.json:
        json.dump(rows, out, indent=2)
        out.write("\n")
    else:
        _print_locations(rows, out)
    return 1 if any(r["problem"] for r in rows) else 0


_HANDLERS = {"fetch": _fetch, "verify": _verify, "where": _where}


def main(argv: Iterable[str] | None = None, *, out=None) -> int:
    out = out if out is not None else sys.stdout
    arguments = _parser().parse_args(list(argv) if argv is not None else None)
    try:
        return _HANDLERS[arguments.command](arguments, out)
    except ValueError as error:  # includes ReferenceIntegrityError and unknown shots
        print(f"error: {error}", file=sys.stderr)
        return 2
    except OSError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


__all__ = ["main"]
