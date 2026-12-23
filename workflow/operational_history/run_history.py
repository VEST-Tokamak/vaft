#!/usr/bin/env python3
"""Read-only operational history export. Offline reuse is the default."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time

import pandas as pd


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--live', action='store_true', help='explicitly allow read-only HSDS requests')
    parser.add_argument('--source', default='main')
    parser.add_argument('--shots', help='comma-separated subset; omitted means entire numeric HSDS inventory')
    parser.add_argument('--previous', type=Path, help='verified previous snapshot for incremental inventory refresh')
    parser.add_argument('--refresh', choices=['incremental', 'full'], default='incremental')
    parser.add_argument('--guard-local-writers', action='store_true', help='on the HSDS host, stop at checkpoints if hsload/Snakemake is active')
    parser.add_argument('--inventory-only', action='store_true')
    args = parser.parse_args(argv)
    from vaft.database.sources import resolve
    args.source = resolve(args.source)
    from vaft.database.history import shot_inventory, build_history_tables, write_history_snapshot, read_history_snapshot
    from vaft.database.instrumentation import record_io
    if not args.live:
        tables, manifest = read_history_snapshot(args.snapshot)
        if manifest["source"] != args.source:
            raise ValueError("snapshot source differs from selected source")
        print(json.dumps(dict(source=manifest['source'], rows={k: len(v) for k, v in tables.items()})))
        return
    if (args.snapshot / 'manifest.json').exists():
        raise FileExistsError('use a new snapshot version; existing snapshots are immutable')
    args.snapshot.mkdir(parents=True, exist_ok=True)
    partial = args.snapshot / 'inventory.partial.csv'
    previous_tables = read_history_snapshot(args.previous)[0] if args.previous else {}
    previous = previous_tables.get('inventory')
    inventory_refresh = args.refresh
    if partial.exists():
        previous = pd.read_csv(partial)
        inventory_refresh = 'resume'
    def writer_guard():
        if args.guard_local_writers:
            import subprocess
            result = subprocess.run(['pgrep', '-f', r'(^|/)(hsload|snakemake)( |$)'], capture_output=True, text=True)
            if result.returncode == 0:
                raise RuntimeError('production writer active; resume from checkpoint when quiescent')
            if result.returncode != 1:
                raise RuntimeError('cannot verify local production writer state')
    writer_guard()
    def checkpoint(frame):
        # Atomic rename prevents a cancelled run from replacing a usable checkpoint.
        target = partial.with_suffix('.tmp')
        frame.to_csv(target, index=False)
        target.replace(partial)
        print(f'inventoried={len(frame)}', flush=True)
        writer_guard()
    shots = [int(s) for s in args.shots.split(',')] if args.shots else None
    started = time.perf_counter()
    with record_io(run_id='2354-history') as io:
        inventory = shot_inventory(args.source, shots=shots, previous=previous, refresh=inventory_refresh, progress=checkpoint)
        writer_guard()
        tables = build_history_tables(inventory, previous=previous_tables, refresh=args.refresh,
                                      inventory_only=args.inventory_only,
                                      progress=lambda shot: (print(f'summarised={shot}', flush=True), writer_guard()))
    # Remove only this run's checkpoint after a completed, checksum-protected snapshot exists.
    checkpoint_frame = partial.read_bytes() if partial.exists() else None
    if partial.exists():
        partial.unlink()
    try:
        manifest = write_history_snapshot(tables, args.snapshot, source=args.source,
                                         filters={'shots': shots, 'refresh': args.refresh, 'inventory_only': args.inventory_only},
                                         metadata={'wall_s': time.perf_counter()-started, 'io': io.summary(),
                                                   'source_bundle': json.loads((Path(__file__).resolve().parents[2] / 'source-manifest.json').read_text()) if (Path(__file__).resolve().parents[2] / 'source-manifest.json').exists() else None})
    except Exception:
        if checkpoint_frame:
            partial.write_bytes(checkpoint_frame)
        raise
    print(json.dumps({'snapshot': str(args.snapshot), 'files': {k: v['rows'] for k, v in manifest['files'].items()}}))

if __name__ == '__main__':
    main()
