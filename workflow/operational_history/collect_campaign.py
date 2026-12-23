#!/usr/bin/env python3
"""Resumable single-client main census with immutable scientific-summary shards."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import time

try:
    import resource
except ImportError:  # resource is unavailable on Windows.
    resource = None

import numpy as np
import pandas as pd


def _peak_rss_mib():
    if resource is None:
        return None
    scale = 1024 ** 2 if sys.platform == 'darwin' else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--live',action='store_true')
    parser.add_argument('--source',default='main')
    parser.add_argument('--batch-size',type=int,default=100)
    parser.add_argument('--shots',help='explicit representative subset; omitted means all numeric entries')
    parser.add_argument('--guard-local-writers',action='store_true')
    parser.add_argument('--min-free-gib',type=float,default=50.)
    args=parser.parse_args(argv)
    from vaft.database.history import (shot_inventory,build_history_tables,collect_history,
                                       analyze_history_tables,write_history_snapshot,read_history_snapshot,_code_identity)
    from vaft.database.instrumentation import record_io
    from vaft.database.sources import resolve
    source=resolve(args.source)
    final=args.output/'snapshot'
    if not args.live:
        tables,manifest=read_history_snapshot(final)
        if manifest['source']!=source:raise ValueError('source mismatch')
        print(json.dumps({'source':source,'rows':{k:len(v) for k,v in tables.items()}}));return
    if args.batch_size<=0:raise ValueError('batch-size must be positive')
    if (final/'manifest.json').exists():raise FileExistsError('completed versions are immutable')
    args.output.mkdir(parents=True,exist_ok=True)
    from repair_acquisition_times import writer_guard
    def guard():
        if (args.output/'STOP').exists():
            raise RuntimeError('operator stop requested; checkpoints retained')
        if args.guard_local_writers:writer_guard()
        if shutil.disk_usage(args.output).free < args.min_free_gib*1024**3:
            raise RuntimeError('disk guard: resume when sufficient storage is available')
    code=_code_identity();started=datetime.now(timezone.utc).isoformat()
    inventory_dir=args.output/'inventory'
    partial=args.output/'inventory.partial.csv'
    guard()
    if (inventory_dir/'manifest.json').exists():
        saved,m=read_history_snapshot(inventory_dir)
        if m['source']!=source or m['code_tree']['sha256']!=code['sha256']:
            raise ValueError('resume requires identical source and frozen code')
        inventory=saved['inventory']
    else:
        previous=pd.read_csv(partial) if partial.exists() else None
        def checkpoint(frame):
            tmp=partial.with_suffix('.tmp');frame.to_csv(tmp,index=False);tmp.replace(partial)
            guard();print(json.dumps({'phase':'inventory','rows':len(frame)}),flush=True)
        with record_io(run_id='2354-full-census-inventory') as io:
            inventory=shot_inventory(source,shots=[int(s) for s in args.shots.split(',')] if args.shots else None,
                                     previous=previous,refresh='resume' if previous is not None else 'full',progress=checkpoint)
        write_history_snapshot(build_history_tables(inventory,inventory_only=True),inventory_dir,source=source,
                               filters={'shots':args.shots,'kind':'full fresh inventory; resumed rows if interrupted'},
                               metadata={'io_last_attempt':io.summary(),'started_utc':started})
        partial.unlink(missing_ok=True)
    shard_root=args.output/'shards';shard_root.mkdir(exist_ok=True)
    completed=0;latencies=[];t0=time.perf_counter()
    for start in range(0,len(inventory),args.batch_size):
        guard();batch=inventory.iloc[start:start+args.batch_size].copy()
        shard=shard_root/f'{start:07d}-{start+len(batch)-1:07d}'
        if (shard/'manifest.json').exists():
            _,m=read_history_snapshot(shard)
            if m['source']!=source or m['code_tree']['sha256']!=code['sha256'] or m['filters']['shots']!=batch.shot.tolist():
                raise ValueError('incompatible shard; do not mix populations or code revisions')
        else:
            last=time.perf_counter();batch_times=[]
            def progress(shot):
                nonlocal last
                now=time.perf_counter();batch_times.append(now-last);last=now
                guard()
            with record_io(run_id=f'2354-full-census-{start}') as io:
                tables=collect_history(batch,progress=progress)
            latencies.extend(batch_times)
            # Derived global views are assembled once across the entire inventory.
            raw={k:tables[k] for k in ('inventory','shot_overview','equilibrium_global','core_profiles','skipped','provenance')}
            write_history_snapshot(raw,shard,source=source,filters={'shots':batch.shot.tolist()},
                                   metadata={'io':io.summary(),'shot_wall_s':batch_times,
                                             'peak_rss_mib':_peak_rss_mib()})
        completed+=len(batch)
        progress_record={'phase':'summary','source':source,'inventoried':len(inventory),'completed':completed,
                         'last_shot':int(batch.shot.iloc[-1]),'elapsed_s_this_attempt':time.perf_counter()-t0,
                         'frozen_code':code,'updated_utc':datetime.now(timezone.utc).isoformat()}
        temp=args.output/'progress.tmp';temp.write_text(json.dumps(progress_record,indent=2)+'\n');temp.replace(args.output/'progress.json')
        print(json.dumps(progress_record),flush=True)
    names=('shot_overview','equilibrium_global','core_profiles','skipped','provenance')
    parts={k:[] for k in names};attrs={};io_records=[];all_times=[]
    for path in sorted(shard_root.iterdir()):
        tables,m=read_history_snapshot(path)
        io_records.append(m['metadata']['io']);all_times.extend(m['metadata']['shot_wall_s'])
        for name in names:
            frame=tables[name];attrs.setdefault(name,dict(frame.attrs));frame.attrs={};parts[name].append(frame)
    tables={'inventory':inventory}
    for name,frames in parts.items():
        tables[name]=pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()
        tables[name].attrs.update(attrs.get(name,{}))
    tables=analyze_history_tables(tables)
    meta={'started_utc_this_attempt':started,'completed_utc':datetime.now(timezone.utc).isoformat(),
          'shards':len(io_records),'batch_size':args.batch_size,
          'shot_wall_p50_s':float(np.quantile(all_times,.5)) if all_times else None,
          'shot_wall_p95_s':float(np.quantile(all_times,.95)) if all_times else None,
          'peak_rss_mib':_peak_rss_mib(),
          'requests':sum(r['request_count'] for r in io_records),
          'response_bytes_observed':sum(r['response_bytes_observed'] for r in io_records),
          'request_errors_observed':sum(r['error_count'] for r in io_records),
          'limits':'single client; observed bytes only; inventory and summary have distinct collection times; no global server transaction'}
    write_history_snapshot(tables,final,source=source,filters={'shots':args.shots,'population':'all inventoried entries' if not args.shots else 'explicit subset'},metadata=meta)
    progress_record={'phase':'complete','source':source,'completed':len(inventory),'snapshot':str(final),'rows':{k:len(v) for k,v in tables.items()}}
    (args.output/'progress.json').write_text(json.dumps(progress_record,indent=2)+'\n');print(json.dumps(progress_record),flush=True)

if __name__=='__main__':main()
