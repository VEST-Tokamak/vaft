#!/usr/bin/env python3
"""Fill only evidence-backed missing main acquisition timestamps; journal every write."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess


def writer_guard():
    result=subprocess.run(['pgrep','-f',r'(^|/)(hsload|snakemake)( |$)'],capture_output=True,text=True)
    if result.returncode!=1:raise RuntimeError('production writer active or writer state unverified; resume when quiescent')


def check_evidence(row):
    from vaft.machine_mapping.dataset_description import pulse_time_begin_utc
    instants=[]
    for item in row['evidence']:
        if item.get('value') in (None,''):continue
        p=Path(item['path'])
        if 'sha256' in item:
            digest=hashlib.sha256()
            with p.open('rb') as stream:
                for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
            if digest.hexdigest()!=item['sha256']:raise ValueError(f'evidence file changed: {p}')
        stat=p.stat()
        if 'mtime_ns' in item and (stat.st_mtime_ns!=item['mtime_ns'] or stat.st_size!=item['file_bytes']):
            raise ValueError(f'evidence product changed: {p}')
        if item.get('pulse') is not None and int(item['pulse'])!=int(row['shot']):raise ValueError('evidence shot mismatch')
        instants.append(pulse_time_begin_utc(item['value'],source_timezone=item.get('source_timezone') or 'Asia/Seoul'))
    if not instants or set(instants)!={row['proposed']}:raise ValueError('evidence no longer establishes one proposed acquisition instant')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence',type=Path,required=True)
    parser.add_argument('--journal',type=Path,required=True)
    parser.add_argument('--apply',action='store_true')
    parser.add_argument('--verify-only',action='store_true')
    parser.add_argument('--limit',type=int)
    args=parser.parse_args(argv)
    if args.apply and args.verify_only:raise ValueError('choose apply or verify-only')
    from vaft.database.metadata import patch_acquisition_time,verify_acquisition_time_patch
    from vaft.database.instrumentation import record_io
    rows=[json.loads(l) for l in args.evidence.open()]
    if any(r['source']!='main' for r in rows) or len({r['shot'] for r in rows})!=len(rows):
        raise ValueError('one unique main row per shot is required')
    selected=[r for r in rows if r['status']=='candidate' and r['has_dataset_description']]
    if args.limit is not None:selected=selected[:args.limit]
    counts=Counter();checks=0
    with record_io(run_id='2354-acquisition-repair') as io:
        if not args.verify_only:
            for n,row in enumerate(selected,1):
                if args.apply:writer_guard()
                check_evidence(row)
                result=patch_acquisition_time(row['shot'],row['proposed'],evidence=row['evidence'],
                                              journal=args.journal,dry_run=not args.apply,
                                              defer_revision_check=True,defer_flush=True)
                counts[result['status']]+=1
                if n%100==0:print(json.dumps({'processed':n,'counts':dict(counts)}),flush=True)
        if args.apply or args.verify_only:
            prepared={}
            for l in args.journal.open():
                event=json.loads(l)
                if event['status']=='prepared':prepared[event['operation_id']]=event
            for n,event in enumerate(prepared.values(),1):
                writer_guard()
                verify_acquisition_time_patch(event,journal=args.journal)
                checks+=1
                if n%100==0:print(json.dumps({'settled_and_verified':checks}),flush=True)
    result={'source':'main','mode':'apply' if args.apply else 'verify-only' if args.verify_only else 'dry-run',
            'evidence_rows':len(rows),'eligible':len(selected),'counts':dict(counts),'verified_operations':checks,
            'unknown_evidence':sum(r['status']=='no_acquisition_evidence' for r in rows),
            'journal':str(args.journal),'io':io.summary()}
    out=args.journal.with_suffix('.summary.json')
    out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)

if __name__=='__main__':main()
