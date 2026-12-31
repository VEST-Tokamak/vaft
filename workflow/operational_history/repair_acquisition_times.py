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


def _unique_pairs(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f'duplicate JSON key {key!r}')
        obj[key] = value
    return obj


def _load_json_line(line):
    """Decode one JSONL line, refusing repeated keys within any decoded object."""
    return json.loads(line, object_pairs_hook=_unique_pairs)


def _check_pulses(shot, evidence):
    """Check explicit identities even on entries without a timestamp."""
    from vaft.database.metadata import _acquisition_shot
    if isinstance(evidence, dict):
        pulse = evidence.get('pulse')
        if pulse is not None and _acquisition_shot(pulse, name='evidence pulse') != shot:
            raise ValueError('evidence shot mismatch')
        evidence = evidence.values()
    elif not isinstance(evidence, list):
        return
    for item in evidence:
        if isinstance(item, (dict, list)):
            _check_pulses(shot, item)


def check_evidence(row):
    from vaft.database.metadata import _acquisition_shot
    from vaft.machine_mapping.dataset_description import pulse_time_begin_utc
    _check_pulses(_acquisition_shot(row.get('shot')), row['evidence'])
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
        instants.append(pulse_time_begin_utc(item['value'],source_timezone=item.get('source_timezone') or 'Asia/Seoul'))
    if not instants or set(instants)!={row['proposed']}:raise ValueError('evidence no longer establishes one proposed acquisition instant')


def _validate_prepared(event):
    from vaft.database.metadata import _acquisition_shot
    from vaft.machine_mapping.dataset_description import (
        PULSE_TIME_BEGIN_PATH,
        pulse_time_begin_utc,
    )

    shot = _acquisition_shot(event.get('shot'))
    if (event.get('source') != 'main' or event.get('operation') != 'fill_missing_acquisition_time'
            or event.get('uri') != f'hdf5://main/{shot}/dataset_description.h5'
            or event.get('path') != PULSE_TIME_BEGIN_PATH):
        raise ValueError(f'invalid prepared main acquisition operation for shot {shot}')
    for key in ('operation_id', 'revision_before', 'proposed'):
        if not isinstance(event.get(key), str) or not event[key].strip():
            raise ValueError(f'invalid prepared {key} for shot {shot}')
    if pulse_time_begin_utc(event['proposed']) != event['proposed']:
        raise ValueError(f'expected a prepared UTC acquisition instant for shot {shot}')
    evidence = event.get('evidence')
    if (not isinstance(evidence, (str, dict, list)) or not evidence
            or (isinstance(evidence, str) and not evidence.strip())):
        raise ValueError(f'missing prepared acquisition evidence for shot {shot}')
    _check_pulses(shot, evidence)


def _prepared_operations(journal, *, allow_missing=False):
    """Validate the whole journal before any flush, without reopening evidence files."""
    prepared = {}
    try:
        stream = journal.open(encoding='utf-8')
    except FileNotFoundError:
        if allow_missing:
            return prepared
        raise
    with stream:
        for line in stream:
            event = _load_json_line(line)
            if not isinstance(event, dict) or 'status' not in event:
                raise ValueError('invalid acquisition journal event')
            if event['status'] != 'prepared':
                continue
            _validate_prepared(event)
            key = event['operation_id']
            if key in prepared and json.dumps(prepared[key], sort_keys=True) != json.dumps(event, sort_keys=True):
                raise ValueError(f'conflicting prepared operation_id {key}')
            prepared[key] = event
    return prepared


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence',type=Path,required=True)
    parser.add_argument('--journal',type=Path,required=True,help='Use a separate dedicated main journal per batch.')
    parser.add_argument('--apply',action='store_true')
    parser.add_argument('--verify-only',action='store_true',
                        help='Replay all prepared operations in the whole journal, including interrupted batches.')
    parser.add_argument('--limit',type=int,
                        help='Limit candidate selection only. Verification always covers the whole journal.')
    args=parser.parse_args(argv)
    if args.apply and args.verify_only:raise ValueError('choose apply or verify-only')
    from vaft.database.instrumentation import record_io
    from vaft.database.metadata import (
        _acquisition_shot,
        patch_acquisition_time,
        verify_acquisition_time_patch,
    )
    with args.evidence.open() as stream:
        rows=[_load_json_line(l) for l in stream]
    for row in rows:
        row['shot'] = _acquisition_shot(row.get('shot'))
    if any(r['source']!='main' for r in rows) or len({r['shot'] for r in rows})!=len(rows):
        raise ValueError('one unique main row per shot is required')
    selected=[r for r in rows if r['status']=='candidate' and r['has_dataset_description']]
    if args.limit is not None:selected=selected[:args.limit]
    if args.apply:
        _prepared_operations(args.journal, allow_missing=True)
    if not args.verify_only:
        for row in selected:
            _check_pulses(row['shot'], row['evidence'])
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
            prepared = _prepared_operations(args.journal)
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
