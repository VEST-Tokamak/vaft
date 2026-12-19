#!/usr/bin/env python3
"""Recover metadata-only DDS for an existing empty main entry, from raw evidence."""
from __future__ import annotations
import argparse
from datetime import datetime
import json
from pathlib import Path
import uuid


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence',type=Path,required=True)
    parser.add_argument('--shot',type=int,required=True)
    parser.add_argument('--journal',type=Path,required=True)
    parser.add_argument('--apply',action='store_true')
    args=parser.parse_args(argv)
    import h5pyd
    from omas import ODS
    from vaft import database as db
    from vaft.database._master_lock import shot_master_lock
    from vaft.database.metadata import _journal
    from vaft.machine_mapping.dataset_description import vfit_dataset_description
    from repair_acquisition_times import writer_guard,check_evidence
    candidates=[json.loads(l) for l in args.evidence.open() if json.loads(l)['shot']==args.shot]
    if len(candidates)!=1 or candidates[0]['status']!='candidate' or candidates[0]['source']!='main':
        raise ValueError('one evidence-backed main candidate is required')
    row=candidates[0]
    if row['has_dataset_description']:raise ValueError('use scalar patch for an existing DDS')
    if not any(e.get('kind')=='raw_dump' and e.get('utc')==row['proposed'] for e in row['evidence']):
        raise ValueError('verified raw dump acquisition metadata is required')
    check_evidence(row)
    record={'operation':'initialize_acquisition_metadata','operation_id':uuid.uuid4().hex,
            'source':'main','shot':args.shot,'proposed':row['proposed'],'evidence':row['evidence'],
            'dd_version':'3.41.0','run':1,'run_semantics':'main pipeline run convention; not a raw acquisition field'}
    with shot_master_lock('main',args.shot):
        if args.apply:writer_guard()
        # An existing *empty* entry is required. Never synthesize a shot or
        # replace any previously stored IDS as part of date recovery.
        with h5pyd.Folder(f'/main/{args.shot}/',mode='r') as folder:before=list(folder)
        if before:raise ValueError('entry is no longer empty; re-audit before changing it')
        record.update(before_entries=before,status='prepared' if args.apply else 'would_initialize')
        if args.apply:
            _journal(args.journal,record)
            ods=ODS(consistency_check=False)
            vfit_dataset_description(ods,shot=args.shot,run=1,user='vaft',
                                    description='Acquisition metadata recovered from canonical raw dump (#2354); diagnostic IDS not regenerated',
                                    pulse_datetime=datetime.fromisoformat(row['proposed'].replace('Z','+00:00')))
            try:
                db.save(ods,args.shot,source='main',derived_cache='none',preserve_acquisition_time=True)
                with db.open(args.shot,source='main',paths=['dataset_description']) as check:
                    actual=check['dataset_description.pulse_time_begin']
                    if actual!=row['proposed']:raise RuntimeError('new metadata readback mismatch')
                with h5pyd.Folder(f'/main/{args.shot}/',mode='r') as folder:after=list(folder)
                if set(after)!={'dataset_description.h5','master.h5'}:raise RuntimeError('unexpected IDS set after metadata initialization')
                record.update(status='verified',after_entries=after,readback=actual)
            except Exception as error:
                _journal(args.journal,dict(record,status='initialization_error',error=f'{type(error).__name__}: {error}'))
                raise
        _journal(args.journal,record)
    print(json.dumps({k:record[k] for k in ('operation','shot','proposed','status')}),flush=True)

if __name__=='__main__':main()
