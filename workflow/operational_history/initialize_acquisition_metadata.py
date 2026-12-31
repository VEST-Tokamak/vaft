#!/usr/bin/env python3
"""Recover metadata-only DDS for an existing empty main entry, from raw evidence."""
from __future__ import annotations
import argparse
from datetime import datetime
import json
from pathlib import Path
import uuid


def _initialization_candidate(path, shot):
    from repair_acquisition_times import _load_json_line, check_evidence

    from vaft.database.metadata import _acquisition_shot

    shot = _acquisition_shot(shot)
    row = None
    with path.open() as stream:
        for line in stream:
            item = _load_json_line(line)
            if not isinstance(item, dict) or 'shot' not in item:
                raise ValueError('invalid acquisition evidence row')
            if _acquisition_shot(item.get('shot')) == shot:
                if row is not None:
                    raise ValueError(f'duplicate evidence for shot {shot}')
                row = item
    if row is None or row.get('status') != 'candidate' or row.get('source') != 'main':
        raise ValueError('one evidence-backed main candidate is required')
    if row.get('has_dataset_description') is not False:
        raise ValueError('initialization requires has_dataset_description=false')

    proposed = row.get('proposed')
    evidence = row.get('evidence')
    if not isinstance(proposed, str) or not proposed.strip() or not isinstance(evidence, list):
        raise ValueError('missing acquisition proposal or evidence')
    raw_witness = False
    if not all(isinstance(item, dict) for item in evidence):
        raise ValueError('invalid acquisition evidence item')
    for item in evidence:
        raw = item.get('kind') == 'raw_dump'
        if raw and 'shot' in item and _acquisition_shot(item['shot'], name='raw shot') != shot:
            raise ValueError('raw dump shot mismatch')
        if item.get('value') in (None, ''):
            continue
        if not all(isinstance(item.get(k), str) and item[k].strip() for k in ('value', 'path')):
            raise ValueError('invalid dated evidence value or path')
        # check_evidence hashes only dated items carrying their own sha256.
        if (raw and item.get('utc') == proposed and item.get('sha256')
                and item.get('pulse') is not None
                and _acquisition_shot(item['pulse'], name='raw pulse') == shot):
            raw_witness = True
    if not raw_witness:
        raise ValueError('verified raw dump acquisition metadata is required')
    try:
        check_evidence(row)
    except (KeyError, TypeError, OverflowError) as error:
        raise ValueError('malformed acquisition evidence') from error
    return row


def _verify_stored_identity(root, expected):
    """Check every stored representation before OMAS scalar coercion can hide errors."""
    from vaft.database.metadata import _acquisition_shot

    names = set(root.keys())
    entry = root['data_entry'] if 'data_entry' in names else {}
    nested = set(entry.keys())
    for field, target in expected.items():
        flat = f'data_entry&{field}'
        if flat not in names and field not in nested:
            raise ValueError(f'missing stored {field}')
        if flat in names and _acquisition_shot(root[flat][()], name=f'stored {field}') != target:
            raise ValueError(f'stored {field} readback mismatch')
        if field in nested and _acquisition_shot(entry[field][()], name=f'stored {field}') != target:
            raise ValueError(f'nested {field} readback mismatch')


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
    from vaft.database.metadata import _acquisition_shot, _journal
    from vaft.machine_mapping.dataset_description import vfit_dataset_description
    from repair_acquisition_times import writer_guard
    row = _initialization_candidate(args.evidence, args.shot)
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
                expected = {'pulse': args.shot, 'run': 1}
                with db.open(args.shot,source='main',paths=['dataset_description']) as check:
                    actual=check['dataset_description.pulse_time_begin']
                    if actual!=row['proposed']:raise RuntimeError('new metadata readback mismatch')
                    for field, target in expected.items():
                        value = check[f'dataset_description.data_entry.{field}']
                        if _acquisition_shot(value, name=field) != target:
                            raise ValueError(f'logical {field} readback mismatch')
                with h5pyd.File(f'hdf5://main/{args.shot}/dataset_description.h5', 'r') as handle:
                    _verify_stored_identity(handle['dataset_description'], expected)
                with h5pyd.Folder(f'/main/{args.shot}/',mode='r') as folder:after=list(folder)
                if set(after)!={'dataset_description.h5','master.h5'}:raise RuntimeError('unexpected IDS set after metadata initialization')
                record.update(status='verified',after_entries=after,readback=actual)
            except Exception as error:
                _journal(args.journal,dict(record,status='initialization_error',error=f'{type(error).__name__}: {error}'))
                raise
        _journal(args.journal,record)
    print(json.dumps({k:record[k] for k in ('operation','shot','proposed','status')}),flush=True)

if __name__=='__main__':main()
