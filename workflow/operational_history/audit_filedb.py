#!/usr/bin/env python3
"""Read-only FileDB acquisition evidence and pipeline-2 readiness inventory."""
from __future__ import annotations
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re


def product_metadata(path, *, _exact=False):
    """Read a complete metadata object in a bounded JSON prefix, never waveforms."""
    candidates = [path, path.with_suffix('')] if path.suffix == '.gz' else [path, Path(str(path)+'.gz')]
    paths = [p for p in ([path] if _exact else candidates) if p.is_file()]
    if not paths:
        return {'status': 'absent', 'path': str(path)}
    if len(paths) > 1:
        return {'status': 'alternate_products', 'products': [product_metadata(p, _exact=True) for p in paths]}
    path = paths[0]
    op = gzip.open if path.suffix == '.gz' else open
    with op(path, 'rt', encoding='utf-8') as stream:
        prefix = stream.read(65536)
        for size in (262144, 1048576, 4194304):
            match = re.search(r'"dataset_description"\s*:\s*', prefix)
            if match:
                try:
                    metadata, _ = json.JSONDecoder().raw_decode(prefix[match.end():])
                    if not isinstance(metadata, dict):
                        raise TypeError('dataset_description is not an object')
                    canonical = json.dumps(metadata, sort_keys=True, separators=(',', ':')).encode()
                    return {'status': 'observed', 'path': str(path),
                            'value': metadata.get('pulse_time_begin'),
                            'pulse': metadata.get('data_entry', {}).get('pulse'),
                            'metadata_sha256': hashlib.sha256(canonical).hexdigest(),
                            'file_bytes': path.stat().st_size, 'mtime_ns': path.stat().st_mtime_ns}
                except json.JSONDecodeError:
                    pass
            prefix += stream.read(size-len(prefix))
    return {'status': 'metadata_not_resolved_in_bound', 'path': str(path)}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot',type=Path,required=True)
    parser.add_argument('--filedb',type=Path,default=Path('/srv/vest.filedb'))
    parser.add_argument('--uploads',type=Path,default=Path('/srv/vest.diagnostic'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    from vaft.database.filedb import FileDB
    from vaft.database.history import read_history_snapshot
    from vaft.database.metadata import _acquisition_shot
    from vaft.machine_mapping.dataset_description import pulse_time_begin_utc
    from vaft.machine_mapping.machine_history import pulse_datetime_timezone
    from vaft.machine_mapping.thomson_scattering import thomson_file_shot
    tables,manifest=read_history_snapshot(args.snapshot)
    inventory=tables['inventory']
    if manifest['source']!='main':raise ValueError('this audit is scoped to main')
    args.output.mkdir(parents=True,exist_ok=True)
    f=FileDB(args.filedb)
    zone=pulse_datetime_timezone()
    missing=inventory.loc[inventory.pulse_time_begin.isna() | inventory.pulse_time_begin.eq('')]
    counts=Counter()
    with (args.output/'date-evidence.jsonl').open('w') as stream:
        for n,entry_row in enumerate(missing.itertuples(index=False),1):
            shot=_acquisition_shot(entry_row.shot);evidence=[];issues=[]
            raw=f.raw(shot)/f'vest_{shot}_daq_manifest.json'
            if raw.is_file():
                payload=raw.read_bytes();data=json.loads(payload)
                evidence.append({'status':'observed','kind':'raw_manifest','path':str(raw),
                                 'value':data.get('pulse_datetime'),'source_timezone':data.get('pulse_timezone') or zone,
                                 'pulse':data.get('shot'),'sha256':hashlib.sha256(payload).hexdigest()})
            for stage in ('diagnostics','efit'):
                item=product_metadata(f.omas_product(stage,shot=shot,**({'family':'magnetic'} if stage=='efit' else {})))
                for entry in item.get('products', [item]):
                    entry['kind']=stage;evidence.append(entry)
            instants=[]
            for e in evidence:
                value=e.get('value')
                try:
                    if e.get('pulse') is not None and _acquisition_shot(e['pulse'],name='evidence pulse')!=shot:
                        raise ValueError('shot mismatch')
                    if value in (None,''):continue
                    e['utc']=pulse_time_begin_utc(value,source_timezone=e.get('source_timezone') or zone)
                    instants.append(e['utc'])
                except (ValueError,TypeError) as error:issues.append(str(error))
            unresolved=any(e['status'] in ('ambiguous_products','metadata_not_resolved_in_bound') for e in evidence)
            status=('conflict' if issues or len(set(instants))>1 else 'unresolved_evidence' if unresolved else
                    'candidate' if instants else 'no_acquisition_evidence')
            row={'source':'main','shot':shot,'status':status,'proposed':instants[0] if status=='candidate' else None,
                 'has_dataset_description':bool(entry_row.has_dataset_description),
                 'evidence':evidence,'issues':issues}
            stream.write(json.dumps(row,sort_keys=True)+'\n');stream.flush();counts[status]+=1
            if n%500==0:print(json.dumps({'date_evidence':n,'counts':dict(counts)}),flush=True)
    uploads={};ces={}
    # Actual upload files, with the mapper's exact shot parser. No raw DB access.
    for p in args.uploads.rglob('*.mat'):
        if any(v in ('#recycle','@eaDir') for v in p.parts):continue
        shot=thomson_file_shot(p.name)
        if shot is not None:uploads.setdefault(_acquisition_shot(shot),[]).append(str(p))
        m=re.match(r'^(?:CES|IDS)_(\d+)\.mat$',p.name,re.I)
        if m:ces.setdefault(_acquisition_shot(m[1]),[]).append(str(p))
    stages={};successful_efit=set()
    for stage in ('thomson','ces','core_profiles','composition','ti_inferred','resistive_zeff','electron_efit','kinetic_efit','efit'):
        records=[];sc=Counter()
        base=args.filedb/'omas'/stage
        pattern='magnetic/*/metadata/manifest.json' if stage=='efit' else '*/metadata/manifest.json'
        for p in base.glob(pattern):
            d=json.loads(p.read_text());sc[str(d.get('status'))]+=1
            if stage=='efit':
                if d.get('status')=='success' and d.get('shot') is not None:successful_efit.add(_acquisition_shot(d['shot']))
            else:records.append({'path':str(p),'manifest':d})
        stages[stage]={'counts':dict(sc),'records':records}
    candidates=sorted(successful_efit & set(uploads))
    result={'source':'main','date_counts':dict(counts),'missing_inventory_rows':len(missing),
            'uploads':{'thomson_shots':len(uploads),'ces_shots':len(ces),'thomson_files':sum(map(len,uploads.values())),
                       'root':str(args.uploads),'thomson_by_shot':uploads,'ces_by_shot':ces},
            'stages':stages,'profile_candidates_with_successful_magnetic_efit':candidates,
            'profile_candidates_also_with_ces':sorted(set(candidates)&set(ces))}
    (args.output/'filedb-audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'date_counts':dict(counts),'thomson_shots':len(uploads),'ces_shots':len(ces),
                      'efit_overlap':len(candidates),'kinetic_overlap':len(set(candidates)&set(ces)),
                      'examples':candidates[:15]}),flush=True)

if __name__=='__main__':main()
