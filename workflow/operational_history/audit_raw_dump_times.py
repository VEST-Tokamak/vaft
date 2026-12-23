#!/usr/bin/env python3
"""Stream canonical FileDB raw dumps for acquisition metadata, without arrays."""
from __future__ import annotations
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re

# VAFT raw.dump_all_raw_signals_for_shot writes indent=2 JSON. Exact root
# indentation prevents confusing a nested diagnostic field with acquisition
# metadata. Compact archives use a structure-aware streaming root scanner below. Foreign
# layouts are unresolved, never called undated.
_SCALAR=re.compile(rb'\n  "(shot|pulse_datetime|pulse_timezone)"\s*:\s*("(?:[^"\\]|\\.)*"|null|-?\d+)\s*[,}]')
_KEY=re.compile(rb'\n  "(shot|pulse_datetime|pulse_timezone)"\s*:')


def _stream_compact_metadata(path, *, chunk_size):
    """Root-scalar scanner for compact JSON; numeric waveform tokens are skipped."""
    structural=re.compile(rb'[{}\[\]"\\]')
    scalar=re.compile(rb'^\s*:\s*("(?:[^"\\]|\\.)*"|null|-?\d+)\s*[,}]')
    path=Path(path);before=path.stat();digest=hashlib.sha256();compressed=0
    class Reader:
        def __init__(self,stream):self.stream=stream
        def read(self,size=-1):
            nonlocal compressed
            value=self.stream.read(size);digest.update(value);compressed+=len(value);return value
        def __getattr__(self,name):return getattr(self.stream,name)
    metadata={};root_keys=set();stack=[];inside=False;escaped_at=None;capture=False
    pieces=[];captured=0;pending=None;offset=0;started=False
    def resolve_pending(key,data):
        stripped=data.lstrip()
        if not stripped:return (key,data)
        if not stripped.startswith(b':'):return None  # a root string value, not a key
        root_keys.add(key)
        if key=='fields':
            rest=stripped[1:].lstrip()
            if not rest:return (key,data)
            if not rest.startswith(b'{'):raise ValueError('raw fields must be an object')
            return None
        if key not in ('shot','pulse_datetime','pulse_timezone'):return None
        match=scalar.match(data)
        if match:
            if key in metadata:raise ValueError(f'duplicate root metadata key: {key}')
            metadata[key]=json.loads(match.group(1));return None
        if len(data)>=4096:raise ValueError('root metadata scalar exceeds supported bound')
        return (key,data)
    with path.open('rb') as original:
        reader=Reader(original);stream=gzip.GzipFile(fileobj=reader,mode='rb') if path.suffix=='.gz' else reader
        try:
            while True:
                block=stream.read(chunk_size)
                if not block:break
                if pending:pending=resolve_pending(pending[0],(pending[1]+block)[:4096])
                capture_start=0 if inside and capture else None
                for match in structural.finditer(block):
                    at=match.start();absolute=offset+at;char=match.group()
                    if inside:
                        if escaped_at is not None:
                            if absolute==escaped_at:escaped_at=None;continue
                            if absolute>escaped_at:escaped_at=None
                        if char==b'\\':escaped_at=absolute+1;continue
                        if char!=b'"':continue
                        if capture:
                            fragment=block[capture_start:at+1];captured+=len(fragment)
                            if captured<=4096:
                                pieces.append(fragment);key=json.loads(b''.join(pieces))
                                # A pending root value can close at this block's
                                # final quote, with its delimiter in the next block.
                                # That string is the value, not another root key.
                                if pending is None:
                                    pending=resolve_pending(key,block[at+1:at+4097])
                        inside=False;capture=False;pieces=[];captured=0;capture_start=None
                    elif char==b'"':
                        inside=True;capture=len(stack)==1;capture_start=at if capture else None
                        pieces=[];captured=0
                    elif char in (b'{',b'['):
                        if not stack:
                            if started or char!=b'{':raise ValueError('unsupported raw-dump root layout')
                            started=True
                        stack.append(char)
                    elif char in (b'}',b']'):
                        if not stack or stack.pop()!={b'}':b'{',b']':b'['}[char]:raise ValueError('unbalanced raw dump')
                    else:raise ValueError('invalid escape outside a JSON string')
                if inside and capture:
                    fragment=block[capture_start:];captured+=len(fragment)
                    if captured<=4096:pieces.append(fragment)
                offset+=len(block)
        finally:
            if path.suffix=='.gz':stream.close()
    after=path.stat()
    if stack or inside or pending:raise ValueError('incomplete raw dump')
    if not started or 'shot' not in metadata or 'fields' not in root_keys:
        raise ValueError('unsupported raw-dump layout; acquisition absence not inferred')
    if before.st_size!=after.st_size or before.st_mtime_ns!=after.st_mtime_ns or compressed!=before.st_size:
        raise ValueError('raw dump changed or was not fully consumed')
    metadata.update(path=str(path),sha256=digest.hexdigest(),file_bytes=before.st_size,
                    mtime_ns=before.st_mtime_ns,uncompressed_bytes=offset,
                    timestamp_key_present='pulse_datetime' in metadata,root_keys=sorted(root_keys),
                    parser='streamed root scalars, compact JSON; waveform tokens unparsed')
    return metadata


def stream_raw_metadata(path, *, chunk_size=1024*1024):
    """Inspect root scalars in the canonical pretty-JSON archive format.

    The whole compressed stream is read (including gzip CRC), hashing original
    bytes. Only a small prefix/tail and scalar tokens are retained. Waveform
    numbers, including VAFT's JSON NaN values, are neither parsed nor allocated.
    This is a schema-specific metadata scanner, not a general JSON validator.
    """
    path=Path(path)
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rb') as probe:header=probe.read(256)
    if not re.search(rb'\n  "fields"\s*:\s*{',header):
        return _stream_compact_metadata(path,chunk_size=chunk_size)
    before=path.stat();digest=hashlib.sha256();compressed=0
    class Reader:
        def __init__(self,stream):self.stream=stream
        def read(self,size=-1):
            nonlocal compressed
            data=self.stream.read(size);digest.update(data);compressed+=len(data);return data
        def __getattr__(self,name):return getattr(self.stream,name)
    result={};positions={};keys=set();tail=b'';prefix=b'';offset=0
    with path.open('rb') as original:
        reader=Reader(original)
        stream=gzip.GzipFile(fileobj=reader,mode='rb') if path.suffix=='.gz' else reader
        try:
            while True:
                block=stream.read(chunk_size)
                if not block:break
                prefix=(prefix+block)[:65536]
                buf=tail+block;base=offset-len(tail)
                for match in _KEY.finditer(buf):keys.add(match.group(1).decode())
                for match in _SCALAR.finditer(buf):
                    key=match.group(1).decode();location=base+match.start()
                    if key in positions:
                        if positions[key]!=location:raise ValueError(f'duplicate root metadata key: {key}')
                        continue
                    result[key]=json.loads(match.group(2));positions[key]=location
                offset+=len(block);tail=buf[-1024:]
        finally:
            if path.suffix=='.gz':stream.close()
    after=path.stat()
    if before.st_size!=after.st_size or before.st_mtime_ns!=after.st_mtime_ns:raise ValueError('raw dump changed during audit')
    if not prefix.lstrip().startswith(b'{') or not re.search(rb'\n  "fields"\s*:\s*{',prefix) or not tail.rstrip().endswith(b'}'):
        raise ValueError('unsupported raw-dump layout; acquisition absence not inferred')
    if keys-set(result):raise ValueError('root metadata scalar unresolved or larger than supported bound')
    if 'shot' not in result:raise ValueError('raw dump has no resolved root shot identity')
    if compressed!=before.st_size:raise ValueError('raw dump was not completely consumed')
    result.update(path=str(path),sha256=digest.hexdigest(),file_bytes=before.st_size,
                  mtime_ns=before.st_mtime_ns,uncompressed_bytes=offset,
                  timestamp_key_present='pulse_datetime' in keys,parser='canonical indent=2 root scalars; waveforms unparsed')
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence',type=Path,required=True)
    parser.add_argument('--filedb',type=Path,default=Path('/srv/vest.filedb'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--previous',type=Path,help='reuse unchanged completed raw-dump audit rows')
    args=parser.parse_args(argv)
    from vaft.machine_mapping.dataset_description import pulse_time_begin_utc
    from vaft.machine_mapping.machine_history import pulse_datetime_timezone
    rows=[json.loads(l) for l in args.evidence.open()]
    args.output.mkdir(parents=True,exist_ok=True);counts=Counter();updated=[]
    cached={}
    if args.previous:
        for line in args.previous.open():
            try:
                old=json.loads(line)
            except json.JSONDecodeError:
                continue  # an interrupted final line is not a completed row
            if old['status'] not in ('candidate','raw_dump_timestamp_absent','raw_dump_absent'):continue
            valid=True
            for item in old['raw_dumps']:
                p=Path(item['path'])
                if not p.is_file() or p.stat().st_mtime_ns!=item['mtime_ns'] or p.stat().st_size!=item['file_bytes']:valid=False
            if valid:cached[old['shot']]=old

    with (args.output/'raw-dump-evidence.jsonl').open('w') as report:
        for n,row in enumerate(rows,1):
            if row['status']!='no_acquisition_evidence':continue
            shot=row['shot'];directory=args.filedb/'raw'/str(shot)
            paths=[p for name in (f'vest_{shot}_daq_raw.json.gz',f'vest_{shot}_daq_raw.json') if (p:=directory/name).is_file()]
            old=cached.get(shot)
            if old and bool(paths)!=bool(old['raw_dumps']):old=None
            found=list(old['raw_dumps']) if old else [];errors=[]
            instants=[item['utc'] for item in found if item.get('utc')]
            for p in ([] if old else paths):
                try:
                    data=stream_raw_metadata(p)
                    if type(data['shot']) is not int or data['shot']!=shot:raise ValueError('raw dump shot identity mismatch')
                    data.update(kind='raw_dump',status='observed',value=data.get('pulse_datetime'),pulse=data['shot'],
                                source_timezone=data.get('pulse_timezone') or pulse_datetime_timezone())
                    if data['value'] not in (None,''):
                        data['utc']=pulse_time_begin_utc(data['value'],source_timezone=data['source_timezone']);instants.append(data['utc'])
                    found.append(data)
                except Exception as error:errors.append({'path':str(p),'error':f'{type(error).__name__}: {error}'})
            status=('raw_dump_absent' if not paths else 'raw_dump_unresolved' if errors else
                    'raw_dump_conflict' if len(set(instants))>1 else 'candidate' if instants else 'raw_dump_timestamp_absent')
            detail={'source':'main','shot':shot,'status':status,'raw_dumps':found,'errors':errors}
            report.write(json.dumps(detail,sort_keys=True)+'\n');report.flush();counts[status]+=1
            if status=='candidate':
                item=dict(row,status='candidate',proposed=instants[0],evidence=[*row['evidence'],*found]);updated.append(item)
            if sum(counts.values())%100==0:print(json.dumps({'raw_dumps_audited':sum(counts.values()),'counts':dict(counts)}),flush=True)
    with (args.output/'additional-date-candidates.jsonl').open('w') as stream:
        for row in updated:stream.write(json.dumps(row,sort_keys=True)+'\n')
    result={'source':'main','counts':dict(counts),'additional_candidates':len(updated),
            'scope':'canonical raw/{shot}/vest_{shot}_daq_raw.json[.gz]; no SQL or mtime-derived dates'}
    (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)

if __name__=='__main__':main()
