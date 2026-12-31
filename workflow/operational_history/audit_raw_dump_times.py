#!/usr/bin/env python3
"""Stream canonical FileDB raw dumps for acquisition metadata, without arrays."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

# VAFT raw.dump_all_raw_signals_for_shot writes indent=2 JSON. Exact root
# indentation prevents confusing a nested diagnostic field with acquisition
# metadata. Compact archives use a structure-aware streaming root scanner below. Foreign
# layouts are unresolved, never called undated.
_SCALAR=re.compile(rb'\n  "(shot|pulse_datetime|pulse_timezone)"\s*:\s*("(?:[^"\\]|\\.)*"|null|-?\d+)\s*[,}]')
_KEY=re.compile(rb'\n  "(shot|pulse_datetime|pulse_timezone)"\s*:')
_COMPACT = 'streamed root scalars, compact JSON; waveform tokens unparsed'
_PRETTY = 'canonical indent=2 root scalars; waveforms unparsed'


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
                    parser=_COMPACT)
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
                  timestamp_key_present='pulse_datetime' in keys,parser=_PRETTY)
    return result


def _unique_pairs(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('duplicate cache key')
    return obj


def _previous_rows(path, shots):
    """Index only unambiguous rows. Never inspect a filename from the report."""
    cached = {}
    with path.open('rb') as stream:
        for line in stream:
            try:
                old = json.loads(line, object_pairs_hook=_unique_pairs)
            except (ValueError, RecursionError):
                continue  # Including an interrupted final line.
            if not isinstance(old, dict) or type(old.get('shot')) is not int:
                continue
            shot = old['shot']
            if shot in shots:
                cached[shot] = None if shot in cached else old
    return cached


def _identity(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _matches_archive(path, item):
    """Hash stored bytes without inflating gzip, checking for changes during the read."""
    before = path.stat()
    if (type(item['file_bytes']) is not int or item['file_bytes'] != before.st_size
            or type(item['mtime_ns']) is not int or item['mtime_ns'] != before.st_mtime_ns
            or (path.suffix != '.gz' and item['uncompressed_bytes'] != before.st_size)):
        return False
    identity = _identity(before)
    digest = hashlib.sha256()
    size = 0
    with path.open('rb') as stream:
        if _identity(os.fstat(stream.fileno())) != identity:
            return False
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
            size += len(block)
        if _identity(os.fstat(stream.fileno())) != identity:
            return False
    return (size == before.st_size and _identity(path.stat()) == identity
            and digest.hexdigest() == item['sha256'])


def _observation(data, shot):
    from vaft.machine_mapping.dataset_description import pulse_time_begin_utc
    from vaft.machine_mapping.machine_history import pulse_datetime_timezone

    if type(data['shot']) is not int or data['shot'] != shot:
        raise ValueError('raw dump shot identity mismatch')
    data.update(kind='raw_dump', status='observed', value=data.get('pulse_datetime'),
                pulse=data['shot'], source_timezone=data.get('pulse_timezone') or pulse_datetime_timezone())
    if data['value'] not in (None, ''):
        data['utc'] = pulse_time_begin_utc(data['value'], source_timezone=data['source_timezone'])
    return data


def _result(found, errors):
    if errors:
        return 'raw_dump_unresolved', None
    if not found:
        return 'raw_dump_absent', None
    instants = {item['utc'] for item in found if item.get('utc')}
    if len(instants) > 1:
        return 'raw_dump_conflict', None
    if instants:
        return 'candidate', instants.pop()
    return 'raw_dump_timestamp_absent', None


def _cached_observation(item, shot):
    """Rebuild derived evidence, including UTC, from the required scanner fields."""
    data = {key: item[key] for key in ('shot', 'path', 'file_bytes', 'mtime_ns', 'sha256',
                                       'uncompressed_bytes', 'timestamp_key_present', 'parser')}
    for key in ('pulse_datetime', 'pulse_timezone'):
        if key in item:
            data[key] = item[key]
    if data['parser'] == _COMPACT:
        keys = data['root_keys'] = item['root_keys']
        if (not isinstance(keys, list) or keys != sorted(set(keys)) or 'fields' not in keys
                or any((key in keys) != (key in data) for key in ('shot', 'pulse_datetime', 'pulse_timezone'))):
            raise ValueError('inconsistent compact metadata keys')
    elif data['parser'] != _PRETTY:
        raise ValueError('unknown raw dump parser')
    if (data['timestamp_key_present'] is not ('pulse_datetime' in data)
            or type(data['uncompressed_bytes']) is not int or data['uncompressed_bytes'] <= 0
            or type(item['pulse']) is not int):
        raise ValueError('invalid raw dump metadata')
    observed = _observation(data, shot)
    if observed != item:
        raise ValueError('inconsistent derived evidence')
    return observed


def _cached_dumps(old, row, paths):
    """Reuse a complete shot or let the normal scanner handle every current path."""
    if (not old or row.get('source') != 'main' or old.get('source') != 'main'
            or type(row['shot']) is not int or old['shot'] != row['shot']):
        return None
    if old.get('errors') != [] or old.get('status') not in (
            'candidate', 'raw_dump_timestamp_absent', 'raw_dump_absent'):
        return None
    try:
        items = old['raw_dumps']
        if not isinstance(items, list) or [item['path'] for item in items] != [str(p) for p in paths]:
            return None
        found = [_cached_observation(item, row['shot']) for item in items]
        if _result(found, [])[0] != old['status']:
            return None
        if all(_matches_archive(path, item) for path, item in zip(paths, found)):
            return found
    except (KeyError, TypeError, ValueError, OSError, OverflowError):
        return None
    return None


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence',type=Path,required=True)
    parser.add_argument('--filedb',type=Path,default=Path('/srv/vest.filedb'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--previous',type=Path,help='reuse unchanged completed raw-dump audit rows')
    args=parser.parse_args(argv)
    with args.evidence.open() as stream:
        rows = [row for row in map(json.loads, stream) if row['status'] == 'no_acquisition_evidence']
    args.output.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    updated = []
    cached = {}
    if args.previous:
        try:
            cached = _previous_rows(args.previous, {row['shot'] for row in rows})
        except OSError:
            pass  # An unreadable cache cannot establish any completed shots.

    with (args.output/'raw-dump-evidence.jsonl').open('w') as report:
        for row in rows:
            shot=row['shot'];directory=args.filedb/'raw'/str(shot)
            paths=[p for name in (f'vest_{shot}_daq_raw.json.gz',f'vest_{shot}_daq_raw.json') if (p:=directory/name).is_file()]
            found = _cached_dumps(cached.get(shot), row, paths)
            errors = []
            if found is None:
                found = []
                for path in paths:
                    try:
                        found.append(_observation(stream_raw_metadata(path), shot))
                    except Exception as error:
                        errors.append({'path': str(path), 'error': f'{type(error).__name__}: {error}'})
            status, proposed = _result(found, errors)
            detail={'source':'main','shot':shot,'status':status,'raw_dumps':found,'errors':errors}
            report.write(json.dumps(detail,sort_keys=True)+'\n');report.flush();counts[status]+=1
            if status=='candidate':
                updated.append(dict(row, status='candidate', proposed=proposed, evidence=[*row['evidence'], *found]))
            if sum(counts.values())%100==0:print(json.dumps({'raw_dumps_audited':sum(counts.values()),'counts':dict(counts)}),flush=True)
    with (args.output/'additional-date-candidates.jsonl').open('w') as stream:
        for row in updated:stream.write(json.dumps(row,sort_keys=True)+'\n')
    result={'source':'main','counts':dict(counts),'additional_candidates':len(updated),
            'scope':'canonical raw/{shot}/vest_{shot}_daq_raw.json[.gz]; no SQL or mtime-derived dates'}
    (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)

if __name__=='__main__':main()
