"""Missing-only scalar repair never materializes or republishes physics IDS."""
import json
from contextlib import contextmanager
from io import StringIO
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

from vaft.database.metadata import patch_acquisition_time, verify_acquisition_time_patch
from workflow.operational_history import audit_filedb, audit_raw_dump_times
from workflow.operational_history import repair_acquisition_times as repair


def _line(record):
    """JSONL line; pre-rendered strings let tests inject raw duplicate-key text."""
    return record if isinstance(record, str) else json.dumps(record) + '\n'


def _duplicated(record, key, value):
    """Render a record repeating ``"key": value`` (equal value) inside the same object."""
    text = json.dumps(record)
    pair = f'{json.dumps(key)}: {json.dumps(value)}'
    assert text.count(pair) == 1
    return text.replace(pair, f'{pair}, {pair}') + '\n'


@pytest.fixture
def server(monkeypatch):
    import h5pyd
    import vaft.database._master_lock as locking
    state = {'leaf': None, 'exists': False, 'revision': 1, 'modes': [], 'held': False,
             'pulse': 41524, 'flushes': 0, 'shot': 41524}
    class Node:
        def __init__(self, field): self.field = field
        def __getitem__(self, key): return state[self.field]
        def __setitem__(self, key, value): state.update(leaf=value, revision=state['revision']+1)
    class Root:
        def keys(self):
            names = ['pulse_time_begin'] if state['exists'] else []
            if 'pulse' in state: names.append('data_entry&pulse')
            if 'nested' in state: names.append('data_entry')
            return names
        def __getitem__(self, name):
            if name == 'data_entry': return {'pulse': Node('nested')}
            return Node({'data_entry&pulse': 'pulse', 'pulse_time_begin': 'leaf'}[name])
        def create_dataset(self, name, *, data, dtype):
            assert state['held'] and name == 'pulse_time_begin'
            state.update(leaf=data, exists=True, revision=state['revision']+1)
    class Handle:
        @property
        def modified(self): return state['revision']
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def __getitem__(self, key):
            assert key == 'dataset_description';return Root()
        def flush(self): state['flushes'] += 1
        def close(self, **kwargs): pass
    def file(uri, mode):
        assert uri == f"hdf5://main/{state['shot']}/dataset_description.h5" and state['held']
        state['modes'].append(mode);return Handle()
    @contextmanager
    def lock(*args):
        state['held']=True
        try: yield
        finally: state['held']=False
    monkeypatch.setattr(h5pyd, 'File', file)
    monkeypatch.setattr(locking, 'shot_master_lock', lock)
    return state


def test_dry_run_is_read_only(server):
    r=patch_acquisition_time(41524,'2023-10-28T00:26:21',evidence='raw manifest')
    assert r['status']=='would_fill' and not server['exists']
    assert server['modes']==['r']


def test_missing_scalar_write_is_journaled_and_verified(server,tmp_path):
    p=tmp_path/'repair.jsonl'
    r=patch_acquisition_time(41524,'2023-10-28T00:26:21',evidence={'raw_sha256':'evidence'},journal=p,dry_run=False)
    assert r['status']=='verified' and server['leaf']=='2023-10-27T15:26:21Z'
    assert server['modes']==['r+','r']
    assert [json.loads(l)['status'] for l in p.read_text().splitlines()]==['prepared','verified']


def test_existing_equivalent_clock_is_not_rewritten(server,tmp_path):
    server.update(exists=True,leaf='2023-10-28T00:26:21')
    r=patch_acquisition_time(41524,'2023-10-27T15:26:21Z',evidence='diagnostics',journal=tmp_path/'journal',dry_run=False)
    assert r['status']=='unchanged' and server['revision']==1


@pytest.mark.parametrize('kind',['conflict','shot'])
def test_conflicts_are_refused_before_any_change(server,kind,tmp_path):
    if kind=='conflict':server.update(exists=True,leaf='2020-01-01T00:00:00Z')
    else:server['pulse']=41525
    with pytest.raises(ValueError):
        patch_acquisition_time(41524,'2023-10-28T00:26:21',evidence='raw',journal=tmp_path/'j',dry_run=False)
    assert server['revision']==1


@pytest.mark.parametrize('shot, pulse', [
    (41524, 41524.75), (41524, np.array([41524])), (41524, None),
    (41524, -1), (41524, np.inf), (41524, np.nan), (1, True), (1, np.bool_(True)),
])
def test_invalid_stored_pulse_precedes_journal_and_write(server, tmp_path, shot, pulse):
    server.update(shot=shot, pulse=pulse)
    journal = tmp_path / 'j'
    with pytest.raises(ValueError, match='pulse'):
        patch_acquisition_time(shot, '2023-10-28T00:26:21', evidence='raw',
                               journal=journal, dry_run=False)
    assert not journal.exists() and not server['exists'] and not server['held']
    assert server['revision'] == 1 and server['flushes'] == 0


@pytest.mark.parametrize('nested', [41525, 41524.75])
def test_matching_flat_pulse_cannot_hide_invalid_nested_pulse(server, tmp_path, nested):
    server.update(nested=nested, exists=True, leaf='')
    journal = tmp_path / 'j'
    with pytest.raises(ValueError, match='pulse'):
        patch_acquisition_time(41524, '2023-10-28T00:26:21', evidence='raw',
                               journal=journal, dry_run=False)
    assert not journal.exists() and server['leaf'] == '' and server['revision'] == 1


@pytest.mark.parametrize('identities', [
    {}, {'nested': np.int64(41524)}, {'pulse': b'41524', 'nested': np.float64(41524)},
])
def test_absent_or_matching_pulses_allow_deferred_verification(server, tmp_path, identities):
    del server['pulse']
    server.update(identities)
    journal = tmp_path / 'j'
    pending = patch_acquisition_time(41524, '2023-10-28T00:26:21', evidence='raw',
                                     journal=journal, dry_run=False,
                                     defer_revision_check=True, defer_flush=True)
    result = verify_acquisition_time_patch(pending, journal=journal)
    assert result['status'] == 'verified' and server['flushes'] == 1
    assert server['leaf'] == '2023-10-27T15:26:21Z'


@pytest.mark.parametrize('shot', [41524.75, np.bool_(True), np.array([41524])])
def test_invalid_record_shot_refused_before_open(server, tmp_path, shot):
    with pytest.raises(ValueError, match='shot'):
        verify_acquisition_time_patch({'source': 'main', 'shot': shot}, journal=tmp_path / 'j')
    assert not server['modes'] and not server['held']


@pytest.mark.parametrize('change', [{'pulse': 41525}, {'nested': 41524.75}])
def test_deferred_flush_refuses_changed_identity(server, tmp_path, change):
    journal = tmp_path / 'j'
    pending = patch_acquisition_time(41524, '2023-10-28T00:26:21', evidence='raw',
                                     journal=journal, dry_run=False,
                                     defer_revision_check=True, defer_flush=True)
    server.update(change)
    with pytest.raises(ValueError, match='pulse'):
        verify_acquisition_time_patch(pending, journal=journal)
    failure = json.loads(journal.read_text().splitlines()[-1])
    assert failure['status'] == 'verification_error' and failure['verification_attempts'] == 0
    assert not failure['flush_confirmed'] and server['flushes'] == 0 and not server['held']
    assert server['leaf'] == pending['proposed'] and server['revision'] == 2


@pytest.mark.parametrize('bad_read', [1, 2])
def test_pulse_checked_on_each_revision_read(server, tmp_path, monkeypatch, bad_read):
    import h5pyd

    from vaft.database import metadata
    journal = tmp_path / 'j'
    factory = h5pyd.File

    def file(uri, mode):
        handle = factory(uri, mode)
        if mode == 'r':
            if server['modes'].count('r') == bad_read:
                server.update(nested=41525, revision=2)
            else:
                server['revision'] = 1
        return handle

    monkeypatch.setattr(h5pyd, 'File', file)
    monkeypatch.setattr(metadata.time, 'sleep', lambda _: None)
    with pytest.raises(ValueError, match='pulse'):
        patch_acquisition_time(41524, '2023-10-28T00:26:21', evidence='raw',
                               journal=journal, dry_run=False)
    failure = json.loads(journal.read_text().splitlines()[-1])
    assert failure['status'] == 'verification_error' and failure['verification_attempts'] == bad_read
    assert server['flushes'] == 1 and not server['held']


def test_no_unjournaled_or_unproven_write(server):
    with pytest.raises(ValueError,match='journal'):
        patch_acquisition_time(41524,'2023-10-28T00:26:21',evidence='raw',dry_run=False)
    with pytest.raises(ValueError,match='evidence'):
        patch_acquisition_time(41524,'2023-10-28T00:26:21',evidence='')
    assert not server['modes']


def test_auth_failure_is_not_absence(server,monkeypatch,tmp_path):
    import h5pyd
    def fail(*a,**kw):raise PermissionError(403,'denied')
    monkeypatch.setattr(h5pyd,'File',fail)
    with pytest.raises(PermissionError):
        patch_acquisition_time(41524,'2023-10-28T00:26:21',evidence='raw',journal=tmp_path/'j',dry_run=False)
    assert not server['exists'] and not server['held']


def test_journal_failure_precedes_mutation(server,monkeypatch,tmp_path):
    import vaft.database.metadata as m
    def fail(*a):raise OSError('disk full')
    monkeypatch.setattr(m,'_journal',fail)
    with pytest.raises(OSError,match='disk full'):
        patch_acquisition_time(41524,'2023-10-28T00:26:21',evidence='raw',journal=tmp_path/'j',dry_run=False)
    assert not server['exists'] and not server['held']


def test_readback_mismatch_is_audited_and_raises(server,monkeypatch,tmp_path):
    import h5pyd
    factory=h5pyd.File
    def corrupt(uri,mode):
        if mode=='r':server['leaf']='wrong'
        return factory(uri,mode)
    monkeypatch.setattr(h5pyd,'File',corrupt)
    p=tmp_path/'j'
    with pytest.raises(RuntimeError,match='readback'):
        patch_acquisition_time(41524,'2023-10-28T00:26:21',evidence='raw',journal=p,dry_run=False)
    assert json.loads(p.read_text().splitlines()[-1])['status']=='verification_error'
    assert not server['held']


def test_batch_write_remains_pending_until_explicit_flush_and_revision_check(server,tmp_path):
    p=tmp_path/'j'
    result=patch_acquisition_time(41524,'2023-10-28T00:26:21',evidence='raw',journal=p,
                                   dry_run=False,defer_revision_check=True,defer_flush=True)
    assert result['status']=='written_pending_flush' and not result['flush_confirmed']
    result=verify_acquisition_time_patch(result,journal=p)
    assert result['status']=='verified' and result['flush_confirmed']
    assert [json.loads(l)['status'] for l in p.read_text().splitlines()]==['prepared','written_pending_flush','verified']


def test_eventual_revision_statistics_are_polled_without_rewriting(server,monkeypatch,tmp_path):
    import h5pyd
    import vaft.database.metadata as m
    factory=h5pyd.File
    reads=[]
    def file(uri,mode):
        if mode=='r':
            reads.append(True)
            server['revision']=1 if len(reads)==1 else 2
        return factory(uri,mode)
    monkeypatch.setattr(h5pyd,'File',file)
    monkeypatch.setattr(m.time,'sleep',lambda *_:None)
    result=patch_acquisition_time(41524,'2023-10-28T00:26:21',evidence='raw',journal=tmp_path/'j',dry_run=False)
    assert result['status']=='verified' and result['verification_attempts']==2
    assert server['modes'].count('r+')==1


def test_raw_dump_metadata_scanner_ignores_nested_dates_and_handles_chunk_boundaries(tmp_path):
    import runpy,gzip
    from pathlib import Path
    scanner=runpy.run_path(str(Path(__file__).resolve().parents[1]/'workflow/operational_history/audit_raw_dump_times.py'))['stream_raw_metadata']
    p=tmp_path/'raw.json.gz'
    payload={'shot':41524,'fields':{'x':{'pulse_datetime':'WRONG','data':[float('nan')]*1000}},
             'pulse_datetime':'2023-10-28T00:26:21','pulse_timezone':'Asia/Seoul'}
    with gzip.open(p,'wt') as f:json.dump(payload,f,indent=2)
    r=scanner(p,chunk_size=17)
    assert r['shot']==41524 and r['pulse_datetime']=='2023-10-28T00:26:21'
    assert r['timestamp_key_present'] and r['file_bytes']==p.stat().st_size


def test_raw_dump_scanner_does_not_infer_absence_from_foreign_json_layout(tmp_path):
    import runpy
    from pathlib import Path
    scanner=runpy.run_path(str(Path(__file__).resolve().parents[1]/'workflow/operational_history/audit_raw_dump_times.py'))['stream_raw_metadata']
    p=tmp_path/'raw.json';p.write_text(json.dumps({'unrelated':10}))
    with pytest.raises(ValueError,match='unsupported'):scanner(p)


@pytest.mark.parametrize("chunk_size",[5,11,17,31,64,256])
def test_compact_raw_dump_scanner_skips_nested_waveforms_and_escaped_strings(tmp_path,chunk_size):
    import runpy,gzip
    from pathlib import Path
    scan=runpy.run_path(str(Path(__file__).resolve().parents[1]/'workflow/operational_history/audit_raw_dump_times.py'))['stream_raw_metadata']
    payload={'shot':41524,'fields':{'x':{'pulse_datetime':'wrong','label':'quoted \" { } \\ text','data':[float('nan')]*50}},
             'pulse_datetime':'2023-10-28T00:26:21','pulse_timezone':'Asia/Seoul'}
    p=tmp_path/'raw.json.gz'
    with gzip.open(p,'wt') as stream:json.dump(payload,stream,separators=(',',':'))
    result=scan(p,chunk_size=chunk_size)
    assert result['pulse_datetime']=='2023-10-28T00:26:21' and result['shot']==41524
    assert result['root_keys']==['fields','pulse_datetime','pulse_timezone','shot']


def test_compact_raw_dump_scanner_rejects_duplicate_metadata(tmp_path):
    import runpy
    from pathlib import Path
    scan=runpy.run_path(str(Path(__file__).resolve().parents[1]/'workflow/operational_history/audit_raw_dump_times.py'))['stream_raw_metadata']
    p=tmp_path/'raw.json';p.write_text('{"shot":10,"fields":{},"pulse_datetime":"2024-01-01T00:00:00Z","pulse_datetime":"2025-01-01T00:00:00Z"}')
    with pytest.raises(ValueError,match='duplicate'):scan(p,chunk_size=17)


@pytest.fixture
def raw_audit(tmp_path):
    import gzip

    root = tmp_path / 'filedb'
    evidence = tmp_path / 'date-evidence.jsonl'
    evidence.write_text(_line({'source': 'main', 'shot': 41524, 'status': 'no_acquisition_evidence',
                               'evidence': []}))
    previous = tmp_path / 'initial' / 'raw-dump-evidence.jsonl'

    def dump(suffix, timestamp='2023-10-28T00:26:21', *, shot=41524, filedb=root):
        path = filedb / 'raw' / '41524' / f'vest_41524_daq_raw.json{suffix}'
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {'shot': shot, 'fields': {}, 'pulse_datetime': timestamp, 'pulse_timezone': 'Asia/Seoul'}
        data = json.dumps(payload, indent=None if suffix else 2).encode()
        path.write_bytes(gzip.compress(data, compresslevel=0, mtime=0) if suffix else data)
        return path

    def run(name, filedb=root):
        output = tmp_path / name
        args = ['--evidence', str(evidence), '--filedb', str(filedb), '--output', str(output)]
        if name == 'resumed':
            args.extend(['--previous', str(previous)])
        audit_raw_dump_times.main(args)
        detail = json.loads((output / previous.name).read_text())
        candidates = (output / 'additional-date-candidates.jsonl').read_text().splitlines()
        return detail, [json.loads(line) for line in candidates]

    return SimpleNamespace(dump=dump, run=run, previous=previous)


@pytest.mark.parametrize('first', ['', '.gz'])
@pytest.mark.parametrize('change,expected', [
    ('conflict', 'raw_dump_conflict'), ('equal', 'candidate'),
    ('malformed', 'raw_dump_unresolved'), ('wrong_shot', 'raw_dump_unresolved'),
])
def test_raw_audit_resume_added_sibling(raw_audit, first, change, expected):
    original = raw_audit.dump(first)
    _, initial = raw_audit.run('initial')
    repair.check_evidence(initial[0])
    sibling = raw_audit.dump('' if first else '.gz',
                             '2023-10-28T00:26:22' if change == 'conflict' else '2023-10-28T00:26:21',
                             shot=41525 if change == 'wrong_shot' else 41524)
    if change == 'malformed':
        sibling.write_bytes(b'{')
    detail, candidates = raw_audit.run('resumed')
    assert (detail, candidates) == raw_audit.run('fresh')
    assert detail['status'] == expected
    if expected == 'candidate':
        assert [item['path'] for item in candidates[0]['evidence']] == [
            str(path) for path in sorted([original, sibling], reverse=True)]
    else:
        assert candidates == []


def test_raw_audit_resume_same_size_and_mtime(raw_audit):
    import os

    path = raw_audit.dump('')
    raw_audit.run('initial')
    before = path.stat()
    raw_audit.dump('', '2023-10-28T00:26:22')
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert (path.stat().st_size, path.stat().st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    detail, candidates = raw_audit.run('resumed')
    assert (detail, candidates) == raw_audit.run('fresh')
    assert candidates[0]['proposed'] == '2023-10-27T15:26:22Z'


def test_raw_audit_resume_unchanged_skips_decompression(raw_audit, monkeypatch):
    raw_audit.dump('.gz')
    raw_audit.dump('')
    initial = raw_audit.run('initial')
    assert initial[0]['status'] == 'candidate'
    with raw_audit.previous.open('ab') as stream:
        stream.write(b'{"shot":')
    scan = Mock(side_effect=AssertionError('unchanged archives should be reused'))
    monkeypatch.setattr(audit_raw_dump_times, 'stream_raw_metadata', scan)
    monkeypatch.setattr(audit_raw_dump_times.gzip, 'GzipFile', scan)
    assert raw_audit.run('resumed') == initial
    scan.assert_not_called()


def test_raw_audit_resume_never_probes_previous_root(raw_audit, tmp_path, monkeypatch):
    old = raw_audit.dump('.gz')
    raw_audit.run('initial')
    other = tmp_path / 'other'
    raw_audit.dump('.gz', '2023-10-28T00:26:22', filedb=other)
    for method in ('stat', 'open'):
        original = getattr(type(old), method)

        def guarded(path, *args, original=original, **kwargs):
            assert path != old
            return original(path, *args, **kwargs)

        monkeypatch.setattr(type(old), method, guarded)
    assert raw_audit.run('resumed', other) == raw_audit.run('fresh', other)


@pytest.mark.parametrize('change', ['source', 'pulse', 'utc', 'partial', 'duplicate', 'reversed'])
def test_raw_audit_resume_invalid_cache_rescans(raw_audit, monkeypatch, change):
    raw_audit.dump('.gz')
    raw_audit.dump('')
    initial = raw_audit.run('initial')
    row = json.loads(raw_audit.previous.read_text())
    item = row['raw_dumps'][0]
    if change == 'source':
        row['source'] = 'other'
    elif change == 'pulse':
        item['pulse'] = 41525
    elif change == 'utc':
        item['utc'] = '2023-10-27T15:26:22Z'
    elif change == 'partial':
        del item['sha256']
    elif change == 'reversed':
        row['raw_dumps'].reverse()
    raw_audit.previous.write_text(_line(row) * (2 if change == 'duplicate' else 1))
    scan = Mock(wraps=audit_raw_dump_times.stream_raw_metadata)
    monkeypatch.setattr(audit_raw_dump_times, 'stream_raw_metadata', scan)
    assert raw_audit.run('resumed') == initial
    assert scan.call_count == 2


@pytest.mark.parametrize('first', ['', '.gz'])
def test_raw_audit_resume_repaired_conflict_restores_candidate(raw_audit, first):
    raw_audit.dump(first)
    other = '' if first else '.gz'
    raw_audit.dump(other, '2023-10-28T00:26:22')
    blocked, none = raw_audit.run('initial')  # the conflict report becomes --previous
    assert blocked['status'] == 'raw_dump_conflict' and none == []
    raw_audit.dump(other)
    detail, candidates = raw_audit.run('resumed')
    assert (detail, candidates) == raw_audit.run('fresh')
    [candidate] = candidates
    assert detail['status'] == 'candidate' and candidate['proposed'] == '2023-10-27T15:26:21Z'
    assert len(candidate['evidence']) == 2
    assert all(len(item['sha256']) == 64 for item in candidate['evidence'])
    repair.check_evidence(candidate)


def test_raw_audit_resume_gzip_replaced_during_digest_rescans(raw_audit, monkeypatch, tmp_path):
    import os

    path = raw_audit.dump('.gz')
    raw_audit.run('initial')
    before = path.stat()
    replacement = raw_audit.dump('.gz', '2023-10-28T00:26:22', filedb=tmp_path / 'alt')
    os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
    original_open, replaced = type(path).open, []

    def open_after_replace(self, mode='r', *args, **kwargs):
        if self == path and 'b' in mode and not replaced:
            os.replace(replacement, path)  # nothing holds the archive open yet
            replaced.append(path.stat())
        return original_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(type(path), 'open', open_after_replace)
    scan = Mock(wraps=audit_raw_dump_times.stream_raw_metadata)
    monkeypatch.setattr(audit_raw_dump_times, 'stream_raw_metadata', scan)
    detail, candidates = raw_audit.run('resumed')
    [after] = replaced
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    if before.st_ino and after.st_ino:  # inode identity is optional on some platforms
        assert not os.path.samestat(before, after)
    assert scan.call_count == 1
    assert (detail, candidates) == raw_audit.run('fresh')
    utc = '2023-10-27T15:26:22Z'
    assert candidates[0]['proposed'] == utc and detail['raw_dumps'][0]['utc'] == utc
    assert '2023-10-27T15:26:21Z' not in json.dumps([detail, candidates])


@pytest.fixture
def initializer(monkeypatch, tmp_path):
    import hashlib
    import sys

    from workflow.operational_history import initialize_acquisition_metadata

    monkeypatch.setitem(sys.modules, 'repair_acquisition_times', repair)
    raw=tmp_path/'raw.json';raw.write_text('{}')
    evidence={'source':'main','shot':46403,'status':'candidate','proposed':'2025-09-03T05:46:01Z','has_dataset_description':False,
              'evidence':[{'kind':'raw_dump','path':str(raw),'sha256':hashlib.sha256(raw.read_bytes()).hexdigest(),
                           'value':'2025-09-03T14:46:01','source_timezone':'Asia/Seoul','pulse':46403,'utc':'2025-09-03T05:46:01Z'}]}
    plan, journal = tmp_path / 'plan.jsonl', tmp_path / 'journal'
    rows = [evidence]

    def run(*flags):
        plan.write_text(''.join(_line(row) for row in rows))
        initialize_acquisition_metadata.main(['--evidence', str(plan), '--shot', '46403',
                                              '--journal', str(journal), *flags])
    return SimpleNamespace(row=evidence, raw=evidence['evidence'][0], rows=rows, run=run, journal=journal)


@pytest.fixture
def reject_initialization(monkeypatch, initializer):
    import h5pyd

    import vaft.database._master_lock as locking
    from vaft.database import metadata

    unexpected = Mock(side_effect=AssertionError('validation must precede initialization'))
    monkeypatch.setattr(repair, 'writer_guard', unexpected)
    monkeypatch.setattr(locking, 'shot_master_lock', unexpected)
    monkeypatch.setattr(h5pyd, 'Folder', unexpected)
    monkeypatch.setattr(metadata, '_journal', unexpected)
    yield initializer
    unexpected.assert_not_called()


@pytest.mark.parametrize('flags', [[], ['--apply']])
@pytest.mark.parametrize('target,field,value', [
    ('row', 'shot', 46403.5), ('row', 'shot', 46404), ('row', 'source', 'other'),
    ('row', 'status', 'conflict'), ('row', 'has_dataset_description', 0),
    ('row', 'has_dataset_description', None), ('row', 'has_dataset_description', True),
    ('row', 'proposed', None), ('row', 'evidence', {}), ('row', 'evidence', [None]),
    ('raw', 'value', None), ('raw', 'value', ''), ('raw', 'value', 42),
    ('raw', 'value', '2025-09-03T14:46:02'), ('raw', 'utc', '2025-09-03T05:46:02Z'),
    ('raw', 'pulse', None), ('raw', 'pulse', 46404), ('raw', 'pulse', 46403.5),
    ('raw', 'shot', 46404), ('raw', 'shot', 46403.5), ('raw', 'sha256', '0' * 64),
    ('raw', 'path', None), ('raw', 'source_timezone', 'Unknown/Zone'),
])
def test_initializer_rejects_invalid_proof_before_lock(reject_initialization, flags, target, field, value):
    getattr(reject_initialization, target)[field] = value
    with pytest.raises(ValueError):
        reject_initialization.run(*flags)


@pytest.mark.parametrize('flags', [[], ['--apply']])
@pytest.mark.parametrize('field', ['value', 'pulse', 'utc', 'sha256', 'path'])
def test_initializer_cannot_borrow_product_proof(reject_initialization, tmp_path, flags, field):
    initializer = reject_initialization
    product = tmp_path / 'product'
    product.write_text('{}')
    initializer.row['evidence'].append(dict(initializer.raw, kind='product', path=str(product)))
    del initializer.raw[field]
    with pytest.raises(ValueError):
        initializer.run(*flags)


def test_initializer_rejects_duplicate_canonical_shot(reject_initialization):
    initializer = reject_initialization
    initializer.rows.append(dict(initializer.row, shot='46403'))
    with pytest.raises(ValueError, match='duplicate'):
        initializer.run('--apply')


def test_initializer_preserves_evidence_io_errors(reject_initialization, tmp_path):
    initializer = reject_initialization
    initializer.raw['path'] = str(tmp_path / 'missing')
    with pytest.raises(FileNotFoundError):
        initializer.run('--apply')


@pytest.mark.parametrize('flags', [[], ['--apply']])
@pytest.mark.parametrize('case', ['row_key', 'nested_pulse', 'ambiguous_row_after_valid'])
def test_duplicate_json_key_in_initializer_evidence_rejected_before_lock(reject_initialization, flags, case):
    initializer = reject_initialization
    if case == 'row_key':
        initializer.rows[:] = [_duplicated(initializer.row, 'status', 'candidate')]
    elif case == 'nested_pulse':
        initializer.rows[:] = [_duplicated(initializer.row, 'pulse', 46403)]
    else:
        initializer.rows.append(_duplicated(dict(initializer.row, shot=46404), 'shot', 46404))
    with pytest.raises(ValueError, match='duplicate JSON key'):
        initializer.run(*flags)


def test_duplicate_json_free_distinct_objects_still_select_candidate(initializer):
    from workflow.operational_history.initialize_acquisition_metadata import (
        _initialization_candidate,
    )

    initializer.row['evidence'].append({'kind': 'product', 'value': None, 'pulse': 46403})
    initializer.rows.append(dict(initializer.row, shot=46404, evidence=[]))
    plan = initializer.journal.with_name('control.jsonl')
    plan.write_text(''.join(_line(row) for row in initializer.rows))
    assert _initialization_candidate(plan, 46403) == initializer.row


@pytest.fixture
def readback(monkeypatch, initializer):
    from contextlib import nullcontext

    import h5pyd

    import vaft.database._master_lock as locking
    from vaft import database

    evidence = initializer.row
    logical = {'dataset_description.pulse_time_begin': evidence['proposed'],
               'dataset_description.data_entry.pulse': np.int64(46403),
               'dataset_description.data_entry.run': '1'}
    stored = {'data_entry&pulse': {(): b'46403'}, 'data_entry&run': {(): np.int32(1)}}
    saved = []
    handle = MagicMock()
    handle.__enter__.return_value = {'dataset_description': stored}
    file = Mock(return_value=handle)

    def folder(path,mode):
        assert path=='/main/46403/' and mode=='r'
        return nullcontext(iter(['dataset_description.h5','master.h5'] if saved else []))
    def save(ods,shot,**kwargs):
        assert set(ods.keys())=={'dataset_description'} and shot==46403
        assert ods['dataset_description.pulse_time_begin']==evidence['proposed']
        assert kwargs['preserve_acquisition_time'] and kwargs['derived_cache']=='none'
        saved.append(True)
    monkeypatch.setattr(h5pyd,'Folder',folder)
    monkeypatch.setattr(h5pyd, 'File', file)
    monkeypatch.setattr(database,'save',save)
    monkeypatch.setattr(database,'open',lambda *a,**kw:nullcontext(logical))
    monkeypatch.setattr(locking,'shot_master_lock',lambda *a,**kw:nullcontext())
    monkeypatch.setattr(repair, 'writer_guard', lambda: None)
    return SimpleNamespace(logical=logical, stored=stored, saved=saved, file=file, handle=handle)


@pytest.mark.parametrize('canonical_strings', [False, True])
@pytest.mark.parametrize('layout', ['flat', 'nested', 'both', 'mixed'])
def test_empty_entry_metadata_initialization_has_no_diagnostic_payload(initializer, readback, canonical_strings, layout):
    if canonical_strings:
        initializer.row['shot'] = '46403'
        initializer.raw.update(shot='46403', pulse='46403')
        initializer.row['evidence'].append({'kind': 'product', 'value': None})
    if layout != 'flat':
        readback.stored['data_entry'] = {'pulse': {(): 46403.0}, 'run': {(): 1}}
    if layout == 'nested':
        del readback.stored['data_entry&pulse'], readback.stored['data_entry&run']
    if layout == 'mixed':
        del readback.stored['data_entry&run'], readback.stored['data_entry']['pulse']
    journal = initializer.journal
    initializer.run()
    assert not readback.saved
    readback.file.assert_not_called()
    initializer.run('--apply')
    assert readback.saved == [True]
    readback.file.assert_called_once_with('hdf5://main/46403/dataset_description.h5', 'r')
    readback.handle.__exit__.assert_called_once()
    assert [json.loads(line)['status'] for line in journal.read_text().splitlines()] == [
        'would_initialize', 'prepared', 'verified']


def _assert_initialization_error(initializer, readback, error):
    with pytest.raises(error) as raised:
        initializer.run('--apply')
    assert readback.saved == [True]
    prepared, failure = map(json.loads, initializer.journal.read_text().splitlines())
    assert (prepared['status'], failure['status']) == ('prepared', 'initialization_error')
    assert prepared['operation_id'] == failure['operation_id']
    assert failure['error'] == f'{type(raised.value).__name__}: {raised.value}'
    if readback.file.called:
        readback.file.assert_called_once()
        readback.handle.__exit__.assert_called_once()


@pytest.mark.parametrize('source', ['logical', 'stored'])
@pytest.mark.parametrize('field,value', [
    ('pulse', 46404), ('pulse', 46403.25), ('pulse', np.array([46403])), ('pulse', None),
    ('run', 2), ('run', 1.5), ('run', True), ('run', np.array(1)), ('run', None),
])
def test_initializer_rejects_bad_identity(initializer, readback, source, field, value):
    if source == 'logical':
        group, key = readback.logical, f'dataset_description.data_entry.{field}'
    else:
        group, key = readback.stored, f'data_entry&{field}'
    if value is None:
        del group[key]
        _assert_initialization_error(initializer, readback, KeyError if source == 'logical' else ValueError)
    else:
        group[key] = value if source == 'logical' else {(): value}
        _assert_initialization_error(initializer, readback, ValueError)


@pytest.mark.parametrize('field,value', [('pulse', 46404), ('run', True)])
def test_initializer_rejects_conflicting_nested_identity(initializer, readback, field, value):
    readback.stored['data_entry'] = {field: {(): value}}
    _assert_initialization_error(initializer, readback, ValueError)


@pytest.mark.parametrize('operation', ['list', 'read'])
def test_initializer_propagates_stored_identity_io_error(initializer, readback, operation):
    entry = MagicMock()
    readback.stored['data_entry'] = entry
    if operation == 'list':
        entry.keys.side_effect = OSError('listing failed')
    else:
        entry.keys.return_value = ['run']
        entry.__getitem__.return_value.__getitem__.side_effect = OSError('read failed')
    _assert_initialization_error(initializer, readback, OSError)


_UTC = '2023-10-27T15:26:21Z'
_BAD_PULSES = [(41524, 41524.5), (1, True), (0, -0.5), (41524, 41525)]


def _candidate(shot):
    return {'source': 'main', 'shot': shot, 'status': 'candidate', 'proposed': _UTC,
            'has_dataset_description': True, 'evidence': [{'path': 'raw', 'value': _UTC}]}


def _prepared(shot, key):
    return {'status': 'prepared', 'operation': 'fill_missing_acquisition_time', 'operation_id': key,
            'source': 'main', 'shot': shot, 'uri': f'hdf5://main/{shot}/dataset_description.h5',
            'path': 'dataset_description.pulse_time_begin', 'proposed': _UTC, 'revision_before': '1',
            'evidence': [{'path': 'unavailable', 'pulse': shot, 'value': _UTC}]}


@pytest.fixture
def audit_row(monkeypatch):
    import pandas as pd
    from vaft.database import filedb, history

    paths = MagicMock()
    monkeypatch.setattr(audit_filedb, 'Path', lambda _: paths)
    db = MagicMock()
    (db.raw.return_value / 'manifest').is_file.return_value = False
    monkeypatch.setattr(filedb, 'FileDB', lambda _: db)

    def run(shot, pulse):
        inventory = pd.DataFrame([{'shot': shot, 'pulse_time_begin': None, 'has_dataset_description': True}])
        monkeypatch.setattr(history, 'read_history_snapshot',
                            lambda _: ({'inventory': inventory}, {'source': 'main'}))
        products = [{'status': 'observed', 'pulse': pulse, 'value': _UTC}, {'status': 'absent'}]
        monkeypatch.setattr(audit_filedb, 'product_metadata', Mock(side_effect=products))
        audit_filedb.main(['--snapshot', 'snapshot', '--output', 'output'])
        stream = (paths / 'date-evidence.jsonl').open.return_value.__enter__.return_value
        return json.loads(stream.write.call_args.args[0])
    return run


@pytest.mark.parametrize('shot,pulse', _BAD_PULSES)
def test_audit_pulse_conflict_has_no_proposal(audit_row, shot, pulse):
    row = audit_row(shot, pulse)
    assert row['status'] == 'conflict' and row['proposed'] is None and row['issues']


@pytest.mark.parametrize('shot', [41524.5, True, -0.5])
def test_invalid_row_shot_rejected_even_without_pulse(audit_row, shot):
    with pytest.raises(ValueError, match='shot'):
        audit_row(shot, None)
    with pytest.raises(ValueError, match='shot'):
        repair.check_evidence(_candidate(shot))


@pytest.mark.parametrize('pulse', [None, '41524', 41524.0])
def test_audit_and_repair_accept_integral_or_absent_pulse(audit_row, monkeypatch, pulse):
    row = audit_row('41524', pulse)
    assert row['shot'] == 41524 and row['status'] == 'candidate' and row['proposed'] == _UTC
    row['evidence'][0]['path'] = 'raw'
    monkeypatch.setattr(repair, 'Path', Mock())
    repair.check_evidence(row)


@pytest.fixture
def batch(monkeypatch):
    from vaft.database import metadata

    rows, events = [_candidate('41524')], []
    plan, journal, raw = Mock(), Mock(), Mock()
    plan.open.side_effect = lambda: StringIO(''.join(_line(r) for r in rows))
    journal.open.side_effect = lambda **kw: StringIO(''.join(_line(e) for e in events))
    monkeypatch.setattr(repair, 'Path', {'plan': plan, 'journal': journal, 'raw': raw}.__getitem__)
    guard, patch, verify = Mock(), Mock(), Mock()
    monkeypatch.setattr(repair, 'writer_guard', guard)
    monkeypatch.setattr(metadata, 'patch_acquisition_time', patch)
    monkeypatch.setattr(metadata, 'verify_acquisition_time_patch', verify)

    def run(*flags):
        repair.main(['--evidence', 'plan', '--journal', 'journal', *flags])
        return json.loads(journal.with_suffix.return_value.write_text.call_args.args[0])
    return SimpleNamespace(rows=rows, events=events, patch=patch, verify=verify, guard=guard, run=run)


@pytest.mark.parametrize('shot,pulse', _BAD_PULSES)
def test_bad_pulse_blocks_entire_batch_and_shared_evidence_check(batch, shot, pulse):
    bad = _candidate(shot)
    bad['evidence'][0]['pulse'] = pulse
    batch.rows[:] = [_candidate(10), bad]
    with pytest.raises(ValueError, match='pulse|mismatch'):
        repair.check_evidence(bad)
    with pytest.raises(ValueError, match='pulse|mismatch'):
        batch.run('--apply')
    batch.patch.assert_not_called()


@pytest.mark.parametrize('shot', [41524, 41524.5, True, -0.5])
def test_duplicate_canonical_or_invalid_shot_precedes_selection(batch, shot):
    batch.rows.append(_candidate(shot))
    with pytest.raises(ValueError, match='shot'):
        batch.run('--apply', '--limit', '1')
    batch.patch.assert_not_called()


def test_product_stat_still_checked_before_patch(batch):
    batch.rows[0]['evidence'][0].update(mtime_ns=42, file_bytes=100)
    with pytest.raises(ValueError, match='product changed'):
        batch.run('--apply')
    batch.patch.assert_not_called()


@pytest.mark.parametrize('mode', ['--apply', '--verify-only'])
@pytest.mark.parametrize('change', [
    {'source': 'other'}, {'operation': 'initialize_acquisition_metadata'},
    {'uri': 'hdf5://other/1/dataset_description.h5'}, {'path': 'dataset_description.comment'},
    {'shot': 2}, {'shot': True}, {'shot': 1.5}, {'operation_id': ' '},
    {'revision_before': None}, {'proposed': ''}, {'proposed': 'invalid'},
    {'evidence': []}, {'evidence': {'pulse': True}}, {'evidence': [{'pulse': 1.5}]},
    {'evidence': [{'pulse': 1}, {'pulse': 2}]}, {'operation_id': 'prior'},
])
def test_invalid_late_prepared_blocks_all_operations(batch, mode, change):
    batch.events.extend([_prepared(10, 'prior'), dict(_prepared(1, 'next'), **change)])
    with pytest.raises(ValueError):
        batch.run(mode)
    batch.patch.assert_not_called()
    batch.verify.assert_not_called()
    batch.guard.assert_not_called()


def test_appended_prepared_revalidated_before_first_flush(batch):
    batch.events.append(_prepared(10, 'prior'))
    def append(*args, **kwargs):
        batch.events.append(dict(_prepared(41524, 'new'), source='other'))
        return {'status': 'written_pending_flush'}
    batch.patch.side_effect = append
    with pytest.raises(ValueError):
        batch.run('--apply')
    batch.patch.assert_called_once()
    batch.verify.assert_not_called()


@pytest.mark.parametrize('mode', ['--apply', '--verify-only'])
def test_limit_keeps_whole_journal_replay_and_deduplicates(batch, mode):
    batch.rows.append(_candidate(42))
    prior = _prepared(10, 'prior')
    batch.events.extend([prior, dict(prior), dict(prior, status='written_pending_flush'),
                         dict(_prepared(42, 'outside'), evidence='raw'),
                         dict(_prepared(43, 'other'), evidence={'pulse': '43'})])
    def append(shot, proposed, **kwargs):
        assert shot == 41524 and kwargs['defer_flush'] and kwargs['defer_revision_check']
        batch.events.append(_prepared(shot, 'new'))
        return {'status': 'written_pending_flush'}
    batch.patch.side_effect = append
    summary = batch.run(mode, '--limit', '1')
    expected = ['prior', 'outside', 'other'] + (['new'] if mode == '--apply' else [])
    assert [c.args[0]['operation_id'] for c in batch.verify.call_args_list] == expected
    assert summary['eligible'] == 1 and summary['verified_operations'] == len(expected)
    assert batch.patch.call_count == int(mode == '--apply')
    assert batch.guard.call_count == len(expected) + batch.patch.call_count


@pytest.mark.parametrize('flags', [[], ['--apply'], ['--verify-only']])
def test_all_modes_still_require_evidence(batch, flags):
    with pytest.raises(SystemExit) as error:
        repair.main(['--journal', 'journal', *flags])
    assert error.value.code == 2
    batch.patch.assert_not_called()
    batch.verify.assert_not_called()


def _candidate_with_pulse(shot):
    row = _candidate(shot)
    row['evidence'][0]['pulse'] = shot
    return row


@pytest.mark.parametrize('flags', [[], ['--apply'], ['--verify-only']])
@pytest.mark.parametrize('case', ['ambiguous_row_after_valid', 'nested_pulse'])
def test_duplicate_json_key_in_plan_blocks_batch(batch, flags, case):
    if case == 'ambiguous_row_after_valid':
        batch.rows.append(_duplicated(_candidate(42), 'status', 'candidate'))
    else:
        batch.rows.append(_duplicated(_candidate_with_pulse(42), 'pulse', 42))
    with pytest.raises(ValueError, match='duplicate JSON key'):
        batch.run(*flags)
    batch.patch.assert_not_called()
    batch.verify.assert_not_called()
    batch.guard.assert_not_called()


@pytest.mark.parametrize('mode', ['--apply', '--verify-only'])
@pytest.mark.parametrize('case', ['ambiguous_event_after_valid', 'nested_pulse'])
def test_duplicate_json_key_in_journal_blocks_all_operations(batch, mode, case):
    batch.events.append(_prepared(10, 'prior'))
    if case == 'ambiguous_event_after_valid':
        batch.events.append(_duplicated(_prepared(1, 'next'), 'status', 'prepared'))
    else:
        batch.events.append(_duplicated(_prepared(1, 'next'), 'pulse', 1))
    with pytest.raises(ValueError, match='duplicate JSON key'):
        batch.run(mode)
    batch.patch.assert_not_called()
    batch.verify.assert_not_called()
    batch.guard.assert_not_called()


def test_duplicate_json_key_appended_to_journal_fails_revalidation(batch):
    batch.events.append(_prepared(10, 'prior'))
    def append(*args, **kwargs):
        batch.events.append(_duplicated(_prepared(41524, 'new'), 'pulse', 41524))
        return {'status': 'written_pending_flush'}
    batch.patch.side_effect = append
    with pytest.raises(ValueError, match='duplicate JSON key'):
        batch.run('--apply')
    batch.patch.assert_called_once()
    batch.verify.assert_not_called()


def test_duplicate_json_controls_keep_distinct_objects_and_identical_events(batch):
    batch.rows[:] = [_candidate_with_pulse(41524), _candidate_with_pulse(42)]
    prior = _prepared(10, 'prior')
    twin = _prepared(11, 'twin')
    twin['evidence'].append(dict(twin['evidence'][0]))
    batch.events.extend([prior, dict(prior), twin])
    summary = batch.run('--verify-only')
    assert [c.args[0]['operation_id'] for c in batch.verify.call_args_list] == ['prior', 'twin']
    assert summary['evidence_rows'] == 2 and summary['verified_operations'] == 2


@pytest.mark.parametrize('text', ['{"a": 1, "a": 1}', '{"a": {"pulse": 1, "pulse": 1}}',
                                  '[{"b": 1, "a": {"c": 1, "c": 2}}]'])
def test_duplicate_json_loader_rejects_repeated_keys(text):
    with pytest.raises(ValueError, match='duplicate'):
        repair._load_json_line(text)


def test_duplicate_json_loader_preserves_normal_and_malformed_decoding():
    text = '{"a": 1, "b": {"a": 1}, "c": [{"a": 1}, {"a": 1}]}'
    assert repair._load_json_line(text) == json.loads(text)
    with pytest.raises(json.JSONDecodeError):
        repair._load_json_line('{"a": ')
