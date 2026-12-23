"""Missing-only scalar repair never materializes or republishes physics IDS."""
from contextlib import contextmanager
from types import SimpleNamespace
import json
import pytest

from vaft.database.metadata import patch_acquisition_time


@pytest.fixture
def server(monkeypatch):
    import h5pyd
    import vaft.database._master_lock as locking
    state = {'leaf': None, 'exists': False, 'revision': 1, 'modes': [], 'held': False, 'pulse': 41524}
    class Node:
        def __getitem__(self, key): return state['pulse'] if self.pulse else state['leaf']
        def __setitem__(self, key, value): state.update(leaf=value, revision=state['revision']+1)
    class Root:
        def keys(self): return ['data_entry&pulse'] + (['pulse_time_begin'] if state['exists'] else [])
        def __getitem__(self, name):
            node = Node();node.pulse = name == 'data_entry&pulse';return node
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
        def flush(self): pass
        def close(self, **kwargs): pass
    def file(uri, mode):
        assert uri == 'hdf5://main/41524/dataset_description.h5' and state['held']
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
    from vaft.database.metadata import verify_acquisition_time_patch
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


def test_empty_entry_metadata_initialization_has_no_diagnostic_payload(monkeypatch,tmp_path):
    import runpy,hashlib
    from pathlib import Path
    from contextlib import nullcontext
    import h5pyd
    from vaft import database
    import vaft.database._master_lock as locking
    directory=Path(__file__).resolve().parents[1]/'workflow/operational_history'
    monkeypatch.syspath_prepend(str(directory))
    import repair_acquisition_times
    monkeypatch.setattr(repair_acquisition_times,'writer_guard',lambda:None)
    raw=tmp_path/'raw.json';raw.write_text('{}')
    evidence={'source':'main','shot':46403,'status':'candidate','proposed':'2025-09-03T05:46:01Z','has_dataset_description':False,
              'evidence':[{'kind':'raw_dump','path':str(raw),'sha256':hashlib.sha256(raw.read_bytes()).hexdigest(),
                           'value':'2025-09-03T14:46:01','source_timezone':'Asia/Seoul','pulse':46403,'utc':'2025-09-03T05:46:01Z'}]}
    plan=tmp_path/'plan.jsonl';plan.write_text(json.dumps(evidence)+'\n');saved=[]
    def folder(path,mode):
        assert path=='/main/46403/' and mode=='r'
        return nullcontext(iter(['dataset_description.h5','master.h5'] if saved else []))
    def save(ods,shot,**kwargs):
        assert set(ods.keys())=={'dataset_description'} and shot==46403
        assert ods['dataset_description.pulse_time_begin']==evidence['proposed']
        assert kwargs['preserve_acquisition_time'] and kwargs['derived_cache']=='none'
        saved.append(True)
    monkeypatch.setattr(h5pyd,'Folder',folder)
    monkeypatch.setattr(database,'save',save)
    monkeypatch.setattr(database,'open',lambda *a,**kw:nullcontext({'dataset_description.pulse_time_begin':evidence['proposed']}))
    monkeypatch.setattr(locking,'shot_master_lock',lambda *a,**kw:nullcontext())
    main=runpy.run_path(str(directory/'initialize_acquisition_metadata.py'))['main']
    journal=tmp_path/'journal'
    main(['--evidence',str(plan),'--shot','46403','--journal',str(journal)])
    assert not saved
    main(['--evidence',str(plan),'--shot','46403','--journal',str(journal),'--apply'])
    assert saved==[True]
    assert [json.loads(l)['status'] for l in journal.read_text().splitlines()]==['would_initialize','prepared','verified']
