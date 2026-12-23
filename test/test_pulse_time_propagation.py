"""VEST wall-clock -> UTC and acquisition metadata survival through stage writes."""
from contextlib import contextmanager
from datetime import datetime, timezone, timedelta

from omas import ODS
import pytest

from vaft.machine_mapping.dataset_description import (
    PULSE_TIME_BEGIN_PATH as PATH,
    inherit_pulse_time_begin,
    pulse_time_begin_utc,
    vfit_dataset_description,
)


def product(shot=41524, stamp=None):
    ods = ODS()
    ods['dataset_description.data_entry.pulse'] = shot
    if stamp is not None:
        ods[PATH] = stamp
    return ods


def test_confirmed_kst_clock_crosses_utc_date_boundary():
    ods = ODS()
    vfit_dataset_description(ods, shot=1, run=1, pulse_datetime=datetime(2024, 7, 15, 9, 40, 26))
    assert ods[PATH] == '2024-07-15T00:40:26Z'
    assert 'dataset_description.data_entry.pulse_time_begin' not in ods
    assert pulse_time_begin_utc('2026-01-01T00:30:00', source_timezone='Asia/Seoul') == '2025-12-31T15:30:00Z'


def test_explicit_offset_is_an_instant_not_reinterpreted_as_kst():
    value = datetime(2024, 7, 15, 9, 40, 26, tzinfo=timezone.utc)
    assert pulse_time_begin_utc(value, source_timezone='Asia/Seoul') == '2024-07-15T09:40:26Z'
    assert pulse_time_begin_utc(value.astimezone(timezone(timedelta(hours=9)))) == '2024-07-15T09:40:26Z'


@pytest.mark.parametrize('value,zone', [
    ('2024-07-15T09:40:26', None),
    ('2024-07-15', 'Asia/Seoul'),
    ('invalid', 'Asia/Seoul'),
    ('2024-11-03T01:30:00', 'America/New_York'),
    ('2024-03-10T02:30:00', 'America/New_York'),
])
def test_unknown_or_ambiguous_instants_are_never_guessed(value, zone):
    with pytest.raises(ValueError):
        pulse_time_begin_utc(value, source_timezone=zone)


def test_stage_inheritance_preserves_physical_time_and_rejects_conflicts():
    diagnostics = product(stamp='2023-10-28T00:26:21')
    efit = product()
    inherit_pulse_time_begin(efit, diagnostics)
    assert efit[PATH] == '2023-10-27T15:26:21Z'
    assert diagnostics[PATH] == '2023-10-28T00:26:21'
    inherit_pulse_time_begin(efit, product())
    assert efit[PATH] == '2023-10-27T15:26:21Z'
    with pytest.raises(ValueError, match='different shot'):
        inherit_pulse_time_begin(efit, product(shot=39915, stamp='2023-10-28T00:26:21'))
    with pytest.raises(ValueError, match='conflicting'):
        inherit_pulse_time_begin(efit, product(stamp='2023-10-28T00:26:22'))


def test_publication_preserves_stored_time_and_restores_caller_on_error(monkeypatch):
    import vaft.database.ods as module
    monkeypatch.setattr(module, '_remote_pulse_time_begin', lambda *_: '2023-10-28T00:26:21')
    ods = product()
    with pytest.raises(RuntimeError):
        with module._preserved_acquisition_time(ods, 'main', 41524, enabled=True):
            assert ods[PATH] == '2023-10-27T15:26:21Z'
            raise RuntimeError('simulated publisher failure')
    assert PATH not in ods
    legacy = product(stamp='2023-10-28T00:26:21')
    with module._preserved_acquisition_time(legacy, 'main', 41524, enabled=True):
        assert legacy[PATH] == '2023-10-27T15:26:21Z'
    assert legacy[PATH] == '2023-10-28T00:26:21'


@pytest.mark.parametrize('env,occurrence,message', [
    ('server', {'equilibrium': -1}, 'occurrence values must be non-negative'),
    ('server', {'*': 0}, 'occurrence.*keyed by IDS name'),
    ('local', {'equilibrium': -1}, 'occurrence values must be non-negative'),
    ('local', {'*': 0}, 'occurrence.*keyed by IDS name'),
    ('local', {'equilibrium': 0}, 'preserve_acquisition_time applies only to server writes'),
])
def test_save_validates_occurrence_before_clock_policy_and_io(monkeypatch, env, occurrence, message):
    import vaft.database.ods as module

    def unexpected_io(*args, **kwargs):
        pytest.fail('save_ods must validate occurrence and clock policy before I/O')

    for name in ('resolve_source', 'is_connect', 'require_source_exists', '_remote_pulse_time_begin'):
        monkeypatch.setattr(module, name, unexpected_io)
    with pytest.raises(ValueError, match=message):
        module.save_ods(product(), 41524, env=env, occurrence=occurrence, preserve_acquisition_time=True)


def test_pipeline_publication_checks_clock_under_lock_before_conversion(monkeypatch):
    import vaft.database.ods as module
    import vaft.database._master_lock as locking
    held, sent = [], []
    @contextmanager
    def lock(*_):
        held.append(True)
        try: yield
        finally: held.pop()
    def stored(*_):
        assert held
        return '2023-10-28T00:26:21'
    def convert(ods, **kwargs):
        assert held
        sent.append(ods[PATH])
    monkeypatch.setattr(locking, 'shot_master_lock', lock)
    monkeypatch.setattr(module, 'is_connect', lambda: True)
    monkeypatch.setattr(module, 'require_source_exists', lambda *_: None)
    monkeypatch.setattr(module, '_remote_pulse_time_begin', stored)
    monkeypatch.setattr(module, 'save_omas_imas', convert)
    monkeypatch.setattr(module, '_publish_staged_shot', lambda *_: None)
    ods = product()
    module.save_ods(ods, 41524, source='main', preserve_acquisition_time=True, derived_cache='none')
    assert sent == ['2023-10-27T15:26:21Z'] and PATH not in ods and not held
    with pytest.raises(ValueError, match='conflicting'):
        module.save_ods(product(stamp='2023-10-28T01:26:21'), 41524, source='main',
                        preserve_acquisition_time=True, derived_cache='none')
    assert len(sent) == 1  # conflict never reached conversion or upload


@pytest.mark.parametrize('error', [OSError(403, 'denied'), ConnectionError('offline'), OSError(503, 'busy')])
def test_metadata_preflight_failure_never_means_no_existing_timestamp(monkeypatch, error):
    import vaft.database.ods as module
    def fail(*_): raise error
    monkeypatch.setattr(module, '_remote_pulse_time_begin', fail)
    with pytest.raises(type(error)):
        with module._preserved_acquisition_time(product(), 'main', 41524, enabled=True):
            pytest.fail('must not begin publication with inaccessible existing metadata')


def test_replication_round_trip_detects_acquisition_metadata_loss(monkeypatch):
    import vaft.database as database
    from vaft.database.replication import _round_trip, RoundTripValidationError
    sent = product(stamp='2023-10-28T00:26:21')
    sent['equilibrium.ids_properties.homogeneous_time'] = 2
    replica = product()
    replica['equilibrium'] = sent['equilibrium']
    calls = []
    def load(*args, **kwargs):
        calls.append(kwargs)
        return replica
    monkeypatch.setattr(database, 'load', load)
    with pytest.raises(RoundTripValidationError, match='acquisition time'):
        _round_trip(sent, shot=41524, source='main', ids=('equilibrium',), occurrence=0)
    assert calls[0]['paths'] == ['equilibrium', 'dataset_description']
    replica[PATH] = '2023-10-27T15:26:21Z'
    assert _round_trip(sent, shot=41524, source='main', ids=('equilibrium',), occurrence=0)['acquisition_time']['passed']


def test_copied_stage_metadata_normalizes_legacy_clock_without_changing_run():
    from vaft.omas.vest_upstream import _copy_ids
    source = product(stamp='2023-10-28T00:26:21')
    source['dataset_description.data_entry.run'] = 1
    target = ODS()
    _copy_ids(target, source, ('dataset_description',))
    assert target[PATH] == '2023-10-27T15:26:21Z'
    assert source[PATH] == '2023-10-28T00:26:21'


def test_raw_dump_utc_suffix_is_compatible_with_worker_python_310(tmp_path):
    import json
    from vaft.omas.vest_upstream import _archived_pulse_datetime
    path = tmp_path / 'raw.json'
    path.write_text(json.dumps({'pulse_datetime': '2024-07-15T00:40:26Z'}))
    assert _archived_pulse_datetime(path) == datetime(2024, 7, 15, 0, 40, 26, tzinfo=timezone.utc)
