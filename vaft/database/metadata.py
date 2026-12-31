"""Audited, scalar-only maintenance of existing HSDS acquisition metadata."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
import time
from pathlib import Path
import uuid

__all__ = ['patch_acquisition_time', 'verify_acquisition_time_patch']


def _journal(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(record, default=str, sort_keys=True) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


@contextmanager
def _domain(uri, mode):
    # h5pyd's writable context manager flushes on close. Flushing explicitly
    # and on close doubled the barrier cost. Batch callers may defer the
    # barrier, journal pending durability, then flush every domain at verification.
    import h5pyd
    handle = h5pyd.File(uri, mode)
    try:
        yield handle
    finally:
        handle.close(flush=False)


def _acquisition_shot(value, *, name='shot'):
    import numpy as np

    from vaft.machine_mapping.utils import _shot_number

    # NumPy booleans and some non-scalar arrays also support int().
    if not np.isscalar(value) or (isinstance(value, np.generic) and value.dtype.kind not in 'iufSU'):
        raise ValueError(f'{name} must be a non-negative integral scalar')
    number = _shot_number(value, name=name, context='acquisition metadata patch')
    # The shared validator compares via float, which can round higher-precision fractions.
    if not isinstance(value, (str, bytes)) and value != number:
        raise ValueError(f'{name} must be a non-negative integral scalar')
    return number


def _checked_description(handle, shot):
    """Check every explicit pulse on this open domain, allowing absent identities."""
    root = handle['dataset_description']
    names = set(root.keys())

    def check(node):
        if _acquisition_shot(node[()], name='stored pulse identity') != shot:
            raise ValueError('stored pulse identity differs from requested shot')

    # AL5 flattens paths with '&'. Both representations can coexist.
    if 'data_entry&pulse' in names:
        check(root['data_entry&pulse'])
    if 'data_entry' in names:
        entry = root['data_entry']
        if 'pulse' in entry:
            check(entry['pulse'])
    return root, names


def patch_acquisition_time(shot, value, *, source='main', source_timezone=None,
                           evidence, journal=None, dry_run=True, defer_revision_check=False,
                           settle_timeout=90.0, defer_flush=False):
    """Fill one missing UTC timestamp without serializing any other IDS payload.

    Existing nonempty metadata is never overwritten. An equivalent instant is
    unchanged; a conflicting or invalid existing value raises. The caller must
    supply acquisition evidence and, for writes, a durable write-ahead journal.
    Only an already existing ``dataset_description`` domain is supported (VEST
    DD 3.41/4.0). Authentication, transport and readback failures propagate.
    Use on the HSDS host so the existing per-shot writer lock is shared.
    Bulk callers may defer eventual revision settlement, but must subsequently
    call verify_acquisition_time_patch before claiming durability/cache freshness.
    defer_flush additionally defers the durability barrier for batch use; its
    pending journal records must be flushed and verified before completion.
    ``dry_run=True`` is read-only. This is not a general lazy ODS save operation.
    """
    import h5pyd
    from .sources import resolve
    from ._master_lock import shot_master_lock
    from vaft.machine_mapping.dataset_description import pulse_time_begin_utc
    from vaft.machine_mapping.machine_history import pulse_datetime_timezone

    if settle_timeout <= 0:
        raise ValueError('settle_timeout must be positive')
    if defer_flush and not defer_revision_check:
        raise ValueError('deferred flush requires deferred revision verification')
    source = resolve(source, writable=True)
    shot = _acquisition_shot(shot)
    if not evidence or not isinstance(evidence, (str, dict, list)):
        raise ValueError('explicit acquisition evidence is required')
    if not dry_run and journal is None:
        raise ValueError('a durable journal is required before HSDS mutation')
    zone = source_timezone or pulse_datetime_timezone()
    expected = pulse_time_begin_utc(value, source_timezone=zone)
    if expected is None:
        raise ValueError('a nonmissing acquisition instant is required')
    uri = f'hdf5://{source}/{shot}/dataset_description.h5'
    record = dict(operation='fill_missing_acquisition_time', operation_id=uuid.uuid4().hex,
                  source=source, shot=shot, uri=uri, path='dataset_description.pulse_time_begin',
                  proposed=expected, source_timezone=zone, evidence=evidence,
                  recorded_utc=datetime.now(timezone.utc).isoformat())
    with shot_master_lock(source, shot):
        with _domain(uri, 'r' if dry_run else 'r+') as handle:
            root, names = _checked_description(handle, shot)
            exists = 'pulse_time_begin' in names
            before = root['pulse_time_begin'][()] if exists else None
            before = before.decode('utf-8') if isinstance(before, bytes) else before
            record.update(before=before, leaf_existed=exists, revision_before=str(handle.modified))
            if before not in (None, ''):
                actual = pulse_time_begin_utc(before, source_timezone=zone)
                if actual != expected:
                    raise ValueError(f'shot {shot}: conflicting existing acquisition instant')
                record['status'] = 'unchanged'
            elif dry_run:
                record['status'] = 'would_fill'
            else:
                dtype = getattr(root['pulse_time_begin'], 'dtype', None) if exists else None
                if dtype is not None and dtype.kind == 'S' and dtype.itemsize < len(expected.encode('utf-8')):
                    raise ValueError('existing fixed-width timestamp cannot hold the UTC string safely')
                record['status'] = 'prepared'
                _journal(journal, record)
                try:
                    if exists:
                        root['pulse_time_begin'][()] = expected
                    else:
                        root.create_dataset('pulse_time_begin', data=expected, dtype=h5pyd.string_dtype('utf-8'))
                    if not defer_flush:
                        handle.flush()
                    record['flush_confirmed'] = not defer_flush
                    record['revision_after'] = str(handle.modified)
                except Exception as error:
                    _journal(journal, dict(record, status='write_error', error=f'{type(error).__name__}: {error}'))
                    raise
                record['status'] = 'written'
        if not dry_run and record['status'] == 'written':
            return verify_acquisition_time_patch(record, journal=journal,
                                                 settle_timeout=settle_timeout,
                                                 require_revision=not defer_revision_check, flush=False)
    if journal is not None:
        _journal(journal, record)
    return record


def verify_acquisition_time_patch(record, *, journal, settle_timeout=90.0,
                                  require_revision=True, flush=True):
    """Read back an audited scalar write and wait for HSDS revision statistics.

    HSDS can expose the new leaf before domain statistics catch up. A deferred
    bulk write is ``written_pending_revision``, never a verified cache refresh.
    Re-run this read-only check on its original journal record after the batch.
    No HSDS mutation occurs here. Failures remain in the durable journal.
    """
    import h5pyd
    from .sources import resolve
    from ._master_lock import shot_master_lock
    if settle_timeout <= 0:
        raise ValueError('settle_timeout must be positive')
    record = dict(record)
    source = resolve(record['source'])
    shot = _acquisition_shot(record['shot'])
    uri = f'hdf5://{source}/{shot}/dataset_description.h5'
    deadline = time.monotonic() + settle_timeout
    tries = 0
    try:
        with shot_master_lock(source, shot):
            if flush:
                with _domain(uri, 'r+') as domain:
                    _checked_description(domain, shot)
                    domain.flush()
                record['flush_confirmed'] = True
            while True:
                tries += 1
                with h5pyd.File(uri, 'r') as check:
                    root, _ = _checked_description(check, shot)
                    actual = root['pulse_time_begin'][()]
                    actual = actual.decode('utf-8') if isinstance(actual, bytes) else actual
                    if actual != record['proposed']:
                        raise RuntimeError('acquisition metadata readback differs from proposed UTC value')
                    record['revision_after'] = str(check.modified)
                changed = record['revision_after'] != record['revision_before']
                if changed or not require_revision:
                    record.update(status=('written_pending_flush' if not record.get('flush_confirmed') else
                                          'verified' if changed else 'written_pending_revision'),
                                  revision_observed_changed=changed, verification_attempts=tries)
                    _journal(journal, record)
                    return record
                if time.monotonic() >= deadline:
                    raise RuntimeError('HSDS revision unchanged after metadata write; derived-cache freshness unverified')
                time.sleep(min(2., max(0., deadline-time.monotonic())))
    except Exception as error:
        _journal(journal, dict(record, status='verification_error', verification_attempts=tries,
                              error=f'{type(error).__name__}: {error}'))
        raise
