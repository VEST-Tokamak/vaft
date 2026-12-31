"""HSDS-inventoried operational history; no raw-database or waveform discovery.

A namespace entry is evidence of an HSDS entry, not of a recorded experiment.
All reductions retain the inventory population and keep one source at a time.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from vaft._history_time import is_undated_time

from .sources import resolve

__all__ = [
    'DEFAULT_IDS', 'shot_inventory', 'inventory_join', 'summary_coverage',
    'history_records', 'history_gaps', 'write_history_snapshot', 'read_history_snapshot',
    'collect_history', 'select_history_states', 'acquisition_calendar',
    'backfill_candidates', 'build_history_tables', 'analyze_history_tables', 'acquisition_time_audit',
]

DEFAULT_IDS = ("dataset_description", "magnetics", "tf", "spectrometer_uv", "barometry", "equilibrium", "core_profiles")


def _fatal(exc):
    """Transport/auth failures must never become empty inventories or missing IDS."""
    from ._summary import _is_connection_error
    from .utils import _is_connection_failure
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if _is_connection_error(exc) or _is_connection_failure(exc):
            return True
        if isinstance(exc, OSError) and exc.args and exc.args[0] in (401, 403, 429, 500, 502, 503, 504):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def _date(value):
    if value is None or isinstance(value, (bool, int, float, np.number)) or is_undated_time(value):
        return pd.NaT
    try:
        from vaft.machine_mapping.machine_history import pulse_datetime_timezone
        stamp = pd.Timestamp(value)
        return (stamp.tz_localize(pulse_datetime_timezone()) if stamp.tzinfo is None else stamp).tz_convert("UTC")
    except (ValueError, TypeError, OverflowError):
        return pd.NaT


_DD_UTC_TEXT = re.compile(r'[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z')


def acquisition_time_audit(inventory):
    """Preserve HSDS timestamp text and audit UTC conformance with VEST clock evidence.

    Legacy naive timestamps are interpreted using the maintainer-confirmed raw
    clock in vest.yaml. The derived UTC column never rewrites HSDS or the raw
    column. A resolvable timestamp is not necessarily DD-format compliant.
    """
    from vaft.machine_mapping.dataset_description import pulse_time_begin_utc
    from vaft.machine_mapping.machine_history import pulse_datetime_timezone
    _inventory_identity(inventory)
    zone = pulse_datetime_timezone()
    result = inventory.copy()
    instants, statuses, conformant = [], [], []
    for raw in result.pulse_time_begin:
        if raw is None or pd.isna(raw) or raw == '':
            instant, status, valid = None, 'missing', pd.NA
        else:
            try:
                instant = pulse_time_begin_utc(raw, source_timezone=zone)
                stamp = pd.Timestamp(raw)
                status = 'legacy_wall_clock' if stamp.tzinfo is None else 'explicit_offset'
                valid = (isinstance(raw, str) and _DD_UTC_TEXT.fullmatch(raw) is not None
                         and stamp.utcoffset().total_seconds() == 0)
            except (ValueError, TypeError, OverflowError):
                instant, status, valid = None, 'invalid', False
        instants.append(instant)
        statuses.append(status)
        conformant.append(valid)
    result['pulse_time_begin_utc'] = instants
    result['acquisition_clock_status'] = statuses
    result['pulse_time_dd_conformant'] = pd.Series(conformant, index=result.index, dtype='boolean')
    result.attrs.update(naive_datetime_timezone=zone,
                        timezone_semantics=f'legacy naive acquisition timestamps use confirmed {zone}; raw text retained',
                        acquisition_clock_evidence='vest.yaml: machine_history.daq.pulse_timestamp; maintainer confirmation #2354')
    return result


def _single_source(frame, *, expected=None):
    if "source" not in frame:
        raise ValueError("history tables require an explicit source column")
    sources = frame.source.dropna().unique()
    for identity in ('lineage', 'efit_lineage'):
        if identity in frame and frame[identity].dropna().nunique() > 1:
            raise ValueError(f'history tables must keep {identity} populations separate')
    if frame.source.isna().any() or len(sources) > 1 or (expected is not None and len(sources) and sources[0] != expected):
        raise ValueError("history tables must contain one matching, non-null source; no implicit lineage union")
    return sources[0] if len(sources) else expected


def _inventory_identity(frame):
    source = _single_source(frame)
    if frame.duplicated(["source", "shot"]).any():
        raise ValueError("inventory must have one row per (source, shot)")
    return source


def _acquisition_timestamp(source, shot):
    """Read the stored DD scalar directly, without building an IDS-wide lazy map."""
    import h5pyd
    with h5pyd.File(f'hdf5://{source}/{shot}/dataset_description.h5', 'r') as domain:
        root = domain['dataset_description']
        if 'pulse_time_begin' not in root:
            return None
        value = root['pulse_time_begin'][()]
        return value.decode('utf-8') if isinstance(value, bytes) else value


def shot_inventory(source="main", *, shots=None, ids=DEFAULT_IDS, previous=None,
                   refresh="full", progress=None):
    """Discover every numeric entry, then read only its acquisition metadata.

    ``shots`` restricts the discovered population (never synthesizes integer gaps).
    ``previous`` + ``refresh='incremental'`` reuses successful rows and retries
    incomplete ones. It does not detect changes to previously successful products.
    ``progress(frame)`` may checkpoint completed rows. Fatal source errors raise;
    completed rows can be recovered from that checkpoint, never called complete.
    """
    import h5pyd
    from .utils import shot_entries
    if refresh not in ("full", "incremental", "resume"):
        raise ValueError("refresh must be full, incremental or resume")
    source = resolve(source)
    requested = set(map(int, shots)) if shots is not None else None
    entries = shot_entries(source)  # strict, paginated h5pyd iteration; includes empty folders
    names = {}
    for entry in entries:
        if entry.isascii() and entry.isdecimal():
            number = int(entry)
            if requested is None or number in requested:
                names.setdefault(number, []).append(entry)
    old = {}
    if previous is not None:
        _single_source(previous, expected=source)
        _inventory_identity(previous)
        old = {int(r['shot']): r for r in previous.to_dict('records')}
    rows = []
    ids = tuple(dict.fromkeys(ids))
    for shot, aliases in sorted(names.items()):
        cached = old.get(shot)
        if refresh in ('incremental', 'resume') and cached and (refresh == 'resume' or cached.get('inventory_status') == 'complete') and sorted(json.loads(cached['entries'])) == sorted(aliases):
            cached = dict(cached)
            available = json.loads(cached['ids'])
            for name in ids:
                cached.setdefault(f'has_{name}', name in available if cached.get('inventory_status') not in ('failed', 'missing_entry', 'ambiguous_entry') else None)
            rows.append(cached)
        else:
            row = dict(shot=shot, source=source, lineage=source, entries=json.dumps(sorted(aliases)),
                       inventory_status='incomplete', acquisition_status='missing', pulse_time_begin=None,
                       reason='', ids=json.dumps([]), shot_audit='zero' if shot == 0 else '',
                       **{f'has_{name}': None for name in ids})
            try:
                # Never read an integer-normalized path in place of a noncanonical entry.
                if str(shot) not in aliases or len(aliases) != 1:
                    row.update(inventory_status='ambiguous_entry', reason='noncanonical or duplicate numeric entry names')
                else:
                    with h5pyd.Folder(f'/{source}/{aliases[0]}/', mode='r') as folder:
                        domains = list(folder)
                    available = sorted(n[:-3] for n in domains if n.endswith('.h5') and n != 'master.h5' and not n.endswith('.h5image.h5'))
                    row.update(ids=json.dumps(available), **{f'has_{name}': name in available for name in ids})
                    if not available:
                        row['inventory_status'] = 'empty'
                    elif 'dataset_description' not in available:
                        row['acquisition_status'] = 'missing_dataset_description'
                    else:
                        value = _acquisition_timestamp(source, shot)
                        stamp = _date(value)
                        row['pulse_time_begin'] = value if isinstance(value, str) else None
                        if value is not None and not isinstance(value, str):
                            row['reason'] = f'acquisition metadata is not text: {type(value).__name__}'
                        row['acquisition_status'] = 'missing' if value is None else ('invalid' if pd.isna(stamp) else 'valid')
                        if row['acquisition_status'] == 'valid':
                            row['inventory_status'] = 'complete'
            except Exception as exc:
                if _fatal(exc):
                    raise
                row.update(inventory_status='missing_entry' if isinstance(exc, OSError) and exc.args and exc.args[0] in (404, 410) else 'failed', reason=f'{type(exc).__name__}: {exc}')
            rows.append(row)
        if progress is not None and len(rows) % 100 == 0:
            progress(pd.DataFrame(rows))
    columns = ['shot', 'source', 'lineage', 'entries', 'inventory_status', 'acquisition_status',
               'pulse_time_begin', 'reason', 'ids', 'shot_audit', *(f'has_{i}' for i in ids)]
    result = pd.DataFrame(rows, columns=columns)
    if progress is not None:
        progress(result)
    result.attrs.update(shot_number_range=[min(names), max(names)] if names else None, naive_datetime_timezone='Asia/Seoul', timezone_semantics='legacy naive acquisition timestamps use confirmed Asia/Seoul; raw text retained', source=source, grain='shot', discovery='numeric HSDS entries; not all experiments',
                        refresh=refresh, refresh_limitation='incremental does not detect changes to existing successful products',
                        excluded_entries=[e for e in entries if not (e.isascii() and e.isdecimal())],
                        absent_requested_shots=sorted((requested or set()) - set(names)))
    return acquisition_time_audit(result)


def inventory_join(inventory, table):
    """Left join a unique shot table, refusing source/lineage or date conflicts."""
    source = _inventory_identity(inventory)
    _single_source(table, expected=source)
    keys = ['source', 'shot']
    if table.duplicated(keys).any():
        raise ValueError('reduce slice/state tables explicitly before joining to inventory')
    right = table.copy()
    for column in ('lineage', 'efit_lineage', 'product_hash', 'pulse_time_begin'):
        if column in right and column in inventory:
            shared = inventory[keys + [column]].merge(right[keys + [column]], on=keys, suffixes=('_left', '_right'))
            a, b = shared[f'{column}_left'], shared[f'{column}_right']
            if column == 'pulse_time_begin':
                def timestamp(value):
                    if pd.isna(value):
                        return None
                    try:
                        stamp = _date(value)
                        return value if pd.isna(stamp) else stamp
                    except (ValueError, TypeError):
                        return value
                a, b = a.map(timestamp), b.map(timestamp)
            if (a.notna() & b.notna() & a.ne(b)).any():
                raise ValueError(f'{column} mismatch between inventory and summary')
            right = right.drop(columns=column)
    extra = right.merge(inventory[keys], on=keys, how='left', indicator=True)
    result = inventory.merge(right, on=keys, how='left', validate='one_to_one', suffixes=('', '_summary'))
    result.attrs.update(inventory.attrs)
    result.attrs['uninventoried_summary_shots'] = extra.loc[extra._merge.eq('left_only'), 'shot'].tolist()
    return result


def summary_coverage(df, *, flags, by='shot', bin_width=500, inventory=None, applicable=None):
    """Count presence and qualified validity against inventoried HSDS shots.

    Slice flags reduce with explicit ``any``; all-null groups stay unknown.
    ``applicable`` maps a validity flag to an evidence-backed nullable boolean
    eligibility column. Without it, eligibility is unknown, not implicitly true.
    """
    explicit_inventory = inventory is not None
    if inventory is None:
        if df.attrs.get('grain') not in (None, 'shot') or df.duplicated(['source', 'shot']).any():
            raise ValueError('slice tables require an explicit shot inventory')
        inventory = df[['source', 'shot', *(['pulse_time_begin'] if 'pulse_time_begin' in df else [])]].copy()
    source = _inventory_identity(inventory)
    _single_source(df, expected=source)
    flags = list(flags)
    applicable = applicable or {}
    selected = list(dict.fromkeys([*flags, *applicable.values()]))
    for col in selected:
        if col not in df:
            raise ValueError(f'missing coverage column {col}')
        if not df[col].dropna().isin([True, False]).all():
            raise TypeError(f'coverage flag {col} must be nullable boolean')
    def any_known(values):
        return True if values.fillna(False).any() else (pd.NA if values.isna().any() else False)
    reduced = (df.groupby(['source', 'shot'], as_index=False)[selected].agg(any_known)
               if selected else df[['source', 'shot']].drop_duplicates())
    base = inventory.drop(columns=[c for c in selected if c in inventory]).merge(reduced, on=['source', 'shot'], how='left', validate='one_to_one')
    undated = 0
    if by == 'shot':
        if isinstance(bin_width, bool) or not isinstance(bin_width, int) or bin_width <= 0:
            raise ValueError('shot bin_width must be a positive integer')
        base['bin_start'] = (base.shot // bin_width) * bin_width
        base['bin_end'] = base.bin_start + bin_width - 1
    elif by == 'date':
        dates = base.pulse_time_begin.map(_date)
        undated = int(dates.isna().sum())
        base = base.loc[dates.notna()].copy()
        freq = {'month': 'M', 'year': 'Y', 'day': 'D'}.get(bin_width, bin_width)
        periods = pd.to_datetime(dates.loc[dates.notna()], utc=True).dt.tz_localize(None).dt.to_period(freq)
        base['bin_start'], base['bin_end'] = periods.dt.start_time, periods.dt.end_time
    elif by == 'era':
        from vaft.machine_mapping.machine_history import machine_era_for_shot
        base['bin_start'] = base.shot.map(lambda s: machine_era_for_shot(int(s)).name)
        base['bin_end'] = base.bin_start
    else:
        raise ValueError("by must be 'shot', 'date', or 'era'")
    rows = []
    for (start, end), group in base.groupby(['bin_start', 'bin_end'], sort=True):
        row = dict(source=source, bin_start=start, bin_end=end, rows=len(group))
        for flag in flags:
            values = group[flag].astype('boolean')
            count = int(values.fillna(False).sum())
            eligibility = group[applicable[flag]].astype('boolean') if flag in applicable else pd.Series(pd.NA, index=group.index, dtype='boolean')
            eligible = eligibility.fillna(False)
            denominator = int(eligible.sum())
            valid = int((values.fillna(False) & eligible).sum())
            row.update({f'{flag}_count': count, f'{flag}_fraction': count / len(group),
                        f'{flag}_unknown': int(values.isna().sum()), f'{flag}_applicable': denominator,
                        f'{flag}_eligibility_unknown': int(eligibility.isna().sum()),
                        f'{flag}_valid_count': valid, f'{flag}_valid_fraction': valid / denominator if denominator else np.nan})
        rows.append(row)
    output_columns = ['source', 'bin_start', 'bin_end', 'rows']
    for flag in flags:
        output_columns.extend(f'{flag}_{suffix}' for suffix in ('count', 'fraction', 'unknown', 'applicable', 'eligibility_unknown', 'valid_count', 'valid_fraction'))
    result = pd.DataFrame(rows, columns=output_columns)
    for column in output_columns[3:]:
        result[column] = pd.to_numeric(result[column])
    result.attrs.update(undated=undated, reduction='any known true per (source, shot); all null stays unknown',
                        grain='bin', denominator='inventoried HSDS shots' if explicit_inventory else 'provided unique shot population; total HSDS inventory not established', inventoried_shots=len(inventory), by=by,
                        valid_denominator='known applicable inventoried HSDS shots')
    return result


def history_records(df, *, quantity, qualified, order='shot'):
    """Descriptive running maxima of an explicitly qualified available population."""
    _single_source(df)
    if df.duplicated(['source', 'shot']).any():
        raise ValueError('historical records require an explicitly reduced shot table')
    if not df[qualified].dropna().isin([True, False]).all():
        raise TypeError('record qualification must be nullable boolean')
    work = df.loc[df[qualified].fillna(False).astype(bool) & np.isfinite(pd.to_numeric(df[quantity], errors='coerce'))].copy()
    if order == 'date':
        work['_order'] = work.pulse_time_begin.map(_date)
        undated = int(work._order.isna().sum())
        work = work.loc[work._order.notna()].sort_values(['_order', 'shot'], kind='stable').drop(columns='_order')
    elif order == 'shot':
        undated = 0
        work = work.sort_values('shot', kind='stable')
    else:
        raise ValueError("order must be 'shot' or 'date'")
    prior = work[quantity].cummax().shift()
    result = work.loc[prior.isna() | work[quantity].gt(prior)].copy()
    result.attrs.update(population='available explicitly qualified HSDS population; not an absolute device record', undated=undated)
    return result


def history_gaps(inventory, *, flag=None):
    """Group unrepresented numeric intervals, or missing/unknown inventoried flags.

    No HSDS absence is evidence that an experiment occurred or raw data exists.
    """
    source = _inventory_identity(inventory)
    rows = []
    ordered = inventory.sort_values('shot')
    if flag is None:
        shots = ordered.shot.to_numpy()
        for a, b in zip(shots[:-1], shots[1:]):
            if b > a + 1:
                rows.append(dict(source=source, first_shot=int(a + 1), last_shot=int(b - 1), count=int(b-a-1), reason='unrepresented shot-number interval', recoverability='unknown'))
    else:
        if not ordered[flag].dropna().isin([True, False]).all():
            raise TypeError('gap flag must be nullable boolean')
        missing = ordered.loc[~ordered[flag].fillna(False).astype(bool)].copy()
        missing['_status'] = np.where(missing[flag].isna(), 'unknown', 'false')
        groups = (missing.shot.diff().ne(1) | missing._status.ne(missing._status.shift())).cumsum()
        for _, group in missing.groupby(groups):
            rows.append(dict(source=source, first_shot=int(group.shot.iloc[0]), last_shot=int(group.shot.iloc[-1]), count=len(group), reason=f'{flag}: {group._status.iloc[0]}', recoverability='unknown'))
    return pd.DataFrame(rows, columns=['source', 'first_shot', 'last_shot', 'count', 'reason', 'recoverability'])


def _code_identity():
    """Fingerprint installed Python sources, including uncommitted implementation."""
    import vaft
    root = Path(vaft.__file__).resolve().parent
    files = sorted(root.rglob('*.py'))
    hasher = hashlib.sha256()
    for file in files:
        hasher.update(str(file.relative_to(root)).encode())
        hasher.update(hashlib.sha256(file.read_bytes()).digest())
    return {'sha256': hasher.hexdigest(), 'python_files': len(files)}


def write_history_snapshot(tables, path, *, source, filters=None, metadata=None):
    """Write immutable version directories with CSV tables and a checksum manifest."""
    from . import export_summary
    from ._summary_provenance import code_revision
    import tempfile
    from vaft.machine_mapping.utils import package_data_path
    source = resolve(source)
    destination = Path(path)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError('snapshot directory must be empty; use a new version directory')
    destination.parent.mkdir(parents=True, exist_ok=True)
    manifest = dict(schema='vaft.operational_history', version=1, source=source, null_token='__VAFT_HISTORY_NULL__',
                    generated_utc=datetime.now(timezone.utc).isoformat(), code=code_revision(), code_tree=_code_identity(),
                    yaml_sha256=hashlib.sha256(Path(package_data_path('vest.yaml')).read_bytes()).hexdigest(),
                    filters=filters or {}, metadata=metadata or {}, files={})
    with tempfile.TemporaryDirectory(prefix=f'.{destination.name}-', dir=destination.parent) as tmp:
        staging = Path(tmp) / 'snapshot'
        staging.mkdir()
        for name, table in tables.items():
            if not name.isidentifier():
                raise ValueError('table names must be identifiers')
            if 'source' in table:
                _single_source(table, expected=source)
            table = table.copy()
            for column in table:
                if column.startswith(('has_', 'valid_', 'applicable_', 'qualified_', 'extracted_')) or column == 'peak_qualified':
                    if pd.api.types.is_bool_dtype(table[column]) or (table[column].dtype == object and table[column].dropna().map(lambda v: isinstance(v, (bool, np.bool_))).all()):
                        table[column] = table[column].astype('boolean')
            target = staging / f'{name}.csv'
            token = manifest['null_token']
            if any(table[c].astype(object).map(lambda v: isinstance(v, str) and v == token).any() for c in table):
                raise ValueError('table contains the reserved snapshot null token')
            serialized = table.astype(object).where(table.notna(), token)
            export_summary(serialized, target)
            attrs = {k: v for k, v in table.attrs.items() if k != 'provenance'}
            manifest['files'][name] = dict(file=target.name, rows=len(table), columns=list(table.columns),
                                           dtypes={c: str(d) for c, d in table.dtypes.items()}, attrs=attrs,
                                           sha256=hashlib.sha256(target.read_bytes()).hexdigest())
        # Manifest is the completion marker. A failed export has no usable snapshot.
        (staging / 'manifest.json').write_text(json.dumps(manifest, indent=2, default=str) + '\n')
        if destination.exists():
            destination.rmdir()  # only an empty destination passed the preflight
        staging.replace(destination)
    return manifest


def read_history_snapshot(path):
    """Verify every checksum and return ``(tables, manifest)`` without network I/O."""
    root = Path(path)
    manifest = json.loads((root / 'manifest.json').read_text())
    if manifest.get('schema') != 'vaft.operational_history' or manifest.get('version') != 1:
        raise ValueError('unsupported history snapshot schema')
    tables = {}
    for name, entry in manifest['files'].items():
        target = root / entry['file']
        if target.resolve().parent != root.resolve():
            raise ValueError('snapshot path escapes its directory')
        if hashlib.sha256(target.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError(f'snapshot checksum mismatch: {name}')
        dtypes = {c: d for c, d in entry.get('dtypes', {}).items() if d in ('bool', 'boolean', 'Int64', 'int64', 'float64', 'string')}
        options = {'keep_default_na': False, 'na_values': [manifest['null_token']]} if 'null_token' in manifest else {}
        tables[name] = pd.read_csv(target, dtype=dtypes, **options)
        if len(tables[name]) != entry['rows'] or list(tables[name].columns) != entry['columns']:
            raise ValueError(f'snapshot shape mismatch: {name}')
        tables[name].attrs.update(entry.get('attrs', {}))
        if 'source' in tables[name]:
            _single_source(tables[name], expected=manifest['source'])
    return tables, manifest


def collect_history(inventory, *, presets=('shot_overview', 'equilibrium_global', 'core_profiles'), previous=None, refresh='full', progress=None):
    """Extract canonical presets per inventoried shot, preserving skips and records.

    The returned availability table has separate extraction and validity flags.
    A missing IDS is not evidence of raw-data loss or of inapplicability.
    """
    from . import summary, get_summary_preset
    source = _inventory_identity(inventory)
    if source is None:
        source = inventory.attrs.get('source', 'main')
    if refresh not in ('full', 'incremental'):
        raise ValueError('refresh must be full or incremental')
    previous = previous or {}
    from vaft.machine_mapping.utils import package_data_path
    code_hash = _code_identity()['sha256']
    yaml_hash = hashlib.sha256(Path(package_data_path('vest.yaml')).read_bytes()).hexdigest()
    for table in previous.values():
        if 'source' in table:
            _single_source(table, expected=source)
    frames, skipped, provenance = {p: [] for p in presets}, [], []
    for shot in inventory.shot:
        for preset in presets:
            cached = previous.get(preset)
            old_records = previous.get('provenance')
            old_status = old_records.loc[old_records.shot.eq(shot) & old_records.preset.eq(preset)] if old_records is not None else None
            contract = get_summary_preset(preset).contract
            compatible = (cached is not None and cached.attrs.get('extraction_code_sha256') == code_hash
                          and cached.attrs.get('yaml_sha256') == yaml_hash
                          and (contract is None or cached.attrs.get('version') == contract.version))
            retry = not compatible or (old_status is not None and old_status.status.isin(['failed', 'unrecorded']).any())
            if refresh == 'incremental' and cached is not None and cached.shot.eq(shot).any() and not retry:
                frames[preset].append(cached.loc[cached.shot.eq(shot)].copy())
                if old_status is not None:
                    provenance.append(old_status.copy())
                continue
            flag = {'equilibrium_global': 'has_equilibrium', 'core_profiles': 'has_core_profiles'}.get(preset)
            item = inventory.loc[inventory.shot.eq(shot)].iloc[0]
            if flag and pd.notna(item.get(flag)) and not bool(item.get(flag)):
                skipped.append(dict(source=source, shot=int(shot), preset=preset, reason='required IDS absent; raw availability unknown', status='missing_ids'))
                continue
            table = summary(shots=[int(shot)], source=source, preset=preset, provenance=True)
            table['source'], table['lineage'] = source, source
            record = table.attrs.get('provenance')
            if record is not None:
                status = record.table.copy()
                status['source'], status['lineage'], status['preset'] = source, source, preset
                status['code_commit'] = record.code.get('commit')
                status['code_dirty'] = record.code.get('dirty')
                status['extraction_code_sha256'] = code_hash
                status['yaml_sha256'] = yaml_hash
                provenance.append(status)
            for failure in table.attrs.get('skipped', []):
                skipped.append(dict(failure, source=source, preset=preset, status='extraction_failed'))
            if table.empty and not table.attrs.get('skipped'):
                skipped.append(dict(source=source, shot=int(shot), preset=preset, reason='extractor returned no rows', status='no_rows'))
            # Clear RunRecord before concat; its explicit table is exported separately.
            table.attrs = {k: v for k, v in table.attrs.items() if k != 'provenance'}
            table.attrs.update(extraction_code_sha256=code_hash, yaml_sha256=yaml_hash)
            frames[preset].append(table)
        if progress:
            progress(int(shot))
    tables = {'inventory': inventory}
    for preset, parts in frames.items():
        attrs = dict(parts[0].attrs) if parts else {}
        for part in parts:
            part.attrs = {}
        table = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=[*get_summary_preset(preset).columns, 'source', 'lineage'])
        table.attrs.update(attrs)
        tables[preset] = table
    tables['skipped'] = pd.DataFrame(skipped, columns=['source', 'shot', 'preset', 'reason', 'status'])
    tables['provenance'] = pd.concat(provenance, ignore_index=True) if provenance else pd.DataFrame(columns=['source', 'shot', 'preset', 'column', 'status', 'reason'])
    return _analyze_summaries(tables, presets)


def _analyze_summaries(tables, presets):
    from . import get_summary_preset
    from vaft.machine_mapping.machine_history import pulse_datetime_timezone
    inventory = tables['inventory']
    availability = inventory.copy()
    clock_zone = inventory.attrs.get('naive_datetime_timezone') or pulse_datetime_timezone()
    for preset in presets:
        table = tables[preset]
        table.attrs['naive_datetime_timezone'] = clock_zone
        availability[f'extracted_{preset}'] = availability.shot.isin(table.shot)
        contract = get_summary_preset(preset).contract
        numeric = [c.name for c in contract.columns if c.unit] if contract else [c for c in table if pd.api.types.is_numeric_dtype(table[c]) and c != 'shot']
        for column in numeric:
            valid = table.loc[np.isfinite(pd.to_numeric(table[column], errors='coerce')), 'shot']
            name = f'valid_{preset}_{column}'
            availability[f'finite_{preset}_{column}'] = availability.shot.isin(valid)
            # Finite reconstructed/profile values are not evidence of scientific QA.
            # Overview's timing and robust peak have their own canonical qualification.
            availability[name] = (availability.shot.isin(valid).astype('boolean') if preset == 'shot_overview'
                                  else pd.Series(pd.NA, index=availability.index, dtype='boolean'))
            # Eligibility is unknown unless independent timing/class evidence establishes it.
            availability[f'applicable_{preset}_{column}'] = pd.Series(pd.NA, index=availability.index, dtype='boolean')
    if 'shot_overview' in tables:
        overview = inventory_join(inventory, tables['shot_overview'])
        for quantity in ('max_ip_kA', 'pulse_duration_s', 'mean_b_t_T', 'pulse_duty_cycle'):
            overview[f'qualified_{quantity}'] = overview.shot_class.eq('Plasma') & np.isfinite(pd.to_numeric(overview[quantity], errors='coerce'))
            name = f'valid_shot_overview_{quantity}'
            if name in availability:
                availability[f'applicable_shot_overview_{quantity}'] = overview.shot_class.map(
                    lambda label: True if label == 'Plasma' else (False if label in ('Vacuum', 'BD failure', 'No gas') else pd.NA)).astype('boolean')
        records = tables['provenance']
        peak_records = records.loc[records.preset.eq('shot_overview') & records.column.eq('max_ip_kA')]
        def peak_time(text):
            try:
                return json.loads(text).get('peak_time_s')
            except (ValueError, TypeError, AttributeError):
                return None
        peaks = peak_records.assign(peak_time_s=peak_records.inputs.map(peak_time)) if 'inputs' in peak_records else peak_records.assign(peak_time_s=np.nan)
        peaks = peaks[['source', 'shot', 'peak_time_s']].drop_duplicates(['source', 'shot'])
        overview = overview.merge(peaks, on=['source', 'shot'], how='left', validate='one_to_one')
        overview.attrs.update(tables['shot_overview'].attrs)
        overview['peak_qualified'] = overview.qualified_max_ip_kA & overview.peak_time_s.notna()
        tables['overview'] = overview
        for preset in ('equilibrium_global', 'core_profiles'):
            if preset in tables and len(tables[preset]):
                # Keep original slices. Selection is an additional, explicitly labelled table.
                tables[f'{preset}_states'] = select_history_states(tables[preset], overview, max_time_difference_s=.005)
        for quantity in ('max_ip_kA', 'pulse_duration_s'):
            tables[f'records_{quantity}'] = history_records(overview, quantity=quantity, qualified=f'qualified_{quantity}')
    tables['availability'] = availability
    return tables


def select_history_states(slices, targets, *, max_time_difference_s):
    """Nearest same-lineage valid slice to a qualified Ip-peak target in its window.

    ``targets`` supplies shot/source/lineage, plasma_onset_time_s,
    pulse_duration_s, peak_time_s and peak_qualified; these must come from the
    canonical timing/Ip feature, never the largest equilibrium slice Ip.
    Caller supplies a scientific matching tolerance; no extrapolation.
    """
    source = _single_source(slices)
    _single_source(targets, expected=source)
    for frame, column in ((slices, 'state_valid'), (targets, 'peak_qualified')):
        if column in frame and not frame[column].dropna().isin([True, False]).all():
            raise TypeError(f'{column} must be nullable boolean')
    if max_time_difference_s < 0 or not np.isfinite(max_time_difference_s):
        raise ValueError('a finite non-negative matching tolerance is required')
    if targets.duplicated(['source', 'lineage', 'shot']).any():
        raise ValueError('one peak target per source/lineage/shot is required')
    rows = []
    for _, target in targets.iterrows():
        output = dict(shot=target.shot, source=target.source, lineage=target.lineage,
                      selection_status='unselected', target_time_s=target.peak_time_s,
                      selected_time_s=np.nan, time_difference_s=np.nan)
        if pd.notna(target.peak_qualified) and bool(target.peak_qualified) and np.isfinite(target.peak_time_s):
            lo, hi = target.plasma_onset_time_s, target.plasma_onset_time_s + target.pulse_duration_s
            candidates = slices.loc[slices.source.eq(target.source) & slices.lineage.eq(target.lineage) & slices.shot.eq(target.shot) & slices.time_s.between(lo, hi) & slices.get('state_valid', pd.Series(False, index=slices.index)).fillna(False).astype(bool)]
            if not candidates.empty and lo <= target.peak_time_s <= hi:
                distance = (candidates.time_s - target.peak_time_s).abs()
                nearest = candidates.loc[distance.eq(distance.min())].sort_values('time_s', kind='stable')
                if len(nearest) == 1 and distance.min() <= max_time_difference_s:
                    output.update(nearest.iloc[0].to_dict(), selection_status='selected',
                                  selected_time_s=float(nearest.iloc[0].time_s), time_difference_s=float(distance.min()))
                elif len(nearest) > 1:
                    output['selection_status'] = 'ambiguous_state'
        rows.append(output)
    return pd.DataFrame(rows)


def acquisition_calendar(inventory, *, frequency='month'):
    """Observed acquisition counts; undated entries stay in the table metadata."""
    return summary_coverage(inventory, inventory=inventory, flags=[], by='date', bin_width=frequency)


def backfill_candidates(inventory, skipped):
    """Prioritize summary retries with HSDS input evidence, not inferred raw data.

    A candidate is an investigation/re-extraction opportunity, never a promise
    that raw data exists or that replication/backfill would recover a value.
    """
    source = _inventory_identity(inventory)
    _single_source(skipped, expected=source)
    if skipped.empty:
        return pd.DataFrame(columns=['source', 'shot', 'preset', 'priority', 'candidate', 'evidence', 'recoverability'])
    joined = skipped.merge(inventory, on=['source', 'shot'], how='inner', validate='many_to_one', suffixes=('', '_inventory'))
    rows = []
    for _, row in joined.iterrows():
        required = {'shot_overview': 'magnetics', 'equilibrium_global': 'equilibrium', 'core_profiles': 'core_profiles'}.get(row.preset)
        present = row.get(f'has_{required}')
        retry = required is not None and pd.notna(present) and bool(present) and row.status == 'extraction_failed'
        rows.append(dict(source=source, shot=row.shot, preset=row.preset, priority=1 if retry else 2,
                         candidate='summary retry' if retry else 'investigate availability',
                         evidence=row.reason, recoverability='HSDS input IDS present; retry outcome unknown' if retry else 'unknown; no raw-data or replication evidence'))
    return pd.DataFrame(rows).sort_values(['priority', 'shot', 'preset'], kind='stable').reset_index(drop=True)


def build_history_tables(inventory, *, previous=None, refresh='full', inventory_only=False, progress=None):
    """Shared live/offline analysis assembly; notebook cells contain no reductions."""
    tables = {'inventory': acquisition_time_audit(inventory)}
    if not inventory_only:
        tables.update(collect_history(tables['inventory'], previous=previous, refresh=refresh, progress=progress))
    return analyze_history_tables(tables)


def analyze_history_tables(tables):
    """Rebuild derived views offline from canonical summaries and their inventory.

    Live collection and offline snapshots use this same analysis; raw summary
    values, slice identifiers and extraction provenance remain unchanged.
    """
    from vaft.machine_mapping.machine_history import machine_events
    tables = dict(tables)
    inventory = acquisition_time_audit(tables['inventory'])
    tables['inventory'] = inventory
    presets = [p for p in ('shot_overview', 'equilibrium_global', 'core_profiles') if p in tables]
    if presets:
        tables = _analyze_summaries(tables, presets)
        tables['backfill_candidates'] = backfill_candidates(inventory, tables['skipped'])
    tables['calendar'] = acquisition_calendar(inventory)
    tables['events'] = machine_events(inventory=inventory)
    tables['unrepresented_intervals'] = history_gaps(inventory)
    population = tables.get('availability', inventory)
    flags = [c for c in population if c.startswith(('has_', 'extracted_', 'valid_'))]
    applicable = {f: f.replace('valid_', 'applicable_', 1) for f in flags
                  if f.startswith('valid_') and f.replace('valid_', 'applicable_', 1) in population}
    for name, by, width in [('shot', 'shot', 500), ('year', 'date', 'year'), ('era', 'era', 500)]:
        tables[f'coverage_{name}'] = summary_coverage(population, inventory=inventory, flags=flags, applicable=applicable, by=by, bin_width=width)
    return tables
