"""Inventory population, source isolation and reproducible history contracts."""
from contextlib import nullcontext
import json
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from vaft import database
from vaft.database import history as h
from vaft.machine_mapping.machine_history import machine_events


def inventory():
    return pd.DataFrame(dict(shot=[10, 12, 13], source=['main']*3, lineage=['main']*3,
                             pulse_time_begin=['2024-01-01', None, 'invalid']))


@pytest.fixture
def remote(monkeypatch):
    import h5pyd
    from vaft.database import utils
    closed, opened = [], []
    entries = ['10', '12', '13', '14', '0015', 'metadata.h5', 'nested']
    domains = {'10': ['dataset_description.h5', 'magnetics.h5', 'master.h5', 'tf.h5image.h5'],
               '12': [], '13': ['equilibrium.h5'], '14': ['dataset_description.h5']}
    def folder(path, mode):
        assert mode == 'r'
        opened.append(path)
        class F:
            def __enter__(self): return iter(entries if path == '/main/' else domains[path.split('/')[-2]])
            def __exit__(self, *args): closed.append(path)
        return F()
    monkeypatch.setattr(h5pyd, 'Folder', folder)
    monkeypatch.setattr(utils, '_quiet_http_loggers', lambda: None)
    def metadata(source, shot):
        assert source == 'main'
        return '2024-01-01' if shot == 10 else 'bad-date'
    monkeypatch.setattr(h, '_acquisition_timestamp', metadata)
    return opened, closed


def test_inventory_keeps_empty_incomplete_invalid_and_alias_entries(remote):
    opened, closed = remote
    result = h.shot_inventory()
    assert result.shot.tolist() == [10, 12, 13, 14, 15]
    assert result.inventory_status.tolist() == ['complete', 'empty', 'incomplete', 'incomplete', 'ambiguous_entry']
    assert result.acquisition_status.tolist() == ['valid', 'missing', 'missing_dataset_description', 'invalid', 'missing']
    assert json.loads(result.iloc[0].ids) == ['dataset_description', 'magnetics']
    assert set(opened) == set(closed)
    assert '/main/15/' not in opened
    assert result.attrs['excluded_entries'] == ['metadata.h5', 'nested']


def test_incremental_reuses_success_but_retries_incomplete(remote):
    before = h.shot_inventory()
    remote[0].clear()
    result = h.shot_inventory(previous=before, refresh='incremental')
    assert '/main/10/' not in remote[0]
    assert '/main/12/' in remote[0]
    assert len(result) == len(before)


@pytest.mark.parametrize('exception', [PermissionError(403, 'denied'), ConnectionError('offline'), OSError(503, 'busy')])
def test_source_failure_is_never_empty(monkeypatch, exception):
    monkeypatch.setattr('vaft.database.utils.shot_entries', lambda source: (_ for _ in ()).throw(exception))
    with pytest.raises(type(exception)):
        h.shot_inventory()


def test_restricted_inventory_does_not_synthesize_absent_shots(remote):
    df = h.shot_inventory(shots=[10, 11])
    assert df.shot.tolist() == [10]
    assert df.attrs['absent_requested_shots'] == [11]


def test_left_join_retains_failed_shots_and_audits_extra_rows():
    inv = inventory()
    table = pd.DataFrame({'source': ['main', 'main'], 'shot': [10, 99], 'value': [7., 9.]})
    out = h.inventory_join(inv, table)
    assert out.shot.tolist() == [10, 12, 13]
    assert out.value.isna().sum() == 2
    assert out.attrs['uninventoried_summary_shots'] == [99]


@pytest.mark.parametrize('column,value', [('source', 'public'), ('lineage', 'another'), ('pulse_time_begin', '2025-01-01')])
def test_join_refuses_identity_and_date_conflicts(column, value):
    inv = inventory()
    right = inv.iloc[[0]].copy()
    right[column] = value
    with pytest.raises(ValueError, match='source|lineage|pulse_time_begin'):
        h.inventory_join(inv, right)


def test_coverage_denominators_unknowns_and_slice_reduction():
    inv = inventory()
    data = pd.DataFrame(dict(source=['main']*3, shot=[10, 10, 12], has_eq=[True, False, None], applicable=[True, True, None]))
    out = h.summary_coverage(data, inventory=inv, flags=['has_eq'], applicable={'has_eq': 'applicable'}, bin_width=100)
    row = out.iloc[0]
    assert row.rows == 3 and row.has_eq_count == 1 and row.has_eq_fraction == pytest.approx(1/3)
    assert row.has_eq_unknown == 2 and row.has_eq_eligibility_unknown == 2
    assert row.has_eq_applicable == 1 and row.has_eq_valid_fraction == 1
    assert 'any' in out.attrs['reduction']
    dated = h.summary_coverage(data, inventory=inv, flags=['has_eq'], by='date', bin_width='year')
    assert dated.attrs['undated'] == 2
    assert dated.iloc[0].rows == 1


def test_all_unknown_eligibility_has_no_valid_denominator():
    inv = inventory().assign(present=True)
    row = h.summary_coverage(inv, flags=['present']).iloc[0]
    assert row.present_eligibility_unknown == 3
    assert np.isnan(row.present_valid_fraction)


def test_gaps_are_unrepresented_intervals_not_lost_experiments():
    out = h.history_gaps(inventory())
    assert out.first_shot.tolist() == [11] and out['count'].tolist() == [1]
    assert out.reason.eq('unrepresented shot-number interval').all()
    assert out.recoverability.eq('unknown').all()


def test_records_require_explicit_qualification_and_keep_shot_evidence():
    inv = inventory().assign(ip=[20., 100., 30.], valid=[True, False, True])
    out = h.history_records(inv, quantity='ip', qualified='valid')
    assert out.shot.tolist() == [10, 13]
    assert 'not an absolute device record' in out.attrs['population']
    dated = h.history_records(inv, quantity='ip', qualified='valid', order='date')
    assert dated.shot.tolist() == [10] and dated.attrs['undated'] == 1


def test_snapshot_checksum_source_and_roundtrip(tmp_path):
    inv = inventory().assign(has_eq=pd.Series([True, None, False], dtype='boolean'))
    inv.attrs['grain'] = 'shot'
    path = tmp_path / 'v1'
    h.write_history_snapshot({'inventory': inv}, path, source='main')
    tables, manifest = h.read_history_snapshot(path)
    pd.testing.assert_frame_equal(tables['inventory'], inv)
    assert manifest['yaml_sha256'] and manifest['generated_utc']
    with pytest.raises(FileExistsError):
        h.write_history_snapshot({'inventory': inv}, path, source='main')
    (path / 'inventory.csv').write_text('corrupt')
    with pytest.raises(ValueError, match='checksum'):
        h.read_history_snapshot(path)


def test_machine_events_resolve_boundaries_without_inventing_maintenance_dates():
    inv = pd.DataFrame(dict(shot=[39438, 43017, 45896, 45968], source=['main']*4,
                            pulse_time_begin=['2023-05-30', '2024-07-15', '2025-06-23', '2025-07-07']))
    events = machine_events(inventory=inv)
    for boundary in inv.shot:
        assert boundary in events.first_shot.values
    assert events.event_date.isna().all()
    bz = events.loc[events.first_shot.eq(39438)].iloc[0]
    assert bz.category == 'diagnostic_wiring' and pd.notna(bz.first_observed_date)
    assert json.loads(bz.configuration)['effective_configuration']['layout'] == '2409'
    assert events.yaml_path.is_unique
    fallback = events.loc[events.yaml_path.str.contains('waveform_table_fallback')]
    assert fallback.interpretation.eq('fallback policy').all()
    assert not machine_events(categories=['diagnostic_fault']).empty


def test_partial_overview_retains_current_and_reports_tf_failure(monkeypatch):
    from vaft.database import _summary as s
    from vaft.database import _summary_provenance as p
    monkeypatch.setattr(s, '_plasma_timing', lambda _: SimpleNamespace(found=True, onset=.1, offset=.2, source='ip', duty_cycle=1.))
    monkeypatch.setattr(s, '_ip_peak', lambda *_: SimpleNamespace(found=True, value=10000))
    monkeypatch.setattr(s, '_shot_class', lambda *_: SimpleNamespace(label='Plasma'))
    with p.recording() as record:
        row = s.extract_shot_overview({}, 10)[0]
    assert row['max_ip_kA'] == 10 and row['pulse_duration_s'] == pytest.approx(.1)
    assert np.isnan(row['mean_b_t_T'])
    assert record.entries[(0, 'mean_b_t_T')]['status'] == 'missing'
    assert record.entries[(0, 'mean_b_t_T')]['reason']
    assert record.entries[(0, 'max_ip_kA')]['status'] == 'computed'


def test_partial_overview_does_not_swallow_auth(monkeypatch):
    from vaft.database import _summary as s
    monkeypatch.setattr(s, '_plasma_timing', lambda _: (_ for _ in ()).throw(OSError(403, 'denied')))
    with pytest.raises(OSError):
        s.extract_shot_overview({}, 10)


def test_timing_failure_preserves_cause_without_calling_dependent_extractors(monkeypatch):
    from vaft.database import _summary as s
    from vaft.database import _summary_provenance as p
    def fail(_):
        raise OSError(404, 'source unavailable')
    def unexpected(*args):
        raise AssertionError('dependent extractor received no timing')
    monkeypatch.setattr(s, '_plasma_timing', fail)
    monkeypatch.setattr(s, '_ip_peak', unexpected)
    monkeypatch.setattr(s, '_shot_class', unexpected)
    with p.recording() as record:
        row = s.extract_shot_overview({}, 10)[0]
    assert np.isnan(row['max_ip_kA']) and row['shot_class'] == 'Unassessed'
    for column in ('max_ip_kA', 'shot_class'):
        assert 'source unavailable' in record.entries[(0, column)]['reason']
        assert 'AttributeError' not in record.entries[(0, column)]['reason']


def test_history_plot_counts_categories_undated_and_caller_axes():
    from vaft.plot import campaign_history, history_availability
    df = inventory().assign(value=[1., 2., 3.], shot_class=['Plasma', 'Vacuum', 'Plasma'], has_eq=[True, False, None])
    fig, axes = plt.subplots(2, 1)
    coverage = h.summary_coverage(df, flags=['has_eq'])
    out, actual = campaign_history(df, y=['value'], coverage=coverage, include=['Plasma'], ax=axes)
    assert out is fig and list(actual) == list(axes)
    assert fig.vaft_history['rows'] == 3
    assert axes[-1].vaft_coverage.iloc[0].rows == 3
    fig2, _ = campaign_history(df, y=['value'], x='date', format='legacy')
    assert fig2.vaft_history['omitted_undated'] == 2
    fig3, axis = history_availability(df, flags=['has_eq'], format='legacy')
    assert len(axis.collections) == 3
    plt.close('all')


def test_all_undated_history_remains_inspectable():
    from vaft.plot import campaign_history
    df = inventory().assign(pulse_time_begin=None, value=[1., 2., 3.])
    fig, axes = campaign_history(df, y='value', x='date', format='legacy')
    assert fig.vaft_history['omitted_undated'] == 3
    assert 'No usable' in axes[0].texts[0].get_text()
    plt.close(fig)


@pytest.mark.parametrize('first, last, expected', [
    (None, '2024-03-05T12:00:00+09:00', ('2024-03-05T03:00:00Z', '2024-03-05T03:00:00Z')),
    ('not-a-date', '2024-03-05T03:00:00Z', ('2024-03-05T03:00:00Z', '2024-03-05T03:00:00Z')),
    ('2024-03-01T09:00:00+09:00', None, ('2024-03-01T00:00:00Z', '2024-03-01T00:00:00Z')),
    ('2024-03-01T00:00:00Z', '2024-03-05T12:00:00+09:00', ('2024-03-01T00:00:00Z', '2024-03-05T03:00:00Z')),
    (None, 'not-a-date', None),
])
def test_date_events_use_only_observed_endpoints(first, last, expected):
    import matplotlib.dates as mdates
    from vaft.plot.campaign_history import _events
    events = pd.DataFrame({'category': ['maintenance'], 'label': ['vent'], 'first_shot': [np.nan], 'last_shot': [np.nan],
                           'first_observed_date': [first], 'last_observed_date': [last]})
    events.attrs['source'] = 'synthetic'
    original = events.copy()
    fig, axis = plt.subplots()
    _events(axis, events, 'date')
    pd.testing.assert_frame_equal(events, original)
    assert events.attrs == {'source': 'synthetic'}
    if expected is None:
        assert not axis.lines and not hasattr(axis, 'vaft_events')
        assert axis.texts[0].get_text() == 'No dated event observations'
    else:
        want = [mdates.date2num(pd.Timestamp(v).to_pydatetime()) for v in expected]
        assert len(axis.lines) == 1 and list(axis.lines[0].get_xdata()) == want
        pd.testing.assert_frame_equal(axis.vaft_events, original)
    plt.close(fig)


def test_date_event_legend_lists_only_plotted_categories_with_original_colors():
    from vaft.plot.campaign_history import _events
    events = pd.DataFrame({'category': ['calibration', 'hardware', 'maintenance'], 'label': ['cal', 'hw', 'vent'],
                           'first_shot': [np.nan] * 3, 'last_shot': [np.nan] * 3,
                           'first_observed_date': [None, '2024-03-01T00:00:00Z', None],
                           'last_observed_date': ['not-a-date', None, '2024-03-05T00:00:00Z']})
    original = events.copy()
    fig, axis = plt.subplots()
    _events(axis, events, 'date')
    legend = axis.get_legend()
    assert [t.get_text() for t in legend.get_texts()] == ['hardware', 'maintenance']
    tab10 = plt.get_cmap('tab10')
    handles = getattr(legend, 'legend_handles', None) or legend.legendHandles
    assert [tuple(h.get_color()) for h in handles] == [tab10(1), tab10(2)]
    assert [tuple(line.get_color()) for line in axis.lines] == [tab10(1), tab10(2)]
    assert getattr(legend, '_ncols', getattr(legend, '_ncol', None)) == 2 and {t.get_fontsize() for t in legend.get_texts()} == {6}
    pd.testing.assert_frame_equal(axis.vaft_events, original)
    plt.close(fig)


def _assert_event_legend_between_panels(fig, axis, format):
    renderer = fig.canvas.get_renderer()
    legend = axis.get_legend()
    assert getattr(legend, '_ncols', getattr(legend, '_ncol', 0)) <= 3 and {t.get_fontsize() for t in legend.get_texts()} == {6}, format
    box, canvas, frame = legend.get_window_extent(renderer), fig.bbox, axis.get_window_extent(renderer)
    assert canvas.x0 <= box.x0 and box.x1 <= canvas.x1 and canvas.y0 <= box.y0 and box.y1 <= canvas.y1, format
    assert box.y0 >= frame.y1 - 1, format
    for other in fig.axes:
        if other is not axis:
            assert not box.overlaps(other.get_window_extent(renderer)), format


def _dense_event_history(format, dpi):
    from vaft.data import data_path
    from vaft.plot import campaign_history
    tables, _ = h.read_history_snapshot(data_path('samples/vest_hsds_history/v1'))
    events = machine_events(inventory=tables['inventory'], categories=[
        'hardware', 'diagnostic_wiring', 'calibration', 'daq_timing', 'diagnostic_fault'])
    with plt.rc_context({'figure.dpi': dpi}):
        fig, axes = campaign_history(tables['overview'], events=events, include=('Plasma',), format=format,
                                     y=['max_ip_kA', 'pulse_duration_s', 'mean_b_t_T', 'pulse_duty_cycle'])
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        axis = axes[-1]
        return fig, axis, axis.get_window_extent(renderer), [t.get_window_extent(renderer) for t in axis.texts]


@pytest.mark.parametrize('dpi', [100, 150])
def test_dense_event_labels_are_rendered_inside_panel_and_disjoint(dpi):
    legacy, reference, *_ = _dense_event_history('legacy', dpi)
    labels = [t.get_text() for t in reference.texts]
    assert len(labels) == len(reference.lines) > 1
    assert {t.get_fontsize() for t in reference.texts} == {.7 * plt.rcParams['font.size']}
    _assert_event_legend_between_panels(legacy, reference, 'legacy')
    plt.close(legacy)
    for format in ('screen', 'single_column', 'double_column'):
        fig, axis, frame, boxes = _dense_event_history(format, dpi)
        assert sorted(t.get_text() for t in axis.texts) == sorted(labels) and len(axis.lines) == len(labels)
        assert len({t.get_fontsize() for t in axis.texts}) == 1
        assert not hasattr(axis, '_vaft_event_texts')
        for box in boxes:
            assert frame.x0 <= box.x0 and box.x1 <= frame.x1 and frame.y0 <= box.y0 and box.y1 <= frame.y1, format
        for i, a in enumerate(boxes):
            assert not any(a.overlaps(b) for b in boxes[i + 1:]), format
        _assert_event_legend_between_panels(fig, axis, format)
        plt.close(fig)


def test_state_selection_uses_time_window_lineage_and_explicit_tolerance():
    slices = pd.DataFrame(dict(shot=[10]*3, source=['main']*3, lineage=['main']*3,
                              time_s=[.05, .15, .5], eq_index=[0, 1, 2], state_valid=[True]*3))
    targets = pd.DataFrame(dict(shot=[10], source=['main'], lineage=['main'], peak_time_s=[.16],
                               plasma_onset_time_s=[.1], pulse_duration_s=[.1], peak_qualified=[True]))
    out = h.select_history_states(slices, targets, max_time_difference_s=.02)
    assert out.iloc[0].eq_index == 1 and out.iloc[0].selection_status == 'selected'
    assert out.iloc[0].time_difference_s == pytest.approx(.01)
    other = targets.assign(lineage='other')
    assert h.select_history_states(slices, other, max_time_difference_s=.02).iloc[0].selection_status == 'unselected'


@pytest.mark.parametrize('native', [False, True])
def test_close_releases_other_domains_even_if_one_close_fails(native):
    from vaft.database.lazy_ods import HSDSStore
    from vaft.database.lazy_imas import HSDSIMASHandle
    cls = HSDSIMASHandle if native else HSDSStore
    obj = object.__new__(cls)
    obj.closed = False
    closed = []
    class Domain:
        def __init__(self, name): self.name = name
        def close(self):
            closed.append(self.name)
            if self.name == 'broken': raise OSError('close failed')
    domains = {'a': Domain('broken'), 'b': Domain('healthy')}
    setattr(obj, '_domains' if native else '_handles', domains)
    with pytest.raises(OSError, match='close failed'):
        obj.close()
    assert closed == ['broken', 'healthy'] and obj.closed
    obj.close()  # idempotent even after the first close reported failure


def test_dd_discovery_does_not_turn_authorization_failure_into_default_version(monkeypatch):
    import h5pyd
    def denied(*args, **kwargs): raise OSError(403, 'forbidden')
    monkeypatch.setattr(h5pyd, 'File', denied)
    with pytest.raises(OSError):
        database.open(10, source='main', paths=['dataset_description'])


def test_benchmark_uses_separate_references_per_history_workload():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location('history_bench_test', Path(__file__).resolve().parents[1] / 'workflow/hsds_benchmark/run_benchmark.py')
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    def record(scenario, digests):
        return dict(scenario=scenario, shot=10, clients=1, cache_state='cold', wall_s=1., error=None,
                    digests=digests, peak_rss_mb=10., io=dict(request_count=1, response_bytes_observed=1, subprocess_seconds=0.))
    rows = {r['scenario']: r for r in bench.summarise([
        record('history_acquisition_eager', {'date': 'a'}),
        record('history_acquisition_lazy', {'date': 'a'}),
        record('history_shot_overview_eager', {'Ip': 'b'}),
        record('history_shot_overview_lazy', {'Ip': 'wrong'}),
    ])}
    assert rows['history_acquisition_lazy']['missing_paths'] == []
    assert rows['history_acquisition_lazy']['mismatched_paths'] == []
    assert rows['history_shot_overview_lazy']['mismatched_paths'] == ['Ip']


def test_backfill_priority_uses_present_hsds_input_and_preserves_failure_reason():
    inv = inventory().assign(has_equilibrium=[True, False, None], reason='inventory note')
    skips = pd.DataFrame(dict(source=['main']*3, shot=[10, 12, 13], preset=['equilibrium_global']*3,
                              reason=['bad extraction', 'absent', 'unknown'], status=['extraction_failed', 'missing_ids', 'extraction_failed']))
    candidates = h.backfill_candidates(inv, skips)
    assert candidates.priority.tolist() == [1, 2, 2]
    assert candidates.iloc[0].evidence == 'bad extraction'
    assert candidates.iloc[0].candidate == 'summary retry'


def test_collect_keeps_partial_overview_when_magnetics_is_missing(monkeypatch):
    inv = inventory().iloc[[0]].assign(has_magnetics=False, has_spectrometer_uv=True)
    opened = []
    def summary(*, shots, **kwargs):
        opened.extend(shots)
        df = pd.DataFrame(dict(shot=shots, pulse_time_begin=['2024-01-01'], plasma_onset_time_s=[.1],
                                plasma_onset_source=['halpha'], pulse_duration_s=[.1], pulse_duty_cycle=[1.],
                                max_ip_kA=[np.nan], mean_b_t_T=[.1], shot_class=['Unassessed']))
        return df
    monkeypatch.setattr(database, 'summary', summary)
    tables = h.collect_history(inv, presets=['shot_overview'])
    assert opened == [10] and tables['overview'].pulse_duration_s.iloc[0] == .1
    assert len(tables['overview']) == len(inv)


def test_inventory_resume_derives_new_ids_flags_from_saved_domain_listing(remote):
    previous = h.shot_inventory(ids=['dataset_description'])
    remote[0].clear()
    current = h.shot_inventory(previous=previous, refresh='resume', ids=['dataset_description', 'magnetics'])
    assert remote[0] == ['/main/']
    assert current.loc[current.shot.eq(10), 'has_magnetics'].iloc[0]


def test_calendar_counts_population_without_coverage_flags():
    calendar = h.acquisition_calendar(inventory())
    assert calendar.rows.sum() == 1
    assert calendar.attrs['undated'] == 2


def test_empty_calendar_and_empty_snapshot_tables(tmp_path):
    inv = pd.DataFrame(columns=['source', 'shot', 'pulse_time_begin'])
    calendar = h.acquisition_calendar(inv)
    assert calendar.empty and calendar.attrs['undated'] == 0
    path = tmp_path / 'empty'
    h.write_history_snapshot({'calendar': calendar}, path, source='main')
    tables, _ = h.read_history_snapshot(path)
    assert tables['calendar'].empty and list(tables['calendar']) == list(calendar)


def test_build_history_tables_end_to_end_without_hsds(monkeypatch, tmp_path):
    inv = inventory().iloc[[0]].assign(has_equilibrium=False, has_core_profiles=False, has_tf=True,
                                      has_magnetics=True, reason='', shot_audit='')
    def summary(*, shots, preset, **kwargs):
        assert preset == 'shot_overview'
        return pd.DataFrame(dict(shot=shots, pulse_time_begin=['2024-01-01'], plasma_onset_time_s=[.1],
                                  plasma_onset_source=['halpha'], pulse_duration_s=[.1], pulse_duty_cycle=[1.],
                                  max_ip_kA=[10.], mean_b_t_T=[.1], shot_class=['Plasma']))
    monkeypatch.setattr(database, 'summary', summary)
    tables = h.build_history_tables(inv)
    assert len(tables['overview']) == 1 and len(tables['skipped']) == 2
    assert tables['shot_overview'].attrs['naive_datetime_timezone'] == 'Asia/Seoul'
    assert tables['equilibrium_global'].attrs['naive_datetime_timezone'] == 'Asia/Seoul'
    assert tables['calendar'].rows.sum() == 1
    assert len(tables['backfill_candidates']) == 2
    h.write_history_snapshot(tables, tmp_path/'v1', source='main')
    restored, _ = h.read_history_snapshot(tmp_path/'v1')
    assert restored['coverage_shot'].has_tf_count.iloc[0] == 1
    assert pd.api.types.is_numeric_dtype(restored['coverage_shot'].has_tf_count)
    assert pd.api.types.is_bool_dtype(restored['availability'].has_tf)


def test_gap_groups_separate_unknown_from_known_false():
    inv = inventory().assign(present=pd.Series([True, False, None], dtype='boolean'))
    gaps = h.history_gaps(inv, flag='present')
    assert gaps.reason.tolist() == ['present: false', 'present: unknown']


def test_snapshot_preserves_literal_missing_like_strings_and_empty_text(tmp_path):
    df = pd.DataFrame(dict(shot=[1, 2, 3, 4], source=['main']*4, text=['NA', 'None', '', None]))
    h.write_history_snapshot({'text': df}, tmp_path/'v1', source='main')
    restored, _ = h.read_history_snapshot(tmp_path/'v1')
    assert restored['text'].text.iloc[:3].tolist() == ['NA', 'None', '']
    assert pd.isna(restored['text'].text.iloc[3])


def test_undated_record_overlay_does_not_break_date_history():
    from vaft.plot import campaign_history
    frame = inventory().assign(value=[1., 2., 3.], qualified=True)
    record = h.history_records(frame, quantity='value', qualified='qualified')
    record = record.loc[record.shot.ne(10)]  # all record dates missing/invalid
    fig, _ = campaign_history(frame, y='value', x='date', records={'value': record}, format='legacy')
    assert fig.vaft_history['records_undated'] == {'value': 2}
    plt.close(fig)


def test_bundled_hsds_snapshot_has_verified_population_and_provenance(monkeypatch):
    from vaft.data import data_path
    def forbidden(*args, **kwargs): raise AssertionError('offline history attempted network access')
    monkeypatch.setattr(database, 'open', forbidden)
    tables, manifest = h.read_history_snapshot(data_path('samples/vest_hsds_history/v1'))
    inv = tables['inventory']
    assert set(inv.shot) == set(manifest['filters']['shots'])
    assert len(tables['overview']) == len(inv)
    assert not inv.duplicated(['source', 'shot']).any()
    assert tables['provenance'].source.eq('main').all()
    assert manifest['code_tree']['sha256'] and manifest['yaml_sha256']


def test_missing_quantities_keep_observed_date_bounds_instead_of_1970():
    import matplotlib.dates as mdates
    from vaft.plot import campaign_history
    frame = inventory().assign(value=np.nan)
    fig, axes = campaign_history(frame, y='value', x='date', secondary_x='shot', format='legacy')
    lo, hi = axes[0].get_xlim()
    observed = mdates.date2num(pd.Timestamp('2024-01-01'))
    assert lo <= observed <= hi and lo > mdates.date2num(pd.Timestamp('2020-01-01'))
    assert any('No finite values' in t.get_text() for t in axes[0].texts)
    plt.close(fig)


def test_incremental_summary_reuse_checks_code_yaml_and_contract(monkeypatch):
    inv = inventory().iloc[[0]]
    calls = []
    def summary(*, shots, preset, **kwargs):
        calls.extend(shots)
        frame = pd.DataFrame(dict(shot=shots, pulse_time_begin=['2024-01-01'], plasma_onset_time_s=[.1],
                                  plasma_onset_source=['halpha'], pulse_duration_s=[.1], pulse_duty_cycle=[1.],
                                  max_ip_kA=[10.], mean_b_t_T=[.1], shot_class=['Plasma']))
        frame.attrs.update(version=1, preset=preset, grain='shot')
        return frame
    monkeypatch.setattr(database, 'summary', summary)
    previous = h.collect_history(inv, presets=['shot_overview'])
    calls.clear()
    h.collect_history(inv, presets=['shot_overview'], previous=previous, refresh='incremental')
    assert calls == []
    previous['shot_overview'].attrs['extraction_code_sha256'] = 'old-source-code'
    h.collect_history(inv, presets=['shot_overview'], previous=previous, refresh='incremental')
    assert calls == [10]


def test_confirmed_clock_audit_keeps_raw_text_and_distinguishes_dd_compliance():
    inv = pd.DataFrame({'source': ['main'] * 5, 'shot': range(5), 'pulse_time_begin': [
        '2024-07-15T09:40:26', '2024-07-15T00:40:26Z', '2024-07-15T09:40:26+09:00', None, '2024-07-15']})
    result = h.acquisition_time_audit(inv)
    assert result.pulse_time_begin.tolist() == inv.pulse_time_begin.tolist()
    assert result.pulse_time_begin_utc[:3].tolist() == ['2024-07-15T00:40:26Z'] * 3
    assert result.acquisition_clock_status.tolist() == ['legacy_wall_clock', 'explicit_offset', 'explicit_offset', 'missing', 'invalid']
    assert result.pulse_time_dd_conformant[:3].tolist() == [False, True, False]
    assert result.attrs['naive_datetime_timezone'] == 'Asia/Seoul'
    table = inv.iloc[:1].copy()
    table['pulse_time_begin'] = '2024-07-15T00:40:26Z'
    assert len(h.inventory_join(inv, table)) == 5
    from vaft.plot.parameter_history import _parse_dates
    assert _parse_dates(result.pulse_time_begin[:1], naive_timezone='Asia/Seoul')[0].tz_convert('UTC') == pd.Timestamp('2024-07-15T00:40:26Z')


def test_acquisition_audit_dd_clock_format_requires_exact_utc_layout():
    import sys
    resolved = {
        '2024-07-15T00:40:26.500Z': '2024-07-15T00:40:26.500000Z',
        '2024-07-15 00:40:26Z': '2024-07-15T00:40:26Z',
        '2024-07-15T00:40Z': '2024-07-15T00:40:00Z',
        '2024-07-15T00:40:26+00:00': '2024-07-15T00:40:26Z',
    }
    if sys.version_info >= (3, 11):  # basic-format ISO text needs Python 3.11 fromisoformat
        resolved['20240715T004026Z'] = '2024-07-15T00:40:26Z'
    raw = ['2024-07-15T00:40:26Z', None, '2024-02-30T00:00:00Z'] + list(resolved)
    index = [f'row{i}' for i in range(len(raw))]
    inv = pd.DataFrame({'source': 'main', 'shot': range(len(raw)), 'pulse_time_begin': raw}, index=index)
    result = h.acquisition_time_audit(inv)
    assert result.index.tolist() == index
    pd.testing.assert_series_equal(result.pulse_time_begin, inv.pulse_time_begin)
    utc = result.pulse_time_begin_utc
    assert utc.iloc[1:3].isna().all()
    expected_utc = ['2024-07-15T00:40:26Z'] + list(resolved.values())
    assert [utc.iloc[0]] + utc.iloc[3:].tolist() == expected_utc
    assert result.acquisition_clock_status.tolist() == ['explicit_offset', 'missing', 'invalid'] + ['explicit_offset'] * len(resolved)
    conformant = result.pulse_time_dd_conformant
    assert str(conformant.dtype) == 'boolean'
    assert bool(conformant.iloc[0]) is True
    assert conformant.iloc[1] is pd.NA
    assert conformant.iloc[2:].tolist() == [False] * (1 + len(resolved))


def test_relative_time_is_undated_in_calendar_and_plot():
    from vaft.plot.parameter_history import _parse_dates

    undated = [
        'now', 'today', '  NoW ', '\tTODAY\n', '12:34', '12:34:56',
        '12:34:56.123456789Z', '12:34+09:00', '12:34:56.5-0430',
        '  1:23 pm  ', '9 AM', '1:23:45.6 PM +09:00', '12:34 UTC', '12h34m56s',
        '12:34:56.5 p. m.', '12:34:56 +09:00 PM', '12:34:56.123-0400 (EDT)',
    ]
    raw = undated + ['2024-07-15']
    inv = pd.DataFrame({'source': 'main', 'shot': range(len(raw)), 'pulse_time_begin': raw})
    assert all(h._date(value) is pd.NaT for value in undated)
    assert _parse_dates(inv.pulse_time_begin.iloc[:-1]) == [None] * len(undated)
    assert _parse_dates(inv.pulse_time_begin, naive_timezone='Asia/Seoul')[:-1] == [None] * len(undated)
    calendar = h.acquisition_calendar(inv)
    assert calendar.attrs['undated'] == len(undated)
    assert calendar.rows.sum() == 1
    assert inv.pulse_time_begin.tolist() == raw


def test_relative_time_filter_preserves_dated_vest_and_offset_inputs():
    from datetime import date, datetime

    from vaft.plot.parameter_history import _parse_dates

    values = pd.Series([
        '2024-01-02', date(2024, 1, 2), datetime(2024, 1, 2, 0, 30),
        '2024-01-02T00:30:00', '2024-01-02T00:30:00+09:00', '2024-01-01T15:30:00Z',
    ], dtype=object)
    expected = [pd.Timestamp('2024-01-01T15:00:00Z')] * 2 + [pd.Timestamp('2024-01-01T15:30:00Z')] * 4
    assert [h._date(value) for value in values] == expected
    assert _parse_dates(values, naive_timezone='Asia/Seoul') == expected


def test_clock_coordinates_and_labels_use_the_same_utc_day():
    from vaft.plot.parameter_history import _parse_dates
    stamps = _parse_dates(pd.Series(['2024-01-02T00:30:00', '2024-01-01T15:30:00Z']), naive_timezone='Asia/Seoul')
    assert stamps[0] == stamps[1]
    assert stamps[0].strftime('%Y-%m-%d %H:%M') == '2024-01-01 15:30'


def test_offline_exporter_refuses_a_different_source(tmp_path):
    from pathlib import Path
    import runpy
    h.write_history_snapshot({'inventory': inventory()}, tmp_path / 'snapshot', source='main')
    main = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'workflow/operational_history/run_history.py'))['main']
    with pytest.raises(ValueError, match='snapshot source'):
        main(['--snapshot', str(tmp_path / 'snapshot'), '--source', 'public'])


@pytest.mark.parametrize('flag', ['state_valid', 'peak_qualified'])
def test_state_selection_rejects_truthy_text_in_scientific_flags(flag):
    slices = pd.DataFrame({'source': ['main'], 'lineage': ['main'], 'shot': [1], 'time_s': [.1], 'state_valid': [True]})
    targets = pd.DataFrame({'source': ['main'], 'lineage': ['main'], 'shot': [1], 'plasma_onset_time_s': [0.],
                            'pulse_duration_s': [.2], 'peak_time_s': [.1], 'peak_qualified': [True]})
    frame = slices if flag == 'state_valid' else targets
    frame[flag] = 'False'
    with pytest.raises(TypeError, match=flag):
        h.select_history_states(slices, targets, max_time_difference_s=.01)


def test_inventory_scalar_reader_closes_and_never_builds_waveform_maps(monkeypatch):
    import h5pyd
    calls=[]
    class Scalar:
        def __getitem__(self, key):
            assert key == ();calls.append('scalar');return b'2024-01-01T00:00:00Z'
    class Handle:
        def __enter__(self):return {'dataset_description': {'pulse_time_begin': Scalar()}}
        def __exit__(self,*args):calls.append('closed')
    def file(uri,mode):
        assert uri=='hdf5://main/10/dataset_description.h5' and mode=='r'
        return Handle()
    monkeypatch.setattr(h5pyd,'File',file)
    assert h._acquisition_timestamp('main',10)=='2024-01-01T00:00:00Z'
    assert calls==['scalar','closed']


def test_campaign_collector_resumes_completed_shards_and_builds_global_views(monkeypatch,tmp_path):
    from pathlib import Path
    import runpy
    directory=Path(__file__).resolve().parents[1]/'workflow/operational_history'
    monkeypatch.syspath_prepend(str(directory))
    inv=pd.DataFrame(dict(source=['main']*2,lineage=['main']*2,shot=[10,20],
                          pulse_time_begin=['2024-01-01T09:00:00','2024-01-02T09:00:00'],
                          has_equilibrium=[False]*2,has_core_profiles=[False]*2,
                          has_magnetics=[True]*2,has_tf=[True]*2,reason=['']*2,shot_audit=['']*2))
    inv.attrs.update(source='main',grain='shot')
    monkeypatch.setattr(h,'shot_inventory',lambda *a,**kw:inv)
    called=[]
    def summary(*,shots,preset,**kwargs):
        assert preset=='shot_overview'
        shot=shots[0];called.append(shot)
        return pd.DataFrame(dict(shot=shots,pulse_time_begin=[inv.loc[inv.shot.eq(shot),'pulse_time_begin'].iloc[0]],
                                 plasma_onset_time_s=[.1],plasma_onset_source=['halpha'],pulse_duration_s=[.1],
                                 pulse_duty_cycle=[1.],max_ip_kA=[float(shot)],mean_b_t_T=[.1],shot_class=['Plasma']))
    monkeypatch.setattr(database,'summary',summary)
    real_collect=h.collect_history
    def interrupted(batch,**kwargs):
        if batch.shot.iloc[0]==20:raise ConnectionError('test interruption before second shard')
        return real_collect(batch,**kwargs)
    monkeypatch.setattr(h,'collect_history',interrupted)
    main=runpy.run_path(str(directory/'collect_campaign.py'))['main']
    args=['--live','--output',str(tmp_path/'job'),'--batch-size','1','--min-free-gib','0']
    with pytest.raises(ConnectionError,match='test interruption'):main(args)
    assert not (tmp_path/'job/snapshot/manifest.json').exists()
    assert len(list((tmp_path/'job/shards').glob('*/manifest.json')))==1
    monkeypatch.setattr(h,'collect_history',real_collect)
    def forbid_inventory(*a,**kw):raise AssertionError('completed inventory should be reused')
    monkeypatch.setattr(h,'shot_inventory',forbid_inventory)
    main(args)
    result,manifest=h.read_history_snapshot(tmp_path/'job/snapshot')
    assert called==[10,20]
    assert len(result['inventory'])==2 and len(result['overview'])==2
    assert result['records_max_ip_kA'].shot.tolist()==[10,20]
    assert manifest['metadata']['shards']==2
