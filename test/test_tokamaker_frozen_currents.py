"""PF current evidence for constrained and frozen TokaMaker solves."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from tokamaker_fakes import make_fake_oft, make_inputs

from vaft.code.tokamaker import (
    TokaMakerConfig,
    closure,
    fixed_to_free,
    parse_stats_sidecar,
    prepare_shape_refinement,
    run_tokamaker,
    runner,
)
from vaft.code.tokamaker._oft import import_oft
from vaft.code.tokamaker.config import TokaMakerResult
from vaft.process.equilibrium import solovev_example

INITIAL = {'PF1': -640., 'PF2': 320.}
BOUNDS = {name: (-1000., 1000.) for name in INITIAL}
REFINED = {'PF1': np.float64(-600.), 'PF2': np.int64(300)}
MISSING = {'PF1': -600.}
EXTRA = {**REFINED, 'PF3': 0.}


@pytest.fixture
def native(tmp_path, monkeypatch):
    calls, _ = make_fake_oft(monkeypatch)
    cls = import_oft().TokaMaker
    for method in ('set_isoflux', 'set_saddles', 'set_coil_bounds'):
        monkeypatch.setattr(cls, method, lambda self, arg, _name=method, **kw:
                            calls.append((_name, arg)), raising=False)
    refinement = prepare_shape_refinement(solovev_example(resolution=33), dict(INITIAL),
                                          current_bounds=BOUNDS, x_points=[])

    def run(refined, measured):
        snapshots = iter((refined, measured))
        monkeypatch.setattr(cls, 'get_coil_currents', lambda self: (next(snapshots), None))
        return run_tokamaker(make_inputs(tmp_path), TokaMakerConfig(workdir=tmp_path),
                             refinement=refinement, verify_refinement=True)

    return run, calls


@pytest.mark.parametrize('reference, initial', [
    ({}, {}), (INITIAL, MISSING), (INITIAL, {**INITIAL, 'PF2': np.nan}),
    ({**INITIAL, 'PF2': np.nan}, INITIAL), ({'PF1': np.inf}, {'PF1': np.inf}),
    ({'PF1': True}, {'PF1': 1.}), ({'PF1': 1.}, {'PF1': np.array([1.])}),
    (INITIAL, {**INITIAL, 'PF2': np.array(320.)}), (INITIAL, {**INITIAL, 'PF2': 320+0j}),
    (INITIAL, {**INITIAL, 'PF2': np.timedelta64(320, 'ns')}),
    ({**INITIAL, 'PF2': 10**400}, INITIAL), (INITIAL, {**INITIAL, 'PF2': 10**400}),
    (None, INITIAL), (INITIAL, list(INITIAL.items())), ({1: 0.}, {1: 0.}),
    (INITIAL, {**INITIAL, 'PF1': -640.01}),
])
def test_reference_checked_before_native_setup(tmp_path, monkeypatch, reference, initial):
    monkeypatch.setattr(runner, 'import_oft', lambda: pytest.fail('unexpected native setup'))
    with pytest.raises(ValueError, match='reference currents'):
        run_tokamaker(make_inputs(tmp_path, coil_currents=initial), TokaMakerConfig(workdir=tmp_path),
                      refinement=SimpleNamespace(reference_currents_A=reference), verify_refinement=True)


@pytest.mark.parametrize('reading', [list(INITIAL.items()), None])
def test_ordinary_forward_preserves_dict_conversion(tmp_path, monkeypatch, reading):
    make_fake_oft(monkeypatch)
    monkeypatch.setattr(import_oft().TokaMaker, 'get_coil_currents', lambda self: (reading, None))
    result = run_tokamaker(make_inputs(tmp_path), TokaMakerConfig(workdir=tmp_path))
    if reading is None:
        assert not result.ok and result.error and result.gfile is None
    else:
        assert result.ok and result.scalars['coil_currents_A'] == INITIAL


def assert_gs_outcome(result, expected):
    assert 'gs_converged' not in json.loads(result.stats_file.read_text())
    assert 'gs_converged' not in result.scalars
    verified = result.verified_free
    assert json.loads(verified.stats_file.read_text())['gs_converged'] is expected
    assert verified.scalars['gs_converged'] is expected


@pytest.mark.parametrize('converged', [False, True])
def test_legacy_frozen_sidecar_does_not_imply_gs_outcome(tmp_path, converged):
    path = tmp_path / 'tokamaker_result.json'
    path.write_text(json.dumps({'converged': converged, 'shape_constraints_cleared': True}))
    assert 'gs_converged' not in parse_stats_sidecar(path)


def assert_rejected(result, calls, solves):
    assert result.ok and result.gfile.is_file() and result.stats_file.is_file()
    verified = result.verified_free
    assert verified is not None and not verified.ok and 'PF currents' in verified.error
    assert verified.scalars['converged'] is False
    assert_gs_outcome(result, None if solves == 1 else True)
    assert verified.scalars['shape_constraints_cleared'] is (solves == 2)
    assert verified.gfile is None and verified.geqdsk == () and verified.ods is None
    assert not list(verified.workdir.glob('g[0-9]*'))
    names = [call[0] for call in calls]
    assert names.count('solve') == names.count('set_coil_currents') == solves
    assert names.count('save_eqdsk') == 1


@pytest.mark.parametrize('invalid', [
    np.nan, np.inf, -np.inf, True, np.bool_(True), np.array(300.), np.array([300.]),
    np.array([300., 300.]), 300+0j, np.complex64(300.), '300', None,
    pytest.param(10**400, id='overflow'), np.timedelta64(300, 'ns'), object(),
])
@pytest.mark.parametrize('stage', ['refined', 'measured'])
def test_invalid_scalar_never_verifies(native, stage, invalid):
    run, calls = native
    bad = {**REFINED, 'PF2': invalid}
    result = run(bad if stage == 'refined' else REFINED, bad)
    assert_rejected(result, calls, 1 if stage == 'refined' else 2)
    for record in (result, result.verified_free) if stage == 'refined' else (result.verified_free,):
        evidence = record.scalars['coil_currents_A']
        assert evidence['PF1'] == -600. and 'PF2' in evidence
        assert not runner._valid_pf_currents(evidence)
    assert result.scalars['o_point'] == [0.4, 0.]


@pytest.mark.parametrize('bad', [None, list(REFINED.items()), {**REFINED, 3: 0.}])
@pytest.mark.parametrize('stage', ['refined', 'measured'])
def test_malformed_mapping_never_verifies(native, stage, bad):
    run, calls = native
    result = run(bad if stage == 'refined' else REFINED, bad)
    assert_rejected(result, calls, 1 if stage == 'refined' else 2)
    assert not runner._valid_pf_currents(result.verified_free.scalars['coil_currents_A'])


@pytest.mark.parametrize('refined, measured, solves', [
    ({}, {}, 1), (MISSING, MISSING, 1), (MISSING, REFINED, 1),
    (REFINED, {}, 2), (REFINED, MISSING, 2), (REFINED, EXTRA, 2),
    (EXTRA, REFINED, 2), (EXTRA, {**EXTRA, 'PF3': .01}, 2),
    ({**EXTRA, 'PF3': np.nan}, EXTRA, 1),
    (REFINED, {**REFINED, 'PF2': 300.01}, 2),
    (REFINED, {**REFINED, 'PF1': -600.000002}, 2),
    ({**REFINED, 'PF2': 1.}, {**REFINED, 'PF2': True}, 2),
])
def test_incomplete_or_changed_currents_preserve_primary(native, refined, measured, solves):
    run, calls = native
    result = run(refined, measured)
    assert_rejected(result, calls, solves)
    assert result.scalars['coil_currents_A'].keys() == refined.keys()
    if solves == 2:
        assert result.verified_free.scalars['coil_currents_A'] == measured


def test_freeze_every_native_circuit_with_absolute_tolerance(native):
    run, calls = native
    measured = {**EXTRA, 'PF1': -600.0000005, 'PF3': 1e-6}
    result = run(EXTRA, measured)
    assert result.ok and result.verified_free.ok and result.verified_free.gfile.is_file()
    assert result.verified_free.scalars['converged'] is True
    assert_gs_outcome(result, True)
    assert [c[1] for c in calls if c[0] == 'set_coil_currents'] == [INITIAL, EXTRA]
    assert result.scalars['coil_currents_A'] == EXTRA
    assert result.verified_free.scalars['coil_currents_A'] == measured


@pytest.mark.parametrize('setter', ['set_isoflux', 'set_saddles'])
def test_partial_constraint_clear_is_not_reported_as_complete(native, monkeypatch, setter):
    run, calls = native

    def fail(self, points, **kwargs):
        if points is None:
            raise RuntimeError('constraint clear failed')

    monkeypatch.setattr(import_oft().TokaMaker, setter, fail)
    result = run(REFINED, REFINED)
    assert result.ok and not result.verified_free.ok
    assert_gs_outcome(result, None)
    assert result.verified_free.scalars['shape_constraints_cleared'] is False
    assert [c for c in calls if c[0] == 'solve'] == [('solve', 1)]


@pytest.mark.parametrize('method, expected', [('solve', False), ('get_stats', True)])
def test_frozen_exception_preserves_gs_outcome(native, monkeypatch, method, expected):
    run, calls = native
    cls = import_oft().TokaMaker
    original = getattr(cls, method)

    def fail_when_frozen(self):
        value = original(self)
        if self._solve_count == 2:
            raise RuntimeError(f'frozen {method} failed')
        return value

    monkeypatch.setattr(cls, method, fail_when_frozen)
    result = run(REFINED, REFINED)
    verified = result.verified_free
    assert result.ok and result.gfile.is_file()
    assert not verified.ok and verified.gfile is None
    assert verified.error == verified.scalars['error'] == f'frozen {method} failed'
    assert verified.scalars['converged'] is False
    assert verified.scalars['shape_constraints_cleared'] is True
    assert_gs_outcome(result, expected)
    assert [c for c in calls if c[0] == 'solve'] == [('solve', 1), ('solve', 2)]
    assert sum(c[0] == 'save_eqdsk' for c in calls) == 1


@pytest.fixture
def close(tmp_path, monkeypatch):
    eq = solovev_example(resolution=33)
    fit = SimpleNamespace(currents_A=INITIAL, status='accepted', accepted=True)
    monkeypatch.setattr(closure, 'fit_free_boundary_coils', lambda *a, **kw: fit)
    monkeypatch.setattr(closure, 'prepare_tokamaker_inputs', lambda *a: SimpleNamespace(mesh_file=tmp_path/'mesh'))
    monkeypatch.setattr(closure, 'as_equilibrium', lambda *a, **kw: eq)
    monkeypatch.setattr(closure, 'compare_equilibria', lambda *a: {})
    monkeypatch.setattr(closure, '_native_boundary_comparison', lambda *a: {'checked': True})

    def result(currents, verified=None):
        return TokaMakerResult(0, tmp_path, gfile=tmp_path/'gfile',
                               scalars={'coil_currents_A': currents}, verified_free=verified)

    def run(initial=INITIAL, refined=REFINED, measured=REFINED):
        results = iter((result(initial), result(refined, result(measured))))
        monkeypatch.setattr(closure, 'run_tokamaker', lambda *a, **kw: next(results))
        return fixed_to_free(eq, {}, tmp_path/'run', refine_shape=True, verify_refinement=True,
                             fit_options={'current_bounds': BOUNDS}, refinement_options={'x_points': []})

    return run


@pytest.mark.parametrize('bad', [{}, MISSING, {**INITIAL, 'PF2': np.nan}, {**INITIAL, 'PF1': np.inf},
                                 {**INITIAL, 'PF1': np.array(-640.)}])
def test_invalid_forward_current_is_not_zero_drift(close, bad):
    result = close(initial=bad)
    assert result.status == 'currents_changed' and result.current_max_change_A is None
    assert result.refinement_status == result.verification_status == 'converged'


@pytest.mark.parametrize('invalid', [np.array(300.), np.array([300.]), 300+0j, np.complex64(300.)])
def test_closure_preserves_invalid_evidence_on_disk(close, tmp_path, invalid):
    bad = {**REFINED, 'PF2': invalid}
    result = close(initial={**INITIAL, 'PF2': invalid}, refined=bad, measured=bad)
    assert result.status == result.verification_status == 'currents_changed'
    assert result.refinement_status == 'bounds_violated'
    manifest = json.loads((tmp_path/'run'/'closure.json').read_text())
    assert manifest['initial_currents_A'] == manifest['fit']['currents_A'] == INITIAL
    for field in ('realized_currents_A', 'refined_currents_A'):
        assert 'PF2' in manifest[field] and not runner._valid_pf_currents(manifest[field])


@pytest.mark.parametrize('refined, measured, refinement_status', [
    ({}, {}, 'bounds_violated'), (MISSING, MISSING, 'bounds_violated'),
    ({**REFINED, 'PF2': np.nan}, REFINED, 'bounds_violated'),
    ({**REFINED, 'PF2': np.inf}, {**REFINED, 'PF2': np.inf}, 'bounds_violated'),
    ({**REFINED, 'PF2': True}, {**REFINED, 'PF2': True}, 'bounds_violated'),
    ({**REFINED, 'PF2': np.array([300.])}, REFINED, 'bounds_violated'),
    (REFINED, {**REFINED, 'PF2': np.nan}, 'converged'),
    (REFINED, {**REFINED, 'PF2': np.array(300.)}, 'converged'),
    (REFINED, MISSING, 'converged'), (REFINED, {**REFINED, 'PF1': -600.01}, 'converged'),
    (EXTRA, REFINED, 'converged'), (EXTRA, {**EXTRA, 'PF3': .01}, 'converged'),
])
def test_closure_rechecks_even_successful_native_results(close, refined, measured, refinement_status):
    result = close(refined=refined, measured=measured)
    assert result.status == 'converged' and result.refinement_status == refinement_status
    assert result.verification_status == 'currents_changed'
    assert result.verified_comparison == {}


def test_closure_accepts_zero_default_and_tolerated_difference(close):
    result = close({**INITIAL, 'PF3': 0.}, EXTRA, {**EXTRA, 'PF2': 300.0000005})
    assert result.status == result.refinement_status == result.verification_status == 'converged'
    assert result.verified_comparison == {'checked': True}
