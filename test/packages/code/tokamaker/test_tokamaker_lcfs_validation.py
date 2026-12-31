"""Offline checks of the opt-in native export guard using synthetic g-files."""

import hashlib
import json
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tokamaker_fakes import FAKE_NP, make_fake_oft, make_inputs
from vaft.code.tokamaker import (
    TokaMakerConfig,
    collect_tokamaker_evolution_outputs,
    collect_tokamaker_outputs,
    collect_tokamaker_stability_outputs,
    free_boundary,
    outputs,
    run_tokamaker,
    run_tokamaker_evolution,
    run_tokamaker_vertical_stability,
)
from vaft.code.tokamaker.config import TokaMakerEvolutionInputs
from vaft.code.tokamaker.free_boundary import _config_sha
from vaft.code.tokamaker.runner import (
    _LCFSValidationError,
    _save_eqdsk,
    _validate_eqdsk_lcfs,
)
from vaft.data import eqdsk


CHECK = TokaMakerConfig(eqdsk_validate_lcfs=True, eqdsk_nr=4, eqdsk_nz=3)


def _write(path, pp=-12.0, ffp=6.0, **fields):
    data = dict(NW=4, NH=3, SIMAG=-0.75, SIBRY=-0.25, PSIRZ=np.zeros((4, 3)),
                RMAXIS=1.0, RDIM=1.0, ZDIM=1.0, RLEFT=0.5,
                CURRENT=1.0, BCENTR=1.0, RCENTR=1.0, QPSI=np.ones(4), FPOL=np.ones(4),
                PPRIME=[10, 20, 30, pp], FFPRIM=[40, 50, 60, ffp])
    data.update(fields)
    return eqdsk.write_geqdsk(data, path)


def _solver(pp=12.0, f=-2.0, fp=3.0):
    return SimpleNamespace(
        psi_convention=0, psi_bounds=np.array([0.25, 0.75]),
        get_profiles=lambda psi: (psi, [f], [fp], [0.0], [pp]),
    )


def _fake_exports(monkeypatch, *pressures, **options):
    """Write parseable exports with the requested successive PPRIME endpoints."""
    calls, _ = make_fake_oft(monkeypatch, **options)
    fake = sys.modules["OpenFUSIONToolkit.TokaMaker"].TokaMaker
    fake.calls = calls
    solver = _solver()
    fake.psi_bounds, fake.psi_convention = solver.psi_bounds, solver.psi_convention
    fake.get_profiles = staticmethod(solver.get_profiles)
    endpoints = iter(pressures)
    fake.save_eqdsk = lambda self, filename, **kw: _write(filename, next(endpoints))
    return fake


def _valid_exports(fake, *currents):
    """Keep both edge derivatives valid while varying the exported bytes."""
    values = iter(currents)
    fake.save_eqdsk = lambda self, filename, **kw: _write(filename, CURRENT=next(values))


@pytest.fixture
def parsed(monkeypatch):
    # Count collection only. Live validation itself must read the raw file.
    paths = []
    parse = outputs._parse_gfile

    def spy(path):
        paths.append(path)
        return parse(path)

    monkeypatch.setattr(outputs, "_parse_gfile", spy)
    return paths


@pytest.mark.parametrize("cocos,sign", [(2, -1), (7, 1)])
@pytest.mark.parametrize("convention,edge", [(0, 1.0), (1, 0.0)])
@pytest.mark.parametrize("pp,fp,file_pp,file_ffp", [
    (12.0, 3.0, 12.0000005, -5.9999998),  # distinguish the file values from the live sample
    (0.0, 0.0, 0.0, 0.0),
])
def test_save_checks_exact_active_edge_after_untruncated_write(
    tmp_path, monkeypatch, cocos, sign, convention, edge, pp, fp, file_pp, file_ffp
):
    monkeypatch.setitem(sys.modules, "OpenFUSIONToolkit", SimpleNamespace(__version__="26.9.dev412"))
    config = replace(CHECK, eqdsk_cocos=np.int64(cocos), eqdsk_lcfs_pad=np.float32(0.03125),
                     eqdsk_nr=np.int64(4), eqdsk_nz=np.int64(3))
    solver = _solver(pp=pp, fp=fp)
    solver.psi_convention = 1 - convention  # stale parent setting
    solver._tMaker_equil = SimpleNamespace(psi_convention=np.int64(convention))
    path = tmp_path / "g"
    calls = []

    def save(filename, **kwargs):
        assert kwargs["truncate_eq"] is False and kwargs["cocos"] == cocos
        assert (kwargs["nr"], kwargs["nz"], kwargs["lcfs_pad"]) == (4, 3, 0.03125)
        _write(filename, sign * file_pp, sign * file_ffp, SIMAG=sign * 0.75000001, SIBRY=sign * 0.24999999)
        calls.append(path.read_bytes())

    sample = solver.get_profiles

    def profiles(psi):
        np.testing.assert_array_equal(psi, [edge])
        calls.append("profiles")
        return sample(psi)

    solver.save_eqdsk, solver.get_profiles = save, profiles
    digest = _save_eqdsk(solver, path, config, "test")
    assert calls == [path.read_bytes(), "profiles"]
    assert digest == hashlib.sha256(calls[0]).hexdigest()
    assert outputs._usable_gfile(path, require_validation=True, run={"gfile_sha256": digest})
    verdict = json.loads(outputs._lcfs_record(path).read_text())
    assert verdict == {
        "accepted": True,
        "sha256": digest,
        "validation": {
            "oft_version": "26.9.dev412",
            "psi_convention": convention,
            "sample_psi_n": edge,
            "writer_cocos": cocos,
            "truncate_eq": False,
            "nr": 4,
            "nz": 3,
            "lcfs_pad": 0.03125,
            "rtol": 2**-24 + 5e-9,
            "atol": 0.0,
            "comparisons": {
                "SIMAG": {"expected": sign * 0.75, "observed": sign * 0.75000001, "unit": "Wb/rad"},
                "SIBRY": {"expected": sign * 0.25, "observed": sign * 0.24999999, "unit": "Wb/rad"},
                "PPRIME": {"expected": sign * pp, "observed": sign * file_pp, "unit": "Pa/(Wb/rad)"},
                "FFPRIM": {"expected": sign * -2 * fp, "observed": sign * file_ffp, "unit": "(T m)^2/(Wb/rad)"},
            },
        },
    }


def test_identical_overwrite_refreshes_evidence_and_invalidates_on_failure(tmp_path, monkeypatch):
    monkeypatch.delitem(sys.modules, "OpenFUSIONToolkit", raising=False)
    path = tmp_path / "g"
    record = outputs._lcfs_record(path)
    solver = _solver()
    solver.save_eqdsk = lambda filename, **kw: _write(filename)
    digest = _save_eqdsk(solver, path, CHECK, "first")
    first = json.loads(record.read_text())["validation"]
    assert first["oft_version"] == "unknown" and "OpenFUSIONToolkit" not in sys.modules
    assert first["psi_convention"] == 0 and first["sample_psi_n"] == 1.0

    solver.psi_convention = 1
    assert _save_eqdsk(solver, path, CHECK, "second") == digest
    assert json.loads(record.read_text())["validation"] == {
        **first, "psi_convention": 1, "sample_psi_n": 0.0,
    }
    solver.get_profiles = _solver(pp=0).get_profiles
    with pytest.raises(_LCFSValidationError, match="PPRIME"):
        _save_eqdsk(solver, path, CHECK, "rejected")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    assert json.loads(record.read_text()) == {"accepted": False}


def test_nonfinite_evidence_cannot_produce_an_accepted_record(tmp_path):
    path = tmp_path / "g"
    solver = _solver()
    solver.save_eqdsk = lambda filename, **kw: _write(filename)
    with pytest.raises(ValueError):
        _save_eqdsk(solver, path, replace(CHECK, eqdsk_lcfs_pad=np.nan), "test")
    assert json.loads(outputs._lcfs_record(path).read_text()) == {"accepted": False}


def test_disabled_save_needs_no_solver_metadata_or_parsing(tmp_path):
    solver = SimpleNamespace(save_eqdsk=lambda path, **kw: Path(path).write_bytes(b"raw"))
    _save_eqdsk(solver, tmp_path / "g", TokaMakerConfig(), "legacy")
    assert (tmp_path / "g").read_bytes() == b"raw"
    assert not outputs._lcfs_record(tmp_path / "g").exists()


@pytest.mark.parametrize("pp,ffp,bad", [
    (0, 6, ("PPRIME",)), (-12, 0, ("FFPRIM",)), (12, -6, ("PPRIME", "FFPRIM")),
])
def test_rejected_export_reports_each_mismatch_and_keeps_evidence(tmp_path, pp, ffp, bad):
    path = _write(tmp_path / "g", pp, ffp)
    raw = path.read_bytes()
    with pytest.raises(_LCFSValidationError) as caught:
        _validate_eqdsk_lcfs(_solver(), path, CHECK)
    message = str(caught.value)
    for name, expected, observed in (("PPRIME", -12., pp), ("FFPRIM", 6., ffp)):
        assert (f"{name} expected {expected}, observed {float(observed)}" in message) == (name in bad)
    assert str(path) in message and "cocos=2" in message
    assert path.read_bytes() == raw


def test_zero_and_file_roundoff_have_no_absolute_floor(tmp_path):
    path = _write(tmp_path / "g", 0, 0)
    _validate_eqdsk_lcfs(_solver(pp=0, fp=0), path, CHECK)
    with pytest.raises(_LCFSValidationError, match="PPRIME.*FFPRIM"):
        _validate_eqdsk_lcfs(_solver(pp=1e-30, fp=1e-30), path, CHECK)
    _write(path, -12 * (1 + 6.4e-8), 6 * (1 - 6.4e-8))
    _validate_eqdsk_lcfs(_solver(), path, CHECK)
    _write(path, -12 * (1 + 7e-8))
    with pytest.raises(_LCFSValidationError, match="PPRIME"):
        _validate_eqdsk_lcfs(_solver(), path, CHECK)


@pytest.mark.parametrize("fields", [
    {"SIMAG": -0.74}, {"SIBRY": -0.255},  # 1% truncated
    {"SIMAG": -0.25}, {"SIBRY": np.inf},
])
def test_requires_full_axis_to_boundary_flux(tmp_path, fields):
    with pytest.raises(_LCFSValidationError):
        _validate_eqdsk_lcfs(_solver(), _write(tmp_path / "g", **fields), CHECK)


@pytest.mark.parametrize("nr,nz", [(5, 3), (4, 4)])
def test_rejects_wrong_grid(tmp_path, nr, nz):
    with pytest.raises(_LCFSValidationError, match="NW/NH"):
        _validate_eqdsk_lcfs(_solver(), _write(tmp_path / "g"),
                             replace(CHECK, eqdsk_nr=nr, eqdsk_nz=nz))


@pytest.mark.parametrize("field,value", [
    ("FFPRIM", [6.0]), ("PPRIME", [[1., 2., 3., -12.]]), ("FFPRIM", [0, 0, 0, np.nan]),
])
def test_invalid_parsed_profile_shape_or_values(tmp_path, monkeypatch, field, value):
    path = _write(tmp_path / "g")
    data = eqdsk.read_geqdsk(path)
    data[field] = value
    monkeypatch.setattr(eqdsk, "read_geqdsk", lambda path: data)
    with pytest.raises(_LCFSValidationError, match=field):
        _validate_eqdsk_lcfs(_solver(), path, CHECK)


@pytest.mark.parametrize("profile", [[1, 2, 3], [1, 2, 3, np.nan]])
def test_missing_edge_cannot_borrow_zero_from_psirz(tmp_path, profile):
    # The general reader tokenizes the whole body, so a short or NaN record
    # can otherwise pull the first grid value into the last profile slot.
    path = _write(tmp_path / "g", PPRIME=profile, RBBBS=[0.0], ZBBBS=[0.0])
    with pytest.raises(_LCFSValidationError, match="PPRIME"):
        _validate_eqdsk_lcfs(_solver(pp=0), path, CHECK)


@pytest.mark.parametrize("overrides", [
    {"psi_convention": 2}, {"_tMaker_equil": None},
    {"_tMaker_equil": SimpleNamespace(psi_convention=-1)},
    {"psi_bounds": [0.25]}, {"psi_bounds": [0.75, 0.75]}, {"psi_bounds": [np.nan, 0.75]},
    {"get_profiles": None}, {"get_profiles": lambda psi: (psi,)},
    {"get_profiles": lambda psi: ([0.999999999], [-2], [3], [0], [12])},
    {"get_profiles": lambda psi: (psi, [-2], [3], [0], [[12]])},
    {"get_profiles": lambda psi: (psi, [-2], [3], [np.nan], [12])},
    {"get_profiles": lambda psi: (psi, [-2], [np.inf], [0], [12])},
])
def test_unavailable_or_malformed_live_state_fails_closed(tmp_path, overrides):
    solver = _solver()
    vars(solver).update(overrides)
    with pytest.raises(_LCFSValidationError):
        _validate_eqdsk_lcfs(solver, _write(tmp_path / "g"), CHECK)


def test_unsupported_writer_and_unreadable_output(tmp_path):
    path = tmp_path / "g"
    with pytest.raises(_LCFSValidationError, match="unsupported OFT cocos"):
        _validate_eqdsk_lcfs(_solver(), path, replace(CHECK, eqdsk_cocos=11))
    path.write_bytes(b"incomplete")
    with pytest.raises(_LCFSValidationError, match="LCFS validation failed"):
        _validate_eqdsk_lcfs(_solver(), path, CHECK)


@pytest.mark.parametrize("evolve", [False, True])
def test_validation_failure_after_convergence_preserves_raw_file(tmp_path, monkeypatch, evolve):
    calls, _ = make_fake_oft(monkeypatch)
    fake = sys.modules["OpenFUSIONToolkit.TokaMaker"].TokaMaker
    solver = _solver()
    fake.psi_bounds, fake.psi_convention = solver.psi_bounds, solver.psi_convention
    fake.get_profiles = staticmethod(solver.get_profiles)
    raw = {}

    def save(self, filename, **kwargs):
        path = _write(filename, 0, 0)
        raw[path] = path.read_bytes()

    fake.save_eqdsk = save
    inputs = make_inputs(tmp_path)
    if evolve:
        evolution = TokaMakerEvolutionInputs(inputs, (inputs.time,), {}, [51000.])
        result = run_tokamaker_evolution(evolution, replace(CHECK, include_vessel=True))
        assert result.steps[0].converged and result.gfiles == ()
        assert result.steps[0].gfile is None and result.ods is None
    else:
        result = run_tokamaker(inputs, CHECK)
        assert result.scalars["converged"] is True
        assert result.gfile is None and result.geqdsk == () and result.ods is None
    assert not result.ok and "PPRIME" in result.error and "FFPRIM" in result.error
    assert calls[-1][0] == "reset"
    assert len(raw) == 1 and all(path.read_bytes() == data for path, data in raw.items())


def test_evolution_cannot_accept_a_failed_native_write(tmp_path, monkeypatch):
    calls, _ = make_fake_oft(monkeypatch)
    fake = sys.modules["OpenFUSIONToolkit.TokaMaker"].TokaMaker

    def save(self, filename, **kwargs):
        Path(filename).write_bytes(b"partial")
        raise ValueError("native write failed")

    fake.save_eqdsk = save
    evolution = TokaMakerEvolutionInputs(make_inputs(tmp_path), (0.1, 0.2), {}, [1., 2.])
    config = replace(CHECK, include_vessel=True, evolve_on_failure="stop")
    result = run_tokamaker_evolution(evolution, config)
    assert not result.ok and "native write failed" in result.error
    assert len(result.steps) == 1 and result.steps[0].converged
    assert result.gfiles == () and (tmp_path / "g039915.00100").read_bytes() == b"partial"
    assert calls[-1][0] == "reset"


def test_scan_key_preserves_legacy_hash_only_when_disabled(tmp_path):
    config = TokaMakerConfig(workdir=tmp_path, coil_currents={"PF1": -5.0})
    legacy = asdict(config)
    assert legacy.pop("eqdsk_validate_lcfs") is False
    payload = json.dumps(legacy, sort_keys=True, separators=(",", ":"), default=str)
    old_hash = hashlib.sha256(payload.encode()).hexdigest()
    assert _config_sha(config) == old_hash
    assert _config_sha(replace(config, eqdsk_validate_lcfs=True)) != old_hash


def test_rejected_file_never_reaches_parser_even_without_error_text(tmp_path, monkeypatch, parsed):
    _fake_exports(monkeypatch, 0)
    result = run_tokamaker(make_inputs(tmp_path), CHECK)
    raw = tmp_path / "g039915.00325"
    assert not result.ok and eqdsk.read_geqdsk(raw)["PPRIME"][-1] == 0
    payload = json.loads(result.stats_file.read_text())
    payload.pop("error")
    result.stats_file.write_text(json.dumps(payload))
    for config in (None, CHECK, TokaMakerConfig()):
        loaded = collect_tokamaker_outputs(tmp_path, config)
        assert loaded.scalars["converged"] and loaded.scalars["Ip"] == 51000
        assert loaded.gfile is None and loaded.geqdsk == () and loaded.ods is None
    assert not parsed


def test_reused_directory_tracks_exact_export_and_same_name_rewrites(tmp_path, monkeypatch, parsed):
    _fake_exports(monkeypatch, 0, -12, 0, -12, 0, 0)
    inputs = make_inputs(tmp_path)
    assert not run_tokamaker(replace(inputs, time=0.5), CHECK).ok
    path = tmp_path / "g039915.00325"
    for accepted in (True, False, True, False):
        parsed.clear()
        result = run_tokamaker(inputs, CHECK)
        assert result.ok is accepted
        for item in (result, collect_tokamaker_outputs(tmp_path), collect_tokamaker_outputs(tmp_path, CHECK)):
            if accepted:
                assert item.gfile == path and len(item.geqdsk) == 1 and item.ods is not None
            else:
                assert item.gfile is None and not item.geqdsk and item.ods is None
        assert parsed == ([path] * 3 if accepted else [])

    # An unchecked overwrite is usable in legacy mode only.
    assert run_tokamaker(inputs, TokaMakerConfig()).gfile == path
    assert not outputs._lcfs_record(path).exists()
    assert collect_tokamaker_outputs(tmp_path).gfile == path
    assert collect_tokamaker_outputs(tmp_path, CHECK).gfile is None
    parsed.clear()
    make_fake_oft(monkeypatch, solve_error="GS failed")
    failed = run_tokamaker(inputs, CHECK)
    assert not failed.ok and not failed.scalars["converged"]
    assert collect_tokamaker_outputs(tmp_path).gfile is None and not parsed


@pytest.mark.parametrize("record", [
    {"converged": True, "error": "source diagnostic unavailable"},
    {"converged": False},
])
def test_failed_legacy_static_run_skips_stale_gfile(tmp_path, parsed, record):
    path = _write(tmp_path / "g039915.00325")
    raw = path.read_bytes()
    sidecar = tmp_path / "tokamaker_result.json"
    sidecar.write_text(json.dumps({**record, "stats": {"Ip": 51000}}))

    result = collect_tokamaker_outputs(tmp_path)

    assert not parsed
    assert result.gfile is None and result.geqdsk == () and result.ods is None
    assert result.scalars == {**record, "Ip": 51000}
    assert path.read_bytes() == raw


@pytest.mark.parametrize("record", [None, {"converged": True, "error": ""}])
def test_legacy_discovery_and_unrecorded_validation(tmp_path, parsed, record):
    path = _write(tmp_path / "g039915.00325")
    if record is not None:
        (tmp_path / "tokamaker_result.json").write_text(json.dumps(record))
    result = collect_tokamaker_outputs(tmp_path)
    assert result.gfile == path and len(result.geqdsk) == 1 and result.ods is not None
    assert collect_tokamaker_outputs(tmp_path, CHECK).gfile is None
    assert parsed == [path]


def test_accepted_verdict_cannot_cover_a_replaced_file_or_noop_write(tmp_path, monkeypatch, parsed):
    fake = _fake_exports(monkeypatch, -12)
    inputs = make_inputs(tmp_path)
    path = run_tokamaker(inputs, CHECK).gfile
    parsed.clear()
    _write(path, 0)
    assert collect_tokamaker_outputs(tmp_path).gfile is None
    assert collect_tokamaker_outputs(tmp_path, CHECK).gfile is None

    # Even if the old bytes satisfy the next solver, it must actually export.
    _write(path, -12)
    raw = path.read_bytes()
    fake.save_eqdsk = lambda *args, **kw: None
    failed = run_tokamaker(inputs, CHECK)
    assert not failed.ok and failed.scalars["converged"]
    assert path.read_bytes() == raw and not parsed
    assert json.loads(outputs._lcfs_record(path).read_text()) == {"accepted": False}
    assert collect_tokamaker_outputs(tmp_path).gfile is None


def test_legacy_accepted_verdict_still_requires_matching_run_digest(tmp_path):
    path = _write(tmp_path / "g")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    outputs._lcfs_record(path).write_text(json.dumps({"accepted": True, "sha256": digest}))
    assert outputs._usable_gfile(path, require_validation=True, run={"gfile_sha256": digest})
    assert not outputs._usable_gfile(path, require_validation=True, run={"gfile_sha256": "0" * 64})


@pytest.mark.parametrize("field,value", [
    ("validation", None), ("validation", []), ("validation", {}),
    ("validation.oft_version", " "), ("validation.nr", 1), ("validation.nz", 3.0),
    ("validation.lcfs_pad", ...), ("validation.lcfs_pad", float("inf")),
    ("validation.psi_convention", False), ("validation.psi_convention", 1),
    ("validation.psi_convention", 2), ("validation.sample_psi_n", True),
    ("validation.sample_psi_n", 0.999999999), ("validation.writer_cocos", 11),
    ("validation.writer_cocos", 2.0), ("validation.truncate_eq", True),
    ("validation.truncate_eq", 0), ("validation.rtol", ...), ("validation.rtol", -1),
    ("validation.rtol", 1e-7), ("validation.rtol", float("nan")),
    ("validation.atol", False), ("validation.atol", 1e-30), ("validation.atol", -1),
    ("validation.comparisons", []), ("validation.comparisons.SIMAG", ...),
    ("validation.comparisons.SIBRY", None), ("validation.comparisons.PPRIME.expected", ...),
    ("validation.comparisons.PPRIME.observed", "-12"),
    ("validation.comparisons.FFPRIM.expected", 10**400),
    ("validation.comparisons.SIBRY.observed", float("nan")),
    ("validation.comparisons.SIMAG.expected", float("-inf")),
])
def test_malformed_validation_blocks_collection(tmp_path, monkeypatch, parsed, field, value):
    _fake_exports(monkeypatch, -12)
    result = run_tokamaker(make_inputs(tmp_path), CHECK)
    record = outputs._lcfs_record(result.gfile)
    verdict = json.loads(record.read_text())
    parent = verdict
    *keys, leaf = field.split(".")
    for key in keys:
        parent = parent[key]
    if value is ...:
        del parent[leaf]
    else:
        parent[leaf] = value
    record.write_text(json.dumps(verdict))
    parsed.clear()
    assert collect_tokamaker_outputs(tmp_path).gfile is None
    assert not parsed


def _duplicate_verdict_key(record, damage):
    """Prepend a contradictory duplicate that a last-value-wins reader would hide."""
    verdict = json.loads(record.read_text())
    text = json.dumps(verdict)
    if damage == "accepted":
        text = '{"accepted": false, ' + text[1:]
    elif damage == "pprime":
        assert verdict["validation"]["comparisons"]["PPRIME"]["observed"] == -12
        text = text.replace('"PPRIME": {', '"PPRIME": {"observed": 0, ', 1)
    assert damage is None or text != json.dumps(verdict)
    # The later valid value still wins under plain json.loads.
    assert json.loads(text) == verdict
    record.write_text(text)


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("damage", [None, "accepted", "pprime"])
def test_duplicate_verdict_keys_block_collection(tmp_path, monkeypatch, parsed, vertical, damage):
    _valid_exports(_fake_exports(monkeypatch), 10000)
    inputs = make_inputs(tmp_path)
    if vertical:
        cfg = replace(CHECK, include_vessel=True)
        result = run_tokamaker_vertical_stability(inputs, cfg)
        collect = collect_tokamaker_stability_outputs
    else:
        cfg = CHECK
        result = run_tokamaker(inputs, cfg)
        collect = collect_tokamaker_outputs
    assert result.ok and result.gfile is not None
    path = result.gfile
    _duplicate_verdict_key(outputs._lcfs_record(path), damage)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert outputs._usable_gfile(path, True, {"gfile_sha256": digest}) is (damage is None)
    parsed.clear()
    assert collect(tmp_path, cfg).gfile == (path if damage is None else None)
    # Stability collection never parses; static parses only accepted bytes.
    assert parsed == ([path] if damage is None and not vertical else [])


def _write_run_sidecar(path, text, duplicate):
    """Write the ambiguous text, or the single reading plain json.loads gives it."""
    plain = json.dumps(json.loads(text))
    assert plain != text
    path.write_text(text if duplicate else plain)


@pytest.mark.parametrize("duplicate", [False, True])
@pytest.mark.parametrize("text", [
    '{"converged": false, "converged": true, "stats": {"Ip": 51000}}',
    '{"converged": true, "gfile": null, "gfile": "g039915.00325"}',
    '{"converged": true, "stats": {"Ip": 0, "Ip": 51000}}',
])
def test_duplicate_run_static_sidecar_blocks_legacy_discovery(tmp_path, parsed, text, duplicate):
    path = _write(tmp_path / "g039915.00325")
    sidecar = tmp_path / outputs.SIDECAR_NAME
    _write_run_sidecar(sidecar, text, duplicate)
    if duplicate:
        with pytest.raises(outputs._DuplicateJSONKeyError):
            outputs.parse_stats_sidecar(sidecar)
    for config in (None, TokaMakerConfig()):
        result = collect_tokamaker_outputs(tmp_path, config)
        if duplicate:
            assert list(result.scalars) == ["_parse_error"]
            assert "duplicate JSON key" in result.scalars["_parse_error"]
            assert result.gfile is None and result.geqdsk == () and result.ods is None
        else:
            assert result.scalars["converged"] is True and result.gfile == path
    assert parsed == ([] if duplicate else [path, path])


_STEP = '"index": 0, "time": 0.1, "converged": true, "gfile": "g039915.00100"'


@pytest.mark.parametrize("duplicate", [False, True])
@pytest.mark.parametrize("text", [
    '{"times": [0.1], "steps": [{"time": 0.2, ' + _STEP + '}]}',
    '{"times": [0.1], "steps": [{"gfile": null, ' + _STEP + '}]}',
    '{"times": [0.2], "times": [0.1], "steps": [{' + _STEP + '}]}',
])
def test_duplicate_run_evolution_sidecar_reaches_no_merge(tmp_path, monkeypatch, text, duplicate):
    path = _write(tmp_path / "g039915.00100")
    merges = []

    def merge(paths, times):
        merges.append((paths, times))
        return None, ""

    monkeypatch.setattr(outputs, "_merge_equilibrium", merge)
    _write_run_sidecar(tmp_path / outputs.EVOLUTION_SIDECAR_NAME, text, duplicate)
    result = collect_tokamaker_evolution_outputs(tmp_path)
    if duplicate:
        assert "duplicate JSON key" in result.scalars["_parse_error"]
        assert result.steps == () and result.times == () and result.gfiles == ()
        assert result.scalars["n_steps"] == 0 and result.scalars["vacuum"] is False
        assert merges == [((), ())]
    else:
        assert "_parse_error" not in result.scalars
        assert result.times == (0.1,) and result.gfiles == (path,)
        assert merges == [((path,), (0.1,))]


@pytest.mark.parametrize("duplicate", [False, True])
@pytest.mark.parametrize("text", [
    '{"vertical": {"gs_converged": false, "gs_converged": true, "gamma_s": -1.0}}',
    '{"vertical": {"gamma_s": 1.0, "gamma_s": -1.0}, "wall": {"tau_wall_s": [0.01]}}',
    '{"vertical": {"gfile": null, "gfile": "g039915.00325", "gamma_s": -1.0}}',
])
def test_duplicate_run_stability_sidecar_blocks_legacy_discovery(tmp_path, text, duplicate):
    path = _write(tmp_path / "g039915.00325")
    _write_run_sidecar(tmp_path / outputs.STABILITY_SIDECAR_NAME, text, duplicate)
    for config in (None, TokaMakerConfig()):
        result = collect_tokamaker_stability_outputs(tmp_path, config)
        if duplicate:
            assert list(result.scalars) == ["_parse_error"]
            assert "duplicate JSON key" in result.scalars["_parse_error"]
            assert result.gfile is None and result.gamma_s is None and result.tau_wall_s == ()
        else:
            assert "_parse_error" not in result.scalars and result.gfile == path
            assert result.gamma_s == -1.0 and result.scalars["stable"] is True


@pytest.mark.parametrize("collect,name", [
    (collect_tokamaker_outputs, outputs.SIDECAR_NAME),
    (collect_tokamaker_stability_outputs, outputs.STABILITY_SIDECAR_NAME),
])
def test_duplicate_run_check_keeps_other_malformed_sidecars_best_effort(tmp_path, collect, name):
    path = _write(tmp_path / "g039915.00325")
    (tmp_path / name).write_text('{"converged": true,')
    result = collect(tmp_path)
    assert list(result.scalars) == ["_parse_error"]
    assert "duplicate JSON key" not in result.scalars["_parse_error"]
    assert result.gfile == path


def _replay(path, validation):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    outputs._lcfs_record(path).write_text(json.dumps({
        "accepted": True, "sha256": digest, "validation": validation,
    }))
    return outputs._usable_gfile(path, require_validation=True, run={"gfile_sha256": digest})


def test_replay_honors_stricter_recorded_tolerance(tmp_path):
    path = _write(tmp_path / "g", pp=-12.0000005)
    validation = _validate_eqdsk_lcfs(_solver(), path, CHECK)
    validation["rtol"] = 5e-8
    assert _replay(path, validation)
    validation["rtol"] = 4e-8
    assert not _replay(path, validation)


@pytest.mark.parametrize("name", ["SIMAG", "SIBRY", "PPRIME", "FFPRIM"])
@pytest.mark.parametrize("damage", [
    {"unit": "wrong"}, {"observed": 0}, {"expected": 0, "observed": 1e-30},
    {"expected": 1e-30, "observed": 0}, {"expected": 0, "observed": False},
])
def test_replay_checks_each_comparison(tmp_path, name, damage):
    path = _write(tmp_path / "g")
    validation = _validate_eqdsk_lcfs(_solver(), path, CHECK)
    validation["comparisons"][name].update(damage)
    assert not _replay(path, validation)


@pytest.mark.parametrize("field", ["expected", "observed"])
def test_replay_rejects_zero_span_even_within_roundoff(tmp_path, field):
    path = _write(tmp_path / "g")
    validation = _validate_eqdsk_lcfs(_solver(), path, CHECK)
    boundary = validation["comparisons"]["SIBRY"]
    boundary.update(expected=-0.75000001, observed=-0.75000001)
    boundary[field] = -0.75
    assert not _replay(path, validation)


@pytest.mark.parametrize("stability_first", [False, True])
@pytest.mark.parametrize("current", [10000, 20000])
def test_checked_static_and_vertical_share_only_identical_bytes(
    tmp_path, monkeypatch, parsed, stability_first, current
):
    _valid_exports(_fake_exports(monkeypatch), 10000, current)
    inputs = make_inputs(tmp_path)
    cfg = replace(CHECK, include_vessel=True)
    first, second = run_tokamaker, run_tokamaker_vertical_stability
    if stability_first:
        first, second = second, first
    original = first(inputs, cfg)
    assert original.ok
    raw = original.gfile.read_bytes()
    replacement = second(inputs, cfg)
    assert replacement.ok and replacement.gfile == original.gfile
    identical = current == 10000
    assert (replacement.gfile.read_bytes() == raw) is identical
    parsed.clear()

    static = collect_tokamaker_outputs(tmp_path)
    vertical = collect_tokamaker_stability_outputs(tmp_path)
    assert static.scalars["converged"] and static.scalars["Ip"] == 51000
    assert vertical.scalars["gs_converged"] and vertical.gamma_s == 50
    assert vertical.gfile == (original.gfile if identical or not stability_first else None)
    if identical or stability_first:
        assert parsed == [static.gfile] and static.geqdsk[0]["CURRENT"] == current
    else:
        assert not parsed and static.gfile is None and not static.geqdsk and static.ods is None


@pytest.mark.parametrize("pp,ffp", [(-12.0, 6.0), (0.0, 0.0)])
def test_gpec_preparation_preserves_reloaded_checked_export(tmp_path, monkeypatch, pp, ffp):
    """Check input file consistency only. This predicts no response and validates no arbitrary paths."""
    from vaft.code import gpec

    monkeypatch.delenv(gpec.GPEC_HOME_ENV, raising=False)
    fake = _fake_exports(monkeypatch, pp)
    if pp == 0:
        # Both the live sample and the export have genuinely flat edge profiles.
        fake.get_profiles = staticmethod(_solver(pp=0, fp=0).get_profiles)
        fake.save_eqdsk = lambda self, filename, **kw: _write(filename, 0, 0)

    source = tmp_path / "tokamaker"
    source.mkdir()
    inputs = make_inputs(source)
    run = run_tokamaker(inputs, CHECK)
    assert run.ok and run.gfile is not None
    raw = run.gfile.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    assert run.scalars["gfile_sha256"] == digest
    loaded = collect_tokamaker_outputs(source, CHECK)
    assert loaded.gfile == run.gfile and len(loaded.geqdsk) == 1

    case = gpec.GPECCaseInputs(
        shot=inputs.shot, time_ms=round(inputs.time * 1000),
        geqdsk=loaded.gfile, workdir=tmp_path / "gpec",
    )
    prepared = gpec.prepare_gpec_suite_case(
        case, gpec.GPECSuiteConfig(modules=("dcon",), modes=(1,)),
    )
    assert prepared.ok and prepared.input_equilibrium_sha256 == digest
    record, = prepared.records
    assert (record.module, record.mode, record.status) == ("dcon", 1, "prepared")
    assert loaded.gfile.read_bytes() == raw

    staged = record.workdir / loaded.gfile.name
    header, payload = staged.read_bytes().split(b"\n", 1)
    assert header[26:40] == b"  39915  325ms"
    assert header[52:60] == b"   4   3"
    assert payload == raw.split(b"\n", 1)[1]
    data = eqdsk.read_geqdsk(staged)
    assert (data["PPRIME"][-1], data["FFPRIM"][-1], data["CURRENT"]) == (pp, ffp, 1.0)


@pytest.mark.parametrize("digest", [None, 123, [], "broken", "0" * 64, "missing"])
def test_checked_run_requires_its_own_digest(tmp_path, monkeypatch, parsed, digest):
    _fake_exports(monkeypatch, -12)
    result = run_tokamaker(make_inputs(tmp_path), CHECK)
    raw = result.gfile.read_bytes()
    payload = json.loads(result.stats_file.read_text())
    assert payload.pop("gfile_sha256") == hashlib.sha256(raw).hexdigest()
    if digest != "missing":
        payload["gfile_sha256"] = digest
    result.stats_file.write_text(json.dumps(payload))
    parsed.clear()
    loaded = collect_tokamaker_outputs(tmp_path, TokaMakerConfig())
    assert loaded.gfile is None and not parsed and loaded.scalars["converged"]
    assert result.gfile.read_bytes() == raw and json.loads(result.stats_file.read_text()) == payload


def _frozen_case(tmp_path, monkeypatch, *pressures):
    from vaft.code.tokamaker import refinement

    fake = _fake_exports(monkeypatch, *pressures)
    fake.set_isoflux = fake.set_saddles = lambda self, points: None
    monkeypatch.setattr(refinement, "apply_shape_refinement", lambda *args: {})
    inputs = make_inputs(tmp_path)
    options = dict(refinement=SimpleNamespace(reference_currents_A=inputs.coil_currents),
                   verify_refinement=True)
    return fake, inputs, options


def test_checked_frozen_export_has_its_own_digest(tmp_path, monkeypatch, parsed):
    fake, inputs, options = _frozen_case(tmp_path, monkeypatch)
    _valid_exports(fake, 10000, 15000, 20000)
    primary = run_tokamaker(inputs, CHECK, **options)
    frozen = primary.verified_free
    assert primary.ok and frozen.ok and frozen.geqdsk[0]["CURRENT"] == 15000
    other = run_tokamaker_vertical_stability(
        replace(inputs, workdir=frozen.workdir), replace(CHECK, include_vessel=True)
    )
    assert other.ok and other.gfile == frozen.gfile
    parsed.clear()
    loaded = collect_tokamaker_outputs(frozen.workdir)
    assert loaded.scalars["converged"] and loaded.gfile is None and not parsed
    assert collect_tokamaker_outputs(tmp_path).geqdsk[0]["CURRENT"] == 10000


def test_frozen_verdict_is_independent_and_not_reused(tmp_path, monkeypatch, parsed):
    _, inputs, options = _frozen_case(tmp_path, monkeypatch, -12, 0, -12, -12, -12, 0)
    primary = run_tokamaker(inputs, CHECK, **options)
    frozen = primary.verified_free
    assert primary.ok and not frozen.ok and frozen.scalars["converged"]
    assert "PPRIME" in frozen.error and frozen.scalars["Ip"] == 51000
    assert frozen.gfile is None and not frozen.geqdsk and frozen.ods is None
    assert (frozen.workdir / primary.gfile.name).is_file()
    for config in (None, CHECK):
        assert collect_tokamaker_outputs(frozen.workdir, config).gfile is None
    assert parsed == [primary.gfile]
    evidence = {path: path.read_bytes() for path in frozen.workdir.iterdir()}
    repeated = run_tokamaker(inputs, CHECK, **options)
    assert repeated.ok and not repeated.verified_free.ok
    assert repeated.verified_free.gfile is None and repeated.verified_free.ods is None
    assert {path: path.read_bytes() for path in frozen.workdir.iterdir()} == evidence
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    rerun = run_tokamaker(replace(inputs, workdir=fresh), CHECK, **options)
    assert rerun.verified_free.ok and rerun.verified_free.ods is not None
    failed = run_tokamaker(inputs, CHECK, **options)
    assert not failed.ok and failed.verified_free is None


@pytest.mark.parametrize("enabled", [False, True])
def test_frozen_directory_conflict_preserves_prior_evidence(tmp_path, monkeypatch, parsed, enabled):
    _, inputs, options = _frozen_case(tmp_path, monkeypatch, -12, -12)
    directory = tmp_path / "verified_free"
    directory.mkdir()
    prior = _write(directory / "g039915.00325", CURRENT=12345.)
    (directory / "tokamaker_result.json").write_text(json.dumps(
        {"converged": True, "gfile": prior.name, "stats": {"Ip": 12345.}}))
    if enabled:
        outputs._lcfs_record(prior).write_text(json.dumps(
            {"accepted": True, "sha256": hashlib.sha256(prior.read_bytes()).hexdigest()}))
    evidence = {path: path.read_bytes() for path in directory.iterdir()}

    primary = run_tokamaker(inputs, replace(CHECK, eqdsk_validate_lcfs=enabled), **options)
    assert primary.ok and not primary.error and primary.ods is not None
    frozen = primary.verified_free
    assert frozen.returncode == 1 and "verified_free" in frozen.error
    assert frozen.stats_file is None and "Ip" not in frozen.scalars
    assert frozen.gfile is None and not frozen.geqdsk and frozen.ods is None
    assert parsed == [primary.gfile]
    assert {path: path.read_bytes() for path in directory.iterdir()} == evidence


def test_frozen_pf_drift_fails_before_export(tmp_path, monkeypatch, parsed):
    fake, inputs, options = _frozen_case(tmp_path, monkeypatch, -12)
    currents = iter([inputs.coil_currents, dict(inputs.coil_currents, PF1=-639.)])
    fake.get_coil_currents = lambda self: (next(currents), np.zeros(4))
    primary = run_tokamaker(inputs, CHECK, **options)
    assert primary.ok and not primary.error and primary.ods is not None
    frozen = primary.verified_free
    assert not frozen.ok and "PF currents changed" in frozen.error
    assert frozen.scalars["converged"] is False
    assert frozen.gfile is None and not frozen.geqdsk and frozen.ods is None
    assert not (frozen.workdir / primary.gfile.name).exists()
    assert parsed == [primary.gfile]


@pytest.mark.parametrize("failure", ["gs", "validation", "eigenvalue"])
def test_stability_retains_gs_status_independently(tmp_path, monkeypatch, failure):
    _fake_exports(monkeypatch, 0 if failure == "validation" else -12,
                  solve_error="GS failed" if failure == "gs" else None,
                  eig_td_vals=[[0., 0.]])
    cfg = replace(CHECK, include_vessel=True)
    result = run_tokamaker_vertical_stability(make_inputs(tmp_path), cfg)
    assert not result.ok
    vertical = json.loads(result.stats_file.read_text())["vertical"]
    assert vertical["converged"] is False
    for item in (result, collect_tokamaker_stability_outputs(tmp_path),
                 collect_tokamaker_stability_outputs(tmp_path, cfg)):
        assert item.scalars["gs_converged"] is (failure != "gs")
        assert (item.gfile is not None) is (failure == "eigenvalue")


def test_evolution_reload_skips_rejections_including_later_overwrite(tmp_path, monkeypatch, parsed):
    _fake_exports(monkeypatch, -12, 0, 0)
    base = make_inputs(tmp_path, time=0.1)
    evolution = TokaMakerEvolutionInputs(base, (0.1, 0.2), {}, [1., 2.])
    cfg = replace(CHECK, include_vessel=True)
    result = run_tokamaker_evolution(evolution, cfg)
    assert not result.ok
    for item in (result, collect_tokamaker_evolution_outputs(tmp_path),
                 collect_tokamaker_evolution_outputs(tmp_path, cfg)):
        assert all(step.converged for step in item.steps)
        assert item.gfiles == (tmp_path / "g039915.00100",)
        assert item.steps[1].gfile is None
    # A different producer overwrites the previously accepted slice.
    assert not run_tokamaker_vertical_stability(base, cfg).ok
    assert collect_tokamaker_evolution_outputs(tmp_path).gfiles == ()
    assert collect_tokamaker_outputs(tmp_path).gfile is None and not parsed


def test_evolution_keeps_flux_and_time_after_lcfs_rejection(tmp_path, monkeypatch):
    fake = _fake_exports(monkeypatch, -12, 0, -12)
    base = make_inputs(tmp_path, time=0.1)
    evolution = TokaMakerEvolutionInputs(base, (0.1, 0.2, 0.5), {}, [1., 2., 3.])
    cfg = replace(CHECK, include_vessel=True, evolve_eddy=True, evolve_on_failure="continue")
    result = run_tokamaker_evolution(evolution, cfg)

    first, middle, third = result.steps
    assert not result.ok and result.scalars["n_failed"] == 0
    assert all(step.converged for step in result.steps)
    assert not first.error and not third.error
    assert "PPRIME" in middle.error and result.error == middle.error
    assert middle.stats["Ip"] == 51000 and middle.vessel_currents_A == {"W1": 500.}
    assert middle.gfile is None
    assert result.gfiles == (first.gfile, third.gfile) == (
        tmp_path / "g039915.00100", tmp_path / "g039915.00500",
    )

    # The fake stamps get_psi(False) with the solve number. Ignore final eddy cleanup.
    events = [call for call in fake.calls if call[0] in ("init_psi", "solve", "set_psi", "set_psi_dt")
              and not (call[0] == "set_psi_dt" and call[2] < 0)]
    assert [call[0] for call in events] == [
        "init_psi", "solve", "set_psi_dt", "solve", "set_psi_dt", "solve",
    ]
    np.testing.assert_array_equal(events[2][1], np.full(FAKE_NP, 1.))
    np.testing.assert_array_equal(events[4][1], np.full(FAKE_NP, 2.))
    assert (events[2][2], events[4][2]) == pytest.approx((0.1, 0.3))


def test_failed_evolution_readback_preserves_gs_status(tmp_path, monkeypatch):
    fake = _fake_exports(monkeypatch)

    def fail_readback(self, normalized):
        raise RuntimeError("no flux")

    fake.get_psi = fail_readback
    evolution = TokaMakerEvolutionInputs(make_inputs(tmp_path), (0.1,), {}, [1.])
    result = run_tokamaker_evolution(evolution, replace(CHECK, include_vessel=True))
    assert not result.ok and result.steps[0].converged and result.gfiles == ()
    assert result.error == "no flux" and result.scalars["n_failed"] == 0


def test_checked_evolution_merges_only_unchanged_slices(tmp_path, monkeypatch):
    _valid_exports(_fake_exports(monkeypatch), 10000, 15000, 20000)
    base = make_inputs(tmp_path, time=0.1)
    cfg = replace(CHECK, include_vessel=True)
    evolution = TokaMakerEvolutionInputs(base, (0.1, 0.2), {}, [1., 2.])
    result = run_tokamaker_evolution(evolution, cfg)
    assert result.ok and len(result.gfiles) == 2
    replacement = run_tokamaker_vertical_stability(base, cfg)
    assert replacement.ok and replacement.gfile == result.gfiles[0]
    merges = []

    def merge(paths, times):
        merges.append((paths, times))
        return None, ""

    monkeypatch.setattr(outputs, "_merge_equilibrium", merge)
    loaded = collect_tokamaker_evolution_outputs(tmp_path)
    assert all(step.converged and step.stats["Ip"] == 51000 for step in loaded.steps)
    assert loaded.steps[0].gfile is None and loaded.gfiles == result.gfiles[1:]
    assert merges == [(result.gfiles[1:], (0.2,))]
    assert collect_tokamaker_stability_outputs(tmp_path).gfile == replacement.gfile


def test_checked_evolution_rechecks_before_first_merge(tmp_path, monkeypatch):
    fake = _fake_exports(monkeypatch)
    _valid_exports(fake, 10000, 20000)
    cfg = replace(CHECK, include_vessel=True)
    path = tmp_path / "g039915.00100"
    original = []

    def replace_before_merge(self):
        original.append(hashlib.sha256(path.read_bytes()).hexdigest())
        _save_eqdsk(self, path, cfg, "another checked export")

    fake.reset = replace_before_merge
    evolution = TokaMakerEvolutionInputs(make_inputs(tmp_path), (0.1,), {}, [1.])
    result = run_tokamaker_evolution(evolution, cfg)
    assert not result.ok and result.steps[0].converged and result.steps[0].gfile is None
    assert not result.gfiles and result.ods is None and result.scalars["n_failed"] == 0
    step, = json.loads(result.sidecar_file.read_text())["steps"]
    assert step["gfile"] == path.name and step["gfile_sha256"] == original[0]
    assert eqdsk.read_geqdsk(path)["CURRENT"] == 20000
    assert not collect_tokamaker_evolution_outputs(tmp_path).gfiles


def _scan(tmp_path, monkeypatch, config=CHECK, *, offsets=(0., 1.)):
    inputs = make_inputs(tmp_path)
    monkeypatch.setattr(free_boundary, "prepare_tokamaker_inputs", lambda *args: inputs)
    return free_boundary.scan(None, controls={"PF1": {"offset_A": offsets}},
                              config=config, workdir=tmp_path)


def test_warm_scan_restores_last_success_after_lcfs_rejection(tmp_path, monkeypatch):
    fake = _fake_exports(monkeypatch, -12, 0, -12)
    scan = _scan(tmp_path, monkeypatch, offsets=(0., 1., 2.))
    first, middle, third = scan.run().cases

    assert first.ok and third.ok and first.gfile.is_file() and third.gfile.is_file()
    record = json.loads(middle.manifest.read_text())
    assert record["status"] == "failed" and record["gs_converged"] is True
    assert "PPRIME" in middle.error and record["error"] == middle.error
    assert middle.achieved["Ip"] == 51000
    assert middle.gfile is None and record["gfile"] is None
    assert middle.continuation_from == third.continuation_from == first.case_id

    # Restore solve 1's flux after solve 2, with no cold start before solve 3.
    events = [call for call in fake.calls if call[0] in ("init_psi", "solve", "set_psi")]
    assert [call[0] for call in events] == ["init_psi", "solve", "solve", "set_psi", "solve"]
    np.testing.assert_array_equal(events[3][1], np.full(FAKE_NP, 1.))


def _assert_preview(scan, monkeypatch, expected):
    def evidence():
        return {
            path: (path.read_bytes(), path.stat().st_mtime_ns, path.stat().st_ino)
            for case in scan.cases for path in case.workdir.iterdir() if path.is_file()
        }

    def unexpected(*args, **kwargs):
        pytest.fail("Preview must not load OFT, solve or classify")

    before = evidence()
    with monkeypatch.context() as guard:
        guard.setattr(free_boundary, "import_oft", unexpected)
        guard.setattr(scan, "_solve_currents", unexpected)
        guard.setattr(free_boundary, "classify_boundary", unexpected)
        guard.setattr(eqdsk, "read_geqdsk", unexpected)
        preview = scan.dry_run()
    assert evidence() == before
    assert [(case.status.value, case.manifest) for case in preview.cases] == expected
    records = json.loads(preview.manifest.read_text())["cases"]
    assert [record["status"] for record in records] == [status for status, _ in expected]


@pytest.mark.parametrize("checked", [False, True])
@pytest.mark.parametrize("converged", [False, None, 1, "true"])
def test_scan_retries_only_inconsistent_success(tmp_path, monkeypatch, checked, converged):
    _valid_exports(_fake_exports(monkeypatch), 10000, 15000, 20000)
    scan = _scan(tmp_path, monkeypatch, replace(CHECK, eqdsk_validate_lcfs=checked))
    first, second = scan.run().cases
    assert first.ok and second.ok
    record = json.loads(first.manifest.read_text())
    record["gs_converged"] = converged
    first.manifest.write_text(json.dumps(record))
    legacy = json.loads(second.manifest.read_text())
    del legacy["gs_converged"]
    second.manifest.write_text(json.dumps(legacy))

    _assert_preview(scan, monkeypatch, [("pending", None), ("succeeded", second.manifest)])
    repaired, resumed = scan.run(resume=True).cases
    assert repaired.ok and resumed.ok
    assert json.loads(repaired.manifest.read_text())["gs_converged"] is True
    assert eqdsk.read_geqdsk(repaired.gfile)["CURRENT"] == 20000
    assert eqdsk.read_geqdsk(resumed.gfile)["CURRENT"] == 15000
    _assert_preview(scan, monkeypatch, [
        ("succeeded", repaired.manifest), ("succeeded", resumed.manifest),
    ])
    assert all(case.ok for case in scan.run(resume=True).cases)


@pytest.mark.parametrize("checked", [False, True])
def test_scan_preview_preserves_nonconvergence(tmp_path, monkeypatch, checked):
    _fake_exports(monkeypatch, -12, solve_error="maxits", solve_error_at=1)
    scan = _scan(tmp_path, monkeypatch, replace(CHECK, eqdsk_validate_lcfs=checked))
    failed, following = scan.run().cases
    assert json.loads(failed.manifest.read_text())["gs_converged"] is False
    _assert_preview(scan, monkeypatch, [
        ("not_converged", failed.manifest), ("succeeded", following.manifest),
    ])


def test_checked_scan_repairs_only_contradictory_validation(tmp_path, monkeypatch):
    _valid_exports(_fake_exports(monkeypatch), 10000, 15000, 20000)
    scan = _scan(tmp_path, monkeypatch)
    first, second = scan.run().cases
    assert first.ok and second.ok
    record = outputs._lcfs_record(first.gfile)
    verdict = json.loads(record.read_text())
    pressure = verdict["validation"]["comparisons"]["PPRIME"]
    assert pressure["expected"] == -12
    pressure["observed"] = 0
    record.write_text(json.dumps(verdict))
    _assert_preview(scan, monkeypatch, [("pending", None), ("succeeded", second.manifest)])

    solved = []
    solve = scan._solve_currents

    def track(mygs, currents, **kwargs):
        solved.append(currents)
        return solve(mygs, currents, **kwargs)

    monkeypatch.setattr(scan, "_solve_currents", track)
    repaired, resumed = scan.run(resume=True).cases
    assert repaired.ok and resumed.ok and solved == [first.commanded_currents]
    assert eqdsk.read_geqdsk(repaired.gfile)["CURRENT"] == 20000
    assert eqdsk.read_geqdsk(resumed.gfile)["CURRENT"] == 15000
    _assert_preview(scan, monkeypatch, [
        ("succeeded", repaired.manifest), ("succeeded", resumed.manifest),
    ])
    assert all(case.ok for case in scan.run(resume=True).cases)
    assert solved == [first.commanded_currents]


def test_checked_scan_reruns_only_the_replaced_case(tmp_path, monkeypatch):
    _valid_exports(_fake_exports(monkeypatch), 10000, 15000, 20000, 25000)
    scan = _scan(tmp_path, monkeypatch)
    first, second = scan.run().cases
    assert first.ok and second.ok
    _assert_preview(scan, monkeypatch, [
        ("succeeded", first.manifest), ("succeeded", second.manifest),
    ])
    other = run_tokamaker(replace(scan.base_inputs, workdir=first.gfile.parent), CHECK)
    assert other.ok and other.gfile == first.gfile
    assert eqdsk.read_geqdsk(first.gfile)["CURRENT"] == 20000
    _assert_preview(scan, monkeypatch, [("pending", None), ("succeeded", second.manifest)])
    rerun, resumed = scan.run(resume=True).cases
    assert rerun.ok and resumed.ok
    assert eqdsk.read_geqdsk(rerun.gfile)["CURRENT"] == 25000
    assert eqdsk.read_geqdsk(resumed.gfile)["CURRENT"] == 15000


@pytest.mark.parametrize("damage", [
    "missing_digest", "missing_verdict", "rejected", "bad_digest", "changed_bytes", "missing_file",
])
def test_checked_scan_preview_invalidates_only_damaged_export(tmp_path, monkeypatch, damage):
    _valid_exports(_fake_exports(monkeypatch), 10000, 15000)
    scan = _scan(tmp_path, monkeypatch)
    first, second = scan.run().cases
    assert first.ok and second.ok
    verdict = outputs._lcfs_record(first.gfile)
    if damage == "missing_digest":
        record = json.loads(first.manifest.read_text())
        del record["gfile_sha256"]
        first.manifest.write_text(json.dumps(record))
    elif damage == "missing_verdict":
        verdict.unlink()
    elif damage in ("rejected", "bad_digest"):
        record = json.loads(verdict.read_text())
        if damage == "rejected":
            record["accepted"] = False
        else:
            record["sha256"] = "0" * 64
        verdict.write_text(json.dumps(record))
    elif damage == "changed_bytes":
        _write(first.gfile, CURRENT=20000)
    else:
        first.gfile.unlink()

    _assert_preview(scan, monkeypatch, [("pending", None), ("succeeded", second.manifest)])


@pytest.mark.parametrize("damage", [None, "accepted", "pprime"])
def test_checked_scan_resume_rejects_duplicate_verdict_keys(tmp_path, monkeypatch, damage):
    _valid_exports(_fake_exports(monkeypatch), 10000, 15000, 20000)
    scan = _scan(tmp_path, monkeypatch)
    first, second = scan.run().cases
    assert first.ok and second.ok
    _duplicate_verdict_key(outputs._lcfs_record(first.gfile), damage)
    head = ("succeeded", first.manifest) if damage is None else ("pending", None)
    _assert_preview(scan, monkeypatch, [head, ("succeeded", second.manifest)])

    resumed_first, resumed_second = scan.run(resume=True).cases
    assert resumed_first.ok and resumed_second.ok
    expected = 10000 if damage is None else 20000
    assert eqdsk.read_geqdsk(resumed_first.gfile)["CURRENT"] == expected
    assert eqdsk.read_geqdsk(resumed_second.gfile)["CURRENT"] == 15000


@pytest.mark.parametrize("name", [
    None, "", 123, ["g"], ".", "..", "../g", "sub/g", "/g", r"..\g", "C:g", "g\x00",
])
def test_checked_scan_preview_rejects_invalid_names_before_file_access(tmp_path, monkeypatch, name):
    scan = _scan(tmp_path, monkeypatch)
    first, second = scan.dry_run().cases
    record = json.loads(first.manifest.read_text())
    record["status"] = "succeeded"
    if name is not None:
        record["gfile"] = name
    first.manifest.write_text(json.dumps(record))

    def unexpected(*args, **kwargs):
        pytest.fail("Invalid filenames must be rejected before checking the file")

    monkeypatch.setattr(free_boundary, "_usable_gfile", unexpected)
    _assert_preview(scan, monkeypatch, [("pending", None), ("pending", second.manifest)])


@pytest.mark.parametrize("name", [123, ["g"], "sub/g", "C:g"])
def test_checked_scan_reruns_only_case_with_invalid_gfile_name(tmp_path, monkeypatch, name):
    _valid_exports(_fake_exports(monkeypatch), 10000, 15000, 20000)
    scan = _scan(tmp_path, monkeypatch)
    first, second = scan.run().cases
    assert first.ok and second.ok
    record = json.loads(first.manifest.read_text())
    record["gfile"] = name
    if isinstance(name, str) and not Path(name).drive:
        # Make the bytes and verdict match so only the filename prevents reuse.
        copy = first.manifest.parent / name
        copy.parent.mkdir(exist_ok=True)
        copy.write_bytes(first.gfile.read_bytes())
        outputs._lcfs_record(copy).write_bytes(outputs._lcfs_record(first.gfile).read_bytes())
        assert outputs._usable_gfile(copy, require_validation=True, run=record)
    first.manifest.write_text(json.dumps(record))

    _assert_preview(scan, monkeypatch, [("pending", None), ("succeeded", second.manifest)])
    rerun, resumed = scan.run(resume=True).cases
    assert rerun.ok and resumed.ok
    assert eqdsk.read_geqdsk(rerun.gfile)["CURRENT"] == 20000
    assert eqdsk.read_geqdsk(resumed.gfile)["CURRENT"] == 15000


@pytest.mark.parametrize("output", [None, b""], ids=["missing", "empty"])
def test_fresh_unchecked_scan_requires_nonempty_gfile(tmp_path, monkeypatch, output):
    fake = _fake_exports(monkeypatch, -12)
    save = fake.save_eqdsk
    paths = []

    def export(self, filename, **kwargs):
        paths.append(Path(filename))
        if len(paths) > 1:
            save(self, filename, **kwargs)
        elif output is not None:
            paths[0].write_bytes(output)

    fake.save_eqdsk = export
    scan = _scan(tmp_path, monkeypatch, TokaMakerConfig())
    failed, following = scan.run().cases
    record = json.loads(failed.manifest.read_text())
    assert record["status"] == "failed" and not failed.ok
    assert failed.gfile is None and record["gfile"] is None
    assert record["gs_converged"] is True
    assert failed.achieved["Ip"] == record["achieved"]["Ip"] == 51000
    assert (paths[0].read_bytes() if paths[0].exists() else None) == output
    assert following.ok and following.gfile == paths[1]
    assert following.gfile.stat().st_size > 0
    assert not outputs._lcfs_record(following.gfile).exists()
    _assert_preview(scan, monkeypatch, [
        ("failed", failed.manifest), ("succeeded", following.manifest),
    ])


def test_unchecked_scan_retries_noop_but_accepts_identical_rewrite(tmp_path, monkeypatch):
    fake = _fake_exports(monkeypatch, -12, -12)
    scan = _scan(tmp_path, monkeypatch, TokaMakerConfig())
    first, second = scan.run().cases
    assert first.ok and second.ok
    prior = {case.gfile: case.gfile.read_bytes() for case in (first, second)}
    for path in prior:
        os.utime(path, (1_600_000_000, 1_600_000_000))
    paths = []

    def export(self, filename, **kwargs):
        path = Path(filename)
        paths.append(path)
        if len(paths) > 1:
            path.write_bytes(prior[path])
            os.utime(path, (1_600_000_010, 1_600_000_010))

    fake.save_eqdsk = export
    failed, rewritten = scan.run(resume=False).cases
    assert paths == [first.gfile, second.gfile]
    record = json.loads(failed.manifest.read_text())
    assert not failed.ok and record["status"] == "failed"
    assert "freshness" in failed.error and record["error"] == failed.error
    assert failed.gfile is None and record["gfile"] is None
    assert record["gs_converged"] is True
    assert failed.achieved["Ip"] == record["achieved"]["Ip"] == 51000
    assert first.gfile.read_bytes() == prior[first.gfile]
    assert rewritten.ok and rewritten.gfile == second.gfile
    assert rewritten.gfile.read_bytes() == prior[second.gfile]

    retried, resumed = scan.run(resume=True).cases
    assert paths == [first.gfile, second.gfile, first.gfile]
    assert retried.ok and resumed.ok


def test_unchecked_scan_preview_skips_lcfs_validation(tmp_path, monkeypatch):
    make_fake_oft(monkeypatch)
    scan = _scan(tmp_path, monkeypatch, TokaMakerConfig())
    first, second = scan.run().cases
    for case in (first, second):
        assert case.ok and case.gfile.is_file()
        assert not outputs._lcfs_record(case.gfile).exists()
        assert "gfile_sha256" not in json.loads(case.manifest.read_text())

    def unexpected(*args, **kwargs):
        pytest.fail("Unchecked preview must skip LCFS validation")

    monkeypatch.setattr(free_boundary, "_checked_export_usable", unexpected)
    _assert_preview(scan, monkeypatch, [
        ("succeeded", first.manifest), ("succeeded", second.manifest),
    ])


def test_scan_preserves_gs_evidence_on_export_failure(tmp_path, monkeypatch, parsed):
    _fake_exports(monkeypatch, 0)
    inputs = make_inputs(tmp_path)
    monkeypatch.setattr(free_boundary, "prepare_tokamaker_inputs", lambda *args: inputs)
    scan = free_boundary.scan(None, controls={"PF1": {"offset_A": [0.]}},
                              config=CHECK, workdir=tmp_path)
    case, = scan.run().cases
    assert not case.ok and case.gfile is None
    assert case.achieved["Ip"] == 51000
    assert json.loads(case.manifest.read_text())["gs_converged"] is True
    assert collect_tokamaker_outputs(case.manifest.parent).gfile is None and not parsed
    _assert_preview(scan, monkeypatch, [("failed", case.manifest)])
