"""Unit tests for the free-boundary PF-coil scan framework (OFT-free)."""

import hashlib
import json
from dataclasses import replace
from types import MappingProxyType
from unittest.mock import Mock

import numpy as np
import pytest
from omas import ODS

from tokamaker_fakes import make_fake_oft

from vaft.code.tokamaker import TokaMakerConfig
from vaft.code.tokamaker import free_boundary as fb
from vaft.code.tokamaker.profiles import profiles_for_config
from vaft.process.equilibrium import solovev_example


def _build_ods():
    ods = ODS(consistency_check=False)
    ods["dataset_description.data_entry.pulse"] = 39915
    ods["wall.description_2d.0.limiter.unit.0.outline.r"] = np.array([0.2, 0.6, 0.6, 0.2])
    ods["wall.description_2d.0.limiter.unit.0.outline.z"] = np.array([-0.4, -0.4, 0.4, 0.4])
    for i, (name, rc, cur) in enumerate((("PF1", 0.10, -2000.0), ("PF2", 0.70, 1000.0))):
        ods[f"pf_active.coil.{i}.name"] = name
        for j, z in enumerate((+0.5, -0.5)):
            base = f"pf_active.coil.{i}.element.{j}"
            ods[f"{base}.geometry.rectangle.r"] = rc
            ods[f"{base}.geometry.rectangle.z"] = z
            ods[f"{base}.geometry.rectangle.width"] = 0.04
            ods[f"{base}.geometry.rectangle.height"] = 0.10
            ods[f"{base}.turns_with_sign"] = 8.0
        ods[f"pf_active.coil.{i}.current.data"] = np.array([0.0, cur])
    ods["pf_active.time"] = np.array([0.0, 1.0])
    ods["magnetics.ip.0.time"] = np.array([0.0, 1.0])
    ods["magnetics.ip.0.data"] = np.array([0.0, 100.0e3])
    ods["tf.time"] = np.array([0.0, 1.0])
    ods["tf.b_field_tor_vacuum_r.data"] = np.array([0.06, 0.06])
    return ods


def _config(tmp_path, **overrides):
    mesh = tmp_path / "mesh.h5"
    mesh.write_bytes(b"")
    kwargs = dict(
        shot=39915, time=0.32, workdir=tmp_path, mesh_file=mesh,
        constraint_source="magnetics",
    )
    kwargs.update(overrides)
    return TokaMakerConfig(**kwargs)


def _scan(tmp_path, ods=None, **kwargs):
    defaults = dict(
        controls={"PF2": {"offset_A": [-100.0, 0.0, 100.0]}},
        config=_config(tmp_path),
        workdir=tmp_path / "scan",
    )
    defaults.update(kwargs)
    return fb.scan(_build_ods() if ods is None else ods, **defaults)


def _explicit(tmp_path, **table):
    return _config(tmp_path, profile_mode="explicit", profile_tables={
        "psi_n": [0., .5, 1.], "pprime": [1., .5, 0.], "ffprime": [2., 1., 0.],
        "axis_pressure_Pa": 100., **table,
    })


# --------------------------------------------------------------------------- #
#  Materialization
# --------------------------------------------------------------------------- #
def test_product_mode_crosses_axes_with_commanded_math(tmp_path):
    scan = _scan(
        tmp_path,
        controls={
            "PF2": {"offset_A": [-100.0, 100.0]},
            "PF1": {"scale": [1.0, 1.5]},
        },
    )
    # baseline at t=0.32: PF1 = -640 A, PF2 = 320 A
    assert len(scan.cases) == 4
    commanded = [dict(case.commanded) for case in scan.cases]
    assert commanded[0] == {"PF1": pytest.approx(-640.0), "PF2": pytest.approx(220.0)}
    assert commanded[-1] == {"PF1": pytest.approx(-960.0), "PF2": pytest.approx(420.0)}
    # requested records the raw control, commanded the applied current
    assert scan.cases[0].requested == {"PF1": {"scale": 1.0}, "PF2": {"offset_A": -100.0}}
    # deterministic distinct ids and per-case config identity
    ids = [case.case_id for case in scan.cases]
    assert len(set(ids)) == 4
    shas = {case.config_sha for case in scan.cases}
    assert len(shas) == 4


def test_zip_mode_is_a_current_trajectory(tmp_path):
    scan = _scan(
        tmp_path,
        mode="zip",
        controls={
            "PF2": {"absolute_A": [300.0, 350.0]},
            "PF1": {"offset_A": [0.0, -50.0]},
        },
    )
    assert len(scan.cases) == 2
    assert scan.cases[1].commanded == {
        "PF1": pytest.approx(-690.0), "PF2": pytest.approx(350.0)
    }


def test_materialization_validation_errors(tmp_path):
    with pytest.raises(ValueError, match="zip"):
        _scan(tmp_path, mode="zip", controls={
            "PF1": {"offset_A": [0.0]}, "PF2": {"offset_A": [0.0, 1.0]},
        })
    with pytest.raises(ValueError, match="control mode"):
        _scan(tmp_path, controls={"PF2": {"delta": [1.0]}})
    with pytest.raises(ValueError, match="not a coil set"):
        _scan(tmp_path, controls={"PF77": {"offset_A": [0.0]}})
    with pytest.raises(ValueError, match="Unknown hold"):
        _scan(tmp_path, hold=("ip", "beta"))
    with pytest.raises(ValueError, match="pax"):
        _scan(tmp_path, hold=("ip", "pax"))


def test_dry_run_writes_pending_manifests(tmp_path):
    scan = _scan(tmp_path)
    result = scan.dry_run()

    assert all(case.status is fb.CaseStatus.PENDING for case in result.cases)
    payload = json.loads(result.manifest.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert payload["solver"] == "tokamaker"
    assert [c["status"] for c in payload["cases"]] == ["pending"] * 3
    case_payload = json.loads(result.cases[0].manifest.read_text(encoding="utf-8"))
    assert case_payload["status"] == "pending"
    assert case_payload["config_sha256"] == scan.cases[0].config_sha
    assert case_payload["shot"] == payload["shot"] == 39915
    assert case_payload["time"] == payload["time"] == 0.32
    assert case_payload["F0_T_m"] == payload["F0_T_m"] == 0.06


def test_power_law_holds_keep_exponents_and_only_requested_targets(tmp_path):
    cfg = _config(tmp_path, alpha_p_a=3., v0_target=0., pax=250.)
    scan = _scan(tmp_path, config=cfg, hold=("profile_shape", "axis_position"))
    assert scan.held == {
        "profile_shape": {"alpha_f_a": 1.5, "alpha_f_b": 2., "alpha_p_a": 3., "alpha_p_b": 1.},
        "axis_position": {"r0": None, "v0": 0.},
    }
    with pytest.raises(ValueError, match="axis_position"):
        _scan(tmp_path, hold=("axis_position",))


@pytest.mark.parametrize("value", [0., -1e99, np.nan, np.inf, -np.inf])
def test_inactive_pax_only_rejected_when_requested(tmp_path, value):
    cfg = _config(tmp_path, pax=value)
    with pytest.raises(ValueError, match="hold 'pax'.*finite pax.*Remove 'pax'"):
        _scan(tmp_path, config=cfg, hold=("pax",))
    scan = _scan(tmp_path, config=cfg, hold=("ip",))
    assert scan.held == {"ip": 32000.}
    np.testing.assert_equal(scan.base_inputs.targets["pax"], value)


@pytest.mark.parametrize("value", [0., -1., np.nan, np.inf])
def test_ip_hold_checks_resolved_target(tmp_path, monkeypatch, value):
    # Input preparation normally rejects invalid Ip before hold resolution.
    cfg = _config(tmp_path)
    inputs = fb.prepare_tokamaker_inputs(_build_ods(), cfg)
    resolved = replace(inputs, targets={"Ip": value})
    monkeypatch.setattr(fb, "prepare_tokamaker_inputs", lambda ods, config: resolved)
    with pytest.raises(ValueError, match="hold 'ip'.*finite Ip.*Remove 'ip'"):
        _scan(tmp_path, config=cfg, hold=("ip",))


@pytest.mark.parametrize("r0, v0", [
    (None, -1e98), (None, -1e99), (-1e99, None), (0., -1e98),
])
def test_axis_hold_requires_an_active_coordinate(tmp_path, r0, v0):
    cfg = _config(tmp_path, r0_target=r0, v0_target=v0)
    with pytest.raises(ValueError, match="hold 'axis_position'.*R0 > 0 or V0 > -1e98"):
        _scan(tmp_path, config=cfg, hold=("axis_position",))


@pytest.mark.parametrize("r0, v0, key", [
    (np.nan, -0.02, "R0"), (np.inf, -0.02, "R0"), (-np.inf, -0.02, "R0"),
    (0.4, np.nan, "V0"), (0.4, np.inf, "V0"), (0.4, -np.inf, "V0"),
    (np.nan, np.inf, "R0"), (np.inf, np.nan, "R0"),
])
def test_nonfinite_axis_rejected_only_when_requested(tmp_path, r0, v0, key):
    cfg = _config(tmp_path, r0_target=r0, v0_target=v0)
    with pytest.raises(ValueError, match=f"hold 'axis_position'.*finite {key}.*{key.lower()}_target"):
        _scan(tmp_path, config=cfg, hold=("axis_position",))
    scan = _scan(tmp_path, config=cfg, hold=("ip",))
    assert scan.held == {"ip": 32000.}
    np.testing.assert_equal(scan.base_inputs.targets["R0"], r0)
    np.testing.assert_equal(scan.base_inputs.targets["V0"], v0)


@pytest.mark.parametrize("r0, v0, expected", [
    (-1e99, 0., {"r0": None, "v0": 0.}),
    (None, -0.02, {"r0": None, "v0": -0.02}),
    (0., np.nextafter(-1e98, 0.), {"r0": None, "v0": np.nextafter(-1e98, 0.)}),
    (0.4, -1e98, {"r0": 0.4, "v0": None}),
    (0.4, None, {"r0": 0.4, "v0": None}),
    (0.4, -0.02, {"r0": 0.4, "v0": -0.02}),
])
def test_axis_hold_records_only_active_coordinates(tmp_path, r0, v0, expected):
    cfg = _config(tmp_path, r0_target=r0, v0_target=v0)
    scan = _scan(tmp_path, config=cfg, hold=("axis_position",))
    assert scan.held == {"axis_position": expected}


def test_pure_pressure_requires_omitting_ip_even_with_explicit_ip(tmp_path, monkeypatch):
    cfg = replace(_explicit(tmp_path, ffprime=[0., 0., 0.]), ip=42000.)
    with pytest.raises(ValueError, match="hold 'ip'.*Ip.*Remove 'ip' from hold"):
        _scan(tmp_path, config=cfg)

    calls, _ = make_fake_oft(monkeypatch)
    scan = _scan(tmp_path, config=cfg, hold=("pax",))
    result = scan.run()
    targets = [entry[1] for entry in calls if entry[0] == "set_targets"]
    assert targets == [{"pax": 100.}] * len(scan.cases)
    payload = json.loads(result.manifest.read_text())
    assert payload["prescribed_targets"] == payload["held"] == {"pax": 100.}
    for case in result.cases:
        assert case.achieved["Ip"] == pytest.approx(51000.)
        assert case.held == json.loads(case.manifest.read_text())["held"] == {"pax": 100.}


def test_zero_pressure_has_no_pax_hold_even_with_zero_override(tmp_path):
    cfg = replace(_explicit(tmp_path, pprime=[0., 0., 0.], axis_pressure_Pa=0.), pax=0.)
    with pytest.raises(ValueError, match="hold 'pax'"):
        _scan(tmp_path, config=cfg, hold=("pax",))
    assert _scan(tmp_path, config=cfg, hold=("ip",)).held == {"ip": pytest.approx(32000.)}


@pytest.mark.parametrize("override", [None, 275.])
def test_tabulated_pressure_dry_run_records_only_declared_holds(tmp_path, override):
    cfg = replace(_explicit(tmp_path), pax=override)
    scan = _scan(tmp_path, config=cfg, hold=("pax", "profile_shape"))
    result = scan.dry_run()
    assert set(scan.held) == {"pax", "profile_shape"}
    assert scan.held["pax"] == (100. if override is None else override)
    payload = json.loads(result.manifest.read_text())
    assert payload["held"] == scan.held
    assert payload["prescribed_targets"] == {"Ip": 32000., "pax": scan.held["pax"]}
    for case in result.cases:
        payload = json.loads(case.manifest.read_text())
        assert payload["held"] == case.held == scan.held
        assert payload["prescribed_targets"] == scan.base_inputs.targets
        assert "achieved" not in payload


def test_table_identity_uses_resolved_grid_and_both_native_derivatives(tmp_path):
    def shape(**table):
        return _scan(tmp_path, config=_explicit(tmp_path, **table)).held["profile_shape"]

    base = shape()
    assert base["profile_mode"] == "explicit"
    assert base["npoints"] == 3
    assert base["derivatives"] == "native_per_radian"
    assert len(base["table_sha256"]) == 64
    assert all(isinstance(value, (str, int)) for value in base.values())
    assert shape(psi_n=np.array([1.e-12, .5, 1.]), axis_pressure_Pa=200.) == base
    table = _explicit(tmp_path).profile_tables
    for field in ("psi_n", "pprime", "ffprime"):
        values = list(table[field])
        values[1] += .1
        assert shape(**{field: values})["table_sha256"] != base["table_sha256"]


def test_signed_zero_is_canonical_only_in_table_digest(tmp_path):
    positive = _scan(tmp_path, config=_explicit(tmp_path))
    cfg = _explicit(tmp_path, pprime=[1., .5, -0.], ffprime=[2., 1., -0.])
    negative = _scan(tmp_path, config=cfg)
    assert negative.held["profile_shape"] == positive.held["profile_shape"]
    assert negative.cases[0].config_sha != positive.cases[0].config_sha
    assert np.signbit(cfg.profile_tables["pprime"][-1])
    assert np.signbit(cfg.profile_tables["ffprime"][-1])


def test_equilibrium_shape_matches_converted_explicit_tables(tmp_path):
    eq = solovev_example(resolution=33, convention=12)
    cfg = _config(tmp_path, profile_mode="equilibrium", profile_equilibrium=eq)
    profiles = profiles_for_config(cfg)
    explicit = _explicit(
        tmp_path, psi_n=profiles.psi_n, pprime=profiles.pprime,
        ffprime=profiles.ffprime, axis_pressure_Pa=profiles.axis_pressure_Pa,
    )
    hold = ("ip", "pax", "profile_shape")
    held = _scan(tmp_path, config=cfg, hold=hold).held
    assert eq.ip != profiles.ip_A  # COCOS 12 and 11 use opposite current signs
    assert held["ip"] == pytest.approx(profiles.ip_A)
    assert held["pax"] == pytest.approx(profiles.axis_pressure_Pa)
    shape = _scan(tmp_path, config=explicit).held["profile_shape"]
    assert held["profile_shape"] == {**shape, "profile_mode": "equilibrium"}
    override = replace(cfg, ip=42000., pax=275.)
    assert _scan(tmp_path, config=override, hold=hold).held == {**held, "ip": 42000., "pax": 275.}


# --------------------------------------------------------------------------- #
#  Execution
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("source", ["array", "list", "equilibrium"])
@pytest.mark.parametrize("hold", [("ip",), ("ip", "profile_shape")])
def test_scan_snapshots_profile_tables_for_execution_and_resume(tmp_path, monkeypatch, source, hold):
    def original_config():
        if source == "equilibrium":
            return _config(tmp_path, profile_mode="equilibrium",
                           profile_equilibrium=solovev_example(resolution=33, convention=12))
        pprime = [1., .8, 0.]
        return _explicit(tmp_path, pprime=np.array(pprime) if source == "array" else pprime)

    def plan(config):
        return _scan(tmp_path, config=config, hold=hold, controls={"PF2": {"offset_A": [0.]}})

    calls, _ = make_fake_oft(monkeypatch)
    set_profiles = Mock()
    monkeypatch.setattr(fb.import_oft().TokaMaker, "set_profiles", set_profiles)

    def check_run(scan, expected, *, resume, solves):
        calls.clear()
        set_profiles.reset_mock()
        assert len(scan.run(resume=resume).succeeded) == 1
        assert sum(call[0] == "solve" for call in calls) == solves
        set_profiles.assert_called_once()
        for name, table in expected.solver_tables().items():
            sent = set_profiles.call_args.kwargs[name]
            assert sent["type"] == table["type"]
            np.testing.assert_array_equal(sent["x"], table["x"])
            np.testing.assert_array_equal(sent["y"], table["y"])

    cfg = original_config()
    original = profiles_for_config(cfg)
    scan = plan(cfg)
    if source == "equilibrium":
        cfg.profile_equilibrium.pprime[1] *= .5
    else:
        cfg.profile_tables["pprime"][1] = .5
    changed = profiles_for_config(cfg)
    assert not np.array_equal(original.pprime, changed.pprime)

    for _ in range(2):
        check_run(scan, original, resume=False, solves=1)
    restored = plan(original_config())
    assert restored.held == scan.held
    check_run(restored, original, resume=True, solves=0)
    updated = plan(cfg)
    assert updated.cases[0].config_sha != scan.cases[0].config_sha
    check_run(updated, changed, resume=True, solves=1)


def test_run_lifecycle_and_manifests(tmp_path, monkeypatch):
    calls, _ = make_fake_oft(monkeypatch)
    scan = _scan(tmp_path)
    result = scan.run()

    names = [entry[0] for entry in calls]
    # one solver lifecycle for the whole scan
    assert names.count("init") == 1
    assert names.count("setup") == 1
    assert names.count("set_profiles") == 1
    assert names.count("reset") == 1 and names[-1] == "reset"
    # continuation: only the first case cold-starts
    assert names.count("init_psi") == 1
    assert names.count("solve") == 3

    assert [case.status.value for case in result.cases] == ["succeeded"] * 3
    case = result.cases[1]
    assert case.commanded_currents["PF2"] == pytest.approx(320.0)
    assert case.materialized_currents["PF1"] == pytest.approx(-640.0)
    assert case.achieved["Ip"] == pytest.approx(51.0e3)
    assert case.solver_x_points == ((0.45, -0.35),)
    assert case.solver_diverted is True
    assert case.gfile is not None and case.gfile.is_file()
    # fake g-files are unreadable -> classification degrades to unknown
    assert case.topology["topology"] == "unknown"
    assert result.cases[1].continuation_from == result.cases[0].case_id

    payload = json.loads(case.manifest.read_text(encoding="utf-8"))
    assert payload["status"] == "succeeded"
    assert payload["commanded_currents_A"]["PF2"] == pytest.approx(320.0)
    assert payload["held"]["ip"] == pytest.approx(32.0e3)  # magnetics Ip at 0.32
    scan_payload = json.loads(result.manifest.read_text(encoding="utf-8"))
    assert [c["status"] for c in scan_payload["cases"]] == ["succeeded"] * 3


def test_cold_start_mode_reinitializes_every_case(tmp_path, monkeypatch):
    calls, _ = make_fake_oft(monkeypatch)
    result = _scan(tmp_path, continuation=False).run()
    names = [entry[0] for entry in calls]
    assert names.count("init_psi") == 3
    assert all(case.continuation_from is None for case in result.cases)
    assert not any(case.continuation_break for case in result.cases)


def test_failure_is_recorded_and_chain_recovers(tmp_path, monkeypatch):
    calls, _ = make_fake_oft(
        monkeypatch, solve_error='Error in solve: Exceeded "maxits"', solve_error_at=2
    )
    result = _scan(tmp_path).run()

    statuses = [case.status for case in result.cases]
    assert statuses == [
        fb.CaseStatus.SUCCEEDED, fb.CaseStatus.NOT_CONVERGED, fb.CaseStatus.SUCCEEDED,
    ]
    failed = result.cases[1]
    assert "maxits" in failed.error
    assert failed.gfile is None and failed.topology is None
    # the diverged iterate is dropped before the next case
    names = [entry[0] for entry in calls]
    assert "set_psi" in names
    assert names.count("init_psi") == 1
    assert result.cases[2].continuation_from == result.cases[0].case_id
    assert not result.cases[2].continuation_break
    # failed case stays visible in the scan manifest
    payload = json.loads(result.manifest.read_text(encoding="utf-8"))
    assert [c["status"] for c in payload["cases"]] == [
        "succeeded", "not_converged", "succeeded",
    ]


@pytest.mark.parametrize("fault", ["restore", "capture", "missing"])
def test_flux_loss_breaks_continuation_until_cold_recovery(tmp_path, monkeypatch, fault):
    calls, _ = make_fake_oft(
        monkeypatch, solve_error="maxits" if fault == "restore" else None, solve_error_at=2
    )
    solver = fb.import_oft().TokaMaker
    if fault == "restore":
        monkeypatch.setattr(solver, "set_psi", Mock(side_effect=RuntimeError("restore")))
    else:
        snapshot = np.ones(3)
        failed = RuntimeError("capture") if fault == "capture" else None
        snapshots = Mock(side_effect=[snapshot, failed, snapshot, snapshot])
        monkeypatch.setattr(solver, "get_psi", snapshots)

    seen = []
    scan = _scan(tmp_path, controls={"PF2": {"offset_A": [-100, 0, 100, 200]}})
    result = scan.run(on_case=seen.append)
    first, second, recovered, warm = result.cases
    assert tuple(seen) == result.cases
    expected = ["succeeded"] * 4
    if fault == "restore":
        expected[1] = "not_converged"
        assert "maxits" in second.error
    assert [case.status.value for case in result.cases] == expected
    assert [c["status"] for c in json.loads(result.manifest.read_text())["cases"]] == expected
    assert all(case.gfile.is_file() for case in result.succeeded)
    assert second.continuation_from == first.case_id and not second.continuation_break
    assert recovered.continuation_break and recovered.continuation_from is None
    assert recovered.discontinuity["reference"] == (first if fault == "restore" else second).case_id
    payload = json.loads(recovered.manifest.read_text())
    assert payload["continuation_break"] is True and payload["continuation_from"] is None
    assert payload["discontinuity"] == recovered.discontinuity
    assert warm.continuation_from == recovered.case_id and not warm.continuation_break
    assert [c[0] for c in calls if c[0] in ("init_psi", "solve", "reset")] == [
        "init_psi", "solve", "solve", "init_psi", "solve", "solve", "reset",
    ]


def test_lost_snapshot_cannot_seed_refinement(tmp_path, monkeypatch):
    calls, _ = make_fake_oft(monkeypatch, solve_error="maxits", solve_error_at=3)
    snapshots = Mock(side_effect=[np.ones(3), RuntimeError("capture")])
    monkeypatch.setattr(fb.import_oft().TokaMaker, "get_psi", snapshots)
    result = _scan(tmp_path, refine_on_failure=2).run()
    failed = result.cases[2]
    assert failed.status is fb.CaseStatus.NOT_CONVERGED
    assert failed.continuation_break and not failed.refinement_history
    assert not any(c[0] == "set_psi" for c in calls)


def test_unexpected_exception_maps_to_failed(tmp_path, monkeypatch):
    make_fake_oft(monkeypatch, solve_error="disk on fire", solve_error_at=2)
    result = _scan(tmp_path).run()
    assert result.cases[1].status is fb.CaseStatus.FAILED


def test_refinement_bisects_and_recovers_the_target(tmp_path, monkeypatch):
    # target case fails once (solve #2); the midpoint (#3) and the retried
    # target (#4) converge
    make_fake_oft(
        monkeypatch, solve_error='Exceeded "maxits"', solve_error_at=2
    )
    result = _scan(tmp_path, refine_on_failure=2).run()

    case = result.cases[1]
    assert case.status is fb.CaseStatus.SUCCEEDED
    assert len(case.refinement_history) == 2
    assert case.refinement_history[0]["converged"] is True
    assert case.refinement_history[1]["target_retry"] is True
    # midpoint currents sit between the last-good and target commanded values
    mid = case.refinement_history[0]["commanded"]["PF2"]
    assert mid == pytest.approx(0.5 * (220.0 + 320.0))


@pytest.mark.parametrize("missing", [None, RuntimeError("capture")])
def test_refinement_does_not_restore_a_missing_midpoint(tmp_path, monkeypatch, missing):
    calls, _ = make_fake_oft(monkeypatch)
    solver = fb.import_oft().TokaMaker
    target_error = ValueError("maxits")
    solve = Mock(side_effect=[None, target_error, None, target_error, None])
    monkeypatch.setattr(solver, "solve", solve)
    original = np.ones(3)
    monkeypatch.setattr(solver, "get_psi", Mock(side_effect=[original, missing, np.ones(3)]))

    first, failed, last = _scan(tmp_path, refine_on_failure=2).run().cases
    assert failed.status is fb.CaseStatus.NOT_CONVERGED
    assert last.ok and last.continuation_from == first.case_id
    restored = [c[1] for c in calls if c[0] == "set_psi"]
    assert len(restored) == 2
    for psi in restored:
        np.testing.assert_array_equal(psi, original)


def test_refinement_halves_toward_origin_while_midpoints_fail(tmp_path, monkeypatch):
    # every solve at PF2 >= 270 A fails: the target case (320 A) fails, the
    # first midpoint (270 A) fails, and the bisection must then probe the
    # quarter point (245 A) instead of retrying the same midpoint
    make_fake_oft(monkeypatch)
    original = fb.FreeBoundaryScan._solve_currents

    def gated(self, mygs, currents, *, cold):
        if currents["PF2"] >= 270.0:
            raise ValueError('Exceeded "maxits"')
        return original(self, mygs, currents, cold=cold)

    monkeypatch.setattr(fb.FreeBoundaryScan, "_solve_currents", gated)
    result = _scan(tmp_path, refine_on_failure=2).run()

    case = result.cases[1]                       # commanded PF2 = 320 A
    assert case.status is fb.CaseStatus.NOT_CONVERGED
    midpoints = [
        entry["commanded"]["PF2"] for entry in case.refinement_history
        if not entry.get("target_retry")
    ]
    assert midpoints == [pytest.approx(270.0), pytest.approx(245.0)]
    assert case.refinement_history[0]["converged"] is False
    # the quarter point converged; only the target retry after it failed
    converged_flags = {
        round(entry["commanded"]["PF2"]): entry["converged"]
        for entry in case.refinement_history
    }
    assert converged_flags[245] is True
    assert converged_flags[320] is False
    # the case below the failing region (220 A) solved normally, and the one
    # even deeper inside it (420 A) is honestly not_converged
    assert result.cases[0].status is fb.CaseStatus.SUCCEEDED
    assert result.cases[2].status is fb.CaseStatus.NOT_CONVERGED


def test_dry_run_preserves_completed_state(tmp_path, monkeypatch):
    make_fake_oft(monkeypatch)
    _scan(tmp_path).run()

    result = _scan(tmp_path).dry_run()
    assert [case.status.value for case in result.cases] == ["succeeded"] * 3
    scan_payload = json.loads(result.manifest.read_text(encoding="utf-8"))
    assert [c["status"] for c in scan_payload["cases"]] == ["succeeded"] * 3
    case_payload = json.loads(result.cases[0].manifest.read_text(encoding="utf-8"))
    assert case_payload["status"] == "succeeded"
    assert case_payload["achieved"]["Ip"] == pytest.approx(51.0e3)

    # resume after the dry run still reloads everything without solving
    calls, _ = make_fake_oft(monkeypatch)
    second = _scan(tmp_path).run(resume=True)
    assert "solve" not in [entry[0] for entry in calls]
    assert all(case.ok for case in second.cases)


@pytest.mark.parametrize("points", [
    np.array([[0.45, np.nan]]),
    [[np.inf, -0.35]],
    [[0.45, 0.0], [0.45, -np.inf]],
])
def test_nonfinite_x_points_are_unavailable_on_repeat_resume(tmp_path, monkeypatch, points):
    calls, _ = make_fake_oft(monkeypatch)
    monkeypatch.setattr(fb.import_oft().TokaMaker, "get_xpoints", lambda self: (points, True))
    scan = _scan(tmp_path)
    for solves in (3, 0, 0):
        calls.clear()
        result = scan.run(resume=True)
        assert [call[0] for call in calls].count("solve") == solves
        assert len(result.succeeded) == 3
        for case in result.cases:
            assert case.solver_x_points == ()
            assert case.solver_diverted is None
            payload = json.loads(case.manifest.read_text())
            assert payload["solver_x_points"] == []
            assert payload["solver_diverted"] is None


@pytest.mark.parametrize("bad_sep", [np.nan, np.inf])
def test_nonfinite_separation_on_write_and_refresh(tmp_path, monkeypatch, bad_sep):
    calls, _ = make_fake_oft(monkeypatch)
    monkeypatch.setattr(
        fb.import_oft().TokaMaker, "get_xpoints", lambda self: ([[0.45, 0.0]], True)
    )
    # Refresh moves the missing observation to the middle, invalidating both jumps.
    separations = iter([0.0, 0.04, bad_sep, 0.0, bad_sep, 0.04])

    def classify(gfile, **kwargs):
        return fb.TopologyReport(
            topology=fb.ScanTopology.LIMITED, d_r_sep=next(separations),
            reason="test classification", **kwargs,
        )

    monkeypatch.setattr(fb, "classify_boundary", classify)
    for tolerance, expected, solves in [
        (0.002, [0.0, 0.04, None], 3),
        (0.01, [0.0, None, 0.04], 0),
    ]:
        calls.clear()
        scan = _scan(tmp_path, active_tolerance=tolerance)
        result = scan.run()
        assert [call[0] for call in calls].count("solve") == solves
        assert len(result.succeeded) == 3
        assert [case.report.d_r_sep for case in result.cases] == expected
        for case in result.cases:
            assert case.solver_x_points == ((0.45, 0.0),)
            assert case.solver_diverted is True
            assert case.report.reason == "test classification"
            payload = json.loads(case.manifest.read_text())
            assert payload["topology"] == case.topology == case.report.to_dict()
            assert payload["discontinuity"] == case.discontinuity
        if expected[1] is None:
            assert "d_r_sep_jump_m" not in result.cases[1].discontinuity
        else:
            assert result.cases[1].discontinuity["d_r_sep_jump_m"] == 0.04
        assert "d_r_sep_jump_m" not in result.cases[2].discontinuity

        calls.clear()
        resumed = scan.run(resume=True)
        assert not any(call[0] == "solve" for call in calls)
        assert [case.topology["d_r_sep"] for case in resumed.cases] == expected


def test_resume_reclassifies_when_thresholds_change(tmp_path, monkeypatch):
    from vaft.code.tokamaker.topology import ScanTopology, TopologyReport

    make_fake_oft(monkeypatch)
    _scan(tmp_path).run()          # topology stored with the default tolerances

    calls, _ = make_fake_oft(monkeypatch)
    monkeypatch.setattr(
        fb, "classify_boundary",
        lambda *a, **k: TopologyReport(
            topology=ScanTopology.LIMITED,
            active_tolerance=k["active_tolerance"],
            near_null_band=k["near_null_band"],
        ),
    )
    result = _scan(tmp_path, active_tolerance=1.0e-2).run(resume=True)

    assert "solve" not in [entry[0] for entry in calls]   # still no re-solve
    for case in result.cases:
        assert case.topology["topology"] == "limited"
        assert case.topology["active_tolerance"] == pytest.approx(1.0e-2)
        payload = json.loads(case.manifest.read_text(encoding="utf-8"))
        assert payload["topology"]["topology"] == "limited"
        assert payload["topology"]["active_tolerance"] == pytest.approx(1.0e-2)


def test_resume_restores_automatic_contact_tolerance(tmp_path, monkeypatch):
    from test_parametric_equilibrium import _analytic_equilibrium

    from vaft.data.equilibrium import Contour

    # Give the real classifier a 7 cm gap in place of the fake solver's g-file.
    eq = _analytic_equilibrium("limited")
    r0, z0 = eq.magnetic_axis
    wall = Contour(r0 + 1.2 * (eq.limiter.r - r0), z0 + 1.2 * (eq.limiter.z - z0))
    source = replace(eq, limiter=wall)
    classify = fb.classify_boundary
    classifier = Mock(side_effect=lambda path, **kwargs: classify(source, **kwargs))
    monkeypatch.setattr(fb, "classify_boundary", classifier)
    calls, _ = make_fake_oft(monkeypatch)
    controls = {"PF2": {"offset_A": [0.0]}}
    first = _scan(tmp_path, controls=controls, contact_tolerance=0.1).run().cases[0]
    assert first.topology["topology"] == "limited"
    assert first.report.limiter_contact.distance == pytest.approx(0.07, abs=1e-4)
    original = json.loads(first.manifest.read_text())

    calls.clear()
    scan = _scan(tmp_path, controls=controls, contact_tolerance=None)
    case = scan.run(resume=True).cases[0]
    assert case.topology["topology"] == "ambiguous"
    assert case.report.contact_tolerance == pytest.approx(1 / 120)
    payload = json.loads(case.manifest.read_text())
    assert payload["topology"] == case.topology == case.report.to_dict()
    assert original["requested_contact_tolerance"] == 0.1
    assert payload["requested_contact_tolerance"] is None

    assert scan.run(resume=True).cases[0].topology == case.topology
    assert classifier.call_count == 2
    assert not any(call[0] == "solve" for call in calls)


@pytest.mark.parametrize("legacy", [False, True])
def test_resume_retries_automatic_contact_after_unknown(tmp_path, monkeypatch, legacy):
    calls, _ = make_fake_oft(monkeypatch)
    controls = {"PF2": {"offset_A": [0.0]}}
    limited = fb.TopologyReport(fb.ScanTopology.LIMITED, contact_tolerance=0.1,
                                active_tolerance=0.002, near_null_band=0.05)
    automatic = replace(limited, topology=fb.ScanTopology.AMBIGUOUS, contact_tolerance=0.008)
    classifier = Mock(side_effect=[limited, fb.TopologyReport(fb.ScanTopology.UNKNOWN), automatic])
    monkeypatch.setattr(fb, "classify_boundary", classifier)
    first = _scan(tmp_path, controls=controls, contact_tolerance=0.1).run().cases[0]
    payload = json.loads(first.manifest.read_text())
    if legacy:
        del payload["requested_contact_tolerance"]
    # Force a discontinuity rewrite even when classification fails.
    payload["discontinuity"] = {}
    first.manifest.write_text(json.dumps(payload))

    calls.clear()
    scan = _scan(tmp_path, controls=controls)
    failed = scan.run(resume=True).cases[0]
    assert failed.topology == first.topology
    payload["discontinuity"] = first.discontinuity
    assert json.loads(first.manifest.read_text()) == payload

    retried = scan.run(resume=True).cases[0]
    assert retried.topology == automatic.to_dict()
    saved = json.loads(retried.manifest.read_text())
    assert saved["topology"] == retried.topology
    assert saved["requested_contact_tolerance"] is None
    assert scan.run(resume=True).cases[0].topology == retried.topology
    assert classifier.call_count == 3
    assert not any(call[0] == "solve" for call in calls)


@pytest.mark.parametrize("malformed", [True, False])
@pytest.mark.parametrize("field, contact", [
    ("requested_contact_tolerance", 0),
    ("active_tolerance", 0),
    ("near_null_band", 0),
    ("contact_tolerance", 0),
    ("contact_tolerance", None),   # automatic: effective tolerance is 1
])
def test_resume_reclassifies_bool_tolerance_aliases(tmp_path, monkeypatch, field, contact, malformed):
    calls, _ = make_fake_oft(monkeypatch)
    classifier = Mock(side_effect=lambda path, **k: fb.TopologyReport(
        fb.ScanTopology.LIMITED, active_tolerance=k["active_tolerance"],
        near_null_band=k["near_null_band"],
        contact_tolerance=1 if k["contact_tolerance"] is None else k["contact_tolerance"],
    ))
    monkeypatch.setattr(fb, "classify_boundary", classifier)
    scan = _scan(tmp_path, controls={"PF2": {"offset_A": [0.0]}},
                 active_tolerance=1, near_null_band=0, contact_tolerance=contact)
    first = scan.run().cases[0]
    original = json.loads(first.manifest.read_text())
    payload = json.loads(first.manifest.read_text())
    target = payload if field == "requested_contact_tolerance" else payload["topology"]
    target[field] = (bool if malformed else float)(target[field])
    first.manifest.write_text(json.dumps(payload))

    calls.clear()
    scan.run(resume=True)
    scan.run(resume=True)
    assert classifier.call_count == 1 + malformed
    assert not any(call[0] == "solve" for call in calls)
    saved = json.loads(first.manifest.read_text())
    saved_target = saved if field == "requested_contact_tolerance" else saved["topology"]
    assert type(saved_target[field]) is not bool
    if malformed:
        assert saved == original
    else:
        assert saved == payload


@pytest.mark.parametrize("field, alias, refresh", [
    ("flagged", int, True),             # JSON 0/1 is not a boolean flag
    ("d_r_sep_jump_m", bool, True),     # JSON false is not a zero jump
    ("d_r_sep_jump_m", int, False),     # compatible numeric 0 is kept
])
def test_resume_refreshes_bool_discontinuity_aliases(tmp_path, monkeypatch, field, alias, refresh):
    calls, _ = make_fake_oft(monkeypatch)
    classifier = Mock(side_effect=lambda path, **k: fb.TopologyReport(
        fb.ScanTopology.LIMITED, d_r_sep=0.03, active_tolerance=k["active_tolerance"],
        near_null_band=k["near_null_band"],
        contact_tolerance=1 if k["contact_tolerance"] is None else k["contact_tolerance"],
    ))
    monkeypatch.setattr(fb, "classify_boundary", classifier)
    scan = _scan(tmp_path, controls={"PF2": {"offset_A": [0.0, 100.0]}})
    case = scan.run().cases[1]
    original = json.loads(case.manifest.read_text())
    assert original["discontinuity"]["d_r_sep_jump_m"] == 0.0
    payload = json.loads(case.manifest.read_text())
    payload["discontinuity"][field] = alias(payload["discontinuity"][field])
    case.manifest.write_text(json.dumps(payload))   # deliberately unformatted
    altered_bytes = case.manifest.read_bytes()

    calls.clear()
    resumed = scan.run(resume=True).cases[1]
    assert not any(call[0] == "solve" for call in calls)
    assert classifier.call_count == 2   # stable classification is not repeated
    saved = json.loads(case.manifest.read_text())
    assert saved == (original if refresh else payload)
    for info in (resumed.discontinuity, saved["discontinuity"]):
        assert type(info["flagged"]) is bool
        assert type(info["d_r_sep_jump_m"]) is not bool
        assert info["d_r_sep_jump_m"] == 0
    if refresh:
        expected_type = type(original["discontinuity"][field])
        assert type(resumed.discontinuity[field]) is expected_type
        assert type(saved["discontinuity"][field]) is expected_type
    else:
        # the compatible control is not rewritten at all (not even reformatted)
        assert case.manifest.read_bytes() == altered_bytes
        assert type(resumed.discontinuity["d_r_sep_jump_m"]) is int
        assert type(saved["discontinuity"]["d_r_sep_jump_m"]) is int


def test_resume_reclassification_failure_keeps_the_stored_topology(tmp_path, monkeypatch):
    from vaft.code.tokamaker.topology import ScanTopology, TopologyReport

    def _report(topology, **kwargs):
        return TopologyReport(
            topology=topology,
            active_tolerance=kwargs["active_tolerance"],
            near_null_band=kwargs["near_null_band"],
            reason="transient" if topology is ScanTopology.UNKNOWN else None,
        )

    make_fake_oft(monkeypatch)
    monkeypatch.setattr(
        fb, "classify_boundary", lambda *a, **k: _report(ScanTopology.LIMITED, **k)
    )
    _scan(tmp_path).run()          # stored: limited @ default tolerances

    # a resume with new thresholds hits a transient classification failure:
    # the good stored report must survive, with its OLD tolerances
    make_fake_oft(monkeypatch)
    monkeypatch.setattr(
        fb, "classify_boundary", lambda *a, **k: _report(ScanTopology.UNKNOWN, **k)
    )
    result = _scan(tmp_path, active_tolerance=1.0e-2).run(resume=True)
    for case in result.cases:
        assert case.topology["topology"] == "limited"
        assert case.topology["active_tolerance"] == pytest.approx(2.0e-3)

    # once the failure clears, the next resume re-classifies to the new knobs
    make_fake_oft(monkeypatch)
    monkeypatch.setattr(
        fb, "classify_boundary", lambda *a, **k: _report(ScanTopology.LIMITED, **k)
    )
    result = _scan(tmp_path, active_tolerance=1.0e-2).run(resume=True)
    for case in result.cases:
        assert case.topology["active_tolerance"] == pytest.approx(1.0e-2)
        payload = json.loads(case.manifest.read_text(encoding="utf-8"))
        assert payload["topology"]["active_tolerance"] == pytest.approx(1.0e-2)


def test_resume_reloads_succeeded_cases_without_solving(tmp_path, monkeypatch):
    make_fake_oft(monkeypatch)
    scan = _scan(tmp_path)
    first = scan.run()
    assert all(case.ok for case in first.cases)

    calls, _ = make_fake_oft(monkeypatch)
    second = _scan(tmp_path).run(resume=True)
    names = [entry[0] for entry in calls]
    assert "solve" not in names                      # everything reloaded
    assert [case.status.value for case in second.cases] == ["succeeded"] * 3
    assert second.cases[2].achieved["Ip"] == pytest.approx(51.0e3)


def _preview_preserving_artifacts(scan, previous):
    paths = [previous.manifest]
    for case in previous.cases:
        paths.extend([case.manifest, case.gfile])

    def snapshot():
        return {path: path.read_bytes() if path.exists() else None for path in paths}

    before = snapshot()
    preview = scan.dry_run()
    assert snapshot() == before
    return preview


_INVALID_MATERIALIZED = [
    {"PF2": 320},
    *[{"PF1": value, "PF2": 320} for value in (
        np.nan, np.inf, -np.inf, None, False, "-640", [-640], 10**400,
    )],
    {"PF1": -640, "PF2": 320, "extra": np.nan},
    {"PF1": -640, "PF2": 320, "  ": 0},
    [["PF1", -640], ["PF2", 320]],
]


@pytest.mark.parametrize("currents", [
    *_INVALID_MATERIALIZED,
    {"PF1": -640, "PF2": 320, 1: 0},
    {"PF1": -640, "PF2": np.bool_(False)},
    {"PF1": -640, "PF2": np.complex128(320)},
    {"PF1": -640, "PF2": np.timedelta64(320, "s")},
])
def test_invalid_materialized_currents_fail_before_export(tmp_path, monkeypatch, currents):
    calls, _ = make_fake_oft(monkeypatch)
    scan = _scan(tmp_path, refine_on_failure=2)
    valid = {"PF1": -640, "PF2": 320}
    readings = Mock(side_effect=[(valid, None), (currents, None), (valid, None)])
    monkeypatch.setattr(fb.import_oft().TokaMaker, "get_coil_currents", readings)

    first, failed, last = scan.run().cases
    assert first.ok and last.ok and last.continuation_from == first.case_id
    assert failed.status is fb.CaseStatus.FAILED
    assert "materialized" in failed.error
    assert failed.gfile is None
    assert json.loads(failed.manifest.read_text())["status"] == "failed"
    assert [c[1] for c in calls if c[0] == "save_eqdsk"] == [str(first.gfile), str(last.gfile)]
    assert [c[0] for c in calls].count("solve") == 3
    assert any(c[0] == "set_psi" for c in calls)
    assert scan.dry_run().cases[1].status is fb.CaseStatus.FAILED


def test_distinct_materialized_currents_round_trip(tmp_path, monkeypatch):
    calls, _ = make_fake_oft(monkeypatch)
    currents = MappingProxyType({
        "PF1": np.int64(0), "PF2": np.float32(12.5), "extra": np.longdouble(-1.25),
    })
    monkeypatch.setattr(
        fb.import_oft().TokaMaker, "get_coil_currents", lambda self: (currents, None)
    )
    scan = _scan(tmp_path)
    first = scan.run()
    calls.clear()
    assert len(_preview_preserving_artifacts(scan, first).succeeded) == 3
    for result in (first, scan.run(resume=True)):
        assert len(result.succeeded) == 3
        middle = result.cases[1]
        assert middle.commanded_currents == {"PF1": -640, "PF2": 320}
        assert middle.materialized_currents == {"PF1": 0, "PF2": 12.5, "extra": -1.25}
    assert not any(c[0] == "solve" for c in calls)


@pytest.mark.parametrize("field, value", [
    ("root", []),
    ("case_id", "another_case"),
    ("index", True),
    ("index", 0),
    ("requested", {"PF2": {"offset_A": 1.0}}),
    ("requested", {"PF2": {"offset_A": False}}),
    ("commanded_currents_A", {"PF1": 99}),
    ("commanded_currents_A", {"PF1": -640, "PF2": 321}),
    ("materialized_currents_A", None),
    *[("materialized_currents_A", currents) for currents in _INVALID_MATERIALIZED],
    ("achieved", None),
    *[("achieved_ip", value)
      for value in (True, False, "51000", [51000.0], {"Ip": 51000.0}, 10**400)],
    ("solver_x_points", None),
    ("solver_x_points", [None]),
    ("solver_x_points", [[0.45]]),
    ("solver_x_points", [[0.45, "bad"]]),
    ("solver_x_points", [[True, 0.0]]),
    ("discontinuity", None),
    ("topology", 2),
    ("d_r_sep", "bad"),
    *[("solver_diverted", value) for value in (0, 1, 1.0, "true", [], {})],
    *[("topology_tag", value)
      for value in ("Limited", "bogus", "", 1, True, ["limited"], {"limited": 1})],
    ("refinement_history", None),
    ("refinement_history", [None]),
    *[("refinement_history", [{"step": value}]) for value in (True, 0, -1, 1.0, "1", None)],
    *[("refinement_history", [{flag: value}])
      for flag in ("converged", "target_retry") for value in (1, 0, "false", None)],
    *[("refinement_history", [{"commanded": currents}]) for currents in (
        None, {"PF2": 270}, {"PF1": -640, "PF2": 270, "extra": 0},
        *[{"PF1": -640, "PF2": value} for value in (True, "270", np.nan, np.inf, 10**400)],
    )],
    ("refinement_history", [{"target_retry": True, "commanded": {"PF1": -640, "PF2": 321}}]),
    ("refinement_history", [{"target_retry": True, "converged": False}]),
    ("refinement_history", [{"target_retry": True, "converged": True}, {"step": 2}]),
    ("refinement_history", [{"converged": True, "error": "Exceeded maxits"}]),
    # A succeeded record cannot carry an explicit top-level error of any kind.
    *[("error", value) for value in (
        "Exceeded maxits", "post-solve bookkeeping failed: validation failed",
        " ", False, True, 0, 1, 0.0, [], ["Exceeded maxits"], {}, {"message": "x"})],
    ("missing_gfile", None),
    ("empty_gfile", None),
])
def test_malformed_case_reruns_only_once(tmp_path, monkeypatch, field, value):
    calls, _ = make_fake_oft(monkeypatch)
    scan = _scan(tmp_path)
    first = scan.run()
    middle = first.cases[1]
    if field == "missing_gfile":
        middle.gfile.unlink()
    elif field == "empty_gfile":
        middle.gfile.write_bytes(b"")
    else:
        payload = json.loads(middle.manifest.read_text())
        if field == "root":
            payload = value
        elif field == "d_r_sep":
            payload["topology"][field] = value
        elif field == "topology_tag":
            payload["topology"]["topology"] = value
        elif field == "achieved_ip":
            payload["achieved"]["Ip"] = value
        else:
            payload[field] = value
        middle.manifest.write_text(json.dumps(payload))

    _assert_middle_reruns_once(scan, first, calls)


@pytest.mark.parametrize("field, value", [
    *[("topology_tag", tag.value) for tag in fb.ScanTopology],
    ("topology_tag", None),
    ("topology_tag", "absent"),
    ("topology", None),
    ("topology", "absent"),
    *[("solver_diverted", value) for value in (True, False, None, "absent")],
    # Missing, null and the empty string written on success are not errors.
    *[("error", value) for value in ("", None, "absent")],
    # Legacy missing/null and non-finite float Ip are unavailable diagnostics written by
    # the runner; zero, signed, and off-target values are valid.
    *[("achieved_ip", value) for value in (
        0, 0.0, -51000.0, 51000, 99999.5, None, "absent", np.nan, np.inf, -np.inf)],
])
def test_wellformed_tags_are_not_malformed_cases(tmp_path, monkeypatch, field, value):
    calls, _ = make_fake_oft(monkeypatch)
    scan = _scan(tmp_path)
    middle = scan.run().cases[1]
    payload = json.loads(middle.manifest.read_text())
    target, key = {
        "topology_tag": (payload["topology"], "topology"),
        "achieved_ip": (payload["achieved"], "Ip"),
    }.get(field, (payload, field))
    if value == "absent":
        target.pop(key, None)
    else:
        target[key] = value
    middle.manifest.write_text(json.dumps(payload))

    calls.clear()
    result = scan.run(resume=True)
    assert len(result.succeeded) == 3
    assert [call[0] for call in calls].count("solve") == 0


@pytest.mark.parametrize("duplicate", [
    '"status": "failed"',
    '"status": "succeeded"',
    '"gs_converged": false',
    '"gs_converged": true',
    "nested_current",
])
def test_duplicate_manifest_keys_rerun_only_once(tmp_path, monkeypatch, duplicate):
    calls, _ = make_fake_oft(monkeypatch)
    scan = _scan(tmp_path)
    first = scan.run()
    middle = first.cases[1]
    payload = json.loads(middle.manifest.read_text())
    assert payload["status"] == "succeeded" and payload["gs_converged"] is True
    if duplicate == "nested_current":
        assert payload["commanded_currents_A"] == {"PF1": -640, "PF2": 320}
        payload["commanded_currents_A"] = "__DUPLICATE__"
        text = json.dumps(payload).replace(
            '"__DUPLICATE__"', '{"PF1": -640, "PF2": 320, "PF1": -640}'
        )
    else:
        # The later original key wins under plain json.loads, hiding the conflict.
        text = "{" + duplicate + ", " + json.dumps(payload)[1:]
    middle.manifest.write_text(text)
    with pytest.raises(ValueError, match="duplicate"):
        fb._load_case_manifest(middle.manifest)

    _assert_middle_reruns_once(scan, first, calls)


def test_same_key_in_distinct_objects_is_not_duplicate(tmp_path):
    manifest = tmp_path / "case.json"
    manifest.write_text(
        '{"requested": {"PF2": {"offset_A": 0.0}}, '
        '"commanded_currents_A": {"PF1": -640, "PF2": 320}, '
        '"refinement_history": [{"step": 1}, {"step": 2}], "x": NaN}'
    )
    record = fb._load_case_manifest(manifest)
    assert record["commanded_currents_A"] == {"PF1": -640, "PF2": 320}
    assert [entry["step"] for entry in record["refinement_history"]] == [1, 2]
    assert np.isnan(record["x"])


def _assert_middle_reruns_once(scan, first, calls):
    middle = first.cases[1]
    calls.clear()
    dry = _preview_preserving_artifacts(scan, first)
    expected = ["succeeded", "pending", "succeeded"]
    assert [case.status.value for case in dry.cases] == expected
    assert dry.cases[1].manifest is None
    assert [c["status"] for c in json.loads(dry.manifest.read_text())["cases"]] == expected
    assert not calls

    for solves in (1, 0):
        calls.clear()
        result = scan.run(resume=True)
        assert len(result.succeeded) == 3
        assert result.cases[1].commanded_currents == {"PF1": -640, "PF2": 320}
        assert [call[0] for call in calls].count("solve") == solves
        assert [c[1] for c in calls if c[0] == "save_eqdsk"] == [str(middle.gfile)] * solves


@pytest.mark.parametrize("continuation", [False, True])
def test_switching_continuation_invalidates_every_case_once(tmp_path, monkeypatch, continuation):
    calls, _ = make_fake_oft(monkeypatch)
    original = _scan(tmp_path, continuation=not continuation)
    for case in original.dry_run().cases:
        assert json.loads(case.manifest.read_text())["continuation"] is original.continuation
    first = original.run()
    changed = _scan(tmp_path, continuation=continuation)
    assert [c.config_sha for c in changed.cases] == [c.config_sha for c in original.cases]

    calls.clear()
    dry = _preview_preserving_artifacts(changed, first)
    assert all(c.status is fb.CaseStatus.PENDING and c.manifest is None for c in dry.cases)
    preview = json.loads(dry.manifest.read_text())
    assert preview["continuation"] is continuation
    assert [c["status"] for c in preview["cases"]] == ["pending"] * 3
    assert not calls

    result = changed.run(resume=True)
    names = [call[0] for call in calls]
    assert names.count("solve") == 3
    assert names.count("init_psi") == (1 if continuation else 3)
    assert json.loads(result.manifest.read_text())["continuation"] is continuation
    for i, case in enumerate(result.cases):
        payload = json.loads(case.manifest.read_text())
        assert payload["continuation"] is continuation
        expected = result.cases[i - 1].case_id if continuation and i else None
        assert payload["continuation_from"] == case.continuation_from == expected

    calls.clear()
    assert len(_preview_preserving_artifacts(changed, result).succeeded) == 3
    assert len(changed.run(resume=True).succeeded) == 3
    assert not any(call[0] == "solve" for call in calls)


@pytest.mark.parametrize("continuation, evidence", [
    (True, {}), (False, {}), (True, {"continuation": None}),
    (True, {"continuation": 1}), (False, {"continuation": 0}),
    (True, {"continuation": "true"}), (False, {"continuation": "false"}),
])
def test_invalid_continuation_reruns_only_affected_case(tmp_path, monkeypatch, continuation, evidence):
    calls, _ = make_fake_oft(monkeypatch)
    scan = _scan(tmp_path, continuation=continuation)
    first = scan.run()
    manifest = first.cases[1].manifest
    payload = json.loads(manifest.read_text())
    payload.pop("continuation", None)
    payload.update(evidence)
    manifest.write_text(json.dumps(payload))

    _assert_middle_reruns_once(scan, first, calls)
    # A resumed predecessor provides no live flux, even with continuation enabled.
    repaired = json.loads(manifest.read_text())
    assert repaired["continuation"] is continuation
    assert repaired["continuation_from"] is None
    assert repaired["continuation_break"] is continuation


_MIDPOINT = {"step": 1, "commanded": {"PF1": -640, "PF2": 270}, "converged": True}
_RETRY = {
    "step": 1, "commanded": {"PF1": -640, "PF2": 320}, "converged": True, "target_retry": True,
}


@pytest.mark.parametrize("history", [
    [_RETRY],
    [_MIDPOINT],
    [_MIDPOINT, {**_RETRY, "commanded": {"PF1": -640, "PF2": 320.00000000000006}}],
    [_MIDPOINT, {**_RETRY, "converged": False}],
    [_MIDPOINT, {**_RETRY, "step": 2}],
    [_MIDPOINT, {**_RETRY, "target_retry": False}],
    [{**_MIDPOINT, "step": 2}, {**_RETRY, "step": 2}],
    [{**_MIDPOINT, "converged": False}, _RETRY],
    [{**_MIDPOINT, "converged": False}, _MIDPOINT, _RETRY],
    [{**_MIDPOINT, "converged": False}, {**_MIDPOINT, "step": 3}, {**_RETRY, "step": 3}],
    [_MIDPOINT, {**_RETRY, "converged": False}, _MIDPOINT, _RETRY],
    [_MIDPOINT, _RETRY, {**_MIDPOINT, "step": 2}, {**_RETRY, "step": 2}],
])
def test_contradictory_refinement_reruns_only_once(tmp_path, monkeypatch, history):
    calls, _ = make_fake_oft(monkeypatch)
    scan = _scan(tmp_path, refine_on_failure=3)
    first = scan.run()
    manifest = first.cases[1].manifest
    payload = json.loads(manifest.read_text())
    payload["refinement_history"] = history
    manifest.write_text(json.dumps(payload))
    _assert_middle_reruns_once(scan, first, calls)


def test_resume_generated_refinements_with_smaller_budget(tmp_path, monkeypatch):
    calls, _ = make_fake_oft(monkeypatch)
    failure = ValueError("maxits")
    # Fail the initial target, the first midpoint and the second step's retry.
    solve = Mock(side_effect=[None, failure, failure, None, failure, None, None, None])
    with monkeypatch.context() as patch:
        patch.setattr(fb.import_oft().TokaMaker, "solve", solve)
        first = _scan(tmp_path, refine_on_failure=3).run()
    history = first.cases[1].refinement_history
    assert [attempt["step"] for attempt in history] == [1, 2, 2, 3, 3]
    assert [attempt["converged"] for attempt in history] == [False, True, False, True, True]

    scan = _scan(tmp_path, refine_on_failure=0)
    calls.clear()
    assert len(_preview_preserving_artifacts(scan, first).succeeded) == 3
    assert scan.run(resume=True).cases[1].refinement_history == history
    assert not any(call[0] == "solve" for call in calls)


def _generated_refinement_scan(tmp_path, monkeypatch):
    """Run the 5-attempt log: failed, converged midpoint, failed retry, midpoint, retry."""
    calls, _ = make_fake_oft(monkeypatch)
    failure = ValueError("maxits")
    solve = Mock(side_effect=[None, failure, failure, None, failure, None, None, None])
    with monkeypatch.context() as patch:
        patch.setattr(fb.import_oft().TokaMaker, "solve", solve)
        first = _scan(tmp_path, refine_on_failure=3).run()
    history = [dict(attempt) for attempt in first.cases[1].refinement_history]
    assert [attempt["converged"] for attempt in history] == [False, True, False, True, True]
    assert history[4]["target_retry"] is True and "error" not in history[1]
    return calls, first, history


@pytest.mark.parametrize("index", [1, 4])  # converged midpoint, successful final retry
@pytest.mark.parametrize("error", [
    "Exceeded maxits", " ", False, True, 0, 0.0, [], ["Exceeded maxits"], {}, {"message": "x"},
])
def test_converged_refinement_with_error_reruns_once(tmp_path, monkeypatch, index, error):
    calls, first, history = _generated_refinement_scan(tmp_path, monkeypatch)
    history[index]["error"] = error
    manifest = first.cases[1].manifest
    payload = json.loads(manifest.read_text())
    payload["refinement_history"] = history
    manifest.write_text(json.dumps(payload))
    _assert_middle_reruns_once(_scan(tmp_path, refine_on_failure=3), first, calls)


@pytest.mark.parametrize("edits", [
    {1: None, 4: None},
    {1: "", 4: ""},
    {0: False, 2: {"message": "x"}},  # failed attempts keep any recorded error
    {0: [], 2: " "},
])
def test_resume_preserves_compatible_refinement_errors(tmp_path, monkeypatch, edits):
    calls, first, history = _generated_refinement_scan(tmp_path, monkeypatch)
    for index, error in edits.items():
        history[index]["error"] = error
    manifest = first.cases[1].manifest
    payload = json.loads(manifest.read_text())
    payload["refinement_history"] = history
    manifest.write_text(json.dumps(payload))

    scan = _scan(tmp_path, refine_on_failure=3)
    calls.clear()
    assert len(_preview_preserving_artifacts(scan, first).succeeded) == 3
    assert scan.run(resume=True).cases[1].refinement_history == tuple(history)
    assert not any(call[0] == "solve" for call in calls)


@pytest.mark.parametrize("history", [
    [],
    [{"legacy": {"note": "old probe"}}],
    [{"step": 7, "converged": False}, {"target_retry": True, "converged": True}],
    # Sparse entries without convergence or with a failure keep any error.
    [{"step": 7, "error": "Exceeded maxits"}, {"converged": False, "error": False},
     {"target_retry": True, "converged": True, "error": None}],
    [{**_MIDPOINT, "commanded": {"PF1": -600, "PF2": 300}, "extra": 42}, _RETRY],
])
def test_resume_preserves_legacy_refinements(tmp_path, monkeypatch, history):
    calls, _ = make_fake_oft(monkeypatch)
    scan = _scan(tmp_path)
    first = scan.run()
    manifest = first.cases[1].manifest
    payload = json.loads(manifest.read_text())
    del payload["continuation_from"]
    payload["refinement_history"] = history
    manifest.write_text(json.dumps(payload))

    calls.clear()
    assert len(_preview_preserving_artifacts(scan, first).succeeded) == 3
    assert scan.run(resume=True).cases[1].refinement_history == tuple(history)
    assert not any(call[0] == "solve" for call in calls)


@pytest.mark.parametrize("index, continuation, history", [
    (0, True, {"refinement_history": [{"step": 1}]}),
    (1, False, {"refinement_history": [_MIDPOINT, _RETRY]}),
    (0, True, {"continuation_from": "legacy"}),
    (0, True, {"continuation_break": True}),
    (1, False, {"continuation_from": "case_000"}),
    (1, False, {"continuation_break": True}),
    (1, True, {"continuation_break": True}),  # already has a parent
    *[(1, True, {"continuation_break": value}) for value in (None, 0, 1, "false")],
    *[(1, True, {"continuation_from": value}) for value in (
        False, 0, [], "", " \t", "case_001", "case_001_old", "case_002",
        "case_1000_old", "case_" + "9" * 5000,
    )],
])
def test_checked_scan_retries_only_contradictory_history(
    tmp_path, monkeypatch, index, continuation, history
):
    from test_tokamaker_lcfs_validation import _fake_exports, _valid_exports

    fake = _fake_exports(monkeypatch)
    _valid_exports(fake, 10000, 20000, 30000, 40000)
    config = _config(tmp_path, eqdsk_validate_lcfs=True, eqdsk_nr=4, eqdsk_nz=3)
    scan = _scan(tmp_path, config=config, continuation=continuation)
    first = scan.run()
    assert len(first.succeeded) == 3
    manifest = first.cases[index].manifest
    payload = json.loads(manifest.read_text())
    payload.update(history)
    manifest.write_text(json.dumps(payload))
    original = [case.gfile.read_bytes() for case in first.cases]

    fake.calls.clear()
    dry = _preview_preserving_artifacts(scan, first)
    expected = ["succeeded"] * 3
    expected[index] = "pending"
    assert [case.status.value for case in dry.cases] == expected
    assert dry.cases[index].manifest is None
    assert [c["status"] for c in json.loads(dry.manifest.read_text())["cases"]] == expected
    assert not fake.calls

    for solves in (1, 0):
        fake.calls.clear()
        result = scan.run(resume=True)
        assert len(result.succeeded) == 3
        assert [call[0] for call in fake.calls].count("solve") == solves
        assert [c.index for c in result.cases if c.gfile.read_bytes() != original[c.index]] == [index]
        repaired = json.loads(manifest.read_text())
        assert repaired["continuation_from"] is None
        assert repaired["continuation_break"] is (continuation and index > 0)


@pytest.mark.parametrize("history", [
    {}, {"continuation_from": None}, {"continuation_break": True},
    {"continuation_from": "opaque legacy id"}, {"continuation_from": "case_999legacy"},
    {"continuation_from": "case_000_old"}, {"continuation_from": "case_001"},
])
def test_resume_preserves_valid_start_history(tmp_path, monkeypatch, history):
    calls, _ = make_fake_oft(monkeypatch)
    scan = _scan(tmp_path)
    first = scan.run()
    manifest = first.cases[2].manifest
    payload = json.loads(manifest.read_text())
    del payload["continuation_from"], payload["continuation_break"]
    payload.update(history)
    payload["discontinuity"] = {}  # force refresh to write the manifest
    manifest.write_text(json.dumps(payload))

    calls.clear()
    assert len(_preview_preserving_artifacts(scan, first).succeeded) == 3
    for _ in range(2):
        last = scan.run(resume=True).cases[2]
        assert last.ok and last.continuation_from == history.get("continuation_from")
        assert last.continuation_break is history.get("continuation_break", False)
        saved = json.loads(manifest.read_text())
        assert saved["discontinuity"]["reference"] == first.cases[1].case_id
        assert {k: saved[k] for k in ("continuation_from", "continuation_break") if k in saved} == history
    assert not any(call[0] == "solve" for call in calls)


def test_resume_keeps_old_parent_after_command_change_and_failed_case_recovery(tmp_path, monkeypatch):
    make_fake_oft(monkeypatch, solve_error="Exceeded maxits", solve_error_at=2)
    first, failed, last = _scan(tmp_path).run().cases
    assert first.ok and not failed.ok and last.continuation_from == first.case_id

    calls, _ = make_fake_oft(monkeypatch)
    changed = _scan(tmp_path, controls={"PF2": {"offset_A": [-50., 0., 100.]}})
    assert changed.cases[0].case_id != first.case_id
    assert changed.dry_run().cases[2].ok
    for solves in (2, 0):
        calls.clear()
        result = changed.run(resume=True)
        assert len(result.succeeded) == 3
        assert [call[0] for call in calls].count("solve") == solves
        saved = json.loads(last.manifest.read_text())
        assert saved["continuation_from"] == first.case_id
        assert saved["discontinuity"]["reference"] == failed.case_id


def test_resume_defaults_for_absent_legacy_case_fields(tmp_path, monkeypatch):
    calls, _ = make_fake_oft(monkeypatch)
    scan = _scan(tmp_path)
    first = scan.run()
    middle = first.cases[1]
    payload = json.loads(middle.manifest.read_text())
    for field in (
        "case_id", "index", "requested", "commanded_currents_A", "materialized_currents_A",
        "achieved", "solver_x_points", "discontinuity", "topology", "refinement_history",
    ):
        del payload[field]
    middle.manifest.write_text(json.dumps(payload))

    calls.clear()
    assert len(_preview_preserving_artifacts(scan, first).succeeded) == 3
    resumed = scan.run(resume=True).cases[1]
    assert resumed.ok and resumed.requested == middle.requested
    assert resumed.commanded_currents == middle.commanded_currents
    assert resumed.materialized_currents == {}
    assert resumed.achieved == {} and resumed.solver_x_points == ()
    assert not any(call[0] == "solve" for call in calls)


def test_same_scan_resumes_only_matching_mesh_bytes(tmp_path, monkeypatch):
    calls, _ = make_fake_oft(monkeypatch)
    scan = _scan(tmp_path)
    mesh = scan.base_inputs.mesh_file
    digest = Mock(wraps=fb._mesh_sha256)
    monkeypatch.setattr(fb, "_mesh_sha256", digest)
    # Equal-sized files differing only beyond the first chunk.
    prefix = bytes(1024 * 1024)
    previous = None
    for suffix, solves in [(b"A", 3), (b"A", 0), (b"B", 3), (b"B", 0), (b"A", 3)]:
        content = prefix + suffix
        mesh.write_bytes(content)
        digest.reset_mock()
        dry = scan.dry_run() if previous is None else _preview_preserving_artifacts(scan, previous)
        digest.assert_called_once_with(mesh)
        expected = "pending" if solves else "succeeded"
        assert [case.status.value for case in dry.cases] == [expected] * 3
        preview = json.loads(dry.manifest.read_text())
        assert [case["status"] for case in preview["cases"]] == [expected] * 3

        calls.clear()
        digest.reset_mock()
        previous = scan.run(resume=True)
        digest.assert_called_once_with(mesh)
        assert [entry[0] for entry in calls].count("solve") == solves
        assert len(previous.succeeded) == 3
        expected_digest = hashlib.sha256(content).hexdigest()
        for case in previous.cases:
            assert json.loads(case.manifest.read_text())["mesh_sha256"] == expected_digest


@pytest.mark.parametrize("neck_zmax", [None, 0.45])
def test_resolved_limiter_controls_preview_and_resume_with_fixed_mesh(
    tmp_path, monkeypatch, neck_zmax
):
    calls, _ = make_fake_oft(monkeypatch)
    config = _config(tmp_path, lim_zmax=0.3, neck_limiter_zmax=neck_zmax)
    config.mesh_file.write_bytes(b"fixed mesh")
    controls = {"PF2": {"offset_A": [0.0]}}
    workdir = tmp_path / "scan"
    first = fb.scan(_build_ods(), controls=controls, config=config, workdir=workdir).run()
    original = first.cases[0]
    assert original.achieved["lcfs_inside_wall"] is True
    assert original.achieved["lcfs_wall_excursion_m"] == 0.0
    before = json.loads(original.manifest.read_text())
    points = workdir / "limiter_points.dat"
    if neck_zmax is not None:
        assert np.loadtxt(points, skiprows=1)[:, 0].max() == pytest.approx(0.6)

    ods = _build_ods()
    ods["wall.description_2d.0.limiter.unit.0.outline.r"] = np.array([0.2, 0.42, 0.42, 0.2])
    changed = fb.scan(ods, controls=controls, config=config, workdir=workdir)
    dry = _preview_preserving_artifacts(changed, first)
    assert dry.cases[0].status is fb.CaseStatus.PENDING
    assert dry.cases[0].manifest is None
    assert json.loads(dry.manifest.read_text())["cases"][0]["status"] == "pending"

    for solves in (1, 0):
        calls.clear()
        result = changed.run(resume=True)
        assert [entry[0] for entry in calls].count("solve") == solves
        case = result.cases[0]
        assert case.ok and case.achieved["lcfs_inside_wall"] is False
        assert case.achieved["lcfs_wall_excursion_m"] == pytest.approx(0.03)
        after = json.loads(case.manifest.read_text())
        assert after["config_sha256"] == before["config_sha256"]
        assert after["mesh_sha256"] == before["mesh_sha256"]
        assert after["limiter_sha256"] != before["limiter_sha256"]
        assert _preview_preserving_artifacts(changed, result).cases[0].ok
    if neck_zmax is None:
        assert not points.exists()
    else:
        assert np.loadtxt(points, skiprows=1)[:, 0].max() == pytest.approx(0.42)


def test_missing_and_malformed_limiter_digests_rerun_once(tmp_path, monkeypatch):
    calls, _ = make_fake_oft(monkeypatch)
    scan = _scan(tmp_path)
    pending = scan.dry_run()
    digest = json.loads(pending.cases[0].manifest.read_text())["limiter_sha256"]
    first = scan.run()
    for index, case in enumerate(first.cases[:2]):
        payload = json.loads(case.manifest.read_text())
        assert payload.pop("limiter_sha256") == digest
        if index == 1:
            payload["limiter_sha256"] = [digest]
        case.manifest.write_text(json.dumps(payload))

    dry = _preview_preserving_artifacts(scan, first)
    assert [case.ok for case in dry.cases] == [False, False, True]
    for solves in (2, 0):
        calls.clear()
        result = scan.run(resume=True)
        assert [entry[0] for entry in calls].count("solve") == solves
        assert len(result.succeeded) == 3
        for case in result.cases:
            assert json.loads(case.manifest.read_text())["limiter_sha256"] == digest


def test_missing_mesh_stays_pending_until_run_builds_it(tmp_path, monkeypatch):
    calls, _ = make_fake_oft(monkeypatch)
    scan = _scan(tmp_path)
    first = scan.run()
    mesh = scan.base_inputs.mesh_file
    mesh.unlink()

    def unexpected_call(*args, **kwargs):
        pytest.fail("dry run must not require OFT or build a mesh")

    with monkeypatch.context() as preview:
        preview.setattr(fb, "import_oft", unexpected_call)
        preview.setattr(fb, "get_oft_env", unexpected_call)
        preview.setattr(fb, "build_tokamaker_mesh", unexpected_call)
        dry = _preview_preserving_artifacts(scan, first)
    assert not mesh.exists()
    assert all(case.status is fb.CaseStatus.PENDING for case in dry.cases)
    assert all(case.manifest is None for case in dry.cases)

    def build_mesh(geometry, path, config):
        path.write_bytes(b"rebuilt")
        return path

    monkeypatch.setattr(fb, "build_tokamaker_mesh", build_mesh)
    calls.clear()
    result = scan.run(resume=True)
    assert [entry[0] for entry in calls].count("solve") == 3
    expected_digest = hashlib.sha256(b"rebuilt").hexdigest()
    for case in result.cases:
        assert json.loads(case.manifest.read_text())["mesh_sha256"] == expected_digest


def test_missing_and_malformed_mesh_digests_rerun_once(tmp_path, monkeypatch):
    calls, _ = make_fake_oft(monkeypatch)
    scan = _scan(tmp_path)
    first = scan.run()
    for case, evidence in zip(first.cases, [{}, {"mesh_sha256": "invalid"}]):
        payload = json.loads(case.manifest.read_text())
        del payload["mesh_sha256"]
        payload.update(evidence)
        case.manifest.write_text(json.dumps(payload))

    dry = _preview_preserving_artifacts(scan, first)
    assert [case.ok for case in dry.cases] == [False, False, True]
    for solves in (2, 0):
        calls.clear()
        assert len(scan.run(resume=True).succeeded) == 3
        assert [entry[0] for entry in calls].count("solve") == solves
        assert len(scan.dry_run().succeeded) == 3


@pytest.mark.parametrize("scale, expected_solves", [(1, 0), (2, 3)])
def test_unheld_ods_ip_controls_dry_run_and_resume(tmp_path, monkeypatch, scale, expected_solves):
    calls, _ = make_fake_oft(monkeypatch)
    ods = _build_ods()
    kwargs = dict(ods=ods, config=_config(tmp_path), hold=("profile_shape",))
    original = _scan(tmp_path, **kwargs)
    first = original.run()
    paths = [first.manifest, *(case.manifest for case in first.cases)]
    before = {path: path.read_bytes() for path in paths}
    assert original.base_inputs.targets == {"Ip": 32000.}

    ods["magnetics.ip.0.data"] *= scale
    scan = _scan(tmp_path, **kwargs)
    assert scan.cases[0].config_sha == original.cases[0].config_sha
    assert scan.held == original.held
    assert scan.base_inputs.targets == {"Ip": 32000. * scale}
    calls.clear()
    dry = scan.dry_run()
    expected = "pending" if expected_solves else "succeeded"
    assert [case.status.value for case in dry.cases] == [expected] * 3
    assert sum(case.manifest is None for case in dry.cases) == expected_solves
    assert {path: path.read_bytes() for path in paths} == before
    preview = json.loads(dry.manifest.read_text())
    assert [case["status"] for case in preview["cases"]] == [expected] * 3
    assert preview["prescribed_targets"] == scan.base_inputs.targets

    resumed = scan.run(resume=True)
    assert [entry[0] for entry in calls].count("solve") == expected_solves
    assert len(resumed.succeeded) == 3
    for case in resumed.cases:
        payload = json.loads(case.manifest.read_text())
        assert payload["prescribed_targets"] == scan.base_inputs.targets
        assert payload["held"] == scan.held
        assert payload["achieved"]["Ip"] == pytest.approx(51000.)


def test_signed_ods_f0_controls_dry_run_and_resume(tmp_path, monkeypatch):
    calls, _ = make_fake_oft(monkeypatch)
    monkeypatch.setattr("OpenFUSIONToolkit.__version__", "26.9", raising=False)
    ods = _build_ods()
    original = _scan(tmp_path, ods=ods)
    targets = {"Ip": 32000.}
    before = {}
    for f0, solves in [
        (0.06, 3), (0.06, 0), (0.12, 3), (0.12, 0), (0.06, 3),
        (-0.06, 3), (-0.06, 0),
    ]:
        ods["tf.b_field_tor_vacuum_r.data"] = np.full(2, f0)
        scan = _scan(tmp_path, ods=ods)
        assert [c.config_sha for c in scan.cases] == [c.config_sha for c in original.cases]
        assert scan.held == original.held
        assert scan.base_inputs.targets == targets
        calls.clear()
        dry = scan.dry_run()
        expected = "pending" if solves else "succeeded"
        assert [case.status.value for case in dry.cases] == [expected] * 3
        assert {path: path.read_bytes() for path in before} == before
        preview = json.loads(dry.manifest.read_text())
        assert preview["F0_T_m"] == f0
        assert [case["status"] for case in preview["cases"]] == [expected] * 3

        result = scan.run(resume=True)
        assert len(result.succeeded) == 3
        assert [entry[0] for entry in calls].count("solve") == solves
        assert [entry[1] for entry in calls if entry[0] == "set_targets"] == [targets] * solves
        paths = [result.manifest, *(case.manifest for case in result.cases)]
        before = {path: path.read_bytes() for path in paths}
        for data in before.values():
            payload = json.loads(data)
            assert payload["F0_T_m"] == f0
            assert payload["prescribed_targets"] == targets
            assert payload["held"] == original.held


@pytest.mark.parametrize("interrupt_at", ["export", "manifest"])
def test_interrupted_export_invalidates_only_its_case(tmp_path, monkeypatch, interrupt_at):
    class Interrupted(BaseException):
        pass

    calls, _ = make_fake_oft(monkeypatch)
    first = _scan(tmp_path).run()
    affected = first.cases[0]
    marker = affected.manifest.parent / fb.CASE_EXPORT_MARKER
    original = affected.gfile.read_bytes()
    paths = [first.manifest, *(case.manifest for case in first.cases)]
    before = {path: path.read_bytes() for path in paths}

    ods = _build_ods()
    ods["tf.b_field_tor_vacuum_r.data"] = np.full(2, 0.12)
    changed = _scan(tmp_path, ods=ods)
    assert changed.base_inputs.f0 == 0.12
    replacement = b"replacement for F0=0.12\n"
    write_json = fb._write_json_atomic

    def replace_gfile(mygs, path, config, run_info):
        assert path == affected.gfile
        path.write_bytes(replacement)
        if interrupt_at == "export":
            raise Interrupted("export")

    def interrupt_commit(path, payload):
        if path == affected.manifest:
            assert payload["status"] == "succeeded"
            raise Interrupted("manifest")
        return write_json(path, payload)

    with monkeypatch.context() as patch:
        patch.setattr(fb, "_save_eqdsk", replace_gfile)
        patch.setattr(fb, "_write_json_atomic", interrupt_commit)
        with pytest.raises(Interrupted, match=interrupt_at):
            changed.run(resume=True)

    marked_at = marker.stat().st_mtime_ns
    restored = _scan(tmp_path)
    assert restored.base_inputs.f0 == 0.06
    calls.clear()
    dry = restored.dry_run()
    expected = ["pending", "succeeded", "succeeded"]
    assert [case.status.value for case in dry.cases] == expected
    assert dry.cases[0].manifest is None
    preview = json.loads(dry.manifest.read_text())
    assert [case["status"] for case in preview["cases"]] == expected
    assert marker.stat().st_mtime_ns == marked_at
    assert {path: path.read_bytes() for path in paths} == before
    assert affected.gfile.read_bytes() == replacement
    assert not calls

    assert len(restored.run(resume=True).succeeded) == 3
    assert [entry[0] for entry in calls].count("solve") == 1
    assert [entry[1] for entry in calls if entry[0] == "save_eqdsk"] == [str(affected.gfile)]
    assert affected.gfile.read_bytes() == original
    assert not marker.exists()
    calls.clear()
    assert len(restored.run(resume=True).succeeded) == 3
    assert not any(entry[0] == "solve" for entry in calls)


@pytest.mark.parametrize("overrides, reusable", [
    ({}, False),
    ({"f0": 0.25, "bt0": 0.5, "major_r": 1.0}, True),
    ({"bt0": 0.5, "major_r": 0.5}, True),
])
def test_legacy_f0_requires_explicit_config(tmp_path, monkeypatch, overrides, reusable):
    calls, _ = make_fake_oft(monkeypatch)
    ods = _build_ods()
    cfg = _config(tmp_path, **overrides)
    first = _scan(tmp_path, ods=ods, config=cfg).run()
    for case in first.cases:
        payload = json.loads(case.manifest.read_text())
        assert payload.pop("F0_T_m") == (0.25 if reusable else 0.06)
        case.manifest.write_text(json.dumps(payload))

    # Even a matching scan manifest cannot prove an individual ODS case's F0.
    if reusable:
        ods["tf.b_field_tor_vacuum_r.data"] *= 2
    scan = _scan(tmp_path, ods=ods, config=cfg)
    calls.clear()
    assert all(case.ok == reusable for case in scan.dry_run().cases)
    scan.run(resume=True)
    assert [entry[0] for entry in calls].count("solve") == (0 if reusable else 3)


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("values", [
    (True, False, None), ("1.0", [1.0], {"value": 1.0}), (0., np.nan, np.inf),
])
def test_malformed_f0_never_falls_back_to_config(tmp_path, monkeypatch, explicit, values):
    calls, _ = make_fake_oft(monkeypatch)
    ods = _build_ods()
    ods["tf.b_field_tor_vacuum_r.data"] = np.ones(2)  # True == 1.0
    scan = _scan(tmp_path, ods=ods, config=_config(tmp_path, f0=1.0 if explicit else None))
    first = scan.run()
    for case, value in zip(first.cases, values):
        payload = json.loads(case.manifest.read_text())
        payload["F0_T_m"] = value
        case.manifest.write_text(json.dumps(payload))
    calls.clear()
    dry = scan.dry_run()
    assert all(case.status is fb.CaseStatus.PENDING and case.manifest is None for case in dry.cases)
    scan.run(resume=True)
    assert [entry[0] for entry in calls].count("solve") == 3


@pytest.mark.parametrize("f0", [0., np.inf])
def test_matching_invalid_f0_cannot_resume(tmp_path, monkeypatch, f0):
    calls, _ = make_fake_oft(monkeypatch)
    scan = _scan(tmp_path, config=_config(tmp_path, f0=f0))
    scan.run()
    calls.clear()
    assert all(case.status is fb.CaseStatus.PENDING for case in scan.dry_run().cases)
    scan.run(resume=True)
    assert [entry[0] for entry in calls].count("solve") == 3


def test_resolved_ods_shot_and_time_control_preview_and_resume(tmp_path, monkeypatch):
    calls, _ = make_fake_oft(monkeypatch)
    ods = _build_ods()
    # Keep all currents constant as the selected magnetics slice moves.
    for i in range(2):
        current = ods[f"pf_active.coil.{i}.current.data"]
        current[0] = current[1]
    ods["magnetics.ip.0.data"] = np.full(2, 32000.)
    cfg = _config(tmp_path, shot=None, time_index=1)
    baseline = _scan(tmp_path, ods=ods, config=cfg)
    before = {}
    for shot, time, name in [
        (39915, 0.32, "g039915.00320"),
        (39916, 0.32, "g039916.00320"),
        (39916, 0.3201, "g039916.00320"),
        (39916, 0.41, "g039916.00410"),
    ]:
        ods["dataset_description.data_entry.pulse"] = shot
        ods["magnetics.ip.0.time"] = np.array([0., time])
        for repeat in (False, True):
            scan = _scan(tmp_path, ods=ods, config=cfg)
            assert [c.config_sha for c in scan.cases] == [c.config_sha for c in baseline.cases]
            assert [c.commanded for c in scan.cases] == [c.commanded for c in baseline.cases]
            assert scan.held == baseline.held
            assert scan.base_inputs.targets == baseline.base_inputs.targets
            assert scan.base_inputs.f0 == baseline.base_inputs.f0
            calls.clear()
            dry = scan.dry_run()
            expected = "succeeded" if repeat else "pending"
            assert [case.status.value for case in dry.cases] == [expected] * 3
            if before and not repeat:
                assert all(case.manifest is None for case in dry.cases)
            assert {path: path.read_bytes() for path in before} == before
            assert not calls

            result = scan.run(resume=True)
            assert [entry[0] for entry in calls].count("solve") == (0 if repeat else 3)
            assert len(result.succeeded) == 3
            for case in result.cases:
                payload = json.loads(case.manifest.read_text())
                assert (payload["shot"], payload["time"]) == (shot, time)
                assert payload["gfile"] == case.gfile.name == name
            paths = [result.manifest, *(case.manifest for case in result.cases)]
            before = {path: path.read_bytes() for path in paths}


@pytest.mark.parametrize("overrides, reusable", [
    ({}, [True, True, True]),
    ({"shot": None}, [False, True, False]),
    ({"time_index": 1}, [True, False, False]),
])
def test_legacy_case_requires_each_missing_value_to_be_pinned(
    tmp_path, monkeypatch, overrides, reusable,
):
    calls, _ = make_fake_oft(monkeypatch)
    ods = _build_ods()
    ods["magnetics.ip.0.time"] = np.array([0., 0.32])
    ods["magnetics.ip.0.data"] = np.full(2, 32000.)
    cfg = _config(tmp_path, **overrides)
    first = _scan(tmp_path, ods=ods, config=cfg).run()
    for case, missing in zip(first.cases, [("shot",), ("time",), ("shot", "time")]):
        payload = json.loads(case.manifest.read_text())
        for key in missing:
            del payload[key]
        case.manifest.write_text(json.dumps(payload))

    # Explicit overrides win even when the ODS metadata changes. An index
    # cannot prove the time even when config.time happens to match the slice.
    if cfg.shot is not None:
        ods["dataset_description.data_entry.pulse"] = 39916
    if cfg.time_index is None:
        ods["magnetics.ip.0.time"] = np.array([0., 0.41])
    scan = _scan(tmp_path, ods=ods, config=cfg)
    calls.clear()
    assert [case.ok for case in scan.dry_run().cases] == reusable
    result = scan.run(resume=True)
    assert [entry[0] for entry in calls].count("solve") == reusable.count(False)
    assert all(case.gfile.name == "g039915.00320" for case in result.cases)


@pytest.mark.parametrize("field, values", [
    ("shot", [True, 1.0, "1"]),
    ("shot", [None, np.nan, np.inf]),
    ("time", [True, "1.0", [1.0]]),
    ("time", [None, np.nan, -np.inf]),
    ("gfile", ["g000002.01000", "g000001.01001", "./g000001.01000"]),
])
def test_invalid_case_identity_overrides_explicit_config(tmp_path, monkeypatch, field, values):
    calls, _ = make_fake_oft(monkeypatch)
    scan = _scan(tmp_path, config=_config(tmp_path, shot=1, time=1.0))
    first = scan.run()
    for case, value in zip(first.cases, values):
        payload = json.loads(case.manifest.read_text())
        if field == "gfile":
            # A readable file, even a different spelling of the same path, is insufficient.
            (case.gfile.parent / value).write_bytes(case.gfile.read_bytes())
        payload[field] = value
        case.manifest.write_text(json.dumps(payload))
    calls.clear()
    dry = scan.dry_run()
    assert all(case.status is fb.CaseStatus.PENDING and case.manifest is None for case in dry.cases)
    result = scan.run(resume=True)
    assert [entry[0] for entry in calls].count("solve") == 3
    assert all(case.gfile.name == "g000001.01000" for case in result.cases)


@pytest.mark.parametrize("path, value, hold, legacy", [
    ("prescribed_targets.V0", False, ("ip", "axis_position"), False),
    ("prescribed_targets.R0", True, ("ip", "axis_position"), False),
    ("prescribed_targets.V0", False, ("ip",), False),
    ("held.axis_position.v0", False, ("ip", "axis_position"), False),
    ("held.axis_position.r0", True, ("ip", "axis_position"), False),
    ("held.axis_position.v0", False, ("ip", "axis_position"), True),
    ("held.axis_position.r0", True, ("ip", "axis_position"), True),
    ("held.profile_shape.alpha_p_b", True, ("profile_shape",), False),
])
def test_boolean_prescription_reruns_only_once(tmp_path, monkeypatch, path, value, hold, legacy):
    calls, _ = make_fake_oft(monkeypatch)
    cfg = _config(tmp_path, r0_target=1., v0_target=0.)
    scan = _scan(tmp_path, config=cfg, hold=hold)
    first = scan.run()
    manifest = first.cases[1].manifest
    payload = json.loads(manifest.read_text())
    if legacy:
        del payload["prescribed_targets"]
    *parents, key = path.split(".")
    record = payload
    for parent in parents:
        record = record[parent]
    assert type(record[key]) in (int, float) and record[key] == value
    record[key] = value
    manifest.write_text(json.dumps(payload))

    _assert_middle_reruns_once(scan, first, calls)


def test_equivalent_numeric_prescriptions_resume(tmp_path, monkeypatch):
    calls, _ = make_fake_oft(monkeypatch)
    cfg = replace(_explicit(tmp_path), pax=1., v0_target=0.)
    scan = _scan(tmp_path, config=cfg, hold=("pax", "axis_position", "profile_shape"))
    first = scan.run()
    manifest = first.cases[1].manifest
    payload = json.loads(manifest.read_text())
    payload["prescribed_targets"].update(pax=1, V0=0)
    payload["held"]["pax"] = 1
    payload["held"]["axis_position"]["v0"] = -0.0
    original = json.dumps(payload)
    manifest.write_text(original)

    calls.clear()
    assert len(_preview_preserving_artifacts(scan, first).succeeded) == 3
    assert len(scan.run(resume=True).succeeded) == 3
    assert not any(call[0] == "solve" for call in calls)
    assert manifest.read_text() == original


def test_resume_compares_entire_target_mapping(tmp_path, monkeypatch):
    calls, _ = make_fake_oft(monkeypatch)
    scan = _scan(tmp_path, config=_config(tmp_path, ip_ratio=2., v0_target=0.))
    first = scan.run()
    for case in first.cases:
        payload = json.loads(case.manifest.read_text())
        targets = payload["prescribed_targets"]
        assert targets == {"Ip": 32000., "Ip_ratio": 2., "V0": 0.}
        if case.index == 0:
            targets["Ip_ratio"] = 3.
        elif case.index == 1:
            del targets["V0"]
        else:
            targets["pax"] = 100.
        case.manifest.write_text(json.dumps(payload))

    calls.clear()
    assert all(case.status is fb.CaseStatus.PENDING for case in scan.dry_run().cases)
    scan.run(resume=True)
    assert [entry[0] for entry in calls].count("solve") == 3


@pytest.mark.parametrize("hold, overrides, reusable", [
    (("ip", "profile_shape"), {}, True),
    (("profile_shape",), {}, False),
    (("ip", "pax", "axis_position"), {"pax": 100., "v0_target": 0.}, True),
    (("ip",), {"v0_target": 0.}, False),
])
def test_legacy_resume_requires_evidence_for_targets(tmp_path, monkeypatch, hold, overrides, reusable):
    calls, _ = make_fake_oft(monkeypatch)
    scan = _scan(tmp_path, hold=hold, config=_config(tmp_path, **overrides))
    first = scan.run()
    for case in first.cases:
        payload = json.loads(case.manifest.read_text())
        payload.pop("prescribed_targets")
        payload["achieved"]["Ip"] = 32000.  # output cannot establish a prescription
        case.manifest.write_text(json.dumps(payload))

    calls.clear()
    dry = scan.dry_run()
    assert all(case.ok == reusable for case in dry.cases)
    scan.run(resume=True)
    assert [entry[0] for entry in calls].count("solve") == (0 if reusable else 3)


def test_inactive_axis_target_stays_in_solver_and_resume_evidence(tmp_path, monkeypatch):
    calls, _ = make_fake_oft(monkeypatch)
    cfg = _config(tmp_path, r0_target=-1e99, v0_target=-0.02)
    scan = _scan(tmp_path, config=cfg, hold=("ip", "axis_position"))
    targets = {"Ip": 32000., "R0": -1e99, "V0": -0.02}
    held = {"ip": 32000., "axis_position": {"r0": None, "v0": -0.02}}
    first = scan.run()
    assert [entry[1] for entry in calls if entry[0] == "set_targets"] == [targets] * 3
    assert json.loads(first.manifest.read_text())["prescribed_targets"] == targets
    for case in first.cases:
        payload = json.loads(case.manifest.read_text())
        assert payload["prescribed_targets"] == targets
        assert payload["held"] == held
        if case.index == 0:
            payload["held"]["axis_position"]["r0"] = -1e99  # previously mislabeled
        elif case.index == 1:
            payload.pop("prescribed_targets")  # held alone cannot prove the disabled R0
        else:
            continue
        case.manifest.write_text(json.dumps(payload))

    calls.clear()
    assert [case.ok for case in scan.dry_run().cases] == [False, False, True]
    resumed = scan.run(resume=True)
    assert [entry[0] for entry in calls].count("solve") == 2
    for case in resumed.cases:
        payload = json.loads(case.manifest.read_text())
        assert payload["held"] == held
        assert payload["prescribed_targets"] == targets


def test_stale_holds_are_not_reused_or_relabelled(tmp_path, monkeypatch):
    make_fake_oft(monkeypatch)
    scan = _scan(tmp_path, config=_explicit(tmp_path))
    first = scan.run()
    stale = first.cases[0].manifest
    payload = json.loads(stale.read_text())
    payload["held"]["profile_shape"] = {"alpha_f_a": 1.5}  # old tabulated bookkeeping
    stale.write_text(json.dumps(payload))

    dry = scan.dry_run()
    assert [case.status.value for case in dry.cases] == ["pending", "succeeded", "succeeded"]
    assert dry.cases[0].manifest is None
    assert json.loads(stale.read_text()) == payload

    calls, _ = make_fake_oft(monkeypatch)
    resumed = scan.run(resume=True)
    assert [entry[0] for entry in calls].count("solve") == 1
    for case in resumed.cases:
        assert case.held == json.loads(case.manifest.read_text())["held"] == scan.held


def test_changed_hold_selection_does_not_inherit_old_manifest(tmp_path, monkeypatch):
    make_fake_oft(monkeypatch)
    _scan(tmp_path).run()
    result = _scan(tmp_path, hold=()).run(resume=True)
    assert json.loads(result.manifest.read_text())["held"] == {}
    for case in result.cases:
        assert case.ok
        assert case.held == json.loads(case.manifest.read_text())["held"] == {}


def test_resume_reruns_when_the_config_changed(tmp_path, monkeypatch):
    make_fake_oft(monkeypatch)
    _scan(tmp_path).run()

    calls, _ = make_fake_oft(monkeypatch)
    changed = _scan(tmp_path, config=_config(tmp_path, maxits=222))
    changed.run(resume=True)
    names = [entry[0] for entry in calls]
    assert names.count("solve") == 3                 # sha mismatch -> full rerun


def test_discontinuity_flags_topology_and_drsep_jumps(tmp_path, monkeypatch):
    make_fake_oft(monkeypatch)
    from vaft.code.tokamaker.topology import ScanTopology, TopologyReport

    sequence = iter([
        TopologyReport(topology=ScanTopology.LIMITED, d_r_sep=None),
        TopologyReport(topology=ScanTopology.NEAR_NULL, d_r_sep=0.04),
        TopologyReport(topology=ScanTopology.LOWER_SINGLE_NULL, d_r_sep=-0.01),
    ])
    monkeypatch.setattr(fb, "classify_boundary", lambda *a, **k: next(sequence))

    result = _scan(tmp_path).run()

    assert result.cases[1].discontinuity["topology_changed"] is True
    assert result.cases[2].discontinuity["topology_changed"] is True
    assert result.cases[2].discontinuity["d_r_sep_jump_m"] == pytest.approx(0.05)
    assert result.cases[2].discontinuity["flagged"] is True   # > 0.02 threshold
    assert result.cases[0].discontinuity == {"reference": None, "flagged": False}
