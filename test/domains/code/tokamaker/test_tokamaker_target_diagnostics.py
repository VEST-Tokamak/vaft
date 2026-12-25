"""Per-solve target evidence from the recording OFT fake."""

import json
from dataclasses import replace
from types import MappingProxyType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from tokamaker_fakes import make_fake_oft, make_inputs

from vaft.code.tokamaker import TokaMakerConfig, parse_stats_sidecar, profiles, run_tokamaker
from vaft.code.tokamaker._oft import import_oft
from vaft.code.tokamaker.refinement import ShapeRefinement
from vaft.code.tokamaker.runner import _sample_axis_pressure, _target_diagnostics


def _sidecar(path, target_atol=None):
    data = json.loads((path / "tokamaker_result.json").read_text())
    diagnostics = data["target_diagnostics"]
    json.dumps(diagnostics, allow_nan=False)
    assert diagnostics["native_enforcement"] == "unassessed"
    if target_atol:
        assert diagnostics["tolerance"] == target_atol
        assert diagnostics["acceptance_scope"] == "selected_targets_only"
        assert diagnostics["checks"].keys() == target_atol.keys()
    else:
        assert diagnostics["tolerance"] == diagnostics["acceptance"] == "unassessed"
        assert "checks" not in diagnostics and "acceptance_scope" not in diagnostics
    return data, diagnostics


def _unavailable(entry, reason):
    assert entry["status"] == "unavailable" and entry["reason"] == reason
    assert entry["achieved"] is None and entry["residual"] is None


def _profiles(psi, pressure):
    zeros = np.zeros_like(psi)
    return psi, zeros, zeros, pressure, zeros


def _record_samples(monkeypatch, calls, sample):
    def get_profiles(self, *, psi):
        calls.append(("get_profiles", psi.copy()))
        return sample(psi)

    monkeypatch.setattr(import_oft().TokaMaker, "get_profiles", get_profiles, raising=False)


@pytest.mark.parametrize("convention,axis,pressure,check", [
    (0, 0., 499., "within"), (np.int64(1), 1., 502., "outside"),
])
def test_pax_uses_active_equilibrium_axis(tmp_path, monkeypatch, convention, axis, pressure, check):
    calls, _ = make_fake_oft(monkeypatch)
    cls = import_oft().TokaMaker
    monkeypatch.setattr(cls, "psi_convention", 1 - convention, raising=False)
    monkeypatch.setattr(cls, "_tMaker_equil", SimpleNamespace(psi_convention=convention), raising=False)
    stats = {"P_ax": 500., "P_max": 500.}
    monkeypatch.setattr(cls, "get_stats", lambda self: stats)

    _record_samples(monkeypatch, calls, lambda psi: _profiles(psi, np.array([pressure])))
    targets = {"Ip": 51000., "pax": 500.}
    atol = {"pax": 1.}
    result = run_tokamaker(make_inputs(tmp_path, targets=targets), TokaMakerConfig(workdir=tmp_path),
                           target_atol=atol)
    data, diagnostics = _sidecar(tmp_path, atol)
    assert result.ok and data["stats"] == stats and result.scalars["target_diagnostics"] == diagnostics
    assert [c[0] for c in calls if c[0] in ("solve", "get_profiles", "reset")] == [
        "solve", "get_profiles", "reset"]
    (sample,) = [c[1] for c in calls if c[0] == "get_profiles"]
    assert sample.dtype == np.float64 and sample.shape == (1,) and sample[0] == axis
    assert diagnostics["evidence"]["pax"] == {
        "unit": "Pa", "source": "get_profiles.P", "psi_n": axis, "status": "available",
        "achieved": pressure, "residual": pressure - 500.}
    assert diagnostics["checks"] == {"pax": check}
    assert diagnostics["acceptance"] == ("pass" if check == "within" else "fail")


def test_unselected_ip_ratio_is_unsupported(tmp_path, monkeypatch):
    make_fake_oft(monkeypatch)
    inputs = make_inputs(tmp_path, targets={"Ip": 51000., "Ip_ratio": 2.})
    atol = {"Ip": 0.}
    result = run_tokamaker(inputs, TokaMakerConfig(workdir=tmp_path), target_atol=atol)
    _, diagnostics = _sidecar(tmp_path, atol)
    assert result.ok and diagnostics["checks"] == {"Ip": "within"}
    assert diagnostics["acceptance"] == "pass"
    _unavailable(diagnostics["evidence"]["Ip_ratio"], "unsupported_observation")


@pytest.mark.parametrize("targets,atol,error,reason", [
    ({"pax": 500.}, None, None, "unsupported_observation"),
    ({"pax": 500.}, {}, None, "unsupported_observation"),
    ({"pax": 500.}, {"Ip": 1.}, None, "unsupported_observation"),
    ({"pax": 0.}, {"Ip": 1.}, None, "unsupported_observation"),
    ({"Ip": 51000.}, {"pax": 1.}, None, None),
    ({"pax": 500.}, {"pax": 1.}, "solve failed", "solve_failed"),
    ({"pax": 0.}, {"pax": 1.}, "solve failed", "solve_failed"),
    ({"pax": 0.}, {"pax": 1.}, None, "inactive_prescription"),
    ({"pax": -1.}, {"pax": 1.}, None, "inactive_prescription"),
    *(({"pax": value}, {"pax": 1.}, None, "invalid_prescription")
      for value in (np.nan, np.inf, -np.inf, True, False, None)),
])
def test_pax_skips_sampling(tmp_path, monkeypatch, targets, atol, error, reason):
    calls, _ = make_fake_oft(monkeypatch, solve_error=error)
    cls = import_oft().TokaMaker
    monkeypatch.setattr(cls, "psi_convention", 0, raising=False)

    _record_samples(monkeypatch, calls, lambda psi: _profiles(psi, np.array([500.])))
    result = run_tokamaker(make_inputs(tmp_path, targets=targets), TokaMakerConfig(workdir=tmp_path),
                           target_atol=atol)
    _, diagnostics = _sidecar(tmp_path, atol)
    assert result.ok is (error is None)
    assert not any(c[0] == "get_profiles" for c in calls)
    if atol:
        assert diagnostics["acceptance"] == "unavailable"
    if reason is None:
        assert "pax" not in diagnostics["evidence"]
    else:
        entry = diagnostics["evidence"]["pax"]
        _unavailable(entry, reason)
        assert entry["source"] is None


def test_string_pax_skips_sampling():
    solver = SimpleNamespace(psi_convention=0, get_profiles=Mock())
    assert _sample_axis_pressure(solver, {"pax": "500"}, {"pax": 1.}) is None
    solver.get_profiles.assert_not_called()


def _unreadable_equilibrium(self):
    raise AttributeError("equilibrium unavailable")


@pytest.mark.parametrize("active", [
    None, SimpleNamespace(), property(_unreadable_equilibrium),
    *(SimpleNamespace(psi_convention=value) for value in (-1, 2, True, "0", .5, None)),
])
def test_invalid_equilibrium_never_uses_parent_axis(tmp_path, monkeypatch, active):
    calls, _ = make_fake_oft(monkeypatch)
    cls = import_oft().TokaMaker
    monkeypatch.setattr(cls, "_tMaker_equil", active, raising=False)
    monkeypatch.setattr(cls, "psi_convention", 0, raising=False)

    _record_samples(monkeypatch, calls, lambda psi: _profiles(psi, np.array([500.])))
    atol = {"pax": 0.}
    result = run_tokamaker(make_inputs(tmp_path, targets={"pax": 500.}),
                           TokaMakerConfig(workdir=tmp_path), target_atol=atol)
    _, diagnostics = _sidecar(tmp_path, atol)
    assert result.ok and diagnostics["checks"] == {"pax": "unavailable"}
    assert not any(c[0] == "get_profiles" for c in calls)


def _mutate_psi(psi):
    psi[:] = .001
    return _profiles(psi, np.array([500.]))


def _raise_native_error(psi):
    raise RuntimeError("native sampling failed")


@pytest.mark.parametrize("sample", [
    None, _raise_native_error, _mutate_psi, lambda psi: (psi,) * 4,
    lambda psi: _profiles(np.nextafter(psi, 1.), np.array([500.])),
    lambda psi: _profiles(np.ma.masked_array(psi, mask=True), np.array([500.])),
    lambda psi: _profiles(psi.reshape(1, 1), np.array([500.])),
    lambda psi: _profiles(np.array([0., 1.]), np.array([500.])),
    lambda psi: _profiles(psi, np.array([])),
    lambda psi: _profiles(psi, np.array([500., 1.])),
    lambda psi: _profiles(psi, np.array([[500.]])),
    lambda psi: _profiles(psi, np.array(500.)),
    lambda psi: _profiles(psi, np.array([np.nan])),
    lambda psi: _profiles(psi, np.array([np.inf])),
    lambda psi: _profiles(psi, np.array([500.+0j])),
    lambda psi: _profiles(psi, np.array([True])),
    lambda psi: _profiles(psi, np.array(["500"])),
    lambda psi: _profiles(psi, np.ma.masked_array([500.], mask=True)),
])
def test_invalid_pax_sample_is_unavailable(tmp_path, monkeypatch, sample):
    calls, _ = make_fake_oft(monkeypatch)
    cls = import_oft().TokaMaker
    monkeypatch.setattr(cls, "psi_convention", 0, raising=False)
    monkeypatch.setattr(cls, "get_stats", lambda self: {"P_ax": 500., "P_max": 500.})
    if sample is not None:
        _record_samples(monkeypatch, calls, sample)
    atol = {"pax": 1000.}
    result = run_tokamaker(make_inputs(tmp_path, targets={"pax": 500.}),
                           TokaMakerConfig(workdir=tmp_path), target_atol=atol)
    data, diagnostics = _sidecar(tmp_path, atol)
    assert result.ok and data["converged"] and not result.error
    assert sum(c[0] == "get_profiles" for c in calls) == int(sample is not None)
    assert diagnostics["checks"] == {"pax": "unavailable"}
    assert diagnostics["acceptance"] == "unavailable"
    _unavailable(diagnostics["evidence"]["pax"], "unsupported_observation")


@pytest.mark.parametrize("invalid", [
    {"ip": 1.}, {"V_0": 0.}, {"q_95": 1.}, {"P_ax": 1.}, {"Pax": 1.}, {1: 0.},
    {"Ip": -1.}, {"Ip": np.nan}, {"Ip": np.inf}, {"Ip": -np.inf},
    {"Ip": True}, {"Ip": np.bool_(False)}, {"Ip": None}, {"Ip": "1"},
    {"Ip": np.timedelta64(1, "ns")}, {"Ip": np.timedelta64(1, "s")},
    {"Ip": np.timedelta64("NaT", "ns")},
])
def test_invalid_target_atol_rejected_before_setup(tmp_path, monkeypatch, invalid):
    calls, _ = make_fake_oft(monkeypatch)
    with pytest.raises(ValueError, match="target_atol"):
        run_tokamaker(make_inputs(tmp_path), TokaMakerConfig(workdir=tmp_path), target_atol=invalid)
    assert not calls
    assert not (tmp_path / "tokamaker_result.json").exists()


def test_target_atol_requires_mapping_even_when_empty(tmp_path, monkeypatch):
    calls, _ = make_fake_oft(monkeypatch)
    with pytest.raises(TypeError, match="target_atol"):
        run_tokamaker(make_inputs(tmp_path), TokaMakerConfig(workdir=tmp_path), target_atol=[])
    assert not calls


@pytest.mark.parametrize("atol", [None, {}])
def test_no_selected_checks_preserves_unassessed_schema(tmp_path, monkeypatch, atol):
    make_fake_oft(monkeypatch)
    result = run_tokamaker(make_inputs(tmp_path), TokaMakerConfig(workdir=tmp_path), target_atol=atol)
    _, diagnostics = _sidecar(tmp_path)
    assert result.ok and result.scalars["target_diagnostics"] == diagnostics
    assert set(diagnostics) == {"requested", "prescribed", "evidence", "residual_convention",
                                "native_enforcement", "tolerance", "acceptance"}


@pytest.mark.parametrize("vertical", ["V0", "Z0"])
def test_acceptance_includes_exact_threshold_and_only_selected_targets(tmp_path, monkeypatch, vertical):
    calls, _ = make_fake_oft(monkeypatch)
    targets = {"Ip": 51000., "R0": .5, vertical: .02}
    tolerances = {"Ip": np.int64(0), vertical: np.float64(.02)}
    inputs = make_inputs(tmp_path, targets=targets.copy())
    result = run_tokamaker(inputs, TokaMakerConfig(workdir=tmp_path),
                           target_atol=MappingProxyType(tolerances))
    data, diagnostics = _sidecar(tmp_path, tolerances)
    assert result.ok and data["converged"] and result.scalars["target_diagnostics"] == diagnostics
    assert inputs.targets == data["targets"] == targets
    assert tolerances == {"Ip": 0, vertical: .02}
    assert [c for c in calls if c[0] in ("set_targets", "solve")] == [("set_targets", targets), ("solve", 1)]
    assert diagnostics["evidence"][vertical]["residual"] == -.02
    assert diagnostics["evidence"]["R0"]["residual"] == pytest.approx(-.1)
    assert diagnostics["checks"] == {"Ip": "within", vertical: "within"}
    assert diagnostics["acceptance"] == "pass"


@pytest.mark.parametrize("name,value", [("pax", 40.), ("Ip_ratio", 2.)])
@pytest.mark.parametrize("ip_atol,ip_check,acceptance", [
    (1000., "within", "unavailable"),
    (np.nextafter(1000., 0.), "outside", "fail"),
])
def test_signed_miss_dominates_unavailable_checks(
    tmp_path, monkeypatch, name, value, ip_atol, ip_check, acceptance
):
    make_fake_oft(monkeypatch)
    stats = {"Ip": 51000., "P_ax": 40., "q_95": 2.}
    monkeypatch.setattr(import_oft().TokaMaker, "get_stats", lambda self: stats)
    targets = {"Ip": 52000., "R0": 0., "V0": 0., "Z0": 0., name: value}
    atol = dict.fromkeys(targets, 0.)
    atol["Ip"] = ip_atol
    result = run_tokamaker(make_inputs(tmp_path, targets=targets), TokaMakerConfig(workdir=tmp_path),
                           target_atol=atol)
    data, diagnostics = _sidecar(tmp_path, atol)
    assert result.ok and data["converged"] and data["stats"] == stats
    assert diagnostics["evidence"]["Ip"]["residual"] == -1000.
    _unavailable(diagnostics["evidence"][name], "unsupported_observation")
    assert diagnostics["checks"] == {"Ip": ip_check, "R0": "unavailable", "V0": "within",
                                     "Z0": "unavailable", name: "unavailable"}
    assert diagnostics["acceptance"] == acceptance


def test_missing_measurement_and_absent_alias_cannot_pass(tmp_path, monkeypatch):
    make_fake_oft(monkeypatch)
    monkeypatch.setattr(import_oft().TokaMaker, "get_stats", lambda self: {"Ip": np.nan})
    inputs = make_inputs(tmp_path, targets={"Ip": 51000., "Z0": 0.})
    atol = {"Ip": 1.e6, "V0": 0.}
    result = run_tokamaker(inputs, TokaMakerConfig(workdir=tmp_path), target_atol=atol)
    data, diagnostics = _sidecar(tmp_path, atol)
    assert result.ok and np.isnan(data["stats"]["Ip"])
    assert "V0" not in diagnostics["evidence"]
    assert diagnostics["evidence"]["Z0"]["residual"] == 0.
    assert diagnostics["checks"] == {"Ip": "unavailable", "V0": "unavailable"}
    assert diagnostics["acceptance"] == "unavailable"


@pytest.mark.parametrize("vertical", ["V0", "Z0"])
def test_axis_and_current_are_observations_not_acceptance(tmp_path, monkeypatch, vertical):
    calls, _ = make_fake_oft(monkeypatch)
    targets = {"Ip": 51000., "R0": .37, vertical: .02}
    config = TokaMakerConfig(workdir=tmp_path, init_r0=.31, init_z0=-.1)
    result = run_tokamaker(make_inputs(tmp_path, targets=targets), config)

    data, diagnostics = _sidecar(tmp_path)
    assert result.ok and data["converged"]
    assert [c[1] for c in calls if c[0] == "set_targets"] == [targets]
    assert diagnostics["requested"] == diagnostics["prescribed"] == data["targets"] == targets
    assert diagnostics["residual_convention"] == "achieved - prescribed"
    evidence = diagnostics["evidence"]
    assert evidence["Ip"] == dict(unit="A", source="stats.Ip", status="available",
                                  achieved=51000., residual=0.)
    assert evidence["R0"] == dict(unit="m", source="o_point[0]", status="available",
                                  achieved=.4, residual=pytest.approx(.03))
    assert evidence[vertical] == dict(unit="m", source="o_point[1]", status="available",
                                     achieved=0., residual=-.02)


def test_zero_v0_overrides_z0_without_changing_setter_arguments(tmp_path, monkeypatch):
    calls, _ = make_fake_oft(monkeypatch)
    targets = {"Ip": 51000., "V0": 0., "Z0": .02}
    result = run_tokamaker(make_inputs(tmp_path, targets=targets.copy()), TokaMakerConfig(workdir=tmp_path))
    data, diagnostics = _sidecar(tmp_path)
    assert result.ok
    assert [c for c in calls if c[0] in ("set_targets", "solve")] == [("set_targets", targets), ("solve", 1)]
    assert diagnostics["requested"] == diagnostics["prescribed"] == data["targets"] == targets
    assert diagnostics["evidence"]["V0"] == dict(unit="m", source="o_point[1]", status="available",
                                               achieved=0., residual=0.)
    _unavailable(diagnostics["evidence"]["Z0"], "overridden_by_V0")


@pytest.mark.parametrize("value", [-1.e99, -1., 0.])
def test_inactive_current_and_radius_have_no_residual(tmp_path, monkeypatch, value):
    calls, _ = make_fake_oft(monkeypatch)
    targets = {"Ip": value, "R0": value, "Z0": 0.}
    result = run_tokamaker(make_inputs(tmp_path, targets=targets.copy()), TokaMakerConfig(workdir=tmp_path))
    data, diagnostics = _sidecar(tmp_path)
    assert result.ok and data["converged"]
    assert [c[1] for c in calls if c[0] == "set_targets"] == [targets]
    assert diagnostics["requested"] == diagnostics["prescribed"] == data["targets"] == targets
    for name in ("Ip", "R0"):
        _unavailable(diagnostics["evidence"][name], "inactive_prescription")
    assert diagnostics["evidence"]["Z0"]["residual"] == 0.


@pytest.mark.parametrize("vertical", ["V0", "Z0"])
@pytest.mark.parametrize("value,active", [
    (-1.e99, False), (-1.e98, False), (np.nextafter(-1.e98, 0.), True), (-.02, True),
])
def test_vertical_activation_after_alias_resolution(tmp_path, monkeypatch, vertical, value, active):
    calls, _ = make_fake_oft(monkeypatch)
    targets = {"Ip": 51000., vertical: value}
    if vertical == "V0":
        targets["Z0"] = .02
    result = run_tokamaker(make_inputs(tmp_path, targets=targets.copy()), TokaMakerConfig(workdir=tmp_path))
    data, diagnostics = _sidecar(tmp_path)
    assert result.ok and data["converged"]
    assert [c for c in calls if c[0] in ("set_targets", "solve")] == [("set_targets", targets), ("solve", 1)]
    assert diagnostics["requested"] == diagnostics["prescribed"] == data["targets"] == targets
    if vertical == "V0":
        _unavailable(diagnostics["evidence"]["Z0"], "overridden_by_V0")
    entry = diagnostics["evidence"][vertical]
    if active:
        assert entry == dict(unit="m", source="o_point[1]", status="available",
                             achieved=0., residual=-value)
    else:
        _unavailable(entry, "inactive_prescription")


@pytest.mark.parametrize("name,value", [("R0", .4), ("pax", 40.), ("Ip_ratio", 2.)])
@pytest.mark.parametrize("stats,axis", [
    ({"P_ax": 40., "q_95": 2.}, None),
    ({"Ip": np.nan, "P_ax": 40., "q_95": 2.}, np.array([np.inf, -np.inf])),
    ({"Ip": [51000.]}, []),
])
def test_missing_or_unsupported_observations(tmp_path, monkeypatch, stats, axis, name, value):
    make_fake_oft(monkeypatch)
    cls = import_oft().TokaMaker

    def get_stats(self):
        self.o_point = axis
        return stats

    monkeypatch.setattr(cls, "get_stats", get_stats)
    targets = {"Ip": 51000., "V0": 0., name: value, "unknown": 1.}
    result = run_tokamaker(make_inputs(tmp_path, targets=targets), TokaMakerConfig(workdir=tmp_path))
    data, diagnostics = _sidecar(tmp_path)
    assert result.ok and data["converged"]
    assert diagnostics["prescribed"] == targets
    for target in targets:
        reason = ("missing_or_nonfinite_observation" if target in ("Ip", "R0", "V0")
                  else "unsupported_observation")
        _unavailable(diagnostics["evidence"][target], reason)


@pytest.mark.parametrize("axis,selected", [
    ([.4], "R0"), ([.4, np.nan], "R0"), ([.4, False], "R0"),
    ([.4, [0.]], "R0"), ([.4, 0., 1.], "R0"),
    ([0., 0.], "V0"), ([-.4, 0.], "V0"), ([np.nan, 0.], "V0"),
    ([True, 0.], "V0"), (["0.4", 0.], "Z0"), ([np.inf, 0.], "Z0"),
    ([.4, 0., 1.], "Z0"), ([.4, None], None),
])
def test_invalid_axis_pair_preserves_current_evidence(tmp_path, monkeypatch, axis, selected):
    make_fake_oft(monkeypatch)

    def get_stats(self):
        self.o_point = axis
        return {"Ip": 51000.}

    monkeypatch.setattr(import_oft().TokaMaker, "get_stats", get_stats)
    vertical = "Z0" if selected == "Z0" else "V0"
    targets = {"Ip": 51000., "R0": .4, vertical: 0.}
    atol = {"Ip": 0.}
    if selected:
        atol[selected] = 0.
    inputs = make_inputs(tmp_path, targets=targets.copy())
    result = run_tokamaker(inputs, TokaMakerConfig(workdir=tmp_path), target_atol=atol)
    data, diagnostics = _sidecar(tmp_path, atol)
    assert result.ok and data["converged"] and data["coil_currents_A"] == inputs.coil_currents
    assert json.dumps(data["o_point"]) == json.dumps(axis)
    assert diagnostics["requested"] == diagnostics["prescribed"] == data["targets"] == targets
    assert diagnostics["evidence"]["Ip"]["residual"] == 0.
    for name in ("R0", vertical):
        _unavailable(diagnostics["evidence"][name], "missing_or_nonfinite_observation")
    assert diagnostics["checks"]["Ip"] == "within"
    if selected:
        assert diagnostics["checks"][selected] == "unavailable"
    assert diagnostics["acceptance"] == ("unavailable" if selected else "pass")


@pytest.mark.parametrize("fields,reason", [
    ({"gs_converged": None}, "solve_not_attempted"),
    ({"gs_converged": True}, "post_solve_verification_failed"),
    ({"gs_converged": False}, "solve_failed"),
    ({}, "solve_failed"),
    ({"gs_converged": 1}, "solve_failed"),
    ({"gs_converged": "true"}, "solve_failed"),
])
def test_nonconverged_target_reason(fields, reason):
    targets = {"Ip": 51000.}
    sidecar = {"converged": False, "stats": {"Ip": 51000.}, **fields}
    diagnostics = _target_diagnostics(
        sidecar, targets, targets, setter_attempted=True, target_atol={"Ip": 0.},
        axis_pressure=None)
    assert sidecar["converged"] is False
    _unavailable(diagnostics["evidence"]["Ip"], reason)
    assert diagnostics["checks"] == {"Ip": "unavailable"}
    assert diagnostics["acceptance"] == "unavailable"


@pytest.mark.parametrize("gs_converged", [None, True])
@pytest.mark.parametrize("prescribed,attempted,failure,reason", [
    (None, False, None, "setter_not_reached"),
    (None, True, None, "setter_failed"),
    ({"Ip": 51000.}, True, None, "not_prescribed"),
    ({"Z0": .01, "V0": 0.}, True, None, "overridden_by_V0"),
    ({"Z0": .01}, True, "seed_setter_failed", "seed_setter_failed"),
    ({"Z0": .01}, True, "restore_setter_failed", "restore_setter_failed"),
])
def test_target_reasons_take_precedence_over_solve_state(
    gs_converged, prescribed, attempted, failure, reason
):
    diagnostics = _target_diagnostics(
        {"converged": False, "gs_converged": gs_converged}, {"Z0": .01}, prescribed,
        setter_attempted=attempted, setter_failure=failure, target_atol={}, axis_pressure=None)
    _unavailable(diagnostics["evidence"]["Z0"], reason)


@pytest.mark.parametrize("stage", ["set_profiles", "init_psi", "set_isoflux"])
def test_setup_failure_after_prescription_skips_solve(tmp_path, monkeypatch, stage):
    calls, _ = make_fake_oft(monkeypatch)
    error = f"{stage} failed"
    monkeypatch.setattr(import_oft().TokaMaker, stage, Mock(side_effect=ValueError(error)),
                        raising=False)
    targets = {"Ip": 51000.}
    if stage != "set_isoflux":
        targets.update({"Z0": .01, "V0": 0.})
    inputs = make_inputs(tmp_path, targets=targets)
    refinement = None
    if stage == "set_isoflux":
        refinement = ShapeRefinement(
            [[.3, 0.], [.4, .1], [.5, 0.], [.4, -.1]], np.empty((0, 2)),
            inputs.coil_currents, {name: (-1000., 1000.) for name in inputs.coil_currents})
    atol = {"Ip": 1.e6}
    result = run_tokamaker(inputs, TokaMakerConfig(workdir=tmp_path),
                           refinement=refinement, target_atol=atol)
    data, diagnostics = _sidecar(tmp_path, atol)
    assert not result.ok and not data["converged"] and result.gfile is None
    assert result.error == data["error"] == error
    assert [c for c in calls if c[0] in ("set_targets", "solve", "save_eqdsk")] == [
        ("set_targets", targets)]
    assert diagnostics["requested"] == diagnostics["prescribed"] == targets
    assert diagnostics["checks"] == {"Ip": "unavailable"}
    assert diagnostics["acceptance"] == "unavailable"
    _unavailable(diagnostics["evidence"]["Ip"], "solve_not_attempted")
    if stage != "set_isoflux":
        _unavailable(diagnostics["evidence"]["V0"], "solve_not_attempted")
        _unavailable(diagnostics["evidence"]["Z0"], "overridden_by_V0")


@pytest.mark.parametrize("atol", [None, {"Ip": 1.e6}])
def test_failed_solve_has_no_achieved_values(tmp_path, monkeypatch, atol):
    make_fake_oft(monkeypatch, solve_error="no convergence")
    targets = {"Ip": 51000., "R0": .4, "Z0": -1.e98}
    result = run_tokamaker(make_inputs(tmp_path, targets=targets), TokaMakerConfig(workdir=tmp_path),
                           target_atol=atol)
    data, diagnostics = _sidecar(tmp_path, atol)
    if atol:
        assert diagnostics["checks"] == {"Ip": "unavailable"}
        assert diagnostics["acceptance"] == "unavailable"
    assert not result.ok and not data["converged"] and data["error"] == "no convergence"
    assert diagnostics["requested"] == diagnostics["prescribed"] == targets
    for name in targets:
        _unavailable(diagnostics["evidence"][name], "solve_failed")


def test_failure_before_setter_preserves_only_the_request(tmp_path, monkeypatch):
    calls, _ = make_fake_oft(monkeypatch)
    config = TokaMakerConfig(workdir=tmp_path, profile_mode="explicit", profile_tables={})
    result = run_tokamaker(make_inputs(tmp_path), config)
    data, diagnostics = _sidecar(tmp_path)
    assert not result.ok and not any(c[0] == "set_targets" for c in calls)
    assert diagnostics["requested"] == data["targets"] == {"Ip": 51000.}
    assert diagnostics["prescribed"] is None
    _unavailable(diagnostics["evidence"]["Ip"], "setter_not_reached")


@pytest.mark.parametrize("atol", [None, {"Ip": 1.e6}])
def test_rejected_targets_preserve_only_the_request(tmp_path, monkeypatch, atol):
    calls, _ = make_fake_oft(monkeypatch)

    def reject_targets(self, **kwargs):
        calls.append(("set_targets", kwargs))
        raise ValueError("targets rejected")

    monkeypatch.setattr(import_oft().TokaMaker, "set_targets", reject_targets)
    targets = {"Ip": 51000., "R0": .4}
    result = run_tokamaker(make_inputs(tmp_path, targets=targets), TokaMakerConfig(workdir=tmp_path),
                           target_atol=atol)
    data, diagnostics = _sidecar(tmp_path, atol)
    if atol:
        assert diagnostics["checks"] == {"Ip": "unavailable"}
        assert diagnostics["acceptance"] == "unavailable"
    assert not result.ok and not data["converged"] and data["error"] == "targets rejected"
    assert [c for c in calls if c[0] in ("set_targets", "solve")] == [("set_targets", targets)]
    assert diagnostics["requested"] == data["targets"] == targets
    assert diagnostics["prescribed"] is None
    for name in targets:
        _unavailable(diagnostics["evidence"][name], "setter_failed")


def test_nonfinite_prescription_and_residual_are_isolated(tmp_path, monkeypatch):
    make_fake_oft(monkeypatch)
    stats = {"Ip": -1.e308, "q_95": np.float32(np.nan)}
    monkeypatch.setattr(import_oft().TokaMaker, "get_stats", lambda self: stats)
    inputs = make_inputs(tmp_path, targets={"Ip": 1.e308, "R0": np.nan, "V0": .02})
    result = run_tokamaker(inputs, TokaMakerConfig(workdir=tmp_path))
    data, diagnostics = _sidecar(tmp_path)
    assert result.ok and data["converged"]
    assert np.isnan(data["stats"]["q_95"]) and np.isnan(data["targets"]["R0"])
    assert np.isnan(result.scalars["q_95"]) and np.isnan(result.scalars["targets"]["R0"])
    assert diagnostics["requested"]["R0"] is None and diagnostics["prescribed"]["R0"] is None
    _unavailable(diagnostics["evidence"]["Ip"], "nonfinite_residual")
    _unavailable(diagnostics["evidence"]["R0"], "invalid_prescription")
    assert diagnostics["evidence"]["V0"]["residual"] == -.02


def test_legacy_sidecar_without_target_diagnostics(tmp_path):
    path = tmp_path / "tokamaker_result.json"
    path.write_text(json.dumps({"stats": {"Ip": 51000.}, "targets": {"Ip": 52000.}}))
    assert parse_stats_sidecar(path) == {"Ip": 51000., "targets": {"Ip": 52000.}}


@pytest.mark.parametrize("atol", [None, {"Ip": 1.e6}, {"pax": 0.}])
def test_profile_normalization_excludes_seed_current(tmp_path, monkeypatch, atol):
    calls, _ = make_fake_oft(monkeypatch)
    config = TokaMakerConfig(workdir=tmp_path, profile_mode="explicit", profile_tables={
        "psi_n": [0., 1.], "pprime": [1., 0.], "ffprime": [0., 0.], "axis_pressure_Pa": 40.})
    profile = replace(profiles.profiles_for_config(config), ip_A=48000.)
    monkeypatch.setattr(profiles, "profiles_for_config", lambda config: profile)
    cls = import_oft().TokaMaker
    monkeypatch.setattr(cls, "psi_convention", 0, raising=False)

    def get_profiles(self, psi):
        calls.append(("get_profiles", psi.copy()))
        return _profiles(psi, np.full_like(psi, 39. if psi.size == 1 else 40.))

    monkeypatch.setattr(cls, "get_profiles", get_profiles, raising=False)
    inputs = make_inputs(tmp_path, targets={"Ip": 52000.})
    result = run_tokamaker(inputs, config, target_atol=atol)
    data, diagnostics = _sidecar(tmp_path, atol)
    if atol and "Ip" in atol:
        assert diagnostics["checks"] == {"Ip": "unavailable"}
        assert diagnostics["acceptance"] == "unavailable"
    assert result.ok and data["stats"]["Ip"] == 51000.
    assert diagnostics["requested"] == {"Ip": 52000.}
    assert diagnostics["prescribed"] == data["targets"] == {"pax": 40.}
    assert [c[1] for c in calls if c[0] == "set_targets"] == [
        {"pax": 40.}, {"Ip": 48000.}, {"pax": 40.}]
    _unavailable(diagnostics["evidence"]["Ip"], "not_prescribed")
    samples = [c[1].tolist() for c in calls if c[0] == "get_profiles"]
    if atol and "pax" in atol:
        assert sorted(samples) == [[0.], [0., 1.]]
        assert diagnostics["evidence"]["pax"]["residual"] == -1.
        assert diagnostics["checks"] == {"pax": "outside"}
        assert diagnostics["acceptance"] == "fail"
    else:
        assert samples == [[0., 1.]]
        _unavailable(diagnostics["evidence"]["pax"], "unsupported_observation")


@pytest.mark.parametrize("failure,reason", [
    ("seed", "seed_setter_failed"),
    # The seed setter succeeded, but init_psi failed before the first solve.
    ("init_psi", "solve_not_attempted"),
    ("restore", "restore_setter_failed"),
    ("solve", "solve_failed"),
])
def test_seeded_profile_failure_preserves_prescription(tmp_path, monkeypatch, failure, reason):
    error = "injected failure"
    calls, _ = make_fake_oft(monkeypatch, solve_error=error if failure == "solve" else None)
    config = TokaMakerConfig(workdir=tmp_path, profile_mode="explicit", profile_tables={
        "psi_n": [0., 1.], "pprime": [1., 0.], "ffprime": [0., 0.], "axis_pressure_Pa": 40.})
    profile = replace(profiles.profiles_for_config(config), ip_A=48000.)
    monkeypatch.setattr(profiles, "profiles_for_config", lambda config: profile)
    cls = import_oft().TokaMaker
    set_targets = cls.set_targets
    stages = iter(("initial", "seed", "restore"))

    def set_or_fail(self, **kwargs):
        set_targets(self, **kwargs)
        if next(stages) == failure:
            raise ValueError(error)

    def reject_init(self, *args):
        calls.append(("init_psi", *args))
        raise ValueError(error)

    monkeypatch.setattr(cls, "set_targets", set_or_fail)
    if failure == "init_psi":
        monkeypatch.setattr(cls, "init_psi", reject_init)
    inputs = make_inputs(tmp_path, targets={"Ip": 52000.})
    atol = {"Ip": 1.e6, "pax": 0.}
    result = run_tokamaker(inputs, config, target_atol=atol)
    data, diagnostics = _sidecar(tmp_path, atol)
    assert not result.ok and not data["converged"] and result.gfile is None
    assert result.error == data["error"] == error
    assert result.scalars["target_diagnostics"] == diagnostics
    assert diagnostics["requested"] == {"Ip": 52000.}
    assert diagnostics["prescribed"] == data["targets"] == {"pax": 40.}
    assert diagnostics["checks"] == {"Ip": "unavailable", "pax": "unavailable"}
    assert diagnostics["acceptance"] == "unavailable"
    _unavailable(diagnostics["evidence"]["Ip"], "not_prescribed")
    _unavailable(diagnostics["evidence"]["pax"], reason)
    expected = [("set_targets", {"pax": 40.}), ("set_targets", {"Ip": 48000.})]
    if failure != "seed":
        expected.append(("init_psi",))
    if failure in ("restore", "solve"):
        expected.append(("set_targets", {"pax": 40.}))
    if failure == "solve":
        expected.append(("solve", 1))
    assert [c[:1] if c[0] == "init_psi" else c for c in calls
            if c[0] in ("set_targets", "init_psi", "solve", "save_eqdsk")] == expected


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("targets,atol", [
    ({"Ip": 51000., "R0": .4}, None),
    ({"Ip": 51000., "R0": .4}, {"Ip": 1000., "R0": 0.}),
    ({"Ip": 51000., "pax": 500.}, {"Ip": 1000.}),
    ({"Ip": 51000., "pax": 500.}, {"Ip": 1000., "pax": 1.}),
])
def test_frozen_solve_has_independent_evidence(tmp_path, monkeypatch, fail, targets, atol):
    calls, _ = make_fake_oft(monkeypatch, solve_error="frozen failure" if fail else None, solve_error_at=2)
    cls = import_oft().TokaMaker
    for name in ("set_isoflux", "set_saddles", "set_coil_bounds"):
        monkeypatch.setattr(cls, name, lambda self, *args, **kwargs: None, raising=False)
    stats = {"Ip": np.array(50000.)}
    pressure = np.array([499.])
    _record_samples(monkeypatch, calls, lambda psi: _profiles(psi, pressure))
    solve = cls.solve

    def solve_in_place(self):
        self._tMaker_equil = SimpleNamespace(psi_convention=self._solve_count)
        if self._solve_count:
            self.o_point[:] = [.42, -.01]
            stats["Ip"][...] = 53000.
            pressure[:] = 502.
        solve(self)

    monkeypatch.setattr(cls, "solve", solve_in_place)
    monkeypatch.setattr(cls, "get_stats", lambda self: stats)
    inputs = make_inputs(tmp_path, targets=targets)
    refinement = ShapeRefinement(
        [[.3, 0.], [.4, .1], [.5, 0.], [.4, -.1]], np.empty((0, 2)),
        inputs.coil_currents, {name: (-1000., 1000.) for name in inputs.coil_currents})
    result = run_tokamaker(inputs, TokaMakerConfig(workdir=tmp_path),
                           refinement=refinement, verify_refinement=True, target_atol=atol)
    main, first = _sidecar(tmp_path, atol)
    frozen, second = _sidecar(tmp_path / "verified_free", atol)
    samples = [c[1].tolist() for c in calls if c[0] == "get_profiles"]
    if atol and "pax" in atol:
        assert samples == ([[0.]] if fail else [[0.], [1.]])
        assert first["evidence"]["pax"]["residual"] == -1.
        assert first["evidence"]["pax"]["psi_n"] == 0.
        if not fail:
            assert second["evidence"]["pax"]["residual"] == 2.
            assert second["evidence"]["pax"]["psi_n"] == 1.
    else:
        assert not samples
    if atol:
        assert first["checks"] == dict.fromkeys(atol, "within")
        assert first["acceptance"] == "pass"
        assert second["checks"] == dict.fromkeys(atol, "unavailable" if fail else "outside")
        assert second["acceptance"] == ("unavailable" if fail else "fail")
    assert result.ok and main["converged"]
    assert result.verified_free.ok is frozen["converged"] is (not fail)
    assert result.scalars["target_diagnostics"] == first
    assert result.verified_free.scalars["target_diagnostics"] == second
    assert [c[0] for c in calls if c[0] in ("set_targets", "solve")] == ["set_targets", "solve", "solve"]
    for diagnostics in (first, second):
        assert diagnostics["requested"] == diagnostics["prescribed"] == inputs.targets
        assert diagnostics["evidence"].keys() == inputs.targets.keys()
    assert main["o_point"] == [.4, 0.] and main["stats"]["Ip"] == 50000.
    assert first["evidence"]["Ip"]["residual"] == -1000.
    if "R0" in targets:
        assert first["evidence"]["R0"]["residual"] == 0.
    if fail:
        for name in inputs.targets:
            _unavailable(second["evidence"][name], "solve_failed")
    else:
        assert frozen["o_point"] == [.42, -.01] and frozen["stats"]["Ip"] == 53000.
        assert second["evidence"]["Ip"]["residual"] == 2000.
        if "R0" in targets:
            assert second["evidence"]["R0"]["residual"] == pytest.approx(.02)


@pytest.mark.parametrize("vertical", ["V0", "Z0"])
@pytest.mark.parametrize("z", [0., -.01])
def test_valid_vertical_observation_without_refinement(tmp_path, monkeypatch, vertical, z):
    make_fake_oft(monkeypatch)

    def get_stats(self):
        self.o_point[:] = [.4, z]
        return {"Ip": 51000.}

    monkeypatch.setattr(import_oft().TokaMaker, "get_stats", get_stats)
    inputs = make_inputs(tmp_path, targets={"Ip": 51000., vertical: z})
    atol = {vertical: 0.}
    result = run_tokamaker(inputs, TokaMakerConfig(workdir=tmp_path), target_atol=atol)
    data, diagnostics = _sidecar(tmp_path, atol)
    assert result.ok and data["o_point"] == [.4, z]
    assert diagnostics["evidence"][vertical] == {
        "unit": "m", "source": "o_point[1]", "status": "available", "achieved": z, "residual": 0.}
    assert diagnostics["checks"] == {vertical: "within"}


@pytest.mark.parametrize("invalid_ip_first", [True, False])
@pytest.mark.parametrize("ip,axis,stored_axis", [
    (np.timedelta64(51000, "ns"), np.array([1, 0], dtype="datetime64[ns]"), None),
    (np.timedelta64(51000, "s"), [1., np.timedelta64(0, "s")], [1., None]),
    (np.datetime64(51000, "ns"), [np.timedelta64(1, "ns"), 0.], [None, 0.]),
    (np.array(51000, dtype="datetime64[ns]"), np.array([1, 0], dtype="timedelta64[ns]"), None),
    (np.array(51000, dtype="timedelta64[ns]"), [1., np.datetime64(0, "ns")], [1., None]),
])
def test_temporal_observations_are_unavailable_per_solve(
    tmp_path, monkeypatch, invalid_ip_first, ip, axis, stored_axis
):
    make_fake_oft(monkeypatch)
    cls = import_oft().TokaMaker
    for name in ("set_isoflux", "set_saddles", "set_coil_bounds"):
        monkeypatch.setattr(cls, name, lambda self, *args, **kwargs: None, raising=False)

    def get_stats(self):
        invalid_ip = (self._solve_count == 1) == invalid_ip_first
        self.o_point = np.array([1, 0]) if invalid_ip else axis
        return {"Ip": ip if invalid_ip else np.array(51000), "q_95": np.float64(2.5)}

    monkeypatch.setattr(cls, "get_stats", get_stats)
    targets = {"Ip": 51000., "R0": 1.}
    atol = dict.fromkeys(targets, 0.)
    inputs = make_inputs(tmp_path, targets=targets)
    refinement = ShapeRefinement(
        [[.3, 0.], [.4, .1], [.5, 0.], [.4, -.1]], np.empty((0, 2)),
        inputs.coil_currents, {name: (-1000., 1000.) for name in inputs.coil_currents})
    result = run_tokamaker(inputs, TokaMakerConfig(workdir=tmp_path),
                           refinement=refinement, verify_refinement=True, target_atol=atol)
    for path, solve, invalid_ip in (
        (tmp_path, result, invalid_ip_first),
        (tmp_path / "verified_free", result.verified_free, not invalid_ip_first),
    ):
        data, diagnostics = _sidecar(path, atol)
        assert solve.ok and data["converged"]
        assert data["stats"] == {"Ip": None if invalid_ip else 51000, "q_95": 2.5}
        assert data["o_point"] == ([1, 0] if invalid_ip else stored_axis)
        assert solve.scalars["target_diagnostics"] == diagnostics
        assert diagnostics["acceptance"] == "unavailable"
        unavailable = {"Ip"} if invalid_ip else {"R0"}
        for name, target in targets.items():
            entry = diagnostics["evidence"][name]
            if name in unavailable:
                _unavailable(entry, "missing_or_nonfinite_observation")
                assert diagnostics["checks"][name] == "unavailable"
            else:
                assert entry["achieved"] == target and entry["residual"] == 0.
                assert diagnostics["checks"][name] == "within"


@pytest.mark.parametrize("valid_z,invalid_first", [(0., False), (-.01, True)])
def test_axis_pair_validated_per_solve(tmp_path, monkeypatch, valid_z, invalid_first):
    make_fake_oft(monkeypatch)
    cls = import_oft().TokaMaker
    for name in ("set_isoflux", "set_saddles", "set_coil_bounds"):
        monkeypatch.setattr(cls, name, lambda self, *args, **kwargs: None, raising=False)

    valid_axis, invalid_axis = [.4, valid_z], [.4, np.nan]
    primary, frozen = (invalid_axis, valid_axis) if invalid_first else (valid_axis, invalid_axis)

    def get_stats(self):
        self.o_point[:] = primary if self._solve_count == 1 else frozen
        return {"Ip": 51000.}

    monkeypatch.setattr(cls, "get_stats", get_stats)
    targets = {"Ip": 51000., "R0": .4}
    atol = dict.fromkeys(targets, 0.)
    inputs = make_inputs(tmp_path, targets=targets)
    refinement = ShapeRefinement(
        [[.3, 0.], [.4, .1], [.5, 0.], [.4, -.1]], np.empty((0, 2)),
        inputs.coil_currents, {name: (-1000., 1000.) for name in inputs.coil_currents})
    result = run_tokamaker(inputs, TokaMakerConfig(workdir=tmp_path),
                           refinement=refinement, verify_refinement=True, target_atol=atol)
    assert result.ok and result.verified_free.ok
    main, first = _sidecar(tmp_path, atol)
    verified, second = _sidecar(tmp_path / "verified_free", atol)
    np.testing.assert_equal(main["o_point"], primary)
    np.testing.assert_equal(verified["o_point"], frozen)
    valid, invalid = (second, first) if invalid_first else (first, second)
    assert valid["evidence"]["R0"] == {
        "unit": "m", "source": "o_point[0]", "status": "available", "achieved": .4, "residual": 0.}
    assert valid["checks"] == dict.fromkeys(atol, "within")
    assert valid["acceptance"] == "pass"
    assert invalid["checks"] == {"Ip": "within", "R0": "unavailable"}
    assert invalid["acceptance"] == "unavailable"
    _unavailable(invalid["evidence"]["R0"], "missing_or_nonfinite_observation")
