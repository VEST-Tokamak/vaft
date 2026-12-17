"""Hard pressure targets for power-law profiles, using the fake OFT solver."""

from math import nextafter

import pytest

from tokamaker_fakes import make_fake_oft, make_inputs
from vaft.code.tokamaker import TokaMakerConfig, run_tokamaker, run_tokamaker_evolution
from vaft.code.tokamaker.profiles import profile_targets


@pytest.mark.parametrize("controls", [
    {"R0": .38, "pax": 500.},
    {"R0": .38, "Ip_ratio": 0.},
    {"pax": 500., "Ip_ratio": -.5},
    {"R0": .38, "estore": 100.},
    {"R0": .38, "Dflux": 0.},
    {"pax": 500., "estore": 100.},
    {"pax": 500., "Dflux": -.01},
    {"Ip_ratio": nextafter(-1e98, 0.), "estore": 100.},
    {"Ip_ratio": 0., "Dflux": nextafter(-1e98, 0.)},
    {"estore": 100., "Dflux": .01},
    {"R0": .38, "pax": 500., "Ip_ratio": 1.5},
])
def test_power_law_rejects_conflicts_before_solve(tmp_path, monkeypatch, controls):
    calls, _ = make_fake_oft(monkeypatch)
    targets = {"Ip": 51e3, "V0": .01, **controls}
    inputs = make_inputs(tmp_path, targets=targets.copy())

    result = run_tokamaker(inputs, TokaMakerConfig(workdir=tmp_path))

    assert not result.ok
    assert "conflict" in result.error.lower()
    assert all(name in result.error for name in controls)
    assert inputs.targets == targets
    assert not {"set_targets", "solve"} & {entry[0] for entry in calls}
    assert calls[-1][0] == "reset"


@pytest.mark.parametrize("controls", [
    {"R0": .38, "Ip_ratio": -1e98},
    {"pax": 500., "Ip_ratio": -1e99},
    {"R0": -1e99, "pax": -1e99, "Ip_ratio": 0.},
    {"Ip_ratio": -.5},
    {"estore": 100., "Dflux": -1e98},
    {"pax": 500., "Dflux": -1e99},
    {"estore": -1e99, "Dflux": 0.},
    {"Dflux": -.01, "Ip_ratio": -1e98},
    {"estore": None, "Dflux": None},
])
def test_power_law_forwards_compatible_targets(tmp_path, monkeypatch, controls):
    calls, _ = make_fake_oft(monkeypatch)
    targets = {"Ip": 51e3, "V0": .01, **controls}
    inputs = make_inputs(tmp_path, targets=targets.copy())

    result = run_tokamaker(inputs, TokaMakerConfig(workdir=tmp_path))

    assert result.ok
    assert [entry[1] for entry in calls if entry[0] == "set_targets"] == [targets]
    assert sum(entry[0] == "solve" for entry in calls) == 1


def test_zero_radius_pressure_and_energy_are_not_active_for_conflict_detection():
    # Individual value validation remains the binding's responsibility.
    targets = {"R0": 0., "pax": 0., "estore": 0., "Ip_ratio": 1.}
    assert profile_targets(None, targets) == targets


def test_plasma_evolution_checks_shared_targets_but_vacuum_skips_them(tmp_path, monkeypatch):
    from test_tokamaker_evolve import _config, _evolution_inputs

    calls, _ = make_fake_oft(monkeypatch)
    inputs = _evolution_inputs(tmp_path)
    inputs.base.targets.update(pax=500., Ip_ratio=0.)
    with pytest.raises(ValueError, match="pax.*Ip_ratio"):
        run_tokamaker_evolution(inputs, _config(tmp_path))
    inputs.vacuum = True
    assert run_tokamaker_evolution(inputs, _config(tmp_path, evolve_vacuum=True)).ok
    assert "solve" not in [entry[0] for entry in calls]


def test_free_boundary_scan_checks_shared_targets_before_solve(tmp_path, monkeypatch):
    from test_tokamaker_free_boundary import _config, _scan

    calls, _ = make_fake_oft(monkeypatch)
    scan = _scan(tmp_path, config=_config(tmp_path, r0_target=.38, pax=500.))
    with pytest.raises(ValueError, match="R0.*pax"):
        scan.run()
    assert "solve" not in [entry[0] for entry in calls]
