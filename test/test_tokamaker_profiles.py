"""Canonical source shape, convention and OFT normalization contracts."""

from dataclasses import replace

import numpy as np
import pytest

from vaft.code.tokamaker import TokaMakerConfig, equilibrium_to_tokamaker_profiles
from vaft.code.tokamaker.profiles import profiles_for_config, profile_targets
from vaft.process.equilibrium import convert_cocos, solovev_example


@pytest.mark.parametrize("cocos", [1, 2, 7, 11, 12, 17])
def test_cocos_full_weber_per_radian_and_public_orientation(cocos):
    eq = solovev_example(resolution=33)
    actual = equilibrium_to_tokamaker_profiles(convert_cocos(eq, cocos))
    np.testing.assert_allclose(actual.psi_n, np.linspace(0, 1, len(eq.psi_1d)), atol=1e-14)
    np.testing.assert_allclose(actual.pprime, -2 * np.pi * eq.pprime)
    np.testing.assert_allclose(actual.ffprime, -2 * np.pi * eq.ffprime)
    assert actual.axis_pressure_Pa == pytest.approx(eq.pressure[0])
    assert actual.ip_A == pytest.approx(eq.ip)


def test_profile_order_and_toroidal_field_sign_do_not_flip_normalized_coordinate():
    eq = solovev_example(resolution=33)
    reversed_tables = replace(eq, psi_1d=eq.psi_1d[::-1], pprime=eq.pprime[::-1],
                              ffprime=eq.ffprime[::-1], pressure=eq.pressure[::-1], bt0=-eq.bt0)
    original = equilibrium_to_tokamaker_profiles(eq)
    reversed_result = equilibrium_to_tokamaker_profiles(reversed_tables)
    np.testing.assert_allclose(reversed_result.psi_n, original.psi_n)
    np.testing.assert_allclose(reversed_result.ffprime, original.ffprime)
    assert reversed_result.axis_pressure_Pa == pytest.approx(original.axis_pressure_Pa)


def test_negative_canonical_current_fails_explicitly():
    eq = solovev_example(resolution=33)
    eq = replace(eq, ip=-eq.ip, convention=replace(eq.convention, ip_sign=None))
    with pytest.raises(ValueError, match="positive canonical Ip"):
        equilibrium_to_tokamaker_profiles(eq)


def test_explicit_tables_and_pure_pressure_normalization():
    cfg = TokaMakerConfig(profile_mode="explicit", profile_tables={
        "psi_n": [0., .5, 1.], "pprime": [1., .5, 0.], "ffprime": [0., 0., 0.],
        "axis_pressure_Pa": 100.})
    profiles = profiles_for_config(cfg)
    assert profile_targets(profiles, {"Ip": 1e5}) == {"pax": 100.}
    assert profiles.solver_tables()["pp_prof"]["type"] == "linterp"
    with pytest.raises(ValueError, match="conflicts"):
        profile_targets(profiles, {"Ip": 1e5, "R0": .4})
    with pytest.raises(ValueError, match="spanning"):
        profiles_for_config(replace(cfg, profile_tables={**cfg.profile_tables, "psi_n": [0., .5, .8]}))


def test_zero_pressure_does_not_enable_axis_pressure_constraint():
    eq = solovev_example(resolution=33)
    eq = replace(eq, pprime=np.zeros_like(eq.pprime), pressure=np.zeros_like(eq.pressure))
    profiles = equilibrium_to_tokamaker_profiles(eq)
    assert profile_targets(profiles, {"Ip": 1e5}) == {"Ip": 1e5}
    assert profiles_for_config(TokaMakerConfig()) is None


def _table_config(pprime=1., ffprime=1.):
    return TokaMakerConfig(profile_mode="explicit", profile_tables={
        "psi_n": [0., 1.], "pprime": [pprime, 0.], "ffprime": [ffprime, 0.],
        "axis_pressure_Pa": 100. if pprime else 0.})


@pytest.mark.parametrize("ffprime", [1., 0.], ids=["mixed", "pure-pressure"])
@pytest.mark.parametrize("controls, conflict", [
    ({"estore": 1.}, "pax.*estore"),
    ({"Dflux": 0.}, "pax.*Dflux"),
    ({"Dflux": np.nextafter(-1e98, np.inf)}, "pax.*Dflux"),
    ({"pax": 50., "estore": 1.}, "pax.*estore"),
    ({"pax": 50., "Dflux": -1.}, "pax.*Dflux"),
    ({"pax": None, "estore": 1., "Dflux": np.nextafter(-1e98, 0.)}, "estore.*Dflux"),
])
def test_table_rejects_competing_active_targets(ffprime, controls, conflict):
    profiles = profiles_for_config(_table_config(ffprime=ffprime))
    targets = {"Ip": 1e5, **controls}
    with pytest.raises(ValueError, match=conflict):
        profile_targets(profiles, targets)
    assert targets == {"Ip": 1e5, **controls}


@pytest.mark.parametrize("name, value", [("estore", 1.), ("Dflux", 0.), ("Dflux", -1.)])
def test_zero_pressure_rejects_active_targets_with_or_without_ip(name, value):
    profiles = profiles_for_config(_table_config(pprime=0.))
    for targets in ({name: value}, {"Ip": 1e5, name: value}):
        with pytest.raises(ValueError, match=f"zero pressure source.*{name}"):
            profile_targets(profiles, targets)


@pytest.mark.parametrize("controls", [
    {"estore": None, "Dflux": None},
    {"estore": -1e99, "Dflux": -1e99},
    {"estore": None, "Dflux": np.nextafter(-1e98, -np.inf)},
    {"estore": None, "Dflux": -1e98},
])
def test_table_preserves_disabled_targets_and_normalization(controls):
    targets = {"Ip": 1e5, **controls}
    mixed = profiles_for_config(_table_config())
    pure = profiles_for_config(_table_config(ffprime=0.))
    zero = profiles_for_config(_table_config(pprime=0.))
    assert profile_targets(mixed, targets) == {**targets, "pax": 100.}
    assert profile_targets(pure, targets) == {**controls, "pax": 100.}
    assert profile_targets(zero, {**targets, "pax": 0.}) == targets
    assert targets == {"Ip": 1e5, **controls}


@pytest.mark.parametrize("pax", [None, -1e99, np.nextafter(-1e98, -np.inf)])
def test_zero_pressure_preserves_explicit_disabled_pax(pax):
    profiles = profiles_for_config(_table_config(pprime=0.))
    targets = {"Ip": 1e5, "pax": pax}
    assert profile_targets(profiles, targets) == {"Ip": 1e5, "pax": pax}
    assert targets == {"Ip": 1e5, "pax": pax}
    np.testing.assert_array_equal(profiles.pprime, [0., 0.])
    np.testing.assert_array_equal(profiles.ffprime, [1., 0.])


@pytest.mark.parametrize("pax", [1., -1., -1e98, np.nan, np.inf, -np.inf])
def test_zero_pressure_rejects_active_or_invalid_pax(pax):
    profiles = profiles_for_config(_table_config(pprime=0.))
    with pytest.raises(ValueError, match="zero pressure source|pax.*finite"):
        profile_targets(profiles, {"pax": pax})


@pytest.mark.parametrize("controls", [
    {"pax": 50.}, {"pax": None, "estore": 1.}, {"pax": None, "Dflux": 0.},
    {"pax": -1e99, "Dflux": -1.},
])
def test_table_respects_explicit_pax_with_one_active_target(controls):
    targets = {"Ip": 1e5, **controls}
    assert profile_targets(profiles_for_config(_table_config()), targets) == targets


@pytest.mark.parametrize("ip", [None, -1e99, 0., -1., np.nan, np.inf, -np.inf])
def test_table_dflux_requires_active_ip_even_with_profile_default(ip):
    profiles = replace(profiles_for_config(_table_config()), ip_A=1e5)
    targets = {"Ip": ip, "pax": -1e99, "Dflux": -1.}
    with pytest.raises(ValueError, match="Dflux.*active Ip"):
        profile_targets(profiles, targets)
    assert targets == {"Ip": ip, "pax": -1e99, "Dflux": -1.}


def test_mixed_table_dflux_uses_profile_ip_when_omitted():
    profiles = replace(profiles_for_config(_table_config()), ip_A=1e5)
    targets = {"pax": None, "Dflux": 0.}
    assert profile_targets(profiles, targets) == {**targets, "Ip": 1e5}
    assert targets == {"pax": None, "Dflux": 0.}


@pytest.mark.parametrize("ffprime, targets, conflict", [
    (1., {"Ip": 1e5, "estore": 1.}, "pax.*estore"),
    (1., {"Ip": 1e5, "Dflux": 0.}, "pax.*Dflux"),
    (1., {"pax": None, "Dflux": 0.}, "Dflux.*active Ip"),
    (0., {"Ip": 1e5, "pax": -1e99, "Dflux": -1.}, "Dflux.*active Ip.*ffprime"),
])
def test_runner_rejects_manual_table_conflict_before_set_targets(tmp_path, monkeypatch, ffprime, targets, conflict):
    import re

    from tokamaker_fakes import make_fake_oft, make_inputs
    from vaft.code.tokamaker import run_tokamaker

    calls, _ = make_fake_oft(monkeypatch)
    inputs = make_inputs(tmp_path, targets=targets.copy())
    result = run_tokamaker(inputs, replace(_table_config(ffprime=ffprime), workdir=tmp_path))
    assert not result.ok
    assert re.search(conflict, result.error)
    assert not {"set_targets", "solve"}.intersection(call[0] for call in calls)
    assert inputs.targets == targets


@pytest.mark.parametrize("cocos", [1, 2, 7, 11, 12, 17])
def test_prepared_inputs_bind_canonical_scales_and_respect_explicit_bt(tmp_path, cocos):
    from test_tokamaker_inputs import _build_ods
    from vaft.code.tokamaker import prepare_tokamaker_inputs

    eq = solovev_example(resolution=33)
    cfg = TokaMakerConfig(workdir=tmp_path, time=.4, profile_mode="equilibrium", profile_equilibrium=convert_cocos(eq, cocos))
    prepared = prepare_tokamaker_inputs(_build_ods(), cfg)
    assert prepared.targets["Ip"] == pytest.approx(eq.ip)
    assert prepared.targets["pax"] == pytest.approx(eq.pressure[0])
    assert prepared.f0 == pytest.approx(eq.r0 * eq.bt0)
    overridden = prepare_tokamaker_inputs(_build_ods(), replace(cfg, bt0=.2))
    assert overridden.f0 == pytest.approx(.2 * cfg.major_r)


@pytest.mark.parametrize("control", [{"R0": .4}, {"Ip_ratio": 1.}])
def test_zero_pressure_rejects_dependent_normalization_controls(control):
    cfg = TokaMakerConfig(profile_mode="explicit", profile_tables={
        "psi_n": [0., 1.], "pprime": [0., 0.], "ffprime": [1., 1.],
        "axis_pressure_Pa": 0.})
    with pytest.raises(ValueError, match="conflicts"):
        profile_targets(profiles_for_config(cfg), {"Ip": 1e5, **control})


def test_explicit_pressure_shape_requires_nonzero_integral():
    cfg = TokaMakerConfig(profile_mode="explicit", profile_tables={
        "psi_n": [0., 1.], "pprime": [1., -1.], "ffprime": [1., 1.],
        "axis_pressure_Pa": 100.})
    with pytest.raises(ValueError, match="nonzero integrated shape"):
        profiles_for_config(cfg)
