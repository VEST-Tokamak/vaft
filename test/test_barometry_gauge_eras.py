"""The saved pressure input switched from a PKR 251 to an IKR 251 at 46993."""

from __future__ import annotations

import numpy as np
import pytest

from vaft.machine_mapping.utils import calibrate_vest_signal, resolve_vest_diagnostic


def _pressure(shot: int, volts: float) -> float:
    config = resolve_vest_diagnostic(shot, "barometry_main")
    return float(calibrate_vest_signal(np.array([volts]), config["calibration"])[0])


@pytest.mark.parametrize(("shot", "name"), [(46992, "PKR-251 Main Gauge"), (46993, "IKR-251 Main Gauge")])
def test_the_gauge_identity_follows_the_shot(shot, name):
    config = resolve_vest_diagnostic(shot, "barometry_main")
    assert config["gauge"]["name"] == name
    assert config["source"]["field"] == 12


def test_pkr_formula_up_to_46992():
    assert _pressure(46992, 3.25) == pytest.approx(2.4 * 10 ** (1.667 * 3.25 - 11.46))


def test_ikr_formula_from_46993():
    assert _pressure(46993, 2.17) == pytest.approx(2.4 * 10 ** (2.0 * 2.17 - 10.625))


def test_the_base_and_fill_pressures_stay_continuous_across_the_change():
    """Era medians of the raw gauge output (every 10th shot 44000-48960).

    Base 3.24 V -> 2.17 V and fill 3.95 V -> 2.70 V: with the IKR formula on
    the new gauge both stay within a factor of 3 of the old era, where the PKR
    formula alone would put them 40-120x low.
    """
    for before, after in ((3.24, 2.17), (3.95, 2.70)):
        ratio = _pressure(46993, after) / _pressure(46992, before)
        assert 1 / 3 < ratio < 3
        assert _pressure(46992, after) / _pressure(46992, before) < 1 / 30


# --------------------------------------------------------------------------- #
# Gauge type identifiers (issue #2589)
# --------------------------------------------------------------------------- #

from omas import ODS  # noqa: E402

from vaft.machine_mapping import barometry as barometry_module  # noqa: E402
from vaft.machine_mapping.barometry import (  # noqa: E402
    GAUGE_TYPES,
    gauge_type,
    main_gauge_identity,
    main_gauge_port_reference,
    resolve_gauge_identity,
    vfit_barometry_dynamic,
    vfit_barometry_static,
)
from vaft.machine_mapping.utils import VestConfigurationError  # noqa: E402

ERAS = [
    (46992, "PKR-251 Main Gauge", -3, "Pirani-inverted magnetron hybrid", "PKR 251"),
    (46993, "IKR-251 Main Gauge", -1, "Inverted magnetron", "IKR 251"),
]


def test_the_standard_identifiers_are_the_dd_ones():
    assert GAUGE_TYPES[1][0] == "Penning"
    assert GAUGE_TYPES[2][0] == "Baratron"
    assert all(index < 0 for index in GAUGE_TYPES if index not in (1, 2))
    assert 0 not in GAUGE_TYPES
    names = [name for name, _ in GAUGE_TYPES.values()]
    assert len(set(names)) == len(names)


@pytest.mark.parametrize(("shot", "name", "index", "type_name", "model"), ERAS)
def test_the_registry_resolves_each_era_to_its_gauge_type(shot, name, index, type_name, model):
    identity = main_gauge_identity(shot)
    assert identity == {
        "name": name,
        "type_index": index,
        "type_name": type_name,
        "description": identity["description"],
    }
    assert model in identity["description"]
    assert identity["type_name"] != "Penning"


@pytest.mark.parametrize(("shot", "physical_number"), [(46992, 1), (46993, 4), (47176, 4), (49298, 4)])
def test_main_pressure_reference_is_the_shared_8l6_flange(shot, physical_number):
    geometry = main_gauge_port_reference(shot)
    assert geometry["port"] == "8L6"
    assert geometry["physical_gauge_number"] == physical_number
    assert geometry["r_m"] == pytest.approx(0.6475)
    assert geometry["z_m"] == pytest.approx(-0.9795)
    assert geometry["phi_rad"] == pytest.approx(2 * np.pi / 3)
    assert "CF6 flange outer face" in geometry["reference_plane"]
    assert geometry["cad_sources"][0]["occurrences"] == [3606, 3224, 2864, 2850]


def test_port_geometry_provenance_is_isolated_between_loads():
    geometry = main_gauge_port_reference(46992)
    geometry["cad_sources"][0]["occurrences"].clear()
    assert main_gauge_port_reference(46993)["cad_sources"][0]["occurrences"]


def _fake_raw(monkeypatch, volts: float = 3.0) -> None:
    time = np.linspace(0.0, 0.5, 501)
    monkeypatch.setattr(
        barometry_module, "_safe_vest_load", lambda shot, field, raw_source=None: (time, np.full_like(time, volts))
    )


@pytest.mark.parametrize(("shot", "name", "index", "type_name", "model"), ERAS)
def test_the_written_ods_carries_the_era_identity(monkeypatch, shot, name, index, type_name, model):
    _fake_raw(monkeypatch)
    ods = ODS(consistency_check=False)
    barometry_module.barometry(ods, shot, 0.26, 0.36, 4e-5)
    assert ods["barometry.gauge.0.name"] == name
    assert ods["barometry.gauge.0.type.index"] == index
    assert ods["barometry.gauge.0.type.name"] == type_name
    assert model in ods["barometry.gauge.0.type.description"]
    assert "barometry.gauge.0.position" not in ods


@pytest.mark.parametrize("shot", [46992, 46993])
def test_the_pressure_is_unchanged_by_the_identity(monkeypatch, shot):
    """Same calibration, filter and time axis as before #2589: P = 2.4 * 10**(a V + b) Torr -> Pa."""
    _fake_raw(monkeypatch, volts=3.0)
    ods = ODS(consistency_check=False)
    vfit_barometry_dynamic(ods, shot, 0.26, 0.36, 4e-5)
    time = np.asarray(ods["barometry.gauge.0.pressure.time"])
    data = np.asarray(ods["barometry.gauge.0.pressure.data"])
    slope, offset = (1.667, -11.46) if shot < 46993 else (2.0, -10.625)
    expected = 2.4 * 10 ** (slope * 3.0 + offset) * 133.3223684211
    assert time[0] == pytest.approx(0.26) and np.allclose(np.diff(time), 4e-5)
    np.testing.assert_allclose(data, expected, rtol=1e-12)


@pytest.mark.parametrize(("shot", "field", "rail_v"), [(47175, 12, -5.0), (47176, 218, 4.999847)])
def test_a_main_gauge_stuck_at_an_adc_rail_is_rejected(monkeypatch, shot, field, rail_v):
    from vaft.omas.process_wrapper import compute_prefill_pressure_ods
    from vaft.omas.shot_class import pressure_response

    _fake_raw(monkeypatch, volts=rail_v)
    ods = ODS(consistency_check=False)
    quality = {}
    assert barometry_module.barometry(
        ods, shot, 0.26, 0.36, 4e-5, main_gauge_quality=quality
    ) is None
    time = ods["barometry.gauge.0.pressure.time"]
    data = ods["barometry.gauge.0.pressure.data"]
    assert time.size == data.size > 0
    assert np.isnan(data).all()
    assert pressure_response(ods) is None
    with pytest.raises(ValueError, match="no finite sample"):
        compute_prefill_pressure_ods(ods, before=0.35)
    assert quality == {
        "status": "invalid",
        "reason": "adc_rail_stuck",
        "field": field,
        "rail_v": rail_v,
        "raw_samples": 501,
        "finite_samples": 501,
    }


def test_a_main_gauge_with_isolated_rail_samples_keeps_its_measurement(monkeypatch):
    time = np.linspace(0.0, 0.5, 501)
    voltage = np.full_like(time, 3.0)
    voltage[290] = -5.0
    voltage[310] = 4.999847
    monkeypatch.setattr(barometry_module, "_safe_vest_load", lambda *args: (time, voltage))
    ods = ODS(consistency_check=False)
    quality = {}
    vfit_barometry_dynamic(ods, 47175, 0.26, 0.36, 4e-5, main_gauge_quality=quality)
    assert quality == {}
    np.testing.assert_allclose(
        ods["barometry.gauge.0.pressure.data"], _pressure(47175, 3.0) * 133.3223684211
    )


def test_static_without_a_shot_names_no_gauge():
    ods = ODS(consistency_check=False)
    vfit_barometry_static(ods)
    assert "barometry.gauge" not in ods
    vfit_barometry_static(ods, 46993)
    assert ods["barometry.gauge.0.type.index"] == -1


@pytest.mark.parametrize(
    ("gauge", "match"),
    [
        (None, "no gauge identity"),
        ({"name": "x", "description": "y"}, "type_index"),
        ({"name": "x", "type_index": 0, "description": "y"}, "not one of"),
        ({"name": "x", "type_index": 7, "description": "y"}, "not one of"),
        ({"name": "x", "type_index": -1, "type_name": "Penning", "description": "y"}, "disagrees"),
    ],
)
def test_missing_or_unknown_gauge_metadata_is_refused_not_called_penning(gauge, match):
    with pytest.raises(VestConfigurationError, match=match):
        resolve_gauge_identity(gauge, context="test")


@pytest.mark.parametrize("index", [-99, True, -3.7, "-3"])
def test_an_unknown_or_mistyped_index_is_refused(index):
    with pytest.raises(VestConfigurationError):
        gauge_type(index)


@pytest.mark.parametrize("suffix", [".json", ".h5"])
def test_a_private_negative_identifier_survives_a_save_load_round_trip(tmp_path, monkeypatch, suffix):
    from vaft.omas import load, save

    _fake_raw(monkeypatch)
    ods = ODS(consistency_check=False)
    barometry_module.barometry(ods, 46992, 0.26, 0.36, 4e-5)
    path = tmp_path / f"diagnostics{suffix}"
    try:
        save(ods, path)
    except (ValueError, NotImplementedError) as error:  # pragma: no cover - backend absent
        pytest.skip(f"no {suffix} backend: {error}")
    back = load(path)
    assert int(back["barometry.gauge.0.type.index"]) == -3
    assert back["barometry.gauge.0.type.name"] == "Pirani-inverted magnetron hybrid"


def test_a_private_negative_identifier_survives_the_imas_writer_used_for_hsds(tmp_path, monkeypatch):
    pytest.importorskip("imas")
    from vaft.database.ods import load_ods, save_ods

    _fake_raw(monkeypatch)
    ods = ODS(consistency_check=False)
    barometry_module.barometry(ods, 46993, 0.26, 0.36, 4e-5)
    ods["dataset_description.data_entry.pulse"] = 46993
    entry = tmp_path / "imasdb"
    save_ods(ods, 46993, env="local", path=entry, run=1)
    loaded = load_ods(46993, path=entry, consistency_check=False)
    assert int(loaded["barometry.gauge.0.type.index"]) == -1
    assert loaded["barometry.gauge.0.type.name"] == "Inverted magnetron"
