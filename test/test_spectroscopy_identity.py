"""Atomic and spectroscopic identity: element, isotope, stage and charge.

These four are routinely conflated and must not be.  ``C III`` and ``C3+``
name *different* ions; ``D`` is hydrogen with a mass number rather than an
element of its own.  :mod:`vaft.data.atomic` (species) and
:mod:`vaft.data.spectroscopy` (lines) are where those distinctions are
defined, so this is where they are pinned.
"""

import decimal
from copy import deepcopy

import pytest

from vaft.data.atomic import AtomicSpecies as Species
from vaft.data.atomic import (
    charge_state_of,
    format_species,
    ionization_stage_of,
    parse_species,
)
from vaft.data.spectroscopy import SpectralLineIdentity as LineIdentity
from vaft.data.spectroscopy import (
    describe_available,
    matches,
    parse_emission_term,
    parse_line_label,
)


# ---------------------------------------------------------------------------
# Spectroscopic stage against ionic charge
# ---------------------------------------------------------------------------

def test_stage_and_charge_differ_by_one_in_both_directions():
    assert charge_state_of(1) == 0 and ionization_stage_of(0) == 1
    assert charge_state_of(3) == 2 and ionization_stage_of(2) == 3
    for stage in range(1, 12):
        assert ionization_stage_of(charge_state_of(stage)) == stage


def test_a_stage_below_neutral_is_refused():
    with pytest.raises(ValueError):
        charge_state_of(0)
    with pytest.raises(ValueError):
        ionization_stage_of(-1)


@pytest.mark.parametrize(
    "spectroscopic, charge",
    [("CI", "C0"), ("CII", "C+"), ("CIII", "C2+"), ("CIV", "C3+"), ("OV", "O4+"),
     ("HeII", "He+")],
)
def test_both_notations_name_the_same_ion(spectroscopic, charge):
    """Passive spectroscopy says C III where other analysis says C2+."""
    assert parse_species(spectroscopic) == parse_species(charge)


def test_c_three_is_not_c_three_plus():
    """The off-by-one that makes the two notations easy to confuse."""
    assert parse_species("CIII") != parse_species("C3+")
    assert parse_species("CIII").charge_state == 2
    assert parse_species("C3+").ionization_stage == 4


@pytest.mark.parametrize(
    "embedded,explicit,expected_deg",
    [
        (None, None, 60),
        ("unrecorded", None, 60),
        ("IDS 4", None, 240),
        ("IDS 10", None, 60),
        (None, "IDS 4", 240),
        (None, "IDS 10", 60),
    ],
)
def test_ids_mat_source_system_selects_phi(tmp_path, embedded, explicit, expected_deg):
    import numpy as np
    from scipy.io import savemat

    from vaft.machine_mapping.charge_exchange import charge_exchange
    from vaft.ods_access import get_path

    source = tmp_path / "IDS_99999.mat"
    mat = {
        "Rposition": [0.4, 0.5],
        "time_IDS": [300, 301, 302],
        **{
            field: np.ones((2, 3))
            for field in (
                "temperature", "temperature_err", "velocity", "velocity_err",
                "emissivity", "emissivity_err",
            )
        },
    }
    if embedded is not None:
        mat["source_system"] = embedded
    savemat(source, mat)
    ods = {}
    charge_exchange(ods, 99999, options="ids", data_root=tmp_path, source_system=explicit)

    for channel in range(2):
        phi = get_path(ods, f"charge_exchange.channel.{channel}.position.phi.data")
        np.testing.assert_allclose(np.rad2deg(phi), [expected_deg] * 3)
    if embedded == "IDS 4":
        with pytest.raises(ValueError, match="Conflicting source_system"):
            charge_exchange({}, 99999, options="ids", data_root=tmp_path, source_system="IDS 10")


@pytest.mark.parametrize(
    "shot,fixture,expected_deg",
    [(47518, "legacy/IDS_47518.mat", 60), (48224, "kineticEfit/IDS_48224.mat", 240)],
)
def test_archived_ids_uses_verified_file_identity(tmp_path, shot, fixture, expected_deg):
    import numpy as np
    from scipy.io import loadmat, savemat

    from vaft.data import data_path
    from vaft.machine_mapping.charge_exchange import charge_exchange, read_doppler_ids_mat
    from vaft.ods_access import get_path

    source = data_path(fixture)
    if not source.is_file():
        pytest.skip(f"IDS fixture unavailable: {fixture}")
    relocated = tmp_path / "relocated.mat"
    relocated.write_bytes(source.read_bytes())
    direct = {}
    read_doppler_ids_mat(direct, mat_file=relocated)
    assert "dataset_description" not in direct
    phi = get_path(direct, "charge_exchange.channel.0.position.phi.data")
    np.testing.assert_allclose(np.rad2deg(phi), expected_deg)

    same_shot_other_export = tmp_path / f"IDS_{shot}.mat"
    mat = {key: value for key, value in loadmat(source).items() if not key.startswith("__")}
    mat["temperature"][0, 0] += 1
    savemat(same_shot_other_export, mat)

    for path, angle in [(relocated, expected_deg), (same_shot_other_export, 60)]:
        ods = {"dataset_description": {"data_entry": {"pulse": shot}}}
        charge_exchange(ods, shot, options="ids", mat_file=path)
        assert get_path(ods, "dataset_description.data_entry.pulse") == shot
        assert get_path(ods, "charge_exchange.ids_properties.homogeneous_time") == 1
        channels = get_path(ods, "charge_exchange.channel")
        assert len(channels) == 40
        for channel in channels:
            np.testing.assert_allclose(np.rad2deg(channel["position"]["phi"]["data"]), angle)

    conflicting_system = "IDS 4" if expected_deg == 60 else "IDS 10"
    with pytest.raises(ValueError, match="vs archived"):
        charge_exchange({}, shot, options="ids", mat_file=relocated, source_system=conflicting_system)


@pytest.mark.parametrize(
    "fixture,recorded,requested",
    [("legacy/IDS_47518.mat", 47518, 48224), ("kineticEfit/IDS_48224.mat", 48224, 47518)],
)
@pytest.mark.parametrize("wrapped", [False, True], ids=["direct", "charge_exchange"])
def test_archived_ids_rejects_wrong_shot_before_writing(fixture, recorded, requested, wrapped):
    from vaft.data import data_path
    from vaft.machine_mapping.charge_exchange import charge_exchange, read_doppler_ids_mat

    source = data_path(fixture)
    if not source.is_file():
        pytest.skip(f"IDS fixture unavailable: {fixture}")
    # A conflicting destination must not mask the requested-shot error.
    ods = {
        "dataset_description": {"data_entry": {"pulse": requested}},
        "charge_exchange": {"ids_properties": {"homogeneous_time": 0}},
    }
    before = deepcopy(ods)
    with pytest.raises(ValueError, match=f"shot {recorded} does not match requested shot {requested}"):
        if wrapped:
            charge_exchange(ods, requested, options="ids", mat_file=source)
        else:
            read_doppler_ids_mat(ods, requested, mat_file=source)
    assert ods == before


@pytest.mark.parametrize(
    "fixture,recorded,pulse",
    [("legacy/IDS_47518.mat", 47518, 48224), ("kineticEfit/IDS_48224.mat", 48224, 47518)],
)
@pytest.mark.parametrize("wrapped", [False, True], ids=["no_shot", "matching_request"])
def test_archived_ids_rejects_wrong_destination_pulse_before_writing(fixture, recorded, pulse, wrapped):
    from vaft.data import data_path
    from vaft.machine_mapping.charge_exchange import charge_exchange, read_doppler_ids_mat

    source = data_path(fixture)
    if not source.is_file():
        pytest.skip(f"IDS fixture unavailable: {fixture}")
    ods = {
        "dataset_description": {"data_entry": {"pulse": pulse}},
        "charge_exchange": {"ids_properties": {"homogeneous_time": 0}, "time": [0.1]},
    }
    before = deepcopy(ods)
    with pytest.raises(ValueError, match=f"archived shot {recorded} does not match destination pulse {pulse}"):
        if wrapped:
            charge_exchange(ods, recorded, options="ids", mat_file=source)
        else:
            read_doppler_ids_mat(ods, mat_file=source)
    assert ods == before


@pytest.mark.parametrize(
    "case,expected_deg",
    [("archived", 240), ("near_match", 270), ("partial", 270), ("labelled", 240)],
)
def test_ces_mat_only_uses_port_4_for_confirmed_source(tmp_path, case, expected_deg):
    import numpy as np
    from scipy.io import loadmat, savemat

    from vaft.data import data_path
    from vaft.omas.vest_upstream import build_ces_ods

    source = data_path("legacy/CES_47514.mat")
    explicit = None
    if case != "archived":
        mat = {key: value for key, value in loadmat(source).items() if not key.startswith("__")}
        if case == "partial":
            mat = {key: value[:-1] for key, value in mat.items()}
        else:
            mat["LOS"][0, 0] += 1e-6  # Beyond the calibration table's rounding interval.
        if case == "labelled":
            explicit = "CES 4"
        source = tmp_path / "CES_47514.mat"
        savemat(source, mat)
    ods, manifest = build_ces_ods(shot=47514, mat_file=source, source_system=explicit)

    assert manifest["status"] == "success"
    assert manifest["configuration"].get("source_system") == explicit
    for channel in range(manifest["channels"]):
        phi = ods[f"charge_exchange.channel.{channel}.position.phi.data"]
        np.testing.assert_allclose(np.rad2deg(phi), [expected_deg])


@pytest.mark.parametrize("index,endpoints", [(0, ("0.2757125", "0.2757135")), (2, ("0.3469555", "0.3469565"))])
@pytest.mark.parametrize("side", [0, 1], ids=["lower", "upper"])
@pytest.mark.parametrize("outside,expected_deg", [(False, 240), (True, 270)], ids=["endpoint", "next_float"])
def test_ces_mat_calibration_half_step_endpoints_are_inclusive(
    tmp_path, index, endpoints, side, outside, expected_deg,
):
    import numpy as np
    from scipy.io import savemat

    from vaft.machine_mapping.charge_exchange import read_charge_exchange_ces_mat
    from vaft.ods_access import get_path

    los = [0.275713, 0.309628, 0.346956, 0.388332, 0.435596, 0.492559, 0.546067, 0.604578, 0.678535, 0.748943]
    value = float(endpoints[side])
    if outside:
        value = np.nextafter(value, -np.inf if side == 0 else np.inf)
    los[index] = value
    los = los[::-1]  # Unsorted input; outputs must keep this channel order.
    source = tmp_path / "CES_99999.mat"
    savemat(source, {
        "LOS": np.array(los),
        **{
            field: np.ones(10)
            for field in ("LOS_err", "velocity", "velocity_err", "temperature", "temperature_err")
        },
    })
    ods = {}
    # Bounds must not depend on the caller's decimal context.
    with decimal.localcontext() as context:
        context.prec = 5
        context.traps[decimal.Inexact] = True
        read_charge_exchange_ces_mat(ods, mat_file=source)

    for channel in range(10):
        r = get_path(ods, f"charge_exchange.channel.{channel}.position.r.data")[0]
        assert getattr(r, "nominal_value", r) == los[channel]
        phi = get_path(ods, f"charge_exchange.channel.{channel}.position.phi.data")
        np.testing.assert_allclose(np.rad2deg(phi), [expected_deg])


def _prepopulated_charge_exchange():
    return {
        "dataset_description": {"data_entry": {"pulse": 99999}},
        "charge_exchange": {
            "ids_properties": {"homogeneous_time": 0},
            "time": [0.1, 0.2],
            "channel": [{"name": "previous", "position": {"r": {"time": [0.15], "data": [0.7]}}}],
        },
    }


@pytest.mark.parametrize("wrapped", [False, True], ids=["direct", "charge_exchange"])
def test_ids_mat_malformed_final_array_leaves_destination_unchanged(tmp_path, wrapped):
    import numpy as np
    from scipy.io import savemat

    from vaft.machine_mapping.charge_exchange import (
        charge_exchange,
        read_doppler_ids_mat,
    )

    source = tmp_path / "IDS_99999.mat"
    mat = {
        "Rposition": [0.4, 0.5],
        "time_IDS": [300, 301, 302],
        **{
            field: np.ones((2, 3))
            for field in ("temperature", "temperature_err", "velocity", "emissivity", "emissivity_err")
        },
        "velocity_err": np.ones((2, 2)),  # Last array validated.
    }
    savemat(source, mat)
    ods = _prepopulated_charge_exchange()
    before = deepcopy(ods)
    with pytest.raises(ValueError, match="Unexpected shape for velocity_err"):
        if wrapped:
            charge_exchange(ods, 99999, options="ids", mat_file=source)
        else:
            read_doppler_ids_mat(ods, mat_file=source)
    assert ods == before


@pytest.mark.parametrize("wrapped", [False, True], ids=["direct", "charge_exchange"])
def test_ces_mat_conflicting_source_label_leaves_destination_unchanged(tmp_path, wrapped):
    import numpy as np
    from scipy.io import savemat

    from vaft.machine_mapping.charge_exchange import (
        charge_exchange,
        read_charge_exchange_ces_mat,
    )

    source = tmp_path / "CES_99999.mat"
    savemat(source, {
        "LOS": np.linspace(0.3, 0.7, 10),
        **{
            field: np.ones(10)
            for field in ("LOS_err", "velocity", "velocity_err", "temperature", "temperature_err")
        },
        "source_system": "IDS 4",
    })
    ods = _prepopulated_charge_exchange()
    before = deepcopy(ods)
    with pytest.raises(ValueError, match="Conflicting source_system labels"):
        if wrapped:
            charge_exchange(ods, 99999, options="ces", mat_file=source, source_system="CES 4")
        else:
            read_charge_exchange_ces_mat(ods, mat_file=source, source_system="CES 4")
    assert ods == before


@pytest.mark.parametrize("wrapped", [False, True], ids=["direct", "charge_exchange"])
def test_ids_mat_late_uncertainty_error_leaves_destination_unchanged(tmp_path, monkeypatch, wrapped):
    from importlib import import_module

    import numpy as np
    from scipy.io import savemat

    mapping = import_module("vaft.machine_mapping.charge_exchange")
    source = tmp_path / "IDS_99999.mat"
    mat = {
        "Rposition": [0.4, 0.5],
        "time_IDS": [300, 301, 302],
        **{
            field: np.ones((2, 3))
            for field in ("temperature", "temperature_err", "velocity", "velocity_err",
                          "emissivity", "emissivity_err")
        },
    }
    mat["temperature_err"][-1, -1] = -1.0
    savemat(source, mat)
    last_errors = []

    def convert(values, errors):
        last_errors.append(errors[-1])
        if errors[-1] == -1.0:
            raise ValueError("invalid temperature uncertainty")
        return values

    monkeypatch.setattr(mapping, "_uarray_or_values", convert)
    ods = _prepopulated_charge_exchange()
    before = deepcopy(ods)
    with pytest.raises(ValueError, match="invalid temperature uncertainty"):
        if wrapped:
            mapping.charge_exchange(ods, 99999, options="ids", mat_file=source)
        else:
            mapping.read_doppler_ids_mat(ods, mat_file=source)
    assert last_errors == [1000.0, 1.0, 1000.0, -1.0]
    assert ods == before


_LEGACY_ROW = [0.4, 1, 0.1, 2, 0.1, 100, 5]


def _write_legacy_profile(root, shot, slices):
    from scipy.io import savemat

    shot_dir = root / "ion_doppler_spectroscophy" / str(shot)
    shot_dir.mkdir(parents=True)
    for time_ms, result in slices.items():
        savemat(shot_dir / f"{shot}_{time_ms}.mat", {"result": result})


@pytest.mark.parametrize(
    "second,shapes",
    [
        ([_LEGACY_ROW, _LEGACY_ROW], ("(1, 7)", "(2, 7)")),  # channel count changes
        ([_LEGACY_ROW[:-1]], ("(1, 7)", "(1, 6)")),  # column width changes
    ],
    ids=["channels", "widths"],
)
@pytest.mark.parametrize("wrapped", [False, True], ids=["direct", "charge_exchange"])
def test_legacy_profile_unstackable_slices_fail_before_writing(tmp_path, wrapped, second, shapes):
    import re

    from vaft.machine_mapping.charge_exchange import (
        charge_exchange,
        read_doppler_profile,
    )

    _write_legacy_profile(tmp_path, 99999, {300: [_LEGACY_ROW], 310: second})
    ods = _prepopulated_charge_exchange()
    before = deepcopy(ods)
    with pytest.raises(ValueError, match="shot 99999") as info:
        if wrapped:
            charge_exchange(ods, 99999, options="ces", data_root=tmp_path)
        else:
            read_doppler_profile(ods, 99999, data_root=tmp_path)
    message = str(info.value)
    for name, shape in zip(("99999_300.mat", "99999_310.mat"), shapes):
        assert re.search(re.escape(f"{name}: {shape}"), message)
    assert ods == before


@pytest.mark.parametrize("wrapped", [False, True], ids=["direct", "charge_exchange"])
def test_legacy_profile_short_slices_fail_before_writing(tmp_path, wrapped):
    from vaft.machine_mapping.charge_exchange import (
        charge_exchange,
        read_doppler_profile,
    )

    short = [_LEGACY_ROW[:-1]]  # 6 columns in every slice: stackable but too narrow
    _write_legacy_profile(tmp_path, 99999, {300: short, 310: short})
    ods = _prepopulated_charge_exchange()
    before = deepcopy(ods)
    with pytest.raises(IndexError):
        if wrapped:
            charge_exchange(ods, 99999, options="ces", data_root=tmp_path)
        else:
            read_doppler_profile(ods, 99999, data_root=tmp_path)
    assert ods == before


@pytest.mark.parametrize("wrapped", [False, True], ids=["direct", "charge_exchange"])
def test_legacy_profile_late_uncertainty_error_leaves_destination_unchanged(
    tmp_path, monkeypatch, wrapped
):
    from importlib import import_module

    mapping = import_module("vaft.machine_mapping.charge_exchange")
    bad = _LEGACY_ROW[:-1] + [-1.0]  # final channel temperature uncertainty
    _write_legacy_profile(
        tmp_path, 99999, {300: [_LEGACY_ROW, _LEGACY_ROW], 310: [_LEGACY_ROW, bad]}
    )
    last_errors = []

    def convert(values, errors):
        last_errors.append(float(errors[-1]))
        if errors[-1] == -1.0:
            raise ValueError("invalid temperature uncertainty")
        return values

    monkeypatch.setattr(mapping, "_uarray_or_values", convert)
    ods = _prepopulated_charge_exchange()
    before = deepcopy(ods)
    with pytest.raises(ValueError, match="invalid temperature uncertainty"):
        if wrapped:
            mapping.charge_exchange(ods, 99999, options="ces", data_root=tmp_path)
        else:
            mapping.read_doppler_profile(ods, 99999, data_root=tmp_path)
    assert last_errors == pytest.approx([0.1, 100.0, 5.0, 0.1, 100.0, -1.0])
    assert ods == before


def test_legacy_profile_unstackable_slices_are_not_reported_unavailable(tmp_path):
    from vaft.omas.vest_upstream import build_ces_ods

    _write_legacy_profile(tmp_path, 47514, {300: [_LEGACY_ROW], 310: [_LEGACY_ROW, _LEGACY_ROW]})
    with pytest.raises(ValueError, match=r"shot 47514.*\(2, 7\)"):
        build_ces_ods(shot=47514, data_root=tmp_path)


@pytest.mark.parametrize("wrapped", [False, True], ids=["direct", "charge_exchange"])
def test_legacy_profile_absence_keeps_empty_time(tmp_path, wrapped, capsys):
    from vaft.machine_mapping.charge_exchange import (
        charge_exchange,
        read_doppler_profile,
    )
    from vaft.ods_access import get_path

    (tmp_path / "ion_doppler_spectroscophy" / "99999").mkdir(parents=True)
    ods = {}
    if wrapped:
        charge_exchange(ods, 99999, options="ces", data_root=tmp_path)
        assert get_path(ods, "charge_exchange.ids_properties.homogeneous_time") == 1
    else:
        read_doppler_profile(ods, 99999, data_root=tmp_path)
    assert len(get_path(ods, "charge_exchange.time")) == 0
    assert "channel" not in ods["charge_exchange"]
    assert "99999 has no data" in capsys.readouterr().out


def test_legacy_profile_absence_stays_unavailable_in_pipeline(tmp_path):
    from vaft.omas.vest_upstream import build_ces_ods

    ods, manifest = build_ces_ods(shot=47514, data_root=tmp_path)
    assert manifest["status"] == "unavailable"
    assert "charge_exchange.channel" not in ods


def test_legacy_profile_valid_slices_map_after_stacking(tmp_path):
    import numpy as np

    from vaft.machine_mapping.charge_exchange import charge_exchange
    from vaft.ods_access import get_path

    second = [0.5, 3, 0.3, 4, 0.2, 200, 6]
    _write_legacy_profile(tmp_path, 99999, {310: [second], 300: [_LEGACY_ROW]})
    ods = {}
    charge_exchange(ods, 99999, options="ces", data_root=tmp_path)

    def nominal(values):
        return np.array([getattr(value, "nominal_value", value) for value in values], dtype=float)

    assert get_path(ods, "charge_exchange.ids_properties.homogeneous_time") == 1
    np.testing.assert_allclose(get_path(ods, "charge_exchange.time"), [0.3, 0.31])
    prefix = "charge_exchange.channel.0"
    np.testing.assert_allclose(get_path(ods, f"{prefix}.position.r.data"), [0.4, 0.5])
    np.testing.assert_allclose(np.rad2deg(get_path(ods, f"{prefix}.position.phi.data")), [60, 60])
    np.testing.assert_allclose(nominal(get_path(ods, f"{prefix}.ion.0.intensity.data")), [1, 3])
    np.testing.assert_allclose(nominal(get_path(ods, f"{prefix}.ion.0.velocity_tor.data")), [2000, 4000])
    np.testing.assert_allclose(nominal(get_path(ods, f"{prefix}.ion.0.t_i.data")), [100, 200])


def test_legacy_profile_valid_slices_in_pipeline_ods(tmp_path):
    import numpy as np

    from vaft.omas.vest_upstream import build_ces_ods

    _write_legacy_profile(tmp_path, 47514, {300: [_LEGACY_ROW, _LEGACY_ROW], 310: [_LEGACY_ROW, _LEGACY_ROW]})
    ods, manifest = build_ces_ods(shot=47514, data_root=tmp_path)
    assert manifest["status"] == "success"
    assert manifest["channels"] == 2
    np.testing.assert_allclose(ods["charge_exchange.time"], [0.3, 0.31])
    assert ods["charge_exchange.ids_properties.homogeneous_time"] == 1


@pytest.mark.parametrize(
    "carbon_header, oxygen_header, expected",
    [
        ("C III Intensity [a.u.]", "O II Intensity [a.u.]", ("C2+", 2, "O+", 1)),
        ("Carbon intensity", "Oxygen intensity", ("C3+", 3, "O2+", 2)),
    ],
)
def test_doppler_workbook_uses_spectroscopic_charge_state(
    monkeypatch, tmp_path, carbon_header, oxygen_header, expected,
):
    import pandas as pd

    from vaft.machine_mapping.charge_exchange import read_doppler_single
    from vaft.ods_access import get_path

    columns = ["Frame Index", "Time [ms]", carbon_header, *range(3, 8), oxygen_header, *range(9, 14)]
    workbook = pd.DataFrame([[1, 290.1, *([1.0] * 12)]], columns=columns)
    monkeypatch.setattr(pd, "read_excel", lambda *args, **kwargs: workbook)
    ods = {}
    read_doppler_single(ods, 31653, data_root=tmp_path)

    actual = tuple(
        get_path(ods, f"charge_exchange.channel.0.ion.{ion}.{field}")
        for ion in range(2)
        for field in ("label", "z_ion")
    )
    assert actual == expected
    assert get_path(ods, "charge_exchange.time")[0] == pytest.approx(0.2901)


def test_charge_may_be_written_on_either_side_of_the_sign():
    assert parse_species("C2+") == parse_species("C+2")


def test_charge_state_is_derived_so_it_cannot_drift():
    assert Species("C", ionization_stage=3).charge_state == 2
    assert Species("C").charge_state is None
    assert Species.from_charge_state("C", 2) == Species("C", None, 3)


# ---------------------------------------------------------------------------
# Element against isotope
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "term, mass_number",
    [("H", 1), ("Hydrogen", 1), ("hydrogen", 1),
     ("D", 2), ("Deuterium", 2), ("deuterium", 2),
     ("T", 3), ("Tritium", 3)],
)
def test_hydrogen_isotopes_are_one_element(term, mass_number):
    """Deuterium is hydrogen with a mass number, never an element of its own."""
    species = parse_species(term)
    assert species.element == "H"
    assert species.mass_number == mass_number


def test_helium_needs_no_special_case():
    assert parse_species("He") == parse_species("Helium") == Species("He")
    assert parse_species("HeII").ionization_stage == 2


@pytest.mark.parametrize("term", ["C", "Carbon", "carbon"])
def test_element_names_resolve_in_any_case(term):
    assert parse_species(term) == Species("C")


def test_an_element_symbol_keeps_its_case_so_nickel_is_not_nitrogen():
    """``Ni`` is nickel; ``NI`` is neutral nitrogen.  Only case separates them.

    The Data Dictionary's own example, ``WI_4000``, depends on this reading.
    """
    assert parse_species("Ni") == Species("Ni")
    assert parse_species("NI") == Species("N", None, 1)
    assert parse_species("WI") == Species("W", None, 1)


# ---------------------------------------------------------------------------
# Reading a stored label
# ---------------------------------------------------------------------------

def test_the_data_dictionary_form_parses():
    identity = parse_line_label("WI_4000")
    assert identity.species == Species("W", None, 1)
    assert identity.wavelength_angstrom == 4000.0
    assert identity.series is None


def test_the_series_form_parses():
    identity = parse_line_label("H-alpha_6563")
    assert identity.species.element == "H"
    assert identity.series == "alpha"
    assert identity.wavelength_angstrom == 6563.0


def test_a_stored_label_claims_no_isotope_it_did_not_state():
    """An unmarked hydrogen line records hydrogen, not protium specifically."""
    assert parse_line_label("H-alpha_6563").species.mass_number is None
    # A selector, by contrast, does mean protium when it says H.
    assert parse_emission_term("H").species.mass_number == 1


def test_a_label_following_no_convention_is_not_guessed_at():
    assert parse_line_label("Bremsstrahlung_broadband") is None


@pytest.mark.parametrize("bad", ["", "Xq", "C IIII", "CVV", "alpha", 3.7, True, None, ["C"]])
def test_malformed_terms_resolve_to_nothing(bad):
    assert parse_species(bad) is None


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------

SAMPLE_LABELS = (
    "H-alpha_6563", "OI_7770", "H-beta_4861", "H-gamma_4340",
    "CII_4267", "CIII_1909", "OII_3726", "OV_629",
)


def _matched(term):
    parsed = parse_emission_term(term)
    return [
        label for label in SAMPLE_LABELS
        if parsed is not None
        and (identity := parse_line_label(label)) is not None
        and matches(parsed, identity)
    ]


@pytest.mark.parametrize(
    "term, expected",
    [
        ("CIII", ["CIII_1909"]),
        ("C2+", ["CIII_1909"]),
        ("C", ["CII_4267", "CIII_1909"]),
        ("Carbon", ["CII_4267", "CIII_1909"]),
        ("O", ["OI_7770", "OII_3726", "OV_629"]),
        ("H_alpha", ["H-alpha_6563"]),
        ("H", ["H-alpha_6563", "H-beta_4861", "H-gamma_4340"]),
    ],
)
def test_a_term_matches_at_its_own_level(term, expected):
    assert _matched(term) == expected


@pytest.mark.parametrize("separator", ["H_alpha", "H-alpha", "Halpha", "H alpha", "Hα"])
def test_a_line_is_reachable_however_it_is_spelled(separator):
    assert _matched(separator) == ["H-alpha_6563"]


@pytest.mark.parametrize("term", ["D", "Deuterium", "D_alpha", "D-alpha", "Dα", "T"])
def test_asking_for_deuterium_never_returns_hydrogen(term):
    """Hydrogen and deuterium stay distinct selectors, as the API promises.

    VEST runs hydrogen, so these match nothing here -- but they match nothing
    rather than quietly returning a line the data only ever called hydrogen.
    """
    assert _matched(term) == []


def test_hydrogen_does_not_include_deuterium():
    deuterium_line = LineIdentity(Species("H", 2), series="alpha")
    assert not matches(parse_emission_term("H"), deuterium_line)
    assert matches(parse_emission_term("D"), deuterium_line)


def test_a_series_member_of_an_ion_is_not_invented():
    """``C III alpha`` is not a line; reading it as one would fabricate data."""
    assert parse_emission_term("CIIIalpha") is None


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def test_available_choices_are_named_semantically():
    described = describe_available(SAMPLE_LABELS)
    assert "C III" in described and "H_alpha" in described
    assert "elements: H, O, C" in described


def test_an_unparsed_label_is_still_reported():
    assert "Bremsstrahlung_broadband" in describe_available(["Bremsstrahlung_broadband"])


def test_species_are_spelled_the_way_spectroscopy_spells_them():
    assert format_species(Species("C", None, 3)) == "C III"
    assert format_species(Species("H", 2)) == "D"
    assert format_species(Species("He")) == "He"
