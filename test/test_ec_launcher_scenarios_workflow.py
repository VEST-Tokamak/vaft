"""Opt-in launch evidence and sensitivity-case provenance."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import vaft.data
import vaft.omas
from vaft.code.genray import GENRAYConfig, genray_namelists, prepare_genray_inputs
from workflow.ec_launcher_scenarios.scenarios import (
    ec_scenario_catalog,
    prepare_vest_ec_scenario,
    resolve_ec_scenario,
)


@pytest.fixture(scope="module")
def plasma():
    return vaft.omas.load(vaft.data.sample(48224))


@pytest.mark.parametrize("name", ec_scenario_catalog())
def test_catalog_entries_resolve_with_evidence(name):
    fields = ec_scenario_catalog()[name]["fields"]
    mode = fields["mode"]["value"][0]
    ports = fields["port"]["value"]
    first_shot = fields["shots"]["value"][0]
    for port in ports if isinstance(ports, list) else [ports]:
        resolved = resolve_ec_scenario(name, first_shot, mode, port=port)
        assert resolved["fields"]["port"]["selected"] == port
        assert all(field["source"] and field["status"] for field in resolved["fields"].values())


def test_scenario_requires_matching_shot_and_an_explicit_candidate():
    with pytest.raises(ValueError, match="covers study shots"):
        resolve_ec_scenario("klystron_4mu10", 44261, "O")
    with pytest.raises(ValueError, match="explicit candidate port"):
        resolve_ec_scenario("upper_10kw_2024", 44261, "X")
    with pytest.raises(ValueError, match="supports modes"):
        resolve_ec_scenario("upper_10kw_2024", 44261, "O", port="5U6")


def test_klystron_sensitivity_records_the_substitute_and_preserves_the_source(plasma, tmp_path):
    plasma = plasma.copy()
    plasma["ec_launchers.beam.0.identifier"] = "5ML10"
    config = GENRAYConfig(time=0.3, mode="O", power_w=1000, zeff=2, minimum_temperature_ev=1)
    with pytest.raises(ValueError, match="plasma_reference"):
        prepare_vest_ec_scenario(plasma, config, shot=28942, scenario="klystron_4mu10")

    case, config = prepare_vest_ec_scenario(
        plasma, config, shot=28942, scenario="klystron_4mu10", plasma_reference="48224 fixture"
    )
    inputs = prepare_genray_inputs(case, config, workdir=tmp_path)
    record = json.loads((tmp_path / "vaft_genray_inputs.json").read_text(encoding="utf-8"))
    case_info = record["case"]["vest_ec_scenario"]

    assert plasma["ec_launchers.beam.0.identifier"] == "5ML10"
    assert case_info["analysis_type"] == "sensitivity"
    assert case_info["plasma_input"] == {"status": "substitute", "ods_pulse": 48224, "reference": "48224 fixture"}
    assert case_info["fields"]["mode"]["selected"] == "O"
    assert case_info["fields"]["r_m"]["status"] == "assumed"
    assert case_info["fields"]["power_w"]["value"] == 1000
    assert record["launcher"]["identifier"] == "4MU10"
    assert record["launcher"]["frequency_hz"] == pytest.approx(7.875e9)
    assert record["launcher"]["alfast_deg"] == pytest.approx(180)
    assert record["launcher"]["betast_deg"] == pytest.approx(0)
    assert " ioxm=1\n" in inputs.genray_in.read_text(encoding="utf-8")


@pytest.mark.parametrize("group", [" Wave ", "ECCONE\t"])
def test_scenario_refuses_padded_protected_groups_at_selection(plasma, group):
    config = GENRAYConfig(time=0.3, mode="O", power_w=1000, zeff=2, namelist_overrides={group: {"ioxm": -1}})
    with pytest.raises(ValueError, match="eccone and wave"):
        prepare_vest_ec_scenario(plasma, config, shot=28942, scenario="klystron_4mu10", plasma_reference="48224")


def test_scenario_refuses_protected_overrides_added_after_selection(plasma, tmp_path):
    overrides = {"numercl": {"maxsteps_rk": 500}}
    config = GENRAYConfig(
        time=0.3, mode="O", power_w=1000, zeff=2, minimum_temperature_ev=1, namelist_overrides=overrides
    )
    case, config = prepare_vest_ec_scenario(
        plasma, config, shot=28942, scenario="klystron_4mu10", plasma_reference="48224 fixture"
    )
    inputs = prepare_genray_inputs(case, config, workdir=tmp_path / "valid")
    assert " maxsteps_rk=500\n" in inputs.genray_in.read_text(encoding="utf-8")

    with pytest.raises(ValueError, match="eccone and wave"):
        replace(config, namelist_overrides={" eccone": {"powtot": 0.005}})

    overrides["Wave "] = {"ioxm": -1}
    with pytest.raises(ValueError, match="eccone and wave"):
        genray_namelists({}, {}, config)
    with pytest.raises(ValueError, match="eccone and wave"):
        prepare_genray_inputs(case, config, workdir=tmp_path / "mutated")
    assert not list((tmp_path / "mutated").glob("*"))

    del overrides["Wave "]
    overrides["eccone"] = {"powtot": 0.005}
    with pytest.raises(ValueError, match="eccone and wave"):
        prepare_genray_inputs(case, config, workdir=tmp_path / "mutated")
    assert not (tmp_path / "mutated" / "equilib.dat").exists()


@pytest.fixture
def prepared(plasma):
    config = GENRAYConfig(time=0.3, mode="O", power_w=1000, zeff=2, minimum_temperature_ev=1)
    return prepare_vest_ec_scenario(plasma, config, shot=28942, scenario="klystron_4mu10", plasma_reference="48224")


@pytest.mark.parametrize(
    ("changes", "match"), [({"mode": "X"}, "mode"), ({"power_w": 5000}, "power_w"), ({"power_w": None}, "power_w")]
)
def test_scenario_refuses_launch_replaced_after_selection(prepared, changes, match):
    _, config = prepared
    with pytest.raises(ValueError, match=rf"{match}.*prepare the VEST EC scenario again"):
        replace(config, **changes)


def test_scenario_keeps_runtime_changes_and_numeric_equivalence(prepared, tmp_path):
    case, config = prepared
    config = replace(config, power_w=1000.0, timeout=30, ray_only=True)
    inputs = prepare_genray_inputs(case, config, workdir=tmp_path)
    assert " ioxm=1\n" in inputs.genray_in.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("field", "key", "value", "match"),
    [
        ("mode", "selected", "X", "mode"),
        ("mode", "selected", None, "mode"),
        ("power_w", "value", 5000.0, "power_w"),
        ("power_w", "value", True, "power_w"),
        ("power_w", "value", float("nan"), "power_w"),
        ("power_w", "value", "1000", "power_w"),
        ("power_w", "value", 10**500, "power_w"),  # unrepresentable as a float
    ],
)
def test_scenario_refuses_edited_record_before_writing(prepared, tmp_path, field, key, value, match):
    case, config = prepared
    record = config.case_provenance["vest_ec_scenario"]
    original = dict(record["fields"][field])
    record["fields"][field][key] = value
    with pytest.raises(ValueError, match=rf"{match}.*prepare the VEST EC scenario again"):
        genray_namelists({}, {}, config)
    with pytest.raises(ValueError, match=rf"{match}.*prepare the VEST EC scenario again"):
        prepare_genray_inputs(case, config, workdir=tmp_path / "edited")
    assert not (tmp_path / "edited").exists()
    assert record["fields"][field][key] is value  # evidence is not rewritten (nan != nan)

    record["fields"][field] = original
    prepare_genray_inputs(case, config, workdir=tmp_path / "restored")


@pytest.mark.parametrize("field", ["mode", "power_w"])
def test_scenario_refuses_missing_record_fields(prepared, field):
    _, config = prepared
    record = config.case_provenance["vest_ec_scenario"]
    del record["fields"][field]
    with pytest.raises(ValueError, match=rf"{field}.*prepare the VEST EC scenario again"):
        replace(config, timeout=10)


def test_scenario_refuses_malformed_record(prepared):
    _, config = prepared
    for record in ({}, {"fields": None}, "tagged"):
        provenance = {**config.case_provenance, "vest_ec_scenario": record}
        with pytest.raises(ValueError, match=r"mode and power_w.*prepare the VEST EC scenario again"):
            replace(config, case_provenance=provenance)


Case = Any  # an omas ODS
Prepared = tuple[Case, GENRAYConfig]
_MISSING = object()


def _set_frequency(case: Case, value: object) -> None:
    case["ec_launchers.beam.0.frequency.data"] = np.array([value], dtype=float)


@pytest.mark.parametrize(
    ("ods_changes", "field", "value", "match"),
    [
        ({"identifier": "1U6"}, None, None, "port"),
        ({"identifier": ""}, None, None, "port"),
        ({}, ("port", "selected"), "4U6", "port"),
        ({}, ("port", "selected"), None, "port"),
        ({}, ("port", None), _MISSING, "port"),
        ({"frequency": 2.45e9}, None, None, "frequency"),
        ({"frequency": float("inf")}, None, None, "frequency"),
        ({}, ("frequency_hz", "value"), 2.45e9, "frequency"),
        ({}, ("frequency_hz", "value"), True, "frequency"),
        ({}, ("frequency_hz", "value"), float("nan"), "frequency"),
        ({}, ("frequency_hz", "value"), "7.875e9", "frequency"),
        ({}, ("frequency_hz", None), _MISSING, "frequency"),
    ],
)
def test_scenario_refuses_unpaired_launcher_before_writing(
    prepared: Prepared,
    tmp_path: Path,
    ods_changes: dict[str, object],
    field: tuple[str, str | None] | None,
    value: object,
    match: str,
) -> None:
    case, config = prepared
    record = config.case_provenance["vest_ec_scenario"]
    if "identifier" in ods_changes:
        case["ec_launchers.beam.0.identifier"] = ods_changes["identifier"]
    if "frequency" in ods_changes:
        _set_frequency(case, ods_changes["frequency"])
    if field is not None:
        name, key = field
        if key is None:
            del record["fields"][name]
        else:
            record["fields"][name][key] = value
    identifier = case["ec_launchers.beam.0.identifier"]
    frequency = np.array(case["ec_launchers.beam.0.frequency.data"], dtype=float)
    snapshot = json.dumps(record, default=repr, sort_keys=True)

    with pytest.raises(ValueError, match=rf"{match}.*prepare the VEST EC scenario again"):
        prepare_genray_inputs(case, config, workdir=tmp_path / "unpaired")

    assert not list((tmp_path / "unpaired").glob("*"))
    assert json.dumps(record, default=repr, sort_keys=True) == snapshot  # evidence is not rewritten
    assert case["ec_launchers.beam.0.identifier"] == identifier  # the ODS is not rewritten
    np.testing.assert_array_equal(case["ec_launchers.beam.0.frequency.data"], frequency)


@pytest.mark.parametrize("beam_index", [1, True])
def test_scenario_requires_beam_zero(prepared: Prepared, tmp_path: Path, beam_index: int) -> None:
    case, config = prepared
    with pytest.raises(ValueError, match=r"beam_index.*prepare the VEST EC scenario again"):
        prepare_genray_inputs(case, replace(config, beam_index=beam_index), workdir=tmp_path / "beam")
    assert not list((tmp_path / "beam").glob("*"))


def test_scenario_accepts_its_own_pair_with_integer_frequency(prepared: Prepared, tmp_path: Path) -> None:
    case, config = prepared
    record = config.case_provenance["vest_ec_scenario"]
    assert case["ec_launchers.beam.0.identifier"] == record["fields"]["port"]["selected"] == "4MU10"
    frequency = record["fields"]["frequency_hz"]["value"]
    assert frequency == pytest.approx(7.875e9)
    record["fields"]["frequency_hz"]["value"] = int(frequency)
    inputs = prepare_genray_inputs(case, config, workdir=tmp_path)
    assert inputs.provenance["launcher"]["identifier"] == "4MU10"
    assert inputs.provenance["launcher"]["frequency_hz"] == frequency


def test_scenario_mismatch_preserves_existing_inputs(prepared: Prepared, tmp_path: Path) -> None:
    case, config = prepared
    inputs = prepare_genray_inputs(case, config, workdir=tmp_path)
    before = {path.name: path.read_bytes() for path in inputs.files}

    case["ec_launchers.beam.0.identifier"] = "4U6"
    with pytest.raises(ValueError, match="port"):
        prepare_genray_inputs(case, config, workdir=tmp_path)
    case["ec_launchers.beam.0.identifier"] = "4MU10"
    _set_frequency(case, 2.45e9)
    with pytest.raises(ValueError, match="frequency"):
        prepare_genray_inputs(case, config, workdir=tmp_path)

    assert {path.name: path.read_bytes() for path in inputs.files} == before


def test_launcher_pairing_is_not_checked_outside_scenarios(prepared: Prepared, tmp_path: Path) -> None:
    case, config = prepared
    config = replace(config, case_provenance={})
    case["ec_launchers.beam.0.identifier"] = "1U6"
    _set_frequency(case, 2.45e9)
    inputs = prepare_genray_inputs(case, config, workdir=tmp_path)
    assert inputs.provenance["launcher"]["identifier"] == "1U6"
    assert " frqncy=2.4500000000d+00\n" in inputs.genray_in.read_text(encoding="utf-8")


def test_protected_groups_stay_open_outside_scenarios():
    config = GENRAYConfig(time=0.3, mode="O", namelist_overrides={" wave ": {"ireflm": 2}})
    assert config._checked_namelist_overrides() == {" wave ": {"ireflm": 2}}
