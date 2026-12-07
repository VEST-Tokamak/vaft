"""Opt-in launch evidence and sensitivity-case provenance."""

import json

import pytest

import vaft.data
import vaft.omas
from vaft.code.genray import GENRAYConfig, prepare_genray_inputs
from vaft.validation.studies.ec_launcher_cad_266.scenarios import (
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
