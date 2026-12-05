import gzip
import json
import unittest
from copy import deepcopy
from pathlib import Path

import vaft
from helpers import format_failures, validate_contract
from spec import CANONICAL_IDS_SPECS, SAMPLE_FILE_IDS


ROOT = Path(__file__).resolve().parents[2]
CONTRACT_DATA = ROOT / "test" / "data" / "contracts"


def load_json(name: str):
    with open(CONTRACT_DATA / name, "r", encoding="utf-8") as handle:
        return json.load(handle)


class SampleContractTests(unittest.TestCase):
    def assertNoContractFailures(self, failures):
        self.assertEqual(failures, {}, format_failures(failures))

    def test_current_pipeline_sample_smoke_on_39915(self):
        # A released reference file, resolved through the cache (#2331).
        sample = vaft.data.sample_file(39915, "omas.json.gz")
        with gzip.open(sample, "rt", encoding="utf-8") as handle:
            payload = json.load(handle)
        specs = deepcopy(CANONICAL_IDS_SPECS)
        magnetics = specs["magnetics"]
        magnetics["required_paths"] = [
            path.replace(
                "magnetics.b_field_pol_probe.0.field",
                "magnetics.b_field_pol_probe.1.field",
            )
            for path in magnetics["required_paths"]
        ]
        for series in magnetics["series"]:
            series["data_path"] = series["data_path"].replace(
                "magnetics.b_field_pol_probe.0.field",
                "magnetics.b_field_pol_probe.1.field",
            )
            series["time_paths"] = [
                path.replace(
                    "magnetics.b_field_pol_probe.0.field",
                    "magnetics.b_field_pol_probe.1.field",
                )
                for path in series["time_paths"]
            ]
        magnetics["expected_values"][
            "magnetics.ids_properties.homogeneous_time"
        ] = 0
        failures = validate_contract(
            payload,
            specs,
            ids_names=SAMPLE_FILE_IDS["39915"],
            strict_values=False,
        )
        self.assertNoContractFailures(failures)

    def test_thomson_scattering_sample_smoke(self):
        payload = load_json("thomson_scattering.json")
        failures = validate_contract(
            payload,
            CANONICAL_IDS_SPECS,
            ids_names=SAMPLE_FILE_IDS["thomson_scattering.json"],
            strict_values=False,
        )
        self.assertNoContractFailures(failures)


if __name__ == "__main__":
    unittest.main()
