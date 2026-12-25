import numpy as np

from vaft.validation.studies.ec_launcher_cad_266 import verify_legacy_ec_power as ec


def test_verify_historical_klystron_transform_without_reporting_physical_power(monkeypatch):
    time = np.arange(100) * 4e-5
    voltage = np.linspace(-0.03, 0.03, time.size)
    signals = {
        96: (time, voltage),
        249: (time, 10 ** (-4.2552 * voltage + 4.477)),
        97: (time, voltage),
        250: (time + 0.00004, 10 ** (-4.2552 * voltage + 7.858)),
        98: (time, voltage),
    }

    monkeypatch.setattr(ec.raw_db, "vest_load", lambda shot, field, sample_opt: signals.get(field))
    result = ec.verify_legacy_ec_power(28942, raw_source="unused", group="7.875ghz")
    oscillator, forward, reflected = result["pairs"]

    assert oscillator["matching_models"] == ["historical"]
    assert oscillator["samples_compared"] == voltage.size
    assert forward["status"] == "clock_mismatch"
    assert reflected["status"] == "missing"
    assert reflected["missing_fields"] == [251]
