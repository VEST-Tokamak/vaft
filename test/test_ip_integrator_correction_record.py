"""The per-record outcome of the #2516 integrator correction travels with magnetics.ip.

The era policy is configuration; whether THIS record was corrected is decided
per record (more than half of all shots decline). The mappers that write
``magnetics.ip`` store that outcome as one JSON string on
``magnetics.code.parameters``; the diagnostics stage copies it into its manifest.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from omas import ODS, load_omas_json, save_omas_json

from test_rogowski_integrator_correction import (
    STEP,
    TAU,
    TIME,
    _recorded,
    _true_current,
    _write_shot,
)
from vaft.machine_mapping import magnetics as magnetics_mapping
from vaft.machine_mapping.magnetics import (
    IP_INTEGRATOR_CORRECTION_KEY,
    ip_integrator_correction_record,
    ip_rogowski_coil_from_raw_database,
)

SHOT = 48000  # FL10 disabled era: the processed Ip is the signed sensor trace


def _mapped(tmp_path, measured, **kwargs):
    source = tmp_path / "raw.json.gz"
    _write_shot(source, SHOT, measured)
    ods = ODS()
    ip_rogowski_coil_from_raw_database(ods, SHOT, raw_source=source, **kwargs)
    return ods


def test_a_corrected_record_says_so_in_the_ids(tmp_path):
    ods = _mapped(tmp_path, _recorded(TIME, _true_current(TIME), STEP, TAU))
    record = ip_integrator_correction_record(ods)
    assert record["correction"] == "leak_and_quench_step"
    assert record["leak_applied"] and record["step_applied"]
    assert record["step_reason"] == "applied"
    assert record["step_a"] == pytest.approx(STEP, rel=0.05)
    assert record["t_quench_s"] < record["t_end_s"]
    # one JSON object under one key, strict JSON
    payload = json.loads(ods["magnetics.code.parameters"])
    assert set(payload) == {IP_INTEGRATOR_CORRECTION_KEY}


def test_a_declined_record_says_why_with_unmeasured_values_as_null(tmp_path):
    # a positive tail is not the integrator's step: declined, record uncorrected
    measured = _true_current(TIME) + 3.0e3 * (TIME > 0.311)
    ods = _mapped(tmp_path, measured)
    record = ip_integrator_correction_record(ods)
    assert not record["leak_applied"] and not record["step_applied"]
    assert record["step_reason"] == "step is not negative"
    assert record["t_quench_s"] is None  # not measured: null, not NaN
    assert "NaN" not in ods["magnetics.code.parameters"]


def test_an_era_with_the_correction_off_still_gets_a_record(tmp_path, monkeypatch):
    monkeypatch.setattr(magnetics_mapping, "_plasma_integrator_for_shot", lambda _shot: None)
    ods = _mapped(tmp_path, _true_current(TIME))
    record = ip_integrator_correction_record(ods)
    assert record["correction"] == "none"
    assert record["leak_tau_s"] is None
    assert not record["step_applied"]
    assert record["step_reason"] == "correction not enabled for this shot"


def test_other_keys_on_code_parameters_are_kept(tmp_path):
    ods = ODS()
    ods["magnetics.code.parameters"] = json.dumps({"other": 1})
    magnetics_mapping._record_ip_integrator_correction(ods, {"step_applied": True, "step_a": -1.0})
    payload = json.loads(ods["magnetics.code.parameters"])
    assert payload["other"] == 1
    assert payload[IP_INTEGRATOR_CORRECTION_KEY]["step_a"] == -1.0


def test_non_json_code_parameters_are_not_overwritten():
    ods = ODS()
    ods["magnetics.code.parameters"] = "<parameters>x</parameters>"
    with pytest.raises(ValueError, match="non-JSON"):
        magnetics_mapping._record_ip_integrator_correction(ods, {"step_applied": True})
    assert ods["magnetics.code.parameters"] == "<parameters>x</parameters>"


def test_a_product_without_the_record_reads_as_none():
    ods = ODS()
    assert ip_integrator_correction_record(ods) is None
    assert "magnetics" not in ods  # the read did not materialize the path


def test_the_record_survives_a_json_product_round_trip(tmp_path):
    ods = _mapped(tmp_path, _recorded(TIME, _true_current(TIME), STEP, TAU))
    path = tmp_path / "product.json"
    save_omas_json(ods, str(path))
    reloaded = load_omas_json(str(path))
    assert ip_integrator_correction_record(reloaded) == ip_integrator_correction_record(ods)


def test_the_corrected_trace_and_the_record_agree(tmp_path):
    """The record is not decoration: applied means magnetics.ip lost the step."""
    ods = _mapped(tmp_path, _recorded(TIME, _true_current(TIME), STEP, TAU))
    time = np.asarray(ods["magnetics.ip.0.time"])
    data = np.asarray(ods["magnetics.ip.0.data"])
    end = ip_integrator_correction_record(ods)["t_end_s"]
    tail = (time > end + 0.005) & (time < 0.9)
    assert ip_integrator_correction_record(ods)["step_applied"]
    assert tail.any(), "the mapped window must reach past the discharge end"
    assert np.max(np.abs(data[tail])) < 0.1e3


def test_the_diagnostics_manifest_carries_the_record(tmp_path, monkeypatch):
    """The stage copies the IDS record into channel_status.magnetics verbatim."""
    import gzip

    from vaft.omas import vest_upstream

    shot = 43017
    raw = tmp_path / "raw.json.gz"
    with gzip.open(raw, "wt", encoding="utf-8") as handle:
        json.dump({"shot": shot, "fields": {"12": {"data": np.linspace(1, 2, 200).tolist(), "type": "slow"}}}, handle)
    static, manifest = vest_upstream.build_static_ods(vest_upstream.machine_era_for_shot(shot).name)
    static_path = tmp_path / "static.json.gz"
    vest_upstream.write_stage_product(static, manifest, output=static_path, metadata=tmp_path / "static.json")
    record = {"correction": "leak_and_quench_step", "step_applied": True, "step_a": -8000.0}

    def fake_dynamic(component, *_args, target_time, **_kwargs):
        grid = np.asarray(target_time, dtype=float)
        component["magnetics.ip.0.data"] = np.zeros(grid.size)
        component["magnetics.ip.0.time"] = grid
        component["magnetics.time"] = grid
        magnetics_mapping._record_ip_integrator_correction(component, record)
        return {}

    monkeypatch.setattr(vest_upstream, "vfit_magnetics_dynamic", fake_dynamic)
    _, diagnostics_manifest = vest_upstream.build_diagnostics_ods(
        shot=shot, raw_source=raw, static_ods=static_path, tstart=0.0, tend=0.002, dt=1e-3
    )
    status = diagnostics_manifest["channel_status"]["magnetics"]
    assert status["status"] != "unavailable"
    assert status[IP_INTEGRATOR_CORRECTION_KEY] == record


def test_a_record_read_back_as_bytes_is_still_read(monkeypatch):
    """An HSDS string leaf can come back as bytes; ODS itself will not hold them."""
    ods = ODS()
    magnetics_mapping._record_ip_integrator_correction(ods, {"step_applied": True})
    text = ods["magnetics.code.parameters"]
    monkeypatch.setattr(magnetics_mapping, "get_path", lambda _ods, _path: text.encode("utf-8"))
    assert ip_integrator_correction_record(ods) == {"step_applied": True}


def test_a_non_finite_record_keeps_its_own_reason(tmp_path):
    measured = _recorded(TIME, _true_current(TIME), STEP, TAU)
    measured[int(np.searchsorted(TIME, 0.4))] = np.nan
    record = ip_integrator_correction_record(_mapped(tmp_path, measured))
    assert record["correction"] == "leak_and_quench_step"
    assert not record["step_applied"]
    assert record["step_reason"] == "non-finite samples in the record; not corrected"


def test_the_production_magnetics_builder_stores_the_record(tmp_path, monkeypatch):
    """vfit_magnetics_dynamic (the diagnostics stage's path) wires the record through.

    Everything except the plasma current is stubbed; the Ip chain is the real one.
    """
    source = tmp_path / "raw.json.gz"
    _write_shot(source, SHOT, _recorded(TIME, _true_current(TIME), STEP, TAU))
    grid = np.arange(0.25, 0.6, 1e-3)

    def context(*_args, **_kwargs):
        return magnetics_mapping._MagneticsContext(
            source_time=grid, target_time=grid, flux_loops=[], probes=[]
        )

    noop = lambda *args, **kwargs: None  # noqa: E731
    monkeypatch.setattr(magnetics_mapping, "_prepare_magnetics_context", context)
    for name in ("_map_flux_loops", "_map_probes", "vfit_limiter_shunts_dynamic",
                 "_map_rogowski_coils", "_map_diamagnetic_flux"):
        monkeypatch.setattr(magnetics_mapping, name, noop)
    ods = ODS()
    magnetics_mapping.vfit_magnetics_dynamic(ods, SHOT, 0.25, 0.6, 1e-3, raw_source=source)
    record = ip_integrator_correction_record(ods)
    assert record["step_applied"] and record["step_a"] == pytest.approx(STEP, rel=0.05)
