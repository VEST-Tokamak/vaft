"""The VEST in-situ Penning gauge (PIG) as barometry.gauge.1, through the corrective path (#894).

The PIG is an oscilloscope recording archived under FileDB
``legacy/barometry_pig/{shot}/`` for the shots it was taken on.  What is pinned:

* the processing chain reproduces the donor (VEST_MainPlot field 900);
* gauge.0 -- the routine main gauge -- is never touched, and nothing is
  written when no PIG is archived;
* the corrective update rewrites only ``barometry`` of an existing diagnostics
  product, and the eddy product computed from the earlier file still composes.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omas import ODS

from vaft.database.filedb import FileDB
from vaft.machine_mapping import barometry as barometry_module
from vaft.machine_mapping.barometry import (
    PENNING_TYPE_INDEX,
    BarometryPigUnavailableError,
    barometry,
    barometry_pig,
    pig_archive_exists,
    vfit_barometry_static,
)
from vaft.machine_mapping.registry import port_phi
from vaft.process.barometry import (
    moving_mean_omitnan,
    odd_window_span,
    penning_pressure_from_current,
    screen_clipping_mask,
)

SHOT = 49299
COEFFICIENT, EXPONENT = 0.39445, 0.8768  # vest.yaml barometry_pig, 260611 bootstrap
SHUNT = 500.0


# --------------------------------------------------------------------------- #
# vaft.process.barometry
# --------------------------------------------------------------------------- #


def test_the_power_law_inverts_its_own_calibration():
    pressure_mbar = np.array([1e-6, 1e-5, 3e-4, 2e-3])
    current = COEFFICIENT * pressure_mbar**EXPONENT
    assert penning_pressure_from_current(current, COEFFICIENT, EXPONENT) == pytest.approx(pressure_mbar, rel=1e-12)


def test_a_non_positive_current_has_no_pressure():
    out = penning_pressure_from_current(np.array([0.0, -1e-5, 1e-5]), COEFFICIENT, EXPONENT)
    assert np.isnan(out[:2]).all() and np.isfinite(out[2])


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan])
def test_the_calibration_must_be_positive(bad):
    with pytest.raises(ValueError):
        penning_pressure_from_current([1e-5], bad, EXPONENT)
    with pytest.raises(ValueError):
        penning_pressure_from_current([1e-5], COEFFICIENT, bad)


@pytest.mark.parametrize(("dt", "span"), [(1e-6, 51), (0.4e-6, 125)])
def test_a_0_05_ms_window_matches_the_donor_sample_counts(dt, span):
    assert odd_window_span(np.arange(100_000) * dt, 5e-5) == span


def test_a_span_longer_than_the_record_averages_it_whole():
    # MATLAB movmean / pandas rolling(center=True, min_periods=1): every window
    # clips to the record, so a 51-sample span over 10 samples is their mean.
    values = np.arange(10, dtype=float)
    span = odd_window_span(np.arange(10) * 1e-6, 5e-5)
    assert span == 51
    smoothed = moving_mean_omitnan(values, span)
    expected = pd.Series(values).rolling(span, center=True, min_periods=1).mean().to_numpy()
    np.testing.assert_allclose(smoothed, expected)
    np.testing.assert_allclose(smoothed, 4.5)


def test_the_moving_mean_is_matlab_smoothdata_movmean_omitnan():
    rng = np.random.default_rng(7)
    values = rng.normal(size=2_000)
    values[rng.choice(values.size, 300, replace=False)] = np.nan
    values[:3] = np.nan  # a NaN run at the start is filled from its neighbours
    expected = pd.Series(values).rolling(51, center=True, min_periods=1).mean().to_numpy()
    np.testing.assert_allclose(moving_mean_omitnan(values, 51), expected, rtol=0, atol=1e-14)
    assert np.isfinite(moving_mean_omitnan(values, 51)).all()


def test_a_window_with_no_finite_sample_stays_nan():
    out = moving_mean_omitnan(np.array([np.nan, np.nan, np.nan, 1.0]), 3)
    assert np.isnan(out[0]) and out[2] == 1.0


def test_full_scale_samples_are_flagged_not_altered():
    volts = np.array([0.1, 0.8, 0.8038, 0.7])
    assert screen_clipping_mask(volts, 0.8).tolist() == [False, True, True, False]


# --------------------------------------------------------------------------- #
# archive fixtures
# --------------------------------------------------------------------------- #


def _waveform(n: int = 2_000, dt: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    t_scope = np.arange(n) * dt - 0.02
    volts = 0.05 + 0.6 * np.exp(-(((t_scope - 0.0) / 2e-4) ** 2))
    volts[::37] = -0.002  # sub-floor samples, as on the coarse-scale shots
    volts[n // 2 - 5 : n // 2 + 5] = 0.8  # the scope at its top of screen
    return t_scope, volts


def _write_share_csv(root: Path, shot: int = SHOT, *, full_scale: float | None = 0.8) -> np.ndarray:
    t_scope, volts = _waveform()
    directory = root / str(shot)
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"time_s": t_scope + 0.3, "pig_shunt_voltage_V": volts, "pig_current_A": volts / SHUNT}
    ).to_csv(directory / f"pig_raw_{shot}.csv", index=False, float_format="%.10g")
    if full_scale is not None:
        (directory / "provenance.json").write_text(json.dumps({"ch1_full_scale_V": full_scale}))
    return volts


def _write_scope_csv(path: Path, *, scale: float = 0.2, position: float = 1.0) -> None:
    t_scope, volts = _waveform()
    header = [
        "Model,MDO3014", "Firmware Version,1.26", "", "Waveform Type,ANALOG",
        "Point Format,Y", "Horizontal Units,s", "Horizontal Scale,0.004",
        "Horizontal Delay,0", "Sample Interval,1e-06", f"Record Length,{t_scope.size}",
        "Gating,0.0% to 100.0%", "Probe Attenuation,1", "Vertical Units,V",
        "Vertical Offset,0", f"Vertical Scale,{scale}", f"Vertical Position,{position}",
        "", "", "", "Label,", "TIME,CH1",
    ]
    rows = [f"{t:.9g},{v:.6g}" for t, v in zip(t_scope, volts)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(header + rows) + "\n")


def _with_main_gauge() -> ODS:
    ods = ODS(consistency_check=False)
    vfit_barometry_static(ods)
    ods["barometry.gauge.0.pressure.time"] = np.linspace(0.25, 0.35, 11)
    ods["barometry.gauge.0.pressure.data"] = np.full(11, 1.3e-3)
    return ods


# --------------------------------------------------------------------------- #
# vaft.machine_mapping.barometry.barometry_pig
# --------------------------------------------------------------------------- #


def test_the_pig_is_gauge_1_with_the_donor_chain(tmp_path):
    volts = _write_share_csv(tmp_path)
    ods = _with_main_gauge()
    summary = barometry_pig(ods, SHOT, data_root=tmp_path)

    current = volts / SHUNT
    torr_free = penning_pressure_from_current(current, COEFFICIENT, EXPONENT)
    expected_pa = moving_mean_omitnan(torr_free, 51) * 100.0  # mbar -> Pa
    np.testing.assert_allclose(ods["barometry.gauge.1.pressure.data"], expected_pa, rtol=1e-12)
    assert ods["barometry.gauge.1.pressure.time"][0] == pytest.approx(0.28)
    assert ods["barometry.gauge.1.name"] == "VEST PIG"
    assert ods["barometry.gauge.1.type.index"] == PENNING_TYPE_INDEX == 1
    assert ods["barometry.gauge.1.position.r"] == 0.25
    assert ods["barometry.gauge.1.position.z"] == 1.0
    # 330 deg clockwise from 12 o'clock is port 11U6, IMAS phi 30 deg.
    assert ods["barometry.gauge.1.position.phi"] == pytest.approx(port_phi("11U6"))
    assert math.degrees(ods["barometry.gauge.1.position.phi"]) == pytest.approx(30.0)
    assert summary["smoothing_span_samples"] == 51
    assert summary["clipped_samples"] == 10 and len(summary["clipped_intervals_s"]) == 1
    assert summary["nonpositive_current_fraction"] > 0


def test_gauge_0_is_left_exactly_as_it_was(tmp_path):
    _write_share_csv(tmp_path)
    ods = _with_main_gauge()
    before = {k: np.copy(v) if isinstance(v, np.ndarray) else v for k, v in ods["barometry.gauge.0"].flat().items()}
    barometry_pig(ods, SHOT, data_root=tmp_path)
    after = ods["barometry.gauge.0"].flat()
    assert before.keys() == after.keys()
    for key, value in before.items():
        assert np.array_equal(np.asarray(value), np.asarray(after[key]))


def test_the_scope_export_is_shifted_onto_the_vest_clock(tmp_path):
    _write_scope_csv(tmp_path / str(SHOT) / f"{SHOT}.csv")
    ods = _with_main_gauge()
    summary = barometry_pig(ods, SHOT, data_root=tmp_path)
    assert summary["file_format"] == "tektronix_csv"
    assert ods["barometry.gauge.1.pressure.time"][0] == pytest.approx(-0.02 + 0.3)
    # (5 div - 1 div) * 0.2 V/div: the header's top of screen.
    assert summary["full_scale_V"] == pytest.approx(0.8)
    assert summary["clipped_samples"] == 10


def test_unknown_full_scale_is_said_rather_than_assumed(tmp_path):
    _write_share_csv(tmp_path, full_scale=None)
    summary = barometry_pig(_with_main_gauge(), SHOT, data_root=tmp_path)
    assert summary["clipping_assessed"] is False and summary["clipped_samples"] == 0


def test_an_excluded_shot_is_refused(tmp_path):
    _write_share_csv(tmp_path, 49285)
    with pytest.raises(BarometryPigUnavailableError, match="excluded"):
        barometry_pig(_with_main_gauge(), 49285, data_root=tmp_path)


def test_a_missing_archive_names_where_it_looked(tmp_path):
    with pytest.raises(BarometryPigUnavailableError, match="Searched"):
        barometry_pig(_with_main_gauge(), SHOT, data_root=tmp_path)


def test_the_pig_never_goes_to_gauge_0_nor_before_it(tmp_path):
    _write_share_csv(tmp_path)
    with pytest.raises(ValueError, match="gauge.0 is the routine"):
        barometry_pig(_with_main_gauge(), SHOT, data_root=tmp_path, gauge_index=0)
    with pytest.raises(BarometryPigUnavailableError, match="map the main gauge first"):
        barometry_pig(ODS(consistency_check=False), SHOT, data_root=tmp_path)


def test_a_scope_export_whose_second_column_is_not_ch1_is_refused(tmp_path):
    path = tmp_path / str(SHOT) / f"{SHOT}.csv"
    _write_scope_csv(path)
    path.write_text(path.read_text().replace("TIME,CH1", "TIME,CH2"))
    with pytest.raises(BarometryPigUnavailableError, match="not CH1"):
        barometry_pig(_with_main_gauge(), SHOT, data_root=tmp_path)


def test_a_time_axis_with_unparsable_rows_is_refused(tmp_path):
    _write_share_csv(tmp_path)
    path = tmp_path / str(SHOT) / f"pig_raw_{SHOT}.csv"
    lines = path.read_text().splitlines()
    lines[100] = "junk,0.1,0.0002"
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(BarometryPigUnavailableError, match="not finite and strictly increasing"):
        barometry_pig(_with_main_gauge(), SHOT, data_root=tmp_path)


def test_a_configuration_error_is_raised_not_reported_unavailable(tmp_path, monkeypatch):
    from vaft.machine_mapping.utils import VestConfigurationError

    _write_share_csv(tmp_path)

    def broken(position):
        raise VestConfigurationError("port 11U6 is not at clock 300")

    monkeypatch.setattr(barometry_module, "_pig_phi", broken)
    monkeypatch.setattr(
        barometry_module,
        "vfit_barometry_dynamic",
        lambda ods, *a, **k: ods.__setitem__("barometry.gauge.0.pressure.data", np.ones(3)),
    )
    with pytest.raises(VestConfigurationError):
        barometry(ODS(consistency_check=False), SHOT, 0.25, 0.35, 0.01, pig_data_root=tmp_path)


# --------------------------------------------------------------------------- #
# routine diagnostics: gauge.1 only where archived
# --------------------------------------------------------------------------- #


@pytest.fixture
def fake_main_gauge(monkeypatch):
    def dynamic(ods, shot, tstart, tend, dt, **kwargs):
        ods["barometry.gauge.0.pressure.time"] = np.linspace(tstart, tend, 5)
        ods["barometry.gauge.0.pressure.data"] = np.full(5, 1e-3)

    monkeypatch.setattr(barometry_module, "vfit_barometry_dynamic", dynamic)


def test_without_an_archive_barometry_is_gauge_0_only(tmp_path, fake_main_gauge):
    for root in (None, tmp_path):
        ods = ODS(consistency_check=False)
        assert barometry(ods, SHOT, 0.25, 0.35, 0.01, pig_data_root=root) is None
        assert len(ods["barometry.gauge"]) == 1
    assert not pig_archive_exists(SHOT, None)


def test_with_an_archive_barometry_adds_gauge_1(tmp_path, fake_main_gauge):
    _write_share_csv(tmp_path)
    ods = ODS(consistency_check=False)
    summary = barometry(ods, SHOT, 0.25, 0.35, 0.01, pig_data_root=tmp_path)
    assert summary["status"] == "success" and len(ods["barometry.gauge"]) == 2


def test_an_unmappable_archive_keeps_gauge_0_and_says_why(tmp_path, fake_main_gauge):
    _write_share_csv(tmp_path, 49285)
    ods = ODS(consistency_check=False)
    summary = barometry(ods, 49285, 0.25, 0.35, 0.01, pig_data_root=tmp_path)
    assert summary["status"] == "unavailable" and "excluded" in summary["reason"]
    assert len(ods["barometry.gauge"]) == 1


def test_routine_consumers_still_read_the_main_gauge():
    from vaft.omas import shot_class

    assert shot_class.PRESSURE_BASE == "barometry.gauge.0.pressure"


# --------------------------------------------------------------------------- #
# archive CLI and the corrective update
# --------------------------------------------------------------------------- #


def _source_share(tmp_path: Path) -> tuple[Path, Path]:
    source = tmp_path / "package"
    _write_share_csv(source / "raw_tmp", full_scale=None)
    raw = source / "raw"
    raw.mkdir(parents=True)
    (source / "raw_tmp" / str(SHOT) / f"pig_raw_{SHOT}.csv").rename(raw / f"pig_raw_{SHOT}.csv")
    summary = source / "pig_summary.csv"
    summary.write_text(f"shot,ch1_screen_top_V\n{SHOT},0.8\n")
    return raw, summary


def _diagnostics_product(db: FileDB, shot: int = SHOT) -> Path:
    from vaft.omas import save
    from vaft.omas.vest_upstream import sha256_file

    ods = _with_main_gauge()
    ods["pf_active.time"] = np.linspace(0.0, 1.0, 5)
    ods["magnetics.ip.0.time"] = np.linspace(0.0, 1.0, 5)
    ods["magnetics.ip.0.data"] = np.ones(5)
    product = db.omas_product("diagnostics", shot=shot)
    product.parent.mkdir(parents=True)
    save(ods, product)
    manifest = db.omas_manifest("diagnostics", shot=shot)
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        json.dumps(
            {
                "stage": "diagnostics",
                "status": "success",
                "output": {"name": product.name, "sha256": sha256_file(product)},
                "channel_status": {"barometry": {"status": "success"}},
            }
        )
    )
    return product


def test_archive_copies_bytes_and_records_provenance(tmp_path, capsys):
    from vaft.cli.barometry_pig import main

    raw, summary = _source_share(tmp_path)
    db = tmp_path / "filedb"
    assert main(["archive", str(raw), "--filedb", str(db), "--summary", str(summary)]) == 0
    archived = db / "legacy" / "barometry_pig" / str(SHOT) / f"pig_raw_{SHOT}.csv"
    assert archived.read_bytes() == (raw / archived.name).read_bytes()
    provenance = json.loads((archived.parent / "provenance.json").read_text())
    assert provenance["ch1_full_scale_V"] == 0.8
    assert provenance["files"][archived.name]["format"] == "share_raw_csv"
    # Re-archiving unchanged bytes touches nothing.
    assert main(["archive", str(raw), "--filedb", str(db)]) == 0
    assert '"action": "unchanged"' in capsys.readouterr().out.splitlines()[-1]


def test_a_changed_export_supersedes_the_archived_bytes(tmp_path):
    from vaft.cli.barometry_pig import main

    raw, _ = _source_share(tmp_path)
    db = tmp_path / "filedb"
    main(["archive", str(raw), "--filedb", str(db)])
    source = raw / f"pig_raw_{SHOT}.csv"
    source.write_text(source.read_text().replace("0.28,", "0.2800000001,", 1))
    main(["archive", str(raw), "--filedb", str(db)])
    kept = list((db / "legacy" / "barometry_pig" / str(SHOT) / "superseded").iterdir())
    assert len(kept) == 1 and kept[0].name.startswith(f"pig_raw_{SHOT}.sha-")


def test_the_update_adds_gauge_1_and_changes_nothing_else(tmp_path):
    from vaft.cli.barometry_pig import main
    from vaft.database.barometry_update import update_diagnostics_barometry
    from vaft.omas import load
    from vaft.omas.vest_upstream import sha256_file

    raw, summary = _source_share(tmp_path)
    db = FileDB(tmp_path / "filedb")
    main(["archive", str(raw), "--filedb", str(db.root), "--summary", str(summary)])
    product = _diagnostics_product(db)
    before = load(product)
    old_sha = sha256_file(product)

    result = update_diagnostics_barometry(db, SHOT)
    assert result.status == "success" and result.previous_sha256 == old_sha
    after = load(product)
    assert len(after["barometry.gauge"]) == 2
    for name in ("pf_active", "magnetics"):
        assert before[name].flat().keys() == after[name].flat().keys()
    np.testing.assert_array_equal(
        before["barometry.gauge.0.pressure.data"], after["barometry.gauge.0.pressure.data"]
    )
    manifest = json.loads(db.omas_manifest("diagnostics", shot=SHOT).read_text())
    assert manifest["output"]["sha256"] == sha256_file(product)
    assert manifest["revisions"][-1]["changed_ids"] == ["barometry"]
    assert manifest["revisions"][-1]["previous_output"]["sha256"] == old_sha
    assert manifest["channel_status"]["barometry"]["pig"]["clipped_samples"] == 10

    # Applying the same upload again changes nothing.
    again = update_diagnostics_barometry(db, SHOT)
    assert again.status == "unchanged" and sha256_file(product) == result.sha256


def test_the_update_refuses_a_product_with_gauges_it_does_not_know(tmp_path):
    from vaft.database.barometry_update import BarometryUpdateError, update_diagnostics_barometry
    from vaft.omas import load, save
    from vaft.omas.vest_upstream import sha256_file

    db = FileDB(tmp_path / "fdb")
    product = _diagnostics_product(db)
    ods = load(product)
    for index in (1, 2):
        ods[f"barometry.gauge.{index}.name"] = f"other {index}"
    save(ods, product)
    manifest_path = db.omas_manifest("diagnostics", shot=SHOT)
    manifest = json.loads(manifest_path.read_text())
    manifest["output"]["sha256"] = sha256_file(product)
    manifest_path.write_text(json.dumps(manifest))
    _write_share_csv(tmp_path / "fdb" / "legacy" / "barometry_pig")
    with pytest.raises(BarometryUpdateError, match="3 gauges"):
        update_diagnostics_barometry(db, SHOT)


def test_the_update_refuses_a_product_its_manifest_does_not_describe(tmp_path):
    from vaft.database.barometry_update import BarometryUpdateError, update_diagnostics_barometry

    db = FileDB(tmp_path)
    _write_share_csv(tmp_path / "legacy" / "barometry_pig")
    _diagnostics_product(db)
    manifest = db.omas_manifest("diagnostics", shot=SHOT)
    record = json.loads(manifest.read_text())
    record["output"]["sha256"] = "0" * 64
    manifest.write_text(json.dumps(record))
    with pytest.raises(BarometryUpdateError, match="does not describe"):
        update_diagnostics_barometry(db, SHOT)


def test_shots_without_a_product_or_an_archive_are_unavailable(tmp_path):
    from vaft.database.barometry_update import update_diagnostics_barometry

    db = FileDB(tmp_path)
    assert update_diagnostics_barometry(db, SHOT).status == "unavailable"
    _diagnostics_product(db)
    assert "no PIG archived" in update_diagnostics_barometry(db, SHOT).reason


def test_an_eddy_product_from_the_earlier_file_still_composes(tmp_path):
    from vaft.database.barometry_update import update_diagnostics_barometry
    from vaft.database.composition import compose_stage_products
    from vaft.omas import save
    from vaft.omas.vest_upstream import sha256_file

    db = FileDB(tmp_path)
    _write_share_csv(tmp_path / "legacy" / "barometry_pig")
    product = _diagnostics_product(db)
    eddy = tmp_path / "eddy" / "eddy.json"
    eddy.parent.mkdir()
    eddy_ods = ODS(consistency_check=False)
    eddy_ods["pf_passive.time"] = np.linspace(0.0, 1.0, 5)
    eddy_ods["pf_passive.loop.0.current"] = np.zeros(5)
    save(eddy_ods, eddy)
    eddy_manifest = tmp_path / "eddy" / "manifest.json"
    eddy_manifest.write_text(json.dumps({"input": {"diagnostics_sha256": sha256_file(product)}}))

    update_diagnostics_barometry(db, SHOT)
    composed, _ = compose_stage_products(diagnostics=product, eddy=eddy, eddy_manifest=eddy_manifest)
    assert len(composed["barometry.gauge"]) == 2


def test_a_revision_touching_an_eddy_input_does_not_vouch_for_the_old_file(tmp_path):
    from vaft.database.composition import _revised_from_sha256

    product = tmp_path / "omas" / "diagnostics" / str(SHOT) / "output" / "diagnostics.json.gz"
    manifest = product.parent.parent / "metadata" / "manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        json.dumps(
            {
                "revisions": [
                    {"changed_ids": ["barometry"], "previous_output": {"sha256": "a" * 64}},
                    {"changed_ids": ["magnetics"], "previous_output": {"sha256": "b" * 64}},
                    {"changed_ids": ["barometry"], "previous_output": {"sha256": "c" * 64}},
                ]
            }
        )
    )
    # "c" -> current changed only barometry; "b" -> "c" changed magnetics, so
    # neither "b" nor "a" (older still) describes the current eddy inputs.
    assert _revised_from_sha256(product) == {"c" * 64}
