from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from omas import ODS

from vaft.machine_mapping.hard_x_rays import (
    HXR_FLUX_ENERGIES_KEV,
    hard_x_rays,
    hard_x_rays_from_flux_csv,
    load_hxr_flux_csv,
    load_hxr_raw_csv,
    resolve_hxr_time_alignment,
)


def _write_flux(root: Path, shot: int, data: np.ndarray, *, per_shot: bool = True) -> Path:
    directory = root / str(shot) if per_shot else root
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"digitizer_hxr_Eflux_17592_{shot}.csv"
    np.savetxt(path, data, delimiter=",")
    return path


def _flux(rows: int = 40) -> np.ndarray:
    return np.arange(rows * 5, dtype=float).reshape(rows, 5) * 1e-5


def test_eflux_maps_to_one_channel_with_energy_major_radiance(tmp_path):
    _write_flux(tmp_path, 12345, _flux())
    ods = ODS()
    hard_x_rays(ods, 12345, data_root=tmp_path, time_offset=0.3)

    radiance = ods["hard_x_rays.channel.0.radiance.data"]
    assert radiance.shape == (5, 40)
    np.testing.assert_allclose(radiance, _flux().T)
    energies = [ods[f"hard_x_rays.channel.0.energy_band.{i}.energies"][0] for i in range(5)]
    np.testing.assert_allclose(energies, np.array(HXR_FLUX_ENERGIES_KEV) * 1e3)
    # Nominal labels only: no invented band edges.
    assert "lower_bound" not in ods["hard_x_rays.channel.0.energy_band.0"]
    assert ods["hard_x_rays.ids_properties.homogeneous_time"] == 1


def test_time_is_bin_centre_after_the_trigger(tmp_path):
    _write_flux(tmp_path, 12345, _flux())
    ods = ODS()
    hard_x_rays(ods, 12345, data_root=tmp_path, time_offset=0.3)
    assert ods["hard_x_rays.channel.0.radiance.validity"] == 0
    time = ods["hard_x_rays.time"]
    assert time[0] == pytest.approx(0.3005)
    assert time[-1] == pytest.approx(0.3395)
    np.testing.assert_allclose(ods["hard_x_rays.channel.0.radiance.time"], time)


def test_flat_directory_and_archive_time_reference(tmp_path):
    _write_flux(tmp_path, 12345, _flux(), per_shot=False)
    ods = ODS()
    hard_x_rays(ods, 12345, data_root=tmp_path, time_reference="archive")
    assert ods["hard_x_rays.time"][0] == pytest.approx(0.0005)


def test_negative_bins_are_suspect_not_removed(tmp_path):
    data = _flux()
    data[3, 2] = -1e-4
    _write_flux(tmp_path, 12345, data)
    ods = ODS()
    hard_x_rays(ods, 12345, data_root=tmp_path, time_offset=0.0)
    flags = ods["hard_x_rays.channel.0.radiance.validity_timed"]
    assert flags.tolist() == [0, 0, 0, -1] + [0] * 36
    assert ods["hard_x_rays.channel.0.radiance.validity"] == -1
    assert ods["hard_x_rays.channel.0.radiance.data"][2, 3] == pytest.approx(-1e-4)


def test_appended_records_are_rejected(tmp_path):
    path = _write_flux(tmp_path, 12345, _flux(120))
    with pytest.raises(ValueError, match="3 appended records"):
        load_hxr_flux_csv(path)
    with pytest.raises(ValueError, match="append mode"):
        hard_x_rays(ODS(), 12345, data_root=tmp_path, time_offset=0.0)


def test_missing_file_names_the_searched_paths(tmp_path):
    with pytest.raises(FileNotFoundError, match="digitizer_hxr_Eflux_17592_12345.csv"):
        hard_x_rays(ODS(), 12345, data_root=tmp_path)


def test_packaged_hxr_trigger_is_authoritative():
    alignment = resolve_hxr_time_alignment(40587)
    assert alignment.source == "hxr_trigger"
    assert alignment.offset_seconds == pytest.approx(0.300)


def test_sxr_trigger_is_the_cotrigger_fallback():
    # 40568 logs only SXR; HXR is read from the same digitizer-17592 record.
    alignment = resolve_hxr_time_alignment(40568)
    assert alignment.source == "sxr_cotrigger"
    assert alignment.offset_seconds == pytest.approx(0.300)


def test_hxr_entry_wins_over_sxr(tmp_path):
    settings = tmp_path / "trigger-settings.yaml"
    settings.write_text(
        "shots:\n  47370:\n    SXR:\n      start_time_ms: 287\n    HXR:\n      start_time_ms: 285\n",
        encoding="utf-8",
    )
    alignment = resolve_hxr_time_alignment(47370, trigger_settings_path=settings)
    assert (alignment.source, alignment.offset_seconds) == ("hxr_trigger", pytest.approx(0.285))


def test_unlogged_shot_stays_trigger_relative_with_a_warning():
    with pytest.warns(RuntimeWarning, match="trigger-relative"):
        alignment = resolve_hxr_time_alignment(12345)
    assert (alignment.source, alignment.offset_seconds) == ("trigger_relative", 0.0)


def test_provenance_is_recorded(tmp_path):
    path = _write_flux(tmp_path, 12345, _flux())
    ods = ODS()
    hard_x_rays(ods, 12345, data_root=tmp_path, time_offset=0.0)
    assert ods["hard_x_rays.ids_properties.source"] == str(path)
    comment = ods["hard_x_rays.ids_properties.comment"]
    assert "arbitrary units" in comment and "time_alignment=explicit" in comment
    params = json.loads(ods["hard_x_rays.code.parameters"])
    assert params["dropped_energy_keV"] == [210.0]
    assert params["unfolding_model"]["name"] == "deconvolution1.model"


def test_consistency_checked_ods_round_trips(tmp_path):
    _write_flux(tmp_path, 12345, _flux())
    ods = hard_x_rays_from_flux_csv(12345, data_root=tmp_path, time_offset=0.3, consistency_check=True)
    output = tmp_path / "hxr.json"
    ods.save(str(output))
    loaded = ODS().load(str(output))
    np.testing.assert_allclose(loaded["hard_x_rays.channel.0.radiance.data"], _flux().T)


def test_raw_csv_is_transposed_to_samples_by_channel(tmp_path):
    path = tmp_path / "digitizer_hxr_raw_17592_40140.csv"
    np.savetxt(path, np.ones((4, 10)), delimiter=",")
    raw = load_hxr_raw_csv(path, sample_rate=10.0)
    assert raw["data"].shape == (10, 4)
    assert raw["time"][-1] == pytest.approx(0.9)
    np.savetxt(path, np.ones((5, 10)), delimiter=",")
    with pytest.raises(ValueError, match="at most 4"):
        load_hxr_raw_csv(path)


@pytest.fixture
def historic_hxr(tmp_path):
    root = tmp_path / "legacy" / "hard_x_rays"
    directory = root / "26801"
    directory.mkdir(parents=True)
    path = directory / "26801HXR.csv"
    with path.open("w", newline="") as stream:
        stream.write("," + ",".join(map(str, range(30))) + "\n")
        # Occupied zeros, a bin-boundary event, and an event beyond the display.
        for index in range(50_000):
            value = (4, 0, 99.75, 100, 10_000)[index] if index < 5 else 0
            stream.write(f"{index},{value}" + ",0" * 29 + "\n")
    sidecar = directory / "provenance.json"
    sidecar.write_text(json.dumps({
        "shot": 26801,
        "diagnostic": "hard_x_rays",
        "files": [{
            "file": path.name,
            "variant": "historical_shot_csv",
            "sha256": sha256(path.read_bytes()).hexdigest(),
            "historical_spectrum_review": {"time_axis": {
                "unit": "ms", "status": "reconstructed_from_plotted_spectrum",
                "approx_edges_ms": (300.5 + np.arange(31)).tolist(),
            }},
        }],
    }), encoding="utf-8")
    return root, path, sidecar


def test_historical_hxr_stage_round_trips_counts_and_units(historic_hxr, tmp_path):
    from vaft.omas import load
    from vaft.omas.vest_upstream import build_hard_x_rays_ods, write_stage_product

    root, path, _ = historic_hxr
    ods, manifest = build_hard_x_rays_ods(shot=26801, data_root=root)
    output = tmp_path / "hard_x_rays.json.gz"
    metadata = tmp_path / "manifest.json"
    write_stage_product(ods, manifest, output=output, metadata=metadata)
    loaded = load(output)
    channel = loaded["hard_x_rays.channel.0"]
    counts = channel["radiance.data"]
    assert counts.shape == (100, 30)
    assert counts.sum() == 2 and counts[0, 0] == counts[1, 0] == 1
    assert len(channel["energy_band"]) == 100
    assert "energy_band.0.energies" not in channel
    assert channel["radiance.validity"] == -2
    assert (channel["radiance.validity_timed"] == -2).all()
    assert loaded["hard_x_rays.time"][0] == pytest.approx(0.301)
    raw_params = loaded["hard_x_rays.code.parameters"]
    params = ET.fromstring(raw_params if isinstance(raw_params, str) else raw_params.to_string())
    assert "events per" in params.findtext("stored_units")
    assert params.findtext("occupied_zeros_per_time_bin").split()[0] == "1"
    assert params.findtext("positive_events_above_display_per_time_bin").split()[0] == "1"
    assert str(path) == loaded["hard_x_rays.ids_properties.source"]
    assert manifest["status"] == "success"
    assert manifest["input"]["format"] == "historical_shot_csv"
    assert build_hard_x_rays_ods(shot=26899, data_root=root)[1]["status"] == "unavailable"


def test_historical_hxr_requires_the_matching_provenance(historic_hxr):
    root, path, sidecar = historic_hxr
    original = sidecar.read_text()
    sidecar.write_text(original.replace(sha256(path.read_bytes()).hexdigest(), "wrong"))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        hard_x_rays(ODS(), 26801, data_root=root)
    sidecar.unlink()
    with pytest.raises(ValueError, match="invalid historical HXR provenance"):
        hard_x_rays(ODS(), 26801, data_root=root)
