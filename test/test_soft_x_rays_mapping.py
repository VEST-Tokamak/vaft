import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omas import ODS

import vaft.machine_mapping.soft_x_rays as sxr_mapping
from vaft.machine_mapping.soft_x_rays import (
    build_time_axis,
    default_channel_map,
    load_sxr_geometry_table,
    resolve_sxr_geometry_table,
    save_soft_x_rays_ods,
    soft_x_rays,
    soft_x_rays_from_digitizer_csv,
    resolve_sxr_time_alignment,
)


def _write_tiny_geometry(root: Path) -> None:
    root.mkdir()
    (root / "lowermid").mkdir()
    np.savetxt(root / "rgrid.csv", np.linspace(0, 800, 5), delimiter=",")
    np.savetxt(root / "zgrid.csv", np.linspace(-1200, 1200, 5), delimiter=",")
    los = np.zeros((5, 5))
    np.fill_diagonal(los, 1.0)
    np.savetxt(root / "lowermid" / "twofilter_horizontalLOS_ch_1_.csv", los, delimiter=",")


def test_build_time_axis_uses_seconds():
    got = build_time_axis(3, sample_rate=10.0, time_offset=0.2)
    np.testing.assert_allclose(got, [0.2, 0.3, 0.4])


def test_default_channel_map_uses_canonical_wiring_and_filters():
    top = default_channel_map("17592", 40)
    assert (top[0]["array"], top[0]["array_channel"]) == ("vertical", 1)
    assert (top[19]["array"], top[19]["array_channel"]) == ("vertical", 20)
    assert (top[20]["array"], top[20]["array_channel"]) == ("horizontal", 1)
    assert (top[39]["array"], top[39]["array_channel"]) == ("horizontal", 20)

    mapping = default_channel_map("22577", 64)
    assert (mapping[0]["array"], mapping[0]["filter_material"], mapping[0]["array_channel"]) == (
        "bottom", "Be", 1,
    )
    assert (mapping[16]["array"], mapping[16]["filter_material"], mapping[16]["array_channel"]) == (
        "bottom", "Al", 1,
    )
    assert (mapping[32]["array"], mapping[32]["filter_material"], mapping[32]["array_channel"]) == (
        "lowermid", "Be", 16,
    )
    assert (mapping[63]["array"], mapping[63]["filter_material"], mapping[63]["array_channel"]) == (
        "lowermid", "Al", 1,
    )
    assert all(item["filter_thickness_m"] == pytest.approx(0.2e-6) for item in mapping)


def test_packaged_soft_x_ray_geometry_table_is_available():
    table = resolve_sxr_geometry_table()
    assert table is not None
    assert table.name == "line_of_sight_endpoints.csv"
    table_frame = pd.read_csv(table)
    assert list(table_frame.columns) == [
        "daq_label",
        "array",
        "channel",
        "first_r",
        "first_z",
        "second_r",
        "second_z",
        "phi",
    ]
    assert "source" not in table_frame.columns

    geometry = load_sxr_geometry_table(table)
    assert len(geometry) == 72
    assert ("lowermid", 1) in geometry
    assert geometry[("horizontal", 1)]["daq_label"] == "17592"
    assert geometry[("lowermid", 1)]["daq_label"] == "22577"
    # The CSV column holds a VEST clock angle; the loader returns IMAS phi, so
    # that it and the IDS cannot disagree about a chord's frame.
    # The raw column is asserted above, through pandas.
    np.testing.assert_allclose(geometry[("horizontal", 1)]["phi"], 0.0)
    np.testing.assert_allclose(geometry[("lowermid", 1)]["phi"], np.deg2rad(240.0))




def test_soft_x_rays_uses_packaged_phi_for_default_daq_mapping(tmp_path):
    data_root = tmp_path / "data"
    data_root.mkdir()
    np.savetxt(data_root / "digitizer_22577_12345.csv", np.array([[1.0, 2.0, 3.0]]), delimiter=",")
    ods = soft_x_rays_from_digitizer_csv(
        12345,
        22577,
        data_root=data_root,
        sample_rate=1.0,
        time_offset=0.0,
    )
    # The packaged table stores 120 deg as a VEST *clock* angle; the IMAS
    # toroidal angle is its reflection, 240 deg.
    np.testing.assert_allclose(
        ods["soft_x_rays.channel.0.line_of_sight.first_point.phi"],
        np.deg2rad(240.0),
    )
    assert ods["soft_x_rays.channel.0.filter_window.0.material.index"] == 10
    assert ods["soft_x_rays.channel.0.filter_window.0.thickness"] == pytest.approx(0.2e-6)
    assert "etendue" not in ods["soft_x_rays.channel.0"].keys()


def test_soft_x_rays_maps_digitizer_csv_to_omas_brightness(tmp_path):
    geometry_root = tmp_path / "geometry"
    _write_tiny_geometry(geometry_root)

    data_root = tmp_path / "data"
    data_root.mkdir()
    # CSV convention: channel rows, time samples across columns.
    values = np.array(
        [
            [1.0, 2.0, 3.0, 4.0],
            [10.0, 20.0, 30.0, 40.0],
        ]
    )
    np.savetxt(data_root / "digitizer_test_12345.csv", values, delimiter=",")

    channel_map = [
        {
            "source_column": 0,
            "array": "lowermid",
            "array_channel": 1,
            "name": "LM Ch 1",
            "identifier": "test:lowermid:1",
        },
        {"source_column": 1, "name": "Generic Ch 2", "identifier": "test:generic:2"},
    ]

    ods = soft_x_rays_from_digitizer_csv(
        12345,
        "test",
        data_root=data_root,
        geometry_root=geometry_root,
        channel_map=channel_map,
        sample_rate=2.0,
        time_offset=0.0,
        baseline_range=(0, 1),
    )

    np.testing.assert_allclose(ods["soft_x_rays.time"], [0.0, 0.5, 1.0, 1.5])
    np.testing.assert_allclose(
        ods["soft_x_rays.channel.0.brightness.data"][0],
        [0.0, 1.0, 2.0, 3.0],
    )
    np.testing.assert_allclose(
        ods["soft_x_rays.channel.1.brightness.data"][0],
        [0.0, 10.0, 20.0, 30.0],
    )
    assert ods["soft_x_rays.channel.0.name"] == "LM Ch 1"
    assert np.isfinite(ods["soft_x_rays.channel.0.line_of_sight.first_point.r"])
    assert "line_of_sight" not in ods["soft_x_rays.channel.1"]
    assert ods["soft_x_rays.channel.0.energy_band.0.upper_bound"] == 20_000.0
    assert "energy_band" not in ods["soft_x_rays.channel.1"]


def test_unverified_sxr_wiring_keeps_digitizer_waveform_without_default_band(tmp_path):
    source = tmp_path / "digitizer_17592_39107.csv"
    values = np.arange(123, dtype=float).reshape(41, 3)
    np.savetxt(source, values, delimiter=",")

    ods = soft_x_rays_from_digitizer_csv(39107, digitizer_file=source, time_reference="archive")
    assert ods["soft_x_rays.channel.39.energy_band.0.upper_bound"] == 20_000.0
    channel = ods["soft_x_rays.channel.40"]
    assert channel["identifier"] == "17592:digitizer:41"
    assert "wiring unverified" in channel["name"]
    assert "energy_band" not in channel
    np.testing.assert_array_equal(channel["brightness.data"], [values[40]])
    np.testing.assert_array_equal(channel["brightness.time"], ods["soft_x_rays.time"])

    explicit = soft_x_rays_from_digitizer_csv(
        39107, digitizer_file=source, time_reference="archive", energy_band=(500.0, 8000.0),
    )
    assert explicit["soft_x_rays.channel.40.energy_band.0.lower_bound"] == 500.0
    assert explicit["soft_x_rays.channel.40.energy_band.0.upper_bound"] == 8000.0


def test_soft_x_rays_populates_existing_ods(tmp_path):
    data_root = tmp_path / "data"
    data_root.mkdir()
    np.savetxt(data_root / "digitizer_test_12345.csv", np.array([[1.0, 2.0, 3.0]]), delimiter=",")
    ods = ODS()
    soft_x_rays(
        ods,
        12345,
        "test",
        data_root=data_root,
        channel_map=[{"source_column": 0, "name": "Only Ch"}],
        sample_rate=1.0,
        time_offset=0.0,
    )
    assert ods["soft_x_rays.channel.0.identifier"] == "Only Ch"
    assert ods["soft_x_rays.channel.0.brightness.data"].shape == (1, 3)


def test_save_soft_x_rays_ods_accepts_consistency_check_true(tmp_path):
    data_root = tmp_path / "data"
    data_root.mkdir()
    np.savetxt(data_root / "digitizer_test_12345.csv", np.array([[1.0, 2.0, 3.0]]), delimiter=",")
    output = tmp_path / "sxr.pkl"
    ods = save_soft_x_rays_ods(
        output,
        12345,
        "test",
        data_root=data_root,
        channel_map=[{"source_column": 0, "name": "Only Ch"}],
        sample_rate=1.0,
        time_offset=0.0,
        consistency_check=True,
    )
    assert output.exists()
    assert ods.consistency_check is True
    assert ods["soft_x_rays.channel.0.brightness.data"].shape == (1, 3)


def test_trigger_settings_prefers_explicit_sxr_over_hxr(tmp_path):
    settings = tmp_path / "trigger-settings.yaml"
    settings.write_text(
        "shots:\n"
        "  47370:\n"
        "    SXR:\n"
        "      start_time_ms: 287\n"
        "    HXR:\n"
        "      start_time_ms: 285\n",
        encoding="utf-8",
    )
    alignment = resolve_sxr_time_alignment(47370, trigger_settings_path=settings)
    assert alignment.source == "sxr_trigger"
    assert alignment.offset_seconds == pytest.approx(0.287)


def test_trigger_settings_uses_migrated_early_sxr_record():
    alignment = resolve_sxr_time_alignment(39350)
    assert alignment.source == "sxr_trigger"
    assert alignment.offset_seconds == pytest.approx(0.300)


def test_trigger_settings_uses_455xx_hxr_fallback():
    alignment = resolve_sxr_time_alignment(45539)
    assert alignment.source == "hxr_fallback"
    assert alignment.offset_seconds == pytest.approx(0.285)
    assert "Inferred SXR start" in alignment.detail


def test_trigger_settings_missing_shot_keeps_archive_axis():
    with pytest.warns(RuntimeWarning, match="trigger-relative"):
        alignment = resolve_sxr_time_alignment(12345)
    assert alignment.source == "trigger_relative"
    assert alignment.offset_seconds == 0.0


def test_mapper_uses_sample_v3_rate_and_trigger_settings_by_default(tmp_path):
    data_root = tmp_path / "data"
    data_root.mkdir()
    np.savetxt(data_root / "digitizer_22577_45539.csv", np.array([[1.0, 2.0, 3.0]]), delimiter=",")
    ods = soft_x_rays_from_digitizer_csv(45539, 22577, data_root=data_root)
    np.testing.assert_allclose(
        ods["soft_x_rays.time"],
        0.285 + np.arange(3) / (125e6 / 128.0),
    )


def test_mapper_uses_17592_sample_v3_rate_by_default(tmp_path):
    # Both 455xx-campaign digitizers decimate by 128 (identical 48,828-sample
    # records; validated VEST SXR Viewer convention).
    data_root = tmp_path / "data"
    data_root.mkdir()
    np.savetxt(data_root / "digitizer_17592_45539.csv", np.array([[1.0, 2.0, 3.0]]), delimiter=",")
    ods = soft_x_rays_from_digitizer_csv(45539, 17592, data_root=data_root)
    np.testing.assert_allclose(
        ods["soft_x_rays.time"],
        0.285 + np.arange(3) / (125e6 / 128.0),
    )


def test_aluminum_filter_uses_private_material_identifier(tmp_path):
    data_root = tmp_path / "data"
    data_root.mkdir()
    np.savetxt(
        data_root / "digitizer_22577_45539.csv",
        np.arange(34, dtype=float).reshape(17, 2),
        delimiter=",",
    )
    ods = soft_x_rays_from_digitizer_csv(45539, 22577, data_root=data_root)
    assert ods["soft_x_rays.channel.16.filter_window.0.material.index"] == -1
    assert ods["soft_x_rays.channel.16.filter_window.0.material.name"] == "Al"


def test_explicit_time_override_beats_trigger_settings(tmp_path):
    data_root = tmp_path / "data"
    data_root.mkdir()
    np.savetxt(data_root / "digitizer_22577_45539.csv", np.array([[1.0, 2.0]]), delimiter=",")
    ods = soft_x_rays_from_digitizer_csv(
        45539,
        22577,
        data_root=data_root,
        time_offset=0.1,
    )
    np.testing.assert_allclose(ods["soft_x_rays.time"], 0.1 + np.arange(2) / (125e6 / 128.0))
    assert "explicit" in ods["soft_x_rays.ids_properties.comment"]


def test_shot_level_mapper_merges_available_daqs_without_duplicate_channels(tmp_path):
    data_root = tmp_path / "data"
    data_root.mkdir()
    np.savetxt(
        data_root / "digitizer_17592_12345.csv",
        np.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]]),
        delimiter=",",
    )
    np.savetxt(
        data_root / "digitizer_22577_12345.csv",
        np.array([[100.0, 200.0, 300.0], [1000.0, 2000.0, 3000.0]]),
        delimiter=",",
    )

    ods = soft_x_rays_from_digitizer_csv(12345, data_root=data_root, time_offset=0.0)

    assert len(ods["soft_x_rays.channel"]) == 4
    assert [ods[f"soft_x_rays.channel.{index}.identifier"] for index in range(4)] == [
        "17592:vertical:none:1",
        "17592:vertical:none:2",
        "22577:bottom:Be:1",
        "22577:bottom:Be:2",
    ]
    np.testing.assert_allclose(
        ods["soft_x_rays.channel.0.brightness.time"],
        np.arange(3) / (125e6 / 128.0),
    )
    np.testing.assert_allclose(
        ods["soft_x_rays.channel.2.brightness.time"],
        np.arange(3) / (125e6 / 128.0),
    )
    assert ods["soft_x_rays.ids_properties.homogeneous_time"] == 0
    assert "digitizer_17592_12345.csv" in ods["soft_x_rays.ids_properties.source"]
    assert "digitizer_22577_12345.csv" in ods["soft_x_rays.ids_properties.source"]

    soft_x_rays(ods, 12345, data_root=data_root, time_offset=0.0)
    assert len(ods["soft_x_rays.channel"]) == 4


def test_shot_level_mapper_supports_one_available_daq(tmp_path):
    data_root = tmp_path / "data"
    data_root.mkdir()
    np.savetxt(data_root / "digitizer_17592_12345.csv", np.array([[1.0, 2.0, 3.0]]), delimiter=",")

    ods = soft_x_rays_from_digitizer_csv(12345, data_root=data_root, time_offset=0.0)

    assert len(ods["soft_x_rays.channel"]) == 1
    assert ods["soft_x_rays.channel.0.identifier"] == "17592:vertical:none:1"
    assert ods["soft_x_rays.ids_properties.homogeneous_time"] == 1


def test_explicit_digitizer_file_can_infer_its_daq_label(tmp_path):
    digitizer_file = tmp_path / "digitizer_22577_12345.csv"
    np.savetxt(digitizer_file, np.array([[1.0, 2.0, 3.0]]), delimiter=",")

    ods = soft_x_rays_from_digitizer_csv(12345, digitizer_file=digitizer_file, time_offset=0.0)

    assert ods["soft_x_rays.channel.0.identifier"] == "22577:bottom:Be:1"


def test_explicit_daq_calls_clear_global_time_and_preserve_provenance(tmp_path):
    data_root = tmp_path / "data"
    data_root.mkdir()
    first_source = data_root / "digitizer_17592_12345.csv"
    second_source = data_root / "digitizer_22577_12345.csv"
    np.savetxt(first_source, np.array([[1.0, 2.0, 3.0]]), delimiter=",")
    np.savetxt(second_source, np.array([[10.0, 20.0, 30.0]]), delimiter=",")
    ods = ODS()

    soft_x_rays(ods, 12345, 17592, data_root=data_root, time_offset=0.0)
    np.testing.assert_allclose(ods["soft_x_rays.time"], np.arange(3) / (125e6 / 128.0))

    soft_x_rays(ods, 12345, 22577, data_root=data_root, time_offset=0.0)

    assert len(ods["soft_x_rays.channel"]) == 2
    assert ods["soft_x_rays.ids_properties.homogeneous_time"] == 0
    assert "time" not in ods["soft_x_rays"].keys()
    assert str(first_source) in ods["soft_x_rays.ids_properties.source"]
    assert str(second_source) in ods["soft_x_rays.ids_properties.source"]
    assert str(first_source) in ods["soft_x_rays.ids_properties.comment"]
    assert str(second_source) in ods["soft_x_rays.ids_properties.comment"]


def test_sxr_mapper_does_not_use_raw_database_trigger_correction():
    source = inspect.getsource(sxr_mapping)
    assert "from vaft.database import raw" not in source
    assert "_daq_trigger_time_correction" not in source


def test_missing_info_file_precedes_source_discovery_and_explicit_geometry(tmp_path, monkeypatch):
    from vaft.machine_mapping.utils import VestConfigurationError

    missing = tmp_path / "campaign.yaml"

    def unexpected_lookup(*args, **kwargs):
        pytest.fail("SXR lookup started before validating info_file")

    monkeypatch.setattr(sxr_mapping, "_discover_digitizer_files", unexpected_lookup)
    monkeypatch.setattr(sxr_mapping, "load_sxr_geometry_table", unexpected_lookup)
    with pytest.raises(VestConfigurationError, match=r"campaign\.yaml.*does not exist"):
        soft_x_rays({}, 45531, data_root=tmp_path, info_file=missing)
    with pytest.raises(VestConfigurationError, match=r"campaign\.yaml.*does not exist"):
        sxr_mapping.sxr_sightlines(shot=45531, geometry_table=tmp_path / "los.csv", info_file=missing)


def test_shot_revisions_apply_wiring_filter_and_los_independently(tmp_path):
    import yaml

    from vaft.machine_mapping.soft_x_rays import sxr_sightlines

    table = tmp_path / "los.csv"
    table.write_text(
        "array,channel,daq_label,first_r,first_z,second_r,second_z,phi\n"
        "vertical,3,17592,1.1,0.1,0.2,0.3,0\n",
        encoding="utf-8",
    )
    configuration = tmp_path / "vest.yaml"
    configuration.write_text(yaml.safe_dump({"machine_history": {"soft_x_rays": {"mapping_history": {
        "wiring": {"evidence": "base wiring", "blocks": {}, "revisions": [{
            "from_shot": 100, "to_shot": 102, "evidence": "wiring log",
            "blocks": {"17592": [{"array": "vertical", "start": 0, "count": 1, "first_channel": 3}]},
        }]},
        "filters": {"evidence": "base filters", "by_array": {}, "by_input": {}, "revisions": [{
            "from_shot": 101, "to_shot": 101, "evidence": "filter log",
            "by_input": {"17592": {0: {"material": "Al", "thickness_m": 1e-6}}},
        }]},
        "los": {"evidence": "base LOS", "enabled": True, "table": None, "revisions": [{
            "from_shot": 102, "to_shot": 102, "evidence": "survey",
            "table": str(table),
        }]},
    }}}}), encoding="utf-8")
    expected = {99: (1, None), 100: (3, None), 101: (3, "Al"), 102: (3, None), 103: (1, None)}
    for shot, (physical_channel, material) in expected.items():
        [channel] = default_channel_map("17592", 1, shot=shot, info_file=configuration)
        assert channel["array_channel"] == physical_channel
        assert channel.get("filter_material") == material
    assert sxr_sightlines(shot=102, info_file=configuration).labels == ("vertical:3",)
    np.savetxt(tmp_path / "digitizer_17592_102.csv", [[1.0, 2.0]], delimiter=",")
    ods = soft_x_rays_from_digitizer_csv(
        102, data_root=tmp_path, info_file=configuration, time_reference="archive",
    )
    assert ods["soft_x_rays.channel.0.identifier"] == "17592:vertical:none:3"
    assert ods["soft_x_rays.channel.0.line_of_sight.first_point.r"] == pytest.approx(1.1)
    assert "survey" in ods["soft_x_rays.ids_properties.comment"]


def test_paper_shots_do_not_inherit_later_sxr_wiring_or_los():
    from vaft.machine_mapping.machine_history import sxr_mapping_history
    from vaft.machine_mapping.soft_x_rays import sxr_sightlines

    history = sxr_mapping_history(35783)
    assert history["filters"]["by_array"]["horizontal"] == {"material": "Be", "thickness_m": 1e-5}
    assert default_channel_map(17592, 1, shot=35783)[0]["array"] is None
    with pytest.raises(FileNotFoundError, match="verified SXR LOS"):
        sxr_sightlines(shot=35783)


def _write_axuv_archive(root, *, middle=0.04, last=4, policy="trigger"):
    import hashlib
    import json

    directory = root / "legacy" / "axuv" / "8477"
    directory.mkdir(parents=True, exist_ok=True)
    time = np.array([0.00, middle, 0.10])
    channels = []
    for logical_channel, code in enumerate(range(210, 214), start=1):
        filename = f"{code}.csv"
        source = directory / filename
        voltage = [0.1, -0.2, last if code == 213 else logical_channel]
        np.savetxt(source, np.column_stack((time, voltage)), delimiter=",")
        channels.append({
            "file": filename, "field_code": code, "array": "AXUV 1", "logical_channel": logical_channel,
            "unit": "V", "time_unit": "s", "samples": 3,
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        })
    (directory / "provenance.json").write_text(json.dumps({
        "diagnostic": "axuv", "shot": 8477, "trigger": {"timebase_policy": policy}, "channels": channels,
    }), encoding="utf-8")
    return directory


@pytest.mark.parametrize("change", [{"last": 9}, {"middle": 0.075}, {"policy": "trigger-relative"}])
def test_axuv_repeat_requires_same_verified_record(tmp_path, change):
    from copy import deepcopy

    from vaft.machine_mapping.axuv import axuv

    _write_axuv_archive(tmp_path)
    ods = {}
    axuv(ods, 8477, filedb_root=tmp_path)
    before = deepcopy(ods)
    axuv(ods, 8477, filedb_root=tmp_path)
    np.testing.assert_equal(ods, before)

    _write_axuv_archive(tmp_path, **change)
    with pytest.raises(ValueError, match="Conflicting AXUV"):
        axuv(ods, 8477, filedb_root=tmp_path)
    np.testing.assert_equal(ods, before)


@pytest.mark.parametrize("missing", [
    "time", "channel.1.brightness.time", "channel.2.brightness.data",
    "channel.3.identifier", "ids_properties.source", "ids_properties.comment",
])
def test_axuv_repeat_does_not_restore_missing_data(tmp_path, missing):
    from vaft.machine_mapping.axuv import axuv, axuv_from_filedb

    _write_axuv_archive(tmp_path)
    ods = axuv_from_filedb(8477, filedb_root=tmp_path)
    path = f"soft_x_rays.{missing}"
    del ods[path]
    with pytest.raises(ValueError, match="Conflicting AXUV"):
        axuv(ods, 8477, filedb_root=tmp_path)
    assert path not in ods


@pytest.mark.parametrize("changed", [True, False], ids=["conflict", "unchanged"])
def test_first_digitizer_with_existing_axuv(tmp_path, changed):
    from copy import deepcopy

    _write_axuv_archive(tmp_path)
    ods = soft_x_rays_from_digitizer_csv(8477, data_root=tmp_path)
    assert len(ods["soft_x_rays.channel"]) == 4
    np.testing.assert_array_equal(ods["soft_x_rays.time"], [0.0, 0.04, 0.10])
    before = deepcopy(ods.flat())

    digitizer = tmp_path / "digitizer_17592_8477.csv"
    np.savetxt(digitizer, [[7.0, 8.0]], delimiter=",")
    if changed:
        _write_axuv_archive(tmp_path, last=9)
        with pytest.raises(ValueError, match="Conflicting AXUV"):
            soft_x_rays(ods, 8477, data_root=tmp_path, time_reference="archive")
        np.testing.assert_equal(ods.flat(), before)
        return

    soft_x_rays(ods, 8477, data_root=tmp_path, time_reference="archive")
    assert len(ods["soft_x_rays.channel"]) == 5
    assert ods["soft_x_rays.ids_properties.homogeneous_time"] == 0
    assert "time" not in ods["soft_x_rays"]
    assert ods["soft_x_rays.channel.3.identifier"] == "axuv:1:213"
    np.testing.assert_array_equal(ods["soft_x_rays.channel.3.brightness.time"], [0.0, 0.04, 0.10])
    assert ods["soft_x_rays.channel.4.identifier"].startswith("17592:")
    np.testing.assert_array_equal(ods["soft_x_rays.channel.4.brightness.data"], [[7.0, 8.0]])
    mixed = deepcopy(ods.flat())
    soft_x_rays(ods, 8477, data_root=tmp_path, time_reference="archive")
    np.testing.assert_equal(ods.flat(), mixed)


def test_verified_axuv_preserves_csv_axis_and_checks_identity(tmp_path, monkeypatch):
    from vaft.machine_mapping import axuv_from_filedb
    from vaft.omas.vest_upstream import write_stage_product

    root = tmp_path / "filedb"
    directory = _write_axuv_archive(root)
    time = np.array([0.00, 0.04, 0.10])
    monkeypatch.setenv("VAFT_FILEDB_DIR", str(root))
    for ods in (axuv_from_filedb(8477, filedb_root=root),
                soft_x_rays_from_digitizer_csv(8477, data_root=root / "legacy" / "soft_x_rays"),
                soft_x_rays_from_digitizer_csv(8477)):
        assert ods["soft_x_rays.channel.3.identifier"] == "axuv:1:213"
        np.testing.assert_array_equal(ods["soft_x_rays.time"], time)
        np.testing.assert_array_equal(ods["soft_x_rays.channel.3.brightness.data"], [[0.1, -0.2, 4]])
        assert "line_of_sight" not in ods["soft_x_rays.channel.3"]
        assert "filter_window" not in ods["soft_x_rays.channel.3"]
    product = tmp_path / "axuv.h5"
    write_stage_product(ods, {}, output=product, metadata=tmp_path / "manifest.json")
    restored = ODS()
    restored.load(str(product))
    np.testing.assert_array_equal(restored["soft_x_rays.channel.3.brightness.time"], time)
    np.testing.assert_array_equal(restored["soft_x_rays.channel.3.brightness.data"], [[0.1, -0.2, 4]])

    sr = 1000.0
    digitizer = root / "legacy" / "soft_x_rays" / "8477" / "digitizer_17592_8477.csv"
    digitizer.parent.mkdir(parents=True)
    np.savetxt(digitizer, [[7.0, 8.0]], delimiter=",")
    mixed = soft_x_rays_from_digitizer_csv(8477, sample_rate=sr, time_reference="archive")
    soft_x_rays(mixed, 8477, sample_rate=sr, time_reference="archive")
    assert len(mixed["soft_x_rays.channel"]) == 5
    assert mixed["soft_x_rays.ids_properties.homogeneous_time"] == 0
    assert "time" not in mixed["soft_x_rays"]
    assert mixed["soft_x_rays.channel.0.identifier"].startswith("17592:")
    assert mixed["soft_x_rays.channel.4.identifier"] == "axuv:1:213"
    np.testing.assert_array_equal(mixed["soft_x_rays.channel.0.brightness.time"], [0.0, 1 / sr])
    np.testing.assert_array_equal(mixed["soft_x_rays.channel.4.brightness.time"], time)
    np.testing.assert_array_equal(mixed["soft_x_rays.channel.4.brightness.data"], [[0.1, -0.2, 4]])
    assert str(digitizer) in mixed["soft_x_rays.ids_properties.source"]
    assert str(directory / "provenance.json") in mixed["soft_x_rays.ids_properties.source"]
    assert "timebase policy: trigger" in mixed["soft_x_rays.ids_properties.comment"]
    assert "line_of_sight" not in mixed["soft_x_rays.channel.4"]

    mixed["soft_x_rays.channel.5.identifier"] = "axuv:1:213"
    with pytest.raises(ValueError, match="Conflicting AXUV"):
        soft_x_rays(mixed, 8477, sample_rate=sr, time_reference="archive")
    del mixed["soft_x_rays.channel.5"]

    _write_axuv_archive(root, middle=0.075)
    with pytest.raises(ValueError, match="Conflicting AXUV"):
        soft_x_rays(mixed, 8477, sample_rate=sr, time_reference="archive")
    assert len(mixed["soft_x_rays.channel"]) == 5
    np.testing.assert_array_equal(mixed["soft_x_rays.channel.0.brightness.data"], [[7.0, 8.0]])
    np.testing.assert_array_equal(mixed["soft_x_rays.channel.4.brightness.time"], time)

    specific = soft_x_rays_from_digitizer_csv(8477, "17592", data_root=root, time_reference="archive")
    assert len(specific["soft_x_rays.channel"]) == 1
    (directory / "213.csv").write_text("0,90\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        axuv_from_filedb(8477, filedb_root=root)
    empty = ODS()
    with pytest.raises(ValueError, match="SHA-256"):
        soft_x_rays(empty, 8477)
    assert "soft_x_rays" not in empty


def test_axuv_prefers_consolidated_archive_and_supports_legacy(tmp_path, monkeypatch):
    import hashlib
    import json
    import shutil

    from vaft.machine_mapping import axuv_from_filedb

    canonical = tmp_path / "legacy" / "soft_x_rays" / "8477" / "axuv"
    legacy = tmp_path / "legacy" / "axuv" / "8477"
    canonical.mkdir(parents=True)
    raw = b"0,1\n1,-2\n"
    channels = []
    for channel, field in enumerate(range(210, 214), start=1):
        source = canonical / f"{field}.csv"
        source.write_bytes(raw)
        channels.append({
            "file": source.name, "field_code": field, "array": "AXUV 1", "logical_channel": channel,
            "unit": "V", "time_unit": "s", "samples": 2, "source_sha256": hashlib.sha256(raw).hexdigest(),
        })
    (canonical / "provenance.json").write_text(
        json.dumps({"diagnostic": "axuv", "shot": 8477, "channels": channels}), encoding="utf-8",
    )
    shutil.copytree(canonical, legacy)
    monkeypatch.setenv("VAFT_FILEDB_DIR", str(tmp_path))
    for read in (soft_x_rays_from_digitizer_csv, axuv_from_filedb):
        ods = read(8477)
        assert str(canonical / "provenance.json") in ods["soft_x_rays.ids_properties.source"]
        np.testing.assert_array_equal(ods["soft_x_rays.channel.0.brightness.data"], [[1, -2]])
    (canonical / "210.csv").write_bytes(b"0,3\n")
    for read in (soft_x_rays_from_digitizer_csv, axuv_from_filedb):
        with pytest.raises(ValueError, match="SHA-256"):
            read(8477)
    canonical.rename(tmp_path / "moved")
    for read in (soft_x_rays_from_digitizer_csv, axuv_from_filedb):
        assert str(legacy / "provenance.json") in read(8477)["soft_x_rays.ids_properties.source"]
