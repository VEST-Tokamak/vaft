import gzip
import json
import runpy
import sys
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from omas import ODS

import vaft.machine_mapping.hard_x_rays as hxr_mapping
from vaft.machine_mapping.hard_x_rays import (
    HXR_FLUX_ENERGIES_KEV,
    hard_x_rays,
    hard_x_rays_from_flux_csv,
    load_hxr_flux_csv,
    load_hxr_raw_csv,
    resolve_hxr_time_alignment,
)
from vaft.ods_access import set_path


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
def hxr_root(tmp_path):
    root = tmp_path / "legacy" / "hard_x_rays"
    root.mkdir(parents=True)
    return root


@pytest.fixture
def historic_hxr(hxr_root):
    root = hxr_root
    directory = root / "26801"
    directory.mkdir()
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


@pytest.fixture(params=["ods", "dict"])
def hxr_target(request):
    return ODS(imas_version="3.41.0") if request.param == "ods" else {}


def test_hxr_alternates_formats_without_replacing_caller_data(historic_hxr, hxr_target):
    root, csv, _ = historic_hxr
    flux = _write_flux(root, 26801, _flux())
    target = hxr_target
    set_path(target, "dataset_description.data_entry.pulse", 26801)
    set_path(target, "hard_x_rays.ids_properties.provider", "caller")
    set_path(target, "hard_x_rays.channel.0.detector.centre.r", 0.4)
    set_path(target, "hard_x_rays.channel.1.name", "other")

    hard_x_rays(target, 26801, historical_file=csv)
    for cycle in range(2):
        hard_x_rays(target, 26801, flux_file=flux, time_offset=0.3)
        ids = target["hard_x_rays"]
        props, channel = ids["ids_properties"], ids["channel"][0]
        assert props["source"] == str(flux) and props["creation_date"]
        if cycle:
            nodes = props["provenance"]["node"]
            assert list(nodes[0]["sources"]) == ["caller"]
            assert nodes[1]["path"] == "time"
        else:
            assert "provenance" not in props
            set_path(target, "hard_x_rays.ids_properties.provenance.node.0.sources", ["caller"])
            set_path(target, "hard_x_rays.ids_properties.provenance.node.1.path", "time")
        assert channel["identifier"] == "17592:hxr:Eflux"
        assert len(channel["energy_band"]) == 5
        for index, energy in enumerate(HXR_FLUX_ENERGIES_KEV):
            np.testing.assert_array_equal(channel["energy_band"][index]["energies"], [energy * 1e3])
        np.testing.assert_allclose(channel["radiance"]["data"], _flux().T)
        np.testing.assert_array_equal(channel["radiance"]["time"], ids["time"])
        assert channel["radiance"]["validity"] == 0

        hard_x_rays(target, 26801, historical_file=csv)
        ids = target["hard_x_rays"]
        props, channel = ids["ids_properties"], ids["channel"][0]
        assert "creation_date" not in props
        assert list(props["provenance"]["node"][0]["sources"]) == [csv.resolve().as_uri(), "caller"]
        assert "identifier" not in channel and "time" not in channel["radiance"]
        assert len(channel["energy_band"]) == 100
        assert all("energies" not in channel["energy_band"][i] for i in range(100))
        assert channel["radiance"]["data"].shape == (100, 30)
        assert channel["radiance"]["validity"] == -2
        assert ids["time"][0] == pytest.approx(0.301)
        assert props["provider"] == "caller"
        assert channel["detector"]["centre"]["r"] == 0.4
        assert ids["channel"][1]["name"] == "other"
        assert target["dataset_description"]["data_entry"]["pulse"] == 26801


@pytest.mark.parametrize("kind", ["dict", "ods", "json"])
def test_relative_historical_source_is_removed_after_chdir(historic_hxr, tmp_path, monkeypatch, kind):
    from vaft.omas import load, save

    root, csv, _ = historic_hxr
    flux = _write_flux(root, 26801, _flux())
    target = {} if kind == "dict" else ODS(imas_version="3.41.0")
    set_path(target, "hard_x_rays.ids_properties.provenance.node.0.sources", ["caller"])
    monkeypatch.chdir(csv.parent)
    hard_x_rays(target, 26801, historical_file=csv.name)
    uri = csv.resolve().as_uri()
    assert target["hard_x_rays"]["ids_properties"]["source"] == str(csv.resolve())
    assert list(target["hard_x_rays"]["ids_properties"]["provenance"]["node"][0]["sources"]) == [uri, "caller"]
    if kind == "json":
        target = load(save(target, tmp_path / "historical.json.gz"))
        target.consistency_check = False
    monkeypatch.chdir(tmp_path)
    hard_x_rays(target, 26801, flux_file=flux, time_offset=0.3)
    props = target["hard_x_rays"]["ids_properties"]
    assert props["source"] == str(flux)
    assert list(props["provenance"]["node"][0]["sources"]) == ["caller"]


def test_hxr_rejects_invalid_switch_before_cleanup(historic_hxr, hxr_target):
    root, csv, sidecar = historic_hxr
    flux = _write_flux(root, 26801, _flux(39))
    target = hxr_target
    hard_x_rays(target, 26801, historical_file=csv)
    with pytest.raises(ValueError, match="Eflux shape"):
        hard_x_rays(target, 26801, flux_file=flux, time_offset=0.0)
    ids = target["hard_x_rays"]
    assert len(ids["channel"][0]["energy_band"]) == 100
    assert ids["channel"][0]["radiance"]["data"].sum() == 2
    assert list(ids["ids_properties"]["provenance"]["node"][0]["sources"]) == [csv.resolve().as_uri()]

    _write_flux(root, 26801, _flux())
    hard_x_rays(target, 26801, flux_file=flux, time_offset=0.0)
    date = target["hard_x_rays"]["ids_properties"]["creation_date"]
    # Pass the digest check so that the table validation itself must precede cleanup.
    csv.write_bytes(b"invalid")
    metadata = json.loads(sidecar.read_text())
    metadata["files"][0]["sha256"] = sha256(csv.read_bytes()).hexdigest()
    sidecar.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="invalid historical HXR header"):
        hard_x_rays(target, 26801, historical_file=csv)
    ids = target["hard_x_rays"]
    assert ids["ids_properties"]["creation_date"] == date
    channel = ids["channel"][0]
    assert channel["identifier"] == "17592:hxr:Eflux" and len(channel["energy_band"]) == 5
    np.testing.assert_array_equal(channel["radiance"]["time"], ids["time"])
    np.testing.assert_allclose(channel["radiance"]["data"], _flux().T)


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


def test_historical_hxr_column_accounting_round_trip(historic_hxr, tmp_path):
    from vaft.omas import load
    from vaft.omas.vest_upstream import build_hard_x_rays_ods, write_stage_product

    root, path, sidecar = historic_hxr
    extra_zeros = [j % 3 for j in range(30)]
    extra_overflow = [j % 4 for j in range(30)]
    head = np.zeros((10, 30), dtype=int)  # row 0 is the length; rows 1.. events, then zero padding
    for j in range(30):
        events = [0, 100 * (j + 1), 9999, 10_000] + [0] * extra_zeros[j]
        events += [10_000 + 100 * j + k for k in range(extra_overflow[j])]
        head[: len(events) + 1, j] = [len(events), *events]
    lines = path.read_text().splitlines(keepends=True)
    lines[1:11] = [f"{i}," + ",".join(map(str, row)) + "\n" for i, row in enumerate(head)]
    assert len(lines) == 50_001
    path.write_text("".join(lines))
    metadata = json.loads(sidecar.read_text())
    metadata["files"][0]["sha256"] = sha256(path.read_bytes()).hexdigest()
    sidecar.write_text(json.dumps(metadata))

    ods, manifest = build_hard_x_rays_ods(shot=26801, data_root=root)
    output = tmp_path / "hard_x_rays.json.gz"
    write_stage_product(ods, manifest, output=output, metadata=tmp_path / "manifest.json")
    loaded = load(output)

    expected = np.zeros((100, 30), dtype=int)
    for j in range(30):
        expected[j + 1, j] += 1  # 100*(j+1) opens display bin j+1
        expected[99, j] += 1  # 9999 stays in the last display bin
    counts = loaded["hard_x_rays.channel.0.radiance.data"]
    np.testing.assert_array_equal(counts, expected)
    raw_params = loaded["hard_x_rays.code.parameters"]
    params = ET.fromstring(raw_params if isinstance(raw_params, str) else raw_params.to_string())
    lengths, zeros, overflow = (
        [int(value) for value in params.findtext(key).split()]
        for key in ("archived_entries_per_time_bin", "occupied_zeros_per_time_bin",
                    "positive_events_above_display_per_time_bin")
    )
    assert zeros == [1 + z for z in extra_zeros]
    assert overflow == [1 + o for o in extra_overflow]
    assert lengths == [4 + z + o for z, o in zip(extra_zeros, extra_overflow)]
    assert len(set(zeros)) > 1 and len(set(overflow)) > 1 and zeros != overflow
    np.testing.assert_array_equal(expected.sum(axis=0) + zeros + overflow, lengths)
    assert manifest["status"] == "success"


@pytest.mark.parametrize("token", ["1#00", "100"])
def test_historical_hxr_hash_is_not_a_comment(historic_hxr, token):
    _, csv, sidecar = historic_hxr
    lines = csv.read_text().splitlines(keepends=True)
    # One occupied event in the final time column; '#' must not truncate 1#00 to 1.
    lines[1] = "0,4" + ",0" * 28 + ",1\n"
    lines[2] = "1,0" + ",0" * 28 + f",{token}\n"
    csv.write_text("".join(lines))
    metadata = json.loads(sidecar.read_text())
    metadata["files"][0]["sha256"] = sha256(csv.read_bytes()).hexdigest()
    sidecar.write_text(json.dumps(metadata))
    target = {}
    if token == "100":
        hard_x_rays(target, 26801, historical_file=csv)
        data = target["hard_x_rays"]["channel"][0]["radiance"]["data"]
        assert data[1, 29] == 1 and data[:, 29].sum() == 1
        return
    with pytest.raises(ValueError) as error:
        hard_x_rays(target, 26801, historical_file=csv)
    assert "SHA-256 mismatch" not in str(error.value)


def test_historical_hxr_requires_the_matching_provenance(historic_hxr):
    root, path, sidecar = historic_hxr
    original = sidecar.read_text()
    sidecar.write_text(original.replace(sha256(path.read_bytes()).hexdigest(), "wrong"))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        hard_x_rays(ODS(), 26801, data_root=root)
    sidecar.unlink()
    with pytest.raises(ValueError, match="invalid historical HXR provenance"):
        hard_x_rays(ODS(), 26801, data_root=root)


@pytest.mark.parametrize("duplicate", ["shot", "edges"])
def test_historical_hxr_rejects_duplicate_provenance_keys(historic_hxr, duplicate):
    _, csv, sidecar = historic_hxr
    original = sidecar.read_text()
    if duplicate == "shot":
        # Repeated keys are ambiguous even when the values agree.
        damaged = original.replace('{"shot": 26801, ', '{"shot": 26801, "shot": 26801, ', 1)
    else:
        # Each axis alone is a valid 31-edge axis; the conflict must not resolve silently.
        shifted = json.dumps((400.5 + np.arange(31)).tolist())
        damaged = original.replace('"approx_edges_ms": [', f'"approx_edges_ms": {shifted}, "approx_edges_ms": [', 1)
    assert damaged != original
    sidecar.write_text(damaged)
    target = {"hard_x_rays": {"ids_properties": {"provider": "caller"}}}
    with pytest.raises(ValueError, match="invalid historical HXR provenance: duplicate provenance key"):
        hard_x_rays(target, 26801, historical_file=csv)
    assert target == {"hard_x_rays": {"ids_properties": {"provider": "caller"}}}


def _set_edges(sidecar: Path, edges: list) -> None:
    metadata = json.loads(sidecar.read_text())
    metadata["files"][0]["historical_spectrum_review"]["time_axis"]["approx_edges_ms"] = edges
    sidecar.write_text(json.dumps(metadata))


# Each boolean axis would coerce to a valid 31-edge axis at 1 ms spacing.
_INVALID_EDGES = {
    "bool_first": [False, *range(1, 31)],
    "bool_interior": [0, True, *range(2, 31)],
    "bool_last": [*range(-30, 0), False],
    "huge_integer": [10**400, *(300.5 + np.arange(1, 31)).tolist()],
}


@pytest.mark.parametrize("edge_type", list(_INVALID_EDGES))
def test_historical_hxr_rejects_invalid_edge_type(historic_hxr, edge_type):
    _, csv, sidecar = historic_hxr
    target = {}
    hard_x_rays(target, 26801, historical_file=csv)
    before = json.loads(json.dumps(target, default=lambda value: value.tolist()))
    _set_edges(sidecar, _INVALID_EDGES[edge_type])
    with pytest.raises(ValueError, match="invalid historical HXR provenance"):
        hard_x_rays(target, 26801, historical_file=csv)
    np.testing.assert_equal(json.loads(json.dumps(target, default=lambda value: value.tolist())), before)
    assert target["hard_x_rays"]["time"][0] == pytest.approx(0.301)


_VALID_EDGES = {
    "integers": (list(range(31)), 0.0005),
    "fractional": ((300.5 + np.arange(31)).tolist(), 0.301),
    "negative": ((-15.25 + np.arange(31)).tolist(), -0.01475),
    "numeric_strings": ([str(value) for value in 300.5 + np.arange(31)], 0.301),
}


@pytest.mark.parametrize("edge_type", list(_VALID_EDGES))
def test_historical_hxr_accepts_valid_edge_type(historic_hxr, edge_type):
    _, csv, sidecar = historic_hxr
    edges, first_time = _VALID_EDGES[edge_type]
    _set_edges(sidecar, edges)
    target = {}
    hard_x_rays(target, 26801, historical_file=csv)
    time = target["hard_x_rays"]["time"]
    assert len(time) == 30
    assert time[0] == pytest.approx(first_time)
    np.testing.assert_allclose(np.diff(time), 1e-3)


def test_historical_hxr_allows_keys_repeated_in_separate_objects(historic_hxr):
    _, csv, sidecar = historic_hxr
    metadata = json.loads(sidecar.read_text())
    other = json.loads(json.dumps(metadata["files"][0]))
    other["file"] = "other.csv"
    metadata["files"].append(other)
    sidecar.write_text(json.dumps(metadata))
    target = {}
    hard_x_rays(target, 26801, historical_file=csv)
    assert target["hard_x_rays"]["time"][0] == pytest.approx(0.301)


def test_reloaded_eflux_remaps_to_historical_with_empty_band_structures(historic_hxr, tmp_path):
    from vaft.omas import load, save

    root, csv, _ = historic_hxr
    flux = _write_flux(root, 26801, _flux())
    source = ODS(imas_version="3.41.0")
    set_path(source, "hard_x_rays.ids_properties.provider", "caller")
    hard_x_rays(source, 26801, flux_file=flux, time_offset=0.3)
    first = save(source, tmp_path / "eflux.json.gz")

    reloaded = load(first)
    reloaded.consistency_check = False
    hard_x_rays(reloaded, 26801, historical_file=csv)
    second = save(reloaded, tmp_path / "historical.json.gz")

    with gzip.open(second, "rt", encoding="utf-8") as stream:
        bands = json.load(stream)["hard_x_rays"]["channel"][0]["energy_band"]
    assert bands == [{}] * 100

    final = load(second)
    channel = final["hard_x_rays.channel.0"]
    assert len(channel["energy_band"]) == 100
    assert "energy_band.0.energies" not in channel
    assert channel["name"] == "Archived HXR events (uncalibrated)"
    assert channel["radiance.data"].shape == (100, 30) and channel["radiance.data"].sum() == 2
    assert final["hard_x_rays.ids_properties.provider"] == "caller"


def test_hxr_rejects_sidecar_arriving_after_selection(historic_hxr, monkeypatch):
    from vaft.omas.vest_upstream import build_hard_x_rays_ods

    root, csv, sidecar = historic_hxr
    contents = sidecar.read_bytes()
    sidecar.unlink()
    with pytest.raises(ValueError, match="invalid historical HXR provenance"):
        build_hard_x_rays_ods(shot=26801, data_root=root)

    select = hxr_mapping.hxr_archive_inputs

    def select_then_restore(shot, data_root):
        inputs = select(shot, data_root)
        assert inputs == (csv,)
        sidecar.write_bytes(contents)
        return inputs

    def unexpected_mapping(*args, **kwargs):
        pytest.fail("Historical mapping started without a selected sidecar")

    with monkeypatch.context() as patch:
        patch.setattr(hxr_mapping, "hxr_archive_inputs", select_then_restore)
        patch.setattr(hxr_mapping, "hard_x_rays", unexpected_mapping)
        with pytest.raises(ValueError, match="invalid historical HXR provenance"):
            build_hard_x_rays_ods(shot=26801, data_root=root)

    _, manifest = build_hard_x_rays_ods(shot=26801, data_root=root)
    assert manifest["status"] == "success"
    assert manifest["input"] == {
        "format": "historical_shot_csv",
        "sha256": {str(csv): sha256(csv.read_bytes()).hexdigest(), str(sidecar): sha256(contents).hexdigest()},
    }


def test_hxr_maps_hashed_eflux_during_temporary_replacement(hxr_root, monkeypatch):
    from vaft.omas.vest_upstream import build_hard_x_rays_ods

    csv = _write_flux(hxr_root, 40587, _flux())
    original = csv.read_bytes()

    def map_with_replacement(ods, shot, **kwargs):
        try:
            _write_flux(hxr_root, shot, 9 * _flux())
            hard_x_rays(ods, shot, **kwargs)
        finally:
            csv.write_bytes(original)

    monkeypatch.setattr(hxr_mapping, "hard_x_rays", map_with_replacement)
    ods, manifest = build_hard_x_rays_ods(shot=40587, data_root=hxr_root)
    assert manifest["input"]["sha256"] == {str(csv): sha256(original).hexdigest()}
    assert ods["hard_x_rays.ids_properties.source"] == str(csv)
    np.testing.assert_allclose(ods["hard_x_rays.channel.0.radiance.data"], _flux().T)


@pytest.mark.parametrize("replace_pair", [False, True], ids=["sidecar", "csv-and-sidecar"])
def test_hxr_maps_hashed_history_during_temporary_replacement(historic_hxr, monkeypatch, replace_pair):
    from vaft.omas.vest_upstream import build_hard_x_rays_ods

    root, csv, sidecar = historic_hxr
    original = csv.read_bytes()
    metadata = sidecar.read_bytes()
    changed = json.loads(metadata)
    record = changed["files"][0]
    if replace_pair:
        # Turn the occupied zero into a third displayed event.
        replacement = original.replace(b"\n1,0,", b"\n1,50,", 1)
        assert replacement != original
        record["sha256"] = sha256(replacement).hexdigest()
    else:
        record["historical_spectrum_review"]["time_axis"]["approx_edges_ms"] = (310.5 + np.arange(31)).tolist()

    def map_with_replacement(ods, shot, **kwargs):
        try:
            if replace_pair:
                csv.write_bytes(replacement)
            sidecar.write_text(json.dumps(changed), encoding="utf-8")
            hard_x_rays(ods, shot, **kwargs)
        finally:
            if replace_pair:
                csv.write_bytes(original)
            sidecar.write_bytes(metadata)

    monkeypatch.setattr(hxr_mapping, "hard_x_rays", map_with_replacement)
    ods, manifest = build_hard_x_rays_ods(shot=26801, data_root=root)
    assert manifest["input"]["sha256"] == {
        str(csv): sha256(original).hexdigest(), str(sidecar): sha256(metadata).hexdigest(),
    }
    assert ods["hard_x_rays.ids_properties.source"] == str(csv)
    assert list(ods["hard_x_rays.ids_properties.provenance.node.0.sources"]) == [csv.resolve().as_uri()]
    assert ods["hard_x_rays.time"][0] == pytest.approx(0.301)
    assert ods["hard_x_rays.channel.0.radiance.data"].sum() == 2


def test_hxr_rejects_lasting_change_to_selected_eflux(hxr_root, monkeypatch):
    from vaft.omas.vest_upstream import build_hard_x_rays_ods

    _write_flux(hxr_root, 40587, _flux())

    def map_then_change_eflux(ods, shot, **kwargs):
        hard_x_rays(ods, shot, **kwargs)
        _write_flux(hxr_root, shot, 9 * _flux())

    monkeypatch.setattr(hxr_mapping, "hard_x_rays", map_then_change_eflux)
    with pytest.raises(ValueError, match="HXR inputs changed while mapping shot 40587"):
        build_hard_x_rays_ods(shot=40587, data_root=hxr_root)


def test_hxr_rejects_eflux_arriving_during_historical_mapping(historic_hxr, monkeypatch):
    from vaft.omas.vest_upstream import build_hard_x_rays_ods

    root, csv, sidecar = historic_hxr

    def map_then_add_eflux(ods, shot, **kwargs):
        selected = kwargs["historical_file"]
        assert selected.name == csv.name and selected != csv
        assert selected.read_bytes() == csv.read_bytes()
        assert selected.with_name(sidecar.name).read_bytes() == sidecar.read_bytes()
        hard_x_rays(ods, shot, **kwargs)
        _write_flux(root, shot, _flux())

    with monkeypatch.context() as patch:
        patch.setattr(hxr_mapping, "hard_x_rays", map_then_add_eflux)
        with pytest.raises(ValueError, match="HXR inputs changed while mapping shot 26801"):
            build_hard_x_rays_ods(shot=26801, data_root=root)

    eflux = csv.with_name("digitizer_hxr_Eflux_17592_26801.csv")
    ods, manifest = build_hard_x_rays_ods(shot=26801, data_root=root)
    assert manifest["status"] == "success"
    assert manifest["input"] == {
        "format": "digitizer_eflux",
        "sha256": {str(eflux): sha256(eflux.read_bytes()).hexdigest()},
    }
    np.testing.assert_allclose(ods["hard_x_rays.channel.0.radiance.data"], _flux().T)


@pytest.fixture
def hxr_stage(hxr_root, tmp_path, monkeypatch):
    script = (Path(__file__).resolve().parents[3] / "workflow"
              / "automatic_pipeline_2_corrective_data_update" / "generate_hard_x_rays_ods.py")
    output = tmp_path / "hard_x_rays.json.gz"
    metadata = tmp_path / "metadata" / "manifest.json"
    metadata.parent.mkdir()
    main = runpy.run_path(str(script))["main"]
    monkeypatch.setattr(sys, "argv", [
        str(script), "--shot", "26801", "--data-root", str(hxr_root),
        "--output", str(output), "--metadata", str(metadata),
    ])

    def generate(status):
        assert main() == 0
        manifest = json.loads(metadata.read_text())
        assert manifest["status"] == status
        assert manifest["output"] == {"name": output.name, "sha256": sha256(output.read_bytes()).hexdigest()}
        if status != "success":
            assert manifest["input"] == {}
        else:
            assert "retained_input" not in manifest
        return manifest

    return generate, output, metadata


def test_hxr_stage_rejects_missing_empty_band_on_first_run(historic_hxr, hxr_stage, monkeypatch):
    from vaft.omas import load
    from vaft.omas import vest_upstream as vu

    generate, output, _ = hxr_stage
    save = vu.save

    def drop_band(ods, target, **kwargs):
        path = save(ods, target, **kwargs)
        if "hard_x_rays" in ods:
            payload = json.loads(gzip.decompress(path.read_bytes()))
            removed = payload["hard_x_rays"]["channel"][0]["energy_band"].pop()
            assert removed == {}
            path.write_bytes(gzip.compress(json.dumps(payload).encode()))
        return path

    with monkeypatch.context() as patch:
        patch.setattr(vu, "save", drop_band)
        failed = generate("failed")
    assert "energy_band" in failed["error"] and "retained_input" not in failed
    assert "hard_x_rays" not in load(output)
    generate("success")
    assert len(load(output)["hard_x_rays.channel.0.energy_band"]) == 100


@pytest.mark.parametrize("damage", ["data", "unreadable"])
def test_hxr_stage_retains_eflux_after_bad_save_and_recovers(hxr_root, hxr_stage, monkeypatch, damage):
    from vaft.omas import load
    from vaft.omas import vest_upstream as vu

    generate, output, _ = hxr_stage
    _write_flux(hxr_root, 26801, _flux())
    previous = generate("success")
    original = output.read_bytes()
    updated = _write_flux(hxr_root, 26801, 2 * _flux())
    save = vu.save

    def damage_product(ods, target, **kwargs):
        path = save(ods, target, **kwargs)
        assert path.name == output.name and path.parent.parent == output.parent
        if damage == "unreadable":
            path.write_bytes(b"not gzip")
        else:
            # Keep a valid, same-shape product. The writer hashes the altered bytes.
            saved = load(path)
            data = saved["hard_x_rays.channel.0.radiance.data"]
            data[1, 0] = np.nextafter(data[1, 0], np.inf)
            save(saved, path, **kwargs)
        return path

    with monkeypatch.context() as patch:
        patch.setattr(vu, "save", damage_product)
        failed = generate("failed")
    assert failed["retained_input"] == previous["input"]
    assert output.read_bytes() == original
    recovered = generate("success")
    assert recovered["input"]["sha256"] == {str(updated): sha256(updated.read_bytes()).hexdigest()}
    np.testing.assert_allclose(load(output)["hard_x_rays.channel.0.radiance.data"], 2 * _flux().T)


@pytest.mark.parametrize("damage", ["write", "input", "output"])
def test_hxr_stage_checks_metadata_before_replacement(hxr_root, hxr_stage, monkeypatch, damage):
    generate, output, metadata = hxr_stage
    csv = _write_flux(hxr_root, 26801, _flux())
    previous = generate("success")
    original_output, original_metadata = output.read_bytes(), metadata.read_bytes()
    _write_flux(hxr_root, 26801, 2 * _flux())
    write_text = Path.write_text

    def damage_manifest(path, text, **kwargs):
        if path.name == metadata.name:
            record = json.loads(text)
            if record["status"] == "success":
                assert path.parent.parent == metadata.parent
                if damage == "write":
                    write_text(path, "{", **kwargs)
                    raise OSError("metadata write interrupted")
                if damage == "input":
                    record["input"]["sha256"][str(csv)] = "0" * 64
                else:
                    record["output"]["sha256"] = "0" * 64
                text = json.dumps(record)
        return write_text(path, text, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_text", damage_manifest)
        if damage == "write":
            with pytest.raises(OSError, match="metadata write interrupted"):
                generate("success")
            assert metadata.read_bytes() == original_metadata
        else:
            assert generate("failed")["retained_input"] == previous["input"]
    assert output.read_bytes() == original_output
    assert generate("success")["input"] != previous["input"]


def test_hxr_stage_recovers_then_retains_product_on_bad_or_missing_csv(historic_hxr, hxr_stage):
    from vaft.omas import load

    _, csv, sidecar = historic_hxr
    generate, output, _ = hxr_stage
    original = csv.read_bytes()
    csv.write_bytes(b"corrupt")
    initial = generate("failed")
    assert "SHA-256 mismatch" in initial["error"]
    assert str(sidecar) in initial["error"]
    assert "vaft-hxr-" not in initial["traceback"]
    assert "retained_input" not in initial
    placeholder = load(output)
    assert placeholder["dataset_description.data_entry.pulse"] == 26801
    assert "hard_x_rays" not in placeholder

    csv.write_bytes(original)
    success = generate("success")
    expected = {
        "format": "historical_shot_csv",
        "sha256": {str(csv): sha256(original).hexdigest(), str(sidecar): sha256(sidecar.read_bytes()).hexdigest()},
    }
    assert success["input"] == expected
    assert load(output)["hard_x_rays.channel.0.radiance.data"].sum() == 2
    retained = output.read_bytes()

    csv.write_bytes(b"corrupt")
    failed = generate("failed")
    assert "SHA-256 mismatch" in failed["error"]
    assert failed["retained_input"] == expected
    assert output.read_bytes() == retained
    csv.unlink()
    unavailable = generate("unavailable")
    assert "CSV" in unavailable["reason"]
    assert unavailable["retained_input"] == expected
    assert generate("unavailable")["retained_input"] == expected
    assert output.read_bytes() == retained

    csv.write_bytes(original)
    sidecar.write_bytes(sidecar.read_bytes() + b"\n")
    recovered = generate("success")
    assert recovered["input"]["sha256"][str(sidecar)] == sha256(sidecar.read_bytes()).hexdigest()
    assert recovered["input"] != expected
    csv.unlink()
    assert generate("unavailable")["retained_input"] == recovered["input"]

    output.write_bytes(b"changed after recovery")
    assert "retained_input" not in generate("unavailable")
    assert output.read_bytes() == b"changed after recovery"


def test_hxr_stage_recovers_after_failed_metadata_rename(historic_hxr, hxr_stage, monkeypatch):
    import os

    from vaft.omas import load

    root, csv, _ = historic_hxr
    generate, output, metadata = hxr_stage
    previous = generate("success")
    original_metadata = metadata.read_bytes()
    eflux = _write_flux(root, 26801, _flux())
    replace = os.replace

    def fail_metadata(source, target, *args, **kwargs):
        if Path(target) == metadata:
            raise OSError("metadata rename interrupted")
        return replace(source, target, *args, **kwargs)

    # Separate renames: the product may move before the manifest rename fails.
    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_metadata)
        with pytest.raises(OSError, match="metadata rename interrupted"):
            generate("success")
    assert metadata.read_bytes() == original_metadata
    new_output = output.read_bytes()
    assert sha256(new_output).hexdigest() != previous["output"]["sha256"]

    contents = eflux.read_bytes()
    csv.unlink()
    eflux.unlink()
    assert "retained_input" not in generate("unavailable")
    assert output.read_bytes() == new_output

    eflux.write_bytes(contents)
    recovered = generate("success")
    assert recovered["input"]["sha256"] == {str(eflux): sha256(contents).hexdigest()}
    np.testing.assert_allclose(load(output)["hard_x_rays.channel.0.radiance.data"], _flux().T)


@pytest.mark.parametrize("error", [FileNotFoundError, PermissionError])
def test_hxr_stage_records_transient_snapshot_error(historic_hxr, hxr_stage, monkeypatch, error):
    from vaft.omas import load
    from vaft.omas import vest_upstream as vu

    _, csv, _ = historic_hxr
    generate, output, _ = hxr_stage
    previous = generate("success")
    retained = output.read_bytes()
    original = csv.read_bytes()
    copyfile = vu.shutil.copyfile

    def fail_csv_snapshot(source, target, *args, **kwargs):
        if Path(source) == csv:
            raise error(f"transient snapshot failure: {source}")
        return copyfile(source, target, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(vu.shutil, "copyfile", fail_csv_snapshot)
        failed = generate("failed")
    assert f"{error.__name__}: transient snapshot failure" in failed["error"]
    assert failed["retained_input"] == previous["input"]
    assert output.read_bytes() == retained
    assert csv.read_bytes() == original

    recovered = generate("success")
    assert recovered["input"] == previous["input"]
    assert load(output)["hard_x_rays.channel.0.radiance.data"].sum() == 2


@pytest.fixture
def previous_hxr_success(hxr_stage):
    _, output, _ = hxr_stage
    output.write_bytes(b"previous product")
    return {
        "schema_version": 1,
        "stage": "hard_x_rays",
        "shot": 26801,
        "status": "success",
        "input": {"format": "digitizer_eflux", "sha256": {"digitizer_hxr_Eflux_17592_26801.csv": "a" * 64}},
        "output": {"name": output.name, "sha256": sha256(output.read_bytes()).hexdigest()},
    }


def test_hxr_retains_eflux_without_reading_old_sources(hxr_stage, previous_hxr_success):
    generate, _, metadata = hxr_stage
    metadata.write_text(json.dumps(previous_hxr_success))
    assert generate("unavailable")["retained_input"] == previous_hxr_success["input"]


@pytest.mark.parametrize("change", [
    {"schema_version": True}, {"schema_version": 2}, {"stage": "soft_x_rays"},
    {"shot": 26801.0}, {"shot": "26801"}, {"shot": 26802},
    {"status": "failed"}, {"status": "unavailable"}, {"status": "unknown"},
    {"input": None}, {"input": {"format": "digitizer_eflux"}},
    {"input": {"format": "digitizer_eflux", "sha256": {}}},
    {"input": {"format": "digitizer_eflux", "sha256": {"digitizer_hxr_Eflux_17592_26801.csv": None}}},
    {"input": {
        "format": "digitizer_eflux", "sha256": {"digitizer_hxr_Eflux_17592_26801.csv": "a" * 64},
        "retained_input": {},
    }},
    {"input": {"format": "unknown", "sha256": {"digitizer_hxr_Eflux_17592_26801.csv": "a" * 64}}},
    {"input": {"format": "historical_shot_csv", "sha256": {"26801HXR.csv": "a" * 64}}},
    {"input": {"format": "historical_shot_csv", "sha256": {
        "26801HXR.csv": "a" * 64, "elsewhere/provenance.json": "b" * 64,
    }}},
    {"status": "failed", "retained_input": {"format": "historical_shot_csv", "sha256": {
        "26801HXR.csv": "a" * 64, "provenance.json": "z" * 64,
    }}},
    {"status": "unavailable", "retained_input": {
        "format": "digitizer_eflux", "sha256": {"digitizer_hxr_Eflux_17592_26801.csv": "a" * 63},
    }},
])
def test_hxr_rejects_unverified_previous_input(hxr_stage, previous_hxr_success, change):
    generate, output, metadata = hxr_stage
    previous_hxr_success.update(change)
    metadata.write_text(json.dumps(previous_hxr_success))
    assert "retained_input" not in generate("unavailable")
    assert output.read_bytes() == b"previous product"


def test_hxr_rejects_misnamed_product(hxr_stage, previous_hxr_success):
    generate, _, metadata = hxr_stage
    previous_hxr_success["output"]["name"] = "other.json.gz"
    metadata.write_text(json.dumps(previous_hxr_success))
    assert "retained_input" not in generate("unavailable")


@pytest.mark.parametrize("extra", ['"status": "failed"', '"extra": NaN'])
def test_hxr_rejects_ambiguous_or_invalid_json(hxr_stage, previous_hxr_success, extra):
    generate, _, metadata = hxr_stage
    metadata.write_text("{" + extra + ", " + json.dumps(previous_hxr_success)[1:])
    assert "retained_input" not in generate("unavailable")


@pytest.mark.parametrize("contents", [b"{", b"[]", b"\xff", None])
def test_hxr_ignores_unreadable_or_missing_manifest(hxr_stage, contents):
    generate, output, metadata = hxr_stage
    output.write_bytes(b"unidentified product")
    if contents is not None:
        metadata.write_bytes(contents)
    assert "retained_input" not in generate("unavailable")
    assert output.read_bytes() == b"unidentified product"
