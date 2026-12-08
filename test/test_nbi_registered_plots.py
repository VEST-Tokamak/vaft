"""The registered NBI plots, read from an ODS rather than a NUBEAM directory.

`vaft/plot/nubeam.py` draws a live NUBEAM result; these draw a *mapped* one, so
a saved ODS plots without the run that produced it. The catalog contract itself
(returns, ax/show, model type) is covered for every registered plot by
test_plot_contract.py -- what is here is the NBI-specific behaviour.
"""

from __future__ import annotations

import gzip
import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from omas import ODS

import vaft.omas as vomas
from vaft.code.nubeam.outputs import (
    NUBEAMFluxSurfaceAverages,
    NUBEAMOutputs,
    NUBEAMRadialGrid,
)
from vaft.machine_mapping.core_sources import core_sources_from_nubeam
from vaft.machine_mapping.nbi import nbi
from vaft.plot import registry

ZONES = 4
NBI_PLOTS = (
    "nbi_profile_electron_heating",
    "nbi_profile_ion_heating",
    "nbi_profile_current_drive",
)


@pytest.fixture
def ods(tmp_path):
    outputs = NUBEAMOutputs(
        workdir=tmp_path,
        runid="TESTRUN",
        profiles={
            "pbe": np.array([100.0, 200.0, 300.0, 400.0]),
            "pbi": np.array([10.0, 20.0, 30.0, 40.0]),
            "curbeam": np.array([1.0, 2.0, 3.0, 4.0]),
        },
        grid=NUBEAMRadialGrid(
            rho=np.linspace(0.0, 1.0, ZONES + 1),
            volume=np.linspace(0.0, 8.0, ZONES + 1),
            area=np.linspace(0.0, 2.0, ZONES + 1),
        ),
        # j_parallel is derived from equilibrium geometry, so an ODS that is
        # to offer the current-drive plot has to carry the averages and b0.
        flux_surface=NUBEAMFluxSurfaceAverages(
            f=np.full(ZONES + 1, 1.0),
            gm1=np.full(ZONES + 1, 2.0 * np.pi),
            gm5=np.full(ZONES + 1, 4.0),
        ),
    )
    out = ODS()
    core_sources_from_nubeam(out, outputs, b0=2.0)
    return out


def test_every_nbi_plot_is_registered():
    for name in NBI_PLOTS:
        assert name in registry.canonical_names()
        assert registry.get_spec(name).subject == "nbi"


def test_a_mapped_ods_offers_the_nbi_plots(ods):
    offered = {row["name"] for row in vomas.available_plots(ods)}
    assert set(NBI_PLOTS) <= offered


def test_an_ods_without_a_beam_does_not_offer_them():
    """Discovery must not advertise a plot the data cannot support."""
    empty = ODS()
    empty["equilibrium.time_slice.0.global_quantities.ip"] = -1.0e5
    offered = {row["name"] for row in vomas.available_plots(empty)}
    assert not (set(NBI_PLOTS) & offered)


@pytest.mark.parametrize("name", NBI_PLOTS)
def test_each_plot_draws_the_mapped_profile(ods, name):
    figure, axes = getattr(vomas, f"plot_{name}")(ods)
    assert len(axes.lines) == 1
    assert len(axes.lines[0].get_xdata()) == ZONES
    plt.close(figure)


def test_labels_carry_the_imas_unit_not_nubeams(ods):
    """core_sources is a density; the per-zone watts stayed in the adapter."""
    figure, axes = vomas.plot_nbi_profile_electron_heating(ods)
    assert "W" in axes.get_ylabel()
    assert "m" in axes.get_ylabel()  # per cubic metre
    assert r"$\rho_{tor,norm}$" in axes.get_xlabel()
    plt.close(figure)


def test_the_beam_is_found_by_identifier_not_position(ods):
    """core_sources holds every source; nothing fixes the beam's index."""
    # Push the NBI entry to index 1 by inserting another source ahead of it.
    shifted = ODS()
    shifted["core_sources.source.0.identifier.index"] = 7  # ohmic
    shifted["core_sources.source.0.identifier.name"] = "ohmic"
    base = "core_sources.source.1"
    for key, value in ods.flat().items():
        if key.startswith("core_sources.source.0."):
            shifted[base + key[len("core_sources.source.0") :]] = value
    figure, axes = vomas.plot_nbi_profile_electron_heating(shifted)
    assert len(axes.lines) == 1
    plt.close(figure)


def test_an_ods_with_sources_but_no_beam_says_which_it_has():
    ods = ODS()
    ods["core_sources.source.0.identifier.index"] = 7
    ods["core_sources.source.0.identifier.name"] = "ohmic"
    with pytest.raises(ValueError) as error:
        vomas.plot_nbi_profile_electron_heating(ods)
    message = str(error.value)
    assert "no neutral-beam entry" in message
    assert "ohmic" in message


def test_plotting_does_not_mutate_the_ods(ods):
    before = set(ods.flat().keys())
    for name in NBI_PLOTS:
        figure, _ = getattr(vomas, f"plot_{name}")(ods)
        plt.close(figure)
    assert set(ods.flat().keys()) == before


def test_the_current_drive_plot_is_not_offered_without_equilibrium_geometry(tmp_path):
    """j_parallel is derived; with no flux-surface averages it is absent, and
    discovery must not advertise a plot for a field that was never written."""
    outputs = NUBEAMOutputs(
        workdir=tmp_path,
        runid="NOGEOM",
        profiles={
            "pbe": np.linspace(10.0, 1.0, ZONES),
            "curbeam": np.linspace(5.0, 0.5, ZONES),
        },
        grid=NUBEAMRadialGrid(
            rho=np.linspace(0.0, 1.0, ZONES + 1),
            volume=np.linspace(0.0, 8.0, ZONES + 1),
            area=np.linspace(0.0, 2.0, ZONES + 1),
        ),
    )
    out = ODS()
    core_sources_from_nubeam(out, outputs, b0=2.0)

    offered = {row["name"] for row in vomas.available_plots(out)}
    assert "nbi_profile_electron_heating" in offered
    assert "nbi_profile_current_drive" not in offered


def test_nbi_scope_uses_provenance_and_keeps_invalid_samples(monkeypatch, tmp_path):
    import vaft.machine_mapping.nbi as mapping

    def load_scope(shot, *, filedb_root, time_reference):
        assert filedb_root == tmp_path
        assert time_reference == "archive"
        return {
            "time_s": np.array([0.0, 0.001, 0.002, 0.003]),
            "extracted_electrical_power_W": np.array([0.0, float(shot), np.nan, 0.0]),
            "extraction_voltage_V": np.array([0.0, 10000.0, 12000.0, 0.0]),
            "ch5_scope_V": np.array([0.0, -0.7, -0.8, 0.0]),
            "provenance": {"sha256": str(shot)},
        }

    monkeypatch.setattr(mapping, "load_nbi_scope", load_scope)
    entries = []
    for shot in (43873, 43875):
        ods = ODS()
        ods["nbi.code.name"] = "vaft.machine_mapping.nbi"
        ods["nbi.code.parameters"] = json.dumps({"shot": shot, "sha256": str(shot)})
        entries.append(ods)

    assert "nbi_time_scope" in {row["name"] for row in vomas.available_plots(entries[0])}
    figure, axes = vomas.plot_nbi_time_scope(
        entries, filedb_root=tmp_path, time_reference="archive", time_range=(0.001, 0.003),
    )
    assert "Scope-trigger" in axes.get_xlabel()
    assert "kW" in axes.get_ylabel()
    assert [line.get_label() for line in axes.lines] == ["#43873", "#43875"]
    np.testing.assert_allclose(axes.lines[0].get_xdata(), [1.0, 2.0, 3.0])
    np.testing.assert_allclose(axes.lines[0].get_ydata(), [43.873, np.nan, 0.0])
    plt.close(figure)

    fig = vomas.plot_nbi_time_scope(
        entries, filedb_root=tmp_path, time_reference="archive", backend="plotly",
    )
    assert len(fig.data) == 2
    voltage = vomas.extract_nbi_time_scope(
        entries[0], field="extraction_voltage", filedb_root=tmp_path, time_reference="archive"
    )
    assert voltage.y_unit == "kV"
    np.testing.assert_allclose(voltage.series[0].y, [0.0, 10.0, 12.0, 0.0])
    ch5 = vomas.extract_nbi_time_scope(
        entries[0], field="ch5", filedb_root=tmp_path, time_reference="archive"
    )
    assert "raw" in ch5.y_label
    np.testing.assert_allclose(ch5.series[0].y, [0.0, -0.7, -0.8, 0.0])


def test_nbi_time_energy_and_topview_use_mapped_ids_paths():
    ods = ODS()
    nbi(ods)
    ods["nbi.unit.0.energy.data"] = [8000.0, 9500.0]
    ods["nbi.unit.0.energy.time"] = [0.300, 0.307]
    figure, axes = vomas.plot_nbi_time_energy(ods, xunit="ms", yunit="keV")
    np.testing.assert_allclose(axes.lines[0].get_xdata(), [300.0, 307.0])
    np.testing.assert_allclose(axes.lines[0].get_ydata(), [8.0, 9.5])
    plt.close(figure)

    wall = "wall.description_2d.0.limiter.unit.0.outline"
    ods[f"{wall}.r"] = [0.105, 0.8, 0.8]
    ods[f"{wall}.z"] = [0.0, 0.1, -0.1]
    model = vomas.extract_nbi_geometry_topview(ods)
    beam, = (layer for layer in model.layers if layer.label.endswith("beam axis"))
    tangency, = (layer for layer in model.layers if layer.label.endswith("tangency"))
    start = np.array([beam.r[0], beam.z[0]])
    end = np.array([beam.r[-1], beam.z[-1]])
    tangent = np.array([tangency.r[0], tangency.z[0]])
    assert np.linalg.norm(tangent) == pytest.approx(0.22129)
    assert np.dot(tangent, end - start) == pytest.approx(0.0, abs=1e-12)
    assert np.linalg.norm(end) == pytest.approx(0.8)
    assert start[0] * end[1] - start[1] * end[0] < 0
    fig, _ = vomas.plot_nbi_geometry_topview(ods)
    plt.close(fig)


def test_nbi_daq_plot_uses_shot_calibration_and_standard_plot_adapters(tmp_path):
    from vaft.plot import nbi_time_daq

    def mapped(shot):
        archive = tmp_path / "raw" / str(shot) / f"vest_{shot}_daq_raw.json.gz"
        archive.parent.mkdir(parents=True)
        field = {"type": "slow", "t0": 0.0, "dt": 40e-6, "data": [0.0, 1.0, 1.2]}
        with gzip.open(archive, "wt", encoding="utf-8") as handle:
            json.dump({"shot": shot, "fields": {"138": field, "144": field}}, handle)
        ods = ODS()
        nbi(ods, shot, {"filedb_root": tmp_path})
        return ods

    calibrated, raw = mapped(24560), mapped(24444)
    options = {"filedb_root": tmp_path, "time_range": (40e-6, 80e-6)}
    assert "nbi_time_daq" in {r["name"] for r in vomas.available_plots(calibrated)}
    assert "nbi_time_daq" not in {r["name"] for r in vomas.available_plots(ODS())}
    model = vomas.extract_nbi_time_daq(
        calibrated, channel="plasma_electrode_voltage", yunit="kV", **options
    )
    fig, ax = plt.subplots()
    assert nbi_time_daq(model, ax=ax) == (fig, ax)
    assert "kV" in ax.get_ylabel()
    assert ax.lines[0].get_label() == "#24560"
    np.testing.assert_allclose(ax.lines[0].get_xdata(), [0.04, 0.08])
    np.testing.assert_allclose(ax.lines[0].get_ydata(), [10.0, 12.0])
    plt.close(fig)

    fig, ax = vomas.plot_nbi_time_daq(raw, channel=138, **options)
    assert "raw" in ax.get_ylabel()
    np.testing.assert_allclose(ax.lines[0].get_ydata(), [1.0, 1.2])
    plt.close(fig)
    pressure = vomas.plot_nbi_time_daq(calibrated, channel=144, backend="plotly", **options)
    assert "Torr" in pressure.layout.yaxis.title.text
    np.testing.assert_allclose(pressure.data[0].y, 10.0 ** (1.667 * np.array([1.0, 1.2]) - 11.46))
    with pytest.raises(ValueError, match="raw and calibrated"):
        vomas.plot_nbi_time_daq([raw, calibrated], channel=138, **options)


def test_nbi_seed_plot_overlays_detector_channels_of_reference_shots(tmp_path):
    from vaft.machine_mapping.nbi import nbi_daq_channels
    from vaft.plot import nbi_time_seed

    def mapped(shot, fields):
        archive = tmp_path / "raw" / str(shot) / f"vest_{shot}_daq_raw.json.gz"
        archive.parent.mkdir(parents=True)
        with gzip.open(archive, "wt", encoding="utf-8") as handle:
            json.dump({"shot": shot, "fields": {
                str(code): {"type": "slow", "t0": 0.0, "dt": 40e-6, "data": data}
                for code, data in fields.items()
            }}, handle)
        ods = ODS()
        nbi(ods, shot, {"filedb_root": tmp_path})
        return ods

    assert nbi_daq_channels(31937) == nbi_daq_channels(31938) == (106, 107, 108)
    reference = mapped(31937, {106: [0.0, 0.3, 0.4], 107: [0.0, 0.6, 0.7], 108: [0.0, 0.5, 0.6]})
    injection = mapped(31935, {106: [0.0, 0.1, 0.2], 107: [0.0, 0.2, 0.3], 108: [0.0, 0.3, 0.4]})
    options = {"filedb_root": tmp_path, "time_range": (40e-6, 80e-6)}
    assert "nbi_time_seed" in {r["name"] for r in vomas.available_plots(reference)}
    assert "nbi_time_seed" not in {r["name"] for r in vomas.available_plots(mapped(24444, {138: [0.0, 1.0]}))}

    model = vomas.extract_nbi_time_seed(reference, **options)
    fig, ax = plt.subplots()
    assert nbi_time_seed(model, ax=ax) == (fig, ax)
    assert [line.get_label() for line in ax.lines] == ["#31937 DAQ 106", "#31937 DAQ 107", "#31937 DAQ 108"]
    assert "raw" in ax.get_ylabel()
    np.testing.assert_allclose(ax.lines[1].get_xdata(), [0.04, 0.08])
    np.testing.assert_allclose(ax.lines[1].get_ydata(), [0.6, 0.7])
    plt.close(fig)

    fig, ax = vomas.plot_nbi_time_seed([reference, injection], channel=107, **options)
    assert [line.get_label() for line in ax.lines] == ["#31937 DAQ 107", "#31935 DAQ 107"]
    np.testing.assert_allclose(ax.lines[1].get_ydata(), [0.2, 0.3])
    plt.close(fig)
    with pytest.raises(ValueError, match="unavailable for #31937"):
        vomas.extract_nbi_time_seed(reference, channel=105, **options)
