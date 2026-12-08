import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from vaft.machine_mapping.soft_x_rays import soft_x_rays_from_digitizer_csv
from vaft.plot.soft_x_rays import (
    plot_soft_x_ray_los,
    plot_soft_x_ray_pattern,
    plot_soft_x_ray_signal,
    plot_soft_x_ray_spectrogram,
)


def _tiny_sxr_ods(tmp_path):
    data_root = tmp_path / "data"
    data_root.mkdir()
    time = np.arange(512, dtype=float)
    ch0 = np.sin(2.0 * np.pi * time / 32.0)
    ch1 = np.cos(2.0 * np.pi * time / 64.0)
    np.savetxt(data_root / "digitizer_22577_12345.csv", np.vstack([ch0, ch1]), delimiter=",")
    return soft_x_rays_from_digitizer_csv(
        12345,
        22577,
        data_root=data_root,
        sample_rate=1024.0,
        time_offset=0.0,
    )


def test_soft_x_ray_plot_helpers_return_figures(tmp_path):
    ods = _tiny_sxr_ods(tmp_path)

    fig, ax = plot_soft_x_ray_los(ods, channels=[0, 1], show=False)
    assert fig is ax.figure
    assert len(ax.lines) >= 2
    plt.close(fig)

    fig, ax = plot_soft_x_ray_signal(ods, channels=[0, 1], show=False)
    assert len(ax.lines) == 2
    plt.close(fig)

    fig, ax = plot_soft_x_ray_spectrogram(ods, channel=0, nperseg=128, max_frequency=400.0, show=False)
    assert ax.collections
    plt.close(fig)

    fig, ax = plot_soft_x_ray_pattern(ods, channels=[0, 1], show=False)
    assert ax.collections
    plt.close(fig)


def test_canonical_sxr_renderers_reach_a_real_vest_sxr_ods(tmp_path):
    """The canonical SXR plots must find the data the VEST mapper actually writes.

    Regression: every soft_x_rays spec required ``channel.{i}.power.data``, which
    no VAFT mapper produces -- the mapper writes ``brightness``, as IMAS defines
    for a detector signal.  The time, spectrogram and spectrum renderers were
    therefore unreachable on any VEST SXR ODS.
    """
    from vaft.omas import plotting

    ods = _tiny_sxr_ods(tmp_path)
    supported = {row["name"] for row in plotting.available_plots(ods)}

    assert {
        "soft_x_rays_time_power",
        "soft_x_rays_spectrogram",
        "soft_x_rays_spectrum",
    } <= supported

    fig, ax = plotting.plot_soft_x_rays_time_power(ods, channels=[0, 1], show=False)
    assert len(ax.get_lines()) == 2
    plt.close(fig)

    fig, ax = plotting.plot_soft_x_rays_spectrum(ods, channel=0, nperseg=128, show=False)
    assert ax.get_xscale() == "log"
    plt.close(fig)


def test_sxr_overview_preserves_channel_colors_when_los_is_missing(tmp_path):
    from vaft.omas import plotting

    ods = _tiny_sxr_ods(tmp_path)
    del ods["soft_x_rays.channel.0.line_of_sight"]

    fig, _ = plotting.plot_soft_x_rays_overview(ods, selection=[0, 1], show=False)
    signals = {line.get_label(): line.get_color() for line in fig.axes[0].get_lines()}
    chords = {line.get_label(): line.get_color() for line in fig.axes[1].get_lines()}
    assert len(signals) == 2
    [measured_chord] = chords
    assert chords[measured_chord] == signals[measured_chord]
    assert len(set(signals.values())) == 2
    plt.close(fig)


def test_sxr_toroidal_plots_use_both_mapped_angles_and_skip_unknown_los():
    from _synthetic_inputs import make_sxr_toroidal_los
    from vaft.omas import plotting

    ods = make_sxr_toroidal_los(None)
    ods["soft_x_rays.channel.2"] = ods["soft_x_rays.channel.0"].copy()
    ods["soft_x_rays.channel.2.name"] = "Unknown toroidal angle"
    ods["soft_x_rays.channel.2.identifier"] = "test:unknown_phi"
    del ods["soft_x_rays.channel.2.line_of_sight.second_point.phi"]

    scene = plotting.extract_soft_x_rays_geometry_3d(ods)
    top = plotting.extract_soft_x_rays_geometry_topview(ods)
    assert [layer.label for layer in scene.layers] == ["φ = 0°", "φ = 240°"]
    assert [layer.label for layer in top.layers] == ["φ = 0°", "φ = 240°"]
    for index, angle in enumerate(np.deg2rad([0.0, 240.0])):
        los = ods[f"soft_x_rays.channel.{index}.line_of_sight"]
        r = np.array([los["first_point.r"], los["second_point.r"]])
        z = np.array([los["first_point.z"], los["second_point.z"]])
        np.testing.assert_allclose(scene.layers[index].x, r * np.cos(angle))
        np.testing.assert_allclose(scene.layers[index].y, r * np.sin(angle))
        np.testing.assert_allclose(scene.layers[index].z, z)
        np.testing.assert_array_equal(top.layers[index].r, scene.layers[index].x)
        np.testing.assert_array_equal(top.layers[index].z, scene.layers[index].y)

    for draw in (plotting.plot_soft_x_rays_geometry_3d, plotting.plot_soft_x_rays_geometry_topview):
        figure, axes = draw(ods, selection="22577:bottom:Be:1", show=False)
        assert len(axes.get_lines()) == 1
        assert axes.get_lines()[0].get_label() == ods["soft_x_rays.channel.1.name"]
        plt.close(figure)

    with pytest.raises(ValueError, match="no LOS with complete"):
        plotting.extract_soft_x_rays_geometry_3d(ods, selection=[2])

    del ods["soft_x_rays.channel.0.line_of_sight.first_point.phi"]
    del ods["soft_x_rays.channel.1.line_of_sight.second_point.phi"]
    available = {row["name"] for row in plotting.available_plots(ods)}
    assert "soft_x_rays_geometry_3d" not in available
    assert "soft_x_rays_geometry_topview" not in available


def test_sxr_toroidal_plot_uses_the_stored_angle_at_each_endpoint():
    from _synthetic_inputs import make_sxr_toroidal_los
    from vaft.omas import plotting

    ods = make_sxr_toroidal_los(None)
    los = "soft_x_rays.channel.0.line_of_sight"
    ods[f"{los}.first_point.r"] = 1.0
    ods[f"{los}.second_point.r"] = 1.0
    ods[f"{los}.second_point.phi"] = np.pi / 2
    model = plotting.extract_soft_x_rays_geometry_3d(ods, selection=0)
    [chord] = model.layers
    np.testing.assert_allclose(chord.x, [1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(chord.y, [0.0, 1.0], atol=1e-12)


def test_power_data_still_works_when_a_source_provides_it(tmp_path):
    # ``power`` stays a supported spelling for externally sourced ODS.
    from vaft.omas import plotting

    ods = _tiny_sxr_ods(tmp_path)
    time = np.asarray(ods["soft_x_rays.channel.0.brightness.time"]).ravel()
    values = np.asarray(ods["soft_x_rays.channel.0.brightness.data"]).ravel()
    del ods["soft_x_rays.channel.0.brightness"]
    del ods["soft_x_rays.channel.1.brightness"]
    # IMAS gives power.data the same (band, time) shape brightness has.
    ods["soft_x_rays.channel.0.power.data"] = values.reshape(1, -1)
    ods["soft_x_rays.channel.0.power.time"] = time

    fig, ax = plotting.plot_soft_x_rays_time_power(ods, channels=[0], show=False)
    assert len(ax.get_lines()) == 1
    plt.close(fig)


def test_multi_band_brightness_still_reaches_the_power_fallback(tmp_path):
    """A brightness trace with several real energy bands must not mask power.data.

    _first_array used to raise on the first candidate's band ambiguity, so the
    declared power.data fallback was unreachable.
    """
    from vaft.omas import plotting

    ods = _tiny_sxr_ods(tmp_path)
    time = np.asarray(ods["soft_x_rays.channel.0.brightness.time"]).ravel()
    values = np.asarray(ods["soft_x_rays.channel.0.brightness.data"]).ravel()
    # Three real energy bands: not reducible to one trace.
    ods["soft_x_rays.channel.0.brightness.data"] = np.tile(values, (3, 1))
    ods["soft_x_rays.channel.0.power.data"] = values.reshape(1, -1)
    ods["soft_x_rays.channel.0.power.time"] = time

    fig, ax = plotting.plot_soft_x_rays_spectrum(ods, channel=0, nperseg=128, show=False)
    assert len(ax.get_lines()) >= 1
    plt.close(fig)


def test_one_multi_band_channel_does_not_abort_a_multi_channel_figure(tmp_path):
    from vaft.omas import plotting

    ods = _tiny_sxr_ods(tmp_path)
    values = np.asarray(ods["soft_x_rays.channel.0.brightness.data"]).ravel()
    ods["soft_x_rays.channel.0.brightness.data"] = np.tile(values, (3, 1))

    fig, ax = plotting.plot_soft_x_rays_time_power(ods, channels=[0, 1], show=False)

    # Channel 0 is skipped, channel 1 still draws.
    assert len(ax.get_lines()) == 1
    plt.close(fig)


def test_multi_band_with_no_fallback_raises_the_informative_error(tmp_path):
    from vaft.omas import plotting

    ods = _tiny_sxr_ods(tmp_path)
    values = np.asarray(ods["soft_x_rays.channel.0.brightness.data"]).ravel()
    ods["soft_x_rays.channel.0.brightness.data"] = np.tile(values, (3, 1))

    with pytest.raises(ValueError, match="energy bands"):
        plotting.plot_soft_x_rays_spectrum(ods, channel=0, nperseg=128, show=False)
