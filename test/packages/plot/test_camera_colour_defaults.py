"""Default colour ranges of the FAST-camera images (#2533).

A few hot or saturated pixels must not set a frame's colour bar, a signed
fluctuation image must be centred on zero, and an explicit ``vmin=``/``vmax=``
must still win -- in a still, in a movie, and in the frame sequence model.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from omas import ODS

import vaft.omas as vomas
from vaft.omas.entries import normalize_entries
from vaft.plot.backend.recipes import build_model
from vaft.plot.color_limits import robust_limits, symmetric_limits
from vaft.plot.renderers.images import render_image_sequence

SHAPE = (128, 160)  # 7 hot pixels are 0.03 %: above p99.9, like 17 in a 1.3 M-pixel frame
N_FRAMES = 40
HOT = ((3, 5), (10, 140), (80, 80), (120, 2), (66, 66), (100, 157), (40, 40))


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def _scene(index: int) -> np.ndarray:
    """A dim plasma at 40-160 counts with a few saturated (255) pixels."""
    rows, cols = np.indices(SHAPE)
    blob = 120.0 * np.exp(-(((rows - 64) / 28.0) ** 2 + ((cols - 80 - index % 5) / 36.0) ** 2))
    flicker = 25.0 * np.sin(2 * np.pi * index / 7.0) * (cols > SHAPE[1] // 2)
    image = np.clip(40.0 + blob + flicker, 0, 254).astype(int)
    for row, col in HOT:
        image[row, col] = 255
    return image


@pytest.fixture(scope="module")
def ods():
    ods = ODS(consistency_check=False)
    ods["camera_visible.channel.0.name"] = "Fast Camera"
    ods["camera_visible.channel.0.detector.0.lines_n"] = SHAPE[0]
    ods["camera_visible.channel.0.detector.0.columns_n"] = SHAPE[1]
    ods["camera_visible.channel.0.detector.0.exposure_time"] = 2.0e-5
    for i in range(N_FRAMES):
        ods[f"camera_visible.channel.0.detector.0.frame.{i}.image_raw"] = _scene(i)
        ods[f"camera_visible.channel.0.detector.0.frame.{i}.time"] = 0.300 + i * 2.0e-5
    return ods


def _model(ods, name, **options):
    return build_model(name, normalize_entries(ods), **options)


# --- the helpers -----------------------------------------------------------


def test_a_few_saturated_pixels_do_not_set_the_robust_maximum():
    low, high = robust_limits(_scene(0))
    assert high < 255
    assert low >= 40


def test_robust_limits_fall_back_for_a_constant_or_empty_frame():
    assert robust_limits(np.full((4, 4), 7.0)) == (None, None)
    assert robust_limits(np.full((4, 4), np.nan)) == (None, None)


def test_symmetric_limits_are_symmetric_and_ignore_outliers():
    values = np.linspace(-10.0, 30.0, 10_000)
    values[:3] = 500.0
    low, high = symmetric_limits(values)
    assert low == -high
    assert 10.0 < high < 500.0


# --- the single-frame recipes ----------------------------------------------


@pytest.mark.parametrize(
    "name", ["camera_visible_image", "camera_visible_image_frame"]
)
def test_the_frame_colour_range_is_clipped_below_the_saturated_pixels(ods, name):
    model = _model(ods, name, frame_index=13)
    assert model.values.max() == 255
    assert model.vmax < 255
    assert model.vmin >= model.values.min()
    assert model.value_label == "Digital levels (clipped to p0.5-p99.9)"


def test_an_explicit_range_wins_and_drops_the_clipping_note(ods):
    model = _model(ods, "camera_visible_image_frame", frame_index=13, vmin=0, vmax=255)
    assert (model.vmin, model.vmax) == (0.0, 255.0)
    assert model.value_label == "Digital levels"


@pytest.mark.parametrize(("limits", "note"), [
    ({"vmin": 0}, "vmin=caller, vmax=p99.9"),
    ({"vmax": 255}, "vmin=p0.5, vmax=caller"),
])
def test_one_explicit_intensity_limit_labels_only_the_automatic_percentile(ods, limits, note):
    model = _model(ods, "camera_visible_image_frame", frame_index=13, **limits)
    low, high = robust_limits(model.values)
    assert (model.vmin, model.vmax) == (limits.get("vmin", low), limits.get("vmax", high))
    assert model.value_label == f"Digital levels ({note})"
    _, axes = vomas.plot_camera_visible_image(ods, frame_index=13, **limits)
    assert axes.images[0].get_clim() == (model.vmin, model.vmax)
    assert axes.images[0].colorbar.ax.get_ylabel() == model.value_label


def test_a_reversed_explicit_range_is_refused(ods):
    with pytest.raises(ValueError, match="vmin must be below vmax"):
        _model(ods, "camera_visible_image_frame", frame_index=13, vmin=200, vmax=100)


def test_the_drawn_colour_bar_uses_the_clipped_range_and_marks_it(ods):
    figure, axes = vomas.plot_camera_visible_image(ods, frame_index=13)
    low, high = axes.images[0].get_clim()
    assert high < 255
    colorbar = axes.images[0].colorbar
    assert colorbar.extend in ("max", "both")


def test_explicit_limits_reach_the_drawn_image(ods):
    figure, axes = vomas.plot_camera_visible_image(ods, frame_index=13, vmin=10, vmax=50)
    assert axes.images[0].get_clim() == (10.0, 50.0)


def test_vmin_is_refused_by_a_plot_that_does_not_declare_it(ods):
    with pytest.raises(ValueError, match="does not take an option named 'vmin'"):
        vomas.plot_camera_visible_image_mhd_power(ods, frame_index=13, vmin=0)


# --- the fluctuation image -------------------------------------------------


def test_fluctuation_limits_are_symmetric_about_zero(ods):
    model = _model(ods, "camera_visible_image_fluctuation", frame_index=13)
    assert model.vmin == -model.vmax
    assert model.vmax > 0
    assert model.cmap == "RdBu_r"
    assert model.value_label == "Digital levels, background removed (clipped to ±p99.9 of |value|)"
    explicit = _model(ods, "camera_visible_image_fluctuation", frame_index=13, vmin=-10, vmax=20)
    assert explicit.value_label == "Digital levels, background removed"


@pytest.mark.parametrize(("limits", "note"), [
    ({"vmin": 0}, "vmin=caller, vmax=+p99.9 of |value|"),
    ({"vmax": 0}, "vmin=-p99.9 of |value|, vmax=caller"),
])
def test_one_explicit_fluctuation_limit_labels_the_signed_automatic_side(ods, limits, note):
    model = _model(ods, "camera_visible_image_fluctuation", frame_index=13, **limits)
    low, high = symmetric_limits(model.values)
    expected = (limits.get("vmin", low), limits.get("vmax", high))
    assert (model.vmin, model.vmax) == expected
    assert model.value_label == f"Digital levels, background removed\n({note})"
    _, axes = vomas.plot_camera_visible_image_fluctuation(ods, frame_index=13, **limits)
    assert axes.images[0].get_clim() == expected
    assert axes.images[0].colorbar.ax.get_ylabel() == model.value_label


def test_the_drawn_fluctuation_is_centred_and_its_title_wraps(ods):
    figure, axes = vomas.plot_camera_visible_image_fluctuation(ods, frame_index=13)
    low, high = axes.images[0].get_clim()
    assert low == -high
    assert "\n" in axes.get_title()


def test_explicit_cmap_and_title_still_override_the_fluctuation_defaults(ods):
    figure, axes = vomas.plot_camera_visible_image_fluctuation(
        ods, frame_index=13, cmap="viridis", title="custom"
    )
    assert axes.images[0].get_cmap().name == "viridis"
    assert axes.get_title() == "custom"


# --- the sequences -----------------------------------------------------------


def test_the_frame_sequence_model_scale_ignores_saturated_pixels(ods):
    model = _model(ods, "camera_visible_animation_frames")
    assert model.vmax < 255
    assert model.value_label == "Digital levels (clipped to p0.5-p99.9, widest frame)"
    explicit = _model(ods, "camera_visible_animation_frames", vmin=0, vmax=255)
    assert (explicit.vmin, explicit.vmax) == (0.0, 255.0)
    assert explicit.value_label == "Digital levels"


@pytest.mark.parametrize(("limits", "note"), [
    ({"vmin": 0}, "vmin=caller, vmax=p99.9"),
    ({"vmax": 255}, "vmin=p0.5, vmax=caller"),
])
def test_one_explicit_sequence_limit_labels_the_widest_automatic_side(ods, limits, note):
    model = _model(ods, "camera_visible_animation_frames", frame_indices=[10, 5, 15], **limits)
    lows, highs = zip(*(robust_limits(frame) for frame in model.frames))
    expected = (limits.get("vmin", min(lows)), limits.get("vmax", max(highs)))
    assert (model.vmin, model.vmax) == expected
    assert model.value_label == f"Digital levels ({note}, widest frame)"
    figure, axes, _animation = render_image_sequence(model)
    figure.canvas.draw()
    assert axes.images[0].get_clim() == expected
    assert axes.images[0].colorbar.ax.get_ylabel() == model.value_label


def test_the_movie_scale_is_the_widest_of_the_frames_robust_ranges(ods):
    indices = [5, 10, 15]
    animation = vomas.plot_camera_visible_image(ods, frame_index=indices, animation=True)
    scale = animation.normalization()
    stills = [_model(ods, "camera_visible_image_frame", frame_index=i) for i in indices]
    assert scale["vmax"] == max(model.vmax for model in stills)
    assert scale["vmin"] == min(model.vmin for model in stills)
    assert scale["vmax"] < 255
    assert "frames' own ranges" in scale["source"]


def test_the_fluctuation_movie_stays_symmetric(ods):
    animation = vomas.plot_camera_visible_image_fluctuation(
        ods, frame_index=[10, 20, 30], animation=True
    )
    scale = animation.normalization()
    assert scale["vmin"] == -scale["vmax"]


def test_an_explicit_movie_range_still_wins(ods):
    animation = vomas.plot_camera_visible_image(
        ods, frame_index=[5, 10], animation=True, vmin=0, vmax=255
    )
    scale = animation.normalization()
    assert (scale["vmin"], scale["vmax"]) == (0.0, 255.0)
    assert scale["source"] == "caller"


def test_a_blank_frame_does_not_undo_the_movie_clip():
    """A constant frame (before breakdown) has no range of its own; the rest keep theirs."""
    ods = ODS(consistency_check=False)
    ods["camera_visible.channel.0.name"] = "Fast Camera"
    ods["camera_visible.channel.0.detector.0.lines_n"] = SHAPE[0]
    ods["camera_visible.channel.0.detector.0.columns_n"] = SHAPE[1]
    ods["camera_visible.channel.0.detector.0.exposure_time"] = 2.0e-5
    for i in range(4):
        image = np.zeros(SHAPE, dtype=int) if i == 0 else _scene(i)
        ods[f"camera_visible.channel.0.detector.0.frame.{i}.image_raw"] = image
        ods[f"camera_visible.channel.0.detector.0.frame.{i}.time"] = 0.300 + i * 2.0e-5
    scale = vomas.plot_camera_visible_image(ods, frame_index=[0, 1, 2, 3], animation=True).normalization()
    assert scale["vmax"] < 255
    assert scale["source"] == "widest of the frames' own ranges"
    assert scale["colorbar_extend"] == "both"


def test_one_explicit_movie_limit_that_inverts_the_range_is_refused(ods):
    animation = vomas.plot_camera_visible_image(ods, frame_index=[5, 10], animation=True, vmin=250)
    with pytest.raises(ValueError, match="leaves no range"):
        animation.normalization()


def test_the_frame_sequence_refuses_a_non_finite_limit(ods):
    with pytest.raises(ValueError, match="finite number"):
        _model(ods, "camera_visible_animation_frames", vmin=float("nan"))


def test_the_movie_colour_bar_arrows_are_fixed_over_the_frames(ods, tmp_path):
    animation = vomas.plot_camera_visible_image(ods, frame_index=[5, 10, 15], animation=True)
    extend = animation.normalization()["colorbar_extend"]
    for position in range(3):
        figure = animation._figure(position)
        (image,) = [a for a in figure.axes if a.images][0].images
        assert image.colorbar.extend == extend


def _check_movie_colour_bar(movie, expected, label):
    for position in range(len(movie)):
        figure = movie._figure(position)
        figure.set_dpi(movie.dpi)
        figure.canvas.draw()
        image = figure.axes[0].images[0]
        assert image.get_clim() == expected
        ylabel = image.colorbar.ax.yaxis.label
        assert ylabel.get_text() == label
        bounds = ylabel.get_window_extent()
        assert figure.bbox.contains(bounds.x0, bounds.y0)
        assert figure.bbox.contains(bounds.x1, bounds.y1)


@pytest.mark.parametrize(("name", "limits", "note"), [
    ("camera_visible_image", {}, "clipped to p0.5-p99.9"),
    ("camera_visible_image", {"vmin": 0}, "vmin=caller, vmax=p99.9"),
    ("camera_visible_image_frame", {"vmax": 200}, "vmin=p0.5, vmax=caller"),
    ("camera_visible_image", {"vmin": 0, "vmax": 200}, None),
    ("camera_visible_image_fluctuation", {}, "clipped to ±p99.9 of |value|"),
    ("camera_visible_image_fluctuation", {"vmin": 0}, "vmin=caller, vmax=+p99.9 of |value|"),
    ("camera_visible_image_fluctuation", {"vmax": 0}, "vmin=-p99.9 of |value|, vmax=caller"),
    ("camera_visible_image_fluctuation", {"vmin": 0, "vmax": 200}, None),
])
def test_movie_colour_bar_describes_the_shared_limits(ods, name, limits, note):
    indices = [12, 13]
    movie = getattr(vomas, f"plot_{name}")(ods, frame_index=indices, animation=True, **limits)
    stills = [_model(ods, name, frame_index=i) for i in indices]
    expected = (limits.get("vmin", min(m.vmin for m in stills)),
                limits.get("vmax", max(m.vmax for m in stills)))
    label = "Digital levels"
    if name == "camera_visible_image_fluctuation":
        label += ", background removed"
    if note:
        label += f"\n({note}, widest frame)"
    _check_movie_colour_bar(movie, expected, label)


def test_blank_frame_uses_the_movie_label_only_when_a_frame_supplies_a_range(ods):
    from copy import deepcopy

    camera = deepcopy(ods)
    frames = "camera_visible.channel.0.detector.0.frame"
    camera[f"{frames}.0.image_raw"] = np.zeros(SHAPE, dtype=int)
    movie = vomas.plot_camera_visible_image(camera, frame_index=[0, 1], animation=True, vmin=-1)
    _, high = robust_limits(_scene(1))
    _check_movie_colour_bar(movie, (-1, high), "Digital levels\n(vmin=caller, vmax=p99.9, widest frame)")

    camera[f"{frames}.1.image_raw"] = np.full(SHAPE, 7, dtype=int)
    movie = vomas.plot_camera_visible_image(camera, frame_index=[0, 1], animation=True, vmin=-1)
    _check_movie_colour_bar(movie, (-1, 7), "Digital levels\n(vmin=caller, vmax=sequence max)")
