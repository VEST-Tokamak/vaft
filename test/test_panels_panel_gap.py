"""Neighbouring panels keep the format's panel gap (#2671).

A presentation format declares two spacings: ``outer_pad_pt`` at the canvas
edge and ``panel_gap_pt`` between panels.  The layout used to receive only
the first, and Matplotlib's ``tight_layout`` uses its ``pad`` between panels
too, so a format's 2 pt edge padding left a y label flush against the panel
beside it.  These tests measure the rendered boxes.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from vaft.plot import render_panels
from vaft.plot.models import (
    Field2D,
    GeometryLayer,
    GeometryLayers,
    LineSeries,
    Panels,
    Profile1D,
    ReferenceLine,
    Series,
)
from vaft.plot.presentation import FORMATS

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def _profile(y_label, offset, title=""):
    x = np.linspace(-9.0, 6.0, 12)
    return Profile1D(
        (Series(x, offset + 0.01 * x, label="a"), Series(x, offset * 1.02 + 0.01 * x, label="b")),
        coordinate_label="dR_sep [mm]", y_label=y_label, title=title, x_limits=(-10.0, 6.6),
        reference_lines=(ReferenceLine(-6.3, x_end=-2.2), ReferenceLine(0.0)),
    )


def _scan_figure_model():
    """The TokaMaker dR_sep scan layout: an equal-aspect R-Z column and a 3 x 2 block."""
    theta = np.linspace(0.0, 2.0 * np.pi, 120)
    layers = [GeometryLayer([0.2, 2.0, 2.0, 0.2, 0.2], [-2.1, -2.1, 2.1, 2.1, -2.1], kind="polygon", label="limiter")]
    layers += [GeometryLayer(0.9 + 0.6 * np.cos(theta), (1.6 + 0.01 * d) * np.sin(theta), kind="polyline")
               for d in (-8.0, 0.0, 6.0)]
    rz = GeometryLayers(tuple(layers), x_label="R [m]", y_label="Z [m]", title="LCFS")
    panels = [_profile("q95", 5.0), _profile("kappa", 2.3, title="psi_N = 0.995"), _profile("delta", 0.5),
              _profile("beta_N", 4.0), _profile("Ip [kA]", 750.0), _profile("l_i", 1.0)]
    return Panels(
        (rz, *panels), nrows=3, ncols=3, share_x=False, panel_labels=True,
        spans=((0, 0, 3, 1),) + tuple((k // 2, 1 + k % 2, 1, 1) for k in range(6)),
        suptitle="a dR_sep scan: grey = experiment, dotted = reference, vertical line = double null",
    )


def _neighbour_gaps(figure):
    """For each pair of side-by-side panels, the space between the left panel's
    frame and everything the right panel draws on its left (inches)."""
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    dpi = figure.dpi
    drawn = [axis for axis in figure.axes if axis.get_visible() and axis.get_position().width >= 0.05]
    gaps = []
    for right in drawn:
        tight = right.get_tightbbox(renderer)
        frame_r = right.get_window_extent(renderer)
        for left in drawn:
            frame_l = left.get_window_extent(renderer)
            beside = frame_l.x1 <= frame_r.x0 and min(frame_l.y1, frame_r.y1) > max(frame_l.y0, frame_r.y0)
            if left is right or not beside:
                continue
            # The nearest panel to the left on this row is the one that matters.
            if any(other is not left and other is not right
                   and frame_l.x1 <= other.get_window_extent(renderer).x0 < frame_r.x0
                   for other in drawn):
                continue
            gaps.append((right.get_ylabel(), (tight.x0 - frame_l.x1) / dpi))
    return gaps


@pytest.mark.parametrize("name", ["double_column", "single_column", "screen"])
def test_unequal_spans_keep_the_panel_gap(name):
    figure, _ = render_panels(_scan_figure_model(), format=name)
    gap_in = FORMATS[name].panel_gap_pt / 72.0
    gaps = _neighbour_gaps(figure)
    # every panel of the right-hand column has a neighbour on its left
    assert {"kappa", "beta_N", "l_i"} <= {label for label, _ in gaps}
    for label, gap in gaps:
        # The binding boundary gets the gap exactly; a small tolerance for
        # tight_layout's own rounding.
        assert gap >= 0.9 * gap_in, f"{label!r} is {gap:.3f} in from its neighbour; the format asks {gap_in:.3f} in"


def test_a_colorbar_span_keeps_its_spacing():
    """A map's colorbar has a cell of its own; the profile beside it keeps the gap (unchanged behaviour)."""
    grid = np.linspace(0.1, 1.0, 8)
    field = Field2D(r=grid, z=grid, values=np.outer(grid, grid), colorbar=True, value_label="psi [Wb]")
    model = Panels(
        (field, _profile("q95", 5.0), _profile("kappa", 2.3)), nrows=2, ncols=2, share_x=False,
        spans=((0, 0, 2, 1), (0, 1, 1, 1), (1, 1, 1, 1)),
    )
    figure, _ = render_panels(model, format="double_column")
    gap_in = FORMATS["double_column"].panel_gap_pt / 72.0
    figure.canvas.draw()
    # The colorbar is the narrow strip in its own cell beside the map.
    colorbars = [axis for axis in figure.axes if axis.get_visible() and axis.get_position().width < 0.05]
    assert len(colorbars) == 1
    renderer = figure.canvas.get_renderer()
    profiles = [axis for axis in figure.axes if axis.get_ylabel() in ("q95", "kappa")]
    assert len(profiles) == 2
    for profile in profiles:
        tight = profile.get_tightbbox(renderer)
        for colorbar in colorbars:
            reach = colorbar.get_tightbbox(renderer)
            assert tight.x0 - reach.x1 >= 0.9 * gap_in * figure.dpi


def test_a_uniform_grid_keeps_the_panel_gap():
    series = (Series(np.linspace(0.0, 1.0, 5), np.linspace(1000.0, 2000.0, 5), label="x"),)
    model = Panels(tuple(LineSeries(series=series, y_label=f"long label {k}") for k in range(4)),
                   nrows=2, ncols=2, share_x=False)
    figure, _ = render_panels(model, format="double_column")
    gap_in = FORMATS["double_column"].panel_gap_pt / 72.0
    gaps = _neighbour_gaps(figure)
    assert len(gaps) == 2 and all(gap >= 0.9 * gap_in for _, gap in gaps)


def test_supplied_axes_keep_the_callers_layout():
    _, axes = plt.subplots(1, 3, figsize=(6.0, 2.0))
    before = [tuple(axis.get_position().bounds) for axis in axes]
    model = Panels(tuple(_profile(f"y{k}", 1.0) for k in range(3)), nrows=1, ncols=3, share_x=False)
    render_panels(model, ax=axes, theme="technical")
    assert [tuple(axis.get_position().bounds) for axis in axes] == before


@pytest.mark.parametrize("name", ["legacy", "double_column"])
def test_only_a_format_sets_the_panel_gap(name, monkeypatch):
    """The legacy path keeps Matplotlib's own spacing; a format passes its gap."""
    from matplotlib.figure import Figure

    calls = []
    original = Figure.tight_layout

    def recording(self, **kwargs):
        calls.append(kwargs)
        return original(self, **kwargs)

    monkeypatch.setattr(Figure, "tight_layout", recording)
    render_panels(_scan_figure_model(), format=name)
    if name == "legacy":
        assert calls and all("w_pad" not in call and "h_pad" not in call for call in calls)
    else:
        fmt = FORMATS[name]
        assert calls[-1] == {"pad": fmt.outer_pad_pt / fmt.base_font_pt,
                             "w_pad": fmt.panel_gap_pt / fmt.base_font_pt,
                             "h_pad": fmt.panel_gap_pt / fmt.base_font_pt}
