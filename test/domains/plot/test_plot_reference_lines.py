"""Reference markers on line and profile plots, in both orientations (#2670).

A :class:`~vaft.plot.models.ReferenceLine` is vertical (``axis="x"``, the
original #1575 marker) or horizontal (``axis="y"``); with ``x_end`` it is a
shaded band.  ``LineSeries`` carries them as ``Profile1D`` already did, and
one drawing helper per backend serves both models.
"""

from __future__ import annotations

import json
from dataclasses import replace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from vaft.plot.backend.recipes import RECIPES, _lay_out, build_model
from vaft.plot.models import LineSeries, Profile1D, ReferenceLine, Series
from vaft.plot.renderers.lines import render_line_series
from vaft.plot.renderers.profiles import render_profile_1d

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def _series(**kwargs):
    return (Series(np.array([0.0, 1.0, 2.0]), np.array([1.0, 2.0, 4.0]), label="trace", **kwargs),)


def _rule(axes, orientation):
    """The single reference rule drawn into ``axes``: data coordinate and extent."""
    rules = [line for line in axes.lines if line.get_label() == "rule"]
    assert len(rules) == 1
    xdata, ydata = rules[0].get_xdata(), rules[0].get_ydata()
    return (ydata[0], ydata[1], xdata) if orientation == "y" else (xdata[0], xdata[1], ydata)


def _band(axes):
    """The single band patch and its extent: (x0, x1) in axes fraction, (y0, y1) in data."""
    bands = [patch for patch in axes.patches if patch.get_label() == "band"]
    assert len(bands) == 1
    axes.figure.canvas.draw()
    box = bands[0].get_window_extent()
    (ax0, _), (ax1, _) = axes.transAxes.inverted().transform([[box.x0, box.y0], [box.x1, box.y1]])
    (_, dy0), (_, dy1) = axes.transData.inverted().transform([[box.x0, box.y0], [box.x1, box.y1]])
    return bands[0], (ax0, ax1), (dy0, dy1)


@pytest.mark.parametrize("render, model_type", [
    (render_line_series, LineSeries), (render_profile_1d, Profile1D),
])
def test_both_orientations_and_bands_draw_on_both_models(render, model_type):
    markers = (
        ReferenceLine(1.5, label="rule", axis="y"),
        ReferenceLine(2.0, label="band", x_end=3.0, axis="y"),
        ReferenceLine(0.5, label="vertical"),
    )
    _, axes = render(model_type(series=_series(), reference_lines=markers))

    low, high, span = _rule(axes, "y")
    assert low == high == 1.5 and tuple(span) == (0, 1)          # full width, in axes fraction
    _, across, between = _band(axes)
    # a horizontal band spans the axes' width between the two data values
    assert between == pytest.approx((2.0, 3.0), abs=1e-6) and across == pytest.approx((0.0, 1.0), abs=1e-6)
    vertical = [line for line in axes.lines if line.get_label() == "vertical"]
    assert len(vertical) == 1 and tuple(vertical[0].get_xdata()) == (0.5, 0.5)
    legend = [text.get_text() for text in axes.get_legend().get_texts()]
    assert {"rule", "band", "vertical"} <= set(legend)


@pytest.mark.parametrize("layout, sizes", [("subplots", [1, 1, 1, 1]), ("grouped", [2, 2])])
def test_split_layout_preserves_both_markers_in_every_panel(layout, sizes):
    probes = [
        {"position": {"r": r, "z": 0.0}, "field": {"data": [0.0, 1.0]}}
        for r in (0.2, 0.21, 0.8, 0.81)
    ]
    entries = [("shot", {"magnetics": {"time": [0.0, 1.0], "b_field_pol_probe": probes}})]
    name = "b_field_probe_time_field"
    markers = (ReferenceLine(0.5, label="vertical"), ReferenceLine(0.75, label="rule", axis="y"))
    model = replace(build_model(name, entries), reference_lines=markers)
    panels = _lay_out(model, layout, entries=entries, recipe=RECIPES[name], options={}, suptitle="")
    assert [len(panel.series) for panel in panels.models] == sizes
    for panel in panels.models:
        assert panel.reference_lines == markers


@pytest.fixture
def current_in_ka():
    ods = {"magnetics": {"ip": [{"time": [0.0, 1.0, 2.0], "data": [1000.0, 2000.0, 3000.0]}]}}
    model = build_model("plasma_current_time", [("shot", ods)], yunit="kA")
    assert model.y_unit == "kA"
    assert model.series[0].y[1] == pytest.approx(2.0)
    return replace(model, reference_lines=(ReferenceLine(2.0, label="rule", axis="y"),))


def test_matplotlib_reference_matches_scaled_current(current_in_ka):
    _, axes = render_line_series(current_in_ka)
    (trace,) = [line for line in axes.lines if line.get_label() != "rule"]
    low, high, _ = _rule(axes, "y")
    assert (trace.get_ydata()[1], low, high) == pytest.approx((2.0, 2.0, 2.0))


def test_plotly_reference_matches_scaled_current(current_in_ka):
    pytest.importorskip("plotly")
    from vaft.plot.plotly.lines import render_line_series as plotly_lines

    figure = plotly_lines(current_in_ka)
    (rule,) = figure.layout.shapes
    assert (figure.data[0].y[1], rule.y0, rule.y1) == pytest.approx((2.0, 2.0, 2.0))


def test_horizontal_reference_is_on_the_primary_axis_in_model_units():
    model = LineSeries(
        series=(_series()[0], Series(np.array([0.0, 2.0]), np.array([100.0, 300.0]), label="twin", secondary=True)),
        y_label="I_p", y_unit="kA", reference_lines=(ReferenceLine(3.0, label="rule", axis="y"),),
    )
    figure, axes = render_line_series(model)
    low, _high, _ = _rule(axes, "y")
    assert low == 3.0
    assert axes.get_ylim()[0] <= 3.0 <= axes.get_ylim()[1]
    twin = [other for other in figure.axes if other is not axes]
    assert twin and not any(line.get_label() == "rule" for line in twin[0].lines)
    assert axes.get_ylabel() == "I_p [kA]"


def test_supplied_axes_stay_authoritative():
    figure, supplied = plt.subplots()
    returned_figure, returned = render_line_series(
        LineSeries(series=_series(), reference_lines=(ReferenceLine(1.5, label="rule", axis="y"),)), ax=supplied,
    )
    assert returned is supplied and returned_figure is figure
    assert len(plt.get_fignums()) == 1


def test_log_y_axis_draws_a_positive_reference_and_refuses_a_non_positive_one():
    _, axes = render_line_series(LineSeries(
        series=_series(), log_y=True, reference_lines=(ReferenceLine(2.0, label="rule", axis="y"),),
    ))
    assert axes.get_yscale() == "log" and _rule(axes, "y")[0] == 2.0
    for marker in (ReferenceLine(0.0, axis="y"), ReferenceLine(-1.0, x_end=1.0, axis="y")):
        with pytest.raises(ValueError, match="log y axis"):
            LineSeries(series=_series(), log_y=True, reference_lines=(marker,))
    # a vertical marker at zero says nothing about the y scale
    LineSeries(series=_series(), log_y=True, reference_lines=(ReferenceLine(0.0),))


def test_uncertainty_band_and_reference_band_stay_distinct():
    model = LineSeries(
        series=_series(yerr=np.array([0.1, 0.2, 0.3])),
        reference_lines=(ReferenceLine(2.0, label="band", x_end=3.0, axis="y"),),
    )
    _, axes = render_line_series(model, uncertainty="band")
    band, _, _ = _band(axes)
    assert band.get_zorder() < min(line.get_zorder() for line in axes.lines)  # beneath the traces
    # the measured uncertainty is its own band (a fill_between collection), not the reference patch
    assert len(axes.collections) == 1 and axes.collections[0] is not band


def test_vertical_output_is_unchanged():
    # The pre-#2670 Profile1D drew exactly this: a dotted emphasis:medium axvline.
    _, axes = render_profile_1d(Profile1D(series=_series(), reference_lines=(ReferenceLine(0.5, label="rule"),)))
    low, high, span = _rule(axes, "x")
    assert low == high == 0.5 and tuple(span) == (0, 1)
    rule = next(line for line in axes.lines if line.get_label() == "rule")
    assert rule.get_linestyle() == ":" and rule.get_linewidth() == 1.0


def test_model_validation():
    with pytest.raises(ValueError, match="axis must be"):
        ReferenceLine(1.0, axis="z")
    for bad in ({"x": np.nan}, {"x": 1.0, "x_end": np.inf}):
        with pytest.raises(ValueError, match="finite"):
            ReferenceLine(axis="y", **bad)
    ReferenceLine(np.nan)  # a vertical marker keeps the tolerance it always had
    with pytest.raises(TypeError, match="LineSeries.reference_lines holds ReferenceLine"):
        LineSeries(series=_series(), reference_lines=(0.5,))
    assert LineSeries(series=_series()).reference_lines == ()


def test_xarray_export():
    vertical = Profile1D(series=_series(), reference_lines=(ReferenceLine(0.3, label="axis"),))
    assert vertical.to_xarray().attrs["reference_lines"] == '[{"x": 0.3, "label": "axis", "style": {}}]'
    lines = LineSeries(series=_series(), reference_lines=(ReferenceLine(2.0, label="band", x_end=3.0, axis="y"),))
    assert json.loads(lines.to_xarray().attrs["reference_lines"]) == [
        {"x": 2.0, "label": "band", "style": {}, "x_end": 3.0, "axis": "y"}
    ]
    assert "reference_lines" not in LineSeries(series=_series()).to_xarray().attrs


def test_plotly_draws_both_orientations():
    pytest.importorskip("plotly")
    from vaft.plot.plotly.lines import render_line_series as plotly_lines
    from vaft.plot.plotly.profiles import render_profile_1d as plotly_profile

    markers = (
        ReferenceLine(1.5, label="rule", axis="y"),
        ReferenceLine(2.0, label="band", x_end=3.0, axis="y"),
        ReferenceLine(0.5, label="vertical"),
    )
    for render, model_type in ((plotly_lines, LineSeries), (plotly_profile, Profile1D)):
        figure = render(model_type(series=_series(), reference_lines=markers))
        horizontal_rule = [s for s in figure.layout.shapes if s.type == "line" and s.y0 == s.y1 == 1.5]
        assert len(horizontal_rule) == 1 and horizontal_rule[0].xref.endswith("domain")
        rect = [s for s in figure.layout.shapes if s.type == "rect"]
        assert len(rect) == 1 and (rect[0].y0, rect[0].y1) == (2.0, 3.0) and rect[0].xref.endswith("domain")
        vertical = [s for s in figure.layout.shapes if s.type == "line" and s.x0 == s.x1 == 0.5]
        assert len(vertical) == 1 and vertical[0].yref.endswith("domain")
        assert len(figure.layout.shapes) == 3  # every marker became exactly one shape
        labels = {annotation.text for annotation in figure.layout.annotations}
        assert {"rule", "band", "vertical"} <= labels


def test_plotly_vertical_marker_is_unchanged():
    """The pre-#2670 Profile1D drew a dotted grey vline labelled at the top."""
    pytest.importorskip("plotly")
    from vaft.plot.plotly.profiles import render_profile_1d as plotly_profile

    figure = plotly_profile(Profile1D(series=_series(), reference_lines=(ReferenceLine(0.5, label="axis"),)))
    (shape,) = figure.layout.shapes
    assert (shape.x0, shape.x1, shape.line.dash, shape.line.width) == (0.5, 0.5, "dot", 1.0)
    (note,) = [a for a in figure.layout.annotations if a.text == "axis"]
    assert note.x == 0.5 and note.yanchor == "bottom"


def test_plotly_log_axis_places_labels_at_the_logarithm():
    """Plotly takes a shape's y as data but an annotation's as log10 on a log axis."""
    pytest.importorskip("plotly")
    from vaft.plot.plotly.lines import render_line_series as plotly_lines

    figure = plotly_lines(LineSeries(series=_series(), log_y=True, reference_lines=(
        ReferenceLine(50.0, label="rule", axis="y"), ReferenceLine(2.0, x_end=5.0, label="band", axis="y"),
    )))
    rule = next(s for s in figure.layout.shapes if s.type == "line")
    rect = next(s for s in figure.layout.shapes if s.type == "rect")
    assert (rule.y0, rect.y0, rect.y1) == (50.0, 2.0, 5.0)                 # shapes in data values
    notes = {a.text: a.y for a in figure.layout.annotations}
    assert notes["rule"] == pytest.approx(np.log10(50.0)) and notes["band"] == pytest.approx(np.log10(5.0))


def test_plotly_marker_survives_a_cell_of_secondary_traces():
    pytest.importorskip("plotly")
    from plotly.subplots import make_subplots

    from vaft.plot.plotly.lines import add_line_series

    figure = make_subplots(rows=1, cols=2, specs=[[{}, {"secondary_y": True}]])
    twin_only = LineSeries(series=(Series(np.array([0.0, 1.0]), np.array([1.0, 2.0]), label="t", secondary=True),),
                           reference_lines=(ReferenceLine(1.5, label="rule", axis="y"),))
    add_line_series(figure, twin_only, row=1, col=2)
    assert len(figure.layout.shapes) == 1
