"""Scalar quantities against a scan parameter (vaft.plot.scan) and the
horizontal reference markers it needs (``ReferenceLine(axis="y")``)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from vaft.plot import plot_scan_overview, scan_overview_model
from vaft.plot.models import LineSeries, Panels, Profile1D, ReferenceLine, Series
from vaft.plot.renderers.lines import render_line_series
from vaft.plot.renderers.profiles import render_profile_1d


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


@pytest.fixture
def family():
    d = np.linspace(-10.0, 10.0, 6)
    return pd.DataFrame({
        "drsep": np.r_[d[::-1], d],  # unsorted on purpose
        "variant": ["Ip held"] * 6 + ["q95 held"] * 6,
        "q95": np.r_[(4.0 + 0.01 * d)[::-1], 4.2 + 0 * d],
        "du": np.r_[(0.4 + 0.01 * d)[::-1], 0.4 + 0.009 * d],
        "dl": np.r_[(0.4 - 0.01 * d)[::-1], 0.4 - 0.011 * d],
        "q95_err": 0.02,
        "chosen": [False] * 11 + [True],
    })


def test_one_panel_per_entry_one_trace_per_variant_sorted_by_the_scan(family):
    model = scan_overview_model(family, x="drsep", y=["q95", ("du", "dl")], by="variant",
                                x_label="dR_sep", x_unit="mm")
    assert isinstance(model, Panels) and len(model.models) == 2
    q95, delta = model.models
    assert [s.label for s in q95.series] == ["Ip held", "q95 held"]
    assert all(np.all(np.diff(s.x) > 0) for s in q95.series)
    # Overlaid columns share the variant's colour and differ in dash.
    assert [s.label for s in delta.series] == [
        "Ip held · du", "Ip held · dl", "q95 held · du", "q95 held · dl"]
    assert delta.series[0].style["color"] == delta.series[1].style["color"]
    assert delta.series[0].style["linestyle"] != delta.series[1].style["linestyle"]
    assert q95.series[0].style["color"] != q95.series[1].style["color"]
    assert q95.x_label == "dR_sep" and q95.x_unit == "mm"


def test_references_highlight_and_uncertainty(family):
    model = scan_overview_model(
        family, x="drsep", y=["q95", "du"], by="variant",
        yerr={"q95": "q95_err", "du": 0.01},
        references={"q95": {"reference": 4.1, "experiment": (4.05, 4.15)}},
        x_references=[0.0, (-5.0, -1.0)],
        highlight="chosen",
    )
    q95, du = model.models
    horizontal = [line for line in q95.reference_lines if line.axis == "y"]
    vertical = [line for line in q95.reference_lines if line.axis == "x"]
    assert [(line.x, line.x_end, line.label) for line in horizontal] == [
        (4.1, None, "reference"), (4.05, 4.15, "experiment")]
    assert [(line.x, line.x_end) for line in vertical] == [(0.0, None), (-5.0, -1.0)]
    assert all(line.axis == "x" for line in du.reference_lines)  # q95's values stay on q95
    assert np.allclose(q95.series[0].yerr, 0.02) and np.allclose(du.series[0].yerr, 0.01)
    ring = q95.series[-1]
    assert ring.label == "highlighted" and ring.x.tolist() == [10.0]


def test_highlight_by_scan_value_matches_the_nearest_row(family):
    model = scan_overview_model(family, x="drsep", y="q95", highlight=[9.9])
    assert model.models[0].series[-1].x.tolist() == [10.0]


def test_a_mapping_of_columns_is_accepted_and_nan_rows_are_dropped():
    model = scan_overview_model({"s": [0, 1, 2, 3], "q": [1.0, np.nan, 3.0, 4.0]}, x="s", y="q")
    assert model.models[0].series[0].x.tolist() == [0.0, 2.0, 3.0]


@pytest.mark.parametrize("kwargs, message", [
    ({"y": "missing"}, "missing columns"),
    ({"y": "q95", "references": {"du": 0.4}}, "not plotted"),
    ({"y": []}, "at least one column"),
    ({"y": "q95", "x_references": "zero"}, "cannot read a reference"),
])
def test_bad_requests_are_refused(family, kwargs, message):
    with pytest.raises((ValueError, TypeError), match=message):
        scan_overview_model(family, x="drsep", **kwargs)


def test_plot_returns_the_grid_and_draws_the_references(family):
    figure, axes = plot_scan_overview(
        family, x="drsep", y=["q95", ("du", "dl")], by="variant",
        references={"q95": 4.1}, x_references=[0.0, (-5.0, -1.0)], panel_labels=True,
    )
    assert axes.shape == (2, 1) and figure is axes[0, 0].figure
    top = axes[0, 0]
    # one vertical band, the vertical rule at 0 and the horizontal rule at 4.1
    assert len(top.patches) >= 1
    rules = [line for line in top.lines if len(set(line.get_xdata())) == 1 or len(set(line.get_ydata())) == 1]
    assert any(np.allclose(line.get_ydata(), 4.1) for line in rules)
    assert any(np.allclose(line.get_xdata(), 0.0) for line in rules)


def test_plot_into_supplied_axes_creates_no_figure(family):
    figure, supplied = plt.subplots(2, 1)
    before = plt.get_fignums()
    returned, _ = plot_scan_overview(family, x="drsep", y=["q95", "du"], ax=supplied)
    assert returned is figure and plt.get_fignums() == before


def test_horizontal_reference_line_on_profiles_and_lines():
    band = ReferenceLine(1.0, x_end=2.0, axis="y", label="range")
    rule = ReferenceLine(0.5, axis="y")
    series = (Series(x=[0.0, 1.0], y=[0.0, 3.0]),)
    _, profile_axes = render_profile_1d(Profile1D(series=series, reference_lines=(band, rule)))
    _, line_axes = render_line_series(LineSeries(series=series, reference_lines=(band, rule)))
    for axes in (profile_axes, line_axes):
        # a horizontal band: y from 1 to 2 in data, the full width in axes units
        patch = axes.patches[0]
        assert (patch.get_y(), patch.get_height()) == (1.0, 1.0)
        assert (patch.get_x(), patch.get_width()) == (0.0, 1.0)
        assert any(np.allclose(line.get_ydata(), 0.5) for line in axes.lines)
    assert LineSeries(series=series, reference_lines=(band,)).to_xarray().attrs["reference_lines"]
    with pytest.raises(ValueError, match="axis"):
        ReferenceLine(0.0, axis="z")
    with pytest.raises(TypeError, match="ReferenceLine entries"):
        LineSeries(series=series, reference_lines=(0.5,))


def test_vertical_reference_lines_export_as_before():
    model = Profile1D(series=(Series(x=[0.0, 1.0], y=[0.0, 1.0]),),
                      reference_lines=(ReferenceLine(0.3, label="axis"),))
    assert model.to_xarray().attrs["reference_lines"] == '[{"x": 0.3, "label": "axis", "style": {}}]'


def test_review_edge_cases(family):
    # a flag column with missing values marks only the flagged row
    flags = family.assign(chosen=[np.nan] * 11 + [1.0])
    ring = scan_overview_model(flags, x="drsep", y="q95", highlight="chosen").models[0].series[-1]
    assert ring.x.tolist() == [10.0]
    # a scan value rings the nearest row of every variant
    model = scan_overview_model(family, x="drsep", y="q95", by="variant", highlight=[10.0])
    assert model.models[0].series[-1].x.tolist() == [10.0, 10.0]
    # one missing uncertainty leaves a gap, not a trace without a band
    gappy = family.assign(q95_err=[0.02] * 11 + [np.nan])
    spread = scan_overview_model(gappy, x="drsep", y="q95", by="variant",
                                 yerr={"q95": "q95_err"}).models[0].series[1].yerr
    assert spread is not None and np.isnan(spread).sum() == 1
    # a row without a variant is refused, not dropped
    with pytest.raises(ValueError, match="missing values"):
        scan_overview_model(family.assign(variant=[None] + ["A"] * 11), x="drsep", y="q95", by="variant")
    # uncertainty on an unplotted column (the scan axis) is refused with a pointer
    with pytest.raises(ValueError, match="x_references"):
        scan_overview_model(family, x="drsep", y="q95", yerr={"drsep": 0.7})
    # a panel with nothing to draw is refused rather than shrinking the grid
    with pytest.raises(ValueError, match="no finite value"):
        scan_overview_model(family.assign(empty=np.nan), x="drsep", y=["q95", "empty"])


@pytest.mark.parametrize("spec, expected", [
    ({}, []),
    ({"x": (4.05, 4.15)}, [(4.05, 4.15, "x")]),          # a label that is a keyword name
    ({"x": 5.0, "label": "reference"}, [(5.0, None, "reference")]),
    (np.array([0.0, 1.0, 2.0]), [(0.0, None, ""), (1.0, None, ""), (2.0, None, "")]),
    ((0.0, 1.0), [(0.0, 1.0, "")]),
    ((ReferenceLine(1.0), ReferenceLine(2.0)), [(1.0, None, ""), (2.0, None, "")]),
])
def test_reference_spellings(spec, expected):
    from vaft.plot.scan import _references

    lines = _references(spec, axis="y", where="test")
    assert [(line.x, line.x_end, line.label) for line in lines] == expected
    assert all(line.axis == "y" for line in lines)
