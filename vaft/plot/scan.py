"""Scalar quantities against a scan parameter, one panel per quantity.

A family of equilibria or solver runs that differ in one control -- a pressure
weight, a shape parameter, the separatrix imbalance -- is read by putting
each summary quantity against that control: q95 against dR_sep, the resonant
flux of each surface against the scan parameter.  The figure is the same
every time: one panel per quantity, one trace per variant of the scan (``Ip
held`` against ``q95 held``), an optional uncertainty band, the value a
measurement gave as a horizontal line, the range an experiment covered as a
band, and the scan point that matters (double null) as a vertical line.

:func:`scan_overview_model` builds that figure as a
:class:`~vaft.plot.models.Panels` of :class:`~vaft.plot.models.LineSeries`
from a table with one row per member of the family; :func:`plot_scan_overview`
draws it through :func:`~vaft.plot.renderers.panels.render_panels`, so the
presentation formats, themes and ``figure_options`` apply.  The table is plain
data -- a :class:`pandas.DataFrame` or a mapping of equal-length columns --
because a scan's members are rarely one IMAS entry: they are g-files, solver
directories or rows of a CSV.  Nothing here computes physics; every value is
the caller's column.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from .intent import palette
from .models import LineSeries, Panels, ReferenceLine, Series

__all__ = ["plot_scan_overview", "scan_overview_model"]

#: Marker per variant, in order; the colour also changes, so a monochrome
#: theme or a greyscale print still tells the variants apart.
_VARIANT_MARKERS = ("o", "s", "^", "D", "v", "P", "X")
#: Line style per overlaid column within one panel (upper and lower
#: triangularity), so the variant keeps its colour and the column its dash.
_COLUMN_LINESTYLES = ("-", "--", "-.", ":")


def _as_table(table: Any) -> pd.DataFrame:
    if isinstance(table, pd.DataFrame):
        return table
    if isinstance(table, Mapping):
        return pd.DataFrame({key: np.asarray(value) for key, value in table.items()})
    raise TypeError(
        f"table must be a pandas DataFrame or a mapping of columns; got {type(table).__name__}"
    )


def _panel_columns(y: str | Sequence[str | Sequence[str]]) -> list[tuple[str, ...]]:
    items = [y] if isinstance(y, str) else list(y)
    if not items:
        raise ValueError("y must name at least one column")
    panels = []
    for item in items:
        columns = (item,) if isinstance(item, str) else tuple(item)
        if not columns or not all(isinstance(column, str) and column for column in columns):
            raise ValueError(f"each y entry must be a column name or a sequence of them; got {item!r}")
        panels.append(columns)
    return panels


_REFERENCE_KEYS = {"x", "x_end", "label", "style"}


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float, np.number)) and not isinstance(value, bool)


def _reference(entry: Any, *, label: str, axis: str, where: str) -> ReferenceLine:
    if isinstance(entry, ReferenceLine):
        return ReferenceLine(entry.x, label=label or entry.label, style=entry.style,
                             x_end=entry.x_end, axis=axis)
    if isinstance(entry, Mapping):
        options = {"label": label, **entry}
        return ReferenceLine(axis=axis, **options)
    if _is_number(entry):
        return ReferenceLine(float(entry), label=label, axis=axis)
    if isinstance(entry, tuple) and len(entry) == 2 and all(_is_number(v) for v in entry):
        low, high = sorted(float(v) for v in entry)
        return ReferenceLine(low, x_end=high, label=label, axis=axis)
    raise TypeError(f"{where}: cannot read a reference from {entry!r}")


def _references(spec: Any, *, axis: str, where: str) -> tuple[ReferenceLine, ...]:
    """``ReferenceLine`` markers from a short spelling.

    One entry is a :class:`ReferenceLine` (its ``axis`` is replaced), a number
    (a line), a ``(low, high)`` tuple of two numbers (a band), or a mapping of
    ``ReferenceLine`` keywords that includes a numeric ``x``.  A list, an
    array, or any other tuple holds several entries; any other mapping is
    ``{label: entry}`` and labels each.
    """
    if spec is None:
        return ()
    if isinstance(spec, Mapping):
        if not spec:
            return ()
        # Keywords of one marker only when they say where it is; otherwise
        # the keys are labels, whatever they are called.
        if set(spec) <= _REFERENCE_KEYS and _is_number(spec.get("x")):
            return (_reference(spec, label="", axis=axis, where=where),)
        return tuple(_reference(entry, label=str(label), axis=axis, where=where)
                     for label, entry in spec.items())
    if isinstance(spec, np.ndarray):
        spec = spec.tolist()
    is_band = isinstance(spec, tuple) and len(spec) == 2 and all(_is_number(v) for v in spec)
    if isinstance(spec, (list, tuple)) and not is_band:
        return tuple(_reference(entry, label="", axis=axis, where=where) for entry in spec)
    return (_reference(spec, label="", axis=axis, where=where),)


def _highlight_mask(frame: pd.DataFrame, x: str, highlight: Any, groups) -> np.ndarray:
    if highlight is None:
        return np.zeros(len(frame), dtype=bool)
    if isinstance(highlight, str):
        if highlight not in frame:
            raise ValueError(f"highlight column {highlight!r} is not in the table")
        # A missing flag is not a flag: NaN and pd.NA read as False.
        return frame[highlight].astype("boolean").fillna(False).to_numpy(dtype=bool)
    values = np.asarray(highlight)
    if values.dtype == bool:
        if values.size != len(frame):
            raise ValueError("a boolean highlight must have one entry per table row")
        return values
    # Scan values to mark: in each variant, the nearest row; never interpolated.
    positions = frame[x].to_numpy(dtype=float)
    mask = np.zeros(len(frame), dtype=bool)
    for value in np.atleast_1d(values).astype(float):
        if not np.isfinite(value):
            raise ValueError(f"highlight scan values must be finite; got {value}")
        for _, members in groups:
            candidates = np.flatnonzero(members & np.isfinite(positions))
            if candidates.size:
                mask[candidates[np.argmin(np.abs(positions[candidates] - value))]] = True
    return mask


def scan_overview_model(
    table: Any,
    *,
    x: str,
    y: str | Sequence[str | Sequence[str]],
    by: str | None = None,
    labels: Mapping[str, str] | None = None,
    units: Mapping[str, str] | None = None,
    x_label: str | None = None,
    x_unit: str = "",
    yerr: Mapping[str, str | float] | None = None,
    highlight: Any = None,
    highlight_label: str = "highlighted",
    references: Mapping[str, Any] | None = None,
    x_references: Any = None,
    titles: Mapping[str, str] | None = None,
    ncols: int = 1,
    suptitle: str = "",
    panel_labels: bool = False,
) -> Panels:
    """Panels of scalar quantities against a scan parameter.

    Parameters
    ----------
    table : pandas.DataFrame or Mapping[str, array_like]
        One row per member of the family.
    x : str
        Column holding the scan parameter.  Each trace is ordered by it.
    y : str or sequence
        One panel per entry.  An entry that is itself a sequence of columns
        overlays them in one panel, told apart by line style (upper and lower
        triangularity).
    by : str, optional
        Column naming the variant of the scan a row belongs to (``"Ip
        held"``, ``"q95 held"``).  Each variant gets its own colour and
        marker, the same in every panel, in order of first appearance.
    labels, units : Mapping[str, str], optional
        Axis label and unit per column; the column name is the default label.
    x_label, x_unit : str, optional
        Label and unit of the scan parameter.
    yerr : Mapping[str, str or float], optional
        Uncertainty per plotted column: another column's name or a constant
        half width.  Drawn as a band around a line; a missing value leaves a
        gap in the band at that point.
    highlight : str, sequence of bool, or sequence of float, optional
        Rows to mark with an open ring on the panel's first column: a boolean
        column (missing reads as False), a boolean mask, or scan values, each
        matched to the nearest row of every variant.
    highlight_label : str, optional
        Legend text for the ring.
    references : Mapping[str, ...], optional
        Horizontal references per column: a number (a line), a ``(low,
        high)`` tuple (a band), a :class:`~vaft.plot.models.ReferenceLine`, a
        list of those, or a ``{label: entry}`` mapping.  Values are in the
        column's own unit.
    x_references : optional
        Vertical references drawn in every panel, spelled the same way: the
        double-null point, the scan values the expensive runs used.
    titles : Mapping[str, str], optional
        Panel title per first column of a panel.
    ncols : int, optional
        Columns of the panel grid.
    suptitle : str, optional
        Figure title.
    panel_labels : bool, optional
        Mark the panels ``(a)``, ``(b)``, ...

    Returns
    -------
    Panels
        One :class:`~vaft.plot.models.LineSeries` per panel, sharing ``x``.
    """
    frame = _as_table(table)
    panels = _panel_columns(y)
    labels = dict(labels or {})
    units = dict(units or {})
    yerr = dict(yerr or {})
    references = dict(references or {})
    titles = dict(titles or {})
    needed = [x, *(column for columns in panels for column in columns)]
    needed += [by] if by else []
    needed += [value for value in yerr.values() if isinstance(value, str)]
    missing = [column for column in dict.fromkeys(needed) if column not in frame]
    if missing:
        raise ValueError(f"the table is missing columns: {missing}")
    plotted = {c for columns in panels for c in columns}
    for name, keyed in (("references", references), ("yerr", yerr)):
        unknown = sorted(set(keyed) - plotted)
        if unknown:
            raise ValueError(
                f"{name} name columns that are not plotted: {unknown}"
                + ("; mark the scan axis with x_references" if x in unknown else "")
            )

    if by:
        if frame[by].isna().any():
            raise ValueError(f"the variant column {by!r} has missing values; name every row's variant")
        variants = list(dict.fromkeys(frame[by].tolist()))
        groups = [(str(name), (frame[by] == name).to_numpy()) for name in variants]
    else:
        groups = [("", np.ones(len(frame), dtype=bool))]
    ring = _highlight_mask(frame, x, highlight, groups)
    x_lines = _references(x_references, axis="x", where="x_references")
    scan = frame[x].to_numpy(dtype=float)

    models = []
    for columns in panels:
        series: list[Series] = []
        for serial, (variant, members) in enumerate(groups):
            for position, column in enumerate(columns):
                values = frame[column].to_numpy(dtype=float)
                keep = members & np.isfinite(scan) & np.isfinite(values)
                if not keep.any():
                    continue
                order = np.argsort(scan[keep], kind="stable")
                error = yerr.get(column)
                spread = None
                if error is not None:
                    spread = (frame[error].to_numpy(dtype=float) if isinstance(error, str)
                              else np.full(len(frame), float(error)))[keep][order]
                    # A missing uncertainty leaves a gap in the band at that
                    # point only; a trace with none at all draws no band.
                    spread = spread if np.isfinite(spread).any() else None
                name = " · ".join(part for part in (
                    variant, labels.get(column, column) if len(columns) > 1 else "") if part)
                series.append(Series(
                    x=scan[keep][order], y=values[keep][order], yerr=spread,
                    label=name,
                    style={
                        "color": palette(serial),
                        "marker": _VARIANT_MARKERS[serial % len(_VARIANT_MARKERS)],
                        "linestyle": _COLUMN_LINESTYLES[position % len(_COLUMN_LINESTYLES)],
                        **({"markerfacecolor": "none"} if position else {}),
                    },
                ))
        # One ring trace per panel, on the panel's first column.
        first = frame[columns[0]].to_numpy(dtype=float)
        marked = ring & np.isfinite(scan) & np.isfinite(first)
        if marked.any():
            series.append(Series(
                x=scan[marked], y=first[marked], label=highlight_label,
                style={"marker": "o", "linestyle": "none", "markersize_scale": 1.9,
                       "markerfacecolor": "none", "markeredgecolor": "role:reference",
                       "color": "role:reference", "zorder": 5},
            ))
        if not series:
            raise ValueError(
                f"no finite value of {', '.join(columns)} at a finite {x}; drop the panel"
            )
        lead = columns[0]
        y_lines = tuple(line for column in columns for line in _references(
            references.get(column), axis="y", where=f"references[{column!r}]"))
        models.append(LineSeries(
            series=tuple(series),
            x_label=x_label if x_label is not None else x,
            x_unit=x_unit,
            y_label=" / ".join(labels.get(column, column) for column in columns),
            y_unit=units.get(lead, ""),
            title=titles.get(lead, ""),
            reference_lines=x_lines + y_lines,
        ))
    return Panels(
        models=tuple(models),
        ncols=max(1, int(ncols)),
        share_x=True,
        suptitle=suptitle,
        panel_labels=panel_labels,
    )


def plot_scan_overview(
    table: Any,
    *,
    x: str,
    y: str | Sequence[str | Sequence[str]],
    ax: Any = None,
    show: bool = False,
    **options: Any,
):
    """Plot scalar quantities against a scan parameter, one panel per quantity.

    Builds :func:`scan_overview_model` from ``table`` and draws it with
    :func:`~vaft.plot.renderers.panels.render_panels`.  Every keyword of
    :func:`scan_overview_model` is accepted; the remaining keywords
    (``format=``, ``theme=``, ``figure_options=``, ``figsize=``,
    ``legend=``, ...) go to the renderer.  Returns ``(Figure, ndarray[Axes])``.
    """
    from inspect import signature

    from .renderers.panels import render_panels

    model_keys = set(signature(scan_overview_model).parameters) - {"table", "x", "y"}
    model_options = {key: options.pop(key) for key in list(options) if key in model_keys}
    model = scan_overview_model(table, x=x, y=y, **model_options)
    return render_panels(model, ax=ax, show=show, **options)
