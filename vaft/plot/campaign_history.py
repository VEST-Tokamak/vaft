"""Rendering of inventory-based campaign history and scientific availability."""
from __future__ import annotations

from dataclasses import dataclass

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .parameter_history import plot_parameter_history
from .presentation import presented

__all__ = ["campaign_history", "history_availability", "campaign_activity"]


@dataclass(frozen=True)
class _CampaignView:
    frame: pd.DataFrame
    nrows: int
    ncols: int = 1
    members: tuple = ()


def _events(axis, events, x):
    """Place measured text extents in disjoint lanes, inside the event panel."""
    from matplotlib.font_manager import FontProperties
    colors = {name: plt.get_cmap('tab10')(i) for i, name in enumerate(sorted(events.category.unique()))}
    visible = []
    for _, event in events.iterrows():
        if x == 'date':
            first = pd.to_datetime(event.get('first_observed_date'), utc=True, errors='coerce')
            last = pd.to_datetime(event.get('last_observed_date'), utc=True, errors='coerce')
            if pd.isna(first):
                if pd.isna(last):
                    continue
                first = last
            first = mdates.date2num(first.to_pydatetime())
            last = mdates.date2num(last.to_pydatetime()) if pd.notna(last) else first
        else:
            first, last = event.first_shot, event.last_shot
            if pd.isna(first):
                if pd.isna(last):
                    continue
                first = last
            last = last if pd.notna(last) else first
        visible.append((float(first), float(last), event))
    if not visible:
        axis.text(.02, .5, 'No dated event observations' if x == 'date' else 'No events in selected categories', transform=axis.transAxes)
        return
    points = [(position, 0) for first, last, _ in visible for position in (first, last)]
    axis.update_datalim(points)
    axis.autoscale_view()
    axis.figure.canvas.draw()
    renderer = axis.figure.canvas.get_renderer()
    fontsize = .7 * plt.rcParams['font.size']
    font = FontProperties(size=fontsize)
    box = axis.get_window_extent(renderer)
    placed = []
    for first, last, event in visible:
        label = str(event.label)
        if len(label) > 64:
            label = label[:61] + '…'
        left, right = [(axis.transData.transform((v, 0))[0] - box.x0) / box.width for v in (first, last)]
        width = min(.98, (renderer.get_text_width_height_descent(label, font, False)[0] * 1.12 + 8) / box.width)
        label_left = max(.01, min(left, .99 - width))
        placed.append((min(left, label_left), max(right, label_left + width), first, last, event, label, label_left))
    lanes = []
    texts = []
    for start, end, first, last, event, label, text_x in sorted(placed, key=lambda v: (v[0], v[1])):
        lane = next((i for i, occupied in enumerate(lanes) if start > occupied + .01), len(lanes))
        if lane == len(lanes):
            lanes.append(end)
        else:
            lanes[lane] = end
        axis.plot([first, last], [lane, lane], marker='|', color=colors[event.category], linewidth=3)
        texts.append(axis.text(text_x, lane + .18, label, transform=axis.get_yaxis_transform(), fontsize=fontsize,
                               color=colors[event.category], va='bottom'))
    # Handed to campaign_history, which fits them once the figure is laid out.
    axis._vaft_event_texts = texts
    axis.set_ylim(-.5, len(lanes) + .2)
    axis.set_yticks([])
    axis.set_ylabel('Events' + ('\nobserved at shots' if x == 'date' else ''))
    from matplotlib.lines import Line2D
    # Only categories with a plotted observation; colors stay those of all selected categories.
    plotted = {event.category for _, _, event in visible}
    shown = [name for name in colors if name in plotted]
    axis.legend([Line2D([], [], color=colors[name], linewidth=3) for name in shown], shown,
                fontsize=6, ncol=min(3, len(shown)), loc='lower left', bbox_to_anchor=(0, 1.005),
                borderaxespad=.25, handlelength=1.2, handletextpad=.4, columnspacing=.8)
    axis.vaft_events = events.copy()


def _fits(axis, texts, renderer, pad=0.):
    """Whether the rendered labels lie inside ``axis`` and neither touch nor overlap.

    Extents are measured at the current resolution, grown by ``pad`` pixels
    on every side; nothing is promised for other resolutions.
    """
    frame = axis.get_window_extent(renderer)
    boxes = []
    for text in texts:
        b = text.get_window_extent(renderer).padded(pad)
        if b.x0 < frame.x0 or b.y0 < frame.y0 or b.x1 > frame.x1 or b.y1 > frame.y1:
            return False
        boxes.append(b)
    boxes.sort(key=lambda b: b.x0)
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            if b.x0 > a.x1:
                break
            if a.overlaps(b):
                return False
    return True


def _fit_event_labels(axis, texts, *, floor=.2, steps=12):
    """Shrink only the event labels to the largest common fitting size.

    Labels whose exact extents already fit are left untouched; otherwise a
    bounded bisection over one common scale (never above the original size)
    is measured with the renderer on the laid-out figure, keeping a 0.15pt
    margin on every side. On undersized canvases the floor scale is a best
    effort and may still not fit.
    """
    texts = [t for t in texts if t.axes is axis and t.get_visible()]
    if not texts:
        return
    from .presentation import _renderer_of
    renderer = _renderer_of(axis.figure)
    if renderer is None or _fits(axis, texts, renderer):
        return
    sizes = [t.get_fontsize() for t in texts]
    pad = .15 * axis.figure.dpi / 72

    def scaled(scale):
        for text, size in zip(texts, sizes):
            text.set_fontsize(size * scale)
        return _fits(axis, texts, renderer, pad)

    lo, hi = floor, 1.
    for _ in range(steps):
        mid = (lo + hi) / 2
        if scaled(mid):
            lo = mid
        else:
            hi = mid
    scaled(lo)


def campaign_history(df, *, y, x='shot', secondary_x=None, category='shot_class',
                     include=None, highlight=None, coverage=None, events=None,
                     event_categories=None, records=None, connect=False, ax=None,
                     figsize=None, format=None, theme=None, show=False):
    """Stacked inventory history, categories, qualified records and YAML events.

    ``include`` greys other categories without changing the population.
    ``records`` maps quantities to explicitly qualified record tables. Event
    dates identify observed boundary shots, not physical interventions.
    ``format`` and ``theme`` use the shared presentation contract; caller axes
    remain authoritative. Markers are the default; lines require ``connect``.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError('df must be a pandas DataFrame')
    count = 1 if isinstance(y, str) else len(y)
    model = _CampaignView(df, count + (coverage is not None) + (events is not None))
    # Shown here, after the event labels are fitted to the final layout.
    figure, axes = _render_campaign_history(model, y=y, x=x, secondary_x=secondary_x, category=category,
                                            include=include, highlight=highlight, coverage=coverage, events=events,
                                            event_categories=event_categories, records=records, connect=connect,
                                            ax=ax, figsize=figsize, format=format, theme=theme, show=False)
    if events is not None:
        _fit_event_labels(axes[-1], axes[-1].__dict__.pop('_vaft_event_texts', ()))
    if show:
        plt.show()
    return figure, axes


@presented(default_figsize=(11, 9))
def _render_campaign_history(df, *, y, x='shot', secondary_x=None, category='shot_class',
                     include=None, highlight=None, coverage=None, events=None,
                     event_categories=None, records=None, connect=False, ax=None,
                     figsize=None, format=None, theme=None, show=False):
    """Stacked history panels; all numbers come from caller-supplied tables.

    ``include`` greys other categories without changing the population.
    ``records`` maps quantity names to explicitly qualified record tables.
    Event dates identify observed boundary shots, not physical interventions.
    """
    df = df.frame
    if x not in ('shot', 'date'):
        raise ValueError("campaign_history x must be 'shot' or 'date'")
    columns = [y] if isinstance(y, str) else list(y)
    if not columns:
        raise ValueError('at least one quantity is required')
    missing = [c for c in columns if c not in df]
    if missing:
        raise ValueError(f'missing history quantities: {missing}')
    if 'source' in df:
        from vaft.database.history import _single_source
        _single_source(df)
    if coverage is not None and not coverage.empty:
        expected = 'date' if x == 'date' else 'shot'
        if coverage.attrs.get('by', expected) != expected:
            raise ValueError('coverage bins must use the same coordinate as the history')
    if events is not None and event_categories is not None:
        events = events.loc[events.category.isin(event_categories)]
    panels = len(columns) + (coverage is not None) + (events is not None)
    if ax is None:
        ratios = [1] * (panels - (events is not None)) + ([max(1, len(events) / 7)] if events is not None else [])
        figure, axes = plt.subplots(panels, 1, sharex=True, squeeze=False, figsize=figsize or (11, 3 * panels), gridspec_kw={'height_ratios': ratios})
        axes = axes.ravel()
    else:
        axes = np.asarray(ax, dtype=object).reshape(-1)
        if len(axes) != panels or len({a.figure for a in axes}) != 1:
            raise ValueError('ax must contain one same-figure axis per panel')
        figure = axes[0].figure
    groups = df[category].fillna('Unassessed') if category and category in df else pd.Series('All', index=df.index)
    units = df.attrs.get('units', {})
    category_colors = {name: plt.get_cmap('tab10')(i % 10) for i, name in enumerate(sorted(groups.unique(), key=str))}
    from .parameter_history import _parse_dates
    dates = _parse_dates(df.pulse_time_begin) if 'pulse_time_begin' in df else [None] * len(df)
    undated = sum(d is None for d in dates)
    has_dates = any(d is not None for d in dates)
    for i, quantity in enumerate(columns):
        axis = axes[i]
        if x == 'date' and not has_dates:
            axis.text(.02, .5, 'No usable HSDS acquisition dates', transform=axis.transAxes)
        else:
            # Secondary labels are built once from the whole observed population.
            if secondary_x and i == 0:
                plot_parameter_history(df, y=quantity, x=x, secondary_x=secondary_x,
                                       ax=axis, marker='None', linestyle='None', label='_nolegend_', alpha=0)
            for name in sorted(groups.unique(), key=str):
                subset = df.loc[groups.eq(name)]
                if x == 'date' and not any(d is not None for d in _parse_dates(subset.pulse_time_begin)):
                    continue
                plot_parameter_history(subset, y=quantity, x=x, ax=axis,
                                       linestyle='-' if connect else 'None',
                                       color='0.75' if include is not None and name not in include else category_colors[name],
                                       label=str(name))
            for label, shots in (highlight or {}).items():
                subset = df.loc[df.shot.isin(shots)]
                if subset.empty or (x == 'date' and not any(d is not None for d in _parse_dates(subset.pulse_time_begin))):
                    continue
                plot_parameter_history(subset, y=quantity, x=x, ax=axis, marker='*', linestyle='None', label=label)
            record = (records or {}).get(quantity)
            if record is not None and not record.empty and (x != 'date' or any(d is not None for d in _parse_dates(record.pulse_time_begin))):
                plot_parameter_history(record, y=quantity, x=x, ax=axis, marker='s', linestyle='None', label='Qualified available-population records')
        finite = np.isfinite(pd.to_numeric(df[quantity], errors='coerce').to_numpy(dtype=float, na_value=np.nan))
        if x == 'date':
            finite &= np.array([d is not None for d in dates], dtype=bool)
        if (x != 'date' or has_dates) and not finite.any():
            axis.text(.5, .5, 'No finite values with acquisition dates' if x == 'date' else 'No finite values',
                      transform=axis.transAxes, ha='center', va='center', color='0.4')
        labels = {'max_ip_kA': 'Peak plasma\ncurrent', 'pulse_duration_s': 'Plasma\nduration',
                  'mean_b_t_T': 'Mean toroidal\nfield', 'pulse_duty_cycle': 'Pulse duty\ncycle'}
        label = labels.get(quantity, quantity)
        axis.set_ylabel(f'{label} [{units[quantity]}]' if quantity in units else label)
        axis.set_xlabel('')
        handles, labels = axis.get_legend_handles_labels()
        if handles and i == 0:
            axis.legend(handles, labels, fontsize=7, ncol=2, loc='best')
    next_panel = len(columns)
    if coverage is not None:
        axis = axes[next_panel]
        for col in coverage.columns:
            if col.endswith('_fraction') and not col.endswith('_valid_fraction'):
                axis.plot(coverage.bin_start, coverage[col], marker='o', label=col[:-9])
        axis.set_ylim(0, 1.05)
        axis.set_ylabel('Presence / inventory')
        if len(axis.lines):
            axis.legend(fontsize=8)
        axis.vaft_coverage = coverage.copy()
        next_panel += 1
    if events is not None:
        _events(axes[next_panel], events, x)
    if x == 'date' and has_dates:
        locator = mdates.AutoDateLocator()
        axes[-1].xaxis.set_major_locator(locator)
        axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    axes[-1].set_xlabel(('HSDS acquisition date (UTC)' if df.attrs.get('naive_datetime_timezone') else 'HSDS acquisition date') if x == 'date' else 'Shot')
    record_undated = {name: sum(d is None for d in _parse_dates(table.pulse_time_begin)) for name, table in (records or {}).items()}
    figure.vaft_history = dict(records_undated=record_undated, rows=len(df), undated=undated, omitted_undated=undated if x == 'date' else 0,
                               categories=groups.value_counts().to_dict())
    if undated and x == 'date':
        figure.suptitle(f'{undated} undated inventoried shots omitted from date coordinates', fontsize=9)
    if show:
        plt.show()
    return figure, axes


@presented(default_figsize=(11, 4))
def history_availability(df, *, flags, ax=None, figsize=None, format=None, theme=None, show=False):
    """Shot × IDS/quantity view: true, false and unknown stay distinct."""
    if 'source' in df:
        from vaft.database.history import _single_source
        _single_source(df)
    if ax is None:
        figure, ax = plt.subplots(figsize=figsize or (11, 4))
    else:
        figure = ax.figure
    for index, flag in enumerate(flags):
        values = df[flag].astype('boolean')
        for mask, color, label in ((values.fillna(False), '#26885c', 'Present/valid'),
                                    (~values.fillna(True), '#c8c8c8', 'Absent/invalid'),
                                    (values.isna(), '#e5a33b', 'Unknown')):
            ax.scatter(df.loc[mask, 'shot'], np.full(int(mask.sum()), index), color=color, marker='s', s=10,
                       label=label if index == 0 else None)
    ax.set_yticks(range(len(flags)), flags)
    ax.set_xlabel('Inventoried HSDS shot')
    ax.legend(fontsize=8)
    ax.vaft_coverage = df[['shot', *flags]].copy()
    if show:
        plt.show()
    return figure, ax


@presented(default_figsize=(11, 3))
def campaign_activity(calendar, *, ax=None, figsize=None, format=None, theme=None, show=False):
    """Render an acquisition-calendar table, retaining its undated count."""
    if ax is None:
        figure, ax = plt.subplots(figsize=figsize or (11, 3))
    else:
        figure = ax.figure
    if len(calendar):
        dates = pd.to_datetime(calendar.bin_start)
        widths = (pd.to_datetime(calendar.bin_end) - dates).dt.total_seconds() / 86400
        ax.bar(dates, calendar.rows, width=widths, align='edge')
        locator = mdates.AutoDateLocator()
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.set_ylabel('Inventoried HSDS shots')
    ax.set_title(f"Acquisition activity; undated: {calendar.attrs.get('undated', 0)}")
    ax.vaft_history = calendar.copy()
    if show:
        plt.show()
    return figure, ax
