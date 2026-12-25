"""Figure and axes plumbing shared by every canonical renderer.

The renderer contract every canonical renderer honours is:

* ``ax=None`` -- when omitted a figure is created, otherwise the caller's axes
  are used and no new figure appears;
* ``show=False`` -- rendering never displays implicitly;
* the return value is ``(Figure, Axes)`` or ``(Figure, ndarray[Axes])``.

:func:`resolve_axes` and :func:`finalize` implement that contract once so the
renderers themselves only describe what to draw.
"""

from __future__ import annotations

import warnings
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from .intent import active_theme, resolve_style
from matplotlib.axes import Axes
from matplotlib.figure import Figure

__all__ = [
    "apply_legend",
    "draw_reference_lines",
    "draw_series",
    "trace_labels",
    "UNCERTAINTY_MODES",
    "VALIDITY_MODES",
    "axis_label",
    "finalize",
    "resolve_axes",
    "save_figure",
]


def axis_label(label: str, unit: str = "") -> str:
    """Compose ``"Label [unit]"``, omitting the bracket when there is no unit.

    The unit is typeset through :func:`vaft.plot.display.unit_markup`, so an
    exponent reads as a superscript while the ASCII spelling stays the API.
    """
    from .display import unit_markup

    label = str(label or "")
    unit = unit_markup(unit)
    if not unit:
        return label
    if not label:
        return f"[{unit}]"
    return f"{label} [{unit}]"


#: A legend is drawn for this many entries at most; past it the legend would
#: cover the data it describes, so the axes states the count instead.
LEGEND_MAX_ENTRIES = 8

#: Matplotlib group ids marking what the legend policy itself placed, so a
#: repeated draw into the same axes can replace them rather than pile up.
_POLICY_LEGEND_GID = "vaft-legend"
#: Handles drawn for a trace that stands beside a measurement in a role (a
#: reconstruction under a channel).  The legend threshold counts the
#: measurements only, so an overlay never halves the channel count at which
#: the legend gives way to a note.
_ROLE_GID = "vaft-role"
_COUNT_NOTE_GID = "vaft-legend-count"


def trace_labels(series_list, *, panel_title: str | None = None) -> tuple[list[str], str | None]:
    """Legend text for each trace, and a legend title, from structured identity.

    The rule states each thing once: a figure from one
    entry carries its shot in the title, so traces are labelled by channel
    alone; several entries of one channel put the shot in each entry and the
    channel in the legend title; several of each spell both.  A hand-built
    trace with no structured identity keeps whatever ``label`` it was given.
    """
    entries = {s.entry for s in series_list if s.entry}
    channels = {s.channel for s in series_list if s.channel}
    # A channel may be stated once, as the legend title, only when every trace
    # actually has that channel.  Deciding from the non-empty channels alone
    # would let a trace with no channel of its own borrow another's.
    one_shared_channel = len(channels) == 1 and all(s.channel for s in series_list)
    roles_present = any(s.role for s in series_list)
    labels = []
    for s in series_list:
        if not (s.entry or s.channel):
            label = s.label
        elif len(entries) <= 1:
            # One entry: the title carries the shot.  A scalar trace has no
            # channel to be named by, so it is named only when a role beside
            # it makes the distinction necessary.
            label = s.channel or ("measured" if roles_present and not s.role else s.label)
        elif one_shared_channel:
            label = s.entry
        else:
            label = f"{s.entry} \u00b7 {s.channel}" if s.channel else s.entry
        # A trace that stands for its channel in another role -- the
        # reconstruction of a measurement -- is named by that role beside the
        # channel, so the legend tells the two apart.
        if s.role:
            label = f"{label} ({s.role})" if (s.channel or len(entries) > 1) else s.role
        labels.append(label)
    title = next(iter(channels)) if len(entries) > 1 and one_shared_channel else None
    if title is not None and panel_title and title == panel_title:
        # In a subplots layout the panel is already titled by its channel; a
        # legend repeating that title says nothing.
        title = None
    return labels, title


#: Smallest legend type a ``fontsize_scale`` placement resolves to, in points.
LEGEND_MIN_PT = 7.0


def resolve_legend_placement(placement: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """A ``legend_placement`` mapping as :func:`apply_legend` keywords.

    ``fontsize_scale`` becomes a size in points -- that fraction of the base
    type size in force (the presentation format's, when a renderer draws
    inside one), never below :data:`LEGEND_MIN_PT`; every other key is passed
    on as given.  ``None`` or empty gives ``None``: the policy's defaults.
    One implementation for every renderer that takes ``legend_placement=``.
    """
    if not placement:
        return None
    resolved = dict(placement)
    scale = resolved.pop("fontsize_scale", None)
    if scale is not None:
        resolved["fontsize"] = max(LEGEND_MIN_PT, float(scale) * float(plt.rcParams["font.size"]))
    return resolved


def apply_legend(
    axes: Any,
    *,
    legend: bool | None,
    title: str | None = None,
    lone_entry: bool = False,
    placement: Mapping[str, Any] | None = None,
) -> None:
    """Draw, omit, or summarise the legend according to the display policy.

    ``legend=None`` applies the policy: nothing for a lone trace, a legend for
    up to :data:`LEGEND_MAX_ENTRIES`, and past that a corner note with the
    trace count.  ``True`` forces a legend, ``False`` suppresses it.

    ``lone_entry`` keeps a legend for a single entry. A lone *trace* needs no
    key -- the title already names it -- but a lone labelled *layer* drawn
    among unlabelled ones does, which is why the geometry views pass it.

    Traces drawn in a role beside a measurement (a reconstruction under each
    channel) are legend entries but do not count toward the
    threshold, so an overlay never halves the channel count at which the
    legend gives way to a note.

    ``placement`` overrides how a drawn legend sits -- ``loc``, ``ncol``,
    ``fontsize``, ``frameon`` and the spacings :meth:`Axes.legend` takes --
    for a view that knows which corner its data leaves empty.  It never
    decides *whether* a legend is drawn.
    """
    # Decide afresh from everything now on the axes.  A caller may draw into
    # the same axes more than once, so whatever this policy placed last time --
    # a legend or a count note -- is removed first; otherwise a second draw
    # would stack a second note on the first, or leave a stale legend beside one.
    for text in list(axes.texts):
        if text.get_gid() == _COUNT_NOTE_GID:
            text.remove()
    existing = axes.get_legend()
    if existing is not None and existing.get_gid() == _POLICY_LEGEND_GID:
        existing.remove()

    handles, labels = axes.get_legend_handles_labels()
    count = len(handles)
    if legend is False or count == 0:
        return
    options = {"loc": "best", "fontsize": "small", **dict(placement or {})}
    if legend is True:
        axes.legend(title=title, **options).set_gid(_POLICY_LEGEND_GID)
        return
    if count <= 1 and not lone_entry:
        return
    judged = sum(1 for handle in handles if getattr(handle, "get_gid", lambda: None)() != _ROLE_GID)
    if judged > LEGEND_MAX_ENTRIES:
        # `Axes3D.text` takes (x, y, z, s), so the 2-D call would raise there;
        # a 3-D axes offers `text2D` for exactly this, a note in axes
        # coordinates over the projection.
        place = getattr(axes, "text2D", axes.text)
        place(
            0.99, 0.97, f"{count} traces", transform=axes.transAxes,
            ha="right", va="top", fontsize="small", alpha=0.7, gid=_COUNT_NOTE_GID,
        )
        return
    axes.legend(title=title, **options).set_gid(_POLICY_LEGEND_GID)


def resolve_axes(
    ax: Axes | Sequence[Axes] | np.ndarray | None,
    *,
    nrows: int = 1,
    ncols: int = 1,
    figsize: tuple[float, float] | None = None,
    sharex: bool = False,
    sharey: bool = False,
    squeeze: bool = True,
    gridspec_kw: dict[str, Any] | None = None,
) -> tuple[Figure, Any]:
    """Return ``(figure, axes)`` for a renderer.

    When ``ax`` is ``None`` a new figure is created.  When ``ax`` is supplied it
    is authoritative: no figure is created, and its owning figure is returned.
    A single axes is accepted for a multi-panel request only when one panel was
    requested; otherwise the number of supplied axes must match.
    """
    needed = int(nrows) * int(ncols)
    if ax is None:
        figure, axes = plt.subplots(
            nrows,
            ncols,
            figsize=figsize,
            sharex=sharex,
            sharey=sharey,
            squeeze=squeeze and needed == 1,
            gridspec_kw=gridspec_kw,
        )
        return figure, axes

    if isinstance(ax, Axes):
        if needed != 1:
            raise ValueError(
                f"this renderer draws {needed} panels; pass a sequence of "
                f"{needed} axes instead of a single Axes"
            )
        return ax.figure, ax

    axes = np.asarray(ax, dtype=object)
    flat = axes.ravel()
    if flat.size != needed:
        raise ValueError(
            f"this renderer draws {needed} panels but received {flat.size} axes"
        )
    for item in flat:
        if not isinstance(item, Axes):
            raise TypeError(f"ax entries must be matplotlib Axes; got {type(item).__name__}")
    return flat[0].figure, axes


def finalize(
    figure: Figure,
    axes: Any,
    *,
    show: bool = False,
    tight_layout: bool = True,
    pad: float | None = None,
    gap: float | None = None,
) -> tuple[Figure, Any]:
    """Apply the shared closing steps and honor the ``show`` contract.

    ``tight_layout`` is for a figure the renderer created; a caller-supplied
    ``ax=`` belongs to the caller's figure, whose layout is theirs, so renderers pass ``tight_layout=ax is None``.  ``pad`` is
    the padding at the canvas edge in font units when a presentation format
    sets one (:mod:`vaft.plot.presentation`); ``None`` keeps Matplotlib's
    default.  ``gap`` is the space between neighbouring panels, in the same
    units.  Without it Matplotlib uses ``pad`` there too, and a format's
    small edge padding then leaves one panel's y label touching the panel
    beside it (#2671).
    """
    if tight_layout:
        placed = _place_suptitle(figure, pad)
        # Dense panel grids can be impossible to lay out tightly; that is a
        # cosmetic outcome, not a failure, so do not surface it to callers.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*[Tt]ight layout.*")
            try:
                spacing = {} if gap is None else {"w_pad": gap, "h_pad": gap}
                if pad is None:
                    figure.tight_layout(**spacing)
                else:
                    figure.tight_layout(pad=pad, **spacing)
            except Exception:  # pragma: no cover - layout engines can refuse
                pass
        if placed:
            try:
                _clear_suptitle(figure)
            except Exception:  # pragma: no cover - a cosmetic step must never fail a render
                pass
        try:
            _centre_suptitle_over_axes(figure)
        except Exception:  # pragma: no cover - a cosmetic step must never fail a render
            pass
        try:
            _contain_3d_axes(figure)
        except Exception:  # pragma: no cover - a cosmetic step must never fail a render
            pass
    if show:
        plt.show()
    return figure, axes


def _place_suptitle(figure: Figure, pad: float | None) -> bool:
    """Hang the suptitle from the top edge, inside the band ``tight_layout`` keeps for it.

    ``tight_layout`` reserves the suptitle's height plus one pad on each side
    above the topmost axes' titles, wherever the suptitle sits.  Hanging it
    (``va="top"``) one pad below the top edge puts it in that band whatever
    the grid's shape, the figure's height or the number of title lines: on
    the canvas, and clear of the first row's titles.  A suptitle the caller
    positioned (``y=`` given) is left where it was put.
    """
    suptitle = getattr(figure, "_suptitle", None)
    if suptitle is None or not suptitle.get_text() or not getattr(suptitle, "_autopos", False):
        return False
    pad_points = (1.08 if pad is None else pad) * plt.rcParams["font.size"]
    height_points = figure.get_figheight() * 72.0
    suptitle.set_y(1.0 - pad_points / height_points)
    suptitle.set_verticalalignment("top")
    return True


#: Marks a suptitle to be centred over the panels rather than the canvas
#: (``Panels.title_over_axes``).
TITLE_OVER_AXES_GID = "vaft-title-over-axes"


def _centre_suptitle_over_axes(figure: Figure) -> None:
    """Centre a marked suptitle over the span of the figure's visible axes.

    A right-hand secondary axis or a legend column widens one side of the
    canvas, so the canvas centre is no longer over the data.  Only a
    suptitle marked :data:`TITLE_OVER_AXES_GID` moves; it is centred on the
    union of the visible host axes' boxes (twins share their host's box).
    """
    suptitle = getattr(figure, "_suptitle", None)
    if suptitle is None or suptitle.get_gid() != TITLE_OVER_AXES_GID:
        return
    boxes = [axes.get_position() for axes in figure.axes if axes.get_visible()]
    if not boxes:
        return
    left, right = min(b.x0 for b in boxes), max(b.x1 for b in boxes)
    suptitle.set_x((left + right) / 2.0)
    suptitle.set_horizontalalignment("center")


def _clear_suptitle(figure: Figure) -> None:
    """Lower the subplots until nothing under the suptitle reaches into it.

    ``tight_layout`` measures a y label only as far as its axes is tall, so on
    a deep grid a label taller than its short axes sticks up past the band
    kept for the suptitle; where it does so under the suptitle (a middle
    column), the subplots come down by the overlap.  Lowering the top also
    shrinks the rows, which moves the labels, hence a few passes.
    """
    renderer = getattr(figure, "_get_renderer", None)
    if renderer is None:  # pragma: no cover - every Matplotlib figure has one
        return
    renderer = renderer()
    suptitle = figure._suptitle
    for _ in range(3):
        extent = suptitle.get_window_extent(renderer)
        intrusion = 0.0
        for axes in figure.axes:
            if not axes.get_visible():
                continue
            # The axis labels are measured themselves: whether an axes' tight
            # bbox includes a label's overflow differs between Matplotlib versions.
            boxes = [axes.get_tightbbox(renderer)] + [
                label.get_window_extent(renderer)
                for label in (axes.xaxis.label, axes.yaxis.label)
                if label.get_visible() and label.get_text()
            ]
            for box in boxes:
                if box is not None and box.x0 < extent.x1 and box.x1 > extent.x0:
                    intrusion = max(intrusion, box.y1 - extent.y0)
        if intrusion <= 0.0:
            return
        params = figure.subplotpars
        top = params.top - (intrusion + 1.0) / figure.bbox.height
        if top <= params.bottom + 0.05:
            return
        figure.subplots_adjust(top=top)


#: Space kept between a 3-D view's outermost text and the canvas edge, in points.
_3D_EDGE_PAD_PT = 3.0


def _contain_3d_axes(figure: Figure, *, passes: int = 3) -> None:
    """Pull every 3-D axes in so its tick and axis labels sit inside the canvas.

    ``tight_layout`` measures a 3-D axes by its 2-D box, not by the text the
    projection throws outside it, so the z label of a default machine view
    can hang 14-33 px past the right edge.  This measures what was
    actually drawn -- the axes' tight bbox and its three axis labels -- and
    shrinks the axes' position by the overflow on each side, a few passes,
    because shrinking the cube also moves the labels.  2-D axes are left as
    the layout put them.
    """
    from matplotlib.transforms import Bbox

    three_d = [axis for axis in figure.axes if getattr(axis, "name", "") == "3d" and axis.get_visible()]
    if not three_d:
        return
    pad = _3D_EDGE_PAD_PT * figure.dpi / 72.0
    for _ in range(passes):
        # A pdf/svg canvas, or a bare Figure's FigureCanvasBase, has no
        # get_renderer(); the figure's own layout renderer works on all of them.
        figure.draw_without_rendering()
        renderer = figure._get_renderer()
        frame = figure.bbox
        moved = False
        for axis in three_d:
            extents = [axis.get_tightbbox(renderer)]
            extents += [
                label.get_window_extent(renderer)
                for label in (axis.xaxis.label, axis.yaxis.label, axis.zaxis.label)
                if label.get_text() and label.get_visible()
            ]
            extents = [extent for extent in extents if extent is not None]
            if not extents:
                continue
            drawn = Bbox.union(extents)
            over = (
                max(0.0, frame.x0 + pad - drawn.x0), max(0.0, frame.y0 + pad - drawn.y0),
                max(0.0, drawn.x1 - (frame.x1 - pad)), max(0.0, drawn.y1 - (frame.y1 - pad)),
            )
            if not any(value > 0.5 for value in over):
                continue
            box = axis.get_position()
            left, bottom, right, top = (
                over[0] / frame.width, over[1] / frame.height, over[2] / frame.width, over[3] / frame.height,
            )
            width, height = box.width - left - right, box.height - bottom - top
            if width <= 0.1 * box.width or height <= 0.1 * box.height:
                continue  # nothing sensible left to shrink to; keep the layout's box
            axis.set_position([box.x0 + left, box.y0 + bottom, width, height])
            moved = True
        if not moved:
            return


def save_figure(
    figure: Figure, path: Any, *, close: bool = True, figure_options: Any = None, **savefig_kwargs: Any,
):
    """Write ``figure`` to ``path`` and release it.

    Callers outside :mod:`vaft.plot` use this instead of importing pyplot just to
    close a figure, which keeps rendering confined to this package.
    ``figure_options`` supplies the export fields of a
    :class:`vaft.plot.FigureOptions` -- ``dpi`` and ``transparent`` -- the one
    place they act; an explicit savefig keyword still wins.
    """
    import matplotlib

    if figure_options is not None:
        from .figure_options import as_figure_options

        export = as_figure_options(figure_options)
        if export.dpi is not None:
            savefig_kwargs.setdefault("dpi", export.dpi)
        if export.transparent is not None:
            savefig_kwargs.setdefault("transparent", export.transparent)
    savefig_kwargs.setdefault("dpi", 300)
    savefig_kwargs.setdefault("bbox_inches", "tight")
    # Vector output keeps its text as text: TrueType fonts embedded in a PDF
    # (not Type 3 outlines) and SVG text left as text, which journals and
    # editors expect.  Read when the file is written, so set here.
    with matplotlib.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"}):
        figure.savefig(path, **savefig_kwargs)
    if close:
        plt.close(figure)
    return path


def save_rendered(result: Any, path: Any, *, figure_options: Any = None) -> Any:
    """Write whatever a canonical plot rendered to ``path``; returns the path written.

    A renderer returns ``(Figure, Axes)``, an image-sequence view ``(Figure,
    Axes, FuncAnimation)``, ``animation=True`` an :class:`vaft.plot.Animation`
    and ``interactive=True`` an :class:`~vaft.plot.renderers.interactive.
    Interactive`.  A tuple's first item is the figure and is saved through
    :func:`save_figure`; an animation is written by its own ``save`` (the
    suffix picks the writer), taking ``figure_options``' ``dpi`` as the frame
    dpi since it rasterises the frames itself; live controls are refused,
    since no file can hold them.  Text views and Plotly figures are not
    figures and are written by their callers.
    """
    if isinstance(result, tuple):
        return save_figure(result[0], path, figure_options=figure_options)
    if hasattr(result, "save"):
        if figure_options is not None and hasattr(result, "dpi"):
            from .figure_options import as_figure_options

            dpi = as_figure_options(figure_options).dpi
            if dpi is not None:
                result.dpi = dpi
        return result.save(path)
    raise ValueError(
        f"{type(result).__name__} draws live controls that no file can hold; drop the output path or interactive="
    )


#: How stored uncertainty is drawn.  ``auto`` picks a shaded band for a
#: continuous trace and error bars for a scatter-like one.
UNCERTAINTY_MODES = ("auto", "band", "errorbar", "none")

#: What to do with data the source flagged invalid.  ``show`` -- the default --
#: never hides it: an invalid channel is demoted rather than dropped, so a
#: reader sees that it exists and that it is not to be trusted.
VALIDITY_MODES = ("show", "mask", "ignore")

#: Colour used to demote invalid data.
INVALID_COLOR = "0.65"


def _scatter_like(series: Any, options: dict) -> bool:
    """Whether a trace reads as discrete points rather than a continuous line.

    A marker alone does not make a scatter: Matplotlib still joins the points
    with a solid line unless the line is explicitly switched off, so only an
    explicit ``linestyle`` of "none" counts.
    """
    marker = options.get("marker") or series.style.get("marker")
    linestyle = options.get("linestyle", series.style.get("linestyle"))
    return bool(marker) and linestyle in ("none", "None", "")


#: :meth:`Axes.errorbar` keywords a series style may carry, passed only when
#: error bars are drawn (``Line2D`` refuses them).
_ERRORBAR_ONLY = ("elinewidth", "capsize", "capthick", "ecolor", "errorevery", "barsabove")


def draw_series(
    axes: Any,
    series: Any,
    *,
    uncertainty: str = "auto",
    validity: str = "show",
    **options: Any,
) -> bool:
    """Draw one :class:`~vaft.plot.models.Series`, honouring validity and error.

    Returns whether the trace contributed a legend entry.  Four states are kept
    distinct, and none of them is silently hidden by default:

    ``valid``
        drawn normally;
    ``invalid channel``
        drawn in grey and dashed, its label marked, so the reader sees the
        channel exists and is untrustworthy;
    ``invalid interval``
        the samples are demoted and the span is shaded, so a partial dropout
        does not masquerade as a gap in the physics;
    ``missing``
        never reaches here -- a trace with no data is not built at all.

    ``validity="mask"`` removes what is flagged, and ``"ignore"`` renders as
    though no validity metadata existed.
    """
    if uncertainty not in UNCERTAINTY_MODES:
        raise ValueError(
            f"uncertainty must be one of {', '.join(UNCERTAINTY_MODES)}; "
            f"got {uncertainty!r}"
        )
    if validity not in VALIDITY_MODES:
        raise ValueError(
            f"validity must be one of {', '.join(VALIDITY_MODES)}; got {validity!r}"
        )

    x, y, yerr = series.x, series.y, series.yerr
    invalid_channel = series.is_invalid_channel and validity != "ignore"
    mask = None if validity == "ignore" else series.valid_mask

    if validity == "mask":
        if invalid_channel:
            return False
        if mask is not None:
            if not mask.any():
                return False
            x, y = x[mask], y[mask]
            if yerr is not None:
                yerr = yerr[..., mask]
            mask = None

    if x.size == 1 and not options.get("marker") and not series.style.get("marker"):
        # A single sample has no line to draw; without a marker it is invisible.
        options["marker"] = "o"

    # ``markersize_scale`` sizes markers against the presentation format's own
    # (``lines.markersize`` in force), so a small marker stays small on every
    # format (the kinetic state's Thomson points, whose error bars must stand
    # out of their markers).
    scale = options.pop("markersize_scale", None)
    if scale is not None and "markersize" not in options and "ms" not in options:
        options["markersize"] = float(scale) * float(plt.rcParams["lines.markersize"])

    # A recipe says what a colour means; the theme in force says what it is
    # (vaft.plot.intent).  Resolved before the invalid demotion so precedence is
    # unchanged: a recipe's colour still wins over the invalid grey.
    options = resolve_style(options)
    if active_theme() is not None and _scatter_like(series, options):
        # Marker-only points are every one a sample; a theme's prop cycle
        # may thin markers along a dense line (``markevery``) and must not
        # thin these.  Matplotlib reads ``None`` as "take the cycle's", so
        # the stride is spelled out.
        options.setdefault("markevery", 1)

    if invalid_channel:
        options.setdefault("color", INVALID_COLOR)
        options.setdefault("linestyle", "--")
        if options.get("label"):
            options["label"] = f"{options['label']} (invalid)"

    labelled = bool(options.get("label"))
    draw_errorbars = yerr is not None and uncertainty in ("errorbar", "auto") and (
        uncertainty == "errorbar" or _scatter_like(series, options)
    )
    if yerr is not None and uncertainty == "none":
        yerr = None

    # Error-bar keywords a recipe sets for when bars are drawn; ``plot`` takes none.
    bar_options = {key: options.pop(key) for key in _ERRORBAR_ONLY if key in options}
    if draw_errorbars:
        container = axes.errorbar(x, y, yerr=yerr, **options, **bar_options)
        if series.role:
            for artist in container.get_children():
                artist.set_gid(_ROLE_GID)
    else:
        lines = axes.plot(x, y, **options)
        if series.role:
            for line in lines:
                line.set_gid(_ROLE_GID)
        if yerr is not None and uncertainty in ("band", "auto"):
            spread = np.asarray(yerr, dtype=float)
            low, high = (spread[0], spread[1]) if spread.ndim == 2 else (spread, spread)
            axes.fill_between(
                x, y - low, y + high,
                color=lines[0].get_color() if lines else None,
                alpha=0.2, linewidth=0,
            )

    if mask is not None and not mask.all() and validity == "show":
        for start, end in _invalid_runs(mask):
            span = _run_extent(x, start, end)
            if span is not None:
                axes.axvspan(*span, color=INVALID_COLOR, alpha=0.25, linewidth=0)
    return labelled


def draw_reference_lines(axes: Any, lines: Sequence[Any]) -> None:
    """Draw :class:`~vaft.plot.models.ReferenceLine` markers into ``axes``.

    A marker with ``x_end`` is a shaded interval beneath the data it
    qualifies -- beneath the traces of ``axes`` itself; a twin axes drawn
    behind it is not below the band -- otherwise a dotted grey line.  ``axis="x"`` draws it vertical,
    ``axis="y"`` horizontal.  A marker's own ``style`` overrides the defaults.
    """
    for line in lines:
        horizontal = getattr(line, "axis", "x") == "y"
        if line.x_end is not None:
            span = axes.axhspan if horizontal else axes.axvspan
            span(
                line.x, line.x_end,
                **resolve_style({"color": "emphasis:faint", "alpha": 0.25, "linewidth": 0, "zorder": 0,
                                 **line.style}),
                label=line.label or None,
            )
            continue
        rule = axes.axhline if horizontal else axes.axvline
        rule(
            line.x,
            **resolve_style({"color": "emphasis:medium", "linestyle": ":", "linewidth": 1.0, **line.style}),
            label=line.label or None,
        )


def _invalid_runs(mask: Any):
    """Yield ``(start, end)`` index pairs for each contiguous invalid run."""
    invalid = ~np.asarray(mask, dtype=bool)
    if not invalid.any():
        return
    padded = np.concatenate([[False], invalid, [False]])
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    for start, end in zip(edges[0::2], edges[1::2]):
        yield int(start), int(end)


def _run_extent(x: Any, start: int, end: int):
    """The x-range to shade for the invalid samples ``x[start:end]``.

    A run covers half the gap to the neighbouring valid sample on each side, so
    a single bad sample still shades a visible width.  Taking ``x[start]`` to
    ``x[end - 1]`` instead would give a one-sample dropout zero width and hide
    exactly the case this is meant to reveal.
    """
    x = np.asarray(x, dtype=float)
    if x.size < 2:
        return None
    left = x[start] if start == 0 else 0.5 * (x[start - 1] + x[start])
    right = x[end - 1] if end >= x.size else 0.5 * (x[end - 1] + x[end])
    if right == left:
        return None
    return left, right
