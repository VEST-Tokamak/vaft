"""Canonical multi-panel renderers.

These consume a :class:`~vaft.plot.models.Panels` model -- a grid of the
single-axes view models -- and return ``(Figure, ndarray[Axes])``, so composite
figures stay inside the one renderer contract instead of managing pyplot state
themselves.
"""

from __future__ import annotations

from dataclasses import replace

from typing import Any, Mapping, Sequence

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import matplotlib.pyplot as plt

from ..models import (
    Field2D,
    GeometryLayers,
    Image2D,
    LineSeries,
    Panels,
    PowerSpectrum,
    Profile1D,
    Spectrogram,
    TextPanel,
)
from ..registry import renderer
from ..presentation import presented
from ..style import finalize, resolve_axes

__all__ = [
    "ntms_overview_delta_prime",
    "equilibrium_overview_constraint_weights",
    "equilibrium_overview_pressure_weight_scan",
    "equilibrium_time_shape",
    "startup_proxies_time",
    "passive_structure_overview_wall_reduction",
    "passive_structure_overview_wall_time",
    "chease_overview_profile_validity",
    "chease_overview_refinement_summary",
    "core_profiles_time_volume_averaged",
    "current_overview",
    "current_overview_reconstruction",
    "diagnostics_overview",
    "kinetic_overview_profiles",
    "kinetic_overview_state",
    "equilibrium_overview",
    "equilibrium_overview_constraint_coverage",
    "equilibrium_overview_constraints",
    "equilibrium_overview_convergence",
    "equilibrium_overview_fit_quality",
    "equilibrium_overview_histories",
    "equilibrium_overview_residuals",
    "equilibrium_overview_verification",
    "equilibrium_time_beta",
    "equilibrium_time_virial",
    "impa_overview",
    "impurity_profile_charge_state_fraction",
    "impurity_profile_composition",
    "interferometer_overview",
    "limiter_current_time",
    "magnetics_overview",
    "magnetics_overview_plasma_residual",
    "magnetics_overview_vacuum",
    "magnetics_overview_vacuum_benchmark",
    "mhd_linear_overview_eigenfunction",
    "render_panels",
    "soft_x_rays_overview",
    "spectrometer_uv_time_impurity",
    "summary_time_energy",
    "summary_time_power_balance",
    "summary_time_resistive_zeff",
    "summary_time_romero_balance",
    "summary_time_voltage_consumption",
]

_DEFAULT_PANEL_HEIGHT = 2.2
_DEFAULT_PANEL_WIDTH = 6.5


def _mark_if_invalid(axis: Any, panel_model: Any, style: dict) -> None:
    """Mark a panel whose every trace the source flagged invalid.

    With per-panel legends off in a subplots layout, the grey dashed trace
    alone can be missed; the panel background and a corner note keep the
    display policy's promise that an invalid channel is "never silently
    hidden" (see :func:`vaft.plot.style.draw_series`).
    """
    if not isinstance(panel_model, LineSeries) or style.get("validity", "show") != "show":
        return
    if panel_model.series and all(s.is_invalid_channel for s in panel_model.series):
        axis.set_facecolor("0.94")
        axis.text(0.99, 0.95, "invalid", transform=axis.transAxes, ha="right",
                  va="top", color="0.5", fontsize="small")


def _panel_drawer(model: Any):
    # Imported lazily to keep the renderer modules free of import cycles.
    from .fields import render_field_2d
    from .geometry import render_geometry_layers
    from .images import render_image_2d
    from .lines import render_line_series
    from .profiles import render_profile_1d
    from .spectra import render_power_spectrum
    from .spectrograms import render_spectrogram

    for model_type, draw in (
        (LineSeries, render_line_series),
        (Profile1D, render_profile_1d),
        (Field2D, render_field_2d),
        (GeometryLayers, render_geometry_layers),
        (Spectrogram, render_spectrogram),
        (TextPanel, _draw_text_panel),
        # Single-axes kinds a composed figure may place in a cell.
        (PowerSpectrum, render_power_spectrum),
        (Image2D, render_image_2d),
    ):
        if isinstance(model, model_type):
            return draw
    raise TypeError(f"no renderer registered for panel model {type(model).__name__}")


def _draw_text_panel(
    model: TextPanel, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, Any]:
    """Place a :class:`TextPanel`'s lines in an axes with no frame."""
    axis = ax if ax is not None else plt.subplots()[1]
    axis.set_axis_off()
    # Clipped to its own cell: a text block that overran it would inflate
    # the figure's tight bounding box and shrink every other axes to make
    # room; a cut last line is the lesser harm, and the grid
    # policy asks for the height the lines need in the first place.
    axis.text(
        0.02, 0.98, "\n".join(model.lines), transform=axis.transAxes,
        ha="left", va="top", family="monospace", fontsize="small", linespacing=1.4,
        clip_on=True,
    )
    if model.title:
        axis.set_title(model.title)
    return axis.figure, axis


#: Height reserved under a panel grid for its one shared legend [inch].
_LEGEND_STRIP_INCHES = 0.45


@presented(default_figsize=None)
def render_panels(
    model: Panels,
    *,
    ax: Any = None,
    show: bool = False,
    figsize: tuple[float, float] | None = None,
    row_heights: Sequence[float] | None = None,
    format: str | None = None,
    theme: str | None = None,
    **style: Any,
) -> tuple[Figure, np.ndarray]:
    """Draw each model in a :class:`Panels` grid into its own axes.

    A caller-supplied ``ax=`` is the grid: exactly one axes per panel, filled
    in order.  Those axes are the caller's to configure, so ``model.share_x``
    and the tight layout apply only to a figure this renderer creates itself.
    ``row_heights`` are relative heights for the grid's rows -- one per row
    -- which a presentation format supplies from what the members asked;
    ``None`` divides the canvas equally.
    """
    if not isinstance(model, Panels):
        raise TypeError(
            f"expected a vaft.plot.models.Panels; got {type(model).__name__}. "
            "Adapters such as vaft.omas.plot_* build the model from data objects."
        )
    occupied = len(model.models)
    if ax is not None:
        # Caller-supplied axes are authoritative and *are* the grid: exactly one
        # axes per panel, filled in order, whatever grid this model would have
        # chosen for itself.  Nothing is truncated,
        # recycled or created.
        supplied = np.asarray(ax, dtype=object)
        if supplied.ndim == 0:
            supplied = supplied.reshape(1)
        if supplied.size != occupied:
            raise ValueError(
                f"this layout draws {occupied} panels but received {supplied.size} axes"
            )
        flat = supplied.ravel()
        for item in flat:
            if not isinstance(item, Axes):
                raise TypeError(
                    f"ax entries must be matplotlib Axes; got {type(item).__name__}"
                )
        figure = flat[0].figure
        grid = supplied if supplied.ndim == 2 else supplied.reshape(-1, 1)
    elif model.spans is not None:
        # Unequal panels: one axes per span on a gridspec.  The result is the
        # slot-ordered axes, one dimension, since no rectangular grid exists.
        if figsize is None:
            figsize = (
                _DEFAULT_PANEL_WIDTH * model.ncols,
                _DEFAULT_PANEL_HEIGHT * visual_rows(model),
            )
        figure = resolve_axes(None, figsize=figsize)[0]
        for axis in list(figure.axes):
            axis.remove()
        gridspec = figure.add_gridspec(model.nrows, model.ncols, height_ratios=_row_ratios(row_heights, model.nrows))
        # A field map's colorbar gets a cell of its own beside the map, the
        # arrangement the slice navigator uses: a colorbar taken out of an
        # equal-aspect axes shrinks the map instead, and the taller the row
        # the smaller the map comes out.
        if model.links:
            # A composed figure (linked panels): every colorbar gets a cell of its own,
            # and a panel x-linked with one keeps the same width, so the time
            # axes of a stack line up.
            flat, colorbar_cells = _aligned_grid_axes(figure, gridspec, model)
        else:
            field_slot = next(
                (i for i, m in enumerate(model.models) if isinstance(m, Field2D) and m.colorbar), None,
            )
            flat, colorbar_axes = slice_grid_axes(figure, gridspec, model, top=0, colorbar_slot=field_slot)
            colorbar_cells = {} if colorbar_axes is None else {field_slot: colorbar_axes}
        if colorbar_cells:
            styles = [dict(s) for s in (model.member_styles or ({},) * len(model.models))]
            for slot, colorbar_axes in colorbar_cells.items():
                styles[slot]["colorbar_ax"] = colorbar_axes
            model = replace(model, member_styles=tuple(styles))
        grid = flat
    else:
        if figsize is None:
            figsize = (
                _DEFAULT_PANEL_WIDTH * model.ncols,
                _DEFAULT_PANEL_HEIGHT * model.nrows,
            )
        ratios = _row_ratios(row_heights, model.nrows)
        figure, axes = resolve_axes(
            None,
            nrows=model.nrows,
            ncols=model.ncols,
            figsize=figsize,
            sharex=model.share_x,
            sharey=model.share_y,
            squeeze=False,
            gridspec_kw={"height_ratios": ratios} if ratios is not None else None,
        )
        grid = np.asarray(axes, dtype=object).reshape(model.nrows, model.ncols)
        flat = grid.ravel()
    # A shared legend is drawn once for the figure below, so the panels must
    # not each draw their own.  A caller-supplied `ax` is a grid this renderer
    # does not own, so it keeps whatever legends its panels would have drawn.
    spare_cells = len(flat) - len(model.models)
    shared_legend = model.share_legend and ax is None and spare_cells > 0
    panel_style = {**style, "legend": False} if shared_legend else style
    for index, panel_model in enumerate(model.models):
        axis = flat[index]
        member_style = dict(model.member_styles[index]) if model.member_styles else {}
        draw = _panel_drawer(panel_model)
        draw(panel_model, ax=axis, show=False, **{**member_style, **panel_style})
        _mark_if_invalid(axis, panel_model, {**member_style, **style})
    for axis in flat[len(model.models):]:
        # A grid cell past the last member (five members in a 3 x 2 grid).
        axis.set_visible(False)
    if ax is None and model.links:
        # Caller-supplied axes keep whatever sharing the caller set up, as
        # with share_x; a figure this renderer made links what the model says.
        _link_axes(flat, model)
    if model.panel_labels:
        _label_panels(flat[: len(model.models)])

    if ax is None and model.spans is None and model.share_x and model.nrows > 1:
        # Panels sharing a time base share its label: only the lowest drawn
        # panel of each column keeps the x label and tick labels.
        for column in range(model.ncols):
            column_axes = [grid[row, column] for row in range(model.nrows) if grid[row, column].get_visible()]
            for axis in column_axes[:-1]:
                axis.tick_params(labelbottom=False)
                axis.set_xlabel("")
            if column_axes:
                # A shared-x grid labels ticks on its structural last row only;
                # a column that ends earlier needs them switched on by hand.
                column_axes[-1].tick_params(labelbottom=True)
    if model.suptitle:
        # finalize hangs it from the top edge inside the band tight_layout
        # reserves for it (just above the first row's titles, whatever the
        # grid's shape), and again when a presentation format re-lays it out.
        title = figure.suptitle(model.suptitle)
        if model.title_over_axes:
            from ..style import TITLE_OVER_AXES_GID

            title.set_gid(TITLE_OVER_AXES_GID)
    # A figure the caller owns keeps the caller's layout: tight_layout is
    # applied only to a figure this renderer created (a figure that redraws
    # its panels must not be re-laid-out each time).
    # `show` is held back until the suptitle has been placed.
    figure, grid = finalize(figure, grid, show=False, tight_layout=ax is None)
    if shared_legend:
        # One legend for the grid, in a cell the grid was wasting.  It cannot
        # be a `figure.legend` placed in figure coordinates: the presentation
        # wrapper lays the figure out again after this renderer returns, and
        # `tight_layout` neither knows about figure legends nor leaves the
        # space one was given.  A legend belonging to an *axes* is inside that
        # axes' tight bbox, so the relayout accounts for it and nothing lands
        # on top of anything.  A grid with no spare cell keeps its per-panel
        # legends, which is the behaviour every figure had before.
        # Every distinct label across the grid, first occurrence wins.  Taking
        # them from one panel would miss a series the others carry: a residual
        # grid leads with a plasma-current panel, and a channel that never
        # crossed its threshold contributes no onset marker.
        handles: list[Any] = []
        labels: list[str] = []
        for axis in flat[: len(model.models)]:
            for handle, label in zip(*axis.get_legend_handles_labels()):
                if label not in labels:
                    handles.append(handle)
                    labels.append(label)
        spare = [axis for axis in flat[len(model.models):]]
        if handles and spare:
            host = spare[0]
            host.set_visible(True)
            host.set_axis_off()
            host.legend(handles, labels, loc="center", frameon=False)
    if show:
        plt.show()
    return figure, grid


def _link_anchor(flat: Any, members: Sequence[int], axis_name: str) -> int:
    """The panel a link follows: the first that fixed its own limits, else the first."""
    for slot in members:
        if not getattr(flat[slot], f"get_autoscale{axis_name}_on")():
            return slot
    return members[0]


def _link_axes(flat: Any, model: Panels) -> None:
    """Make each link's panels zoom and pan together.

    A panel that fixed its own limits (``time_range=``, ``x_limits=``) sets
    the linked range, whatever its place in the link; otherwise the view is
    rescaled over every linked panel's data.
    """
    for axis_name, members in model.links:
        anchor_slot = _link_anchor(flat, members, axis_name)
        anchor = flat[anchor_slot]
        fixed = not getattr(anchor, f"get_autoscale{axis_name}_on")()
        for slot in members:
            if slot != anchor_slot:
                getattr(flat[slot], f"share{axis_name}")(anchor)
        if not fixed:
            anchor.autoscale_view(scalex=axis_name == "x", scaley=axis_name == "y")
    from .._panel_grid import linked_above

    for slot in linked_above(model):
        flat[slot].tick_params(labelbottom=False)
        flat[slot].set_xlabel("")


def _has_colorbar(model: Any, style: Mapping[str, Any]) -> bool:
    if style.get("colorbar", True) is False:
        return False
    return (isinstance(model, Field2D) and model.colorbar) or isinstance(model, (Spectrogram, Image2D))


def _aligned_grid_axes(figure: Any, grid: Any, model: Panels) -> tuple[np.ndarray, dict[int, Any]]:
    """Axes for a linked grid: a colorbar cell for every colorbar, and the same
    reserved width for the panels x-linked with one, so linked axes align."""
    from .._panel_grid import columns, panel_slots

    slots = panel_slots(model)
    styles = model.member_styles or ({},) * len(model.models)
    bars = {i for i, member in enumerate(model.models) if _has_colorbar(member, styles[i])}
    padded = set()
    for axis_name, members in model.links:
        if axis_name != "x":
            continue
        for slot in members:
            if slot not in bars and any(
                other in bars and columns(slots[other]) & columns(slots[slot])
                for other in members
            ):
                padded.add(slot)
    axes = []
    colorbar_cells: dict[int, Any] = {}
    for slot, (row, col, rowspan, colspan) in enumerate(slots):
        cell = grid[row:row + rowspan, col:col + colspan]
        if slot in bars or slot in padded:
            sub = cell.subgridspec(1, 2, width_ratios=[1.0, 0.05], wspace=0.06)
            axes.append(figure.add_subplot(sub[0, 0]))
            if slot in bars:
                colorbar_cells[slot] = figure.add_subplot(sub[0, 1])
        else:
            axes.append(figure.add_subplot(cell))
    return np.array(axes, dtype=object), colorbar_cells


def _label_panels(axes: Any) -> None:
    from .._panel_grid import annotate_panel_labels

    annotate_panel_labels(axes)


def visual_rows(model: Panels) -> int:
    """How many panels stack in the tallest column: the height a figure needs.

    A spans grid may count more rows than any column shows (rows are the
    least common multiple of the column counts), so figure height follows
    the deepest stack rather than the grid's row count.
    """
    if model.spans is None:
        return model.nrows
    columns: dict[int, int] = {}
    for _, col, _, colspan in model.spans:
        for c in range(col, col + colspan):
            columns[c] = columns.get(c, 0) + 1
    return max(columns.values()) if columns else 1


def _row_ratios(row_heights: Sequence[float] | None, nrows: int) -> list[float] | None:
    """``row_heights`` as gridspec ratios, or ``None`` when they do not fit the grid."""
    if row_heights is None:
        return None
    ratios = [float(h) for h in row_heights]
    if len(ratios) != nrows or any(h <= 0 for h in ratios):
        return None
    return ratios


def slice_grid_axes(figure: Any, grid: Any, model: Panels, *, top: int = 0, colorbar_slot: int | None = None):
    """Axes for ``model``'s slots on ``grid`` (a gridspec), rows offset by ``top``.

    Shared by the panel renderer and the slice-navigation figure, so an
    overview drawn on its own and inside the navigator have the same shape.
    Returns ``(axes, colorbar_axes)``; ``colorbar_slot`` reserves a narrow
    cell beside that slot's panel for a colorbar the caller redraws into.
    """
    spans = model.spans or tuple(
        (slot // model.ncols, slot % model.ncols, 1, 1) for slot in range(len(model.models))
    )
    axes = []
    colorbar_axes = None
    for slot, (r, c, rs, cs) in enumerate(spans):
        cell = grid[top + r:top + r + rs, c:c + cs]
        if slot == colorbar_slot:
            sub = cell.subgridspec(1, 2, width_ratios=[1.0, 0.05], wspace=0.06)
            axes.append(figure.add_subplot(sub[0, 0]))
            colorbar_axes = figure.add_subplot(sub[0, 1])
        else:
            axes.append(figure.add_subplot(cell))
    return np.array(axes, dtype=object), colorbar_axes


def _panel_renderer(
    *,
    domain: str,
    subject: str,
    view: str,
    quantity: str,
    description: str,
    ids: tuple[str, ...],
    required_paths: tuple[str, ...] = (),
    optional_paths: tuple[str, ...] = (),
):
    return renderer(
        domain=domain,
        subject=subject,
        view=view,
        quantity=quantity,
        model=Panels,
        description=description,
        ids=ids,
        required_paths=required_paths,
        optional_paths=optional_paths,
    )


@_panel_renderer(
    domain="machine",
    subject="passive_structure",
    view="overview",
    quantity="wall_time",
    description=(
        "Decay-time spectrum of the passive wall's segment-wise eigenmodes: "
        "one series per conductor segment, slowest mode first, with the "
        "whole wall's global spectrum for reference (vaft #473)."
    ),
    ids=("pf_active", "pf_passive", "em_coupling"),
    required_paths=("pf_passive.loop.{i}.resistance",
                    "pf_active.coil.{i}.element.{j}.geometry.geometry_type"),
    optional_paths=("em_coupling.mutual_passive_passive",),
)
def passive_structure_overview_wall_time(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """Wall-mode decay times per segment."""
    return render_panels(model, ax=ax, show=show, **style)


@_panel_renderer(
    domain="machine",
    subject="passive_structure",
    view="overview",
    quantity="wall_reduction",
    description=(
        "Reduced-wall response error against retained order, one panel per "
        "metric and one series per selection rule: how much of the wall's own "
        "contribution a truncated basis misses (vaft #494, vfit #10)."
    ),
    ids=("pf_active", "pf_passive", "em_coupling", "magnetics", "wall"),
    required_paths=("pf_passive.loop.{i}.resistance",
                    "pf_active.coil.{i}.element.{j}.geometry.geometry_type",
                    "pf_active.coil.{i}.current.data",
                    "wall.description_2d.{i}.limiter.unit.{j}.outline.r"),
    optional_paths=("em_coupling.mutual_passive_passive",),
)
def passive_structure_overview_wall_reduction(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """Reduced-wall convergence per metric and selection rule."""
    return render_panels(model, ax=ax, show=show, **style)


@_panel_renderer(
    domain="chease",
    subject="chease",
    view="overview",
    quantity="refinement_summary",
    description=(
        "How far CHEASE moved each profile and the boundary from the EFIT "
        "equilibrium it refined, slice by slice: profile and boundary RMS "
        "change, flux-normalization shift, and plasma-current self-consistency."
    ),
    ids=("equilibrium",),
    # `equilibrium.code.name` is not exclusive to CHEASE -- vaft.data.vfit
    # also sets it (to "VFIT") -- and the registry's availability check only
    # tests path *presence*, not value, so a shared path would offer this
    # plot for any equilibrium reconstruction that happens to set code.name.
    # `code.library.0.name` is written only by `generate_chease_ods.py`.
    required_paths=("equilibrium.code.library.0.name",),
)
def chease_overview_refinement_summary(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """CHEASE refinement-vs-input comparison, slice by slice."""
    return render_panels(model, ax=ax, show=show, **style)


@_panel_renderer(
    domain="chease",
    subject="chease",
    view="overview",
    quantity="profile_validity",
    description=(
        "q0/q95, q-monotonicity and pressure positivity of the refined "
        "equilibrium: a converged CHEASE solution that is not physically "
        "sound flagged at a glance."
    ),
    ids=("equilibrium",),
    # Same reasoning as the refinement summary.
    required_paths=("equilibrium.code.library.0.name",),
)
def chease_overview_profile_validity(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """Physical validity of the refined equilibrium's profiles."""
    return render_panels(model, ax=ax, show=show, **style)


@_panel_renderer(
    domain="summary",
    subject="summary",
    view="time",
    quantity="energy",
    description="Stored-energy comparison panels across available estimates.",
    ids=("equilibrium", "core_profiles", "magnetics"),
    required_paths=("equilibrium.time",),
)
def summary_time_energy(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """Stored-energy comparison panels across available estimates."""
    return render_panels(model, ax=ax, show=show, **style)


@_panel_renderer(
    domain="equilibrium",
    subject="equilibrium",
    view="time",
    quantity="shape",
    description="Major and minor radius, elongation and upper/lower triangularity histories.",
    ids=("equilibrium",),
    required_paths=("equilibrium.time_slice.{i}.boundary.elongation",),
)
def equilibrium_time_shape(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """Boundary shape histories, one panel per descriptor."""
    return render_panels(model, ax=ax, show=show, **style)


@_panel_renderer(
    domain="equilibrium",
    subject="equilibrium",
    view="time",
    quantity="beta",
    description="Poloidal, toroidal and normalized beta panels.",
    ids=("equilibrium",),
    required_paths=("equilibrium.time_slice.{i}.global_quantities.beta_pol",),
)
def equilibrium_time_beta(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """Poloidal, toroidal and normalized beta panels.

    Interpretation
    --------------
    The three common measures of plasma pressure relative to magnetic pressure
    against time, one panel each, from the reconstruction's slices: poloidal
    beta (against the poloidal field of the plasma current), toroidal beta
    (against the vacuum toroidal field at the reference radius) and normalized
    beta (the toroidal beta in percent scaled by a B0 / I_p, the Troyon
    normalization). Read together they follow how heating and confinement raise
    the pressure and how close the discharge comes to the pressure the field
    can confine.

    Limitations
    -----------
    Beta is a reconstruction output.  With magnetic constraints alone, poloidal
    beta and the internal inductance are not separately well determined --
    mainly their sum beta_p + l_i / 2 is -- particularly for nearly circular
    plasmas; a diamagnetic or kinetic pressure constraint improves it.
    Proximity to an empirical beta limit is context, not a stability verdict:
    the actual limit depends on the profiles, the shape and the wall.

    See Also
    --------
    equilibrium_time_beta_p : poloidal beta alone.
    equilibrium_time_beta_n : normalized beta alone.
    """
    return render_panels(model, ax=ax, show=show, **style)


@_panel_renderer(
    domain="summary",
    subject="summary",
    view="time",
    quantity="power_balance",
    description="Ohmic input, radiated and conducted power balance panels.",
    ids=("equilibrium", "core_profiles", "summary"),
    required_paths=(
        "equilibrium.time_slice.{i}.global_quantities.ip",
        "equilibrium.time_slice.{i}.global_quantities.volume",
    ),
)
def summary_time_power_balance(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """Ohmic input, radiated and conducted power balance panels."""
    return render_panels(model, ax=ax, show=show, **style)


@_panel_renderer(
    domain="summary",
    subject="summary",
    view="time",
    quantity="resistive_zeff",
    description="Resistive Z_eff history: Romero voltages, observed vs model R_p, window estimate.",
    ids=("equilibrium", "core_profiles"),
    required_paths=(
        "equilibrium.time_slice.{i}.global_quantities.ip",
        "equilibrium.time_slice.{i}.profiles_1d.f_df_dpsi",
        "core_profiles.profiles_1d.{i}.electrons.temperature",
    ),
)
def summary_time_resistive_zeff(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """Resistive Z_eff history: Romero voltages, observed vs model R_p, window estimate."""
    return render_panels(model, ax=ax, show=show, **style)


@_panel_renderer(
    domain="core_profiles",
    subject="impurity",
    view="profile",
    quantity="composition",
    description=(
        "Radial Z_eff, mean charges, reduced impurity charge and dilution from the slice's "
        "T_e and n_e through atomic-data charge states, for a stated elemental composition."
    ),
    # equilibrium: the volume of the n_e-weighted mean; magnetics,
    # spectrometer_uv, summary: the plasma onset the age is measured from.
    ids=("core_profiles", "equilibrium", "magnetics", "spectrometer_uv", "summary"),
    required_paths=(
        "core_profiles.profiles_1d.{i}.electrons.temperature",
        "core_profiles.profiles_1d.{i}.grid.rho_tor_norm",
        # n_e in either spelling, which the recipe's `available` predicate checks.
    ),
    optional_paths=(
        "core_profiles.profiles_1d.{i}.electrons.density_thermal",
        "core_profiles.profiles_1d.{i}.electrons.density",
        "core_profiles.profiles_1d.{i}.zeff",
        "equilibrium.time_slice.{i}.profiles_1d.volume",
        "magnetics.ip.0.data",
    ),
)
def impurity_profile_composition(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """Radial Z_eff, <Z>, Z_I,eff and dilution from T_e, n_e through ADF11 charge states."""
    return render_panels(model, ax=ax, show=show, **style)


@_panel_renderer(
    domain="core_profiles",
    subject="impurity",
    view="profile",
    quantity="charge_state_fraction",
    description="Charge-state fractions f_q(rho) of each impurity element from the slice's T_e and n_e.",
    # equilibrium: the volume of the n_e-weighted mean; magnetics,
    # spectrometer_uv, summary: the plasma onset the age is measured from.
    ids=("core_profiles", "equilibrium", "magnetics", "spectrometer_uv", "summary"),
    required_paths=(
        "core_profiles.profiles_1d.{i}.electrons.temperature",
        "core_profiles.profiles_1d.{i}.grid.rho_tor_norm",
        # n_e in either spelling, which the recipe's `available` predicate checks.
    ),
    optional_paths=(
        "core_profiles.profiles_1d.{i}.electrons.density_thermal",
        "core_profiles.profiles_1d.{i}.electrons.density",
        "core_profiles.profiles_1d.{i}.zeff",
        "equilibrium.time_slice.{i}.profiles_1d.volume",
        "magnetics.ip.0.data",
    ),
)
def impurity_profile_charge_state_fraction(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """Charge-state fractions f_q(rho) of each impurity element."""
    return render_panels(model, ax=ax, show=show, **style)


@_panel_renderer(
    domain="summary",
    subject="summary",
    view="time",
    quantity="romero_balance",
    description=(
        "Romero's voltage and volt-second balance: V_B, V_I, V_C (and V_R with a given R_p), "
        "Phi_B against the direct flux change, L_i and the closing resistance."
    ),
    ids=("equilibrium", "tf", "wall"),
    required_paths=(
        "equilibrium.time_slice.{i}.global_quantities.ip",
        "equilibrium.time_slice.{i}.global_quantities.psi_boundary",
        "equilibrium.time_slice.{i}.global_quantities.psi_axis",
        "equilibrium.time_slice.{i}.profiles_2d.0.psi",
    ),
)
def summary_time_romero_balance(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """Romero's voltage and volt-second balance."""
    return render_panels(model, ax=ax, show=show, **style)


@_panel_renderer(
    domain="summary",
    subject="summary",
    view="time",
    quantity="voltage_consumption",
    description="Loop-voltage and flux-consumption panels.",
    ids=("magnetics", "pf_active"),
    required_paths=("magnetics.time",),
)
def summary_time_voltage_consumption(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """Loop-voltage and flux-consumption panels."""
    return render_panels(model, ax=ax, show=show, **style)


@_panel_renderer(
    domain="equilibrium",
    subject="equilibrium",
    view="time",
    quantity="virial",
    description="Virial-estimate equilibrium quantities against the reconstruction.",
    ids=("equilibrium", "magnetics"),
    required_paths=("equilibrium.time",),
)
def equilibrium_time_virial(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """Virial-estimate equilibrium quantities against the reconstruction."""
    return render_panels(model, ax=ax, show=show, **style)


@_panel_renderer(
    domain="electromagnetics",
    subject="current",
    view="overview",
    quantity="",
    description="Plasma, PF coil and eddy current panels on a shared time axis.",
    ids=("magnetics", "pf_active", "pf_passive"),
    required_paths=("magnetics.ip.0.data",),
)
def current_overview(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """Plasma, PF coil and eddy current panels on a shared time axis."""
    return render_panels(model, ax=ax, show=show, **style)


@_panel_renderer(
    domain="electromagnetics",
    subject="current",
    view="overview",
    quantity="reconstruction",
    description=(
        "Measured I_p with the reconstructed I_p of every equilibrium slice by "
        "convergence, PF coil currents and eddy currents, in kA."
    ),
    ids=("magnetics", "pf_active", "pf_passive", "equilibrium"),
    required_paths=(
        "magnetics.ip.0.data",
        "pf_active.coil.{i}.current.data",
        "pf_passive.time",
        "pf_passive.loop.{i}.current",
    ),
    # Without an equilibrium the top panel is the measured current alone.
    optional_paths=("equilibrium.time_slice.{i}.global_quantities.ip",),
)
def current_overview_reconstruction(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """Plasma, PF and eddy currents in kA, with every reconstructed slice's I_p.

    Parameters
    ----------
    model : Panels
        The three stacked time histories the adapter built.
    ax : sequence of Axes, optional
        Three axes to draw into; a new figure when omitted.
    show : bool
        Show the figure as well as returning it.

    Interpretation
    --------------
    The three currents that set the poloidal field of a VEST discharge, on
    one time axis.  The top panel is the Rogowski plasma current with, as
    markers at each slice's time, the plasma current the equilibrium
    reconstruction fitted: filled where the solver's evidence says the slice
    converged, a cross where it says it did not, hollow where no evidence was
    stored.  A marker on the trace says the reconstruction matched the
    measured current; one off it, or a cross, says that slice should not be
    read further.  The middle panel is each PF coil's current as stored, per
    turn.  The bottom panel is the current induced in the vessel and passive
    structure: their total strong against the left axis, and every loop faint
    against a right-hand axis of its own, since one loop carries about a
    hundredth of the total and would otherwise vanish onto zero.  In the
    Matplotlib figure the two axes put their zero at the same height whenever
    both ranges straddle it, so a loop and the total read above or below it
    the same way; their scales differ.  Without an equilibrium the top panel
    is the measured current alone.

    Options
    -------
    ``orientation=`` signs the plasma-current panel as
    ``plasma_current_time`` does: the default draws the measured current
    positive and the reconstructed points follow the same sign;
    ``"canonical"`` keeps the stored sign.  ``time_range=`` cuts all three
    panels to a window and makes it the shared axis; without it the axis
    spans the discharge -- from the first PF coil or plasma current above a
    tenth of its peak to the last, with a 5 % margin each side -- rather
    than the whole record.

    Under a presentation format the figure is drawn at most 6.5 in wide (a
    column beside a cross-section on a slide), with each panel's legend in
    the corner a discharge leaves empty, at half the format's type size
    (never below 7 pt), and the title centred over the time axis;
    ``figsize=`` or ``ax=`` take the canvas over.

    Convention
    ----------
    Currents are in kA.  The PF panel is the stored coil current, per turn
    (``pf_coil_time_current_turns`` multiplies it by the turns).  The PF and
    eddy panels keep the IMAS sign; only the plasma
    current is re-signed for display, and the figure title says so when it is.

    Limitations
    -----------
    The eddy currents are a circuit-model solution (``pf_passive`` from
    ``vaft.omas.compute_eddy_currents``), not a measurement.  Convergence is
    the solver's own evidence as ``vaft.validation.equilibrium.
    verify_convergence`` reads it; a converged slice can still fit the
    magnetics poorly, which ``equilibrium_overview_fit_quality`` shows.  PF
    coils that carry no current at all in the shot are not drawn;
    ``pf_coil_time_current`` draws every coil.  A loop sample that is not
    finite is left out of the total at that time, and the total is missing
    only where no loop is finite.  The 6.5 in column keeps the format's type
    size, so a ``poster`` figure is tall and narrow; pass ``figsize=`` there.

    See Also
    --------
    current_overview : the same three currents in A, one trace per coil and the eddy total.
    equilibrium_overview_convergence : the convergence evidence behind the markers.
    passive_structure_time_current : the eddy current alone, or selected loops.
    """
    return render_panels(model, ax=ax, show=show, **style)


@_panel_renderer(
    domain="core_profiles",
    subject="core_profiles",
    view="time",
    quantity="volume_averaged",
    description="Volume-averaged core quantity panels on a shared time axis.",
    ids=("core_profiles",),
    required_paths=("core_profiles.time",),
)
def core_profiles_time_volume_averaged(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """Volume-averaged core quantity panels on a shared time axis."""
    return render_panels(model, ax=ax, show=show, **style)


@_panel_renderer(
    domain="spectrometer_uv",
    subject="spectrometer_uv",
    view="time",
    quantity="impurity",
    description="Impurity line-intensity panels against plasma current.",
    ids=("spectrometer_uv", "magnetics"),
    required_paths=("spectrometer_uv.time",),
)
def spectrometer_uv_time_impurity(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """Impurity line-intensity panels against plasma current."""
    return render_panels(model, ax=ax, show=show, **style)


@_panel_renderer(
    domain="magnetics",
    subject="diagnostics",
    view="overview",
    quantity="",
    description=(
        "Time histories of every diagnostic subject, one panel each; a "
        "diagnostic absent from the input is left out and the grid shrinks "
        "(issue #476), and members= picks the panels by name (issue #482). "
        "Channels the source flagged invalid are excluded by default."
    ),
    ids=("magnetics", "interferometer", "thomson_scattering", "charge_exchange",
         "spectrometer_uv", "barometry", "soft_x_rays"),
    required_paths=(),
)
def diagnostics_overview(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """Fixed-shape time overview across the diagnostic subjects."""
    return render_panels(model, ax=ax, show=show, **style)


@_panel_renderer(
    domain="diagnostics", subject="kinetic", view="overview", quantity="profiles",
    description="Local n_e, T_e, T_i and V_phi from compatible diagnostics and core-profile fits.",
    ids=("thomson_scattering", "charge_exchange", "langmuir_probes", "core_profiles", "equilibrium"),
    required_paths=(),
)
def kinetic_overview_profiles(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """Four cross-diagnostic kinetic profile panels."""
    style.setdefault("figsize", (14.0, 7.0))
    return render_panels(model, ax=ax, show=show, **style)


#: Below this canvas width [in] a legend beside each panel leaves the panels no
#: room, so the legends go inside them.
_KINETIC_STATE_OUTSIDE_LEGEND_MIN_WIDTH_IN = 6.0
#: ``layout="stages"`` without a format: inches per stage column.
_KINETIC_STAGE_COLUMN_IN = 1.9
#: The narrowest canvas ``layout="stages"`` is drawn on [in]; a narrower one is refused.
_KINETIC_STAGES_MIN_WIDTH_IN = 8.0
#: Its column titles (the stage names) against the format's title size.
_KINETIC_STAGE_TITLE_SCALE = 0.8
#: Its row legends against the format's base type size.
_KINETIC_STAGE_LEGEND_SCALE = 0.55


def _kinetic_stage_legend_pt(axis: Any) -> float:
    """The row legends' type: a fraction of the axis-label size the format drew with."""
    from ..style import LEGEND_MIN_PT

    return max(LEGEND_MIN_PT, _KINETIC_STAGE_LEGEND_SCALE * float(axis.xaxis.label.get_fontsize()))


@_panel_renderer(
    domain="core_profiles", subject="kinetic", view="overview", quantity="state",
    description=(
        "One matched kinetic state in four panels -- pressure, density, temperature and Z_eff "
        "against rho_tor_norm -- from stored core_profiles, the equilibrium of the same time and "
        "the Thomson channels mapped through it, each trace labelled by its recorded evidence role."
    ),
    ids=("core_profiles", "equilibrium", "thomson_scattering"),
    required_paths=(
        "core_profiles.profiles_1d.{i}.grid.rho_tor_norm",
        "core_profiles.profiles_1d.{i}.electrons.density",
        "core_profiles.profiles_1d.{i}.electrons.temperature",
    ),
    optional_paths=(
        "equilibrium.time_slice.{i}.profiles_1d.pressure",
        "core_profiles.profiles_1d.{i}.t_i_average",
        "core_profiles.profiles_1d.{i}.pressure_ion_total",
        "core_profiles.profiles_1d.{i}.ion.{j}.density",
        "core_profiles.profiles_1d.{i}.ion.{j}.pressure",
        "core_profiles.profiles_1d.{i}.ion.{j}.temperature_fit.parameters",
        "core_profiles.profiles_1d.{i}.zeff",
        "core_profiles.profiles_1d.{i}.zeff_fit.parameters",
        "core_profiles.global_quantities.z_eff_resistive",
        "thomson_scattering.channel.{i}.n_e.data",
        "thomson_scattering.channel.{i}.t_e.data",
    ),
)
def kinetic_overview_state(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """One matched kinetic state: pressure, density, temperature and Z_eff panels.

    Interpretation
    --------------
    The four views of a single selected kinetic state, on one radial
    coordinate.  Pressure compares the equilibrium pressure with the electron
    and ion pressures stored in core_profiles and their sum; density shows the
    electron, main-ion and charged impurity-ion densities; temperature the
    electron and ion temperatures; the last panel the effective charge with
    its stored resistive value or the recorded composition target as a
    reference.  Thomson channels are mapped from their own (R, Z) through the
    selected equilibrium and drawn with their 1 sigma errors; where no
    channel lies, every profile is extrapolated.  Each legend entry names the role its quantity's provenance
    record states -- measurement, fit, assumed, inferred -- and the plot
    derives two more from the records: Thomson points are the fit input of
    fitted profiles, and the Thomson pressure is independent validation of a
    magnetics-only equilibrium but fit input of an electron-kinetic one.
    p_e + p_i is labelled a closure identity when T_i was inferred by
    partitioning the equilibrium pressure, because it then equals p_eq by
    construction and is no agreement test.  A stored impurity pressure is
    drawn as the part of p_i it is (p_i is the total over every ion), never
    added to the sum again.  What the records say was assumed -- T_i = T_e,
    n_C = n_O, a preset Z_eff target -- is listed under the title, and the
    resistive (Romero) Z_eff a composition was closed on, with its sigma, on
    an "Inferred" line below it.

    The figure can also be read as the inference chain that built the state:
    Thomson and equilibrium data (1), the n_e and T_e fits (2), T_i (3), the
    Z_eff reference such as Romero's resistive estimate (4), the impurity
    density (5), the main-ion density (6), the Z_eff profile (7) and the
    pressure closure (8).  The stage of a trace is fixed by its quantity, not
    by the data, so a state built in another order is drawn as stored.

    Options
    -------
    ``time=`` picks the core_profiles slice nearest that time, refused when
    it is more than one core_profiles step away, and the equilibrium slice
    nearest the core slice, refused when more than one equilibrium step away.
    Each Thomson signal takes its sample nearest the core slice, left empty
    when more than one Thomson sampling step away.  ``equilibrium_occurrence=``
    states which equilibrium occurrence the input carries; it is refused when
    the ion-temperature record names another, and shown as unverified when no
    record names one.  ``coordinate=`` draws against the stored toroidal-flux
    radius (refused when it is the sqrt(psi_N) proxy, never relabelled) or
    the normalized poloidal flux.  ``layout=`` arranges the same four panels
    as a 2 x 2 grid or a 4 x 1 stack; ``format=`` and ``theme=`` size and
    style the figure.  ``stage=`` (1-8) draws the chain up to that stage,
    every trace as in the full figure and every axis on the full figure's
    limits, so the data scale does not jump between the images of a
    procedure -- one per stage, from a loop over ``stage=k``; each legend
    names only what its stage draws, so the layout may shift.
    ``animation=True`` walks the eight stages (``stage=[...]`` picks some) at
    the selected ``time=`` as one movie.  ``layout="stages"`` draws the four
    quantities as rows and one column per stage of ``stages=`` (default 1,
    2, 4, 5, 7, 8), each the cumulative figure at that stage, with one
    legend of symbols per row; it is sized for ``format="slide"``, refused
    on a canvas narrower than 8 inches and with ``backend="plotly"`` (its row
    legends live in cells of their own), and cannot be animated.

    Limitations
    -----------
    Nothing is computed beyond presentation: ion densities, T_i and Z_eff are
    what the stage stored, and by design no uncertainty band is drawn on p_eq,
    p_i, T_i, the ion densities or Z_eff -- the contract carries none for
    them.  The Thomson pressure error assumes independent n_e and T_e errors.
    A quantity without a provenance record is labelled "stored" (a Thomson
    channel "measured"), not guessed; a record in no known grammar is
    refused.  Non-finite T_i, p_i and Z_eff points stay empty.  On a canvas
    narrower than 6 inches the legends move inside the panels and may cover
    data.  The stages layout's legends name symbols only; the roles are the
    single figure's to state.

    See Also
    --------
    kinetic_overview_profiles : local Thomson/CX points and the core-profile fits.
    core_profiles_profile_zeff : the stored Z_eff alone, labelled by its origin.
    """
    from ..presentation import FORMATS

    if not isinstance(model, Panels):
        raise TypeError(
            f"expected a vaft.plot.models.Panels; got {type(model).__name__}. "
            "Adapters such as vaft.omas.plot_* build the model from data objects."
        )
    stages = getattr(model.models[0], "metadata", {}).get("layout") == "stages"
    fmt = FORMATS.get(style.get("format")) if isinstance(style.get("format"), str) else None
    if fmt is not None and fmt.width_in < _KINETIC_STATE_OUTSIDE_LEGEND_MIN_WIDTH_IN and model.member_styles:
        inside = {"legend_placement": {"loc": "best", "fontsize_scale": 0.58}}
        model = replace(model, member_styles=tuple(
            {**dict(m), **inside} if dict(m).get("legend", True) is not False else dict(m)
            for m in model.member_styles), suptitle=model.suptitle.replace(" (", "\n(", 1))
    if stages and ax is None:
        width = fmt.width_in if fmt is not None else (style["figsize"][0] if style.get("figsize") else None)
        if width is not None and width < _KINETIC_STAGES_MIN_WIDTH_IN:
            raise ValueError(
                f"layout='stages' needs a canvas at least {_KINETIC_STAGES_MIN_WIDTH_IN:g} in wide for "
                f"{model.ncols - 1} stage columns and their legends; this one is {width:g} in -- use "
                "format='slide' (or 'poster'), or fewer stages=, or layout='grid' with stage="
            )
    if stages and fmt is None and ax is None and style.get("figsize") is None:
        # No format: a canvas as wide as its columns, not the 6.5-inch screen
        # format a 2 x 2 grid is drawn on (format="slide" for a slide).
        style["figsize"] = (_KINETIC_STAGE_COLUMN_IN * model.ncols + 1.0, 7.5)
    # Shown once the layout below is done.
    deferred = ax is None
    figure, axes = render_panels(model, ax=ax, show=show and not deferred, **style)
    grid = np.asarray(axes, dtype=object)
    if stages and grid.ndim == 2:
        # Narrow columns: the radius is marked at its ends only, labelled once
        # under the first column; every column of a row shares the full
        # figure's y range, so the first carries the row's label and ticks.
        # The last column holds each row's legend, the symbols of the row's
        # last stage (the roles are the single figure's to state).
        hosts, data = grid[:, -1], grid[:, :-1]
        legend_pt = _kinetic_stage_legend_pt(data[-1, 0])
        for axis in data.ravel():
            axis.set_xticks((0.0, 1.0), ("0", "1"))
        for axis in data[-1, 1:]:
            axis.set_xlabel("")
        for axis in data[:, 1:].ravel():
            axis.tick_params(labelleft=False)
            axis.set_ylabel("")
        for host, source in zip(hosts, data[:, -1]):
            handles, labels = source.get_legend_handles_labels()
            if handles:
                # Two columns past five symbols: a row is short, the cell wide enough.
                host.legend(handles, labels, loc="center left", frameon=False, borderaxespad=0.0,
                            fontsize=legend_pt, labelspacing=0.2, handlelength=1.4, handletextpad=0.4,
                            ncols=1 if len(handles) <= 5 else 2, columnspacing=0.8)
        for axis in data[0]:
            axis.title.set_fontsize(axis.title.get_fontsize() * _KINETIC_STAGE_TITLE_SCALE)
        for axis in data[:, 0]:
            # A row is short: the unit goes under the symbol, in smaller type.
            label = axis.yaxis.label
            label.set_text(label.get_text().replace(" [", "\n[", 1))
            label.set_fontsize(label.get_fontsize() * _KINETIC_STAGE_TITLE_SCALE)
        if ax is None:
            # Laid out again for what changed above, with the format's padding.
            from ..style import finalize

            finalize(figure, grid, show=False, tight_layout=True, pad=_kinetic_pad(style, ax),
                         gap=_kinetic_gap(style, ax))
        if show:
            plt.show()
    else:
        if model.ncols > 1:
            # The legends stand beside the panels, so a grid's axes are narrow:
            # three ticks across the normalized radius keep their labels apart.
            for axis in grid.ravel():
                axis.locator_params(axis="x", nbins=3)
        if ax is None:
            # A legend hung beside its axes moves with it, so one layout pass
            # leaves it where the axes were: laid out again until it settles,
            # the column gap then holds the legend and the next y label.
            from ..style import finalize

            for _ in range(5):
                before = np.array([a.get_position().bounds for a in grid.ravel()])
                finalize(figure, grid, show=False, tight_layout=True, pad=_kinetic_pad(style, ax),
                         gap=_kinetic_gap(style, ax))
                if np.allclose(before, [a.get_position().bounds for a in grid.ravel()], atol=1e-4):
                    break
        if show and deferred:
            plt.show()
    return figure, axes


def _kinetic_format(style: Mapping[str, Any], ax: Any) -> Any:
    """The presentation format this render used, or ``None``."""
    from ..presentation import DEFAULT_FORMAT, FORMATS

    name = style.get("format")
    if name in (None, "", "none") and ax is None and style.get("figsize") is None:
        name = DEFAULT_FORMAT
    return FORMATS.get(name) if isinstance(name, str) else None


def _kinetic_pad(style: Mapping[str, Any], ax: Any) -> float | None:
    """The layout padding the presentation format of this render used, or ``None``."""
    fmt = _kinetic_format(style, ax)
    return None if fmt is None else fmt.outer_pad_pt / fmt.base_font_pt


def _kinetic_gap(style: Mapping[str, Any], ax: Any) -> float | None:
    """The space between panels the presentation format of this render used, or ``None``."""
    fmt = _kinetic_format(style, ax)
    return None if fmt is None else fmt.panel_gap_pt / fmt.base_font_pt


@_panel_renderer(
    domain="magnetics",
    subject="magnetics",
    view="overview",
    quantity="diagnostics",
    description="Shot diagnostic overview: current, field, flux and geometry panels.",
    ids=("magnetics", "pf_active", "tf", "equilibrium"),
    required_paths=("magnetics.ip.0.data",),
)
def magnetics_overview(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """Shot diagnostic overview panels."""
    return render_panels(model, ax=ax, show=show, **style)


@_panel_renderer(
    domain="magnetics", view="overview", quantity="",
    subject="impa",
    description="IMPA validation overview: raw voltages, compensated Bz and the 1/R position check.",
    ids=("magnetics", "tf"),
    required_paths=("magnetics.b_field_tor_probe.{i}.voltage.data",),
)
def impa_overview(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """IMPA validation overview panels."""
    return render_panels(model, ax=ax, show=show, **style)


@_panel_renderer(
    domain="magnetics",
    subject="limiter_current",
    view="time",
    quantity="",
    description="Lower-corner, upper-corner and midplane limiter currents in three panels.",
    ids=("magnetics",),
    required_paths=(
        "magnetics.shunt.{i}.voltage.data",
        "magnetics.shunt.{i}.resistance",
    ),
    optional_paths=(
        "magnetics.shunt.{i}.voltage.time",
        "magnetics.shunt.{i}.name",
        "magnetics.shunt.{i}.identifier",
    ),
)
def limiter_current_time(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """Lower-corner, upper-corner and midplane limiter-current histories."""
    return render_panels(model, ax=ax, show=show, **style)


_VACUUM_IDS = ("magnetics", "pf_active", "pf_passive")
#: The reconstructed vacuum current system is what these two validate, so the
#: coil and passive-loop currents are the hard requirement; which magnetic
#: observables are available varies by shot and is resolved by the adapter.
_VACUUM_REQUIRED = (
    "pf_active.coil.{i}.current.data",
    "pf_passive.loop.{i}.current",
)
_VACUUM_OPTIONAL = (
    "magnetics.b_field_pol_probe.{i}.field.data",
    "magnetics.flux_loop.{i}.flux.data",
)


@_panel_renderer(
    domain="pf_active",
    subject="startup_proxies",
    view="time",
    quantity="",
    description=(
        "Vacuum B_Z, loop voltage and decay index at one (R, Z) point against time "
        "(rz=), from the OH-coil onset to the plasma-current peak, every entry overlaid "
        "with its breakdown onset marked (issue #888)."
    ),
    ids=("pf_active", "pf_passive", "wall", "tf", "equilibrium", "magnetics", "spectrometer_uv"),
    required_paths=("pf_active.time", "pf_active.coil.{i}.current.data"),
    optional_paths=("pf_passive.loop.{i}.element.{j}.geometry.outline.r",),
)
def startup_proxies_time(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """Vacuum startup proxies at one point against time, shots overlaid."""
    return render_panels(model, ax=ax, show=show, **style)


@_panel_renderer(
    domain="magnetics",
    subject="magnetics",
    view="overview",
    quantity="vacuum",
    description=(
        "Measured, coil-only and coil+eddy synthetic magnetics per channel: "
        "the forward-modeled validation of an eddy-current reconstruction."
    ),
    ids=_VACUUM_IDS,
    required_paths=_VACUUM_REQUIRED,
    optional_paths=_VACUUM_OPTIONAL,
)
def magnetics_overview_vacuum(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """Measured against coil-only and coil+eddy synthetic vacuum magnetics."""
    return render_panels(model, ax=ax, show=show, **style)


@_panel_renderer(
    domain="magnetics",
    subject="magnetics",
    view="overview",
    quantity="plasma_residual",
    description=(
        "Residual of measured minus coil+eddy synthetic magnetics against the "
        "pre-plasma noise band, with the plasma-current and residual onsets."
    ),
    ids=_VACUUM_IDS,
    required_paths=_VACUUM_REQUIRED + ("magnetics.ip.{i}.data",),
    optional_paths=_VACUUM_OPTIONAL,
)
def magnetics_overview_plasma_residual(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """Plasma-signal residual left by the coil+eddy synthetic vacuum response."""
    return render_panels(model, ax=ax, show=show, **style)


@_panel_renderer(
    domain="magnetics",
    subject="magnetics",
    view="overview",
    quantity="vacuum_benchmark",
    description=(
        "Per-channel scores of the plasma-free vacuum benchmark (issue #190): eddy "
        "improvement against a zero reference, normalized residual and correlation, "
        "channels grouped and coloured by family, flagged probes hollow."
    ),
    # Every root the builder reads (recipes._VACUUM_BENCHMARK_ROOTS): the UV
    # lines and the summary cut the plasma-free interval, so a loader that
    # selects by ids must not drop them.
    ids=(
        "pf_active", "pf_passive", "magnetics", "em_coupling", "wall",
        "tf", "spectrometer_uv", "summary",
    ),
    required_paths=(
        "pf_active.time",
        "pf_active.coil.{i}.current.data",
        "pf_passive.loop.{i}.resistance",
    ),
    optional_paths=_VACUUM_OPTIONAL + ("magnetics.ip.{i}.data", "em_coupling.mutual_passive_active"),
)
def magnetics_overview_vacuum_benchmark(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """The vacuum benchmark's per-channel scores of one shot, channel by channel.

    Interpretation
    --------------
    The shot is run through :func:`vaft.validation.vacuum_benchmark.run_benchmark_case`
    -- the passive wall re-solved from the measured PF currents alone over the
    plasma-free stretch -- and each scored B probe and flux loop is one point
    per panel, at its position in the benchmark's order (the ``#`` column of
    :func:`magnetics_table_vacuum_benchmark`), coloured by family.  The top
    panel is the eddy improvement 1 - RMS(measured - (coil+eddy)) /
    RMS(measured - coil), what the wall model is worth on that channel, with
    a dashed line at zero where the wall term adds nothing; the middle panel the residual RMS as a fraction of the
    channel's swing; the bottom the correlation of measured with coil+eddy,
    which near 1 beside a large residual points at a gain rather than at the
    wall.  Read together they show which families and which individual
    channels the vacuum model reproduces and where it falls away.  A probe
    the benchmark flags as contradicting its own array is drawn hollow and
    named in the legend: scored, but a sensor finding kept out of the scored
    medians.  Excluded channels (too few usable samples) are not drawn; the
    title names them, with the window, coil drive and solver history the case
    was measured under.

    Options
    -------
    ``per_family=``, ``resistance_scale=`` and ``n_tau=`` are passed to the
    benchmark as in :func:`magnetics_table_vacuum_benchmark`: the channels per
    family, one global factor on every passive-loop resistance, and the wall
    time constants of solver history before the validation window opens.

    Limitations
    -----------
    The zero line is a reference, not a threshold: the benchmark states no
    acceptance bound and no verdict, and neither colour nor marker grades a
    channel.  The horizontal axis is a channel index, not a geometry; the
    table gives each index its channel name.  Scores from one shot's
    plasma-free stretch say nothing about the model with plasma, and a low
    improvement where the eddy term is a small share of the reading (the
    table's wall authority) is a rounding of the model's error, not a finding
    about the wall.

    See Also
    --------
    magnetics_table_vacuum_benchmark : the same scores with channel names and reasons.
    magnetics_table_vacuum_benchmark_aggregate : the benchmark across shots.
    magnetics_overview_vacuum : the measured, coil and coil+eddy waveforms behind the scores.
    """
    return render_panels(model, ax=ax, show=show, **style)


@_panel_renderer(
    domain="equilibrium", view="overview", quantity="analysis",
    subject="equilibrium",
    description=(
        "One equilibrium slice from one figure: poloidal flux with the LCFS "
        "and axis, pressure and q profiles, and the slice's global quantities."
    ),
    ids=("equilibrium", "wall"),
    required_paths=("equilibrium.time",),
)
def equilibrium_overview(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """Static summary of one representative equilibrium slice.

    Interpretation
    --------------
    A first look at one reconstruction in one figure: the poloidal flux with
    the boundary, axis and wall; the pressure, q and toroidal current-density
    profiles; the two Grad-Shafranov source terms p' and FF' that the solver
    actually fitted; and the slice's global quantities as text.  It is read to
    check that position, shape, profiles and globals are mutually plausible
    before any of them is used.  Without ``time=`` or ``time_slice=`` the slice
    is the one with the largest stored plasma volume (the middle usable slice
    when no volume is stored), and the title states which slice and why.

    Options
    -------
    ``time=`` snaps to the nearest stored slice and ``time_slice=`` names one;
    neither interpolates.  ``style=`` and ``units=`` act as in
    :func:`equilibrium_field_psi`; ``coordinate=`` sets the profiles' abscissa.

    Limitations
    -----------
    One slice does not describe a discharge.  A profile the slice does not
    store (an EFIT g-file stores no j_tor) is derived from it on a private copy
    and the panel says so.  The figure shows no goodness of fit: a
    plausible-looking slice may still fit its constraints poorly.

    See Also
    --------
    equilibrium_table_fit_quality : how well this slice fits its constraints.
    equilibrium_table_summary : the same global quantities as a table.
    """
    return render_panels(model, ax=ax, show=show, **style)


@_panel_renderer(
    domain="equilibrium", view="overview", quantity="histories",
    subject="equilibrium",
    description="Equilibrium global quantities against time: Ip, beta_p, li, q95.",
    ids=("equilibrium",),
    required_paths=("equilibrium.time",),
)
def equilibrium_overview_histories(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """The four equilibrium time histories the slice summary replaced."""
    return render_panels(model, ax=ax, show=show, **style)


@_panel_renderer(
    domain="equilibrium", subject="equilibrium", view="overview", quantity="profiles",
    description="Principal 1-D equilibrium profiles: pressure, toroidal current "
                "density and safety factor.",
    ids=("equilibrium",),
    required_paths=("equilibrium.time_slice.{i}.profiles_1d.psi",),
)
def equilibrium_overview_profiles(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """Pressure, current density and safety factor in one figure."""
    return render_panels(model, ax=ax, show=show, **style)


@_panel_renderer(
    domain="mhd_linear", subject="mhd_linear", view="overview", quantity="eigenfunction",
    description="The DCON eigenfunction of the least-stable mapped mode: displacement "
                "and normal perturbed field per poloidal harmonic.",
    ids=("mhd_linear",),
    required_paths=("mhd_linear.time_slice.{i}.toroidal_mode.{j}.plasma.grid.dim1",),
)
def mhd_linear_overview_eigenfunction(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """Displacement and normal perturbed field of the least-stable mode."""
    return render_panels(model, ax=ax, show=show, **style)


@_panel_renderer(
    domain="mhd_linear", subject="ntms", view="overview", quantity="delta_prime",
    description="RDCON/STRIDE rational surfaces on q(psi_N) and the classical tearing "
                "index Delta-prime of each surface.",
    ids=("ntms", "mhd_linear"),
    required_paths=(
        "ntms.time_slice.{i}.mode.{j}.m_pol",
        "ntms.time_slice.{i}.mode.{j}.deltaw.{k}.value",
        "mhd_linear.code.parameters",
    ),
)
def ntms_overview_delta_prime(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """Rational surfaces on q and the classical tearing index of each one.

    Interpretation
    --------------
    The top panel is the resistive solver's own safety factor with every
    ``q = m/n`` surface it matched across marked on it; the bottom panel is
    the real part of the diagonal tearing index ``Delta'`` of the same
    surfaces, at the same ``psi_N``, colour for colour.  A positive value is
    classical tearing *drive* at that surface under the thin-layer, single
    surface assumptions; the dashed line at zero is a reference, not a verdict.
    Read the two panels together: where surfaces crowd towards the edge, a
    value belongs to a layer that is not thin compared with its neighbours'
    spacing.

    Options
    -------
    ``time_slice=`` (default 0), ``solver=`` (``"rdcon"`` or ``"stride"``) and
    ``n_tor=`` select one resistive record when the ODS holds several; a
    selection that is still ambiguous raises.  The bottom panel's values
    often span decades of both signs: set its scale on the returned axes,
    ``axes[1].set_yscale("symlog", linthresh=1.0)``.

    Limitations
    -----------
    Only the diagonal is drawn: the off-diagonal coupling of the full matrix
    (kept in ``mhd_linear.code.parameters``) is what decides a coupled-mode
    answer, and a near-axis surface can carry a value many decades larger than
    the rest. No resolution check is made here -- compare two mapped runs.

    See Also
    --------
    ntms_time_delta_prime : the same diagonal against time, per surface.
    """
    import matplotlib.transforms as transforms

    figure, axes = render_panels(model, ax=ax, show=False, **style)
    bottom = np.ravel(axes)[-1]
    # The two half-planes stay labelled at the zero line whatever scale or
    # limits the caller sets afterwards (symlog is the usual one).
    limits = bottom.get_ylim()
    bottom.axhspan(0.0, 1e30, color="tab:red", alpha=0.06, zorder=0, linewidth=0)
    bottom.axhspan(-1e30, 0.0, color="tab:blue", alpha=0.05, zorder=0, linewidth=0)
    bottom.set_ylim(limits)
    blended = transforms.blended_transform_factory(bottom.transAxes, bottom.transData)
    bottom.annotate("$\\Delta' > 0$: unstable (tearing drive)", xy=(0.01, 0.0), xycoords=blended,
                    xytext=(0, 4), textcoords="offset points", va="bottom", fontsize=8, color="tab:red")
    bottom.annotate("$\\Delta' < 0$: stable", xy=(0.01, 0.0), xycoords=blended,
                    xytext=(0, -4), textcoords="offset points", va="top", fontsize=8, color="tab:blue")
    if show:
        import matplotlib.pyplot as plt

        plt.show()
    return figure, axes


_CONSTRAINT_IDS = ("equilibrium",)
_CONSTRAINT_SUBMITTED = (
    "equilibrium.time_slice.{i}.constraints.bpol_probe.{j}.measured",
)
_CONSTRAINT_OPTIONAL = (
    "equilibrium.time_slice.{i}.constraints.flux_loop.{j}.measured",
    "equilibrium.time_slice.{i}.constraints.pf_current.{j}.measured",
    "equilibrium.time_slice.{i}.constraints.ip.measured",
    "equilibrium.time_slice.{i}.constraints.diamagnetic_flux.measured",
    "equilibrium.time_slice.{i}.convergence.grad_shafranov_deviation_value",
    "equilibrium.time_slice.{i}.constraints.pressure.{j}.measured",
)


@_panel_renderer(
    domain="equilibrium",
    subject="equilibrium",
    view="overview",
    quantity="constraints",
    description=(
        "Magnetic constraints as submitted to EFIT, per family, with enabled, "
        "disabled and missing channels distinguished."
    ),
    ids=_CONSTRAINT_IDS,
    required_paths=_CONSTRAINT_SUBMITTED,
    optional_paths=_CONSTRAINT_OPTIONAL,
)
def equilibrium_overview_constraints(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """Magnetic constraints submitted to EFIT, by family and channel state."""
    return render_panels(model, ax=ax, show=show, **style)


@_panel_renderer(
    domain="equilibrium",
    subject="equilibrium",
    view="overview",
    quantity="constraint_coverage",
    description=(
        "Enabled, disabled and missing constraint channels per family across "
        "the reconstructed time slices."
    ),
    ids=_CONSTRAINT_IDS,
    required_paths=_CONSTRAINT_SUBMITTED,
    optional_paths=_CONSTRAINT_OPTIONAL,
)
def equilibrium_overview_constraint_coverage(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """Constraint channel coverage across the reconstructed time slices."""
    return render_panels(model, ax=ax, show=show, **style)


@_panel_renderer(
    domain="equilibrium",
    subject="equilibrium",
    view="overview",
    quantity="constraint_weights",
    description=(
        "Per constraint family: the stored uncertainty beside the one EFIT fitted "
        "against (k / weight), the weight, and the normalized residual (issue #952)."
    ),
    ids=_CONSTRAINT_IDS,
    required_paths=(
        "equilibrium.time_slice.{i}.constraints.bpol_probe.{j}.weight",
        "equilibrium.time_slice.{i}.constraints.bpol_probe.{j}.chi_squared",
    ),
    optional_paths=_CONSTRAINT_SUBMITTED + _CONSTRAINT_OPTIONAL,
)
def equilibrium_overview_constraint_weights(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """EFIT constraint uncertainties, weights and normalized residuals by family."""
    return render_panels(model, ax=ax, show=show, **style)


@_panel_renderer(
    domain="equilibrium",
    subject="equilibrium",
    view="overview",
    quantity="pressure_weight_scan",
    description=(
        "Reconstructions of one instant with the kinetic-pressure constraint weighted "
        "differently, entries labelled by the factor: p and q against psi_N, and beta_p, "
        "l_i and chi-square against the factor (issue #952)."
    ),
    ids=_CONSTRAINT_IDS,
    required_paths=(
        "equilibrium.time_slice.{i}.profiles_1d.psi",
        "equilibrium.time_slice.{i}.profiles_1d.pressure",
    ),
    optional_paths=(
        "equilibrium.time_slice.{i}.constraints.pressure.{j}.measured",
        "equilibrium.time_slice.{i}.profiles_1d.q",
        "equilibrium.time_slice.{i}.global_quantities.beta_pol",
    ),
)
def equilibrium_overview_pressure_weight_scan(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """A pressure-constraint weight scan, entries overlaid."""
    return render_panels(model, ax=ax, show=show, **style)


@_panel_renderer(
    domain="equilibrium",
    subject="equilibrium",
    view="overview",
    quantity="residuals",
    description=(
        "Measured-minus-reconstructed residuals by diagnostic family, with the "
        "solver's convergence context beside them rather than in place of them."
    ),
    ids=_CONSTRAINT_IDS,
    required_paths=(
        "equilibrium.time_slice.{i}.constraints.bpol_probe.{j}.reconstructed",
    ),
    optional_paths=_CONSTRAINT_SUBMITTED + _CONSTRAINT_OPTIONAL,
)
def equilibrium_overview_residuals(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """EFIT reconstruction residuals by diagnostic family."""
    return render_panels(model, ax=ax, show=show, **style)


@_panel_renderer(
    domain="equilibrium",
    subject="equilibrium",
    view="overview",
    quantity="fit_quality",
    description=(
        "EFIT goodness of fit: reduced chi-square against the degrees of freedom "
        "EFIT itself reports, which diagnostic family carries the chi-square, and "
        "residuals normalized by the uncertainty EFIT was given."
    ),
    ids=_CONSTRAINT_IDS,
    required_paths=(
        "equilibrium.time_slice.{i}.constraints.bpol_probe.{j}.chi_squared",
    ),
    optional_paths=_CONSTRAINT_SUBMITTED + _CONSTRAINT_OPTIONAL,
)
def equilibrium_overview_fit_quality(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """EFIT goodness of fit against the uncertainties it was given."""
    return render_panels(model, ax=ax, show=show, **style)


@_panel_renderer(
    domain="equilibrium",
    subject="equilibrium",
    view="overview",
    quantity="convergence",
    description=(
        "EFIT numerical convergence: final Grad-Shafranov error against the "
        "requested tolerance, iteration count against its cap, the error history "
        "where one was written, and EFIT's outputs checked against each other."
    ),
    ids=_CONSTRAINT_IDS,
    # Only a reconstructed slice is required. The convergence node is written by
    # the m-file mapper and the verdict by the a-file, so requiring either would
    # fail the whole EFIT stage over one absent optional artifact when the figure
    # can still draw iterations, self-consistency and what it does have. The
    # builder raises when *nothing* is available, which is the real failure.
    required_paths=("equilibrium.time_slice.{i}.time",),
    optional_paths=(
        "equilibrium.time_slice.{i}.convergence.grad_shafranov_deviation_value",
        "equilibrium.time_slice.{i}.convergence.iterations_n",
    )
    + _CONSTRAINT_SUBMITTED
    + _CONSTRAINT_OPTIONAL,
)
def equilibrium_overview_convergence(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """EFIT numerical-convergence and self-consistency overview."""
    return render_panels(model, ax=ax, show=show, **style)


@_panel_renderer(
    domain="equilibrium",
    subject="equilibrium",
    view="overview",
    quantity="verification",
    description=(
        "EFIT verification overview: measured and reconstructed constraints "
        "beside the reconstructed poloidal-flux map."
    ),
    ids=("equilibrium", "wall"),
    required_paths=(
        "equilibrium.time_slice.{i}.profiles_2d.0.psi",
        "equilibrium.time_slice.{i}.constraints.bpol_probe.{j}.measured",
    ),
    optional_paths=(
        "equilibrium.time_slice.{i}.constraints.flux_loop.{j}.measured",
        "equilibrium.time_slice.{i}.constraints.pf_current.{j}.measured",
        "equilibrium.time_slice.{i}.constraints.ip.measured",
        "equilibrium.time_slice.{i}.constraints.diamagnetic_flux.measured",
    ),
)
def equilibrium_overview_verification(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """Measured-versus-reconstructed EFIT constraints and poloidal flux."""
    return render_panels(
        model,
        ax=ax,
        show=show,
        # The format sizes it like any composite; only format="legacy" keeps
        # the fixed 13 x 10 in canvas.
        figsize=style.pop("figsize", (13.0, 10.0) if style.get("format") == "legacy" else None),
        **style,
    )


@_panel_renderer(
    domain="soft_x_rays",
    subject="soft_x_rays",
    view="overview",
    quantity="channels",
    description="Soft X-ray overview: lines of sight, signals and channel pattern.",
    ids=("soft_x_rays", "wall"),
    required_paths=("soft_x_rays.channel.{i}.brightness.data",),
    optional_paths=("soft_x_rays.channel.{i}.power.data",),
)
def soft_x_rays_overview(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """Soft X-ray overview panels."""
    return render_panels(model, ax=ax, show=show, **style)


@_panel_renderer(
    domain="interferometer", view="overview", quantity="channels",
    subject="interferometer",
    description="Interferometer overview: line density history and spectrogram.",
    ids=("interferometer",),
    required_paths=("interferometer.channel.{i}.n_e_line.data",),
)
def interferometer_overview(
    model: Panels, *, ax: Any = None, show: bool = False, **style: Any
) -> tuple[Figure, np.ndarray]:
    """Interferometer overview panels."""
    return render_panels(model, ax=ax, show=show, **style)
