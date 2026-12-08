"""Canonical ``<domain>_geometry_<quantity>`` renderers.

VAFT draws machine and diagnostic geometry from
:class:`~vaft.plot.models.GeometryLayers` rather than delegating to OMAS's
``ODS.plot_*_overlay`` methods, so the same renderer serves ODS, IMAS, database
and file-backed inputs.  The ``machine`` domain covers composed views that span
several IDS.
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ..models import Geometry3DLayers, GeometryLayer, GeometryLayers
from ..registry import renderer
from ..intent import active_theme
from ..presentation import presented, resolve_style
from ..style import apply_legend, finalize, resolve_axes

__all__ = [
    "charge_exchange_geometry_poloidal",
    "coil_3d_geometry3d",
    "coil_3d_geometry_topview",
    "draw_geometry_layer",
    "finite_runs",
    "equilibrium_geometry_boundary",
    "equilibrium_geometry_topview",
    "machine_geometry3d",
    "machine_geometry_poloidal",
    "machine_geometry_topview",
    "nbi_geometry_topview",
    "magnetics_geometry_poloidal",
    "passive_structure_geometry_poloidal",
    "passive_structure_geometry_wall_mode",
    "pf_plasma_geometry_poloidal",
    "pf_coil_geometry_poloidal",
    "render_geometry_3d_layers",
    "render_geometry_layers",
    "soft_x_rays_geometry_3d",
    "soft_x_rays_geometry_lines_of_sight",
    "soft_x_rays_geometry_topview",
    "thomson_scattering_geometry_poloidal",
    "wall_geometry_poloidal",
    "mhd_linear_geometry_island",
]

_DEFAULT_FIGSIZE = (6.0, 7.0)


def draw_geometry_layer(
    axes: Axes, layer: GeometryLayer, **defaults: Any
) -> None:
    """Draw one :class:`GeometryLayer` into ``axes``.

    ``defaults`` are applied to every layer; the layer's own ``style`` wins.
    """
    options = resolve_style({**defaults, **layer.style})
    r, z = layer.r, layer.z
    if layer.kind == "text":
        # An annotation names what is drawn beside it; legend keys are for
        # layers, so ``label`` is the text and never a legend entry.
        options = {k: v for k, v in options.items() if k not in ("label", "lw", "linewidth", "marker")}
        options.setdefault("fontsize", "x-small")
        options.setdefault("ha", "center")
        options.setdefault("va", "center")
        axes.annotate(layer.label, (float(r[0]), float(z[0])), **options)
        return
    if layer.label:
        options.setdefault("label", layer.label)
    if layer.kind == "points":
        options.setdefault("linestyle", "none")
        options.setdefault("marker", "o")
        if active_theme() is not None:
            # Every point is a sensor; a theme's markevery thins traces, not these.
            options.setdefault("markevery", 1)
        axes.plot(r, z, **options)
        return
    if layer.kind == "polygon" and r.size and (r[0] != r[-1] or z[0] != z[-1]):
        r = np.concatenate([r, r[:1]])
        z = np.concatenate([z, z[:1]])
    runs = finite_runs(r, z)
    if runs is not None:
        _draw_runs(axes, runs, options)
        return
    axes.plot(r, z, **options)


def finite_runs(r: Any, z: Any) -> list[np.ndarray] | None:
    """The finite stretches of a polyline, or ``None`` when it has no gap.

    A layer marks a break with a non-finite sample: the camera
    overlays set a sample that is behind the camera or outside the lens model
    to NaN.  Each run is an ``(n, 2)`` array of consecutive finite samples;
    a lone finite sample between two gaps is no segment and is dropped.
    """
    r = np.asarray(r, dtype=float).ravel()
    z = np.asarray(z, dtype=float).ravel()
    finite = np.isfinite(r) & np.isfinite(z)
    if finite.all():
        return None
    edges = np.flatnonzero(np.diff(np.concatenate([[0], finite.astype(np.int8), [0]])))
    return [
        np.column_stack([r[start:stop], z[start:stop]])
        for start, stop in zip(edges[::2], edges[1::2])
        if stop - start >= 2
    ]


#: Line2D keywords that a :class:`~matplotlib.collections.LineCollection`
#: has no counterpart for; markers are drawn separately.
_MARKER_KEYS = ("marker", "markersize", "ms", "markevery", "markerfacecolor", "mfc",
                "markeredgecolor", "mec", "markeredgewidth", "mew", "fillstyle", "drawstyle", "ds")


def _draw_runs(axes: Axes, runs: list[np.ndarray], options: dict[str, Any]) -> None:
    """Draw ``runs`` as explicit segments, never one path across their gaps.

    Matplotlib breaks a ``Line2D`` at NaN, but only while the NaN is still in
    the line's data: anything that rewrites that data after ``plot`` -- a
    third-party ``xlim_changed`` hook that crops each line to the view, which
    a Jupyter startup script can install -- joins the runs with
    straight segments.  A ``LineCollection`` holds each run as its own path.
    """
    from matplotlib.collections import LineCollection

    options = dict(options)
    marker = {key: options.pop(key) for key in _MARKER_KEYS if key in options}
    if options.get("color") is None and options.get("c") is None:
        options["color"] = axes._get_lines.get_next_color()
    kwargs: dict[str, Any] = {}
    for key, value in options.items():
        name = {"c": "color", "lw": "linewidth", "ls": "linestyle",
                "solid_capstyle": "capstyle", "solid_joinstyle": "joinstyle"}.get(key, key)
        if name in ("dash_capstyle", "dash_joinstyle"):
            continue
        kwargs[name] = value
    if kwargs.get("linestyle") in ("none", "None", "", " "):
        kwargs.pop("linestyle")
        kwargs["linewidth"] = 0.0
    collection = LineCollection(runs, **kwargs)
    axes.add_collection(collection, autolim=True)
    # Autoscale lazily, as ``plot`` does, so a later set_xlim still wins.
    request = getattr(axes, "_request_autoscale_view", None)
    request() if request is not None else axes.autoscale_view()
    if marker.get("marker") not in (None, "", "none", "None") and runs:
        points = np.concatenate(runs)
        extra = {"zorder": kwargs["zorder"]} if "zorder" in kwargs else {}
        axes.plot(points[:, 0], points[:, 1], linestyle="none", color=kwargs.get("color"), **extra, **marker)


def _entry_colors(model: GeometryLayers) -> dict[str, Any]:
    """One colour per entry when a view draws several, else no colouring.

    Cycled from the active style so a geometry overlay matches the line and
    profile overlays beside it: one colour per machine, whatever its parts.
    """
    entries = list(dict.fromkeys(layer.entry for layer in model.layers if layer.entry))
    if len(entries) < 2:
        return {}
    colors = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
    if not colors:
        return {}
    return {entry: colors[index % len(colors)] for index, entry in enumerate(entries)}


@presented(default_figsize=_DEFAULT_FIGSIZE)
def render_geometry_layers(
    model: GeometryLayers,
    *,
    ax: Axes | None = None,
    show: bool = False,
    figsize: tuple[float, float] | None = None,
    legend: bool | None = None,
    grid: bool = True,
    format: str | None = None,
    theme: str | None = None,
    **style: Any,
) -> tuple[Figure, Axes]:
    """Draw a :class:`GeometryLayers` stack into one equal-aspect axes.

    Keyword styling is applied as a default for every layer; a layer's own
    ``style`` mapping takes precedence.
    """
    if not isinstance(model, GeometryLayers):
        raise TypeError(
            f"expected a vaft.plot.models.GeometryLayers; got {type(model).__name__}. "
            "Adapters such as vaft.omas.plot_* build the model from data objects."
        )
    figure, axes = resolve_axes(ax, figsize=figsize or _DEFAULT_FIGSIZE)

    palette = _entry_colors(model)
    labelled = False
    for layer in model.layers:
        defaults = dict(style)
        if layer.entry in palette:
            # A default, not an override: a layer that names its own colour --
            # any single-input view -- still keeps it.
            defaults.setdefault("color", palette[layer.entry])
        draw_geometry_layer(axes, layer, **defaults)
        labelled = labelled or bool(layer.label and layer.kind != "text")

    axes.set_xlabel(model.x_label)
    axes.set_ylabel(model.y_label)
    if model.title:
        axes.set_title(model.title)
    if model.aspect_equal:
        axes.set_aspect("equal", adjustable="box")
    if grid:
        axes.grid(True, alpha=0.25)
    # Room above and below what is drawn, so the outermost parts and their
    # annotations do not sit on the frame.
    low, high = axes.get_ylim()
    pad = 0.06 * (high - low)
    axes.set_ylim(low - pad, high + pad)
    if model.legend and labelled:
        # Through the shared policy rather than straight to `axes.legend`: a
        # view with more layers than `LEGEND_MAX_ENTRIES` -- 40 soft X-ray
        # sight lines, 10 PF coils -- otherwise draws a legend that covers the
        # drawing it is labelling. `lone_entry` keeps the legend a
        # single named layer still earns.
        apply_legend(axes, legend=legend, lone_entry=True)
    return finalize(figure, axes, show=show, tight_layout=ax is None)


def _geometry_renderer(*, domain: str, subject: str, quantity: str, description: str,
                       ids: tuple[str, ...], required_paths: tuple[str, ...],
                       optional_paths: tuple[str, ...] = ()):
    return renderer(
        domain=domain, subject=subject, view="geometry", quantity=quantity,
        model=GeometryLayers, description=description, ids=ids,
        required_paths=required_paths, optional_paths=optional_paths,
    )


@_geometry_renderer(
    domain="pf_active", quantity="poloidal",
    subject="pf_coil",
    description="PF coil cross-sections in the poloidal plane: every element "
                "of every coil, as the rectangle or outline the IDS stores.",
    ids=("pf_active",),
    required_paths=("pf_active.coil.{i}.element.{j}.geometry.geometry_type",),
    optional_paths=("pf_active.coil.{i}.name",
                    "pf_active.coil.{i}.element.{j}.geometry.rectangle.r",
                    "pf_active.coil.{i}.element.{j}.geometry.outline.r"),
)
def pf_coil_geometry_poloidal(
    model: GeometryLayers, *, ax: Axes | None = None, show: bool = False, **style: Any
) -> tuple[Figure, Axes]:
    """PF coil outlines in the poloidal plane."""
    return render_geometry_layers(model, ax=ax, show=show, **style)


@_geometry_renderer(
    domain="pf_passive", quantity="poloidal",
    subject="passive_structure",
    description="Passive conducting structure in the poloidal plane: every loop "
                "element, drawn as one structure rather than one object per loop.",
    ids=("pf_passive",),
    required_paths=("pf_passive.loop.{i}.element.{j}.geometry.geometry_type",),
    optional_paths=("pf_passive.loop.{i}.name",
                    "pf_passive.loop.{i}.element.{j}.geometry.rectangle.r",
                    "pf_passive.loop.{i}.element.{j}.geometry.outline.r"),
)
def passive_structure_geometry_poloidal(
    model: GeometryLayers, *, ax: Axes | None = None, show: bool = False, **style: Any
) -> tuple[Figure, Axes]:
    """Passive conducting-structure loop outlines in the poloidal plane."""
    return render_geometry_layers(model, ax=ax, show=show, **style)


@_geometry_renderer(
    domain="machine", quantity="wall_mode",
    subject="passive_structure",
    description="One eigenmode of the passive wall: every loop of the chosen "
                "segment coloured by its signed relative current, the rest grey "
                "(vaft #473; the reduced-wall contract, vfit #8).",
    ids=("pf_active", "pf_passive", "em_coupling"),
    required_paths=("pf_passive.loop.{i}.element.{j}.geometry.geometry_type",
                    "pf_passive.loop.{i}.resistance",
                    "pf_active.coil.{i}.element.{j}.geometry.geometry_type"),
    optional_paths=("pf_passive.loop.{i}.name",
                    "em_coupling.mutual_passive_passive"),
)
def passive_structure_geometry_wall_mode(
    model: GeometryLayers, *, ax: Axes | None = None, show: bool = False, **style: Any
) -> tuple[Figure, Axes]:
    """A wall eigenmode's current pattern on the passive structure."""
    return render_geometry_layers(model, ax=ax, show=show, **style)


@_geometry_renderer(
    domain="machine", quantity="poloidal",
    subject="pf_plasma",
    description="The plasma current as pf_plasma elements (filaments or a grid of "
                "current elements), each coloured by its signed current at one instant.",
    ids=("pf_plasma", "wall"),
    required_paths=("pf_plasma.element.{i}.geometry.geometry_type",
                    "pf_plasma.element.{i}.current"),
    optional_paths=("pf_plasma.element.{i}.geometry.rectangle.r",
                    "pf_plasma.element.{i}.geometry.outline.r",
                    "wall.description_2d.{i}.limiter.unit.{j}.outline.r"),
)
def pf_plasma_geometry_poloidal(
    model: GeometryLayers, *, ax: Axes | None = None, show: bool = False, **style: Any
) -> tuple[Figure, Axes]:
    """Plasma-current elements in the poloidal plane, coloured by current."""
    return render_geometry_layers(model, ax=ax, show=show, **style)


@_geometry_renderer(
    domain="magnetics", quantity="poloidal",
    subject="magnetics",
    description="Flux-loop and B-field-probe positions in the poloidal plane.",
    ids=("magnetics",),
    required_paths=(),
    optional_paths=("magnetics.flux_loop.{i}.position.0.r",
                    "magnetics.flux_loop.{i}.position.0.z",
                    "magnetics.b_field_pol_probe.{i}.position.r",
                    "magnetics.b_field_pol_probe.{i}.position.z"),
)
def magnetics_geometry_poloidal(
    model: GeometryLayers, *, ax: Axes | None = None, show: bool = False, **style: Any
) -> tuple[Figure, Axes]:
    """Flux-loop and B-field-probe positions in the poloidal plane."""
    return render_geometry_layers(model, ax=ax, show=show, **style)


@_geometry_renderer(
    domain="wall", quantity="poloidal",
    subject="wall",
    description="First-wall and limiter outline in the poloidal plane.",
    ids=("wall",),
    required_paths=("wall.description_2d.{i}.limiter.unit.{j}.outline.r",
                    "wall.description_2d.{i}.limiter.unit.{j}.outline.z"),
)
def wall_geometry_poloidal(
    model: GeometryLayers, *, ax: Axes | None = None, show: bool = False, **style: Any
) -> tuple[Figure, Axes]:
    """First-wall and limiter outline in the poloidal plane."""
    return render_geometry_layers(model, ax=ax, show=show, **style)


@_geometry_renderer(
    domain="equilibrium", quantity="boundary",
    subject="equilibrium",
    description="Last-closed-flux-surface outline in the poloidal plane.",
    ids=("equilibrium",),
    required_paths=("equilibrium.time_slice.{i}.boundary.outline.r",
                    "equilibrium.time_slice.{i}.boundary.outline.z"),
    optional_paths=("equilibrium.time_slice.{i}.global_quantities.magnetic_axis.r",
                    "equilibrium.time_slice.{i}.global_quantities.magnetic_axis.z"),
)
def equilibrium_geometry_boundary(
    model: GeometryLayers, *, ax: Axes | None = None, show: bool = False, **style: Any
) -> tuple[Figure, Axes]:
    """Last-closed-flux-surface outline in the poloidal plane."""
    return render_geometry_layers(model, ax=ax, show=show, **style)


@_geometry_renderer(
    domain="soft_x_rays", quantity="lines_of_sight",
    subject="soft_x_rays",
    description="Soft X-ray detector lines of sight over the poloidal cross-section.",
    ids=("soft_x_rays", "wall"),
    required_paths=("soft_x_rays.channel.{i}.line_of_sight.first_point.r",
                    "soft_x_rays.channel.{i}.line_of_sight.first_point.z",
                    "soft_x_rays.channel.{i}.line_of_sight.second_point.r",
                    "soft_x_rays.channel.{i}.line_of_sight.second_point.z"),
    optional_paths=("wall.description_2d.{i}.limiter.unit.{j}.outline.r",),
)
def soft_x_rays_geometry_lines_of_sight(
    model: GeometryLayers, *, ax: Axes | None = None, show: bool = False, **style: Any
) -> tuple[Figure, Axes]:
    """Soft X-ray detector lines of sight over the poloidal cross-section."""
    return render_geometry_layers(model, ax=ax, show=show, **style)


@_geometry_renderer(
    domain="thomson_scattering", quantity="poloidal",
    subject="thomson_scattering",
    description="Thomson-scattering measurement positions in the poloidal plane.",
    ids=("thomson_scattering",),
    required_paths=("thomson_scattering.channel.{i}.position.r",
                    "thomson_scattering.channel.{i}.position.z"),
)
def thomson_scattering_geometry_poloidal(
    model: GeometryLayers, *, ax: Axes | None = None, show: bool = False, **style: Any
) -> tuple[Figure, Axes]:
    """Thomson-scattering measurement positions in the poloidal plane."""
    return render_geometry_layers(model, ax=ax, show=show, **style)


@_geometry_renderer(
    domain="charge_exchange", quantity="poloidal",
    subject="charge_exchange",
    description="Charge-exchange measurement positions in the poloidal plane.",
    ids=("charge_exchange",),
    required_paths=("charge_exchange.channel.{i}.position.r.data",
                    "charge_exchange.channel.{i}.position.z.data"),
)
def charge_exchange_geometry_poloidal(
    model: GeometryLayers, *, ax: Axes | None = None, show: bool = False, **style: Any
) -> tuple[Figure, Axes]:
    """Charge-exchange measurement positions in the poloidal plane."""
    return render_geometry_layers(model, ax=ax, show=show, **style)


@_geometry_renderer(
    domain="machine", quantity="poloidal",
    subject="machine",
    description="Composed poloidal machine view: wall, coils, passive structure "
                "and diagnostic positions and sight lines in one axes.",
    ids=("wall", "pf_active", "pf_passive", "magnetics", "thomson_scattering",
         "charge_exchange", "soft_x_rays", "interferometer", "langmuir_probes",
         "coils_non_axisymmetric", "ec_launchers", "nbi", "barometry",
         "bolometer", "spectrometer_uv"),
    required_paths=(),
    optional_paths=("wall.description_2d.{i}.limiter.unit.{j}.outline.r",
                    "pf_active.coil.{i}.element.{j}.geometry.geometry_type",
                    "pf_passive.loop.{i}.element.{j}.geometry.geometry_type"),
)
def machine_geometry_poloidal(
    model: GeometryLayers, *, ax: Axes | None = None, show: bool = False, **style: Any
) -> tuple[Figure, Axes]:
    """Composed poloidal machine view.

    Interpretation
    --------------
    The machine's poloidal cross-section in one axes: first wall and limiters,
    poloidal-field coils, passive conducting structure, and the positions and
    sight lines of the diagnostics.  It is the map for locating a sensor
    relative to the plasma and coils, for reading other poloidal-plane figures,
    and for planning where a measurement looks.

    Options
    -------
    ``overlay=`` selects which machine parts are drawn; with none named,
    everything the input describes is drawn.

    Limitations
    -----------
    It is an axisymmetric projection: toroidally localized parts such as
    non-axisymmetric coils, ports and launchers appear at their poloidal
    position with their toroidal location lost.  The geometry is drawn as the
    input's machine description gives it, including any simplification in that
    description.

    See Also
    --------
    machine_geometry_topview : the same machine seen from above.
    """
    return render_geometry_layers(model, ax=ax, show=show, **style)


@_geometry_renderer(
    domain="equilibrium", quantity="topview",
    subject="equilibrium",
    description="Equilibrium boundary projected into the machine top view.",
    ids=("equilibrium",),
    required_paths=("equilibrium.time_slice.{i}.boundary.outline.r",),
)
def equilibrium_geometry_topview(
    model: GeometryLayers, *, ax: Axes | None = None, show: bool = False, **style: Any
) -> tuple[Figure, Axes]:
    """Equilibrium boundary projected into the machine top view."""
    return render_geometry_layers(model, ax=ax, show=show, **style)


@_geometry_renderer(
    domain="machine", quantity="topview",
    subject="machine",
    description="Composed machine top view: machine-boundary and plasma extent, "
                "launcher, antenna and pellet-injector geometry, and the toroidal "
                "position of every diagnostic channel that stores one.",
    ids=("wall", "equilibrium", "pf_active", "lh_antennas", "ec_launchers", "pellets",
         "magnetics", "thomson_scattering", "charge_exchange", "langmuir_probes",
         "barometry", "interferometer", "soft_x_rays", "bolometer", "spectrometer_uv",
         "nbi", "coils_non_axisymmetric"),
    required_paths=(),
    optional_paths=("wall.description_2d.{i}.limiter.unit.{j}.outline.r",
                    "equilibrium.time_slice.{i}.boundary.outline.r",
                    "lh_antennas.antenna.{i}.position.r",
                    "ec_launchers.beam.{i}.launching_position.r",
                    "pellets.time_slice.{i}.pellet.{j}.path_geometry.first_point.r",
                    "magnetics.b_field_pol_probe.{i}.position.phi",
                    "magnetics.b_field_tor_probe.{i}.position.phi",
                    "magnetics.flux_loop.{i}.position.{j}.phi",
                    "thomson_scattering.channel.{i}.position.phi",
                    "soft_x_rays.channel.{i}.line_of_sight.first_point.phi"),
)
def machine_geometry_topview(
    model: GeometryLayers, *, ax: Axes | None = None, show: bool = False, **style: Any
) -> tuple[Figure, Axes]:
    """Composed machine top view."""
    return render_geometry_layers(model, ax=ax, show=show, **style)


@_geometry_renderer(
    domain="nbi", subject="nbi", quantity="topview",
    description="Plan view of the NBI source and beam axis with optional wall context.",
    ids=("nbi", "wall"),
    required_paths=("nbi.unit.{i}.beamlets_group.{j}.position.r",
                    "nbi.unit.{i}.beamlets_group.{j}.position.phi"),
    optional_paths=("nbi.unit.{i}.beamlets_group.{j}.tangency_radius",
                    "nbi.unit.{i}.beamlets_group.{j}.direction",
                    "wall.description_2d.{i}.limiter.unit.{j}.outline.r"),
)
def nbi_geometry_topview(
    model: GeometryLayers, *, ax: Axes | None = None, show: bool = False, **style: Any
) -> tuple[Figure, Axes]:
    """Draw the beam source and horizontal axis in the machine top view.

    Interpretation
    --------------
    The beam axis passes the machine axis at the mapped tangency radius.
    The source marker and wall rings show where it enters the machine.

    Limitations
    -----------
    The VEST geometry is derived from a NUBEAM model. This plan view
    describes a centreline and supplies no beam footprint or vertical tilt.
    """
    return render_geometry_layers(model, ax=ax, show=show, **style)


def _resolve_3d_axes(ax: Axes | None, figsize: tuple[float, float] | None = None) -> tuple[Figure, Axes]:
    if ax is None:
        figure = plt.figure(figsize=figsize or _DEFAULT_FIGSIZE)
        return figure, figure.add_subplot(projection="3d")
    if getattr(ax, "name", "") == "3d":
        return ax.figure, ax
    # A 2D axes was supplied (e.g. from plt.subplots()): replace it with a 3D
    # axes at the same position in the same figure, honoring the contract of
    # never creating a new figure when `ax` is given.
    figure = ax.figure
    subplotspec = ax.get_subplotspec() if hasattr(ax, "get_subplotspec") else None
    ax.remove()
    if subplotspec is not None:
        return figure, figure.add_subplot(subplotspec, projection="3d")
    return figure, figure.add_subplot(projection="3d")


@presented(default_figsize=_DEFAULT_FIGSIZE)
def render_geometry_3d_layers(
    model: Geometry3DLayers,
    *,
    ax: Axes | None = None,
    show: bool = False,
    legend: bool | None = None,
    figsize: tuple[float, float] | None = None,
    format: str | None = None,
    theme: str | None = None,
    **style: Any,
) -> tuple[Figure, Axes]:
    """Draw a :class:`Geometry3DLayers` stack into one 3D machine view.

    Keyword styling is applied as a default for every layer; a layer's own
    ``style`` mapping takes precedence.  Axis limits are set to a common scale
    so toroidal placement and coil size read true.
    """
    if not isinstance(model, Geometry3DLayers):
        raise TypeError(
            f"expected a vaft.plot.models.Geometry3DLayers; got {type(model).__name__}. "
            "Adapters such as vaft.omas.plot_* build the model from data objects."
        )
    figure, axes = _resolve_3d_axes(ax, figsize)

    labelled = False
    for layer in model.layers:
        options = resolve_style({**style, **layer.style})
        if layer.label:
            options.setdefault("label", layer.label)
            labelled = True
        if layer.kind == "points":
            options.setdefault("linestyle", "none")
            options.setdefault("marker", "o")
            if active_theme() is not None:
                options.setdefault("markevery", 1)
        axes.plot(layer.x, layer.y, layer.z, **options)

    if model.layers:
        stacked = np.concatenate(
            [np.column_stack([layer.x, layer.y, layer.z]) for layer in model.layers]
        )
        centre = (stacked.max(axis=0) + stacked.min(axis=0)) / 2.0
        half_span = float((stacked.max(axis=0) - stacked.min(axis=0)).max()) / 2.0 or 1.0
        axes.set_xlim(centre[0] - half_span, centre[0] + half_span)
        axes.set_ylim(centre[1] - half_span, centre[1] + half_span)
        axes.set_zlim(centre[2] - half_span, centre[2] + half_span)

    axes.set_xlabel(model.x_label)
    axes.set_ylabel(model.y_label)
    axes.set_zlabel(model.z_label)
    if model.title:
        axes.set_title(model.title)
    if labelled:
        apply_legend(axes, legend=legend, lone_entry=True)
    return finalize(figure, axes, show=show, tight_layout=ax is None)


@renderer(
    domain="coils_non_axisymmetric", view="geometry3d", model=Geometry3DLayers,
    subject="coil_3d",
    description="Non-axisymmetric 3D coil filaments in machine Cartesian coordinates.",
    ids=("coils_non_axisymmetric",),
    required_paths=(
        "coils_non_axisymmetric.coil.{i}.conductor.{j}.elements.start_points.r",
        "coils_non_axisymmetric.coil.{i}.conductor.{j}.elements.start_points.phi",
        "coils_non_axisymmetric.coil.{i}.conductor.{j}.elements.start_points.z",
    ),
)
def coil_3d_geometry3d(
    model: Geometry3DLayers, *, ax: Axes | None = None, show: bool = False, **style: Any
) -> tuple[Figure, Axes]:
    """3D validation view of the non-axisymmetric coil filaments."""
    return render_geometry_3d_layers(model, ax=ax, show=show, **style)


_SXR_TOROIDAL_PATHS = tuple(
    f"soft_x_rays.channel.{{i}}.line_of_sight.{point}.{axis}"
    for point in ("first_point", "second_point") for axis in ("r", "phi", "z")
)


@renderer(
    domain="soft_x_rays", view="geometry", quantity="3d", model=Geometry3DLayers,
    subject="soft_x_rays",
    description="Soft X-ray detector lines of sight in machine Cartesian coordinates.",
    ids=("soft_x_rays",), required_paths=_SXR_TOROIDAL_PATHS,
)
def soft_x_rays_geometry_3d(
    model: Geometry3DLayers, *, ax: Axes | None = None, show: bool = False, **style: Any
) -> tuple[Figure, Axes]:
    """Draw the Soft X-ray lines of sight in three dimensions.

    Interpretation
    --------------
    Each segment joins the measured or assigned detector endpoints in machine
    Cartesian space. Sight lines in separate toroidal planes can be compared
    without projecting them onto the same poloidal section.

    Limitations
    -----------
    Only channels with R, Z and toroidal angle at both endpoints are shown.
    Positions carry the survey or installation uncertainty of the input IDS.

    See Also
    --------
    soft_x_rays_geometry_topview : projection onto the machine X–Y plane.
    """
    return render_geometry_3d_layers(model, ax=ax, show=show, **style)


@_geometry_renderer(
    domain="soft_x_rays", subject="soft_x_rays", quantity="topview",
    description="Soft X-ray detector lines of sight projected onto the machine X–Y plane.",
    ids=("soft_x_rays",), required_paths=_SXR_TOROIDAL_PATHS,
)
def soft_x_rays_geometry_topview(
    model: GeometryLayers, *, ax: Axes | None = None, show: bool = False, **style: Any
) -> tuple[Figure, Axes]:
    """Draw the Soft X-ray lines of sight as seen from above.

    Interpretation
    --------------
    The machine X–Y plane shows the azimuth of each chord around the vessel.
    Chords in the same toroidal plane can lie on top of one another.

    Limitations
    -----------
    The projection removes height. Only channels with complete Cartesian
    geometry at both endpoints enter the view.

    See Also
    --------
    soft_x_rays_geometry_3d : the same chords with height retained.
    """
    return render_geometry_layers(model, ax=ax, show=show, **style)


@renderer(
    domain="machine", view="geometry3d", model=Geometry3DLayers,
    subject="machine",
    description="Composed 3D machine scene: wall and plasma-boundary cuts at four "
                "toroidal angles, PF coil rings, non-axisymmetric coils, and every "
                "diagnostic channel that stores r, phi and z.",
    ids=("wall", "pf_active", "coils_non_axisymmetric", "equilibrium", "magnetics",
         "thomson_scattering", "charge_exchange", "langmuir_probes", "barometry",
         "interferometer", "soft_x_rays", "bolometer", "spectrometer_uv", "ec_launchers", "nbi"),
    required_paths=(),
    optional_paths=("wall.description_2d.{i}.limiter.unit.{j}.outline.r",
                    "pf_active.coil.{i}.element.{j}.geometry.geometry_type",
                    "coils_non_axisymmetric.coil.{i}.conductor.{j}.elements.start_points.r",
                    "equilibrium.time_slice.{i}.boundary.outline.r",
                    "magnetics.b_field_pol_probe.{i}.position.phi",
                    "soft_x_rays.channel.{i}.line_of_sight.first_point.phi"),
)
def machine_geometry3d(
    model: Geometry3DLayers, *, ax: Axes | None = None, show: bool = False, **style: Any
) -> tuple[Figure, Axes]:
    """Composed 3D machine scene."""
    return render_geometry_3d_layers(model, ax=ax, show=show, **style)


@_geometry_renderer(
    domain="coils_non_axisymmetric", quantity="topview",
    subject="coil_3d",
    description="Non-axisymmetric 3D coil filaments projected into the machine top view.",
    ids=("coils_non_axisymmetric",),
    required_paths=(
        "coils_non_axisymmetric.coil.{i}.conductor.{j}.elements.start_points.r",
        "coils_non_axisymmetric.coil.{i}.conductor.{j}.elements.start_points.phi",
    ),
)
def coil_3d_geometry_topview(
    model: GeometryLayers, *, ax: Axes | None = None, show: bool = False, **style: Any
) -> tuple[Figure, Axes]:
    """Top view (x-y) of the non-axisymmetric coil filaments."""
    return render_geometry_layers(model, ax=ax, show=show, **style)


@_geometry_renderer(
    domain="mhd_linear", quantity="island",
    subject="mhd_linear",
    description="Saturated island separatrices in the poloidal plane at one toroidal "
                "angle, derived from the mapped perturbed flux and drawn on the run's "
                "own flux-surface mesh; the island phase is GPEC's arg(I_res).",
    ids=("mhd_linear",),
    required_paths=(
        "mhd_linear.time_slice.{i}.toroidal_mode.{j}.n_tor",
        "mhd_linear.time_slice.{i}.toroidal_mode.{j}.plasma.grid.dim1",
        "mhd_linear.time_slice.{i}.toroidal_mode.{j}.plasma.grid.dim2",
        "mhd_linear.time_slice.{i}.toroidal_mode.{j}.plasma.b_field_perturbed.coordinate1.real",
        "mhd_linear.time_slice.{i}.toroidal_mode.{j}.plasma.b_field_perturbed.coordinate1.imaginary",
        "mhd_linear.time_slice.{i}.toroidal_mode.{j}.plasma.coordinate_system.grid.dim1",
        "mhd_linear.time_slice.{i}.toroidal_mode.{j}.plasma.coordinate_system.grid.dim2",
        "mhd_linear.time_slice.{i}.toroidal_mode.{j}.plasma.coordinate_system.r",
        "mhd_linear.time_slice.{i}.toroidal_mode.{j}.plasma.coordinate_system.z",
        # The per-surface geometry and chi1 the resonant derivation needs;
        # they have no IMAS slot, so the mapper records them here (D-12).
        "mhd_linear.code.parameters",
    ),
)
def mhd_linear_geometry_island(
    model: GeometryLayers, *, ax: Axes | None = None, show: bool = False, **style: Any
) -> tuple[Figure, Axes]:
    """Saturated island separatrices in the poloidal plane."""
    return render_geometry_layers(model, ax=ax, show=show, **style)
