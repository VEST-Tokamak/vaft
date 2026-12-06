"""Render ray tracing and absorption view models for the waves IDS."""

from typing import Any

from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ..models import Geometry3DLayers, GeometryLayers, LineSeries, WavePowerBudget
from ..presentation import presented
from ..registry import renderer
from ..style import finalize, resolve_axes
from .geometry import render_geometry_3d_layers, render_geometry_layers
from .lines import render_line_series

__all__ = [
    "waves_geometry3d",
    "waves_geometry_poloidal",
    "waves_geometry_topview",
    "waves_overview_power_budget",
    "waves_profile_electron_absorption",
    "waves_profile_wavevector",
]


@renderer(domain="waves", subject="waves", view="geometry", quantity="poloidal",
          model=GeometryLayers, ids=("waves",), description="Traced ray paths in the R–Z plane.")
def waves_geometry_poloidal(model: GeometryLayers, *, ax: Axes | None = None,
                            show: bool = False, **style: Any) -> tuple[Figure, Axes]:
    """Draw the poloidal projection of traced rays."""
    return render_geometry_layers(model, ax=ax, show=show, **style)


@renderer(domain="waves", subject="waves", view="geometry", quantity="topview",
          model=GeometryLayers, ids=("waves",), description="Traced ray paths in the machine X–Y plane.")
def waves_geometry_topview(model: GeometryLayers, *, ax: Axes | None = None,
                           show: bool = False, **style: Any) -> tuple[Figure, Axes]:
    """Draw the machine top view of traced rays."""
    return render_geometry_layers(model, ax=ax, show=show, **style)


@renderer(domain="waves", subject="waves", view="geometry3d", model=Geometry3DLayers,
          ids=("waves",), description="Traced ray paths in Cartesian machine coordinates.")
def waves_geometry3d(model: Geometry3DLayers, *, ax: Axes | None = None,
                     show: bool = False, **style: Any) -> tuple[Figure, Axes]:
    """Draw traced rays in three dimensions."""
    return render_geometry_3d_layers(model, ax=ax, show=show, **style)


@renderer(domain="waves", subject="waves", view="profile", quantity="electron_absorption",
          model=LineSeries, ids=("waves",), description="Cumulative electron absorption along each ray.")
def waves_profile_electron_absorption(model: LineSeries, *, ax: Axes | None = None,
                                      show: bool = False, **style: Any) -> tuple[Figure, Axes]:
    """Draw the mapped cumulative electron absorption in watts."""
    return render_line_series(model, ax=ax, show=show, **style)


@renderer(domain="waves", subject="waves", view="profile", quantity="wavevector",
          model=LineSeries, ids=("waves",), description="Wave-vector or refractive-index component along each ray.")
def waves_profile_wavevector(model: LineSeries, *, ax: Axes | None = None,
                             show: bool = False, **style: Any) -> tuple[Figure, Axes]:
    """Draw the selected wave-vector or refractive-index component."""
    return render_line_series(model, ax=ax, show=show, **style)


@renderer(domain="waves", subject="waves", view="overview", quantity="power_budget",
          model=WavePowerBudget, ids=("waves",), description="Available traced input and absorbed power totals.")
@presented(default_figsize=(6.0, 2.5))
def waves_overview_power_budget(
    model: WavePowerBudget, *, ax: Axes | None = None, show: bool = False,
    figsize: tuple[float, float] | None = None, format: str | None = None,
    theme: str | None = None, **style: Any,
) -> tuple[Figure, Axes]:
    """Draw the available power totals as bars in watts."""
    if not isinstance(model, WavePowerBudget):
        raise TypeError(f"expected a vaft.plot.models.WavePowerBudget; got {type(model).__name__}")
    figure, axes = resolve_axes(ax, figsize=figsize or (6.0, 2.5))
    axes.bar(model.terms, model.power, **style)
    axes.set_ylabel("Power [W]")
    return finalize(figure, axes, show=show, tight_layout=ax is None)
