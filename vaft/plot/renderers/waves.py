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
    """Traced ray paths projected on the R–Z plane.

    Interpretation
    --------------
    Draws each traced beam of one ``waves`` coherent wave and beam-tracing
    slice as a line through its stored ``position.r`` and ``position.z``
    [m], one line per ray.  It is read for where a ray enters the plasma,
    how far it penetrates toward the axis and whether it turns back or
    reaches a cut-off or resonance layer drawn by an overlay.  Several
    ODS entries are overlaid with the entry in each line's label, so
    launch hypotheses traced through the same plasma can be compared.

    Limitations
    -----------
    The projection drops the toroidal angle: rays launched from different
    ports in an axisymmetric plasma fall on the same R–Z line.  Only the
    stored ray points are drawn, so the path ends where the code stopped
    tracing (a reflection or step limit), not necessarily where the power
    is absorbed.
    """
    return render_geometry_layers(model, ax=ax, show=show, **style)


@renderer(domain="waves", subject="waves", view="geometry", quantity="topview",
          model=GeometryLayers, ids=("waves",), description="Traced ray paths in the machine X–Y plane.")
def waves_geometry_topview(model: GeometryLayers, *, ax: Axes | None = None,
                           show: bool = False, **style: Any) -> tuple[Figure, Axes]:
    """Traced ray paths in the machine X–Y plane.

    Interpretation
    --------------
    Converts each ray's stored ``position.r`` [m] and ``position.phi``
    [rad] to machine Cartesian X and Y with the VAFT IMAS convention
    (``vaft.machine_mapping.conventions``) and draws one line per ray.  It
    is the view that separates launch azimuths: a change of port rotates
    the path about the machine axis, and toroidal drift of the ray shows
    as curvature away from the radial direction.

    Limitations
    -----------
    Height is dropped, so rays at different Z overlap.  The azimuth is the
    one stored in ``waves``; a port map or launcher registration error
    rotates the whole path and cannot be seen from this plot alone.
    """
    return render_geometry_layers(model, ax=ax, show=show, **style)


@renderer(domain="waves", subject="waves", view="geometry3d", model=Geometry3DLayers,
          ids=("waves",), description="Traced ray paths in Cartesian machine coordinates.")
def waves_geometry3d(model: Geometry3DLayers, *, ax: Axes | None = None,
                     show: bool = False, **style: Any) -> tuple[Figure, Axes]:
    """Traced ray paths in three-dimensional machine coordinates.

    Interpretation
    --------------
    Converts each ray's stored ``position.r``, ``position.phi`` and
    ``position.z`` to machine Cartesian X, Y and Z [m] and draws one line
    per ray, so the launch height, azimuth and penetration are seen
    together.  It is read as an orientation aid alongside the poloidal and
    top views, for example to check that a launch hypothesis starts at the
    intended port and heads into the plasma.

    Limitations
    -----------
    A perspective projection hides depth, so distances are read from the
    poloidal and top views.  Only the stored ray points are drawn; the
    vessel and plasma boundary appear only when an overlay supplies them.
    """
    return render_geometry_3d_layers(model, ax=ax, show=show, **style)


@renderer(domain="waves", subject="waves", view="profile", quantity="electron_absorption",
          model=LineSeries, ids=("waves",), description="Cumulative electron absorption along each ray.")
def waves_profile_electron_absorption(model: LineSeries, *, ax: Axes | None = None,
                                      show: bool = False, **style: Any) -> tuple[Figure, Axes]:
    """Cumulative electron absorption along each traced ray.

    Interpretation
    --------------
    Plots each ray's stored ``electrons.power`` [W] against its stored
    ``length`` [m], the arc length the code traced inside the plasma.  A
    steep rise marks where the ray deposits its power on electrons; the
    final value against the ray's initial power is its single-pass
    absorption fraction.  Overlaid entries compare how a launch hypothesis
    or a mode choice moves the deposition along the path.

    Limitations
    -----------
    The plot is the code's cumulative quantity, not a radial deposition
    profile: two rays with the same curve may deposit at different flux
    surfaces.  It needs output that keeps absorption, so a ray-only run
    has nothing to draw, and absorption after the reflection limit is not
    traced.
    """
    return render_line_series(model, ax=ax, show=show, **style)


@renderer(domain="waves", subject="waves", view="profile", quantity="wavevector",
          model=LineSeries, ids=("waves",), description="Wave-vector or refractive-index component along each ray.")
def waves_profile_wavevector(model: LineSeries, *, ax: Axes | None = None,
                             show: bool = False, **style: Any) -> tuple[Figure, Axes]:
    """Wave-vector or refractive-index component along each traced ray.

    Interpretation
    --------------
    Plots one stored ``wave_vector`` component of each ray against its
    traced arc length inside the plasma [m]: a refractive index such as
    the parallel index ``n_parallel`` [-], or a wave-vector component
    [m⁻¹].  It is read for how the ray's wave number evolves, for example
    the up-shift of N parallel that sets where electron cyclotron damping
    becomes strong, or a growing perpendicular index near a cut-off.

    Options
    -------
    ``component=`` picks the stored component; refractive indices are
    dimensionless and wave-vector components are in m⁻¹.

    Limitations
    -----------
    Only components the tracing code wrote to ``waves`` are available.
    The axis is arc length along the ray, not a flux coordinate, so curves
    from different launches are compared by path, not by location.
    """
    return render_line_series(model, ax=ax, show=show, **style)


@renderer(domain="waves", subject="waves", view="overview", quantity="power_budget",
          model=WavePowerBudget, ids=("waves",), description="Available traced input and absorbed power totals.")
@presented(default_figsize=(6.0, 2.5))
def waves_overview_power_budget(
    model: WavePowerBudget, *, ax: Axes | None = None, show: bool = False,
    figsize: tuple[float, float] | None = None, format: str | None = None,
    theme: str | None = None, **style: Any,
) -> tuple[Figure, Axes]:
    """Traced input and absorbed power totals as bars.

    Interpretation
    --------------
    Draws one bar per available total [W]: the sum of the selected traced
    beams' ``power_initial`` and, where the wave's global quantities store
    them, the total and the thermal-electron absorbed power.  Comparing the
    absorbed bars with the traced input gives the single-pass absorption
    of the run, and a missing bar says the run did not store that total.

    Limitations
    -----------
    The input bar is the power the code launched, which equals the
    aperture power assumed by the case, not a measured coupled power.
    Global totals belong to one global-quantities slice and are not split
    by ray, and a ray-only run stores none of them.
    """
    if not isinstance(model, WavePowerBudget):
        raise TypeError(f"expected a vaft.plot.models.WavePowerBudget; got {type(model).__name__}")
    figure, axes = resolve_axes(ax, figsize=figsize or (6.0, 2.5))
    axes.bar(model.terms, model.power, **style)
    axes.set_ylabel("Power [W]")
    return finalize(figure, axes, show=show, tight_layout=ax is None)
