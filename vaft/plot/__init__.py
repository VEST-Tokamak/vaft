"""Low-level plotting for VAFT.

``vaft.plot`` owns rendering and nothing else.  Its canonical renderers are named

.. code-block:: text

    vaft.plot.<domain>_<view>_<quantity>

for example :func:`plasma_current_time`, :func:`equilibrium_profile_pressure`, and
:func:`soft_x_rays_spectrogram`.

``<domain>`` is the IDS root the plot belongs to -- ``magnetics``,
``equilibrium``, ``pf_active``, ``pf_passive``, ``tf``, ``wall``,
``soft_x_rays``, ``core_profiles``, ``thomson_scattering``, ``charge_exchange``,
``barometry``, ``spectrometer_uv``, ``camera_visible`` -- plus two composed
domains, ``machine`` for cross-IDS machine views and ``summary`` for cross-IDS
summary panels.  ``<view>`` is one of ``time``, ``profile``, ``field``,
``geometry``, ``spectrum``, ``spectrogram``, ``overview``, ``image``,
``animation``, ``table``, ``text``.  ``<quantity>`` may be dropped when the domain and view are
already unambiguous, as in ``soft_x_rays_spectrogram``.

There is no redundant ``plot_`` prefix here; adapter layers and object methods
use ``plot_<canonical-stem>``, so ``vaft.plot.plasma_current_time`` is rendered
from an ODS by ``vaft.omas.plot_plasma_current_time``.

The radial coordinate is *not* part of a profile renderer's name.  One
:func:`equilibrium_profile_q` serves every coordinate; pick one with the
adapter's ``coordinate=`` argument (``rho_tor_norm``, ``psi_norm``,
``sqrt_phi_norm``, ``r_major``, ``r_minor``; :data:`vaft.plot.display.PROFILE_COORDINATES`).

The renderer contract
---------------------

Every canonical renderer has this shape::

    def plasma_current_time(model: LineSeries, *, ax=None, show=False, **style
                          ) -> tuple[Figure, Axes]:

* ``ax=None`` -- when you pass axes they are authoritative: nothing new is
  created and the returned figure is theirs.  Multi-panel renderers take a
  sequence of axes whose length matches the panel count.
* ``show=False`` -- rendering never displays implicitly.  Pass ``show=True`` to
  call ``plt.show()``.
* The return value is ``(Figure, Axes)``, or ``(Figure, ndarray[Axes])`` for
  multi-panel renderers -- with one exception: ``<domain>_animation_<quantity>``
  renderers return ``(Figure, Axes, FuncAnimation)``, since none of the other
  view kinds models a time animation.  (A movie of any plot is the adapter's
  ``animation=True``, which draws the plot over its slice control and returns
  a lazy result with ``save("x.mp4")``; see :func:`vaft.plot.backend.render.render_entries`.)

Tables and text summaries
-------------------------

Not every scientific view is a figure.  A ``<subject>_table_<content>`` or
``<subject>_text_<content>`` view goes through the same three
steps as a plot -- the adapter selects and reduces the data (a slice is
chosen, metrics are computed), builds a typed model
(:class:`~vaft.plot.models.Table`, :class:`~vaft.plot.models.TextSummary`)
that keeps numbers, stored units and classifications rather than formatted
strings, and a renderer presents it -- but the presentation is text.  Its
renderer (:func:`render_table`, :func:`render_text_summary`) returns a
:class:`RenderedTable` / :class:`RenderedTextSummary` instead of
``(Figure, Axes)``: it prints as fixed-width text, shows as an HTML table in a
notebook, exports with ``.text()``/``.markdown()``/``.html()``, and formats
numbers through the display policy (an ampere current is shown in kA).
``show=True`` prints it; ``ax=``, ``format=``, ``theme=``, ``figure_options=``
and ``backend="plotly"`` are Matplotlib presentation keywords and are refused.
:class:`~vaft.plot.models.TextPanel` stays what it was: text placed *inside* a
figure.  ``extract_*`` returns the model, so the scientific reduction is
inspectable apart from its presentation, and ``vaft extract`` serialization
is not duplicated -- a table is a view, not an export format.

Renderers take a typed view model from :mod:`vaft.plot.models` plus styling and
layout options, and nothing else.  None of them interprets an OMAS
``ODS``/``ODC``, a native IMAS ``IDS``, a ``DBEntry``, a shot number, a code
result, or a data file -- passing one raises a ``TypeError`` naming the adapter
to use instead.

View models
-----------

:mod:`vaft.plot.models` holds frozen, NumPy-backed dataclasses that validate on
construction, so renderers never need defensive checks.

* :class:`~vaft.plot.models.Series` -- the building block: one labeled ``x``/``y``
  trace with optional error bars and per-trace style.
* :class:`~vaft.plot.models.LineSeries` -- traces sharing one pair of axes, used
  by ``<domain>_time_<quantity>``.
* :class:`~vaft.plot.models.Profile1D` -- 1D profiles against a named radial
  coordinate, used by ``<domain>_profile_<quantity>``.
* :class:`~vaft.plot.models.Field2D` -- a scalar field on an ``(r, z)`` grid plus
  geometry overlays, used by ``<domain>_field_<quantity>``.
* :class:`~vaft.plot.models.GeometryLayers` -- polylines, polygons and point sets
  in a machine view, used by ``<domain>_geometry_<quantity>``.
* :class:`~vaft.plot.models.Image2D` -- a raster image in pixel space (e.g. a
  camera frame) with optional pixel-space overlays, drawn with ``imshow``
  rather than a contour -- used by ``<domain>_image_<quantity>``.
* :class:`~vaft.plot.models.ImageSequence` -- a sequence of raster frames on a
  shared color scale, used by ``<domain>_animation_<quantity>``.
* :class:`~vaft.plot.models.PowerSpectrum` -- a power spectral density on log-log
  axes, with optional fitted segments and caller-supplied reference-slope guides.
* :class:`~vaft.plot.models.Spectrogram` -- a ``(frequency, time)`` magnitude map.
* :class:`~vaft.plot.models.Panels` -- a grid of the above rendered into one
  figure, used by ``<domain>_overview`` and the composite renderers.

``Spectrogram.from_result()`` wraps anything exposing ``time``/``frequency``/
``magnitude``, including the result of ``vaft.process.mirnov_spectrogram``.

The shared bodies that do the drawing are public for ad-hoc plots with no
canonical name: :func:`render_line_series`, :func:`render_profile_1d`,
:func:`render_field_2d`, :func:`render_geometry_layers`,
:func:`render_image_2d`, :func:`render_image_sequence`,
:func:`render_power_spectrum`, :func:`render_spectrogram` and
:func:`render_panels`.

Discovery
---------

::

    print(vaft.plot.available_plots(query="ip"))      # a subject / view / quantity tree
    for row in vaft.plot.available_plots(domain="magnetics"):
        print(row["name"], row["model"], row["required_paths"])

:func:`available_plots` returns a :class:`~vaft.plot.discovery.PlotCatalog`: it
prints as a tree organised by the taxonomy's ``subject / view / [quantity]``
identity, and iterates as :class:`~vaft.plot.discovery.PlotCapability` records
that still answer the flat-row keys -- the canonical ``name``, its
``domain``/``view``/``quantity``, the ``model`` the renderer consumes, the
``ids`` roots and ``required_paths`` an adapter must supply, and a short
``description``.  ``query=`` resolves strictly through the alias
registry.  :func:`available_plots`, ``__all__`` and ``dir()`` report the same
canonical set because all three derive from :mod:`vaft.plot.registry`.  The
``ids`` and ``required_paths`` fields are what a database adapter needs to
fetch only the data a plot reads instead of whole IDS.

Adding a renderer means adding a ``@renderer(...)``-decorated function; the
decorator registers it and returns it unchanged, so the name stays a real
module-level ``def`` that documentation tools and type checkers can see.

What a plot is *for* lives in that function's docstring, written to the plot
docstring contract (CONTRIBUTING.md, "Plot docstrings"): a summary, an ``Interpretation`` of what the
figure shows and which questions it answers, ``Options`` explaining the choices
that change the representation, and ``Limitations`` on what it cannot show.
:func:`documentation` parses it into a :class:`PlotDocumentation` that the
reference pages and GUI help panels read; the registry keeps no scientific
prose of its own.

Rendering from data
-------------------

:mod:`vaft.omas` exposes one ``plot_<canonical-stem>`` per canonical plot,
accepting a single ``ODS``, an ``ODC``, or a list of either::

    fig, ax = vaft.omas.plot_plasma_current_time(ods)
    fig, ax = vaft.omas.plot_plasma_current_time([ods_a, ods_b], label="shot")

Ordering follows the caller's ordering -- ODC key order, or list order -- and
labels default to the data-entry pulse number, falling back to the key.  Pass
``label="key"``, ``label="run"``, or an explicit sequence to override.
``vaft.omas.available_plots(obj)`` filters the registry down to the plots whose
required data the object actually holds.

Importing ``vaft`` never mutates OMAS.  Opt in to ODS methods explicitly with
``vaft.omas.enable_plot_methods()``; registration is idempotent, and any name
that would replace one of OMAS's own ``plot_*`` methods raises ``RuntimeError``
unless ``overwrite=True`` is passed.

Migration
---------

The names from before the redesign (the 0.5.0 legacy renderers and the
0.6.0 renamed stems) were deleted in 0.9.0 after their deprecation window:
``vaft.plot.<old name>`` raises ``AttributeError`` naming the replacement.
Print the full per-symbol history table with::

    python -c "import vaft.plot; print(vaft.plot.migration_table())"
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from . import models, registry, renderers, style
from ._migration import (
    DEPRECATED,
    INTRODUCED_IN,
    LEGACY,
    LEGACY_MODULES,
    RELOCATED,
    REMOVAL_RELEASE,
    REMOVED,
    RENAMED,
    RENAMED_IN,
    RENAMED_REMOVAL_RELEASE,
)
from ._migration import render_markdown_table as migration_table
from .models import (
    Field2D,
    Geometry3DLayer,
    Geometry3DLayers,
    GeometryLayer,
    GeometryLayers,
    Image2D,
    ImageSequence,
    LineSeries,
    Panels,
    PowerSpectrum,
    Profile1D,
    ReferenceSlope,
    Series,
    Spectrogram,
    SpectrogramTrack,
    Table,
    TableCell,
    TableColumn,
    TextItem,
    TextPanel,
    TextSection,
    TextSummary,
    ViewModel,
)
from .composition import AxisLink, FigureCell, FigureComposition
from .figure_options import FigureOptions
from .request import DataSource, PlotRequest
from ._docstring import PlotDocumentation
from .discovery import PlotCapability, PlotCatalog
from .display import PSI_STYLES
from .navigation import SliceNavigator
from .registry import PlotSpec, available_plots, canonical_names, get_spec
from .renderers.fields import render_field_2d
from .renderers.geometry import render_geometry_3d_layers, render_geometry_layers
from .renderers.images import render_image_2d, render_image_sequence
from .renderers.lines import render_line_series
from .renderers.panels import render_panels
from .renderers.profiles import render_profile_1d
from .renderers.spectra import render_power_spectrum
from .renderers.spectrograms import render_spectrogram
from .renderers.tables import RenderedTable, RenderedTextSummary, render_table, render_text_summary
from .particle import (
    ParticleOrbitView,
    particle_overview,
)
from .presentation import DEFAULT_FORMAT, FORMATS, THEMES, resolve_presentation
from .kinetic_state import (kinetic_state_pressure_comparison,
                            kinetic_state_virial_pair13_comparison,
                            kinetic_state_virial_li_comparison,
                            kinetic_state_pressure_ratio_distribution,
                            kinetic_state_virial_identity_distribution)
from .equilibrium_quality import (
    equilibrium_quality_diagnostic_grid,
    equilibrium_quality_diagnostic_slides,
    equilibrium_quality_measured_vs_reconstructed,
)
from .style import save_figure, save_rendered

# Canonical renderers are re-exported explicitly rather than bound in a loop, so
# documentation tools, IDEs and type checkers see every ``vaft.plot.<name>``.
# ``test_plot_registry`` asserts this block stays in step with the registry.
from .renderers.fields import (
    electron_density_field,
    electron_temperature_field,
    equilibrium_field_2d,
    equilibrium_field_psi,
    equilibrium_field_psi_vacuum,
    field_line_topology_field_connection_length,
    mhd_linear_field_spectrum,
    passive_structure_field_wall_reduction,
    vacuum_field,
)
from .renderers.geometry import (
    charge_exchange_geometry_poloidal,
    coil_3d_geometry3d,
    coil_3d_geometry_topview,
    equilibrium_geometry_boundary,
    equilibrium_geometry_topview,
    machine_geometry3d,
    machine_geometry_poloidal,
    machine_geometry_topview,
    nbi_geometry_topview,
    magnetics_geometry_poloidal,
    mhd_linear_geometry_island,
    passive_structure_geometry_poloidal,
    passive_structure_geometry_wall_mode,
    pf_coil_geometry_poloidal,
    pf_plasma_geometry_poloidal,
    soft_x_rays_geometry_3d,
    soft_x_rays_geometry_lines_of_sight,
    soft_x_rays_geometry_topview,
    thomson_scattering_geometry_poloidal,
    wall_geometry_poloidal,
)
from .renderers.images import (
    camera_visible_animation_frames,
    camera_visible_image,
    camera_visible_image_efit_overlay,
    camera_visible_image_field_line,
    camera_visible_image_vacuum_field_line,
    camera_visible_image_fluctuation,
    camera_visible_image_frame,
    camera_visible_image_mhd_power,
)
from .renderers.lines import (
    barometry_time_pressure,
    charge_exchange_time_ion_temperature,
    charge_exchange_time_velocity_tor,
    electron_density_time,
    electron_temperature_time,
    equilibrium_time_beta_n,
    equilibrium_time_beta_p,
    equilibrium_time_beta_t,
    equilibrium_time_diamagnetic_flux,
    equilibrium_time_li,
    equilibrium_time_major_radius,
    equilibrium_time_d_r_sep,
    equilibrium_time_minor_radius,
    equilibrium_time_elongation,
    equilibrium_time_triangularity,
    equilibrium_time_triangularity_upper,
    equilibrium_time_triangularity_lower,
    equilibrium_time_plasma_current,
    equilibrium_time_q0,
    equilibrium_time_q95,
    equilibrium_time_qa,
    equilibrium_time_w_mag,
    equilibrium_time_w_mhd,
    equilibrium_time_w_tot,
    interferometer_time_n_e_line,
    b_field_probe_time_field,
    diamagnetic_flux_time,
    flux_loop_time_flux,
    flux_loop_time_voltage,
    ec_launchers_time_power,
    nbi_time_daq,
    nbi_time_energy,
    nbi_time_scope,
    rogowski_coil_time_current,
    vacuum_field_midplane,
    impa_time_field,
    impa_time_voltage,
    plasma_current_time,
    mirnov_time_voltage,
    mhd_linear_time_energy_perturbed,
    ntms_time_delta_prime,
    passive_structure_time_current,
    pf_coil_time_current,
    pf_coil_time_current_turns,
    soft_x_rays_time_power,
    spectrometer_uv_time_intensity,
    tf_coil_time_b_t,
    tf_coil_time_b_t_vacuum_r,
    tf_coil_time_current,
    thomson_scattering_time_electron_density,
    thomson_scattering_time_electron_temperature,
)
from .renderers.edge_q import (
    summary_time_estimated_q95,
    summary_time_normalized_current,
    summary_time_q_star_cylindrical,
    summary_time_q_star_kink,
)
from .renderers.gyrokinetics import (
    gyrokinetics_overview,
    gyrokinetics_profile_eigenfunction,
    gyrokinetics_spectrum_energy_flux,
    gyrokinetics_spectrum_frequency,
    gyrokinetics_spectrum_growth_rate,
    gyrokinetics_spectrum_particle_flux,
    turbulent_transport_overview,
    turbulent_transport_profile_energy_flux,
    turbulent_transport_profile_particle_flux,
)
from .renderers.transport_hierarchy import (
    transport_hierarchy_overview,
    transport_hierarchy_profile_electron_energy_flux,
    transport_hierarchy_profile_ion_energy_flux,
)
from .renderers.panels import (
    ntms_overview_delta_prime,
    chease_overview_profile_validity,
    chease_overview_refinement_summary,
    core_profiles_time_volume_averaged,
    current_overview,
    current_overview_reconstruction,
    diagnostics_overview,
    kinetic_overview_profiles,
    kinetic_overview_state,
    equilibrium_overview,
    equilibrium_overview_constraint_coverage,
    equilibrium_overview_constraints,
    equilibrium_overview_convergence,
    equilibrium_overview_fit_quality,
    equilibrium_overview_histories,
    equilibrium_overview_profiles,
    equilibrium_overview_residuals,
    equilibrium_overview_constraint_weights,
    equilibrium_overview_pressure_weight_scan,
    equilibrium_overview_verification,
    equilibrium_time_virial,
    interferometer_overview,
    magnetics_overview,
    impa_overview,
    impurity_profile_charge_state_fraction,
    impurity_profile_composition,
    magnetics_overview_plasma_residual,
    startup_proxies_time,
    magnetics_overview_vacuum,
    magnetics_overview_vacuum_benchmark,
    mhd_linear_overview_eigenfunction,
    limiter_current_time,
    soft_x_rays_overview,
    spectrometer_uv_time_impurity,
    equilibrium_time_beta,
    equilibrium_time_shape,
    summary_time_energy,
    summary_time_power_balance,
    summary_time_resistive_zeff,
    summary_time_romero_balance,
    summary_time_voltage_consumption,
    passive_structure_overview_wall_time,
    passive_structure_overview_wall_reduction,
)
from .renderers.profiles import (
    b_field_probe_spatial_field,
    flux_loop_spatial_flux,
    mirnov_spatial_phase,
    nbi_profile_current_drive,
    nbi_profile_electron_heating,
    nbi_profile_ion_heating,
    charge_exchange_profile_fit,
    charge_exchange_profile_ion_temperature,
    charge_exchange_profile_velocity_tor,
    electron_density_profile,
    electron_density_profile_gradient,
    electron_temperature_profile,
    electron_temperature_profile_gradient,
    ion_temperature_profile,
    ion_temperature_profile_gradient,
    thermal_pressure_profile,
    equilibrium_profile_f,
    equilibrium_profile_ffprime,
    equilibrium_profile_j_tor,
    equilibrium_profile_pprime,
    equilibrium_profile_pressure,
    equilibrium_profile_q,
    neoclassical_profile_bootstrap_current,
    core_profiles_profile_zeff,
    mhd_linear_profile_b_field_perturbed,
    mhd_linear_profile_chirikov,
    mhd_linear_profile_displacement,
    mhd_linear_profile_island_width,
    mhd_linear_profile_resonant_flux,
    mhd_linear_spectrum_b_field_perturbed,
    impa_profile_field,
    thomson_scattering_profile_electron_density,
    thomson_scattering_profile_electron_temperature,
    thomson_scattering_profile_fit,
    coil_3d_profile_current,
    coil_3d_spectrum_current,
)
from .renderers.spectra import (
    diagnostics_spectrum_coherence,
    interferometer_spectrum,
    mirnov_spectrum,
    soft_x_rays_spectrum,
)
from .renderers.spectrograms import (
    camera_visible_spectrogram,
    interferometer_spectrogram,
    mirnov_spectrogram,
    soft_x_rays_spectrogram,
)
from .renderers.tables import (
    equilibrium_table_fit_quality,
    equilibrium_table_summary,
    equilibrium_table_validation,
    equilibrium_text_summary,
    magnetics_table_vacuum_benchmark,
    magnetics_table_vacuum_benchmark_aggregate,
)
from .parameter_history import plot_parameter_history
from .analytic import (
    miller_surfaces_model,
    plasma_state_projection_model,
    plot_miller_surfaces,
    plot_plasma_state_projection,
    plot_solovev_equilibrium,
    solovev_equilibrium_model,
)
from .fluctuation import (
    cross_spectrum_model,
    plot_cross_spectrum,
    plot_cross_diagnostic_coherence_spectrogram,
    plot_multi_diagnostic_coherent_spectrogram,
    plot_multi_diagnostic_coherent_fraction,
    plot_multi_diagnostic_participation,
    plot_multi_diagnostic_phase,
    plot_fluctuation_frequency_coverage,
)

# Public surface that is not a canonical renderer.
_SUPPORT_EXPORTS = (
    "Field2D",
    "DEFAULT_FORMAT",
    "FORMATS",
    "PSI_STYLES",
    "AxisLink",
    "DataSource",
    "FigureCell",
    "FigureComposition",
    "FigureOptions",
    "PlotRequest",
    "Geometry3DLayer",
    "Geometry3DLayers",
    "GeometryLayer",
    "GeometryLayers",
    "Image2D",
    "ImageSequence",
    "LineSeries",
    "Panels",
    "PlotCapability",
    "PlotCatalog",
    "PlotDocumentation",
    "PlotSpec",
    "ParticleOrbitView",
    "particle_overview",
    "PowerSpectrum",
    "Profile1D",
    "ReferenceSlope",
    "Series",
    "SliceNavigator",
    "Spectrogram",
    "SpectrogramTrack",
    "RenderedTable",
    "RenderedTextSummary",
    "Table",
    "TableCell",
    "TableColumn",
    "TextItem",
    "TextPanel",
    "TextSection",
    "TextSummary",
    "ViewModel",
    "available_plots",
    "canonical_names",
    "dd",
    "documentation",
    "extract",
    "extract_machine_geometry",
    "plot_machine_geometry",
    "get_spec",
    "migration_table",
    "render_field_2d",
    "render_geometry_3d_layers",
    "render_geometry_layers",
    "render_image_2d",
    "render_image_sequence",
    "render_line_series",
    "render_panels",
    "render_power_spectrum",
    "render_profile_1d",
    "render_spectrogram",
    "render_table",
    "render_text_summary",
    "save_figure",
    "save_rendered",
    "plot_parameter_history",
    "miller_surfaces_model",
    "plasma_state_projection_model",
    "plot_miller_surfaces",
    "plot_plasma_state_projection",
    "plot_solovev_equilibrium",
    "solovev_equilibrium_model",
    "cross_spectrum_model",
    "plot_cross_spectrum",
    "plot_cross_diagnostic_coherence_spectrogram",
    "plot_multi_diagnostic_coherent_spectrogram",
    "plot_multi_diagnostic_coherent_fraction",
    "plot_multi_diagnostic_participation",
    "plot_multi_diagnostic_phase",
    "plot_fluctuation_frequency_coverage",
    "kinetic_state_pressure_comparison",
    "kinetic_state_virial_pair13_comparison",
    "kinetic_state_virial_li_comparison",
    "kinetic_state_pressure_ratio_distribution",
    "kinetic_state_virial_identity_distribution",
    "equilibrium_quality_measured_vs_reconstructed",
    "equilibrium_quality_diagnostic_slides",
    "equilibrium_quality_diagnostic_grid",
    "THEMES",
    "resolve_presentation",
)

__all__ = sorted(_SUPPORT_EXPORTS + registry.canonical_names())


def dd(name: str) -> tuple:
    """The IMAS Data Dictionary paths canonical plot ``name`` reads, without any data.

    A tuple of :class:`vaft.plot.backend.dd.DDPath`, data paths first -- the
    same answer as ``vaft.omas.dd_<name>()`` and ``vaft.imas.dd_<name>()``
    -- one answer whichever backend reads the data.  See
    :func:`vaft.plot.backend.dd.dd_paths`.
    """
    from .backend.dd import dd_paths

    return dd_paths(name)


def documentation(name: str) -> PlotDocumentation:
    """The scientific documentation of canonical plot ``name``, parsed from its renderer's docstring.

    A :class:`PlotDocumentation`: the summary plus the plot contract's
    sections -- ``Interpretation`` (what the figure shows and which questions
    it supports), ``Options`` (what the representation-changing options mean),
    ``Limitations`` (what not to conclude from it alone) and the rest.  Documentation pages and GUI help panels read this one parsed form;
    the option vocabulary itself stays structural, in
    :func:`vaft.plot.controls.controls_for` and the plot's capability.
    """
    from ._docstring import plot_documentation

    return plot_documentation(name)


def extract(name: str, source: Any, *, label: Any = "shot", **options: Any) -> Any:
    """The data behind canonical plot ``name`` for ``source``, as its view model, undrawn.

    Dispatches on the kind of ``source``: an OMAS ``ODS``/``ODC`` (or a list
    of them) goes to ``vaft.omas.extract_<name>``, a native IMAS
    ``IDSToplevel``/``DBEntry``/handle (or a mapping of IDS name to toplevel)
    to ``vaft.imas.extract_<name>``;
    anything else is refused naming both.  ``label`` and the extraction
    options are those of the matching ``plot_<name>``; a rendering keyword is
    refused: an extraction returns the data model and never draws.
    """
    namespace = _extract_namespace(source)
    return getattr(import_module(namespace), f"extract_{name}")(source, label=label, **options)


_MACHINE_GEOMETRY_VIEWS = {
    "2d": "machine_geometry_poloidal",
    "topview": "machine_geometry_topview",
    "3d": "machine_geometry3d",
}


def _machine_geometry_request(view: str, options: dict) -> str:
    from .machine_geometry import MACHINE_GEOMETRY_FAMILIES

    if view not in _MACHINE_GEOMETRY_VIEWS:
        raise ValueError(f"unknown machine geometry view {view!r}; use '2d', 'topview', or '3d'")
    if options.get("geometry_families") is None and options.get("overlay") is None:
        options["geometry_families"] = MACHINE_GEOMETRY_FAMILIES
    return _MACHINE_GEOMETRY_VIEWS[view]


def extract_machine_geometry(source: Any, *, view: str = "2d", **options: Any) -> GeometryLayers | Geometry3DLayers:
    """Extract the composed machine geometry in R–Z, X–Y or Cartesian 3D."""
    return extract(_machine_geometry_request(view, options), source, **options)


def plot_machine_geometry(source: Any, *, view: str = "2d", **options: Any) -> Any:
    """Plot mapped machine geometry and diagnostics in any of the three views.

    Use ``geometry_families=`` to select diagnostic families and
    ``geometry_manifest=`` to supply provenance for a cross-shot composite.
    Each view requires the coordinates its projection uses.
    """
    name = _machine_geometry_request(view, options)
    return getattr(import_module(_extract_namespace(source)), f"plot_{name}")(source, **options)


def _extract_namespace(source: Any) -> str:
    from collections.abc import Mapping

    item = source[0] if isinstance(source, (list, tuple)) and source else source
    names = {cls.__name__ for cls in type(item).__mro__}
    root = type(item).__module__.partition(".")[0]
    if root == "omas" or names & {"ODS", "ODC"}:
        return "vaft.omas"
    if root == "imas" or names & {"IMASHandle", "HSDSIMASHandle", "IDSEntry"} or isinstance(item, Mapping):
        return "vaft.imas"
    raise TypeError(
        f"vaft.plot.extract reads an OMAS ODS/ODC (vaft.omas.extract_*) or a native IMAS "
        f"IDSToplevel/DBEntry/handle (vaft.imas.extract_*); got {type(item).__name__}"
    )

#: Pre-redesign implementation modules that stay importable as
#: ``vaft.plot.<name>``.  Only the ``LEGACY`` cross-shot statistics (in
#: ``history``) are still exported from the package itself; the other modules
#: are reached by their own path, e.g. ``vaft.plot.time``.
_LEGACY_SUBMODULES = frozenset(
    {"analysis", "history", "mirnov", "onedim", "profile", "soft_x_rays",
     "time", "topview", "twodim", "utils"}
)


def _resolve_legacy(name: str) -> Any:
    module = import_module(f".{LEGACY_MODULES[name]}", __name__)
    return getattr(module, name)


def __getattr__(name: str) -> Any:
    # The names below were deleted in 0.9.0 after their deprecation window;
    # each raises with the replacement the DeprecationWarning used to name.
    if name in REMOVED:
        raise AttributeError(
            f"vaft.plot.{name} was an internal helper and is no longer exported "
            f"({REMOVED[name]}). See vaft.plot.migration_table()."
        )
    if name in RENAMED:
        replacement = RENAMED[name]
        raise AttributeError(
            f"vaft.plot.{name} was renamed to vaft.plot.{replacement} in the "
            f"subject-taxonomy redesign (issue #251, {RENAMED_IN}) and the old "
            f"name was removed in {RENAMED_REMOVAL_RELEASE}; use the new name, or "
            f"vaft.omas.plot_{replacement} to render directly from an ODS. "
            f"See vaft.plot.migration_table()."
        )
    if name in RELOCATED:
        raise AttributeError(
            f"vaft.plot.{name} moved to {RELOCATED[name]}; import it from there. "
            f"The vaft.plot alias was removed in {REMOVAL_RELEASE}. "
            f"See vaft.plot.migration_table()."
        )
    if name in DEPRECATED:
        raise AttributeError(
            f"vaft.plot.{name} was deprecated in {INTRODUCED_IN} and removed in "
            f"{REMOVAL_RELEASE}; use vaft.plot.{DEPRECATED[name]} with a view "
            f"model, or vaft.omas.plot_{DEPRECATED[name]} to render directly "
            f"from an ODS. See vaft.plot.migration_table()."
        )
    if name in LEGACY:
        value = _resolve_legacy(name)
    elif name in _LEGACY_SUBMODULES:
        # Submodule access such as ``vaft.plot.time`` keeps working.
        value = import_module(f".{name}", __name__)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(__all__) | set(LEGACY))
