"""Typed, NumPy-backed view models consumed by the canonical renderers.

Canonical renderers in :mod:`vaft.plot` accept these models and nothing else.
They never see an OMAS ``ODS``/``ODC``, a native IMAS ``IDS``, a ``DBEntry``, a
shot number, a code result, or a file path -- converting those into a view model
is the job of the adapter layers (``vaft.omas.plot_*`` and friends).

Every model is a frozen dataclass whose ``__post_init__`` coerces sequences to
read-only :class:`numpy.ndarray` instances and validates shapes, so a renderer
can assume well-formed arrays without defensive checks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from vaft.validation.validity import is_condemned, record_from_mask

from .display import DisplaySpec

__all__ = [
    "Field2D",
    "Geometry3DLayer",
    "Geometry3DLayers",
    "GeometryLayer",
    "GeometryLayers",
    "Image2D",
    "ImageSequence",
    "LineSeries",
    "Panels",
    "PowerSpectrum",
    "Profile1D",
    "ReferenceSlope",
    "Series",
    "Spectrogram",
    "SpectrogramTrack",
    "STATUSES",
    "Table",
    "TableCell",
    "TableColumn",
    "TextItem",
    "TextPanel",
    "TextSection",
    "TextSummary",
    "ViewModel",
    "WavePowerBudget",
    "as_model_array",
]


# Names of the data-object families that must never reach a renderer.  Matching
# by class name keeps this check free of hard imports on optional dependencies.
_REJECTED_TYPE_NAMES = frozenset(
    {
        "ODS",
        "ODC",
        "CodeParameters",
        "DBEntry",
        "IDSToplevel",
        "IDSStructure",
        "IDSStructArray",
        "IDSPrimitive",
        "IDSEntry",
        "IMASHandle",
        "HSDSIMASHandle",
    }
)


def _reject_data_objects(value: Any, *, where: str) -> None:
    """Raise an actionable ``TypeError`` when a data object is passed as data."""
    for klass in type(value).__mro__:
        if klass.__name__ in _REJECTED_TYPE_NAMES:
            raise TypeError(
                f"{where} received a {type(value).__name__} object. Canonical "
                "vaft.plot renderers accept view models only; build one with the "
                "matching adapter (for example vaft.omas.plot_* for ODS/ODC "
                "inputs, vaft.imas.plot_* for IDS/DBEntry inputs) instead of "
                "passing the data object directly."
            )


def as_model_array(value: Any, *, where: str, dtype: Any = float) -> np.ndarray:
    """Return ``value`` as a read-only ``ndarray``, rejecting data objects.

    When ``value`` is already an ``ndarray`` of the right dtype, a read-only
    *view* is taken rather than freezing the caller's own array: constructing a
    view model must not make the array the caller passed in immutable.
    """
    _reject_data_objects(value, where=where)
    array = np.asarray(value, dtype=dtype)
    if array is value or array.base is not None or np.shares_memory(array, value):
        array = array.view()
    array.flags.writeable = False
    return array


def _frozen_style(style: Mapping[str, Any] | None) -> Mapping[str, Any]:
    return MappingProxyType(dict(style or {}))


@dataclass(frozen=True)
class ViewModel:
    """Marker base class shared by every renderer input model."""


@dataclass(frozen=True)
class Series(ViewModel):
    """One labeled x-y trace, optionally with symmetric or asymmetric error bars."""

    x: np.ndarray
    y: np.ndarray
    label: str = ""
    yerr: np.ndarray | None = None
    style: Mapping[str, Any] = field(default_factory=dict)
    #: IMAS channel validity code for the whole trace: ``0`` (or ``None``)
    #: means valid, any negative value means the data provider or an automatic
    #: check flagged this channel invalid.  Plotting renders that flag; it
    #: never computes it.
    validity: int | None = None
    #: Per-sample validity: ``True`` where the sample is usable.  ``None`` means
    #: every sample is valid, which is not the same as a channel whose
    #: ``validity`` flag is negative.
    valid_mask: np.ndarray | None = None
    #: Structured identity, kept apart so a legend can say each thing once:
    #: ``entry`` is the shot or collection key the trace came from, ``channel``
    #: the canonical channel label (``[5] (9.1 cm, 4.0 cm)``), ``position`` the
    #: stored (R, Z) in metres.  ``label`` remains the composed fallback for
    #: hand-built models.
    entry: str = ""
    channel: str = ""
    position: tuple[float, float] | None = None
    #: What this trace is relative to its channel: ``""`` for the measurement
    #: itself, ``"reconstruction"`` for an equilibrium's prediction of it,
    #: ``"constraint"`` for the value the solver was given.  A
    #: role shares its channel's panel and is named beside it in the legend.
    role: str = ""
    #: The channel's index in its diagnostic array, when the trace is one
    #: channel of an array; identity that survives whatever the label says.
    index: int | None = None
    #: Drawn against the panel's secondary (right-hand) y-axis, for traces
    #: whose scale would vanish beside the primary ones -- one eddy loop
    #: beside the total of all of them.  The secondary axis is labelled by
    #: :attr:`LineSeries.secondary_y_label` / ``secondary_y_unit``.
    secondary: bool = False

    def __post_init__(self) -> None:
        x = as_model_array(self.x, where="Series.x")
        y = as_model_array(self.y, where="Series.y")
        if x.ndim != 1 or y.ndim != 1:
            raise ValueError(
                f"Series.x and Series.y must be 1D; got shapes {x.shape} and {y.shape}"
            )
        if x.size != y.size:
            raise ValueError(
                f"Series.x and Series.y must have equal length; got {x.size} and {y.size}"
            )
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)
        if self.yerr is not None:
            yerr = as_model_array(self.yerr, where="Series.yerr")
            if yerr.shape not in {y.shape, (2, y.size)}:
                raise ValueError(
                    "Series.yerr must match y's shape or be (2, len(y)); "
                    f"got {yerr.shape} for y of length {y.size}"
                )
            object.__setattr__(self, "yerr", yerr)
        if self.valid_mask is not None:
            mask = np.asarray(self.valid_mask, dtype=bool)
            if mask.shape != y.shape:
                raise ValueError(
                    "Series.valid_mask must match y's shape; "
                    f"got {mask.shape} for y of length {y.size}"
                )
            mask.setflags(write=False)
            object.__setattr__(self, "valid_mask", mask)
        if self.validity is not None:
            object.__setattr__(self, "validity", int(self.validity))
        if self.position is not None:
            r, z = self.position
            object.__setattr__(self, "position", (float(r), float(z)))
        object.__setattr__(self, "entry", str(self.entry or ""))
        object.__setattr__(self, "channel", str(self.channel or ""))
        object.__setattr__(self, "role", str(self.role or ""))
        if self.index is not None:
            object.__setattr__(self, "index", int(self.index))
        object.__setattr__(self, "secondary", bool(self.secondary))
        object.__setattr__(self, "style", _frozen_style(self.style))
        object.__setattr__(self, "label", str(self.label))

    @property
    def is_invalid_channel(self) -> bool:
        """Whether the whole trace is flagged invalid.

        The IMAS scalar ``validity`` is "worst state reached": a channel that
        merely holds its last value after the diagnostics window reads ``-2``
        there while every plotted sample before it is a measurement.  So the
        stored per-sample mask is authoritative when present and condemns the
        trace only when it leaves no usable sample; the scalar alone condemns
        it when no mask is stored; a trace nothing has assessed is drawn.  The
        rule is :func:`vaft.validation.validity.is_condemned`.
        """
        return is_condemned(record_from_mask(self.validity, self.valid_mask))

    def to_xarray(self, **attrs: Any) -> Any:
        """This trace as an :class:`xarray.Dataset` with one ``series`` row; see :mod:`vaft.plot._xarray`.

        ``attrs`` are added to the dataset's attributes as given
        (``dd_paths=``, ``plot_name=``); the model itself knows no recipe.
        """
        from ._xarray import line_series_dataset

        return line_series_dataset(LineSeries((self,)), **attrs)


def _as_series_tuple(series: Iterable[Series] | Series, *, where: str) -> tuple[Series, ...]:
    if isinstance(series, Series):
        return (series,)
    _reject_data_objects(series, where=where)
    items = tuple(series)
    for item in items:
        if not isinstance(item, Series):
            raise TypeError(f"{where} entries must be Series; got {type(item).__name__}")
    return items


@dataclass(frozen=True)
class LineSeries(ViewModel):
    """A set of traces sharing one pair of axes: time histories and generic x-y."""

    series: tuple[Series, ...]
    x_label: str = ""
    y_label: str = ""
    x_unit: str = ""
    y_unit: str = ""
    title: str = ""
    x_limits: tuple[float, float] | None = None
    y_limits: tuple[float, float] | None = None
    log_y: bool = False
    #: Resolved display policy (unit/scale/notation) the series were built
    #: with; ``None`` for models assembled outside the display layer.
    display: "DisplaySpec | None" = None
    #: Label and unit of the right-hand axis that :attr:`Series.secondary`
    #: traces are drawn against; unused when no trace is secondary.
    secondary_y_label: str = ""
    secondary_y_unit: str = ""
    #: Reference markers (:class:`ReferenceLine`) use the same already-scaled
    #: coordinates as the traces. Horizontal markers use the display unit of
    #: the primary (left) y axis.
    reference_lines: tuple[ReferenceLine, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "series", _as_series_tuple(self.series, where="LineSeries.series")
        )
        object.__setattr__(
            self, "reference_lines",
            _reference_lines(self.reference_lines, where="LineSeries.reference_lines"),
        )
        if self.log_y:
            for line in self.reference_lines:
                ends = (line.x,) if line.x_end is None else (line.x, line.x_end)
                if line.axis == "y" and min(ends) <= 0.0:
                    # A log axis has no place for it: it would vanish, not show.
                    raise ValueError(
                        f"LineSeries.reference_lines: horizontal marker {line.label or line.x!r} at "
                        f"{ends} is not positive and cannot be drawn on a log y axis"
                    )
        for name in ("x_limits", "y_limits"):
            limits = getattr(self, name)
            if limits is not None:
                low, high = (float(limits[0]), float(limits[1]))
                object.__setattr__(self, name, (low, high))

    def to_xarray(self, **attrs: Any) -> Any:
        """The traces as an :class:`xarray.Dataset` on ``(series, sample)``, NaN-padded with a ``length`` coordinate; see :mod:`vaft.plot._xarray`.

        ``attrs`` are added to the dataset's attributes as given
        (``dd_paths=``, ``plot_name=``); the model itself knows no recipe.
        """
        from ._xarray import line_series_dataset

        return line_series_dataset(self, **attrs)


@dataclass(frozen=True)
class ReferenceLine(ViewModel):
    """A reference marker on one axis of a line or profile plot.

    With ``axis="x"`` (the default) it is a vertical marker on the abscissa:
    the magnetic axis, a limiter, the double-null point of a scan.  With
    ``axis="y"`` it is a horizontal reference value: a measurement a scan is
    compared with, an operating limit.  ``x`` is the position on that axis
    for either orientation.  Both ``x`` and ``x_end`` use the model's already-scaled
    coordinates.  For a primary y axis in kA, use ``ReferenceLine(2, axis="y")``
    for 2 kA (2000 A).  Renderers do not apply the display scale again.

    ``label`` joins the legend when set.  Leave it empty to draw an unlabelled
    line, for example the second of a pair.
    ``style`` overrides the renderer's dotted grey default.  With ``x_end``
    the marker is the shaded interval ``[x, x_end]`` on that axis instead of a
    line -- the radial span a diagnostic measured, or the range of a quantity
    an experiment covered.  A reference value or range is not an uncertainty:
    a measured error belongs on :attr:`Series.yerr`, which draws its own band.
    """

    x: float
    label: str = ""
    style: Mapping[str, Any] = field(default_factory=dict)
    x_end: float | None = None
    axis: str = "x"

    def __post_init__(self) -> None:
        object.__setattr__(self, "x", float(self.x))
        object.__setattr__(self, "style", dict(self.style))
        if self.x_end is not None:
            object.__setattr__(self, "x_end", float(self.x_end))
        if self.axis not in ("x", "y"):
            raise ValueError(f"ReferenceLine.axis must be 'x' or 'y'; got {self.axis!r}")
        if self.axis == "y" and not all(np.isfinite(v) for v in (self.x, self.x_end) if v is not None):
            # A horizontal marker is new, so it is held to a finite value; a
            # vertical one keeps the tolerance it always had.
            raise ValueError(f"ReferenceLine: a horizontal marker needs a finite value; got {self.x!r}, {self.x_end!r}")


def _reference_lines(lines: Iterable[ReferenceLine], *, where: str) -> tuple[ReferenceLine, ...]:
    lines = tuple(lines)
    for line in lines:
        if not isinstance(line, ReferenceLine):
            raise TypeError(f"{where} holds ReferenceLine entries; got {type(line).__name__}")
    return lines


@dataclass(frozen=True)
class Profile1D(ViewModel):
    """One or more 1D profiles sharing a radial coordinate label."""

    series: tuple[Series, ...]
    coordinate_label: str = ""
    y_label: str = ""
    y_unit: str = ""
    title: str = ""
    x_limits: tuple[float, float] | None = None
    #: Resolved display policy (unit/scale/notation); see :class:`LineSeries`.
    display: "DisplaySpec | None" = None
    #: Reference markers (:class:`ReferenceLine`): vertical in the abscissa's
    #: coordinate, or horizontal in the profile's own unit.
    reference_lines: tuple["ReferenceLine", ...] = ()
    #: How a derived profile was formed, as plain JSON-serialisable values: a
    #: profile gradient carries the resolved record of
    #: :func:`vaft.process.profile_gradients.profile_gradient` here.
    #: ``to_xarray`` writes it to the ``metadata`` attribute.
    metadata: Mapping[str, Any] = field(default_factory=dict)
    #: Fixed y range in display units; ``None`` autoscales.  A sequence of
    #: cuts of one figure keeps the full figure's range.
    y_limits: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "series", _as_series_tuple(self.series, where="Profile1D.series")
        )
        object.__setattr__(self, "metadata", dict(self.metadata or {}))
        for name in ("x_limits", "y_limits"):
            limits = getattr(self, name)
            if limits is not None:
                object.__setattr__(self, name, (float(limits[0]), float(limits[1])))
        object.__setattr__(
            self, "reference_lines",
            _reference_lines(self.reference_lines, where="Profile1D.reference_lines"),
        )

    def to_xarray(self, **attrs: Any) -> Any:
        """The profiles as an :class:`xarray.Dataset` on ``(series, sample)``; see :mod:`vaft.plot._xarray`.

        ``attrs`` are added to the dataset's attributes as given
        (``dd_paths=``, ``plot_name=``); the model itself knows no recipe.
        """
        from ._xarray import profile_dataset

        return profile_dataset(self, **attrs)


@dataclass(frozen=True)
class Field2D(ViewModel):
    """A scalar field sampled on an ``(r, z)`` grid, e.g. a poloidal flux map."""

    r: np.ndarray
    z: np.ndarray
    values: np.ndarray
    value_label: str = ""
    x_label: str = "R [m]"
    y_label: str = "Z [m]"
    title: str = ""
    contour_levels: int | Sequence[float] | None = None
    filled: bool = True
    aspect_equal: bool = True
    overlays: tuple["GeometryLayer", ...] = ()
    #: Extra line contours drawn thin and grey beneath the main ones -- the
    #: flux surfaces outside the plasma when the main levels span the plasma.
    secondary_levels: Sequence[float] | None = None
    #: Whether the value axis deserves a colorbar; a map whose levels are
    #: themselves the message (normalised flux at fixed steps) does without.
    colorbar: bool = True
    #: The display policy's resolution of the value unit, when the builder
    #: applied one; ``value_label`` already carries the unit it names.
    display: "DisplaySpec | None" = None
    #: ``"linear"`` or ``"log"``: how the value axis and its colours are
    #: spaced.  A field whose interest is spread over decades -- a connection
    #: length running from a metre to the tracing limit -- is unreadable on a
    #: linear ramp, where every value below the top decade shares one colour.
    #: ``"log"`` requires strictly positive values, so a caller masks the
    #: zeros first; ``value_label`` should say the axis is logarithmic.
    value_scale: str = "linear"
    #: What happens to values outside ``contour_levels``: ``"neither"`` leaves
    #: them blank, ``"min"``/``"max"``/``"both"`` saturate them at the end
    #: colours.  Levels chosen from a percentile need this -- otherwise the
    #: points the percentile deliberately excluded come out as holes in the
    #: map, indistinguishable from missing data.  Matplotlib needs telling;
    #: Plotly clamps to its level range already, so the two agree either way.
    extend: str = "neither"
    #: Where the main contours are drawn, as a boolean ``(len(z), len(r))``
    #: grid; ``None`` draws them everywhere.  A flux map confines its plasma
    #: levels to the plasma, since the same psi values recur beside the coils.
    region: np.ndarray | None = None
    #: How a derived annotation of the map was formed, as plain
    #: JSON-serialisable values: the rational-surface overlay records the
    #: resolved surfaces and the slice they came from here.
    #: ``to_xarray`` writes it to the ``metadata`` attribute.
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", dict(self.metadata or {}))
        r = as_model_array(self.r, where="Field2D.r")
        z = as_model_array(self.z, where="Field2D.z")
        values = as_model_array(self.values, where="Field2D.values")
        if r.ndim != 1 or z.ndim != 1:
            raise ValueError("Field2D.r and Field2D.z must be 1D grid axes")
        if values.shape != (z.size, r.size):
            raise ValueError(
                "Field2D.values must have shape (len(z), len(r)); got "
                f"{values.shape} for len(z)={z.size} and len(r)={r.size}"
            )
        object.__setattr__(self, "r", r)
        object.__setattr__(self, "z", z)
        object.__setattr__(self, "values", values)
        if self.region is not None:
            region = np.asarray(self.region, dtype=bool)
            if region.shape != values.shape:
                raise ValueError(
                    f"Field2D.region must match values shape {values.shape}; got {region.shape}"
                )
            object.__setattr__(self, "region", region)
        if self.secondary_levels is not None:
            secondary = as_model_array(self.secondary_levels, where="Field2D.secondary_levels")
            object.__setattr__(self, "secondary_levels", tuple(float(v) for v in np.sort(secondary)))
        if self.contour_levels is not None and not isinstance(self.contour_levels, int):
            object.__setattr__(
                self,
                "contour_levels",
                as_model_array(self.contour_levels, where="Field2D.contour_levels"),
            )
        if self.value_scale not in ("linear", "log"):
            raise ValueError(
                'Field2D.value_scale must be "linear" or "log"; got '
                f"{self.value_scale!r}"
            )
        if self.value_scale == "log":
            positive = values[np.isfinite(values)]
            if positive.size and positive.min() <= 0.0:
                raise ValueError(
                    "Field2D.value_scale='log' needs strictly positive "
                    f"values; the smallest finite one is {positive.min()!r}. "
                    "Mask the non-positive cells rather than clipping them, "
                    "so the map shows where there is no value instead of "
                    "inventing the smallest one."
                )
        if self.extend not in ("neither", "min", "max", "both"):
            raise ValueError(
                'Field2D.extend must be one of "neither", "min", "max", "both"; '
                f"got {self.extend!r}"
            )
        object.__setattr__(self, "overlays", tuple(self.overlays))

    def to_xarray(self, **attrs: Any) -> Any:
        """``values(z, r)`` with the grid as coordinates and the overlays padded on ``(overlay_layer, overlay_point)``; see :mod:`vaft.plot._xarray`.

        ``attrs`` are added to the dataset's attributes as given
        (``dd_paths=``, ``plot_name=``); the model itself knows no recipe.
        """
        from ._xarray import field_dataset

        return field_dataset(self, **attrs)


@dataclass(frozen=True)
class GeometryLayer(ViewModel):
    """One geometric element drawn in a machine view.

    ``kind`` selects how the coordinates are drawn: ``polyline`` connects the
    points, ``polygon`` additionally closes the outline, ``points`` draws
    markers only, and ``text`` writes ``label`` at the single coordinate it
    holds (an annotation, never a legend entry).  Coordinates are named
    ``r``/``z`` for poloidal views and reused as ``x``/``y`` for top views.
    """

    r: np.ndarray
    z: np.ndarray
    kind: str = "polyline"
    label: str = ""
    style: Mapping[str, Any] = field(default_factory=dict)
    #: Which input this layer came from, when several are drawn in one view.
    #: A renderer colours a stack by entry, so every layer of one machine
    #: shares a colour and the legend names machines rather than parts.  Empty
    #: for a single-input view, which keeps the recipe's own styling.
    entry: str = ""
    #: What the layer belongs to when that matters beyond drawing it:
    #: ``"equilibrium"`` marks the plasma's own outline and axis, which move
    #: between shots and times and therefore never size a canvas;
    #: empty for the machine -- wall, coils, sensors -- which does.
    role: str = ""

    KINDS = ("polyline", "polygon", "points", "text")

    def __post_init__(self) -> None:
        if self.kind not in self.KINDS:
            raise ValueError(
                f"GeometryLayer.kind must be one of {self.KINDS}; got {self.kind!r}"
            )
        r = as_model_array(self.r, where="GeometryLayer.r")
        z = as_model_array(self.z, where="GeometryLayer.z")
        if r.ndim != 1 or z.ndim != 1 or r.size != z.size:
            raise ValueError(
                "GeometryLayer.r and GeometryLayer.z must be 1D and equal length; "
                f"got shapes {r.shape} and {z.shape}"
            )
        if self.kind == "text" and (r.size != 1 or not str(self.label)):
            raise ValueError("a text GeometryLayer holds one coordinate and a non-empty label")
        object.__setattr__(self, "r", r)
        object.__setattr__(self, "z", z)
        object.__setattr__(self, "style", _frozen_style(self.style))
        object.__setattr__(self, "label", str(self.label))
        object.__setattr__(self, "role", str(self.role))

    def to_xarray(self, **attrs: Any) -> Any:
        """This layer as a one-layer :class:`xarray.Dataset`; see :mod:`vaft.plot._xarray`.

        ``attrs`` are added to the dataset's attributes as given
        (``dd_paths=``, ``plot_name=``); the model itself knows no recipe.
        """
        from ._xarray import geometry_layers_dataset

        return geometry_layers_dataset(GeometryLayers((self,)), **attrs)


@dataclass(frozen=True)
class GeometryLayers(ViewModel):
    """A stack of geometry layers drawn into one equal-aspect view."""

    layers: tuple[GeometryLayer, ...]
    x_label: str = "R [m]"
    y_label: str = "Z [m]"
    title: str = ""
    aspect_equal: bool = True
    #: Whether the labelled layers deserve a legend; a view whose parts are
    #: named where they are drawn (annotated coils) does without.
    legend: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.layers, GeometryLayer):
            object.__setattr__(self, "layers", (self.layers,))
            return
        _reject_data_objects(self.layers, where="GeometryLayers.layers")
        layers = tuple(self.layers)
        for layer in layers:
            if not isinstance(layer, GeometryLayer):
                raise TypeError(
                    f"GeometryLayers.layers entries must be GeometryLayer; "
                    f"got {type(layer).__name__}"
                )
        object.__setattr__(self, "layers", layers)

    def to_xarray(self, **attrs: Any) -> Any:
        """``r``/``z`` padded on ``(layer, point)`` with the layers' kind, label and ``length`` as coordinates; see :mod:`vaft.plot._xarray`.

        ``attrs`` are added to the dataset's attributes as given
        (``dd_paths=``, ``plot_name=``); the model itself knows no recipe.
        """
        from ._xarray import geometry_layers_dataset

        return geometry_layers_dataset(self, **attrs)


@dataclass(frozen=True)
class Geometry3DLayer(ViewModel):
    """One polyline or point cloud drawn in machine Cartesian coordinates.

    ``x``/``y``/``z`` are metres on the right-handed axes of
    :func:`vaft.machine_mapping.conventions.cylindrical_to_cartesian` (IMAS
    ``phi`` counter-clockwise from above).  ``label`` is the legend entry --
    usually set on one layer of a set only -- while ``group`` names the
    subsystem the layer belongs to as a ``/``-separated path
    (``"coils_non_axisymmetric/RMP/sector 3"``): the Plotly legend group, the
    block tree of a VTK multiblock export and the K3D object name.

    This model is the *lightweight* 3-D contract: points and polylines --
    filaments, rings, diagnostic positions, sight lines, trajectories.
    Surfaces, structured or unstructured grids and fields on them are not
    layers; they belong to a scientific mesh representation, which VAFT does
    not have yet (Open: #909, #1100), and are not to be faked by stacking
    polylines into a surface.
    """

    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    kind: str = "polyline"
    label: str = ""
    style: Mapping[str, Any] = field(default_factory=dict)
    group: str = ""

    KINDS = ("polyline", "points")

    def __post_init__(self) -> None:
        if self.kind not in self.KINDS:
            raise ValueError(
                f"Geometry3DLayer.kind must be one of {self.KINDS}; got {self.kind!r}"
            )
        x = as_model_array(self.x, where="Geometry3DLayer.x")
        y = as_model_array(self.y, where="Geometry3DLayer.y")
        z = as_model_array(self.z, where="Geometry3DLayer.z")
        if not (x.ndim == y.ndim == z.ndim == 1 and x.size == y.size == z.size):
            raise ValueError(
                "Geometry3DLayer.x/y/z must be 1D and equal length; got shapes "
                f"{x.shape}, {y.shape} and {z.shape}"
            )
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)
        object.__setattr__(self, "z", z)
        object.__setattr__(self, "style", _frozen_style(self.style))
        object.__setattr__(self, "label", str(self.label))
        object.__setattr__(self, "group", str(self.group).strip("/"))

    def to_xarray(self, **attrs: Any) -> Any:
        """This layer as a one-layer :class:`xarray.Dataset`; see :mod:`vaft.plot._xarray`.

        ``attrs`` are added to the dataset's attributes as given
        (``dd_paths=``, ``plot_name=``); the model itself knows no recipe.
        """
        from ._xarray import geometry_3d_layers_dataset

        return geometry_3d_layers_dataset(Geometry3DLayers((self,)), **attrs)


@dataclass(frozen=True)
class Geometry3DLayers(ViewModel):
    """A stack of 3D geometry layers drawn into one machine-coordinate view.

    Rendered by Matplotlib and Plotly through ``backend=``; converted to
    PyVista/VTK (and so ParaView) by :mod:`vaft.plot.pyvista` and to K3D by
    :mod:`vaft.plot.k3d`, which keep each layer's ``group`` as its
    block/object identity.
    """

    layers: tuple[Geometry3DLayer, ...]
    x_label: str = "x [m]"
    y_label: str = "y [m]"
    z_label: str = "z [m]"
    title: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.layers, Geometry3DLayer):
            object.__setattr__(self, "layers", (self.layers,))
            return
        _reject_data_objects(self.layers, where="Geometry3DLayers.layers")
        layers = tuple(self.layers)
        for layer in layers:
            if not isinstance(layer, Geometry3DLayer):
                raise TypeError(
                    f"Geometry3DLayers.layers entries must be Geometry3DLayer; "
                    f"got {type(layer).__name__}"
                )
        object.__setattr__(self, "layers", layers)

    def to_xarray(self, **attrs: Any) -> Any:
        """``x``/``y``/``z`` padded on ``(layer, point)``; see :mod:`vaft.plot._xarray`.

        ``attrs`` are added to the dataset's attributes as given
        (``dd_paths=``, ``plot_name=``); the model itself knows no recipe.
        """
        from ._xarray import geometry_3d_layers_dataset

        return geometry_3d_layers_dataset(self, **attrs)


@dataclass(frozen=True)
class Image2D(ViewModel):
    """A raster image in pixel space, e.g. one camera frame, with optional overlays.

    Unlike :class:`Field2D` (a scalar field on a physical ``(r, z)`` grid,
    rendered as contours), ``values`` is drawn directly with ``imshow`` --
    the right tool for a dense pixel raster, where a per-pixel contour
    computation would be both far too slow and would destroy the image's own
    detail. ``overlays`` reuses :class:`GeometryLayer`, with its ``r``/``z``
    fields holding pixel *column*/*row* coordinates instead of physical
    machine coordinates -- the same drawing code applies unchanged, since
    :func:`~vaft.plot.renderers.geometry.draw_geometry_layer` never assumes a
    particular coordinate system.
    """

    values: np.ndarray
    value_label: str = ""
    x_label: str = "Column"
    y_label: str = "Row"
    title: str = ""
    cmap: str = "gray"
    vmin: float | None = None
    vmax: float | None = None
    origin: str = "upper"
    aspect_equal: bool = True
    overlays: tuple[GeometryLayer, ...] = ()

    def __post_init__(self) -> None:
        values = as_model_array(self.values, where="Image2D.values")
        if values.ndim != 2:
            raise ValueError(f"Image2D.values must be 2D; got shape {values.shape}")
        object.__setattr__(self, "values", values)
        if self.origin not in ("upper", "lower"):
            raise ValueError(f"Image2D.origin must be 'upper' or 'lower'; got {self.origin!r}")
        if isinstance(self.overlays, GeometryLayer):
            object.__setattr__(self, "overlays", (self.overlays,))
        else:
            _reject_data_objects(self.overlays, where="Image2D.overlays")
            overlays = tuple(self.overlays)
            for layer in overlays:
                if not isinstance(layer, GeometryLayer):
                    raise TypeError(
                        f"Image2D.overlays entries must be GeometryLayer; got {type(layer).__name__}"
                    )
            object.__setattr__(self, "overlays", overlays)
        if self.vmin is not None:
            object.__setattr__(self, "vmin", float(self.vmin))
        if self.vmax is not None:
            object.__setattr__(self, "vmax", float(self.vmax))

    def to_xarray(self, **attrs: Any) -> Any:
        """``values(row, column)`` with the overlays padded on ``(overlay_layer, overlay_point)``; see :mod:`vaft.plot._xarray`.

        ``attrs`` are added to the dataset's attributes as given
        (``dd_paths=``, ``plot_name=``); the model itself knows no recipe.
        """
        from ._xarray import image_dataset

        return image_dataset(self, **attrs)


@dataclass(frozen=True)
class ImageSequence(ViewModel):
    """A sequence of raster frames sharing one color scale, e.g. an animation.

    ``vmin``/``vmax`` default to the sequence's own overall min/max so every
    frame is drawn on the same intensity scale, keeping frames directly
    comparable -- explicit values override that.
    """

    frames: tuple[np.ndarray, ...]
    time: np.ndarray
    value_label: str = ""
    x_label: str = "Column"
    y_label: str = "Row"
    title: str = ""
    cmap: str = "gray"
    vmin: float | None = None
    vmax: float | None = None
    origin: str = "upper"
    aspect_equal: bool = True

    def __post_init__(self) -> None:
        _reject_data_objects(self.frames, where="ImageSequence.frames")
        frames = tuple(
            as_model_array(frame, where="ImageSequence.frames[i]") for frame in self.frames
        )
        if not frames:
            raise ValueError("ImageSequence.frames must contain at least one frame")
        shape = frames[0].shape
        for frame in frames:
            if frame.ndim != 2:
                raise ValueError(f"ImageSequence frames must be 2D; got shape {frame.shape}")
            if frame.shape != shape:
                raise ValueError("ImageSequence frames must all share the same shape")
        object.__setattr__(self, "frames", frames)

        time = as_model_array(self.time, where="ImageSequence.time")
        if time.ndim != 1 or time.size != len(frames):
            raise ValueError(
                f"ImageSequence.time must be 1D with length {len(frames)}; got shape {time.shape}"
            )
        object.__setattr__(self, "time", time)

        if self.origin not in ("upper", "lower"):
            raise ValueError(f"ImageSequence.origin must be 'upper' or 'lower'; got {self.origin!r}")
        vmin = self.vmin if self.vmin is not None else min(float(f.min()) for f in frames)
        vmax = self.vmax if self.vmax is not None else max(float(f.max()) for f in frames)
        object.__setattr__(self, "vmin", float(vmin))
        object.__setattr__(self, "vmax", float(vmax))

    def to_xarray(self, **attrs: Any) -> Any:
        """``frames(time, row, column)``; see :mod:`vaft.plot._xarray`.

        ``attrs`` are added to the dataset's attributes as given
        (``dd_paths=``, ``plot_name=``); the model itself knows no recipe.
        """
        from ._xarray import image_sequence_dataset

        return image_sequence_dataset(self, **attrs)


@dataclass(frozen=True)
class SpectrogramTrack:
    """A frequency-versus-time line drawn over a spectrogram.

    ``frequency`` is NaN where the line is undefined, so the renderer leaves a
    gap there instead of joining the valid stretches across it.
    """

    time: np.ndarray
    frequency: np.ndarray
    label: str = ""
    style: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        time = np.asarray(self.time, dtype=float).reshape(-1)
        frequency = np.asarray(self.frequency, dtype=float).reshape(-1)
        if time.shape != frequency.shape:
            raise ValueError(
                "SpectrogramTrack.time and frequency must have equal length; "
                f"got {time.size} and {frequency.size}"
            )
        object.__setattr__(self, "time", time)
        object.__setattr__(self, "frequency", frequency)
        object.__setattr__(self, "style", dict(self.style or {}))


@dataclass(frozen=True)
class Spectrogram(ViewModel):
    """Time-frequency magnitude map on a ``(frequency, time)`` grid."""

    time: np.ndarray
    frequency: np.ndarray
    magnitude: np.ndarray
    x_label: str = "Time [s]"
    y_label: str = "Frequency [Hz]"
    value_label: str = "Magnitude"
    title: str = ""
    max_frequency: float | None = None
    cmap: str = "hot_r"
    #: A tracked spectral ridge drawn over the map: one frequency
    #: per ``ridge_time``, NaN where no ridge was found.  ``None`` draws none.
    ridge_time: np.ndarray | None = None
    ridge_frequency: np.ndarray | None = None
    ridge_label: str = ""
    #: Predicted frequency tracks drawn over the map, e.g. the
    #: ``mode_overlay=`` lines; ``tracks_title`` heads their legend and names
    #: the model that drew them.
    tracks: tuple[SpectrogramTrack, ...] = ()
    tracks_title: str = ""
    #: How a derived annotation was formed, as plain JSON-serialisable values
    #: (the ``mode_overlay`` request, model, provenance and tracks).
    #: ``to_xarray`` writes it to the ``metadata`` attribute.
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "tracks", tuple(self.tracks or ()))
        object.__setattr__(self, "metadata", dict(self.metadata or {}))
        if (self.ridge_time is None) != (self.ridge_frequency is None):
            raise ValueError("Spectrogram.ridge_time and ridge_frequency are given together or not at all")
        if self.ridge_time is not None:
            ridge_time = np.asarray(self.ridge_time, dtype=float).reshape(-1)
            ridge_frequency = np.asarray(self.ridge_frequency, dtype=float).reshape(-1)
            if ridge_time.shape != ridge_frequency.shape:
                raise ValueError(
                    "Spectrogram.ridge_time and ridge_frequency must have equal length; "
                    f"got {ridge_time.size} and {ridge_frequency.size}"
                )
            object.__setattr__(self, "ridge_time", ridge_time)
            object.__setattr__(self, "ridge_frequency", ridge_frequency)
        time = as_model_array(self.time, where="Spectrogram.time")
        frequency = as_model_array(self.frequency, where="Spectrogram.frequency")
        magnitude = as_model_array(self.magnitude, where="Spectrogram.magnitude")
        if time.ndim != 1 or frequency.ndim != 1:
            raise ValueError("Spectrogram.time and Spectrogram.frequency must be 1D")
        if magnitude.shape != (frequency.size, time.size):
            raise ValueError(
                "Spectrogram.magnitude must have shape (len(frequency), len(time)); "
                f"got {magnitude.shape} for len(frequency)={frequency.size} and "
                f"len(time)={time.size}"
            )
        object.__setattr__(self, "time", time)
        object.__setattr__(self, "frequency", frequency)
        object.__setattr__(self, "magnitude", magnitude)
        if self.max_frequency is not None:
            object.__setattr__(self, "max_frequency", float(self.max_frequency))

    @classmethod
    def from_result(cls, result: Any, **overrides: Any) -> "Spectrogram":
        """Build from any object exposing ``time``/``frequency``/``magnitude``.

        This accepts the result of
        :func:`vaft.process.magnetics.compute_mirnov_spectrogram` directly.
        """
        return cls(
            time=result.time,
            frequency=result.frequency,
            magnitude=result.magnitude,
            **overrides,
        )

    def to_xarray(self, **attrs: Any) -> Any:
        """``magnitude(frequency, time)``; see :mod:`vaft.plot._xarray`.

        ``attrs`` are added to the dataset's attributes as given
        (``dd_paths=``, ``plot_name=``); the model itself knows no recipe.
        """
        from ._xarray import spectrogram_dataset

        return spectrogram_dataset(self, **attrs)


@dataclass(frozen=True)
class ReferenceSlope:
    """One caller-supplied power-law guide line for a log-log spectrum plot.

    ``slope`` is any number the caller wants drawn.  VAFT ships no slope
    constants and attaches no meaning to any value: whether a guide represents a
    turbulence cascade, an instrument roll-off, or nothing at all is the
    caller's assertion, made in ``label``.

    When ``anchor`` is ``None`` the guide is positioned to pass through the
    measured PSD at the geometric-mean frequency of the drawn range -- a
    deterministic, purely numerical choice.  Pass ``anchor=(frequency, psd)`` to
    place it explicitly, for instance to offset a guide off the data for
    legibility.
    """

    slope: float
    label: str = ""
    anchor: tuple[float, float] | None = None
    style: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "slope", float(self.slope))
        object.__setattr__(self, "label", str(self.label))
        if self.anchor is not None:
            frequency, psd = (float(self.anchor[0]), float(self.anchor[1]))
            if frequency <= 0 or psd <= 0:
                raise ValueError(
                    "ReferenceSlope.anchor must be positive in both coordinates to "
                    f"place a line on log-log axes; got ({frequency}, {psd})"
                )
            object.__setattr__(self, "anchor", (frequency, psd))
        object.__setattr__(self, "style", _frozen_style(self.style))


@dataclass(frozen=True)
class PowerSpectrum(ViewModel):
    """A power spectral density, with optional fitted segments and guide lines.

    ``fits`` are drawn segments the caller has already computed (typically from
    :func:`vaft.process.fluctuation.fit_power_law_spectrum`); ``reference_slopes``
    are comparison guides; ``marker_frequencies`` are labeled vertical lines, for
    a characteristic frequency the caller wants to mark.  All three default to
    empty -- nothing is drawn that the caller did not ask for, and no value is
    given a physical name here.
    """

    frequency: np.ndarray
    psd: np.ndarray
    fits: tuple[Series, ...] = ()
    reference_slopes: tuple[ReferenceSlope, ...] = ()
    marker_frequencies: tuple[tuple[float, str], ...] = ()
    label: str = ""
    x_label: str = "Frequency [Hz]"
    y_label: str = "PSD"
    title: str = ""
    log_x: bool = True
    log_y: bool = True
    x_limits: tuple[float, float] | None = None
    y_limits: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        frequency = as_model_array(self.frequency, where="PowerSpectrum.frequency")
        psd = as_model_array(self.psd, where="PowerSpectrum.psd")
        if frequency.ndim != 1 or psd.ndim != 1:
            raise ValueError(
                "PowerSpectrum.frequency and PowerSpectrum.psd must be 1D; "
                f"got shapes {frequency.shape} and {psd.shape}"
            )
        if frequency.size != psd.size:
            raise ValueError(
                "PowerSpectrum.frequency and PowerSpectrum.psd must have equal "
                f"length; got {frequency.size} and {psd.size}"
            )
        object.__setattr__(self, "frequency", frequency)
        object.__setattr__(self, "psd", psd)
        object.__setattr__(self, "fits", _as_series_tuple(self.fits, where="PowerSpectrum.fits"))

        if isinstance(self.reference_slopes, ReferenceSlope):
            slopes: tuple[ReferenceSlope, ...] = (self.reference_slopes,)
        else:
            _reject_data_objects(self.reference_slopes, where="PowerSpectrum.reference_slopes")
            slopes = tuple(
                item if isinstance(item, ReferenceSlope) else ReferenceSlope(slope=item)
                for item in self.reference_slopes
            )
        object.__setattr__(self, "reference_slopes", slopes)

        markers = []
        for entry in self.marker_frequencies:
            if isinstance(entry, (int, float)):
                markers.append((float(entry), ""))
            else:
                markers.append((float(entry[0]), str(entry[1])))
        object.__setattr__(self, "marker_frequencies", tuple(markers))

        for name in ("x_limits", "y_limits"):
            limits = getattr(self, name)
            if limits is not None:
                object.__setattr__(self, name, (float(limits[0]), float(limits[1])))
        object.__setattr__(self, "label", str(self.label))

    @classmethod
    def from_result(cls, result: Any, **overrides: Any) -> "PowerSpectrum":
        """Build from any object exposing ``frequency``/``psd``.

        This accepts a :class:`vaft.process.fluctuation.FluctuationSpectrum`
        directly.  Fitted segments are *not* generated here: pass them through
        ``fits=`` if you want them drawn, so the model never invents a curve the
        caller did not compute.
        """
        overrides.setdefault("y_label", f"PSD [{result.units}]" if getattr(result, "units", "") else "PSD")
        return cls(frequency=result.frequency, psd=result.psd, **overrides)

    def to_xarray(self, **attrs: Any) -> Any:
        """``psd(frequency)`` with the fits padded on ``(fit, fit_sample)``; see :mod:`vaft.plot._xarray`.

        ``attrs`` are added to the dataset's attributes as given
        (``dd_paths=``, ``plot_name=``); the model itself knows no recipe.
        """
        from ._xarray import power_spectrum_dataset

        return power_spectrum_dataset(self, **attrs)


@dataclass(frozen=True)
class TextPanel(ViewModel):
    """A panel of text lines -- global quantities beside a figure's plots.

    Used inside :class:`Panels` for the values a slice summary states rather
    than draws.  Each line is already formatted by the
    builder, unit included, so the renderer only places the text.
    """

    lines: tuple[str, ...]
    title: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "lines", tuple(str(line) for line in self.lines))
        object.__setattr__(self, "title", str(self.title))

    def to_xarray(self, **attrs: Any) -> Any:
        """The lines as a ``line`` coordinate of an otherwise empty :class:`xarray.Dataset`; see :mod:`vaft.plot._xarray`.

        ``attrs`` are added to the dataset's attributes as given
        (``dd_paths=``, ``plot_name=``); the model itself knows no recipe.
        """
        from ._xarray import text_panel_dataset

        return text_panel_dataset(self, **attrs)


@dataclass(frozen=True)
class Panels(ViewModel):
    """A grid of view models rendered into one figure.

    Multi-axis renderers stay inside the single renderer contract by taking a
    ``Panels`` model and returning ``(Figure, ndarray[Axes])``.
    """

    models: tuple[ViewModel, ...]
    nrows: int | None = None
    ncols: int = 1
    share_x: bool = True
    share_y: bool = False
    suptitle: str = ""
    squeeze: bool = False
    #: Per-model renderer defaults, one mapping per model, applied beneath the
    #: caller's own keyword arguments -- how an overview asks its members for
    #: ``validity="mask"`` without forcing that on every individual plot.
    member_styles: tuple[Mapping[str, Any], ...] | None = None
    #: Where each grid slot sits when panels are not all the same size, as
    #: ``(row, col, rowspan, colspan)`` per slot in slot order -- one entry per
    #: model.  ``None`` fills the ``nrows x ncols`` grid in order.  A 2-D map that deserves the height of three stacked profiles
    #: is expressed here rather than by drawing three copies of it.
    spans: tuple[tuple[int, int, int, int], ...] | None = None
    #: Draw one legend for the whole figure instead of one per panel.  Set it
    #: when every panel carries the same series -- a grid of channels measured
    #: and forward-modeled the same way -- where a per-axes legend is the same
    #: three entries repeated N times, on top of the data it explains.  The
    #: entries come from the first panel, so the panels must agree; a figure
    #: whose panels show different quantities wants its per-panel legends.
    share_legend: bool = False
    #: Axis links between panels, as ``(axis, slots)`` with ``axis`` ``"x"`` or
    #: ``"y"`` and ``slots`` the panel indices that zoom and pan together
    #: (composed figures).  Unlike ``share_x``, which ties a whole regular grid, a
    #: link names exactly the panels that share a coordinate -- the stacked
    #: time traces of a composed figure, not the R-Z map beside them.
    links: tuple[tuple[str, tuple[int, ...]], ...] = ()
    #: Mark the panels ``(a)``, ``(b)``, ... in slot order, the way a
    #: publication figure refers to them.
    panel_labels: bool = False
    #: The widest a presentation format draws this figure, in inches: a
    #: stack read as a narrow column beside another figure on a slide.  A
    #: format no wider keeps its own width; an explicit ``figsize=`` wins.
    max_width_in: float | None = None
    #: Centre the suptitle over the panels' columns rather than the canvas,
    #: for a figure whose right margin (a secondary axis) shifts the two.
    title_over_axes: bool = False

    def __post_init__(self) -> None:
        _reject_data_objects(self.models, where="Panels.models")
        models = tuple(self.models)
        if self.member_styles is not None:
            styles = tuple(_frozen_style(s) for s in self.member_styles)
            if len(styles) != len(models):
                raise ValueError(
                    f"Panels.member_styles has {len(styles)} entries for {len(models)} models"
                )
            object.__setattr__(self, "member_styles", styles)
        if not models:
            raise ValueError("Panels.models must contain at least one view model")
        for model in models:
            if not isinstance(model, ViewModel) or isinstance(model, Panels):
                raise TypeError(
                    "Panels.models entries must be non-nested view models; got "
                    f"{type(model).__name__}"
                )
        object.__setattr__(self, "models", models)
        ncols = max(1, int(self.ncols))
        occupied = len(models)
        nrows = self.nrows
        nrows = -(-occupied // ncols) if nrows is None else max(1, int(nrows))
        if nrows * ncols < occupied:
            raise ValueError(
                f"Panels grid {nrows}x{ncols} cannot hold {occupied} panels"
            )
        if self.spans is not None:
            spans = tuple(tuple(int(v) for v in span) for span in self.spans)
            if len(spans) != occupied:
                raise ValueError(
                    f"Panels.spans has {len(spans)} entries for {occupied} panels"
                )
            for row, col, rowspan, colspan in spans:
                if len((row, col, rowspan, colspan)) != 4 or rowspan < 1 or colspan < 1 \
                        or row < 0 or col < 0 or row + rowspan > nrows or col + colspan > ncols:
                    raise ValueError(
                        f"Panels.spans entry {(row, col, rowspan, colspan)} does not fit a "
                        f"{nrows}x{ncols} grid"
                    )
            object.__setattr__(self, "spans", spans)
        links = []
        for link in self.links:
            axis, slots = link
            slots = tuple(int(slot) for slot in slots)
            if axis not in ("x", "y"):
                raise ValueError(f"Panels.links axis must be 'x' or 'y'; got {axis!r}")
            if len(set(slots)) < 2:
                raise ValueError(f"Panels.links entry {link!r} links fewer than two panels")
            if any(slot < 0 or slot >= occupied for slot in slots):
                raise ValueError(f"Panels.links entry {link!r} names a panel outside 0..{occupied - 1}")
            if any(isinstance(models[slot], Geometry3DLayers) for slot in slots):
                raise ValueError("Panels.links cannot link a 3-D scene, which has no x/y axes")
            links.append((axis, slots))
        object.__setattr__(self, "links", tuple(links))
        object.__setattr__(self, "nrows", nrows)
        object.__setattr__(self, "ncols", ncols)

    def to_xarray(self, **attrs: Any) -> Any:
        """An :class:`xarray.DataTree` with one child dataset per panel, in panel order, the grid facts as root attributes; see :mod:`vaft.plot._xarray`.

        ``attrs`` are added to the dataset's attributes as given
        (``dd_paths=``, ``plot_name=``); the model itself knows no recipe.
        """
        from ._xarray import panels_datatree

        return panels_datatree(self, **attrs)


# ---------------------------------------------------------------------------
# Non-graphical views: tables and text summaries
# ---------------------------------------------------------------------------

#: The classification a table cell or a summary item may carry.  A status is
#: what the builder concluded -- never a colour; a renderer that draws colour
#: maps it through the intent vocabulary, and the plain-text forms print it.
#: ``""`` is "no classification".  ``indeterminate`` and ``not_available``
#: are the two undecided verdicts of :class:`vaft.validation.ValidationStatus`
#: (evidence produced but not deciding; evidence never produced), so a
#: validation verdict is carried as itself rather than folded into a pass or
#: an ``info``.
STATUSES = ("", "pass", "warn", "fail", "info", "indeterminate", "not_available")

#: What a :class:`TableColumn` holds: ``text`` (a label or a word, shown as
#: stored), ``value`` (a number with a unit, formatted by the renderer through
#: the display policy) or ``status`` (the cell's :data:`STATUSES` entry).
COLUMN_KINDS = ("text", "value", "status")

#: Where a ``value`` column states its unit: ``inline`` beside each number,
#: ``column`` in a separate ``Unit`` column next to it, ``header`` once in the
#: header (only when every cell of the column shows the same unit; otherwise
#: the renderer falls back to ``inline``).
UNIT_PLACEMENTS = ("inline", "column", "header")


def _cell_scalar(value: Any, *, where: str) -> Any:
    """A cell value as a plain Python scalar: number, bool, str or ``None``."""
    _reject_data_objects(value, where=where)
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, np.ndarray):
        if value.size != 1:
            raise ValueError(f"{where} holds one value; got an array of shape {value.shape}")
        value = value.ravel()[0].item()
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    raise TypeError(
        f"{where} must be a number, a bool, a string or None; got {type(value).__name__}"
    )


def _check_status(status: Any, *, where: str) -> str:
    status = str(status or "")
    if status not in STATUSES:
        raise ValueError(f"{where} must be one of {STATUSES}; got {status!r}")
    return status


@dataclass(frozen=True)
class TableCell:
    """One structured value: what it is, in which unit, and how it is judged.

    ``value`` stays a number (or a bool, a word, or ``None`` for "not
    available") -- nothing is formatted here.  ``unit`` is the *stored*
    (canonical IMAS) unit; the renderer converts it to the display unit the
    policy of :mod:`vaft.plot.display` chooses for ``subject``/``quantity``
    (``A`` -> ``kA``; a beta's convention by its taxonomy ``quantity``), or to
    ``display_unit`` when the builder fixed one.  ``format`` is a Python
    format specification for the displayed number (``".4g"`` when empty).
    ``status`` is a :data:`STATUSES` classification; ``note`` an annotation
    the plain-text forms list beneath the table.
    """

    value: Any = None
    unit: str = ""
    subject: str = ""
    quantity: str = ""
    display_unit: str | None = None
    format: str = ""
    status: str = ""
    note: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", _cell_scalar(self.value, where="TableCell.value"))
        for name in ("unit", "subject", "quantity", "format", "note"):
            object.__setattr__(self, name, str(getattr(self, name) or ""))
        if self.display_unit is not None:
            object.__setattr__(self, "display_unit", str(self.display_unit))
        object.__setattr__(self, "status", _check_status(self.status, where="TableCell.status"))

    @property
    def missing(self) -> bool:
        """Whether there is no value to show: ``None`` or NaN.

        An infinite value is a value -- it is shown as ``inf``/``-inf`` --
        not an absent one.
        """
        value = self.value
        return value is None or (isinstance(value, float) and np.isnan(value))


def _as_cell(value: Any, *, where: str) -> TableCell:
    return value if isinstance(value, TableCell) else TableCell(value)


@dataclass(frozen=True)
class TableColumn:
    """One column of a :class:`Table`: its header, its kind and its alignment.

    ``align`` is ``"left"``, ``"right"`` or ``"center"``; empty means right
    for numbers and left otherwise.  ``units`` places a ``value`` column's
    unit (:data:`UNIT_PLACEMENTS`).
    """

    name: str
    kind: str = "text"
    align: str = ""
    units: str = "inline"

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", str(self.name))
        if self.kind not in COLUMN_KINDS:
            raise ValueError(f"TableColumn.kind must be one of {COLUMN_KINDS}; got {self.kind!r}")
        if self.align not in ("", "left", "right", "center"):
            raise ValueError(f"TableColumn.align must be left, right or center; got {self.align!r}")
        if self.units not in UNIT_PLACEMENTS:
            raise ValueError(f"TableColumn.units must be one of {UNIT_PLACEMENTS}; got {self.units!r}")


@dataclass(frozen=True)
class Table(ViewModel):
    """A table of structured values -- a scientific view, not a serialisation.

    ``rows`` are tuples of :class:`TableCell`, one per column, in the order
    they are shown (a bare value is wrapped into a cell).  ``missing`` is what
    a cell without a value reads as.  ``caption`` follows the table;
    ``notes`` are statements about the whole table, listed after the cells'
    own notes.  The model holds no formatted text: see
    :func:`vaft.plot.render_table`.
    """

    columns: tuple[TableColumn, ...]
    rows: tuple[tuple[TableCell, ...], ...]
    title: str = ""
    caption: str = ""
    notes: tuple[str, ...] = ()
    missing: str = "—"

    def __post_init__(self) -> None:
        _reject_data_objects(self.rows, where="Table.rows")
        columns = tuple(
            column if isinstance(column, TableColumn) else TableColumn(str(column))
            for column in self.columns
        )
        if not columns:
            raise ValueError("Table.columns must name at least one column")
        rows = []
        for number, row in enumerate(self.rows):
            if isinstance(row, (str, bytes)) or not isinstance(row, Sequence):
                raise TypeError(f"Table.rows[{number}] must be a sequence of cells")
            cells = tuple(_as_cell(cell, where=f"Table.rows[{number}]") for cell in row)
            if len(cells) != len(columns):
                raise ValueError(
                    f"Table.rows[{number}] has {len(cells)} cells for {len(columns)} columns"
                )
            rows.append(cells)
        object.__setattr__(self, "columns", columns)
        object.__setattr__(self, "rows", tuple(rows))
        object.__setattr__(self, "title", str(self.title))
        object.__setattr__(self, "caption", str(self.caption))
        object.__setattr__(self, "notes", tuple(str(note) for note in self.notes))
        object.__setattr__(self, "missing", str(self.missing))

    def column(self, name: str) -> tuple[TableCell, ...]:
        """The cells of the column headed ``name``, in row order."""
        for index, column in enumerate(self.columns):
            if column.name == name:
                return tuple(row[index] for row in self.rows)
        raise KeyError(f"no column named {name!r}; columns: {[c.name for c in self.columns]}")

    def to_xarray(self, **attrs: Any) -> Any:
        """One variable per column on a ``row`` dimension, raw values and stored units; see :mod:`vaft.plot._xarray`."""
        from ._xarray import table_dataset

        return table_dataset(self, **attrs)


@dataclass(frozen=True)
class TextItem:
    """One line of a :class:`TextSection`: a labelled value, or a statement.

    With a ``label`` it is a key-value quantity, ``value``/``unit``/
    ``subject``/``quantity``/``display_unit``/``format`` meaning what they
    mean on :class:`TableCell`.  Without one, ``value`` is a short statement
    shown as written.
    """

    label: str = ""
    value: Any = None
    unit: str = ""
    subject: str = ""
    quantity: str = ""
    display_unit: str | None = None
    format: str = ""
    status: str = ""
    note: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", _cell_scalar(self.value, where="TextItem.value"))
        for name in ("label", "unit", "subject", "quantity", "format", "note"):
            object.__setattr__(self, name, str(getattr(self, name) or ""))
        if self.display_unit is not None:
            object.__setattr__(self, "display_unit", str(self.display_unit))
        object.__setattr__(self, "status", _check_status(self.status, where="TextItem.status"))

    @property
    def missing(self) -> bool:
        """``None`` or NaN; an infinite value is shown as ``inf``/``-inf``."""
        value = self.value
        return value is None or (isinstance(value, float) and np.isnan(value))

    @property
    def is_statement(self) -> bool:
        return not self.label


@dataclass(frozen=True)
class TextSection:
    """A named group of :class:`TextItem` lines; a bare string is a statement."""

    title: str
    items: tuple[TextItem, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "title", str(self.title))
        items = tuple(
            item if isinstance(item, TextItem) else TextItem(value=str(item))
            for item in self.items
        )
        object.__setattr__(self, "items", items)


@dataclass(frozen=True)
class TextSummary(ViewModel):
    """A standalone text summary in named sections.

    Distinct from :class:`TextPanel`, which is text placed inside a figure:
    a summary is the whole presentation, printed in a terminal, shown in a
    notebook or written to a report by :func:`vaft.plot.render_text_summary`.
    ``missing`` is what an item without a value reads as.
    """

    sections: tuple[TextSection, ...]
    title: str = ""
    caption: str = ""
    missing: str = "not stored"

    def __post_init__(self) -> None:
        _reject_data_objects(self.sections, where="TextSummary.sections")
        sections = tuple(self.sections)
        if not all(isinstance(section, TextSection) for section in sections):
            raise TypeError("TextSummary.sections must be TextSection instances")
        object.__setattr__(self, "sections", sections)
        object.__setattr__(self, "title", str(self.title))
        object.__setattr__(self, "caption", str(self.caption))
        object.__setattr__(self, "missing", str(self.missing))

    def section(self, title: str) -> TextSection:
        """The section titled ``title``."""
        for section in self.sections:
            if section.title == title:
                return section
        raise KeyError(f"no section titled {title!r}; sections: {[s.title for s in self.sections]}")

    def to_xarray(self, **attrs: Any) -> Any:
        """One ``item`` dimension: section, label, raw value and stored unit; see :mod:`vaft.plot._xarray`."""
        from ._xarray import text_summary_dataset

        return text_summary_dataset(self, **attrs)


@dataclass(frozen=True)
class WavePowerBudget(ViewModel):
    """Named wave-power terms, in watts."""

    terms: tuple[str, ...]
    power: np.ndarray

    def __post_init__(self) -> None:
        _reject_data_objects(self.terms, where="WavePowerBudget.terms")
        terms = tuple(self.terms)
        power = as_model_array(self.power, where="WavePowerBudget.power")
        if power.shape != (len(terms),):
            raise ValueError("WavePowerBudget requires one power value per term")
        object.__setattr__(self, "terms", terms)
        object.__setattr__(self, "power", power)

    def to_xarray(self, **attrs: Any) -> Any:
        """Return the stored terms and powers in watts."""
        import xarray as xr

        return xr.Dataset(
            {"power": ("term", self.power, {"units": "W"})},
            coords={"term": list(self.terms)},
            attrs=attrs,
        )
